# SPDX-License-Identifier: Apache-2.0
"""Native PD rendezvous and allocation, with all-group MTP ownership retained."""

from dataclasses import dataclass, field
from uuid import uuid4

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.logger import logger
from vllm.v1.request import RequestStatus

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler import (
    SFAPDRD2HProducerScheduler,
    SFAPDRD2HScheduler,
)

from ..config import KVAFConfig
from ..layout import BLOCK_SIZE, GROUP_WIDTH, target_index_groups
from ..state import DDRSlotPool, target_hbm_request_shape
from .ddr import DDRAdmission
from .decode_batch import (
    DEFAULT_TIMEOUT,
    MAX_TIMEOUT,
    PARAM,
    SCHEDULED_PATH,
    Settings,
    decoder_capacity,
    exchange,
    proxy_from_metaserver,
)
from .observation import notify
from .prefix import ProducerPrefixCache


def native_draft_limit(vllm_config):
    """Match the native Runner's effective drafter context limit."""
    draft_config = vllm_config.speculative_config.draft_model_config
    if draft_config is not None and draft_config.max_model_len is not None:
        return draft_config.max_model_len
    return vllm_config.model_config.max_model_len


@dataclass(frozen=True)
class ReceiveRequest:
    generation: str
    tokens: int
    blocks: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class BatchReceiveRequest(ReceiveRequest):
    decode_batch: dict
    batch_proxy_url: str
    batch_timeout: int


@dataclass
class ReceiveMetadata(KVConnectorMetadata):
    requests: dict[str, ReceiveRequest] = field(default_factory=dict)
    hbm_bindings: dict[str, tuple[bool, tuple[int, ...]]] = field(default_factory=dict)
    release_hbm: frozenset[str] = frozenset()


class ProducerScheduler(SFAPDRD2HProducerScheduler):
    def __init__(self, *args, push_chunk_min_tokens=0, transfer_load=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._transfer_load = transfer_load
        self._strict_push_threshold = isinstance(push_chunk_min_tokens, dict)
        self._push_chunk_min_tokens = (
            push_chunk_min_tokens["tokens"] if self._strict_push_threshold else push_chunk_min_tokens
        )
        self._pd_owners = set()
        self._pd_cancellations = {}
        self._pd_draft_limit = native_draft_limit(self.vllm_config)
        self._pd_num_speculative_tokens = self.vllm_config.speculative_config.num_speculative_tokens
        self._pd_admitted_classes = {}
        self._pd_sent_tokens = {}
        self._prefix_cache = None

    def bind_kv_cache_manager(self, manager):
        self._prefix_cache = ProducerPrefixCache(manager, self._requires_draft)

    def on_new_request(self, request):
        if self._prefix_cache is not None:
            self._prefix_cache.on_new_request(request)

    def update_connector_output(self, connector_output):
        if self._prefix_cache is not None:
            self._prefix_cache.finish_sending(connector_output.finished_sending)
        if self._transfer_load is not None:
            self._transfer_load.release(connector_output.finished_sending)

    def _requires_draft(self, request):
        if request.max_tokens != 1:
            raise ValueError("PD P requires native proxy prefill with max_tokens=1")
        # Use the complete prompt even during chunked prefill: admitting a
        # near-limit request beside a short one can make native batch-wide
        # skip_drafting leave the short request without its MTP prefix.
        return len(request.prompt_token_ids) + self._pd_num_speculative_tokens <= self._pd_draft_limit

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        requires_draft = self._requires_draft(request)
        if self._pd_admitted_classes and requires_draft != next(iter(self._pd_admitted_classes.values())):
            return None, False
        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        requires_draft = self._requires_draft(request)
        if self._pd_admitted_classes and requires_draft != next(iter(self._pd_admitted_classes.values())):
            raise ValueError("PD P cannot admit mixed native MTP drafting classes")
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if request.request_id in self._reqs_need_send_layerwise:
            params = request.kv_transfer_params
            if not params.get("kvaf_generation") or params.get("remote_cached_tokens", 0):
                raise ValueError("PD KVAF requires a D generation and no D native cached prefix")
            previous = self._pd_sent_tokens.get(request.request_id)
            if previous is not None and params["kvaf_generation"] != previous[0]:
                raise ValueError("PD P cannot change the generation of an already transferred request")
            self._pd_sent_tokens.setdefault(request.request_id, (params["kvaf_generation"], 0))
            self._pd_owners.add(request.request_id)
        self._pd_admitted_classes[request.request_id] = requires_draft

    def build_connector_meta(self, scheduler_output):
        generations = {
            req_id: info.request.kv_transfer_params["kvaf_generation"]
            for req_id, info in self._reqs_need_send_layerwise.items()
        }
        metadata = super().build_connector_meta(scheduler_output)
        for req_id, request in list(metadata.requests.items()):
            generation, sent = self._pd_sent_tokens.get(req_id, (generations[req_id], 0))
            # A local prefix hit only advances computation. A new D
            # generation still receives the full prefix from block zero.
            # When batching, native Prefill can advance over several unsent
            # slices. Only the last emitted full page advances D's cursor.
            minimum = self._push_chunk_min_tokens
            first = sent if self._prefix_cache is not None or minimum else max(request.local_transed_tokens, sent)
            complete = request.local_computed_tokens // min(self.block_size) * min(self.block_size)
            # Only legacy integers send the first pages immediately. Always
            # flush the final tail using the current allocation's block tables.
            if not request.chunk_finish and (
                complete <= first
                or minimum == "full"
                or ((sent or self._strict_push_threshold) and complete - first < minimum)
            ):
                # Native preemption resets its tracker and P's physical block
                # table. Keep D's committed prefix while P recomputes it.
                del metadata.requests[req_id]
                continue
            request.local_transed_tokens = first
            self._pd_sent_tokens[req_id] = generation, max(sent, complete)
        metadata.generations = {req_id: generations[req_id] for req_id in metadata.requests}
        metadata.cancellations, self._pd_cancellations = self._pd_cancellations, {}
        return metadata

    def request_finished_all_groups(self, request, block_ids):
        final_submitted = request.request_id not in self._reqs_need_send_layerwise
        if not final_submitted:
            self._pd_cancellations[request.request_id] = dict(request.kv_transfer_params)
        super().request_finished_all_groups(request, block_ids)
        # vLLM keeps P's physical blocks until every rank reports send complete.
        hold = request.request_id in self._pd_owners
        if self._transfer_load is not None and hold and final_submitted:
            self._transfer_load.retain(request)
        if (
            hold
            and final_submitted
            and self._prefix_cache is not None
            and request.status
            in (
                RequestStatus.FINISHED_STOPPED,
                RequestStatus.FINISHED_LENGTH_CAPPED,
            )
        ):
            self._prefix_cache.retain_finished(request)
        self._pd_owners.discard(request.request_id)
        self._pd_admitted_classes.pop(request.request_id, None)
        self._pd_sent_tokens.pop(request.request_id, None)
        return hold, None


class ConsumerScheduler(SFAPDRD2HScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pd_requests = {}
        self.request_observer = None
        self._decode_batch_settings = None
        self._first_decode_pending = None
        self._target_pool = None
        self._target_bindings = {}
        self._new_target_bindings = {}
        config = KVAFConfig.from_dict((self.vllm_config.additional_config or {}).get("kvaf_config", {}), pd=True)
        self._ddr = DDRAdmission.for_decoder(self.vllm_config, config, self.kv_cache_config.kv_cache_groups)
        if self._ddr is not None:
            logger.info(
                "KVAF PD DDR admission enabled: %s GiB per worker, %d logical Target pages of %d tokens",
                config.ddr_size_gb,
                self._ddr.capacity,
                BLOCK_SIZE,
            )
        if config.resident_threshold:
            cache = self.kv_cache_config
            pages = (cache.num_blocks - 1) // (len(cache.kv_cache_groups) * config.logical_history_to_target_ratio)
            self._target_pool = DDRSlotPool(pages)
            self._target_threshold = config.resident_threshold
            self._lookahead = self.vllm_config.speculative_config.num_speculative_tokens
            history = config.hot_tokens
            if isinstance(history, tuple):
                from ..hbm_layout import charged_history

                # PD stores one DDR table per Target. HBM pages can be
                # borrowed only between groups of the same physical width.
                hf = self.vllm_config.model_config.hf_text_config
                groups = target_index_groups(hf) if config.hbm_group_size == GROUP_WIDTH else None
                history = charged_history((1,) * hf.num_hidden_layers, groups, history)
            self._offload_pages = (history + config.abc_tokens(1 + self._lookahead)) // BLOCK_SIZE
            self._max_model_len = self.vllm_config.model_config.max_model_len

    @staticmethod
    def _try_create_copy_sfa_slot_allocator(vllm_config):
        return None

    @staticmethod
    def _find_dspark_context_groups():
        return ()

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        params = request.kv_transfer_params
        if params and PARAM in params and request.request_id not in self._pd_requests:
            self._batch_contract(params)
        if (
            request.request_id not in self._pd_requests
            and len(self._pd_requests) >= self.vllm_config.scheduler_config.max_num_seqs
        ):
            return None, False
        if self._target_pool is not None and request.request_id not in self._target_bindings:
            _, pages = self._target_shape(request)
            if pages > self._target_pool.capacity:
                raise ValueError(f"PD request needs {pages} Target HBM pages; pool has {self._target_pool.capacity}")
            if pages > self._target_pool.capacity - len(self._target_pool.references):
                return None, False
        if self._ddr is not None and self._ddr.probe(request) is None:
            return None, False
        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def _target_shape(self, request):
        length = min(request.num_prompt_tokens + request.max_tokens, self._max_model_len)
        return target_hbm_request_shape(length, self._target_threshold, self._offload_pages, self._lookahead)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        charge = self._ddr.probe(request) if self._ddr is not None else 0
        if charge is None:
            raise RuntimeError("PD Target DDR capacity changed before allocation")
        if self._target_pool is not None:
            req_id = request.request_id
            binding = self._target_bindings.get(req_id)
            if binding is None:
                resident, pages = self._target_shape(request)
                binding = resident, tuple(page + 1 for page in self._target_pool.take(pages))
                self._target_bindings[req_id] = binding
            # Reattach after a native preemption or failed remote load.
            self._new_target_bindings[req_id] = binding
        params = request.kv_transfer_params
        if params and params.get("do_remote_prefill"):
            if params.get("do_virtual"):
                raise ValueError("PD KVAF requires the native proxy rendezvous")
            seed = ReceiveRequest(
                uuid4().hex,
                len(request.prompt_token_ids),
                tuple(tuple(group) for group in blocks.get_block_ids()),
            )
            if PARAM in params:
                spec, proxy_url, timeout = self._batch_contract(params)
                seed = BatchReceiveRequest(seed.generation, seed.tokens, seed.blocks, spec, proxy_url, timeout)
                if self._first_decode_pending is None:
                    self._first_decode_pending = {}
                self._first_decode_pending[request.request_id] = seed
            self._pd_requests[request.request_id] = seed
            if self.request_observer is not None:
                notify(
                    self.request_observer,
                    "request_bound",
                    request_id=request.request_id,
                    generation=seed.generation,
                    tokens=seed.tokens,
                    name="D_REQUEST_BLOCKS_READY",
                )
            # Reuse the native deferred-cancellation lifecycle for *all* PD
            # receives, including ordinary MTP. No DSpark protocol is enabled.
            self._dspark_pending_recv.add(request.request_id)
        result = super().update_state_after_alloc(request, blocks, num_external_tokens)
        if charge:
            self._ddr.retain(request.request_id, charge)
        return result

    def _batch_contract(self, params):
        if not params.get("do_remote_prefill") or params.get("do_virtual"):
            raise ValueError("synchronized Decode requires a native remote prefill request")
        if self._decode_batch_settings is None:
            self._decode_batch_settings = Settings(**decoder_capacity(self.vllm_config))
        spec = self._decode_batch_settings.validate(params[PARAM], self.vllm_config.parallel_config.data_parallel_rank)
        timeout = params.get("kvaf_decode_batch_timeout", DEFAULT_TIMEOUT)
        if type(timeout) is not int or not 1 <= timeout <= MAX_TIMEOUT:
            raise ValueError("invalid synchronized Decode timeout")
        return spec, proxy_from_metaserver(params.get("metaserver")), timeout

    @staticmethod
    def _report_first_decode(seed, cohort, total):
        try:
            exchange(
                seed.batch_proxy_url,
                dict(spec=seed.decode_batch, cohort_requests=cohort, scheduled_requests=total),
                5,
                path=SCHEDULED_PATH,
            )
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning(
                "Cannot report first Decode step for group=%s rank=%s: %s",
                seed.decode_batch["group"],
                seed.decode_batch["rank"],
                error,
            )

    def _observe_first_decode(self, scheduled):
        pending = self._first_decode_pending
        if not pending or pending.keys().isdisjoint(scheduled):
            return
        groups = {}
        for request_id in scheduled:
            if request_id in pending:
                seed = pending[request_id]
                group = seed.decode_batch["group"]
                count = groups[group][1] + 1 if group in groups else 1
                groups[group] = seed, count
        self._first_decode_pending = {
            request_id: seed for request_id, seed in pending.items() if seed.decode_batch["group"] not in groups
        }
        for seed, count in groups.values():
            self.executor.submit(self._report_first_decode, seed, count, len(scheduled))

    def _submit_metaserver_request(self, *, request_id, url, message):
        if request_id not in self._pd_requests:
            return  # A cancelled native HTTP retry cannot recreate its allocation.
        message = dict(message, kvaf_generation=self._pd_requests[request_id].generation)
        return super()._submit_metaserver_request(request_id=request_id, url=url, message=message)

    def build_connector_meta(self, scheduler_output):
        if self._first_decode_pending:
            self._observe_first_decode(scheduler_output.num_scheduled_tokens)
        metadata = ReceiveMetadata({req_id: self._pd_requests[req_id] for req_id in self._reqs_need_recv})
        self._reqs_need_recv.clear()
        if self._target_pool is not None:
            metadata.hbm_bindings, self._new_target_bindings = self._new_target_bindings, {}
            metadata.release_hbm = frozenset(scheduler_output.finished_req_ids) | frozenset(
                scheduler_output.preempted_req_ids or ()
            )
        return metadata

    def _cleanup_finished_request(self, request_id):
        self._pd_requests.pop(request_id, None)
        if self._ddr is not None:
            # Native cancellation defers this callback until the receiver
            # reports that all operations on the original pages have drained.
            self._ddr.release(request_id)
        binding = self._target_bindings.pop(request_id, None)
        if binding is not None:
            self._target_pool.recycle(self._target_pool.release(page - 1 for page in binding[1]))
            self._new_target_bindings.pop(request_id, None)
        if self._first_decode_pending:
            self._first_decode_pending.pop(request_id, None)
        if self.request_observer is not None:
            notify(self.request_observer, "request_released", request_id=request_id)
        return super()._cleanup_finished_request(request_id)
