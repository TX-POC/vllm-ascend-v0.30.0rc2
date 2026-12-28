# SPDX-License-Identifier: Apache-2.0
"""P-local LMCache-Ascend prefix cache for the KVAF MTP1 producer."""

import hashlib
import json
import sys
from copy import copy
from dataclasses import replace

import torch
from lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1 import LMCacheAscendConnectorV1Dynamic
from lmcache_ascend.integration.vllm.vllm_v1_adapter import LMCacheAscendConnectorV1Impl

from .layout import BLOCK_SIZE
from .lmcache_layout import register_lmcache_caches
from .scheduler import native_draft_limit


class _PrefixView:
    """Project only the cache keys. Model inputs and physical slots stay unshifted."""

    def __init__(self, request):
        self._request = request
        self.request_id = request.request_id
        self.priority = request.priority
        self.kv_transfer_params = None
        self.local_tokens = 0
        # MTP row i depends on token i+1. Include token 0 in the namespace
        # so a hit of B rows proves equality of all B+1 prompt tokens. Never
        # expose the final row, which can depend on the sampled token.
        prompt = request.prompt_token_ids
        namespace = json.dumps(("kvaf-pd-mtp1-v1", request.cache_salt, prompt[0]))
        tag = hashlib.sha256(namespace.encode()).hexdigest()
        self.sampling_params = copy(request.sampling_params)
        self.sampling_params.extra_args = {"kv_transfer_params": {"lmcache.tag.kvaf_pd": tag}}
        self.all_token_ids = prompt[1:]
        # LMCache subtracts one token for a full prompt hit. Our maximum
        # match already stops before that row, so preserve the real length.
        self.num_tokens = len(prompt)

    @property
    def num_computed_tokens(self):
        # LMCache reads this cursor again on every chunked prefill step.
        return self._request.num_computed_tokens


class PrefillLMCacheConnector(LMCacheAscendConnectorV1Dynamic):
    """Keep local prefix lookup/store independent of KVAF's remote PD transfer."""

    # AscendMultiConnector must pass the full block table even on a miss.
    requires_full_blocks_on_update_after_alloc = True

    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config, role, kv_cache_config)
        if not isinstance(self._lmcache_engine, LMCacheAscendConnectorV1Impl):
            super().shutdown()
            raise RuntimeError("KVAF P prefix requires the LMCache-Ascend implementation")
        self._draft_limit = native_draft_limit(vllm_config)
        self._views: dict[str, _PrefixView] = {}
        self._expected_loads: dict[str, tuple[int, int]] = {}

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        # Preemption changes the source block table. Leave recovery and
        # near-limit requests that skip MTP to the native producer.
        if (
            request.num_preemptions
            or request.resumable
            or request.skip_reading_prefix_cache
            or request.mm_features
            or request.prompt_embeds is not None
            or request.lora_request is not None
            or not request.kv_transfer_params
            or not request.kv_transfer_params.get("do_remote_decode")
            or request.max_tokens != 1
            or not BLOCK_SIZE < request.num_prompt_tokens < self._draft_limit
        ):
            return 0, False
        view = self._views.get(request.request_id)
        if view is None:
            view = self._views[request.request_id] = _PrefixView(request)
        matched, asynchronous = super().get_num_new_matched_tokens(view, num_computed_tokens)
        if (
            asynchronous
            or matched is None
            or num_computed_tokens % BLOCK_SIZE
            or matched % BLOCK_SIZE
            or not 0 <= matched <= len(view.all_token_ids) - num_computed_tokens
        ):
            raise RuntimeError(f"Invalid synchronous LMCache prefix for {request.request_id}")
        view.local_tokens = num_computed_tokens
        return matched, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        view = self._views.get(request.request_id)
        if view is None:
            if num_external_tokens:
                raise RuntimeError(f"Unmatched LMCache allocation for {request.request_id}")
            return
        super().update_state_after_alloc(view, blocks, num_external_tokens)
        if num_external_tokens:
            self._expected_loads[request.request_id] = (view.local_tokens, view.local_tokens + num_external_tokens)

    def _cached_requests(self, cached):
        indices = [i for i, rid in enumerate(cached.req_ids) if rid in self._views]
        if len(indices) == len(cached.req_ids):
            return cached
        # LMCache reads the continuation from the live view. PP is disabled.
        return replace(
            cached,
            req_ids=[cached.req_ids[i] for i in indices],
            resumed_req_ids=set(),
            new_token_ids=[],
            all_token_ids={},
            new_block_ids=[cached.new_block_ids[i] for i in indices],
            num_computed_tokens=[cached.num_computed_tokens[i] for i in indices],
            num_output_tokens=[cached.num_output_tokens[i] for i in indices],
        )

    def build_connector_meta(self, scheduler_output):
        # Retire the LMCache tracker on preemption. A lookup can have pinned
        # chunks even when the scheduler could not allocate blocks yet.
        retired = scheduler_output.finished_req_ids | (scheduler_output.preempted_req_ids or set())
        for rid in retired:
            if self._views.pop(rid, None) is not None:
                self._lmcache_engine.lookup_client.clear_lookup_status(rid)
            self._expected_loads.pop(rid, None)
        new_requests = [
            replace(req, prompt_token_ids=view.all_token_ids, sampling_params=view.sampling_params)
            for req in scheduler_output.scheduled_new_reqs
            if (view := self._views.get(req.req_id)) is not None
        ]
        output = replace(
            scheduler_output,
            scheduled_new_reqs=new_requests,
            scheduled_cached_reqs=self._cached_requests(scheduler_output.scheduled_cached_reqs),
            finished_req_ids=retired,
        )
        meta = super().build_connector_meta(output)
        if self._expected_loads and not output.has_sync_kv_loads:
            raise RuntimeError("LMCache prefix must be restored before the P forward")
        for item in meta.requests:
            self._validate_slots(item)
            spec = item.load_spec
            if spec is not None and spec.can_load:
                expected = self._expected_loads.pop(item.req_id, None)
                if (spec.vllm_cached_tokens, spec.lmcache_cached_tokens) != expected:
                    raise RuntimeError(f"LMCache load disagrees with allocation for {item.req_id}")
        if self._expected_loads:
            raise RuntimeError(f"Missing LMCache loads for allocated prefixes: {self._expected_loads}")
        return meta

    def _validate_slots(self, item):
        groups = len(self._kv_cache_config.kv_cache_groups)
        rows = len(item.token_ids)
        filtered = item.filtered_slot_by_group
        if (
            rows % BLOCK_SIZE
            or len(item.slot_mappings_by_group) != groups
            or len(item.allocated_block_ids_by_group) != groups
            or any(slots.numel() != rows for slots in item.slot_mappings_by_group)
            or (filtered is not None and (len(filtered) != groups or any(slots.numel() != rows for slots in filtered)))
        ):
            raise RuntimeError(f"KVAF P prefix requires dense full blocks for {item.req_id}")

    def register_kv_caches(self, kv_caches):
        register_lmcache_caches(self._lmcache_engine, self._kv_cache_config, kv_caches)

    def prepare_shared_load(self):
        # Ascend invokes to_gpu inside load_stream. Order it here, once per
        # batch, while the current stream still owns the runner's page writes.
        engine = self._lmcache_engine.lmcache_engine
        engine.gpu_connector.load_stream.wait_stream(torch.npu.current_stream())

    def load_destinations(self) -> set[int]:
        """Return H2D write targets for the producer's existing source fences."""
        destinations = set()
        for item in self._get_connector_metadata().requests:
            spec = item.load_spec
            if spec is None or not spec.can_load:
                continue
            start, end = spec.vllm_cached_tokens, spec.lmcache_cached_tokens
            if start % BLOCK_SIZE or end % BLOCK_SIZE or not 0 <= start < end <= len(item.token_ids):
                raise RuntimeError(f"Invalid LMCache restore range for {item.req_id}")
            for blocks in item.allocated_block_ids_by_group:
                ids = blocks[start // BLOCK_SIZE : end // BLOCK_SIZE]
                if len(ids) != (end - start) // BLOCK_SIZE or not all(
                    0 < block < self._kv_cache_config.num_blocks for block in ids
                ):
                    raise RuntimeError(f"Invalid LMCache destination blocks for {item.req_id}")
                destinations.update(ids)
        return destinations

    def handle_preemptions(self, connector_metadata):
        self._lmcache_engine.handle_preemptions(connector_metadata.preempted_req_ids)

    def get_finished(self, finished_req_ids):
        # Also release pins for requests aborted before their first forward.
        self._lmcache_engine.handle_preemptions(finished_req_ids)
        return super().get_finished(finished_req_ids)

    def start_load_kv(self, forward_context, **kwargs):
        try:
            if forward_context.attn_metadata is None and self.load_destinations():
                raise RuntimeError("Missing attention metadata for LMCache restore")
            super().start_load_kv(forward_context, **kwargs)
            # Normal vLLM recompute is reported after the forward. In PD
            # this would let Sender export an incomplete prefix to D first.
            failed = self.get_block_ids_with_load_errors()
            if failed:
                raise RuntimeError(f"Incomplete LMCache restore on P: failed blocks {sorted(failed)}")
        except Exception:
            self._unpin_batch()
            raise

    def _unpin_batch(self):
        self._lmcache_engine.handle_preemptions({item.req_id for item in self._get_connector_metadata().requests})

    def wait_for_save(self):
        if sys.exc_info()[0] is not None:
            self._unpin_batch()
            return
        super().wait_for_save()
