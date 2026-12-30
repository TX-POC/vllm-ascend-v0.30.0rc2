# SPDX-License-Identifier: Apache-2.0
"""Independent Scheduler/Worker entry for DSA PD and remote DDR offload."""

from pathlib import Path

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole, SupportsHMA
from vllm.logger import logger

from ..config import KVAFConfig
from .admission import BUSY_READ_LIMIT, DECODE_IDLE_GRACE_SECONDS
from .config import PDConfig


class PDKVoffloadConnector(KVConnectorBase_V1, SupportsHMA):
    supports_layerwise_buffer_reuse = True

    def __new__(cls, vllm_config=None, role=None, kv_cache_config=None):
        # Keep the public connector name, role and module for KVAF's worker,
        # scheduler and instrumentation. Only the P instance is composed.
        transfer = getattr(vllm_config, "kv_transfer_config", None)
        if transfer is not None and transfer.kv_connector_extra_config.get("enable_prefill_lmcache") is True:
            PDConfig.from_vllm(vllm_config)
            from .multi_connector import PrefillMultiConnector

            return PrefillMultiConnector(vllm_config, role, kv_cache_config)
        return super().__new__(cls)

    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        self.config = PDConfig.from_vllm(vllm_config)
        self.vllm_config = vllm_config
        self.is_producer = vllm_config.kv_transfer_config.is_kv_producer
        self.requires_full_blocks_on_update_after_alloc = self.is_producer and role == KVConnectorRole.SCHEDULER
        self.scheduler = self.worker = None
        self.decode_access = None
        self.request_observer = None
        self._decode_batch_gate = None
        self._hot_kv_feedback = None
        self._caches = None
        self._prefill_load = None
        self._layer_names = ()
        if role == KVConnectorRole.SCHEDULER:
            from .scheduler import ConsumerScheduler, ProducerScheduler

            if self.config.optimize_prefill_transfer_balance:
                from .prefill_load import PrefillTransferLoad

                self._prefill_load = PrefillTransferLoad(kv_cache_config)
            self.scheduler = (
                ProducerScheduler(
                    vllm_config,
                    kv_cache_config,
                    str(vllm_config.kv_transfer_config.engine_id),
                    push_chunk_min_tokens=self.config.push_chunk_min_tokens,
                    transfer_load=self._prefill_load,
                )
                if self.is_producer
                else ConsumerScheduler(vllm_config, True, kv_cache_config)
            )

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return self.scheduler.get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        return self.scheduler.update_state_after_alloc(request, blocks, num_external_tokens)

    def build_connector_meta(self, scheduler_output):
        return self.scheduler.build_connector_meta(scheduler_output)

    def request_finished(self, request, block_ids):
        return self.request_finished_all_groups(request, (block_ids,))

    def request_finished_all_groups(self, request, block_ids):
        return self.scheduler.request_finished_all_groups(request, block_ids)

    def update_connector_output(self, connector_output):
        self.scheduler.update_connector_output(connector_output)

    def get_kv_connector_stats(self):
        return self._prefill_load.snapshot() if self._prefill_load is not None else None

    def bind_kv_cache_manager(self, kv_cache_manager):
        super().bind_kv_cache_manager(kv_cache_manager)
        if self.is_producer and self.vllm_config.cache_config.enable_prefix_caching:
            self.scheduler.bind_kv_cache_manager(kv_cache_manager)

    def on_new_request(self, request):
        if self.is_producer and self.vllm_config.cache_config.enable_prefix_caching:
            self.scheduler.on_new_request(request)

    def register_kv_caches(self, kv_caches):
        # Native Runner invokes this before its adapter is created. The external
        # Runner finishes binding once both actual layer arenas and Runtime exist.
        if self._caches is not None:
            raise RuntimeError("PD cache registration cannot repeat")
        self._caches = kv_caches

    def bind_pd_backend(self, *, sdk, runtime, memories, writer, pool, draft_limit, prefill_overlap=False):
        """Bind the transport to native KV storage and the runner's write-proof capability."""
        import torch
        from vllm.distributed import get_tensor_model_parallel_rank
        from vllm.platforms import current_platform
        from vllm.utils.network_utils import get_ip

        from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import get_external_request_id

        from .receiver import Receiver
        from .sender import Sender

        if self._caches is None or self.worker is not None:
            raise RuntimeError("bind PD Backend once, after native cache registration")
        device_id = torch.npu.current_device()
        physical_id = current_platform.visible_device_id_to_physical_device_id(device_id)
        cpu_eid, npu_eid = self.config.eids(physical_id)
        pc = self.vllm_config.parallel_config
        tp_rank = get_tensor_model_parallel_rank()
        host = get_ip()
        self.diagnostics = None
        if self.config.diagnostics_requests:
            from .diagnostics import Diagnostics

            self.diagnostics = Diagnostics(
                self.config.diagnostics_requests,
                self.config.verify_kv,
                "P" if self.is_producer else "D",
                worker=f"{host}:DP{pc.data_parallel_rank}:TP{tp_rank}",
            )
            self.diagnostics.emit(
                "WORKER",
                "startup",
                host=host,
                physical_device=physical_id,
                tp_rank=tp_rank,
                tp_size=pc.tensor_parallel_size,
                dp_rank=pc.data_parallel_rank,
                draft_limit=draft_limit,
                verify_kv=self.config.verify_kv,
                cpu_eid=cpu_eid,
                npu_eid=npu_eid,
                model=self.vllm_config.model_config.model,
                model_dtype=str(self.vllm_config.model_config.dtype),
                quantization=getattr(self.vllm_config.model_config, "quantization", None),
                kv_dtype=self.vllm_config.cache_config.cache_dtype,
                indexer_dtype=self.vllm_config.attention_config.indexer_kv_dtype,
                target_layers=sum(memory.offload_main for memory in memories.values()),
                source_tp0_only=self.config.source_tp0_only,
                source_participant=not self.is_producer or not self.config.source_tp0_only or tp_rank == 0,
            )
            for name, memory in memories.items():
                self.diagnostics.layout(name, memory)
        self._layer_names = tuple(memories)
        self._external_id = get_external_request_id

        def activate():
            torch.npu.set_device(device_id)

        def stream():
            return torch.npu.current_stream(device_id)

        def event():
            result = torch.npu.Event()
            result.record(stream())
            return result

        push_options = push_target_factory = None
        if self.config.npu_hbm_push and self.is_producer and (not self.config.source_tp0_only or tp_rank == 0):
            backend = KVAFConfig.from_dict(self.vllm_config.additional_config["kvaf_config"], pd=True)
            push_options = dict(cores=backend.npu_core_count, jettys=backend.jettys_per_core)
            if self.config.push_backend == "aicpu":
                initiator = sdk.NpuHbmPushInitiator
                if not hasattr(initiator, "supports_aicpu_write") or not initiator.supports_aicpu_write():
                    raise RuntimeError(
                        "push_backend=aicpu requires the KVAF AICPU HBM WRITE SDK on P and D. "
                        "Build P with KVAF_ENABLE_AICPU_URMA=ON and install the matching AICPU package."
                    )
                push_options["backend"] = "aicpu"
            else:
                # Keep the original constructor compatible with AIV-only SDKs.
                push_options["kernel_path"] = str(
                    Path(backend.build_dir).expanduser() / "bin/kvaf_execute_batch_get_raw_addr_kernels.o"
                )
        if self.config.npu_hbm_push and not self.is_producer:

            def push_target_factory():
                return sdk.NpuPushHbmTarget(device_id=device_id, npu_eid=npu_eid)

        if self.is_producer:
            producer = f"{self.vllm_config.kv_transfer_config.engine_id}:{pc.data_parallel_rank}:{tp_rank}"
            self.worker = Sender(
                sdk,
                memories,
                config=self.config,
                device_id=device_id,
                producer=producer,
                host=host,
                activate=activate,
                stream_factory=stream,
                event_factory=event,
                external_id=get_external_request_id,
                tp_rank=tp_rank,
                tp_size=pc.tensor_parallel_size,
                dp_rank=pc.data_parallel_rank,
                cpu_eid=cpu_eid,
                npu_eid=npu_eid,
                draft_limit=draft_limit,
                max_model_len=self.vllm_config.model_config.max_model_len,
                num_spec_tokens=self.vllm_config.speculative_config.num_speculative_tokens,
                diagnostics=self.diagnostics,
                prefill_overlap=prefill_overlap,
                push_options=push_options,
                push_stream_factory=(lambda: torch.npu.Stream(device=device_id)) if push_options is not None else None,
            )
            self.worker.initialize()
        else:
            pool.policy.diagnostics = self.diagnostics
            if self.config.decode_compute_priority or self.config.decode_lock_log_interval:
                from .decode_access import DecodeAccess

                self.decode_access = DecodeAccess(
                    runtime,
                    spare_event=torch.npu.Event() if self.config.decode_compute_priority else None,
                    log_interval=self.config.decode_lock_log_interval,
                    worker=f"{host}:DP{pc.data_parallel_rank}:TP{tp_rank}",
                    logger=logger,
                )
                logger.info(
                    "KVAF PD Decode access DP=%d compute_priority=%s lock_log_interval=%d",
                    pc.data_parallel_rank,
                    self.config.decode_compute_priority,
                    self.config.decode_lock_log_interval,
                )
            port = (
                self.vllm_config.kv_transfer_config.kv_port + pc.data_parallel_rank * pc.tensor_parallel_size + tp_rank
            )
            self.worker = Receiver(
                runtime,
                writer,
                pool,
                memories,
                host=host,
                port=port,
                local_eid=npu_eid,
                timeout=self.config.timeout,
                control_backlog=self.config.control_backlog,
                final_contribution_fast_path=self.config.final_contribution_fast_path,
                optimize_push_control=self.config.optimize_push_control,
                request_level_transfer=self.config.request_level_transfer,
                optimize_resident_direct_push=self.config.optimize_resident_direct_push,
                optimize_replay_tail_push=self.config.optimize_replay_tail_push,
                activate=activate,
                cross_layer_pull=self.config.cross_layer_pull,
                decode_priority_pull=self.config.decode_priority_pull,
                optimize_push_receive=self.config.optimize_push_receive,
                optimize_push_retire=self.config.optimize_push_retire,
                optimize_decode_retire=self.config.optimize_decode_retire,
                cpu_pull_decode_budget_mib=self.config.cpu_pull_decode_budget_mib,
                optimize_cpu_pull=self.config.optimize_cpu_pull,
                optimize_cpu_pull_prepare=self.config.optimize_cpu_pull_prepare,
                optimize_cpu_pull_publish=self.config.optimize_cpu_pull_publish,
                optimize_cpu_pull_deferred_publish=self.config.optimize_cpu_pull_deferred_publish,
                cpu_pull_publish_batch_layers=self.config.cpu_pull_publish_batch_layers,
                optimize_cpu_pull_fence_elision=self.config.optimize_cpu_pull_fence_elision,
                optimize_cpu_pull_lane=self.config.optimize_cpu_pull_lane,
                cpu_pull_prepare_depth=self.config.cpu_pull_prepare_depth,
                cpu_pull_batch_layers=self.config.cpu_pull_batch_layers,
                cpu_pull_reserve_batch_layers=self.config.cpu_pull_reserve_batch_layers,
                decode_access=self.decode_access,
                stream_factory=(lambda: torch.npu.Stream(device=device_id)) if self.config.cross_layer_pull else stream,
                start_immediately=False,
                source_tp0_only=self.config.source_tp0_only,
                draft_limit=draft_limit,
                num_spec_tokens=self.vllm_config.speculative_config.num_speculative_tokens,
                diagnostics=self.diagnostics,
                push_target_factory=push_target_factory,
                push_event_factory=event if push_target_factory is not None else None,
            )

    def start_pd_control(self):
        if not self.is_producer and self.worker is not None:
            # Called only after native warmup/capture. No attach/probe can race
            # those initialization kernels when P and D start concurrently.
            self.worker.runtime.compute_done.record()
            self.worker.start()
            if self.config.optimize_replay_tail_push:
                logger.info(
                    "KVAF PD optimize_replay_tail_push=True DP=%d request_level_transfer=%s",
                    self.vllm_config.parallel_config.data_parallel_rank,
                    self.config.request_level_transfer,
                )
            if self.config.optimize_push_receive:
                logger.info(
                    "KVAF PD Push Plan enabled outside Decode Runtime: DP=%d layers=%d optimize_cpu_pull=%s "
                    "optimize_cpu_pull_prepare=%s optimize_cpu_pull_publish=%s optimize_push_retire=%s "
                    "optimize_replay_directory=%s optimize_cpu_pull_deferred_publish=%s "
                    "cpu_pull_publish_batch_layers=%d optimize_cpu_pull_fence_elision=%s "
                    "optimize_cpu_pull_lane=%s cpu_pull_prepare_depth=%d cpu_pull_reserve_batch_layers=%d "
                    "cpu_pull_batch_layers=%d cpu_pull_decode_budget_mib=%d optimize_decode_retire=%s",
                    self.vllm_config.parallel_config.data_parallel_rank,
                    len(self._layer_names),
                    self.config.optimize_cpu_pull,
                    self.config.optimize_cpu_pull_prepare,
                    self.config.optimize_cpu_pull_publish,
                    self.config.optimize_push_retire,
                    self.config.optimize_replay_directory,
                    self.config.optimize_cpu_pull_deferred_publish,
                    self.config.cpu_pull_publish_batch_layers,
                    self.config.optimize_cpu_pull_fence_elision,
                    self.config.optimize_cpu_pull_lane,
                    self.config.cpu_pull_prepare_depth,
                    self.config.cpu_pull_reserve_batch_layers,
                    self.config.cpu_pull_batch_layers,
                    self.config.cpu_pull_decode_budget_mib,
                    self.config.optimize_decode_retire,
                )
            if self.config.optimize_push_control:
                logger.info(
                    "KVAF PD Push control enabled: DP=%d layers=%d target_ack_batch_v1=True "
                    "request_level_transfer=%s optimize_resident_direct_push=%s",
                    self.vllm_config.parallel_config.data_parallel_rank,
                    len(self._layer_names),
                    self.config.request_level_transfer,
                    self.config.optimize_resident_direct_push,
                )
            if self.config.decode_priority_pull and not self.config.npu_hbm_push:
                admission = self.worker.runtime.npu_pull_admission
                pc = self.vllm_config.parallel_config
                logger.info(
                    "KVAF PD Decode-priority Pull enabled: DP=%d busy_limit=%d idle_limit=%d idle_grace_ms=%.0f",
                    pc.data_parallel_rank,
                    BUSY_READ_LIMIT,
                    admission.idle_limit,
                    DECODE_IDLE_GRACE_SECONDS * 1000,
                )

    def bind_connector_metadata(self, connector_metadata):
        super().bind_connector_metadata(connector_metadata)
        if self.worker is not None and self.is_producer:
            self.worker.bind(connector_metadata)

    def handle_preemptions(self, connector_metadata):
        if self.is_producer or self.worker is None:
            return
        if connector_metadata.release_hbm or connector_metadata.hbm_bindings:
            writer = self.worker.writer
            # The executor holds the PD Runtime lock. Only release paths that
            # can prove completion may reclaim a live receive.
            writer.release_requests(connector_metadata.release_hbm & writer.policy.hbm_bindings.keys())
            writer.policy.hbm_bindings.update(connector_metadata.hbm_bindings)

    def start_load_kv(self, forward_context, **kwargs):
        if self.worker is not None and not self.is_producer:
            metadata = self._get_connector_metadata()
            push_fence = None
            if self.config.npu_hbm_push and metadata.requests:
                # All of this scheduler frame's new receives share the fence
                # for earlier use of their scheduler-owned destination pages.
                push_fence = self.worker.push_event_factory()
            for req_id, seed in metadata.requests.items():
                external = self._external_id(req_id)
                spec = getattr(seed, "decode_batch", None)
                if spec is not None:
                    if self._decode_batch_gate is None:
                        from .decode_batch import Gate, Settings, decoder_capacity

                        self._decode_batch_gate = Gate(
                            Settings(**decoder_capacity(self.vllm_config)),
                            self.vllm_config.parallel_config.data_parallel_rank,
                            self._observe_decode_batch if self.request_observer is not None else None,
                            logger=logger,
                        )
                    self._decode_batch_gate.bind(req_id, external, seed)
                    if spec.get("hot_kv_stats"):
                        from .decode_batch import HotKVWaves

                        feedback = self.worker.writer.feedback
                        if feedback is not None:
                            if feedback.hot_kv_waves is None:
                                feedback.hot_kv_waves = HotKVWaves()
                            feedback.hot_kv_waves.bind(req_id, seed)
                            self._hot_kv_feedback = feedback
                if push_fence is None:
                    self.worker.seed(req_id, external, seed)
                else:
                    self.worker.seed(req_id, external, seed, push_fence=push_fence)

    def _observe_decode_batch(self, event, request, generation, token):
        from .observation import notify

        if event == "begin":
            return notify(
                self.request_observer,
                "begin",
                name="D.decode_batch_wait",
                context=dict(request_id=request, generation=generation),
            )
        return notify(self.request_observer, "end", token=token, success=True)

    def wait_for_layer_load(self, layer_name):
        if self.is_producer and self.worker is not None:
            self.worker.wait_layer_before_write(layer_name)

    def wait_for_layer_reuse(self, layer_idx):
        if self.is_producer and self.worker is not None:
            self.worker.wait_layer(self._layer_names[layer_idx])

    def on_kv_cache_written(self, layer_name=""):
        if self.is_producer and self.worker is not None and self.has_connector_metadata():
            self.worker.written(layer_name)

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        if self.is_producer and self.worker is not None and self.has_connector_metadata():
            self.worker.written(layer_name, write_hook=False)

    def wait_for_save(self):
        if self.is_producer and self.worker is not None:
            self.worker.finalize()

    def wait_for_pd_sources(self, written_blocks=None):
        if self.is_producer and self.worker is not None:
            self.worker.wait_all(written_blocks)

    def prepare_pd_cache_update(self, destinations):
        if self.is_producer and self.worker is not None:
            self.worker.wait_cache_update(destinations)

    def wait_for_pd_draft_sources(self, written_blocks=None):
        if self.is_producer and self.worker is not None:
            self.worker.wait_draft(written_blocks)

    def pd_bound_frame(self):
        return self._get_connector_metadata() if self.has_connector_metadata() else None

    def end_pd_draft_writes(self):
        self.worker.end_draft_writes()

    def record_pd_draft_forward(self):
        self.worker.record_draft_forward()

    def begin_pd_draft_forward(self) -> bool:
        return self.has_connector_metadata() and self.worker.begin_draft_forward()

    def abort_pd_draft_forward(self):
        self.worker.abort_draft_forward()

    def finish_pd_forward(self):
        if self.is_producer and self.worker is not None:
            self.worker.complete_forward()

    def skip_pd_drafting(self, limit):
        if self.is_producer and self.worker is not None:
            self.worker.skip_drafting(limit)

    def complete_pd_drafting(self):
        if self.is_producer and self.worker is not None:
            self.worker.complete_drafting()

    def get_finished(self, finished_req_ids):
        if self.worker is None:
            return set(), set()
        if self.is_producer:
            return self.worker.get_finished(finished_req_ids), set()
        finished = self.worker.get_finished()
        gate = self._decode_batch_gate
        if gate is not None:
            failed = set()
            if finished:
                with self.worker.runtime.lock:
                    failed = {
                        request["id"]
                        for request in self.worker.requests.values()
                        if request["id"] in finished and (request["failed"] or request["cancelled"])
                    }
            finished = gate.poll(finished, finished_req_ids, failed)
            if not gate.groups:
                self._decode_batch_gate = None
        # Original native request teardown already releases successful Decode
        # directories. This also covers a request cancelled before first Decode.
        self.worker.release(set(finished_req_ids))
        feedback = self._hot_kv_feedback
        if feedback is not None and finished_req_ids:
            feedback.hot_kv_waves.finish(finished_req_ids, feedback.executor)
            if not feedback.hot_kv_waves.waves:
                feedback.hot_kv_waves = self._hot_kv_feedback = None
        return set(), finished

    def get_block_ids_with_load_errors(self):
        if self.worker is None or self.is_producer:
            return set()
        return self.worker.get_errors()

    def shutdown(self):
        if self._decode_batch_gate is not None:
            self._decode_batch_gate.close()
        if self.worker is not None:
            self.worker.close()
        shutdown = getattr(self.scheduler, "shutdown", None)
        if shutdown is not None:
            shutdown()

    def close(self):
        self.shutdown()
