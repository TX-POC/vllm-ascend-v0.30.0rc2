# SPDX-License-Identifier: Apache-2.0
"""Opt-in Runner extension; native Runner and attention code remain untouched."""

import logging
from copy import copy
from dataclasses import dataclass, replace
from functools import partial

import torch
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.platforms import current_platform

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise_cache_layout import get_layerwise_reuse_config
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

from ..layout import GROUP_WIDTH, describe_cache_layouts, fused_history_capacity, index_groups, target_index_groups
from .backend import create_decode_cache
from .config import PDConfig
from .layout import BLOCK_SIZE
from .memory import CACHE_ALIGNMENT, PrefillSlab, allocate_layer
from .observation import notify, observed_call
from .runtime import PDAdapter, load_sdk


@dataclass(frozen=True)
class _DraftWriteProof:
    step: object
    frame: object
    requests: tuple[str, ...]
    slots: torch.Tensor
    blocks: dict[int, frozenset[int]]


class PDKVModelRunner(NPUModelRunner):
    pd_request_observer = None
    _pd_prefill_step = None
    _pd_check_prefill_writes = False
    _pd_contiguous_slab = False
    _pd_source_reuse = False
    _pd_idle_dummy = False
    _pd_allow_idle_dummy = False
    _pd_allow_idle_graph = False
    _pd_prefill_trace = None
    _pd_draft_source_gid = None
    _pd_draft_write_proof = None
    _pd_prefix_enabled = False
    _pd_lmcache = False
    _pd_prefix_step_tokens = None
    _pd_join_prefetch = None
    _pd_decode_access = None
    _pd_mtp_step = None
    _pd_mtp_stats = None
    _pd_mtp_graph = None
    _replay_placeholder_id = None

    def _pd_connector(self):
        """Use the KVAF child for PD hooks and the whole group for vLLM lifecycle calls."""
        group = get_kv_transfer_group()
        return group.pd_connector if self._pd_lmcache else group

    def __init__(self, vllm_config, device):
        self.pd_config = PDConfig.from_vllm(vllm_config)
        self._pd_lmcache = self.pd_config.enable_prefill_lmcache
        if self.pd_config.optimize_replay_graph and self.pd_config.decode_lock_log_interval:
            self._pd_replay_modes = set()
        if self.pd_config.first_token_sparse_get:
            from vllm.v1.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID

            self._replay_placeholder_id = PLACEHOLDER_TOKEN_ID
        self.pd_memories = {}
        self.pd_diagnostics = None
        self._pd_indexer_names = {}
        super().__init__(vllm_config, device)
        producer = vllm_config.kv_transfer_config.is_kv_producer
        self._pd_contiguous_slab = producer and self.pd_config.push_contiguous_slab
        self._pd_prefix_enabled = producer and vllm_config.cache_config.enable_prefix_caching
        if self._pd_prefix_enabled:
            self.drafter._fallback_next_token_ids = self._pd_prefix_fallback_next_token_ids
        if self.ascend_config.kvaf_config.enabled == producer:
            raise ValueError("P requires kvaf_config.enabled=false; D requires enabled=true")
        if self.ascend_config.sparse_kv_offload_config.enabled or self.ascend_config.kvpp_config.size != 1:
            raise ValueError("PD KVAF cannot combine local-CPU offload or KVPP with remote DDR")
        # Own the temporary config view; never change the process-wide native
        # AscendConfig used by attention or another Connector.
        self.ascend_config = copy(self.ascend_config)
        if self.pd_config.optimize_mtp_step and self.use_async_spec_decode:
            from .mtp_step import UniformMTPStep

            self._pd_mtp_step = UniformMTPStep(self.max_num_reqs, self.num_spec_tokens, self.device)
        self._pd_check_prefill_writes = (
            producer
            and (not self.pd_config.source_tp0_only or self.tp_rank == 0)
            and self.model_config.hf_config.model_type == "glm_moe_dsa"
            and not self.model_config.is_hybrid
            and not self.use_compress
            and not self.use_dcp
            and not self.ascend_config.enable_dsa_cp
            and not self.ascend_config.c8_enable_reshape_optim
        )
        self._pd_source_reuse = self._pd_check_prefill_writes and self.pd_config.optimize_source_reuse

    def _initialize_kvaf_cache_state(self):
        if not self.ascend_config.kvaf_config.enabled or self.kvaf_cache_state is not None:
            return
        specs = getattr(self, "kv_cache_spec", None) or self.get_kv_cache_spec()
        drafts = frozenset(getattr(self.drafter, "attn_layer_names", ()))
        targets = tuple(
            name
            for name, spec in specs.items()
            if name not in drafts and not hasattr(spec, "sfa_dcp_replicated_indexer_size")
        )
        config = self.ascend_config.kvaf_config
        hbm_groups = None
        if config.hbm_group_size == GROUP_WIDTH:
            # Match the checkpoint's native index sharing boundaries. A partial
            # run stays per layer, even next to another incomplete run.
            hbm_groups = index_groups(targets, self.compilation_config.static_forward_context)
            if not any(len(group) == GROUP_WIDTH for group in hbm_groups):
                raise ValueError("hbm_group_size=4 requires a complete native four-layer Target group")
        fused_history = (
            fused_history_capacity(self.model_config.max_model_len) if config.decode_backend == "li_fetch" else 0
        )
        if fused_history:
            # A custom launcher may still source a 512K KVIP environment.
            # Fail before any long-context HBM allocations on the worker.
            from kvip.adapters.vllm import lifetch_v2

            if fused_history > getattr(lifetch_v2, "MAX_HISTORY_TOKENS", 1 << 19):
                raise ValueError(
                    f"PD LIFetchV2 needs {fused_history} history tokens. "
                    f"Rebuild D with the pinned KVIP and check the loaded adapter at {lifetch_v2.__file__}"
                )
        self.kvaf_cache_state = create_decode_cache(
            targets,
            self.max_num_reqs,
            self.max_num_tokens,
            self.model_config.max_model_len,
            self.device,
            num_spec_tokens=self.num_spec_tokens,
            hot_tokens=config.hot_tokens,
            fused_history=fused_history,
            hbm_groups=hbm_groups,
            resident_threshold=min(config.resident_threshold, self.model_config.max_model_len),
            tail_tokens=config.abc_tokens(1 + self.num_spec_tokens),
            put_interval_steps=config.put_interval_steps,
            first_token_sparse_get=self.pd_config.first_token_sparse_get,
            optimize_decode_replay=self.pd_config.optimize_decode_replay,
            optimize_replay_graph=self.pd_config.optimize_replay_graph,
            optimize_resident_replay_graph=self.pd_config.optimize_resident_replay_graph,
            optimize_short_resident_replay=self.pd_config.optimize_short_resident_replay,
            optimize_replay_directory=self.pd_config.optimize_replay_directory,
            optimize_decode_metadata=self.pd_config.optimize_decode_metadata,
            optimize_decode_metadata_delta=self.pd_config.optimize_decode_metadata_delta,
            optimize_decode_incremental=self.pd_config.optimize_decode_incremental,
            optimize_mtp_replay_launch=self.pd_config.optimize_mtp_replay_launch,
            optimize_mtp_continuity=self.pd_config.optimize_mtp_continuity,
        )
        if self.pd_config.optimize_put_stagger:
            self.kvaf_cache_state.policy.configure_put_stagger(
                self.pd_config.put_stagger_groups, self.dp_rank, self.dp_size
            )
        if isinstance(config.hot_tokens, tuple) and hbm_groups is not None:
            if self.kvaf_cache_state.hbm_groups != target_index_groups(self.model_config.hf_text_config):
                raise ValueError("PD Target HBM groups differ from the scheduler's TopK layout")
        if self.pd_config.optimize_decode_metadata:
            logging.getLogger("vllm").info(
                "KVAF PD optimize_decode_metadata=True fixed_slots=%s resident_threshold=%d paged_reuse=%s "
                "optimize_decode_metadata_delta=%s optimize_decode_incremental=%s",
                not config.resident_threshold,
                config.resident_threshold,
                bool(config.resident_threshold),
                self.pd_config.optimize_decode_metadata_delta,
                self.pd_config.optimize_decode_incremental,
            )
        if fused_history:
            import acl

            soc = acl.get_soc_name()
            if not soc:
                raise RuntimeError("KVAF LIFetch: ACL could not query the active SoC name")
            self.kvaf_cache_state.policy.initialize_fused_workspace(
                config, torch.npu.current_device(), soc, index_heads=self.model_config.hf_text_config.index_n_heads
            )
        self.kvaf_target_layer_names = set(targets)
        if config.profile_runtime:
            self._profile_kvaf_runtime(specs)

    def _create_kvaf_adapter(self, layouts, *, profile_specs=None):
        policy = self.kvaf_cache_state.policy
        # Count all receive arenas, including MTP, before their HBM allocation.
        receive_layers = len(self.pd_memories)
        if profile_specs is not None:
            receive_layers = sum(
                not hasattr(spec, "sfa_dcp_replicated_indexer_size") for spec in profile_specs.values()
            )
        return PDAdapter(
            self.ascend_config.kvaf_config,
            torch.npu.current_device(),
            layouts,
            groups=self.kvaf_cache_state.groups,
            max_get_requests=max(policy.indices.numel(), policy.context_indices.numel()),
            log_dir=self.ascend_config.ascend_log_path,
            tp_rank=self.tp_rank,
            dp_rank=self.dp_rank,
            initialization_coordinator=self.pd_config.initialization_coordinator,
            initialization_timeout=self.pd_config.timeout,
            receive_layers=receive_layers,
            cross_layer_pull=self.pd_config.cross_layer_pull,
            npu_hbm_push=self.pd_config.npu_hbm_push,
            optimize_pd_recovery_get=self.pd_config.optimize_pd_recovery_get,
            cpu_eid=self.pd_config.eids(
                current_platform.visible_device_id_to_physical_device_id(torch.npu.current_device())
            )[0],
        )

    def _allocate_kv_cache_tensors(self, kv_cache_config):
        specs = self._get_layer_kv_cache_specs(kv_cache_config)
        context = self.compilation_config.static_forward_context
        groups = {
            name: index for index, group in enumerate(kv_cache_config.kv_cache_groups) for name in group.layer_names
        }
        if any(spec.block_size != 128 for spec in specs.values()):
            raise ValueError("PD KVAF requires 128-token blocks")
        # Cache aliasing/layerwise reuse requires storage-slot arbitration. This
        # PD layout deliberately registers each real layer independently.
        transfer = self.vllm_config.kv_transfer_config
        if get_layerwise_reuse_config(transfer) is not None:
            raise ValueError("disable layerwise cache aliasing for PD KVAF")
        if self.kvaf_cache_state is not None:
            # Profiling already charged this capacity. Drop its placeholder
            # before allocating the final arenas, avoiding a second full pool
            # at the peak of a production-sized initialization.
            self.kvaf_cache_state.storage.pop("pd_receive_reservation", None)
        layers, covered = {}, set()
        drafts = frozenset(getattr(self.drafter, "attn_layer_names", ()))
        if transfer.is_kv_producer and self.vllm_config.speculative_config.num_speculative_tokens == 1:
            draft_kv_layers = sum(
                name in drafts for name, spec in specs.items() if not hasattr(spec, "sfa_dcp_replicated_indexer_size")
            )
            if draft_kv_layers != 1:
                raise ValueError("PD P MTP1 requires one packed C8 MTP attention layer")
        for name, spec in specs.items():
            if hasattr(spec, "sfa_dcp_replicated_indexer_size"):
                continue
            if spec.page_size_bytes != 128 * 656:
                raise ValueError(f"{name}: PD requires packed 656-byte C8 main KV")
            owner = context[name].impl
            # Ownership follows the allocated k_cache, including a checkpoint
            # indexer whose top-k work is currently skipped at runtime.
            indexer = getattr(owner, "indexer", None)
            indexer_name = indexer.k_cache.prefix if indexer is not None else None
            self._pd_indexer_names[name] = indexer_name
            plane_groups = {"main": groups[name]}
            if indexer_name is not None:
                indexer_spec = specs[indexer_name]
                if indexer_spec.page_size_bytes != 128 * (128 + 4) or indexer.num_cache_tensors != 2:
                    raise ValueError("PD requires C8 indexer with 128-byte keys and four-byte scale")
                plane_groups.update(indexer=groups[indexer_name], scale=groups[indexer_name])
                if indexer_name in covered:
                    raise ValueError("one indexer allocation cannot have multiple PD layer owners")
                covered.add(indexer_name)
            layers[name] = plane_groups
            covered.add(name)
        if covered != specs.keys():
            raise ValueError(f"unowned PD cache specs: {specs.keys() - covered}")

        allocate = partial(self._allocate_int8_cache_tensor, alignment=CACHE_ALIGNMENT)
        slab = None
        if self._pd_contiguous_slab:
            targets = {name: planes for name, planes in layers.items() if name not in drafts}
            slab = PrefillSlab(
                targets,
                kv_cache_config.num_blocks,
                allocate,
                cpu_pull_batch_layers=self.pd_config.cpu_pull_batch_layers,
            )
        raw = {}
        for name, plane_groups in layers.items():
            indexer_name = self._pd_indexer_names[name]
            offload = name in self.kvaf_target_layer_names
            memory = allocate_layer(
                self.max_num_reqs if offload else kv_cache_config.num_blocks,
                kv_cache_config.num_blocks if indexer_name else 0,
                device=self.device,
                groups=plane_groups,
                offload_main=name not in drafts,
                allocator=partial(slab.view, name) if slab is not None and name not in drafts else allocate,
            )
            if slab is not None and name not in drafts and self.pd_config.cpu_pull_batch_layers > 1:
                memory.cpu_tensor = slab.cpu_view(name)
            memory.describe(name)  # Check the actual storage before registration.
            self.pd_memories[name] = memory
            main = memory.planes["main"].view(-1)
            if offload:
                main = self.kvaf_cache_state.policy.hot[self.kvaf_cache_state.indices[name]].view(-1)
            raw[name] = (main,)
            if indexer_name is not None:
                raw[indexer_name] = (memory.planes["indexer"].view(-1), memory.planes["scale"].view(-1))
        self.hybrid_with_attn_and_mamba = False
        return raw

    def _reshape_kv_cache_tensors(self, *args, **kwargs):
        caches = super()._reshape_kv_cache_tensors(*args, **kwargs)
        for name, memory in self.pd_memories.items():
            if name not in self.kvaf_target_layer_names:
                if len(caches[name]) != 1:
                    raise ValueError("PD main cache must remain one packed C8 view")
                memory.planes["main"] = caches[name][0]
            indexer_name = self._pd_indexer_names[name]
            if indexer_name is not None:
                memory.planes["indexer"], memory.planes["scale"] = caches[indexer_name]
            memory.describe(name)  # Validate final native views, including typed scale strides.
        self._pd_bound_caches = caches
        return caches

    def initialize_kv_cache(self, kv_cache_config, kv_cache_allocation_context=None):
        config = self.ascend_config.kvaf_config
        # Keep native allocation/binding/attention setup, replacing only its
        # hard-coded non-PD adapter creation with our external Backend below.
        if config.logical_history_to_target_ratio:
            maximum_blocks, blocks_per_page = self.kvaf_hbm_pool_plan
            if kv_cache_config.num_blocks > maximum_blocks:
                raise ValueError("PD auxiliary block override exceeds the shared HBM budget")
            usable_pages = (kv_cache_config.num_blocks - 1) // blocks_per_page
            policy = self.kvaf_cache_state.policy
            resident_pages = (policy.resident_threshold + self.num_spec_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
            required = max(policy.slot_capacity // BLOCK_SIZE, resident_pages)
            if usable_pages < required:
                raise ValueError(f"PD HBM pool needs at least {required} Target pages; available={usable_pages}")
            self._allocate_kvaf_target_pool(usable_pages, kv_cache_config.num_blocks)
        self.ascend_config.kvaf_config = replace(config, enabled=False, logical_history_to_target_ratio=0)
        try:
            super().initialize_kv_cache(kv_cache_config, kv_cache_allocation_context)
        finally:
            self.ascend_config.kvaf_config = config
        connector = self._pd_connector()
        if not hasattr(connector, "bind_pd_backend"):
            raise ValueError("PD Worker requires the independent PDKVoffloadConnector")
        self._initialize_pd_draft_overlap(kv_cache_config)
        if self.pd_config.optimize_idle_source_reuse and self._pd_check_prefill_writes:
            logging.getLogger("vllm").info(
                "KVAF PD idle source reuse: eager=%s full_graph=%s drafter=%s",
                self._pd_allow_idle_dummy,
                self._pd_allow_idle_graph,
                type(self.drafter).__name__,
            )
        if self.pd_config.optimize_mtp_launch:
            from .mtp_launch import BatchedMTPLaunch

            self.drafter.prepare_draft_steps = BatchedMTPLaunch(
                self.drafter, pipeline=self.pd_config.optimize_mtp_pipeline
            )
            if self.pd_config.decode_lock_log_interval and (
                self.pd_config.optimize_mtp_replay_launch
                or self.pd_config.optimize_mtp_continuity
                or self.pd_config.optimize_decode_buffers
            ):
                from .decode_access import MTPLaunchStats

                self._pd_mtp_stats = MTPLaunchStats(
                    self.pd_config.decode_lock_log_interval, self.dp_rank, self.tp_rank, logging.getLogger("vllm")
                )
        runtime = None
        if config.enabled:
            caches = self._pd_bound_caches
            layouts = describe_cache_layouts(
                caches,
                self.kv_cache_config,
                getattr(self.drafter, "attn_layer_names", ()),
                layer_specs=self._get_layer_kv_cache_specs(self.kv_cache_config),
                separate_targets=config.hbm_group_size == GROUP_WIDTH,
            )
            self.kvaf_aux_caches = [cache for name, cache in caches.items() if name not in self.kvaf_target_layer_names]
            policy = self.kvaf_cache_state.policy
            self._bind_kvaf_adapter(layouts, caches)
            feedback = self.kvaf_adapter.writer.feedback
            feedback.bind_device_pool(self.kvaf_cache_state)
            context = self.compilation_config.static_forward_context
            if config.decode_backend == "li_fetch":
                feedback.bind(context, indexed_impls=policy.bind_index_owners(context))
                policy.bind_fused_decode(config)
                if self.pd_config.optimize_pd_recovery_get:
                    logging.getLogger("vllm").info(
                        "KVAF PD optimize_pd_recovery_get=True recovery_backend=gather_read shared_prefetch_stream=%s",
                        config.decode_prefetch_second_layer,
                    )
            else:
                feedback.bind(context)
                if policy.resident_threshold:
                    policy.verify_resident_lidu()
            if self.pd_config.optimize_mtp_continuity or self.pd_config.optimize_decode_buffers:
                feedback.configure_decode_feedback(
                    optimize_mtp_continuity=self.pd_config.optimize_mtp_continuity,
                    optimize_decode_buffers=self.pd_config.optimize_decode_buffers,
                )
            if config.decode_prefetch_second_layer:
                self._pd_join_prefetch = policy._join_prefetch
            if self.pd_config.optimize_mtp_multistep_graph:
                from .mtp_graph import MTPGraph

                # Check that the selected MTP layer remained HBM-only after
                # all Target hot-cache and index-owner bindings are final.
                self._pd_mtp_graph = MTPGraph.create(self.drafter)
            runtime = self.kvaf_adapter.runtimes[656, 128]
            runtime.compute_done = torch.npu.Event()
            runtime.compute_done.record()
        # Inactive TP ranks still execute every native forward/cache write and
        # report local completion, but never load or initialize the KVAF SDK.
        sdk = None
        if not (self.pd_config.source_tp0_only and self.is_kv_producer and self.tp_rank != 0):
            sdk = load_sdk(
                config.build_dir,
                cross_layer_pull=self.pd_config.cross_layer_pull,
                npu_hbm_push=self.pd_config.npu_hbm_push,
            )
        connector.bind_pd_backend(
            sdk=sdk,
            runtime=runtime,
            memories=self.pd_memories,
            writer=self.kvaf_adapter.writer if self.kvaf_adapter is not None else None,
            pool=self.kvaf_cache_state,
            draft_limit=self.effective_drafter_max_model_len,
            prefill_overlap=self._pd_check_prefill_writes,
        )
        if config.enabled:
            self._log_pd_cache_layout()
        self.pd_request_observer = getattr(connector, "request_observer", None)
        if self.is_kv_producer and self.pd_request_observer is not None:
            self.pd_request_observer.bind_model(self.model)
            self._pd_prefill_trace = getattr(self.pd_request_observer, "prefill_trace", None)
        self.pd_diagnostics = connector.diagnostics
        self._pd_decode_access = connector.decode_access
        if self.pd_diagnostics:
            wrapped = set()
            for name in self.pd_memories:
                indexer = getattr(self.compilation_config.static_forward_context[name].impl, "indexer", None)
                if indexer is not None and id(indexer) not in wrapped:
                    self.pd_diagnostics.decorate_indexer(indexer, name, draft=not self.pd_memories[name].offload_main)
                    wrapped.add(id(indexer))

    @staticmethod
    def _kvaf_cache_region(tensor: torch.Tensor) -> tuple[int, int]:
        # PD packs disjoint main, index and scale views in one allocation.
        # Count their payloads separately, excluding receive buffers and padding.
        return tensor.data_ptr(), tensor.nbytes

    def _log_pd_cache_layout(self) -> None:
        from ..prefix_cache import Capacity

        capacity = Capacity.from_writer(self.kvaf_adapter.writer)
        length = self.model_config.max_model_len
        # Match DDRAdmission for a full prompt. D has no prefix archive or
        # speculative DDR pages. Resident prompts use DDR only for staging.
        if length <= capacity.resident_threshold:
            ddr_pages = 0 if self.pd_config.optimize_resident_direct_push else length // BLOCK_SIZE
        elif length < BLOCK_SIZE:
            ddr_pages = 0
        else:
            ddr_pages = (length + BLOCK_SIZE - 1) // BLOCK_SIZE
        self._log_kvaf_cache_layout(capacity, ddr_per_request=ddr_pages)

    def _initialize_pd_draft_overlap(self, kv_cache_config):
        self._pd_allow_idle_graph = False
        if not self._pd_check_prefill_writes:
            return
        speculative = self.vllm_config.speculative_config
        if (
            speculative.num_speculative_tokens != 1
            or speculative.enforce_eager is not True
            or self.drafter.use_cuda_graph
        ):
            return

        from vllm_ascend.attention.indexer import AscendSFAIndexerMetadataBuilder
        from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendSFAMetadataBuilder
        from vllm_ascend.spec_decode.eagle_proposer import AscendEagleProposer

        builders = (AscendSFAMetadataBuilder, AscendSFAIndexerMetadataBuilder)
        draft_layers = [name for name, memory in self.pd_memories.items() if not memory.offload_main]
        if (
            len(draft_layers) != 1
            or type(self.compilation_config.static_forward_context[draft_layers[0]].impl) is not AscendSFAImpl
            or type(self.drafter) is not AscendEagleProposer
            or self.drafter.method != "mtp"
            or self.drafter.needs_extra_input_slots
            or getattr(self, "dcp_manager", None) is not None
            or any(type(group.get_metadata_builder()) not in builders for group in self.drafter.draft_attn_groups)
        ):
            return

        # Match the native proposer's slot mapping, which uses its first
        # draft attention layer, including layouts with a split indexer.
        first_layer = self.drafter.attn_layer_names[0]
        self._pd_draft_source_gid = next(
            (gid for gid, group in enumerate(kv_cache_config.kv_cache_groups) if first_layer in group.layer_names),
            None,
        )
        self._pd_draft_plane_groups = frozenset(self.pd_memories[draft_layers[0]].groups.values())
        if self._pd_source_reuse and self._pd_draft_source_gid is not None:
            context = self.compilation_config.static_forward_context
            self._pd_allow_idle_dummy = all(type(context[name].impl) is AscendSFAImpl for name in self.pd_memories)
            if self._pd_allow_idle_dummy and self.pd_config.optimize_idle_source_reuse:
                # Only these native builders preserve the padded slot mapping.
                # Validate the complete set once, before graph capture.
                self._pd_allow_idle_graph = (
                    len(self.attn_groups) == len(kv_cache_config.kv_cache_groups)
                    and all(self.attn_groups)
                    and all(
                        type(group.get_metadata_builder()) in builders
                        for groups in self.attn_groups
                        for group in groups
                    )
                )

    def _run_pd_compute(self, operation, *args, pd_decode_step=None, pd_sampling=False, **kwargs):
        diagnostics = getattr(self, "pd_diagnostics", None)
        if diagnostics:
            if args and hasattr(args[0], "num_scheduled_tokens"):
                diagnostics.context = tuple(args[0].num_scheduled_tokens)
                diagnostics.draft_skipped = False
            else:
                diagnostics.context = tuple(getattr(getattr(self, "input_batch", None), "req_ids", ()))
        if self.kvaf_adapter is None:
            return operation(*args, **kwargs)
        runtime = self.kvaf_adapter.runtimes[656, 128]
        admission = runtime.npu_pull_admission
        if admission is not None:
            if pd_sampling and self.execute_model_state is not None:
                pd_decode_step = self.execute_model_state.scheduler_output
            if pd_decode_step is None or not pd_decode_step.total_num_scheduled_tokens:
                admission = None
        sample_pending = False
        access = self._pd_decode_access
        lock = (
            runtime.lock if access is None else access.section("sample_mtp" if pd_sampling else "target", compute=True)
        )
        if admission is not None:
            admission.begin_decode()
        with lock:
            try:
                if runtime.failure is not None:
                    raise RuntimeError("PD Runtime has an unresolved transfer") from runtime.failure
                if pd_sampling and self._pd_mtp_stats is not None and self.execute_model_state is not None:
                    self._pd_mtp_stats.begin_sample(bool(self.kvaf_cache_state.policy.replay_rows))
                try:
                    result = operation(*args, **kwargs)
                finally:
                    # An exceptional forward may have issued prefetch without
                    # reaching its consuming layer. Enqueue its join before
                    # the Runtime fence used by receive/retirement.
                    if access is not None and access.priority:
                        access.record_compute(self._pd_join_prefetch)
                    else:
                        if self._pd_join_prefetch is not None:
                            self._pd_join_prefetch()
                        runtime.compute_done.record()
                if admission is not None and not pd_sampling:
                    sample_pending = result is None and self.execute_model_state is not None
                if self._pd_mtp_stats is not None and not pd_sampling and self.execute_model_state is not None:
                    self._pd_mtp_stats.end_target()
                return result
            finally:
                if admission is not None:
                    admission.end_decode(sample_pending=sample_pending)

    def _prepare_input_ids(self, scheduler_output, num_reqs, total_num_scheduled_tokens, cu_num_tokens):
        if (
            self._pd_mtp_step is not None
            and not self.with_prefill
            and self._pd_mtp_step.try_pack_inputs(
                self, scheduler_output, num_reqs, total_num_scheduled_tokens, cu_num_tokens
            )
        ):
            if self.pd_diagnostics:
                self.pd_diagnostics.emit("MTP_STEP_INPUTS", "first", rows=num_reqs, drafts=self.num_spec_tokens)
            return
        super()._prepare_input_ids(scheduler_output, num_reqs, total_num_scheduled_tokens, cu_num_tokens)

    def _calc_spec_decode_metadata(self, num_draft_tokens, cu_num_scheduled_tokens):
        if self._pd_mtp_step is not None and not self.with_prefill:
            metadata = self._pd_mtp_step.metadata(self.input_ids.gpu, num_draft_tokens, cu_num_scheduled_tokens)
            if metadata is not None:
                if self.pd_diagnostics:
                    self.pd_diagnostics.emit(
                        "MTP_STEP_METADATA", "first", rows=len(num_draft_tokens), drafts=self.num_spec_tokens
                    )
                return metadata
        return super()._calc_spec_decode_metadata(num_draft_tokens, cu_num_scheduled_tokens)

    def _update_states(self, scheduler_output):
        if self.is_kv_producer or not self.pd_config.optimize_decode_replay:
            return super()._update_states(scheduler_output)
        if scheduler_output.preempted_req_ids:
            # Page-bound requests are released by handle_preemptions before
            # rebinding. Fixed-slot D has no such metadata, but owns ABC too.
            if not self.kvaf_cache_state.policy.resident_threshold:
                self.kvaf_adapter.writer.release_requests(scheduler_output.preempted_req_ids)
        corrections = super()._update_states(scheduler_output)
        # Snapshot the restored history once. Later Decode steps grow
        # num_tokens, and scheduled draft placeholders are not history.
        for req_id in scheduler_output.scheduled_cached_reqs.resumed_req_ids:
            self.kvaf_cache_state.policy.replay_ends[req_id] = self.requests[req_id].num_tokens
        return corrections

    def _kvaf_allow_input_overlap(self, num_reqs: int) -> bool:
        if self.is_kv_producer or not self.pd_config.optimize_pd_decode_pipeline:
            return False
        # The base runner already excludes prompt rows, including first-token
        # replay. A resumed request can also be replaying generated history.
        if not self.pd_config.optimize_decode_replay:
            return True
        ends = self.kvaf_cache_state.policy.replay_ends
        return not ends or all(
            self.requests[req_id].num_computed_tokens >= ends.get(req_id, 0)
            for req_id in self.input_batch.req_ids[:num_reqs]
        )

    def _kvaf_can_replay_as_decode(self, num_reqs, num_tokens, max_query_len):
        if not self.pd_config.optimize_replay_graph or self.with_prefill:
            return False
        policy = self.kvaf_cache_state.policy
        # Preserve the scheduler's actual verifier rows. A one-token or
        # truncated replay cannot be widened by padding the batch as a whole.
        if not num_reqs or max_query_len != policy.query_width or num_tokens != num_reqs * policy.query_width:
            return False
        return all(policy.can_graph_decode(req_id) for req_id in self.input_batch.req_ids[:num_reqs])

    def _determine_batch_execution_and_padding(self, *args, **kwargs):
        # Vote before native DP coordination. Dummy/capture calls supply
        # force_uniform_decode and have no real request history to inspect.
        replay = False
        if (
            not self.is_kv_producer
            and self.pd_config.optimize_decode_replay
            and kwargs.get("count_kvaf_round")
            # Overlapped inputs are already proven steady Decode. The writer
            # binds those requests only inside the pending DP collective.
            and kwargs.get("prepare_kvaf") is None
            and kwargs.get("force_uniform_decode") is None
            and not kwargs.get("force_eager")
        ):
            policy = self.kvaf_cache_state.policy
            replay = any(
                self.requests[req_id].num_computed_tokens < policy.prefill_end(req_id)
                for req_id in self.input_batch.req_ids
            )
            kwargs["force_eager"] = replay and not self._kvaf_can_replay_as_decode(
                kwargs.get("num_reqs"), kwargs.get("num_tokens"), kwargs.get("max_num_scheduled_tokens")
            )
        result = super()._determine_batch_execution_and_padding(*args, **kwargs)
        if replay and self.pd_config.optimize_replay_graph and self.pd_config.decode_lock_log_interval:
            mode = result[0].name
            reason = "fallback" if kwargs["force_eager"] else "native_dispatch"
            resident = any(
                req_id not in policy.replay_ends
                and req_id in policy.receive_slots
                and self.requests[req_id].num_computed_tokens == self.requests[req_id].num_prompt_tokens - 1
                and (policy._hbm_binding(req_id) or (False,))[0]
                for req_id in self.input_batch.req_ids
            )
            key = mode, reason, resident
            if key not in self._pd_replay_modes:
                self._pd_replay_modes.add(key)
                logging.getLogger("vllm").info(
                    "KVAF_PD_REPLAY_GRAPH dp=%d mode=%s decision=%s rows=%d tokens=%d resident_replay=%s",
                    self.dp_rank,
                    mode,
                    reason,
                    kwargs["num_reqs"],
                    kwargs["num_tokens"],
                    resident,
                )
        return result

    def _sync_metadata_across_dp(self, num_tokens, is_draft_model=False, *args, **kwargs):
        sync = super()._sync_metadata_across_dp
        if self._pd_prefill_trace is None or is_draft_model or self.dp_size == 1:
            return sync(num_tokens, is_draft_model, *args, **kwargs)
        return observed_call(
            self._pd_prefill_trace, "P.dp_sync_wait", sync, num_tokens, is_draft_model, *args, **kwargs
        )

    def _prepare_inputs(self, *args, **kwargs):
        if self._pd_prefill_trace is None:
            return super()._prepare_inputs(*args, **kwargs)
        return observed_call(self._pd_prefill_trace, "P.input_prepare", super()._prepare_inputs, *args, **kwargs)

    def execute_model(self, scheduler_output, *args, **kwargs):
        if not self.is_kv_producer:
            placeholder_id = self._replay_placeholder_id
            if placeholder_id is not None:
                self.kvaf_cache_state.policy.first_token_padding = {
                    req_id: len(tokens)
                    for req_id, tokens in scheduler_output.scheduled_spec_decode_tokens.items()
                    if tokens and all(token == placeholder_id for token in tokens)
                }
            return self._run_pd_compute(
                super().execute_model, scheduler_output, *args, pd_decode_step=scheduler_output, **kwargs
            )
        if self._pd_draft_source_gid is not None:
            self._pd_draft_write_proof = None
        trace = self._pd_prefill_trace
        if trace is not None:
            notify(trace, "entry", step=scheduler_output)
        reason = self._pd_entry_barrier(scheduler_output)
        if reason:
            if trace is not None:
                notify(trace, "barrier", reason=reason)
            self._pd_connector().wait_for_pd_sources()
        elif scheduler_output.total_num_scheduled_tokens:
            self._pd_prefill_step = scheduler_output
        try:
            return self._run_pd_compute(super().execute_model, scheduler_output, *args, **kwargs)
        finally:
            self._pd_prefill_step = None

    def _pd_entry_barrier(self, step) -> str | None:
        """Fence bounded native updates or return the reason for a full drain."""
        if not self._pd_check_prefill_writes:
            return "untracked"
        update = step.new_block_ids_to_zero or step.kv_cache_block_copies
        if not self._pd_source_reuse and (not step.total_num_scheduled_tokens or update):
            return "cache_update" if update else "empty"
        if getattr(step, "block_table_updates", None):
            return "table_update"
        if step.preempted_req_ids or step.scheduled_cached_reqs.resumed_req_ids:
            return "preempt_or_resume"
        if step.scheduled_spec_decode_tokens or step.scheduled_encoder_inputs:
            return "spec_or_encoder"
        if update or not step.total_num_scheduled_tokens:
            # _update_states can mutate every plane before native metadata
            # binding. Never use the outgoing transfer range as a write set.
            destinations = set(step.new_block_ids_to_zero or ())
            destinations.update(getattr(op, "dst_block_id", None) for op in step.kv_cache_block_copies or ())
            if any(type(block) is not int or not 0 < block < self.kv_cache_config.num_blocks for block in destinations):
                return "unknown_destination"
            self._pd_connector().prepare_pd_cache_update(destinations)
        return None

    def _pd_prefill_write_blocks(self, num_tokens_padded, *, groups=None):
        # vLLM has applied the worker-side table updates and prepared the input
        # positions. Use these tables, not the Connector's outbound metadata.
        step = self._pd_prefill_step
        # Eager Target DP padding has slot -1 on every native attention
        # group. Project real tokens only. Draft still needs exact slot identity.
        actual = step.total_num_scheduled_tokens
        if not self.with_prefill or num_tokens_padded is None or num_tokens_padded < actual:
            return None
        if num_tokens_padded > actual and (not self._pd_source_reuse or groups is not None):
            return None
        batch = self.input_batch
        if self.use_async_spec_decode and self.valid_sampled_token_count_gpu is not None:
            # Only requests participating in the previous speculative step
            # can have device positions different from the CPU positions.
            previous = self.prev_positions.np[: batch.num_reqs]
            if (self.prev_num_draft_tokens.np[previous[previous >= 0]] > 0).any():
                return None

        token_ranges = []
        scheduled_tokens = 0
        for index, req_id in enumerate(batch.req_ids):
            start = int(batch.num_computed_tokens_cpu[index])
            count = step.num_scheduled_tokens[req_id]
            end = start + count
            if start < 0 or count <= 0 or end > batch.num_prompt_tokens[index]:
                return None
            token_ranges.append((start // BLOCK_SIZE, (end - 1) // BLOCK_SIZE + 1))
            scheduled_tokens += count
        if scheduled_tokens != actual:
            return None

        if groups is None:
            groups = {
                group for memory in self.pd_memories.values() if memory.offload_main for group in memory.groups.values()
            }
        written_blocks = {}
        for group in groups:
            table = batch.block_table[group]
            if table.physical_block_size != BLOCK_SIZE or table.use_hybrid_blocks or table.is_circular_group:
                return None
            blocks = set()
            for index, (first, stop) in enumerate(token_ranges):
                if stop > table.num_blocks_per_row[index]:
                    return None
                blocks.update(map(int, table.block_table.np[index, first:stop]))
            if not blocks or min(blocks) <= 0 or max(blocks) >= self.kv_cache_config.num_blocks:
                return None
            written_blocks[group] = blocks
        return written_blocks or None

    def _save_pd_draft_write_proof(self, connector, num_tokens):
        gid = self._pd_draft_source_gid
        frame = connector.pd_bound_frame()
        if frame is None:
            return
        projected = self._pd_prefill_write_blocks(num_tokens, groups=(gid,))
        if projected is None:
            return
        # Native Eagle MTP step 0 copies the same slot mapping into all
        # vanilla SFA/Indexer builders. Indexer masking can only remove slots.
        slots = self.input_batch.block_table[gid].slot_mapping.gpu[:num_tokens]
        blocks = frozenset(projected[gid])
        self._pd_draft_write_proof = _DraftWriteProof(
            self._pd_prefill_step,
            frame,
            tuple(self.input_batch.req_ids),
            slots,
            dict.fromkeys(self._pd_draft_plane_groups, blocks),
        )

    def _warmup_and_capture(self, desc, cudagraph_runtime_mode, *args, **kwargs):
        graph = self._pd_mtp_graph
        if graph is None or not graph.supports(desc, cudagraph_runtime_mode):
            return super()._warmup_and_capture(desc, cudagraph_runtime_mode, *args, **kwargs)
        # Scope the dummy hook to startup. Idle DP dummy calls during serving
        # must never capture a new graph or issue a draft KV write.
        self.drafter.prepare_dummy_draft_steps = partial(graph.dummy, desc)
        try:
            return super()._warmup_and_capture(desc, cudagraph_runtime_mode, *args, **kwargs)
        finally:
            self.drafter.prepare_dummy_draft_steps = None

    def _dummy_run(self, *args, **kwargs):
        if not self._pd_check_prefill_writes or not has_kv_transfer_group():
            return super()._dummy_run(*args, **kwargs)
        if self._pd_prefill_trace is not None:
            notify(self._pd_prefill_trace, "entry", step=None)
        # Only the native idle DP call. Capture, warmup and profiling keep
        # the entry fence. The actual graph mode is known after DP voting.
        if (
            self._pd_allow_idle_dummy
            and len(args) <= 1
            and kwargs.keys() <= {"num_tokens", "uniform_decode", "skip_gdn_state_update", "count_kvaf_round"}
            and kwargs.get("skip_gdn_state_update")
            and kwargs.get("count_kvaf_round")
        ):
            self._pd_idle_dummy = True
            try:
                return super()._dummy_run(*args, **kwargs)
            finally:
                self._pd_idle_dummy = False
        self._pd_connector().wait_for_pd_sources()
        return super()._dummy_run(*args, **kwargs)

    def _should_build_dummy_attn_metadata(self, force_attention=False, is_profile=False, cudagraph_runtime_mode=None):
        build = super()._should_build_dummy_attn_metadata(force_attention, is_profile, cudagraph_runtime_mode)
        # A dummy graph can overwrite reusable inputs even when Pull
        # admission and its diagnostics are both disabled.
        if (
            build
            and getattr(self, "kvaf_cache_state", None) is not None
            and (
                self.pd_config.optimize_decode_metadata
                or self.pd_config.optimize_resident_replay_graph
                or (self._pd_decode_access is not None and self.pd_config.optimize_cpu_pull_fence_elision)
            )
        ):
            self.kvaf_cache_state.policy.mask_dummy_cache_inputs()
        if self._pd_idle_dummy:
            # Without metadata, native SFA returns before touching KV. The
            # validated eager MTP1 proposer also runs without attention.
            connector = self._pd_connector()
            mode = getattr(cudagraph_runtime_mode, "name", None)
            # On runtime dummy replay the native v1 Runner invalidates every
            # group's slots (-1) before building FULL attention metadata.
            # Capture and forced attention never enter this idle path.
            masked = self._pd_allow_idle_graph and build and mode == "FULL" and not (force_attention or is_profile)
            if (not build and mode == "NONE") or masked:
                connector.prepare_pd_cache_update(())
            else:
                connector.wait_for_pd_sources()
        return build

    def sample_tokens(self, *args, **kwargs):
        proof = self._pd_draft_write_proof
        if proof is not None:
            state = self.execute_model_state
            if state is None or state.scheduler_output is not proof.step or state.spec_decode_metadata is not None:
                self._pd_draft_write_proof = None
            else:
                common = state.spec_decode_common_attn_metadata
                slots = common.slot_mapping if common is not None else None
                if (
                    slots is None
                    or common.num_actual_tokens != proof.slots.numel()
                    or common.num_reqs != len(proof.requests)
                    or slots.device != proof.slots.device
                    or slots.dtype != proof.slots.dtype
                    or slots.shape != proof.slots.shape
                    or slots.stride() != proof.slots.stride()
                    or slots.data_ptr() != proof.slots.data_ptr()
                ):
                    self._pd_draft_write_proof = None
        if self._pd_prefix_enabled:
            state = self.execute_model_state
            self._pd_prefix_step_tokens = None if state is None else state.scheduler_output.num_scheduled_tokens
        observe_mtp = self._pd_mtp_stats is not None and self.execute_model_state is not None
        try:
            result = self._run_pd_compute(super().sample_tokens, *args, pd_sampling=True, **kwargs)
        finally:
            if self._pd_prefix_enabled:
                self._pd_prefix_step_tokens = None
            if proof is not None:
                self._pd_draft_write_proof = None
        if observe_mtp:
            self._pd_mtp_stats.finish_sample()
        if self.is_kv_producer:
            self._pd_connector().finish_pd_forward()
        return result

    def _pd_prefix_fallback_next_token_ids(self, requests, input_batch):
        # Match the native unpadded MTP path at intermediate chunk boundaries.
        # Using the final prompt token there makes the draft KV depend on the
        # suffix and on the producing request's chunk sizes.
        scheduled = self._pd_prefix_step_tokens or {}
        token_ids = []
        for index, req_id in enumerate(input_batch.req_ids):
            request = requests[req_id]
            last_position = int(input_batch.num_tokens_no_spec[index]) - 1
            count = scheduled.get(req_id)
            if count is not None:
                last_position = min(request.num_computed_tokens + count, last_position)
            token_ids.append(request.get_token_id(last_position))
        return token_ids

    def _input_fits_in_drafter(self, common_attn_metadata):
        if self._pd_prefix_enabled and self.input_batch.num_reqs:
            # Near-limit prompts can reuse Target blocks whose draft planes
            # were never written. Keep those prompts on the native skip path
            # even in an intermediate chunk below the drafter limit.
            prompt_lengths = self.input_batch.num_prompt_tokens[: self.input_batch.num_reqs]
            if (prompt_lengths + self.num_spec_tokens > self.effective_drafter_max_model_len).all():
                return False
        return super()._input_fits_in_drafter(common_attn_metadata)

    def _model_forward(self, *args, **kwargs):
        diagnostics = getattr(self, "pd_diagnostics", None)
        if diagnostics or self._pd_prefill_step is not None:
            from vllm.forward_context import get_forward_context

            context = get_forward_context()
            mode = getattr(context.cudagraph_runtime_mode, "name", str(context.cudagraph_runtime_mode))
            if self._pd_prefill_step is not None:
                num_tokens = args[0] if args else kwargs.get("num_tokens_padded")
                blocks = self._pd_prefill_write_blocks(num_tokens) if mode == "NONE" else None
                connector = self._pd_connector()
                if self._pd_prefill_trace is not None and blocks is None:
                    notify(self._pd_prefill_trace, "barrier", reason="graph" if mode != "NONE" else "unknown_slots")
                connector.wait_for_pd_sources(blocks)
                if blocks is not None and self._pd_draft_source_gid is not None:
                    self._save_pd_draft_write_proof(connector, num_tokens)
        if diagnostics:
            for req in diagnostics.context:
                if diagnostics.active(req):
                    diagnostics.emit(
                        "MODEL_FORWARD",
                        (req, mode),
                        request=req,
                        graph_mode=mode,
                        num_tokens_padded=args[0] if args else kwargs.get("num_tokens_padded"),
                    )
        if self.pd_request_observer is None:
            result = super()._model_forward(*args, **kwargs)
        else:
            result = observed_call(
                self.pd_request_observer,
                "P.target_host_forward" if self.is_kv_producer else "D.target_host_forward",
                super()._model_forward,
                *args,
                context=dict(request_ids=tuple(self.input_batch.req_ids)),
                **kwargs,
            )
        if diagnostics:
            for req in diagnostics.context:
                if diagnostics.active(req):
                    diagnostics.emit("MODEL_FORWARD_DONE", (req, mode), request=req, graph_mode=mode)
        return result

    def _skip_drafting(self, *args, **kwargs):
        if getattr(self, "pd_diagnostics", None):
            self.pd_diagnostics.draft_skipped = True
        self._diagnose_drafting("MTP_SKIP")
        if self.is_kv_producer:
            connector = self._pd_connector()
            if self._pd_check_prefill_writes:
                connector.wait_for_pd_draft_sources()
            connector.skip_pd_drafting(self.effective_drafter_max_model_len)
        return super()._skip_drafting(*args, **kwargs)

    def propose_draft_token_ids(self, *args, **kwargs):
        connector = self._pd_connector() if self.is_kv_producer else None
        early_event = False
        before_forward = None
        if self._pd_check_prefill_writes:
            # Draft positions have a separate native slot mapping and their
            # caches have independent storage from the target layers.
            proof = self._pd_draft_write_proof
            self._pd_draft_write_proof = None
            if proof is None or tuple(self.input_batch.req_ids) != proof.requests:
                connector.wait_for_pd_draft_sources()
            else:

                def wait_for_draft_writes(num_input_tokens, num_tokens):
                    confirmed = (
                        num_input_tokens == num_tokens == proof.slots.numel()
                        and self.drafter.num_speculative_tokens == 1
                        and connector.pd_bound_frame() is proof.frame
                    )
                    connector.wait_for_pd_draft_sources(proof.blocks if confirmed else None)

                before_forward = wait_for_draft_writes
                self.drafter.before_draft_forward_callback = before_forward
            early_event = self._pd_draft_source_gid is not None and connector.begin_pd_draft_forward()
            if early_event:
                self.drafter.draft_forward_callback = connector.record_pd_draft_forward
        elif self._pd_mtp_stats is not None:
            self._pd_mtp_stats.begin_proposal()
            if self.drafter.before_draft_forward_callback is None:
                before_forward = self._pd_mtp_stats.before_forward
                self.drafter.before_draft_forward_callback = before_forward
        try:
            if self.pd_request_observer is None:
                result = super().propose_draft_token_ids(*args, **kwargs)
            else:
                result = observed_call(
                    self.pd_request_observer,
                    "P.mtp_host_propose" if self.is_kv_producer else "D.mtp_host_propose",
                    super().propose_draft_token_ids,
                    *args,
                    context=dict(request_ids=tuple(self.input_batch.req_ids)),
                    **kwargs,
                )
            self._diagnose_drafting("MTP_PROPOSE_DONE")
        except BaseException:
            if early_event:
                connector.abort_pd_draft_forward()
            raise
        finally:
            if before_forward is not None:
                self.drafter.before_draft_forward_callback = None
                if connector is not None:
                    connector.end_pd_draft_writes()
            if early_event:
                self.drafter.draft_forward_callback = None
        if connector is not None:
            # Captured MTP graphs may omit Python write hooks, just as target
            # graphs do. Only a successful real native proposal proves validity.
            connector.complete_pd_drafting()
        return result

    def _diagnose_drafting(self, event):
        diagnostics = getattr(self, "pd_diagnostics", None)
        if diagnostics:
            for req in diagnostics.context:
                if diagnostics.active(req):
                    diagnostics.emit(
                        event, req, request=req, tokens=self.num_spec_tokens, limit=self.effective_drafter_max_model_len
                    )

    def shutdown(self):
        if has_kv_transfer_group():
            get_kv_transfer_group().shutdown()
        super().shutdown()
