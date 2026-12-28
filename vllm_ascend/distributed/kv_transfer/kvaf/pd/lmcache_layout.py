# SPDX-License-Identifier: Apache-2.0
"""Zero-copy views of the Prefill C8 cache for LMCache-Ascend."""

import torch
from lmcache_ascend.v1.npu_connector import VLLMPagedMemNPUConnectorV2
from vllm.distributed.parallel_state import get_tp_group

from .layout import BLOCK_SIZE, PLANE_BYTES


class PrefillNPUConnector(VLLMPagedMemNPUConnectorV2):
    """Use Ascend's multi-plane transfer even for a single scheduler group."""

    _dense_prefix: torch.Tensor | None = None

    def _prepare_load_slots(self, kwargs):
        # A uniform vLLM group has one block table but two NPU layouts.
        # Ascend's single-group load supplies only slot_mapping. P rejects
        # holes, so the existing NPU slots also serve as the compacted slots.
        if self._dense_prefix is not None:
            slots = kwargs["slot_mapping"]
            if slots.numel() >= self._dense_prefix.numel():
                raise ValueError("LMCache Prefill slot mapping exceeds the model length")
            kwargs["slot_mappings_npu_by_group"] = (slots,)
            kwargs["slot_mappings_by_group"] = (slots,)
            kwargs["filtered_slot_mappings_npu"] = (slots,)
            kwargs["slot_valid_prefix_by_group"] = (self._dense_prefix,)

    def batched_to_gpu(self, memory_objs, starts, ends, **kwargs):
        # The runner can enqueue page zeroing / copies on the compute stream
        # before start_load_kv. Order the restore after these native writes.
        self.load_stream.wait_stream(torch.npu.current_stream())
        self._prepare_load_slots(kwargs)
        return super().batched_to_gpu(memory_objs, starts, ends, **kwargs)

    def batched_from_gpu(self, memory_objs, starts, ends, **kwargs):
        # The Ascend store path already supplies filtered slots and prefixes.
        if self._dense_prefix is not None:
            kwargs["slot_mappings_npu_by_group"] = (kwargs["slot_mapping_npu"],)
            kwargs["slot_mappings_by_group"] = (kwargs["slot_mapping"],)
        return super().batched_from_gpu(memory_objs, starts, ends, **kwargs)


class SharedPrefillNPUConnector(PrefillNPUConnector):
    """Ascend's sharded TP broadcast scatters each chunk directly on load_stream."""

    def to_gpu(self, memory_obj, start, end, **kwargs):
        # The broadcast path bypasses batched_to_gpu. Each rank must scatter
        # the payload using its own slots, including the Indexer scale plane.
        self._prepare_load_slots(kwargs)
        return super().to_gpu(memory_obj, start, end, **kwargs)


def _byte_views(name, entry, num_blocks):
    # PDKVModelRunner registers (packed_main,) and (indexer, scale) under
    # separate names. Preserve the byte representation including scale data.
    if not isinstance(entry, tuple) or len(entry) not in (1, 2):
        raise ValueError(f"{name}: expected packed PD main KV or an Indexer/Scale pair")
    planes = PLANE_BYTES[:1] if len(entry) == 1 else PLANE_BYTES[1:]
    views = []
    for (plane, width), tensor in zip(planes, entry, strict=True):
        if (
            tensor.shape[:2] != (num_blocks, BLOCK_SIZE)
            or not tensor.is_contiguous()
            or tensor.stride(0) * tensor.element_size() != BLOCK_SIZE * width
        ):
            raise ValueError(f"{name}: expected packed PD {plane} pages with {width} bytes per token")
        views.append(tensor.view(torch.uint8).view(num_blocks, BLOCK_SIZE, width))
    # The Ascend connector expects a bare 3D tensor for a single plane.
    return views[0] if len(views) == 1 else tuple(views)


def register_lmcache_caches(impl, kv_cache_config, kv_caches):
    """Register every native P cache, including MTP, without changing KVAF views."""
    engine = impl.lmcache_engine
    connector = engine.gpu_connector
    if not isinstance(connector, PrefillNPUConnector):
        raise RuntimeError("PD Prefix requires the LMCache-Ascend Prefill NPU connector")
    groups = kv_cache_config.kv_cache_groups
    names = [name for group in groups for name in group.layer_names]
    if not names or len(names) != len(kv_caches) or set(names) != kv_caches.keys():
        raise ValueError("Each PD Prefix cache entry must belong to exactly one scheduler group")
    shared = impl._vllm_config.parallel_config.tensor_parallel_size > 1
    if shared:
        tp = get_tp_group()
        meta = engine.metadata
        if not isinstance(connector, SharedPrefillNPUConnector) or not engine.save_only_first_rank:
            raise RuntimeError("Shared LMCache prefix requires the Ascend TP broadcast connector")
        if (
            meta.world_size != tp.world_size
            or meta.worker_id != tp.rank_in_group
            or meta.worker_id != torch.npu.current_device()
        ):
            raise RuntimeError(
                f"Invalid LMCache TP broadcast placement: worker={meta.worker_id} "
                f"TP rank={tp.rank_in_group} device={torch.npu.current_device()}"
            )
    # The broadcast carries group shapes and bytes, without layer names.
    # Use the scheduler's common order even if worker allocation order differs.
    order = names if shared else kv_caches
    views = {name: _byte_views(name, kv_caches[name], kv_cache_config.num_blocks) for name in order}
    if len(groups) == 1:
        # Upstream's single-group loader uploads slots to impl.device.
        # Select the actual P worker's cache device, including DP > 0.
        impl.device = kv_caches[names[0]][0].device
        # Force Ascend grouping before the host allocator is initialized.
        # Otherwise a 3D main entry first triggers CUDA-only layout discovery.
        connector.layout_hints["scheduler_group_by_flat_layer"] = (0,) * len(views)
        connector.ensure_kv_layer_groups(list(views.values()))
        connector._dense_prefix = torch.arange(
            impl._vllm_config.model_config.max_model_len + 1, dtype=torch.int32, device="cpu"
        )
    impl.register_kv_caches(views)
    if shared:
        # LMCacheManager can turn a post_init exception into local recompute.
        # A rank skipping a TP collective would leave its peers waiting.
        if not engine.is_healthy():
            raise RuntimeError(f"LMCache TP prefix initialization failed on rank {meta.worker_id}")
        if (engine.storage_manager is not None) != meta.is_first_rank():
            raise RuntimeError(f"Invalid LMCache pool ownership on rank {meta.worker_id}, only TP0 should store")
