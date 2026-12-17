# SPDX-License-Identifier: Apache-2.0
"""Disjoint PD layer views, optionally backed by one Prefill Target slab."""

import logging
from dataclasses import dataclass
from typing import Any

from .layout import BLOCK_SIZE, PLANE_BYTES, LayerLayout

CACHE_ALIGNMENT = 2 * 1024 * 1024


class PrefillSlab:
    """Initialization-only allocator. Layer views retain the shared Target storage."""

    def __init__(self, targets, num_blocks, allocator):
        import torch

        if not targets or type(num_blocks) is not int or num_blocks <= 0:
            raise ValueError("P contiguous slab requires Target layers and a positive block count")
        self._ranges = {}
        total = padding = 0
        for layer, groups in targets.items():
            gap = -total % CACHE_ALIGNMENT
            padding += gap
            total += gap
            size = num_blocks * BLOCK_SIZE * sum(width for plane, width in PLANE_BYTES if plane in groups)
            self._ranges[layer] = total, size
            total += size
        self._tensor = allocator(total)
        if (
            self._tensor.dtype != torch.int8
            or self._tensor.shape != (total,)
            or not self._tensor.is_contiguous()
            or self._tensor.data_ptr() % CACHE_ALIGNMENT
        ):
            raise ValueError("P contiguous slab requires aligned, flat int8 storage")
        logging.getLogger("vllm").info(
            "KVAF PD push_contiguous_slab=True target_layers=%d bytes=%d padding_bytes=%d", len(targets), total, padding
        )

    def view(self, layer, size):
        offset, expected = self._ranges[layer]
        if size != expected:
            raise ValueError(f"{layer}: expected {expected} bytes in P contiguous slab, got {size}")
        # Register only the layer's payload. SDK offsets are relative to the
        # view's data_ptr(), so neither the slab offset nor padding is sent.
        return self._tensor.narrow(0, offset, size)


@dataclass
class LayerMemory:
    tensor: Any
    planes: dict[str, Any]
    groups: dict[str, int]
    offload_main: bool

    def describe(self, name):
        return LayerLayout.from_tensors(name, self.tensor, self.planes)

    def tables(self, block_ids, *, tail_slot=None, tokens=0):
        result = {plane: tuple(block_ids[group]) for plane, group in self.groups.items()}
        if tail_slot is not None:
            # Scheduler's virtual main block IDs remain untouched. Only the
            # ordinary receive pool uses a compact Backend-owned physical slot.
            result["main"] = (tail_slot,) * (tokens // BLOCK_SIZE + 1)
        return result


def allocate_layer(main_blocks, indexer_blocks, *, device, groups, offload_main, allocator=None):
    import torch

    counts = {"main": main_blocks}
    if indexer_blocks:
        counts.update(indexer=indexer_blocks, scale=indexer_blocks)
    if set(counts) != set(groups) or any(type(count) is not int or count <= 0 for count in counts.values()):
        raise ValueError("invalid C8 layer capacity/group ownership")
    size = sum(counts[name] * BLOCK_SIZE * width for name, width in PLANE_BYTES if name in counts)
    tensor = torch.empty(size, dtype=torch.int8, device=device) if allocator is None else allocator(size)
    planes, offset = {}, 0
    for name, width in PLANE_BYTES:
        if name in counts:
            length = counts[name] * BLOCK_SIZE * width
            planes[name] = tensor[offset : offset + length].view(counts[name], BLOCK_SIZE, width)
            offset += length
    return LayerMemory(tensor, planes, dict(groups), offload_main)
