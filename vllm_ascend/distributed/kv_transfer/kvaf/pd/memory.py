# SPDX-License-Identifier: Apache-2.0
"""Disjoint PD layer views, optionally backed by one Prefill Target slab."""

import logging
import re
from dataclasses import dataclass
from typing import Any

from .layout import BLOCK_SIZE, PLANE_BYTES, LayerLayout

CACHE_ALIGNMENT = 2 * 1024 * 1024


def layer_order(name):
    """Use the same numeric layer order for the P slab and P/D Pull lanes."""
    return tuple(int(part) if part.isdecimal() else part for part in re.split(r"(\d+)", name)), name


class PrefillSlab:
    """Initialization-only allocator. Layer views retain the shared Target storage."""

    def __init__(self, targets, num_blocks, allocator, *, cpu_pull_batch_layers=1):
        import torch

        if not targets or type(num_blocks) is not int or num_blocks <= 0:
            raise ValueError("P contiguous slab requires Target layers and a positive block count")
        self._ranges = {}
        total = padding = 0
        names = sorted(targets, key=layer_order) if cpu_pull_batch_layers > 1 else targets
        for layer in names:
            groups = targets[layer]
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
        if cpu_pull_batch_layers > 1:
            # One zero-copy view per CPU MR. Include alignment gaps inside
            # the group only. DMA spans still cover payload bytes exclusively.
            self._cpu_views = {}
            for start in range(0, len(names), cpu_pull_batch_layers):
                group = names[start : start + cpu_pull_batch_layers]
                first, _ = self._ranges[group[0]]
                last, size = self._ranges[group[-1]]
                tensor = self._tensor.narrow(0, first, last + size - first)
                self._cpu_views.update(dict.fromkeys(group, tensor))
        logging.getLogger("vllm").info(
            "KVAF PD push_contiguous_slab=True target_layers=%d bytes=%d padding_bytes=%d", len(targets), total, padding
        )

    def view(self, layer, size):
        offset, expected = self._ranges[layer]
        if size != expected:
            raise ValueError(f"{layer}: expected {expected} bytes in P contiguous slab, got {size}")
        # Per-layer NPU Push keeps its own payload-only MR.
        return self._tensor.narrow(0, offset, size)

    def cpu_view(self, layer):
        return self._cpu_views[layer]


@dataclass
class LayerMemory:
    tensor: Any
    planes: dict[str, Any]
    groups: dict[str, int]
    offload_main: bool
    cpu_tensor: Any = None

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
