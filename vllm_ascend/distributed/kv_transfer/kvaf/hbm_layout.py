# SPDX-License-Identifier: Apache-2.0
"""Keep resident KV layout independent of the DDR transfer groups."""

import torch

from .layout import BLOCK_SIZE, GROUP_WIDTH, TOKEN_BYTES

# ACLGraph, KVAF registrations and lazy runtime allocations happen after
# activation profiling. Reserve 4 GiB until Ascend can measure these costs
# in a disposable graph capture pass.
ACLGRAPH_STARTUP_HEADROOM_BYTES = 4 << 30


def reserve_kvaf_startup_memory(available_bytes: int, *, captures_graphs: bool) -> tuple[int, int]:
    reserve = ACLGRAPH_STARTUP_HEADROOM_BYTES if captures_graphs else 0
    if reserve and available_bytes <= reserve:
        raise ValueError(
            f"KVAF ACLGraph startup reserve requires {reserve} bytes; "
            f"only {available_bytes} bytes available before allocating KV pools"
        )
    return available_bytes - reserve, reserve


def plan_shared_hbm_pages(available_bytes, target_page_bytes, auxiliary_block_bytes, blocks_per_history_page, ratio):
    """Return usable Target pages and physical auxiliary blocks, including its guard."""
    auxiliary_per_target = blocks_per_history_page * ratio
    target_pages = max(0, available_bytes - auxiliary_block_bytes) // (
        target_page_bytes + auxiliary_per_target * auxiliary_block_bytes
    )
    return target_pages, 1 + target_pages * auxiliary_per_target


def history_token_budget(blocks, block_sizes, requests=0, lookahead=0):
    """Conservative total token budget across scheduler groups and page rounding."""
    if not block_sizes:
        return 0
    lo, hi = 0, blocks * min(block_sizes)
    while lo < hi:
        tokens = (lo + hi + 1) // 2
        needed = sum((tokens + requests * (lookahead + size - 1) + size - 1) // size for size in block_sizes)
        if needed <= blocks:
            lo = tokens
        else:
            hi = tokens - 1
    return lo


class HBMLayout:
    def __init__(self, storage_widths, groups, rows, put_capacity, device):
        self.storage_widths = tuple(storage_widths)
        layers = len(self.storage_widths)
        groups = tuple(tuple(group) for group in groups) if groups is not None else tuple((i,) for i in range(layers))
        if tuple(i for group in groups for i in group) != tuple(range(layers)):
            raise ValueError("HBM groups must partition DDR groups in model order")
        self.widths = [0] * layers
        self.offsets = [0] * layers
        self.owners = [0] * layers
        self.buffers = [None] * layers
        for group in groups:
            width = sum(self.storage_widths[i] for i in group)
            if width not in (1, GROUP_WIDTH) or (len(group) > 1 and any(self.storage_widths[i] != 1 for i in group)):
                raise ValueError("HBM groups require one original DDR group or four independent layers")
            buffer = torch.empty(
                (rows * width // BLOCK_SIZE, BLOCK_SIZE, 1, TOKEN_BYTES), dtype=torch.int8, device=device
            )
            buffer[0].zero_()
            offset = 0
            for i in group:
                self.widths[i], self.offsets[i], self.owners[i] = width, offset, group[0]
                self.buffers[i] = buffer
                offset += self.storage_widths[i]
        self.strides = tuple(width // stored for width, stored in zip(self.widths, self.storage_widths))
        self.layer_rows = [
            self.buffers[i].view(-1, self.widths[i] * TOKEN_BYTES)[
                :, self.offsets[i] * TOKEN_BYTES : (self.offsets[i] + stored) * TOKEN_BYTES
            ]
            for i, stored in enumerate(self.storage_widths)
        ]
        # A shifted contiguous output view encodes the layer offset for Get.
        # Only destination indices need scaling; no per-follower Add is needed.
        self.outputs = [
            self.buffers[i].view(torch.uint8).view(-1, stored * TOKEN_BYTES)[self.offsets[i] // stored :]
            for i, stored in enumerate(self.storage_widths)
        ]
        self.put_capacity = put_capacity
        self.put_buffer = None
        self.put_token_offsets = {}
        if any(stride > 1 for stride in self.strides):
            self.put_buffer = torch.empty((put_capacity, TOKEN_BYTES), dtype=torch.uint8, device=device)
            self.put_token_offsets = {
                stride: torch.arange(BLOCK_SIZE, dtype=torch.int64, device=device) * stride
                for stride in set(self.strides)
                if stride > 1
            }

    @property
    def nbytes(self):
        buffers = [buffer for i, buffer in enumerate(self.buffers) if self.owners[i] == i]
        if self.put_buffer is not None:
            buffers.append(self.put_buffer)
        return sum(t.numel() * t.element_size() for t in (*buffers, *self.put_token_offsets.values()))

    def get_target(self, layer, shared_registration):
        if shared_registration:
            # Gather leases can share a covering memory registration, so
            # always use the allocation base and encode the lane in indices.
            return self.outputs[self.owners[layer]], self.offsets[layer] // self.storage_widths[layer]
        return self.outputs[layer], 0

    def attention_indices(self, layer, slots, local_layer=0):
        width, offset = self.widths[layer], self.offsets[layer] + local_layer
        if width == 1:
            return slots
        scaled = slots * width
        if offset:
            scaled = scaled + offset
        return scaled.clamp_min(-1)

    def copy_slots(self, source, destination, count):
        for i, buffer in enumerate(self.buffers):
            if self.owners[i] == i:
                flat = buffer.view(-1, self.widths[i] * TOKEN_BYTES)
                flat[destination : destination + count].copy_(flat[source : source + count])

    def put_source(self, layer, offsets):
        stride = self.strides[layer]
        if stride == 1:
            return self.outputs[layer].view(-1), offsets
        rows = len(offsets) * BLOCK_SIZE
        if rows > self.put_capacity:
            raise ValueError("KVAF packed Put exceeds the preallocated block capacity")
        # Gather only selected layer/block rows from a contiguous source, not
        # .contiguous() on the full strided layer view. Put calls are serialized
        # and SDK BatchPut completes before this shared buffer can be reused.
        page_bases = torch.tensor(
            [offset // TOKEN_BYTES * stride + self.offsets[layer] for offset in offsets],
            dtype=torch.int64,
            device=self.buffers[layer].device,
        )
        indices = page_bases[:, None] + self.put_token_offsets[stride][None, :]
        packed = self.put_buffer[:rows]
        torch.index_select(self.buffers[layer].view(torch.uint8).view(-1, TOKEN_BYTES), 0, indices.view(-1), out=packed)
        return packed.view(-1), [i * BLOCK_SIZE * TOKEN_BYTES for i in range(len(offsets))]
