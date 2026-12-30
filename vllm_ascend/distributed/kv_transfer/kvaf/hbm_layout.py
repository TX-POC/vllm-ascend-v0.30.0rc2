# SPDX-License-Identifier: Apache-2.0
"""Keep resident KV layout independent of the DDR transfer groups."""

import numpy as np
import torch

from .layout import BLOCK_SIZE, GROUP_WIDTH, TOKEN_BYTES

# ACLGraph and final cache registrations still happen after profiling.
ACLGRAPH_STARTUP_HEADROOM_BYTES = 4 << 30
# V2 and Get address destination bytes relative to each group base.
OUTPUT_OFFSET_LIMIT = 1 << 32


def reserve_kvaf_startup_memory(
    available_bytes: int, *, captures_graphs: bool, startup_reserve_mib: int | None = None
) -> tuple[int, int]:
    reserve = 0
    if captures_graphs:
        reserve = ACLGRAPH_STARTUP_HEADROOM_BYTES if startup_reserve_mib is None else startup_reserve_mib << 20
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


def _group_widths(storage_widths, groups):
    if groups is None:
        groups = tuple((i,) for i in range(len(storage_widths)))
    if tuple(i for group in groups for i in group) != tuple(range(len(storage_widths))):
        raise ValueError("HBM groups must partition DDR groups in model order")
    widths = tuple(sum(storage_widths[i] for i in group) for group in groups)
    for width, group in zip(widths, groups):
        if width not in (1, GROUP_WIDTH) or (len(group) > 1 and any(storage_widths[i] != 1 for i in group)):
            raise ValueError("HBM groups require one original DDR group or four independent layers")
    return widths


def charged_history(storage_widths, groups, hot_tokens):
    """Pages charged per request (in tokens). Only equal-width groups can lend pages."""
    return _charged_history(_group_widths(storage_widths, groups), hot_tokens)


def _charged_history(widths, hot_tokens):
    if len(hot_tokens) != len(widths) or not widths:
        raise ValueError("KVAF hot slots require one entry per HBM group")
    if any(h <= 0 or h % BLOCK_SIZE for h in hot_tokens):
        raise ValueError(f"KVAF hot slots must be positive multiples of {BLOCK_SIZE}")
    budget = 0
    for width in set(widths):
        pages = sum(h // BLOCK_SIZE for w, h in zip(widths, hot_tokens) if w == width)
        count = widths.count(width)
        budget = max(budget, (pages + count - 1) // count)
    return budget * BLOCK_SIZE


class HBMLayout:
    def __init__(self, storage_widths, groups, rows, put_capacity, device, hot_tokens=None):
        self.storage_widths = tuple(storage_widths)
        layers = len(self.storage_widths)
        groups = tuple(tuple(group) for group in groups) if groups is not None else tuple((i,) for i in range(layers))
        widths = _group_widths(self.storage_widths, groups)
        self.history_capacity = None if hot_tokens is None else _charged_history(widths, hot_tokens)
        if hot_tokens is None:
            hot_tokens = (None,) * len(groups)
        self.history_by_layer = tuple(h for group, h in zip(groups, hot_tokens) for _ in group)
        self.widths = [0] * layers
        self.offsets = [0] * layers
        self.owners = [0] * layers
        self.buffers = [None] * layers
        self.read_buffers = [None] * layers
        self._borrowed = {}
        self._shared_targets = {}
        for group, width in zip(groups, widths):
            offset = 0
            for i in group:
                self.widths[i], self.offsets[i], self.owners[i] = width, offset, group[0]
                offset += self.storage_widths[i]
        for width in set(widths):
            same_width = [group for group, w in zip(groups, widths) if w == width]
            self._allocate(same_width, width, rows, device)
        self.strides = tuple(width // stored for width, stored in zip(self.widths, self.storage_widths))
        self.layer_rows = [
            self.read_buffers[i].view(-1, self.widths[i] * TOKEN_BYTES)[
                :, self.offsets[i] * TOKEN_BYTES : (self.offsets[i] + stored) * TOKEN_BYTES
            ]
            for i, stored in enumerate(self.storage_widths)
        ]
        # A shifted contiguous output view encodes the layer offset for Get.
        # Only destination indices need scaling; no per-follower Add is needed.
        self.outputs = [
            self.read_buffers[i].view(torch.uint8).view(-1, stored * TOKEN_BYTES)[self.offsets[i] // stored :]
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

    def _page_chains(self, groups):
        """Group equal-width owners so each one borrows only from its right neighbour."""
        capacity = self.history_capacity
        history = self.history_by_layer
        borrowers = [g for g in groups if capacity and history[g[0]] > capacity]
        donors = sorted((g for g in groups if capacity and history[g[0]] < capacity), key=lambda g: history[g[0]])
        for group in groups:
            if history[group[0]] == capacity:
                yield [(group, 0)]
        while borrowers:
            group = borrowers.pop(0)
            chain = []
            owed = 0
            while True:
                # The preceding owner took the last 'owed' slots of our hot
                # area. Keep our prefix and borrow any shortfall to the right.
                owed = max(0, owed + history[group[0]] - capacity)
                if owed > capacity:
                    raise ValueError("KVAF hot slots exceed the capacity of two adjacent HBM groups")
                chain.append((group, owed // BLOCK_SIZE))
                if not owed:
                    break
                donor = next((g for g in donors if capacity - history[g[0]] <= owed), None)
                if donor is None and borrowers:
                    group = borrowers.pop(0)
                else:
                    group = donor or donors[-1]
                    donors.remove(group)
            yield chain
        for group in donors:
            yield [(group, 0)]

    def _allocate(self, groups, width, rows, device):
        shape = (rows * width // BLOCK_SIZE, BLOCK_SIZE, 1, TOKEN_BYTES)
        for chain in self._page_chains(groups):
            if len(chain) == 1:
                buffer = torch.empty(shape, dtype=torch.int8, device=device)
                buffer[0].zero_()
                for layer in chain[0][0]:
                    self.buffers[layer] = self.read_buffers[layer] = buffer
                continue
            if rows % BLOCK_SIZE:
                raise ValueError("KVAF shared hot pages require block-aligned HBM rows")
            if 2 * rows * width * TOKEN_BYTES >= OUTPUT_OFFSET_LIMIT:
                raise ValueError("KVAF adjacent HBM groups require an output view smaller than 4 GiB")
            shared = torch.empty((len(chain), *shape), dtype=torch.int8, device=device)
            # PinBuffer disallows partially overlapping registrations. All Gather
            # destinations in a chain register the same full byte range, while
            # V2 retains a neighbour-sized view for its 32-bit byte offsets.
            targets = {}
            for index, (group, borrowed) in enumerate(chain):
                buffer = shared[index]
                buffer[0].zero_()
                view = buffer
                if borrowed:
                    view = shared[index : index + 2].flatten(0, 1)
                    self._borrowed[group[0]] = borrowed, rows // BLOCK_SIZE
                for layer in group:
                    self.buffers[layer] = buffer
                    self.read_buffers[layer] = view
                    stored = self.storage_widths[layer]
                    if stored not in targets:
                        targets[stored] = shared.view(torch.uint8).view(-1, stored * TOKEN_BYTES)
                    lane = (index * rows * width + self.offsets[layer]) // stored
                    self._shared_targets[layer] = targets[stored], lane

    def owner_pages(self, layer, pages):
        """Map an offloaded request's hot slots while retaining its original ABC pages."""
        pages = np.asarray(pages, dtype=np.int32)
        history = self.history_by_layer[layer]
        if history == self.history_capacity:
            return pages
        charged = self.history_capacity // BLOCK_SIZE
        if len(pages) < charged:
            raise ValueError("KVAF offload page table is shorter than the charged history")
        hot = history // BLOCK_SIZE
        borrowed, stride = self._borrowed.get(self.owners[layer], (0, 0))
        if not borrowed:
            return np.concatenate((pages[:hot], pages[charged:]))
        extra = pages[charged - borrowed : charged] + stride
        return np.concatenate((pages[: hot - borrowed], extra, pages[charged:]))

    @property
    def nbytes(self):
        buffers = [buffer for i, buffer in enumerate(self.buffers) if self.owners[i] == i]
        if self.put_buffer is not None:
            buffers.append(self.put_buffer)
        return sum(t.numel() * t.element_size() for t in (*buffers, *self.put_token_offsets.values()))

    def get_target(self, layer, shared_registration):
        if shared_registration:
            if layer in self._shared_targets:
                return self._shared_targets[layer]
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
            return self.buffers[layer].view(torch.uint8).view(-1), offsets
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
