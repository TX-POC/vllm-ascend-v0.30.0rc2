# SPDX-License-Identifier: Apache-2.0
"""Resolve KVAF's request-local slots for GLM53 Hybrid decode."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["batch", "capacity"])
def _map_glm53_slots(
    slots,
    pages,
    query_ends,
    physical,
    lengths,
    bounds,
    batch,
    capacity,
    PAGE_SIZE: tl.constexpr,
    PAGE_COUNT: tl.constexpr,
    TOPK: tl.constexpr,
    REQ_TILE: tl.constexpr,
    SLOT_TILE: tl.constexpr,
):
    row = tl.program_id(0)
    # Query counts can change on graph replay, including within an MTP batch.
    # Only the local reduction tile is padded. The page table keeps its real stride.
    reqs = tl.arange(0, REQ_TILE)
    ends = tl.load(query_ends + reqs, reqs < batch, other=0)
    owner = tl.sum(((reqs < batch) & (ends <= row)).to(tl.int32), axis=0)
    owner = tl.minimum(owner, batch - 1)

    cols = tl.arange(0, SLOT_TILE)
    offsets = row * TOPK + cols
    local = tl.load(slots + offsets, cols < TOPK, other=-1)
    valid = (local >= 0) & (local < PAGE_COUNT * PAGE_SIZE)
    block = tl.where(valid, local // PAGE_SIZE, 0)
    page = tl.load(pages + owner * PAGE_COUNT + block, valid, other=-1)
    index = page * PAGE_SIZE + local % PAGE_SIZE
    valid = valid & (page >= 0) & (page < capacity // PAGE_SIZE)
    tl.store(physical + offsets, tl.where(valid, index, -1), cols < TOPK)
    tl.store(lengths + row, tl.sum(valid.to(tl.int32), axis=0))
    # B <= T. Publish one physical capacity per request, independently of MTP.
    tl.store(bounds + row, capacity, row < batch)


def map_glm53_slots(slots, pages, query_ends, page_size, capacity):
    """Map contiguous int32 [T, K] slots through [B, P] pages in one launch."""
    rows, topk = slots.shape
    batch = query_ends.numel()
    physical = torch.empty_like(slots)
    lengths = slots.new_empty((rows,))
    bounds = torch.empty_like(query_ends)
    _map_glm53_slots[(rows,)](
        slots,
        pages,
        query_ends,
        physical,
        lengths,
        bounds,
        batch,
        capacity,
        page_size,
        pages.shape[1],
        topk,
        max(32, triton.next_power_of_2(batch)),
        max(32, triton.next_power_of_2(topk)),
    )
    return physical, lengths, bounds
