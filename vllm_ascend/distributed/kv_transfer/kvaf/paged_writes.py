# SPDX-License-Identifier: Apache-2.0
"""Resolve graph-stable write slots using device-corrected positions."""

from vllm.triton_utils import tl, triton

from .layout import BLOCK_SIZE, GROUP_WIDTH


@triton.jit
def _align_paged_writes(
    tags,
    slots,
    grouped,
    positions,
    tables,
    count: tl.constexpr,
    table_stride: tl.constexpr,
    group_stride: tl.constexpr,
    hot: tl.constexpr,
    tail: tl.constexpr,
    page_size: tl.constexpr,
    group_width: tl.constexpr,
    tile: tl.constexpr,
):
    query = tl.program_id(0) * tile + tl.arange(0, tile)
    tag = tl.load(tags + query, query < count, other=-1)
    decode = (query < count) & (tag < -1)
    packed = (-2 - tag).to(tl.int32)
    position = tl.load(positions + query, decode, other=0)
    logical = tl.where((packed & 1) != 0, position, hot + position % tail)
    block = logical // page_size
    page = tl.load(
        tables + (packed // 2) * table_stride + block, decode & (block >= 0) & (block < table_stride), other=0
    )
    physical_slot = tl.where((page > 0) & (position >= 0), page.to(tl.int64) * page_size + logical % page_size, -1)
    resolved = tl.where(decode, physical_slot, tag)
    tl.store(slots + query, resolved, query < count)
    for lane in tl.static_range(group_width):
        physical = tl.where(resolved >= 0, resolved * group_width + lane, -1)
        tl.store(grouped + lane * group_stride + query, physical, query < count)


def align_paged_writes(slots, group_writes, positions, tables, count, hot, tail, *, tags=None):
    """Resolve the current positions from reusable tags or the original in-place slots."""
    width = GROUP_WIDTH if GROUP_WIDTH in group_writes else 0
    grouped = group_writes[GROUP_WIDTH] if width else slots
    tile = 128
    _align_paged_writes[(triton.cdiv(count, tile),)](
        slots if tags is None else tags,
        slots,
        grouped,
        positions,
        tables,
        count,
        tables.stride(0),
        grouped.stride(0),
        hot,
        tail,
        BLOCK_SIZE,
        width,
        tile,
    )


@triton.jit
def _gather_forward_slots(
    topk,
    bases,
    mapping,
    resident_slots,
    output,
    count: tl.constexpr,
    topk_width: tl.constexpr,
    row_stride: tl.constexpr,
    token_stride: tl.constexpr,
    map_width: tl.constexpr,
    map_elements: tl.constexpr,
    tile: tl.constexpr,
):
    position = tl.program_id(0) * tile + tl.arange(0, tile)
    valid = position < count
    query = position // topk_width
    offset = query * row_stride + (position % topk_width) * token_stride
    token = tl.load(topk + offset, valid, other=0)
    base = tl.load(bases + query, valid, other=0)
    resident = base < 0
    mapped = valid & (base >= map_width) & (base <= map_elements - map_width)
    mapped = mapped & (token >= 0) & (token < map_width)
    mapped_slot = tl.load(mapping + base + token, mapped, other=-1).to(tl.int32)
    resident_slot = tl.load(resident_slots + position, valid & resident, other=-1)
    slot = tl.where(resident, resident_slot, mapped_slot)
    tl.store(output + position, tl.where(base == 1, 0, slot), valid)


def gather_forward_slots(topk, bases, mapping, output, *, resident_slots):
    tile = 256
    _gather_forward_slots[(triton.cdiv(topk.numel(), tile),)](
        topk,
        bases,
        mapping,
        resident_slots=resident_slots,
        output=output,
        count=topk.numel(),
        topk_width=topk.shape[-1],
        row_stride=topk.stride(0),
        token_stride=topk.stride(-1),
        map_width=mapping.shape[-1],
        map_elements=mapping.numel(),
        tile=tile,
    )
