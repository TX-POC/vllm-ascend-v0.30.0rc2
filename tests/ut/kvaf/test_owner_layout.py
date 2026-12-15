# SPDX-License-Identifier: Apache-2.0
"""CPU checks for sharing offloaded hot pages across equal-width HBM groups."""

import importlib

import numpy as np
import pytest
import torch

from .test_adapter import PACKAGE

hbm = importlib.import_module(f"{PACKAGE.__name__}.hbm_layout")
BLOCK = hbm.BLOCK_SIZE


def test_charged_history_by_physical_width():
    # A single-layer group cannot borrow half a four-layer group's spare page.
    sizes = (1, 1, 4, 1, 1, 1, 1)
    groups = ((0,), (1,), (2,), (3, 4, 5, 6))
    assert hbm.charged_history(sizes, groups, (BLOCK, BLOCK, BLOCK, 4 * BLOCK)) == 3 * BLOCK
    assert hbm.charged_history(sizes, groups, (4 * BLOCK, 3 * BLOCK, BLOCK, BLOCK)) == 4 * BLOCK
    with pytest.raises(ValueError, match="one entry"):
        hbm.charged_history(sizes, groups, (BLOCK,))
    with pytest.raises(ValueError, match="multiples"):
        hbm.charged_history(sizes, groups, (BLOCK, BLOCK, BLOCK, BLOCK + 1))


@pytest.mark.parametrize("packed_ddr", [True, False])
def test_owner_pages_keep_hot_and_abc_disjoint(packed_ddr):
    # The first and second owners borrow from their matching neighbours.
    sizes = (4,) * 5 if packed_ddr else (1,) * 20
    groups = None if packed_ddr else tuple(tuple(range(i, i + 4)) for i in range(0, 20, 4))
    hot = tuple(n * BLOCK for n in (6, 5, 3, 2, 4))
    pages = (1, 9, 4, 2, 6, 11)
    other = (7, 8, 5, 10, 3, 12)
    blocks = 14  # guard, 2 x (4 hot + 2 ABC), staging
    layout = hbm.HBMLayout(sizes, groups, blocks * BLOCK, BLOCK, "cpu", hot)
    original = hbm.HBMLayout(sizes, groups, blocks * BLOCK, BLOCK, "cpu")
    assert layout.nbytes == original.nbytes
    assert layout.history_capacity == 4 * BLOCK
    assert layout.history_by_layer == tuple(h for h in hot for _ in range(len(sizes) // len(hot)))
    assert layout.read_buffers[-1] is layout.buffers[-1]
    assert layout.buffers[-1].untyped_storage().data_ptr() != layout.buffers[0].untyped_storage().data_ptr()
    assert layout.owner_pages(0, pages).tolist() == [1, 9, 4, 2, 4 + blocks, 2 + blocks, 6, 11]
    assert original.owner_pages(0, pages).tolist() == list(pages)
    with pytest.raises(ValueError, match="shorter"):
        layout.owner_pages(0, pages[:3])

    source, offsets = layout.put_source(0, [pages[-1] * BLOCK * sizes[0] * hbm.TOKEN_BYTES])
    assert source.numel() == (layout.buffers[0].numel() if packed_ddr else BLOCK * hbm.TOKEN_BYTES)
    assert offsets == ([pages[-1] * BLOCK * sizes[0] * hbm.TOKEN_BYTES] if packed_ddr else [0])

    def resolve(bound):
        addresses = set()
        for layer, rows in enumerate(layout.layer_rows):
            table = layout.owner_pages(layer, bound)
            assert table.dtype == np.int32
            assert len(table) == layout.history_by_layer[layer] // BLOCK + 2
            assert table[-2:].tolist() == list(bound[-2:])
            for page in table:
                row = rows[int(page) * BLOCK]
                address = row.data_ptr()
                assert address not in addresses
                addresses.add(address)
                # Get, SFA and seed must address the exact same storage and lane.
                target, offset = layout.get_target(layer, shared_registration=True)
                assert target[int(page) * BLOCK * layout.strides[layer] + offset].data_ptr() == address
                assert layout.read_buffers[layer].data_ptr() == layout.buffers[layer].data_ptr()
        return addresses

    first = resolve(pages)
    assert first.isdisjoint(resolve(other))
    assert first == resolve(tuple(reversed(pages)))  # same physical set after rebinding
    assert first == resolve(pages)


def test_equal_history_and_resident_buffers_keep_original_layout():
    layout = hbm.HBMLayout((1, 1), None, 6 * BLOCK, BLOCK, "cpu", (BLOCK, BLOCK))
    assert all(a is b for a, b in zip(layout.buffers, layout.read_buffers))
    pages = np.array([3, 2], dtype=np.int32)
    assert layout.owner_pages(0, pages) is pages
    for layer, rows in enumerate(layout.layer_rows):
        rows[5 * BLOCK].fill_(layer + 1)
    layout.copy_slots(5 * BLOCK, BLOCK, 1)
    for layer, rows in enumerate(layout.layer_rows):
        assert torch.all(rows[BLOCK] == layer + 1)


def test_glm_tiered_layout_bounds_output_offsets_and_reuses_donor_suffixes():
    # 78 physical layers. Three 16K groups borrow a total of 15K from five 8K groups.
    hot = tuple((8 if i in (2, 5, 6, 13, 19) else 16 if i in (7, 17, 20) else 11) * 1024 for i in range(21))
    groups = ((0,), (1,)) + tuple(tuple(range(i, i + 4)) for i in range(2, 78, 4))
    rows = 4180 * BLOCK
    layout = hbm.HBMLayout((1,) * 78, groups, rows, BLOCK, "meta", hot)
    assert layout.history_capacity == 11264
    assert max(t.numel() for t in layout.outputs) == 2 * rows * 4 * hbm.TOKEN_BYTES < 2**32
    table = np.arange(1, 1 + layout.history_capacity // BLOCK + 4, dtype=np.int32)
    seen = set()
    shared, _ = layout.get_target(groups[7][0], shared_registration=True)
    assert shared.numel() == 8 * rows * 4 * hbm.TOKEN_BYTES
    for group, capacity in zip(groups, hot):
        for member in group:
            target, lane = layout.get_target(member, shared_registration=True)
            if capacity != layout.history_capacity:
                assert target is shared
            local, offset = layout.get_target(member, shared_registration=False)
            assert offset == 0 and local is layout.outputs[member]
            assert local.storage_offset() == target.storage_offset() + lane * hbm.TOKEN_BYTES
        layer = group[0]
        pages = layout.owner_pages(layer, table)
        assert pages.size == capacity // BLOCK + 4
        assert np.array_equal(pages[-4:], table[-4:])
        assert max(pages) < len(layout.layer_rows[layer]) // BLOCK
        buf = layout.buffers[layer]
        for page in pages:
            address = (
                buf.untyped_storage()._cdata,
                buf.storage_offset() + int(page) * BLOCK * len(group) * hbm.TOKEN_BYTES,
            )
            assert address not in seen
            seen.add(address)
    assert len(seen) == len(table) * len(groups)


def test_unaddressable_neighbours_fail_at_allocation():
    with pytest.raises(ValueError, match="4 GiB"):
        hbm.HBMLayout((4, 4), None, 8192 * BLOCK, BLOCK, "meta", (3 * BLOCK, BLOCK))
    with pytest.raises(ValueError, match="adjacent HBM groups"):
        hbm.HBMLayout((4,) * 3, None, 32 * BLOCK, BLOCK, "meta", (10 * BLOCK, BLOCK, BLOCK))


def test_hot_tokens_accepts_scalars_or_validated_owner_lists():
    config = importlib.import_module(f"{PACKAGE.__name__}.config").KVAFConfig
    options = {"enabled": True, "build_dir": "build-npu"}
    scalar = config.from_dict({**options, "hot_tokens": 16384})
    assert scalar.hot_tokens == scalar.max_hot_tokens == 16384
    for backend in ("batch_get", "li_fetch"):
        cfg = config.from_dict({**options, "hot_tokens": [8192, 16384], "decode_backend": backend})
        assert cfg.max_hot_tokens == 16384 and cfg.hot_tokens == (8192, 16384)
    for value in ([], [4096], [8193], [True], ["8192"], None):
        with pytest.raises(ValueError, match="hot_tokens"):
            config.from_dict({**options, "hot_tokens": value})
    with pytest.raises(ValueError, match="shared Target pages"):
        config.from_dict({**options, "hot_tokens": [8192, 16384], "resident_threshold": 0})
