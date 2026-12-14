# SPDX-License-Identifier: Apache-2.0
"""Check staging buffer lifetime and snapshot selection with mocked NPU events."""

import importlib
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from . import test_adapter as helpers

mod = importlib.import_module(f"{helpers.PACKAGE.__name__}.lru_upload")
LRUUpload = mod.LRUUpload


def mock_streams(monkeypatch):
    stream, compute = Mock(), Mock()
    ready, consumed = Mock(), Mock()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            Stream=Mock(return_value=stream),
            Event=Mock(side_effect=(ready, consumed, Mock())),
            device=lambda _: nullcontext(),
            stream=lambda _: nullcontext(),
            current_stream=lambda _: compute,
        ),
        raising=False,
    )
    empty_like = torch.empty_like

    def cpu_empty_like(table, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty_like(table, **kwargs)

    monkeypatch.setattr(torch, "empty_like", cpu_empty_like)
    return stream, compute, ready, consumed


def test_staging_gathers_stable_slots_after_batch_changes(monkeypatch):
    stream, compute, ready, consumed = mock_streams(monkeypatch)
    slots, bitmap = torch.empty((2, 3, 2), dtype=torch.int32), torch.empty((2, 3, 3), dtype=torch.int32)
    upload = LRUUpload(slots, bitmap, mask_widths=(1, 1))
    order = torch.empty_like(upload.row_order)
    first = np.array([1, 3]), np.array([10])
    updated = np.array([7, 8]), np.array([128, 0, 0, -1])
    ab = (("a", 1), ("b", 2))
    ba = tuple(reversed(ab))
    upload._install = Mock(wraps=upload._install)
    initial_tables = (
        torch.tensor([[[1, 3], [4, 5]], [[4, 5], [1, 3]]], dtype=torch.int32),
        torch.tensor([[[10, 0, 0], [48, 0, 0]], [[48, 0, 0], [10, 0, 0]]], dtype=torch.int32),
    )
    assert upload.missing_rows(ab) == [0, 1]
    assert upload.copy_to(ab, slots, bitmap, order, ([0, 1], torch.tensor([1, 2]), initial_tables), defer_if_stale=True)
    assert upload._install.call_count == 1
    ready.record.assert_not_called()
    assert slots[:, 0].tolist() == [[1, 3], [4, 5]]

    saved = upload.device_masks[1]
    initial_tables[1].zero_()  # Simulate reuse of the seed buffer.
    assert saved.tolist() == [10, 48]
    assert upload.step == 1 and not upload.expect_lag(1)

    # No feedback arrived. A row reorder still gathers both initial uploads.
    assert upload.missing_rows(ba) == []
    upload.copy_to(ba, slots, bitmap, order)
    assert upload._install.call_count == 1
    assert slots.tolist() == [[[4, 5], [1, 3], [0, 0]], [[1, 3], [4, 5], [0, 0]]]
    assert bitmap[:, 0].tolist() == [[48, 0, 0], [10, 0, 0]]

    ready.query.return_value = False
    upload.stage((("a", 1),), ((updated,), (updated,)), source_step=upload.step)
    ready.record.assert_called_once_with(stream)
    assert upload._install.call_count == 1
    assert upload.missing_rows(ba) == []
    upload.copy_to(ba, slots, bitmap, order)
    assert upload._install.call_count == 1
    assert slots[:, 1].tolist() == [[1, 3], [4, 5]]

    # Retry after DP coordination. The first check must not gather stale
    # values and the second must use the device order, not the pinned source.
    slots.fill_(-1)
    with monkeypatch.context() as patch:
        copy_order = Mock(side_effect=AssertionError("unchanged order copied"))
        patch.setattr(upload.row_order, "copy_", copy_order)
        assert not upload.copy_to(ba, slots, bitmap, order, defer_if_stale=True)
    assert torch.all(slots == -1)
    assert upload.device_masks[1] is saved and upload.step == 3
    order.zero_()
    ready.query.return_value = True
    assert upload.gather(slots, bitmap)
    compute.wait_event.assert_not_called()
    assert upload._install.call_count == 2
    assert upload.installed == [0, 1, 0] and upload.expect_lag(upload.step)
    assert upload.device_masks[1].tolist() == [128, 128]
    assert upload.device_masks[2].tolist() == [48, 10]
    assert slots[:, 0].tolist() == [[4, 5], [1, 3]]
    assert slots[:, 1].tolist() == [[7, 8], [7, 8]]

    consumed.query.return_value = False
    # One outstanding install must not prevent the next independent H2D.
    upload.stage((("a", 1),), ((updated,), (updated,)), source_step=upload.step)
    assert ready.record.call_count == 2
    assert upload.copy_to(ab, slots, bitmap, order)
    assert upload.installed == [1, 1, 0] and not upload.expect_lag(upload.step)
    assert all(item is not None for item in upload.active_refresh)
    upload.consumed[1].query.return_value = False
    upload.stage((("a", 1),), ((first,), (first,)))
    assert ready.record.call_count == 2
    assert upload.pending is None
    # No pending upload by the second check. Use stable slots without waiting.
    assert not upload.copy_to(ab, slots, bitmap, order, defer_if_stale=True)
    assert upload.gather(slots, bitmap)
    assert upload._install.call_count == 3
    assert slots[:, 0].tolist() == [[7, 8], [7, 8]]
    ready.synchronize.assert_not_called()
    compute.wait_event.assert_not_called()

    consumed.query.return_value = True
    upload.host[1].fill_(-1)
    assert upload.device_masks[1].tolist() == [128, 128]
    upload.stage((("a", 1),), ((first,), (updated,)))
    assert upload.active_refresh[1] is not None
    assert upload.pending[2][1][:, 0].tolist() == [[10, 0, 0], [128, 0, 0]]
    ready.query.return_value = False
    assert upload.pending is not None
    upload.discard(1)
    assert upload.device_masks[1] is None and saved.tolist() == [10, 48]
    assert upload.pending is None
    assert upload.missing_rows((("a", 1),)) == [0]
    bc = (("b", 2), ("c", 1))
    assert upload.missing_rows(bc) == [1]
    new_tables = (initial_tables[0][:, :1], initial_tables[1][:, :1])
    upload.copy_to(bc, slots, bitmap, order, ([1], torch.tensor([1]), new_tables))
    assert upload._install.call_count == 4
    assert slots[:, 1].tolist() == [[1, 3], [4, 5]]
    assert upload.missing_rows(bc) == []
    ready.query.return_value = True
    upload.copy_to(bc, slots, bitmap, order)
    assert slots[:, 1].tolist() == [[1, 3], [4, 5]]
    assert upload._install.call_count == 4
    upload.close()
    stream.synchronize.assert_called_once()
    consumed.synchronize.assert_not_called()  # The first refresh was already reclaimed.
    upload.consumed[1].synchronize.assert_called_once()


def test_layered_fused_refresh_gathers_packed_masks_once_and_tracks_real_age(monkeypatch):
    _, compute, ready, consumed = mock_streams(monkeypatch)
    ready.query.return_value = consumed.query.return_value = True
    widths = (352, 256, 512)
    slots = torch.empty((3, 4, 2), dtype=torch.int32)
    bitmap = torch.empty((1, 4, sum(widths)), dtype=torch.int32)
    layout = mod.OwnerBitmaps(bitmap, widths)
    upload = LRUUpload(slots, bitmap, layout, mask_widths=widths)
    requests = (("a", 2), ("resident", 0), ("b", 1))
    rows = ([0, 2], torch.tensor([2, 1]))
    mask = torch.arange(2 * sum(widths), dtype=torch.int32).view(1, 2, -1)
    seed = (*rows, (torch.zeros((3, 2, 2), dtype=torch.int32), mask))
    order = torch.empty_like(upload.row_order)
    upload.copy_to(requests, slots, bitmap, order, seed)
    saved = upload.device_masks[2]
    assert upload.step == 1 and not upload.expect_lag(1)
    for i, part in enumerate(layout.slices):
        torch.testing.assert_close(layout[i, 0], mask[0, 0, part])
        torch.testing.assert_close(layout[i, 2], mask[0, 1, part])
        assert layout[i, 1].count_nonzero() == 0
    saved_mask = mask[0, 0].numpy().copy()
    mask.zero_()
    np.testing.assert_array_equal(saved, saved_mask)
    snapshots = tuple((([1, 2], np.full(w, i + 1)), None, ([3, 4], np.full(w, i + 4))) for i, w in enumerate(widths))
    upload.stage(requests, snapshots, source_step=1)
    assert upload.pending[2][1].numel() == 2 * sum(widths)
    upload.copy_to(requests[::-1], slots, bitmap, order)
    assert upload.installed == [1, 0, 0]
    for i, width in enumerate(widths):
        assert layout[i, :].shape == (4, width)
        assert torch.all(layout[i, 0] == i + 4) and torch.all(layout[i, 2] == i + 1)
    upload.stage(requests, snapshots, source_step=2)
    ready.query.return_value = False
    assert not upload.copy_to(requests, slots, bitmap, order, defer_if_stale=True)
    assert upload.step == 2 and not upload.expect_lag(2)
    assert upload.gather(slots, bitmap)
    assert upload.step == 3 and upload.expect_lag(2)
    ready.query.return_value = True
    gather = Mock(wraps=torch.index_select)
    monkeypatch.setattr(torch, "index_select", gather)
    monkeypatch.setattr(upload.row_order, "copy_", Mock(side_effect=AssertionError("stable order re-uploaded")))
    assert upload.copy_to(requests, slots, bitmap, order)
    np.testing.assert_array_equal(saved, saved_mask)
    np.testing.assert_array_equal(upload.device_masks[2], np.repeat([1, 2, 3], widths))
    assert gather.call_count == 2  # Victims and packed masks, no repack kernel.
    assert upload.installed == [1, 1, 0] and upload.reused == 1
    assert upload.expect_lag(upload.step)
    upload.stage(requests, snapshots, source_step=upload.step)
    assert upload.copy_to(requests, slots, bitmap, order)
    assert not upload.expect_lag(upload.step)
    compute.wait_event.assert_not_called()
    ready.synchronize.assert_not_called()
