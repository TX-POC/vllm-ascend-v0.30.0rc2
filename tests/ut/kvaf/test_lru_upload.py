# SPDX-License-Identifier: Apache-2.0
"""Check staging buffer lifetime and snapshot selection with mocked NPU events."""

import importlib
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from . import test_adapter as helpers

LRUUpload = importlib.import_module(f"{helpers.PACKAGE.__name__}.lru_upload").LRUUpload


def test_staging_gathers_stable_slots_after_batch_changes(monkeypatch):
    stream, compute = Mock(), Mock()
    ready, consumed = Mock(), Mock()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            Stream=Mock(return_value=stream),
            Event=Mock(side_effect=(ready, consumed)),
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
    slots, bitmap = torch.empty((2, 3, 2), dtype=torch.int32), torch.empty((2, 3, 3), dtype=torch.int32)
    upload = LRUUpload(slots, bitmap)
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
    upload.copy_to(ab, slots, bitmap, order, ([0, 1], torch.tensor([1, 2]), initial_tables))
    assert upload._install.call_count == 1
    ready.record.assert_not_called()
    assert slots[:, 0].tolist() == [[1, 3], [4, 5]]

    # No feedback arrived. A row reorder still gathers both initial uploads.
    assert upload.missing_rows(ba) == []
    upload.copy_to(ba, slots, bitmap, order)
    assert upload._install.call_count == 1
    assert slots.tolist() == [[[4, 5], [1, 3], [0, 0]], [[1, 3], [4, 5], [0, 0]]]
    assert bitmap[:, 0].tolist() == [[48, 0, 0], [10, 0, 0]]

    ready.query.return_value = False
    upload.stage((("a", 1),), ((updated,), (updated,)))
    ready.record.assert_called_once_with(stream)
    assert upload._install.call_count == 1
    assert upload.missing_rows(ba) == []
    upload.copy_to(ba, slots, bitmap, order)
    assert upload._install.call_count == 1
    assert slots[:, 1].tolist() == [[1, 3], [4, 5]]

    ready.query.return_value = True
    upload.copy_to(ba, slots, bitmap, order)
    compute.wait_event.assert_not_called()
    assert upload._install.call_count == 2
    assert slots[:, 0].tolist() == [[4, 5], [1, 3]]
    assert slots[:, 1].tolist() == [[7, 8], [7, 8]]

    consumed.query.return_value = False
    upload.stage((("a", 1),), ((first,), (first,)))
    ready.record.assert_called_once_with(stream)
    assert upload.pending is None
    upload.copy_to(ba, slots, bitmap, order)
    assert upload._install.call_count == 2
    assert slots[:, 1].tolist() == [[7, 8], [7, 8]]

    consumed.query.return_value = True
    upload.stage((("a", 1),), ((updated,), (updated,)))
    ready.query.return_value = False
    assert upload.pending is not None
    upload.discard(1)
    assert upload.pending is None
    assert upload.missing_rows((("a", 1),)) == [0]
    bc = (("b", 2), ("c", 1))
    assert upload.missing_rows(bc) == [1]
    new_tables = (initial_tables[0][:, :1], initial_tables[1][:, :1])
    upload.copy_to(bc, slots, bitmap, order, ([1], torch.tensor([1]), new_tables))
    assert upload._install.call_count == 3
    assert slots[:, 1].tolist() == [[1, 3], [4, 5]]
    assert upload.missing_rows(bc) == []
    ready.query.return_value = True
    upload.copy_to(bc, slots, bitmap, order)
    assert slots[:, 1].tolist() == [[1, 3], [4, 5]]
    assert upload._install.call_count == 3
    upload.close()
    stream.synchronize.assert_called_once()
    consumed.synchronize.assert_not_called()  # Last refresh was already reclaimed.
