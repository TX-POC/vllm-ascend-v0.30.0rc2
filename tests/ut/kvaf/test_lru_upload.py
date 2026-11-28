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


def test_staging_waits_on_device_and_rejects_stale_or_busy_snapshots(monkeypatch):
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
    first = np.array([1, 3]), np.array([10])
    second = np.array([4, 5]), np.array([48, 0])
    upload.stage(("a",), (first, second))
    ready.record.assert_called_once_with(stream)
    assert not upload.copy_to(("b",), (first, second), slots, bitmap)
    assert not upload.copy_to(("a",), (tuple(array.copy() for array in first), second), slots, bitmap)
    assert upload.copy_to(("a",), (first, second), slots, bitmap)
    compute.wait_event.assert_called_once_with(ready)
    consumed.record.assert_called_once_with(compute)
    assert slots.tolist() == [[[1, 3], [0, 0], [0, 0]], [[4, 5], [0, 0], [0, 0]]]
    assert bitmap.tolist() == [[[10, 0, 0], [0, 0, 0], [0, 0, 0]], [[48, 0, 0], [0, 0, 0], [0, 0, 0]]]

    ready.query.return_value = True
    consumed.query.return_value = False
    upload.stage(("a",), (first, second))
    assert ready.record.call_count == 1
    consumed.query.return_value = True
    upload.stage(("a",), (first, second))
    assert ready.record.call_count == 2
    upload.close()
    stream.synchronize.assert_called_once()
    consumed.synchronize.assert_called_once()
