# SPDX-License-Identifier: Apache-2.0
"""Check staging buffer lifetime and snapshot selection with mocked NPU events."""

import importlib
from contextlib import nullcontext
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from . import test_adapter as helpers

LRUUpload = importlib.import_module(f"{helpers.PACKAGE.__name__}.lru_upload").LRUUpload


def test_staging_consumes_ready_data_and_uploads_new_layout_off_thread(monkeypatch):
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
    upload.copy_to(("a",), (first, second), slots, bitmap)
    compute.wait_event.assert_called_once_with(ready)
    consumed.record.assert_called_once_with(compute)
    assert slots.tolist() == [[[1, 3], [0, 0], [0, 0]], [[4, 5], [0, 0], [0, 0]]]
    assert bitmap.tolist() == [[[10, 0, 0], [0, 0, 0], [0, 0, 0]], [[48, 0, 0], [0, 0, 0], [0, 0, 0]]]

    ready.query.return_value = True
    consumed.query.return_value = False
    upload.stage(("a",), (first, second))
    assert ready.record.call_count == 1

    producer_threads = []
    ready.record.side_effect = lambda _: producer_threads.append(get_ident())
    ready.query.return_value = False
    upload.copy_to(("b",), (None, second), slots, bitmap)
    assert producer_threads and producer_threads[0] != get_ident()
    ready.synchronize.assert_called_once()
    stream.wait_event.assert_called_once_with(consumed)
    assert slots[0, 0].tolist() == [0, 1]
    assert bitmap[0, 0, 0].item() == -1
    assert compute.wait_event.call_count == 2

    # An unchanged layout and snapshot can be consumed again.
    upload.copy_to(("b",), (None, second), slots, bitmap)
    assert len(producer_threads) == 1
    assert compute.wait_event.call_count == 3
    upload.close()
    stream.synchronize.assert_called_once()
    consumed.synchronize.assert_called_once()
