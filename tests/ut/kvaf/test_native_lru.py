# SPDX-License-Identifier: Apache-2.0
"""Check the native CPU feedback path against the KVIP SlotLRU implementation."""

import importlib
import shutil
from unittest.mock import Mock

import numpy as np
import pytest
from kvip.cache.lru import SlotLRU

from .test_adapter import PACKAGE

native = importlib.import_module(f"{PACKAGE.__name__}.native_lru")
manager = importlib.import_module(f"{PACKAGE.__name__}.cache_policy").CacheFeedbackManager


@pytest.fixture(scope="module")
def worker():
    if not shutil.which("c++"):
        pytest.skip("native LRU needs a C++ compiler")
    result = native.NativeLRU.create()
    assert result is not None
    return result


def make_rows(histories=(65, 8192, 11264, 16384)):
    owners = []
    for history in histories:
        rows = []
        for lru in (SlotLRU(), None, SlotLRU()):
            if lru is not None:
                lru.resize(history, history)
            rows.append((lru, history + 512, history, history))
        owners.append(tuple(rows))
    return owners


def test_native_feedback_preserves_pd_cohort_rows(worker):
    rows = make_rows((8192,))[0]
    frames = [(rows, np.arange(4, dtype=np.int32))]
    feedback = np.array([[[0, 1], [-1, -1], [2, 3]]], dtype=np.int32)
    counts = np.array([[1, 0, 1, 2]], dtype=np.int32)
    stats = Mock()
    cohort = (None, None, Mock())
    manager._commit(frames, feedback, None, counts, stats, native=worker, cohort_rows=cohort)
    assert worker.rows
    assert stats.record.call_args.kwargs["cohort_rows"] is cohort


def test_matches_slot_lru_on_mixed_lengths_and_reorder(worker):
    actual, expected = make_rows(), make_rows()
    stats, reference_stats = Mock(), Mock()
    rng = np.random.default_rng(43)
    for step in range(12):
        if step == 4:
            actual = [rows[::-1] for rows in actual]
            expected = [rows[::-1] for rows in expected]
        offsets = np.array([0, 4, 5, 5 + step % 4 + 1], np.int32)
        feedback = np.empty((len(actual), offsets[-1], 2048), np.int32)
        misses = np.tile(np.array([3, 0, 2, 5]), (len(actual), 1)) if step % 3 else None
        for layer, rows in enumerate(actual):
            _, capacity, history, _ = rows[0]
            feedback[layer] = rng.integers(0, capacity, feedback.shape[1:])
            feedback[layer, :, :8] = [-1, 0, 31, 32, history, history - 1, history - 1, capacity - 1]
            feedback[layer, 4] = -2  # Resident rows do not feed the eviction chain.
            if step % 4 == 2:
                feedback[layer, :4] = history  # ABC-only row.
                feedback[layer, 5:] = -1
        reference_result = manager._commit(
            [(rows, offsets) for rows in expected], feedback, None, misses, reference_stats
        )
        result = worker.commit([(rows, offsets) for rows in actual], feedback, misses, stats)
        assert result == reference_result
        if misses is not None:
            np.testing.assert_array_equal(stats.record.call_args.args[1], reference_stats.record.call_args.args[1])
        for live, ref in zip(actual, expected):
            for row, target in zip(live, ref):
                lru, original = row[0], target[0]
                if lru is None:
                    continue
                assert lru.version == original.version
                for field in ("next", "previous", "head", "tail", "unique", "slots", "bitmap"):
                    np.testing.assert_array_equal(getattr(lru, field), getattr(original, field))
                for snapshot, other in zip(lru.hot_snapshot, original.hot_snapshot):
                    np.testing.assert_array_equal(snapshot, other)
                    assert not np.shares_memory(snapshot, lru.slots)
                    assert not np.shares_memory(snapshot, lru.bitmap)


def test_invalid_frame_does_not_change_any_row(worker):
    offsets = np.arange(4, dtype=np.int32)
    frames = [(rows, offsets) for rows in make_rows()]
    first = frames[0][0][0][0]
    version, chain = first.version, first.next.copy()
    feedback = np.zeros((len(frames), 3, 4), dtype=np.int32)
    for invalid in (-2, frames[-1][0][-1][1]):
        feedback[-1, -1, -1] = invalid
        with pytest.raises(ValueError, match="outside request HBM slots"):
            worker.commit(frames, feedback)
    with pytest.raises(RuntimeError, match="resident row"):
        worker.commit(frames, feedback, np.ones((len(frames), 4), np.int32))
    np.testing.assert_array_equal(first.next, chain)
    assert first.version == version


def test_fallback_before_resize_and_slot_reuse(worker):
    lru = SlotLRU()
    frames = [(((lru, 96, 64, 64),), np.array([0, 1], np.int32))]
    host = np.array([[[1, -1, 2]]], np.int32)
    assert worker.commit(frames, host) is None
    assert lru.version == 0
    manager._commit(frames, host, None)
    assert worker.commit(frames, host) == 2
    assert lru.tail[0] == 2
    lru.resize(128, 64)
    assert worker.commit(frames, host + 1) == 3
    assert lru.tail[0] == 3
    assert lru.previous[0, 3] == 2
    worker.clear()
    assert not worker.rows


def test_missing_compiler_falls_back(monkeypatch):
    monkeypatch.setattr(native.subprocess, "run", Mock(side_effect=FileNotFoundError("c++")))
    assert native.NativeLRU.create() is None


@pytest.mark.parametrize("touch_count", [1, 2000, 2048, 2049])
def test_protect_previous_prefix_preserves_lru_and_never_adds_hits(worker, touch_count):
    history, protect = 4096, 768
    lru = SlotLRU()
    lru.resize(history, history)
    frames = [(((lru, history + 512, history, history),), np.array([0, 1], np.int32))]
    feedback = np.arange(history - touch_count, history, dtype=np.int32).reshape(1, 1, -1)
    for _ in range(2):
        previous = set(lru.slots[0, :protect])
        assert worker.commit(frames, feedback, protect=protect) == touch_count
        room = max(0, history - touch_count - lru.slots.size)
        skip = set(sorted(previous)[:room])
        expected = [i for i in range(history) if i not in skip][: lru.slots.size]
        np.testing.assert_array_equal(lru.slots[0], expected)
        mask = np.unpackbits(lru.bitmap.view(np.uint8), bitorder="little")
        np.testing.assert_array_equal(np.flatnonzero(mask), expected)
        np.testing.assert_array_equal(lru.next[0, :-1], np.arange(1, history))
        np.testing.assert_array_equal(lru.previous[0], np.arange(-1, history - 1))
        assert lru.unique[0] == touch_count


def test_dynamic_protection_follows_installed_mask_and_request(worker):
    offsets = np.arange(4, dtype=np.int32)
    histories = (4224, 4224)
    owners = make_rows(histories)
    frames = [(rows, offsets) for rows in owners]
    # Installed masks refer to older snapshots, unlike the live list 0..2047.
    bits = np.zeros((2, sum(histories)), np.uint8)
    bits[0, 3600:3616] = 1
    bits[1, histories[0] + 3600 : histories[0] + 3608] = 1
    a, b = np.packbits(bits, bitorder="little", axis=1).view(np.int32)
    feedback = np.full((2, 3, 20), -1, dtype=np.int32)
    feedback[:, :, :16] = np.arange(3600, 3616)
    feedback[:, :, 16:18] = [3600, 4300]  # Duplicate and ABC. Neither consumes another slot.
    feedback[:, 1] = -2  # Resident.
    worker.commit(frames, feedback, masks=(a, None, b))
    assert owners[0][0][0].slots[0, 0] == 0  # +1 learns but never skips.
    assert owners[0][0][0].candidate_ema.value == 16
    assert owners[1][2][0].candidate_ema.value == 8
    reversed_frames = [(rows[::-1], offsets) for rows in owners]
    zero = np.zeros_like(a)
    worker.commit(reversed_frames, feedback, protect=2048, masks=(zero, None, zero))
    for owner, expected in zip(owners, ((12, 0), (0, 6))):
        for index, used in zip((0, 2), expected):
            lru = owner[index][0]
            assert lru.candidate_ema.value == used
            assert lru.slots[0, 0] == used + 128
    with pytest.raises(ValueError, match="candidate masks"):
        worker.commit(frames, feedback, masks=(a[:-1], None, b))
    feedback[-1, -1, -1] = -2
    with pytest.raises(ValueError, match="outside request HBM"):
        worker.commit(frames, feedback, masks=(zero, None, zero))
    assert owners[0][0][0].candidate_ema.value == 12
