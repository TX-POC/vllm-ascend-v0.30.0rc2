# SPDX-License-Identifier: Apache-2.0
"""Serving-policy feedback handoff, FIFO overlap, and original LRU correctness."""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from kvip.cache.lru import SlotLRU

from . import test_prefill as fixture


class TestFeedback(unittest.TestCase):
    setUp = fixture.TestWindow.setUp
    run_chunk = fixture.TestWindow.run_chunk
    assert_prefix = fixture.TestWindow.assert_prefix

    def prepare(self, start=4096, ids=("a",)):
        for name in ids:
            if name not in self.writer.requests:
                for begin in range(0, 4096, 512):
                    self.run_chunk([(name, begin, 512, 4096)])
        self.run_chunk([(name, start, 4, 4096) for name in ids])
        return self.manager.groups[0]

    def submit(self, value):
        self.manager.submit_feedback(
            np.full((1, 4, 1), value, np.int32),
            generation=self.manager.generation,
            miss_counts=np.zeros((1, 2), np.int32),
        )

    def test_feedback_breakdown_reports_worker_phases_on_consumer_wait(self):
        self.prepare()
        ready = Mock()
        stage = Mock()
        self.manager.lru_upload = stage
        host = np.ones((1, 4, 1), np.int32)
        inputs = self.manager.groups[0]
        frames = ((((inputs.rows[0].lru, self.hot.slot_capacity),), inputs.query_offsets),)
        logger_name = type(self.manager).__module__ + ".logger"
        with patch(logger_name) as logger:
            future = self.manager.executor.submit(
                self.manager._consume_feedback, 42, 0, inputs.request_ids, frames, host, ready, None, None, False
            )
            self.manager.inflight.append(future)
            with patch("torch.profiler.record_function") as record:
                self.manager._finish_oldest(buffer_wait=True)
            self.assertEqual(logger.debug.call_args_list[0].args[2], 42)
        ready.synchronize.assert_called_once()
        stage.stage.assert_called_once()
        label = record.call_args.args[0]
        for field in ("generation=42", "queue_ms=", "d2h_wait_ms=", "commit_ms=", "stage_ms=", "copied_from_wait_ms="):
            self.assertIn(field, label)

    def test_ready_newer_feedback_skips_lru_but_releases_old_slot_on_worker(self):
        manager = self.manager
        old, newer = Mock(), Mock()
        newer.query.return_value = True
        manager.lru_slots.update({0: (49, old), 1: (50, newer)})
        with patch.object(manager, "_commit") as commit:
            manager.executor.submit(
                manager._consume_feedback, 49, 0, None, (), np.zeros(1), old, np.zeros(1), None, False, slot=0
            ).result()
            commit.assert_not_called()
        old.synchronize.assert_called_once()
        self.assertEqual(manager.lru_skipped_old, 1)
        self.assertEqual(set(manager.lru_slots), {1})

    def test_full_lru_slots_are_not_reclaimed_by_the_producer(self):
        manager = self.manager
        for generation in range(49, 52):
            self.assertEqual(manager._reserve_lru_slot(generation), generation - 49)
        completed = Mock()
        completed.query.return_value = True
        manager.lru_slots[1] = (50, completed)
        before = dict(manager.lru_slots)
        self.assertIsNone(manager._reserve_lru_slot(52))
        self.assertEqual(manager.lru_slots, before)
        completed.query.assert_not_called()

    def test_status_only_feedback_still_rejects_native_errors(self):
        with self.assertRaisesRegex(RuntimeError, "nonnegative counts"):
            self.manager.executor.submit(
                self.manager._consume_feedback, 51, 0, None, (), None, Mock(), np.array([-1]), None, False
            ).result()

    def test_fused_busy_worker_skips_only_slots_and_consumes_latest_ready_frame(self):
        row = self.prepare().rows[0]
        manager = self.manager
        proceed = threading.Event()
        manager.executor.submit(proceed.wait, 5)
        owner = self.hot.owners["a"]
        upload = Mock(device_masks=[None] * self.hot.pool.max_requests, step=0)
        native = Mock()
        native.commit.return_value = None  # Exercise the reference commit as well.
        with (
            fixture.record_npu_transfers() as transfers,
            patch.object(manager, "lru_upload", upload),
            patch.object(manager, "native_lru", native),
            patch.object(type(manager), "_validate_device_errors", wraps=manager._validate_device_errors) as validate,
        ):
            try:
                with patch.object(manager, "_finish_oldest", side_effect=AssertionError("model waited on LRU")):
                    for value in range(1, 5):
                        upload.step = value
                        upload.device_masks[owner] = np.array([value], np.int32)
                        manager.generation += 1
                        manager.submit_feedback(
                            torch.full((1, 4, 1), value, dtype=torch.int32),
                            generation=manager.generation,
                            device_errors=torch.zeros(1, 2, dtype=torch.int32),
                            owners_only=True,
                        )
                self.assertEqual(len(manager.lru_slots), 3)
                self.assertEqual([src.numel() for src in transfers], [2, 4, 2, 4, 2, 4, 2])
            finally:
                proceed.set()
            manager.wait_pending()
            self.assertEqual(validate.call_count, 4)
            # Frame 4 only copied status. Consume frame 3 with its own installed mask.
            native.commit.assert_called_once()
            self.assertEqual(native.commit.call_args.kwargs["masks"][0].tolist(), [3])
            upload.stage.assert_called_once()
            self.assertEqual(upload.stage.call_args.kwargs["source_step"], 3)
        self.assertEqual((manager.lru_skipped_old, manager.lru_skipped_full), (2, 1))
        self.assertFalse(manager.lru_slots)
        self.assertEqual(row.lru.tail[0], 3)

    def test_fused_skipped_frames_still_surface_padding_and_cq_errors(self):
        manager = self.manager
        frames = ((((Mock(), 1024),), np.array([0, 1])),)
        ready, newer = Mock(), Mock()
        newer.query.return_value = True
        manager.lru_slots.update({0: (49, ready), 1: (50, newer)})
        errors = np.array([[0, (6 << 16) | 4]], np.int32)
        with patch.object(manager, "_commit") as commit:
            for slot, host in ((None, None), (0, np.zeros((1, 1, 1), np.int32))):
                with self.assertRaisesRegex(RuntimeError, "active_failed_rows=0.*transport_failure.*timeout"):
                    manager.executor.submit(
                        manager._consume_feedback, 49, 0, None, frames, host, ready, None, errors, False, slot=slot
                    ).result()
            commit.assert_not_called()
        self.assertEqual(set(manager.lru_slots), {1})
        self.assertEqual(ready.synchronize.call_count, 2)

    def test_fused_output_wait_is_after_prepare_and_before_graph_replay(self):
        manager, policy = self.manager, self.hot
        manager.copy_stream = Mock()
        manager.feedback_read_done = done = Mock()
        policy.fused_setup = Mock(batch=1)
        policy.indexer_selectors = policy.fused_selectors_by_batch[1] = {0: Mock()}
        with patch.object(torch, "npu", create=True) as npu, patch.object(policy, "prepare"):
            manager.prepare((), {}, decode=True)
            wait = npu.current_stream.return_value.wait_event
            wait.assert_not_called()
            policy.select_fused_batch(Mock(), 1)
            wait.assert_called_once_with(done)
            self.assertIsNone(manager.feedback_read_done)
            policy.indexer_selectors = {}
            manager.feedback_read_done = other = Mock()
            manager.prepare((), {}, decode=True)
            wait.assert_called_with(other)

    def test_fused_fetch_counts_reuse_lru_feedback_and_ignore_padding(self):
        frame = self.prepare()
        rows = np.zeros((1, 2, 256), dtype=np.int32)
        rows[0, 0, 9], rows[0, 0, 247] = 3, 1
        rows[0, 1, 9] = 999  # Graph padding is not an active request.
        feedback = np.array([[[1, 2], [2, 1], [1, -1], [2, -1]]], dtype=np.int32)
        self.manager.submit_feedback(feedback, generation=frame.generation, fetch_rows=rows)
        self.manager.wait_pending()
        self.assertEqual(frame.rows[0].lru.unique[0], 2)
        self.assertEqual(self.manager.miss_stats.misses.tolist(), [4])
        self.assertEqual(self.manager.miss_stats.references.tolist(), [2])
        self.assertEqual(self.manager.miss_stats.invalid, 0)
        self.assertEqual(self.manager.miss_stats.get_counts, {1: [4]})

    def test_feedback_mtp_dedup_and_abc_exclusion(self):
        frame = self.prepare()
        tail = self.hot.history_capacity
        feedback = np.array([[[1, 1], [2, 1], [tail, -1], [2, tail + 1]]], dtype=np.int32)
        self.manager.submit_feedback(feedback, generation=frame.generation, miss_counts=np.array([[1, 1]], np.int32))
        self.manager.wait_pending()
        row = frame.rows[0]
        self.assertEqual(row.lru.unique[0], 2)
        self.assertEqual(row.lru.active, self.hot.history_capacity)
        self.assertEqual(self.manager.miss_stats.references.tolist(), [2])
        self.assertEqual(self.manager.miss_stats.misses.tolist(), [1])
        self.assertTrue(np.all(row.lru.hot_snapshot[0] < tail))
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            self.submit(1)
        self.prepare(4100)
        self.submit(tail)
        self.manager.wait_pending()
        self.assertEqual(self.manager.miss_stats.references.tolist(), [2])

    def test_v2_offload_rows_follow_stable_partition_and_exclude_padding(self):
        first, second = SlotLRU(), SlotLRU()
        hot = self.hot.history_capacity
        rows = tuple((lru, self.hot.slot_capacity, hot, hot) for lru in (None, first, None, second))
        frames = ((rows, np.arange(5, dtype=np.int32)),)
        slots = np.array([[[0, 1], [1, 2], [2, 3], [3, hot]]], dtype=np.int32)
        counts = np.full((1, 5, 32), -1, dtype=np.int32)
        counts[0, :2, 0] = [1, 0]
        stats = self.manager.miss_stats
        errors = np.zeros((1, 5), np.int32)
        errors[0, -1] = 4
        with self.assertRaisesRegex(RuntimeError, "transport_failure"):
            self.manager._commit(frames, slots, None, counts, stats, errors)
        self.assertEqual(stats.rounds, 0)
        self.assertEqual((first.version, second.version), (0, 0))
        errors.fill(0)
        self.manager._commit(frames, slots, None, counts, stats, errors)
        self.assertEqual(stats.request_rates, [50.0, 0.0])
        self.assertEqual(stats.get_counts, {1: [1]})
        resident = (((rows[0],), np.array([0, 1])),)
        self.manager._commit(resident, slots[:, :1], None, counts, stats, errors)
        self.assertEqual(stats.request_rates, [50.0, 0.0])
        self.assertEqual(stats.references.tolist(), [3])
        self.assertEqual(stats.get_counts, {1: [1, 0]})

    def test_opt_in_reuses_decode_rows_and_does_not_count_unrelated_requests(self):
        frame = self.prepare(ids=("unrelated", "cohort"))
        selected = Mock()
        self.manager.hot_kv_waves = SimpleNamespace(requests={"cohort": selected})
        data = np.array([[[1, 2], [2, -1], [1, -1], [2, -1]] * 2], dtype=np.int32)
        self.manager.submit_feedback(data, generation=frame.generation, miss_counts=np.array([[0, 1, 1]]))
        self.manager.wait_pending()
        selected.record_miss_percent.assert_called_once_with(50.0)

    def test_unpadded_feedback_reuses_the_d2h_row(self):
        lru = self.prepare().rows[0].lru
        lru.resize(self.hot.history_capacity, self.hot.history_capacity)
        frames = self.manager._feedback_frames()
        feedback = np.arange(4, dtype=np.int32).reshape(1, 4, 1)
        with patch.object(lru, "commit", wraps=lru.commit) as commit, patch.object(lru, "resize") as resize:
            self.assertEqual(self.manager._commit(frames, feedback, None), 4)
            self.assertTrue(np.shares_memory(commit.call_args.args[0], feedback))
            resize.assert_not_called()
        feedback.fill(-1)
        self.assertEqual(int(lru.unique[0]), 4)

    def test_invalid_feedback_never_changes_lru(self):
        row = self.prepare().rows[0]
        frames = (
            (
                ((row.lru, self.hot.slot_capacity, self.hot.history_capacity, self.hot.history_capacity),),
                np.array([0, 4], np.int32),
            ),
        )
        before = row.lru.version
        for value, counts, error in (
            (0, [[-1, -1]], RuntimeError),
            (-2, [[0, 0]], ValueError),
            (self.hot.slot_capacity, [[0, 0]], ValueError),
        ):
            with self.assertRaises(error):
                self.manager._commit(frames, np.full((1, 4, 1), value, np.int32), None, np.array(counts))
        self.assertEqual(row.lru.version, before)

    def test_fused_device_failure_prevents_lru_commit(self):
        row = self.prepare().rows[0]
        frames = ((((row.lru, self.hot.slot_capacity),), np.array([0, 4], np.int32)),)
        before = row.lru.version
        with self.assertRaisesRegex(RuntimeError, "transport_failure.*cq_error.*6.*timeout"):
            self.manager._commit(
                frames, np.zeros((1, 4, 1), np.int32), None, device_errors=np.array([[(6 << 16) | 4]], np.int32)
            )
        with self.assertRaisesRegex(
            RuntimeError, "cq_status.*18.*cq_sub_status.*52.*transport_failure.*error_completion"
        ):
            self.manager._commit(
                frames,
                np.zeros((1, 4, 1), np.int32),
                None,
                device_errors=np.array([[(0x1234 << 16) | (7 << 9) | 4]], np.int32),
            )
        self.assertEqual(row.lru.version, before)

    def test_fused_failure_reports_existing_device_state_and_padding(self):
        row = self.prepare().rows[0]
        frames = ((((row.lru, self.hot.slot_capacity),), np.array([0, 4], np.int32)),)
        rows = np.zeros((1, 2, 256), np.int32)
        rows[0, 0, [9, 11, 211, 247, 248, 249]] = [64, 7, 1, 123, 1, 0x00870042]
        before = row.lru.version
        with self.assertRaises(RuntimeError) as caught:
            self.manager._commit(
                frames,
                np.zeros((1, 4, 1), np.int32),
                None,
                miss_counts=rows,
                device_errors=np.array([[4, 1]], np.int32),
                traffic=True,
            )
        message = str(caught.exception)
        for expected in (
            "failed_rows=2",
            "active_failed_rows=1",
            "'final_q_errors': [2, 0, 7, 0]",
            "'status': 4",
            "'final_q_sources': ['safe_get', None, 'conflict_get', None]",
            "'prefetch_error': 7",
            "'final_reads': 123",
            "'active': False",
        ):
            self.assertIn(expected, message)
        self.assertEqual(row.lru.version, before)

    def test_fused_slot_feedback_does_not_invent_selected_miss_counts(self):
        frame = self.prepare()
        feedback = np.array([[[1, 2], [2, 1], [8192, -1], [1, 2]]], dtype=np.int32)
        with patch.object(self.manager.miss_stats, "record") as record:
            self.manager.submit_feedback(feedback, generation=frame.generation)
            self.manager.wait_pending()
        self.assertEqual(frame.rows[0].lru.unique[0], 2)
        self.assertTrue(np.all(frame.rows[0].lru.hot_snapshot[0] < self.hot.history_capacity))
        record.assert_not_called()

    def test_fifo_feedback_does_not_block_next_prepare(self):
        row = self.prepare().rows[0]
        entered, proceed = threading.Event(), threading.Event()
        original = self.manager._commit

        def delayed(*args):
            entered.set()
            if not proceed.wait(5):
                raise RuntimeError("test feedback stalled")
            return original(*args)

        try:
            with patch.object(self.manager, "_commit", side_effect=delayed):
                self.submit(1)
            self.assertTrue(entered.wait(2))
            with ThreadPoolExecutor(1) as executor:
                job = executor.submit(self.prepare, 4100)
                try:
                    job.result(timeout=1)
                finally:
                    proceed.set()
            self.submit(2)
            self.manager.wait_pending()
            self.assertEqual(row.lru.tail[0], 2)
            self.assertEqual(row.lru.previous[0, 2], 1)
        finally:
            proceed.set()

    def test_reorder_release_and_stale_feedback(self):
        frame = self.prepare(ids=("b", "a"))
        a_lru = frame.rows[1].lru
        ((first, offsets),) = self.manager._feedback_frames()
        frame.query_offsets[:] = [0, 1, 5]
        ((second, current),) = self.manager._feedback_frames()
        self.assertIs(first, second)
        self.assertEqual((offsets.tolist(), current.tolist()), ([0, 4, 8], [0, 1, 5]))

        frame = self.prepare(4100, ("a", "b"))
        self.assertIs(frame.rows[0].lru, a_lru)
        ((reordered, _),) = self.manager._feedback_frames()
        self.assertIs(reordered[0][0], a_lru)
        with patch.object(self.hot, "hbm_bindings", {"a": (True, ())}):
            ((mixed, _),) = self.manager._feedback_frames()
            self.assertIsNone(mixed[0][0])
            self.assertIs(mixed[1][0], first[0][0])
        generation = frame.generation
        self.writer.release_requests(("a",))
        self.assertIsNone(self.manager._feedback_bindings)
        self.assertNotIn(("a", 0), self.manager.owners)
        self.assertNotIn("a", self.hot.owners)
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            self.manager.submit_feedback(np.zeros((1, 8, 1), np.int32), generation=generation)

    def test_summary_one_line_per_card(self):
        stats = type(self.manager.miss_stats)(2, "DP0 TP3 NPU3")
        stats.record(np.array([[1, 0], [0, 1]]), np.array([[2, 2], [4, 4]]))
        with self.assertLogs("vllm", level="INFO") as logs:
            stats.flush()
        self.assertEqual(len(logs.output), 1)
        self.assertIn("overall_miss_pct=16.667", logs.output[0])
        self.assertIn("request_rounds=2", logs.output[0])


class TestSlotLRU(unittest.TestCase):
    def test_grow_preserves_order_and_supports_large_slots(self):
        row = SlotLRU()
        row.resize(131072, 128)
        row.commit(np.array([0, 1], dtype=np.int32))
        row.resize(131072, 130560)
        self.assertEqual(row.slots[0, :3].tolist(), [2, 3, 4])
        self.assertEqual(row.next.dtype, np.int32)
        self.assertEqual(row.bitmap.shape, (1, 4096))
        row.commit(np.array([130000], dtype=np.int32))
        self.assertEqual(row.tail[0], 130000)
        self.assertEqual(row.next[0, 129999], 130001)
        row.resize(131072, 0)
        self.assertTrue(np.all(row.slots == -1))
        self.assertFalse(np.any(row.bitmap))


if __name__ == "__main__":
    unittest.main()
