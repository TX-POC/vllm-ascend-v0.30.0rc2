# SPDX-License-Identifier: Apache-2.0
"""Native MTP completion/skip proofs with byte-accurate dual-Pull substitutes."""

import unittest
from concurrent.futures import Future
from threading import Event
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import test_kvaf_pd_flow as flow
import torch


class _MTPFixture(unittest.TestCase):
    setUp = flow.TestPDFlow.setUp
    memories_for = staticmethod(flow.TestPDFlow.memories_for)
    value = staticmethod(flow.TestPDFlow.value)
    prefill = flow.TestPDFlow.prefill
    seed = flow.TestPDFlow.seed

    def _limits(self, limit):
        self.receiver.draft_limit = limit
        for sender in self.senders:
            sender.draft_limit = limit

    def _metadata(self, sender, tokens, previous, final, *, start=0):
        rank = sender.tp_rank % 4
        blocks = ((rank + 1, 6, 0, 5), (4, rank, 7, 6), (3, 0, 6, 1), (5, rank + 1, 0, 7))
        self.prefill(sender, tokens, blocks, start=start)
        return NS(
            requests={
                "r": NS(
                    remote_tp_size=1,
                    remote_host="127.0.0.1",
                    remote_port=self.receiver.server.port,
                    local_block_ids=blocks,
                    local_transed_tokens=previous,
                    local_computed_tokens=tokens,
                    prompt_len=self.receiver.requests["r"]["seed"].tokens,
                    chunk_finish=final,
                )
            },
            generations={"r": "a1"},
        )

    def _chunk(self, tokens, *, previous=0, final=True, skipped=False, graph=False, participants=None):
        participants = self.senders if participants is None else participants
        for sender in participants:
            sender.bind(self._metadata(sender, tokens, previous, final))
            if not graph:
                for layer, memory in sender.memories.items():
                    if memory.offload_main:
                        sender.written(layer)
            if skipped:
                sender.skip_drafting(sender.draft_limit)
                # Native DP dummy execution can call the MTP write hook. Those
                # bytes do not belong to the real request, even after success.
                sender.written("mtp")
                sender.written("mtp")
            else:
                if not graph:
                    sender.written("mtp")
                sender.complete_drafting()
            sender.finalize()
            sender.complete_forward()
        for sender in participants:
            sender.wait_all()

    def _mtp_sequences(self):
        return tuple(
            registration.owner.npu.per_mr.get(registration.metadata.mr_id, 0)
            for sender in self.senders
            for (_, layer), registration in sender.registrations.items()
            if layer == "mtp"
        )

    def _assert_target_payload(self, tokens):
        targets = {name: memory for name, memory in self.memories.items() if memory.offload_main}
        with patch.object(self, "memories", targets):
            flow.TestPDFlow.assert_payload(self, tokens)


class TestPDDedicatedMTP(_MTPFixture):
    def setUp(self):
        super().setUp(tp_size=1, p_mtp=1, d_mtp=3, prefill_overlap=True)

    def test_draft_transfers_while_target_owns_its_source_channel(self):
        sender = self.senders[0]
        target = sender.source_groups[self.endpoint, "target"]
        draft = sender.source_groups[self.endpoint, "mtp"]
        self.assertEqual(set(target.layers), {"l0", "l2"})
        self.assertEqual(set(draft.layers), {"mtp"})
        self.assertIsNone(draft.cpu)
        self.assertIsNot(target.npu, draft.npu)
        self.assertEqual(len(self.sdk.sources), 5)
        self.assertIsNot(sender._executors["target"], sender._executors["mtp"])
        self.assertNotEqual(target.identity, draft.identity)
        draft_view = draft.layers["mtp"]
        with self.assertRaisesRegex(ValueError, "source path 'cpu'"):
            draft_view.ready("cpu", Mock())
        self.assertFalse(draft.batches)

        self.seed(129)
        self._chunk(128, final=False)
        sender.bind(self._metadata(sender, 129, 128, True, start=128))
        with target.operation(sender.config.timeout):
            for layer in sender.memories:
                sender.written(layer)
            sender.complete_drafting()
            sender.complete_forward()
            sender.wait_layer("mtp")
            self.assertEqual(draft.npu.sequence, 2)
            self.assertFalse(sender.futures["l0"].done())
            self.assertFalse(self.receiver.get_finished())
            self.assertFalse(sender.get_finished({"r"}))
        sender.wait_all()
        self.assertEqual(self.receiver.get_finished(), {"r"})
        self.assertEqual(sender.get_finished(set()), {"r"})
        flow.TestPDFlow.assert_payload(self, 129)


class TestPDPrefillOverlap(_MTPFixture):
    def setUp(self):
        super().setUp(tp_size=1, p_mtp=1, prefill_overlap=True)
        self._limits(512)

    def test_next_chunk_keeps_original_source_bytes_while_prior_layer_is_pending(self):
        self.seed(129)
        sender = self.senders[0]
        first_layer_queued, release_first_layer = Event(), Event()

        def wait_production():
            first_layer_queued.set()
            if not release_first_layer.wait(10):
                raise TimeoutError("test did not release the first layer")

        first_event = NS(synchronize=wait_production)
        events = iter([first_event] + [Mock() for _ in range(2 * len(sender.memories) - 1)])
        sender.event_factory = lambda: next(events)
        try:
            sender.bind(self._metadata(sender, 128, 0, False))
            for layer in sender.memories:
                sender.written(layer)
            sender.complete_drafting()
            sender.complete_forward()
            self.assertTrue(first_layer_queued.wait(3))
            self.assertFalse(self.receiver.get_finished())

            # The first frame reads block 1 (main) and block 4 (Indexer).
            # Native target forward can write the second page before it completes.
            metadata = self._metadata(sender, 129, 128, True, start=129)
            tables = metadata.requests["r"].local_block_ids
            sender.bind(metadata)
            sender.wait_all({0: {6}, 1: {0}})
            sender.wait_layer_before_write("l0")
            self.assertFalse(sender.futures["l0"].done())
            sender.wait_draft()
            self.prefill(sender, 129, tables, start=128)
            for layer in sender.memories:
                sender.written(layer)
            sender.complete_drafting()
            sender.complete_forward()
            self.assertFalse(sender.get_finished({"r"}))
            self.assertFalse(self.receiver.get_finished())
        finally:
            release_first_layer.set()

        sender.wait_all()
        self.assertEqual(sender.get_finished(set()), {"r"})
        self.assertEqual(self.receiver.get_finished(), {"r"})
        flow.TestPDFlow.assert_payload(self, 129)

    def test_next_draft_writes_disjoint_blocks_before_prior_read_completes(self):
        self.seed(257)
        sender = self.senders[0]
        started, release = Event(), Event()

        def hold_first_draft():
            started.set()
            if not release.wait(10):
                raise TimeoutError("test did not release the first draft read")

        tables = ((1, 6, 2, 5), (4, 2, 7, 6), (3, 2, 6, 1), (5, 1, 2, 7))
        first = self._metadata(sender, 128, 0, False)
        first.requests["r"].local_block_ids = tables
        sender.bind(first)
        for layer, memory in sender.memories.items():
            if memory.offload_main:
                sender.written(layer)
        sender.wait_all()
        sender.event_factory = lambda: NS(synchronize=hold_first_draft)
        sender.written("mtp")
        sender.complete_drafting()
        sender.complete_forward()
        previous = sender.futures["mtp"]
        record_event = Mock(side_effect=lambda: NS(synchronize=lambda: None))
        wait_tracked_reads = sender._wait_tracked_reads

        def wait_for_capacity(reads):
            if reads:
                record_event.assert_called_once()
                self.assertEqual(len(sender._source_reads["mtp"]), 2)
                self.assertIs(reads[0].future, previous)
                self.assertFalse(previous.done())
                self.assertFalse(self.receiver.get_finished())
                release.set()
            return wait_tracked_reads(reads)

        try:
            self.assertTrue(started.wait(3))
            with patch.object(sender, "_wait_tracked_reads", side_effect=wait_for_capacity):
                for index, (start, stop) in enumerate(((128, 256), (256, 257)), start=1):
                    final = stop == 257
                    metadata = self._metadata(sender, stop, start, final, start=stop)
                    metadata.requests["r"].local_block_ids = tables
                    sender.bind(metadata)
                    sender.wait_all({group: {tables[group][index]} for group in (0, 1)})
                    self.assertFalse(previous.done())
                    sender.wait_draft({group: {tables[group][index]} for group in (2, 3)})
                    sender.wait_layer_before_write("mtp")
                    self.assertFalse(previous.done())
                    self.prefill(sender, stop, tables, start=start)
                    sender.event_factory = record_event
                    for layer in ("l0", "l1", "l2", "l3"):
                        sender.written(layer)
                        sender.wait_layer(layer)
                    record_event.reset_mock()
                    sender.written("mtp")
                    sender.end_draft_writes()
                    sender.complete_drafting()
                    sender.complete_forward()
                    if not final:
                        self.assertFalse(sender.futures["mtp"].done())
                        self.assertFalse(self.receiver.get_finished())
        finally:
            release.set()

        sender.wait_all()
        self.assertEqual(sender.get_finished({"r"}), {"r"})
        self.assertEqual(self.receiver.get_finished(), {"r"})
        flow.TestPDFlow.assert_payload(self, 257)

    def test_waits_for_intersecting_blocks(self):
        sender = self.senders[0]

        def read(frame, block):
            pending = Mock(spec=Future)
            pending.done.return_value = False
            return flow.SENDER._SourceRead(frame, "l0", (("r", "generation"),), {0: {block}}, pending)

        oldest, latest = read(1, 1), read(2, 2)
        sender._source_reads["l0"] = [oldest, latest]
        sender.wait_all({0: {3}})
        oldest.future.result.assert_not_called()
        sender.wait_all({0: {1}})
        oldest.future.result.assert_called_once()
        latest.future.result.assert_not_called()
        oldest.future.done.return_value = True
        sender.wait_all({0: {2}})
        latest.future.result.assert_called_once()
        latest.future.done.return_value = True
        latest.future.result.side_effect = RuntimeError("Pull status unresolved")
        with self.assertRaisesRegex(RuntimeError, "Pull status unresolved"):
            sender.wait_all({0: {3}})

    def test_native_update_fences_destinations_across_target_and_draft_without_releasing_pages(self):
        sender = self.senders[0]
        target, draft, unknown = (Mock(spec=Future) for _ in range(3))
        for future in (target, draft, unknown):
            future.done.return_value = False
        identity = (("r", "a1"),)
        sender._source_reads["l0"] = [flow.SENDER._SourceRead(1, "l0", identity, {0: {2}}, target)]
        sender._source_reads["mtp"] = [flow.SENDER._SourceRead(1, "mtp", identity, {3: {5}}, draft)]
        sender._source_reads["l1"] = [flow.SENDER._SourceRead(1, "l1", identity, None, unknown)]
        sender._checked_frame = sender._checked_draft_frame = 1
        sender.wait_cache_update(set())
        self.assertIsNone(sender._checked_frame)
        self.assertIsNone(sender._checked_draft_frame)
        unknown.result.assert_not_called()
        sender.wait_cache_update({5})
        draft.result.assert_called_once()
        unknown.result.assert_called_once()
        target.result.assert_not_called()
        self.assertEqual(len(sender._pending_source_reads()), 3)
        sender.wait_cache_update({2})
        target.result.assert_called_once()
        draft.result.assert_called_once()
        target.done.return_value = True
        target.result.side_effect = RuntimeError("ACK failed")
        with self.assertRaisesRegex(RuntimeError, "ACK failed"):
            sender.wait_cache_update(())

    def test_full_target_layer_waits_only_when_submitting_its_send(self):
        self.seed(129)
        sender = self.senders[0]
        sender._frame = 3
        pending = [Mock(spec=Future) for _ in range(3)]
        for future in pending:
            future.done.return_value = False
        oldest, second, latest = pending
        sender._source_reads["l3"] = [
            flow.SENDER._SourceRead(block, "l3", (("r", "a1"),), {0: {block}}, future)
            for block, future in enumerate(pending, start=1)
        ]
        sender.futures["l3"] = latest
        sender.bind(self._metadata(sender, 129, 128, True))
        sender.wait_all({0: {6}})
        sender.wait_layer_before_write("l3")
        oldest.result.assert_not_called()
        latest.result.assert_not_called()

        sender.event_factory = Mock(return_value=Mock())
        new_future = Future()
        new_future.set_result(None)
        with (
            patch.object(sender._executors[sender._layer_group["l0"]], "submit", return_value=new_future) as submit_l0,
            patch.object(sender._executors[sender._layer_group["l3"]], "submit", return_value=new_future) as submit_l3,
        ):
            sender.written("l0")
            submit_l0.assert_called_once()
            oldest.result.assert_not_called()

            def confirm_oldest(timeout):
                self.assertEqual(sender.event_factory.call_count, 2)
                submit_l3.assert_not_called()

            oldest.result.side_effect = confirm_oldest
            sender.written("l3")
            submit_l3.assert_called_once()
        oldest.result.assert_called_once()
        latest.result.assert_not_called()
        second.result.assert_not_called()
        self.assertEqual(len(sender._source_reads["l3"]), 3)

    def test_unknown_draft_range_does_not_block_proven_target_write(self):
        sender = self.senders[0]
        future = Mock(spec=Future)
        future.done.return_value = False
        sender._source_reads["mtp"] = [flow.SENDER._SourceRead(1, "mtp", (("r", "a1"),), None, future)]
        sender.wait_all({0: {1}})
        future.result.assert_not_called()
        sender.wait_all()
        future.result.assert_called_once()

    def test_draft_proof_is_scoped_to_proposal_and_checks_split_indexer(self):
        sender = self.senders[0]
        sender._frame = 2
        future = Mock(spec=Future)
        future.done.return_value = False
        sender._source_reads["mtp"] = [flow.SENDER._SourceRead(1, "mtp", (("r", "a1"),), {2: {1}, 3: {4}}, future)]
        sender.futures["mtp"] = future
        # No intersection with either physical plane; the SFA entry hook
        # must not reintroduce the full barrier after the runner's check.
        sender.wait_draft({2: {2}, 3: {5}})
        sender.wait_layer_before_write("mtp")
        future.result.assert_not_called()
        sender.end_draft_writes()
        sender.wait_layer_before_write("mtp")
        future.result.assert_called_once()
        for blocks in ({2: {2}, 3: {4}}, {2: {2}}):
            future.result.reset_mock()
            sender.wait_draft(blocks)
            future.result.assert_called_once()
        future.done.return_value = True
        future.result.side_effect = RuntimeError("unconfirmed draft read")
        with self.assertRaisesRegex(RuntimeError, "unconfirmed draft read"):
            sender.wait_draft({2: {2}, 3: {5}})
        sender._source_reads.clear()
        sender.futures.clear()

    def test_finished_request_releases_only_its_own_sources(self):
        sender = self.senders[0]
        sender.active_requests = {"a": (NS(), "old"), "b": (NS(), "new")}
        sender.final_submitted = {"a", "b"}
        future = Future()
        sender._source_reads["l0"] = [flow.SENDER._SourceRead(1, "l0", (("b", "new"),), {0: {2}}, future)]
        self.assertEqual(sender.get_finished({"a", "b"}), {"a"})
        self.assertIn("b", sender.active_requests)
        future.set_result(None)
        self.assertEqual(sender.get_finished(set()), {"b"})


class TestPDEarlyMTPProduction(_MTPFixture):
    def setUp(self):
        super().setUp(tp_size=1, p_mtp=1, d_mtp=3, prefill_overlap=True)
        self.seed(128)

    def test_early_event_is_used_once_after_success_and_preserves_kv_bytes(self):
        sender = self.senders[0]
        sender.bind(self._metadata(sender, 128, 0, True))
        for layer, memory in sender.memories.items():
            if memory.offload_main:
                sender.written(layer)
        early = Mock()
        sender.stream_factory = Mock(return_value=object())
        sender.event_factory = Mock(return_value=early)
        sender.begin_draft_forward()
        sender.written("mtp")
        sender.written("mtp", write_hook=False)
        sender.record_draft_forward()
        sender.event_factory.assert_called_once()
        sender.finalize()
        self.assertNotIn("mtp", sender.futures)
        early.synchronize.assert_not_called()

        sender.complete_drafting()
        sender.complete_forward()
        sender.wait_all()
        sender._pending_source_reads()
        sender.event_factory.assert_called_once()
        early.synchronize.assert_called_once()
        self.assertEqual(self.receiver.get_finished(), {"r"})
        flow.TestPDFlow.assert_payload(self, 128)

    def test_missing_hook_changed_stream_or_extra_write_falls_back(self):
        sender = self.senders[0]
        stream, other_stream = object(), object()
        for case in (
            "no_hook",
            "capture_stream",
            "finalize_stream",
            "late_write",
            "extra_forward",
            "not_armed",
            "no_forward",
            "multiple_writes",
        ):
            with self.subTest(case=case), patch.object(sender, "_send_after") as send:
                sender.bind(self._metadata(sender, 128, 0, True))
                early, late = Mock(), Mock()
                sender.event_factory = Mock(side_effect=[early, late])
                sender.stream_factory = Mock(return_value=stream)
                if case != "not_armed":
                    sender.begin_draft_forward()
                if case != "no_hook":
                    sender.written("mtp")
                if case == "multiple_writes":
                    sender.written("mtp")
                if case == "capture_stream":
                    sender.stream_factory.return_value = other_stream
                if case != "no_forward":
                    sender.record_draft_forward()
                if case == "finalize_stream":
                    sender.stream_factory.return_value = other_stream
                if case == "late_write":
                    sender.written("mtp")
                if case == "extra_forward":
                    sender.record_draft_forward()
                sender.complete_drafting()
                sender.finalize()
                sender.wait_all()
                recorded_at_capture = case in ("finalize_stream", "late_write", "extra_forward")
                self.assertEqual(sender.event_factory.call_count, 2 if recorded_at_capture else 1)
                self.assertIs(send.call_args.args[3], late if recorded_at_capture else early)

    def test_aborted_proposal_does_not_publish_a_partially_written_draft(self):
        sender = self.senders[0]
        sender.bind(self._metadata(sender, 128, 0, True))
        early = Mock()
        sender.stream_factory = Mock(return_value=object())
        sender.event_factory = Mock(return_value=early)
        sender.begin_draft_forward()
        sender.written("mtp")
        sender.record_draft_forward()
        sender.abort_draft_forward()
        sender.finalize()
        self.assertNotIn("mtp", sender.futures)
        early.synchronize.assert_not_called()


class TestPDMTPSkipFlow(_MTPFixture):
    def test_source_reuse_wait_is_attributed_to_previous_frame(self):
        self._limits(512)
        self.seed(129)
        sender = self.senders[0]
        sender.bind(self._metadata(sender, 128, 0, False))
        calls = []
        sender.request_observer = NS(record=lambda event, **fields: calls.append((event, fields)) or "span")
        with patch.object(sender, "futures", {"l0": object()}), patch.object(sender, "wait_layer") as wait:
            sender.wait_all()
        wait.assert_called_once_with("l0")
        self.assertEqual(
            calls,
            [
                ("begin", dict(name="P.source_reuse_wait", context={"request_ids": ("r",)})),
                ("end", dict(token="span", success=True, result=None)),
            ],
        )

    def test_near_limit_dummy_mtp_hooks_issue_no_dma_and_wait_for_all_tp_members(self):
        self._limits(300)
        self.seed(300)
        self._chunk(300, skipped=True, participants=self.senders[:3])
        self.assertFalse(self.receiver.get_finished())
        self.assertEqual(len(self.receiver.requests["r"]["final"]), 3 * len(self.memories))
        self.assertEqual(self._mtp_sequences(), (0,) * 4)
        self._chunk(300, skipped=True, participants=self.senders[3:])
        self.assertEqual(self.receiver.get_finished(), {"r"})
        self._assert_target_payload(300)
        self.assertTrue(torch.all(self.memories["mtp"].tensor == -1))
        self.assertEqual(self._mtp_sequences(), (0,) * 4)
        self.assertEqual(self.native.calls.count("submit"), 4)
        mtp_jobs = [job for job in self.receiver.jobs.values() if job.layer == "mtp"]
        self.assertEqual(len(mtp_jobs), 4)
        self.assertTrue(all(job.finished and job.count == {"cpu": 0, "npu": 0} for job in mtp_jobs))
        for sender in self.senders:
            self.assertEqual(sender.get_finished({"r"}), {"r"})

    def test_actual_early_mtp_chunk_then_native_skip_preserves_only_the_valid_prefix(self):
        self._limits(300)
        self.seed(300)
        self._chunk(128, final=False)
        sequences = self._mtp_sequences()
        self.assertTrue(any(sequences))
        self.assertFalse(self.receiver.get_finished())
        self._chunk(300, previous=128, skipped=True)
        self.assertEqual(self.receiver.get_finished(), {"r"})
        self.assertEqual(self._mtp_sequences(), sequences)
        self._assert_target_payload(300)
        memory = self.memories["mtp"]
        for plane, (name, tensor) in enumerate(memory.planes.items()):
            table = self.blocks[memory.groups[name]]
            for token in range(128):
                self.assertTrue(torch.all(tensor[table[0], token] == self.value(4, plane, token)))
            for token in range(128, 300):
                self.assertTrue(torch.all(tensor[table[token // 128], token % 128] == -1))

    def test_real_native_graph_proposal_completes_mtp_without_python_write_hooks(self):
        self._limits(512)
        self.seed(129)
        self._chunk(129, graph=True)
        self.assertEqual(self.receiver.get_finished(), {"r"})
        flow.TestPDFlow.assert_payload(self, 129)
        self.assertTrue(any(self._mtp_sequences()))
        self.assertFalse(any(sender.draft_written for sender in self.senders))
        self.assertTrue(all(sender.draft_completed for sender in self.senders))

    def test_sender_rejects_skipping_a_prompt_that_native_decode_can_draft(self):
        self._limits(512)
        self.seed(129)
        sender = self.senders[0]
        sender.bind(self._metadata(sender, 129, 0, True))
        with self.assertRaisesRegex(RuntimeError, "future D draft"):
            sender.skip_drafting(512)
        self.assertFalse(sender.draft_skipped)
        self.assertFalse(sender.dispatched)
        self.assertEqual(self._mtp_sequences(), (0,) * 4)

    def test_missing_required_mtp_is_not_promoted_by_target_graph_fallback(self):
        self._limits(512)
        self.seed(129)
        sender = self.senders[0]
        sender.bind(self._metadata(sender, 129, 0, True))
        with self.assertRaisesRegex(RuntimeError, "required PD layers.*mtp"):
            sender.complete_forward()
        sender.wait_all()
        self.assertFalse(self.receiver.get_finished())
        self.assertEqual(self._mtp_sequences(), (0,) * 4)
        self.assertIn("r", sender.forward_pending)

    def test_receiver_independently_rejects_skip_for_a_fit_prompt_and_for_target_kv(self):
        self._limits(512)
        self.seed(129)
        sender = self.senders[0]
        for layer in ("mtp", "l0"):
            with self.subTest(layer=layer), self.assertRaisesRegex(ValueError, "uninitialized"):
                self.receiver._plan(
                    dict(
                        request="r",
                        generation="a1",
                        producer=sender.producer,
                        cohort="P:0:0",
                        layer=layer,
                        member=0,
                        ratio=4,
                        tokens=129,
                        first=0,
                        final=True,
                        tables=sender.memories[layer].tables(self.blocks),
                        draft_skipped=True,
                    )
                )
        self.assertFalse(self.receiver.jobs)
        self.assertFalse(self.receiver.get_finished())

    def test_p_d_drafter_limit_mismatch_is_rejected_before_memory_registration(self):
        self.receiver.draft_limit = 512
        sender = self.senders[0]
        sender.draft_limit = 300
        before = len(self.sdk.sources), len(self.receiver.sources), dict(sender.registrations)
        with self.assertRaisesRegex(ValueError, "drafter limits"):
            sender._register_peer(self.endpoint)
        self.assertEqual((len(self.sdk.sources), len(self.receiver.sources), sender.registrations), before)

    def test_legacy_p3_rejects_a_different_decode_width_before_registration(self):
        self.receiver.num_spec_tokens = 2
        sender = self.senders[0]
        before = len(self.sdk.sources), len(self.receiver.sources), dict(sender.registrations)
        with self.assertRaisesRegex(ValueError, "P=3, D=2"):
            sender._register_peer(self.endpoint)
        self.assertEqual((len(self.sdk.sources), len(self.receiver.sources), sender.registrations), before)

    def test_skip_cannot_bypass_contributor_or_progress_validation(self):
        self._limits(300)
        self.seed(300)
        sender = self.senders[0]
        message = dict(
            request="r",
            generation="a1",
            producer=sender.producer,
            cohort="P:0:0",
            layer="mtp",
            member=0,
            ratio=4,
            tokens=300,
            first=0,
            final=True,
            tables=sender.memories["mtp"].tables(self.blocks),
            draft_skipped=True,
        )
        for invalid in (
            dict(member=4),
            dict(ratio=0),
            dict(first=-1),
            dict(tokens=True),
            dict(first=3),
            dict(draft_skipped="true"),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.receiver._plan(dict(message, **invalid))
        self.assertFalse(self.receiver.jobs)
        self.assertFalse(self.receiver.get_finished())


class TestPDAsymmetricMTP(_MTPFixture):
    def setUp(self):
        flow.TestPDFlow.setUp(self, p_mtp=1, d_mtp=3)

    def test_p_mtp1_supplies_draft_history_at_and_above_d_limit_boundary(self):
        self._limits(300)
        for tokens in (297, 298, 299):
            with self.subTest(tokens=tokens):
                self.seed(tokens)
                self._chunk(128, final=False)
                self.assertFalse(self.receiver.get_finished())
                self._chunk(tokens, previous=128)
                self.assertEqual(self.receiver.get_finished(), {"r"})
                flow.TestPDFlow.assert_payload(self, tokens)
                for sender in self.senders:
                    self.assertEqual(sender.get_finished({"r"}), {"r"})
                self.receiver.release({"r"})


if __name__ == "__main__":
    unittest.main()
