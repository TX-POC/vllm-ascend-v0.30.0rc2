# SPDX-License-Identifier: Apache-2.0
"""Verify producer-issued WRITE and K Pull through the real PD control socket."""

import importlib
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Barrier, Event, RLock, get_native_id
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_kvaf_pd_diagnostics as diagnostics
import test_kvaf_pd_flow as flow
import torch


class PushSDK(flow.SDK):
    def __init__(self):
        super().__init__()
        self.targets = {}
        self.writes = []
        self.failure = None

    def NpuPullHbmSource(self, **kwargs):
        raise AssertionError("READ source created for an enabled WRITE path")

    def NpuPushHbmTarget(self):
        sdk = self

        class Export:
            def register(self, tensors, *, initiator, stream):
                assert initiator["version"] == 2
                sdk.targets[id(self)] = tensors
                return {"target_id": id(self), "epoch": 1}

            def shutdown(self):
                sdk.targets.pop(id(self), None)

        return Export()

    def NpuHbmPushInitiator(self, **kwargs):
        sdk = self

        class Initiator:
            def __init__(self):
                self.sources = {}

            def listen(self, *args, **kwargs):
                return {"version": 2}

            def bind_source(self, target, mr, tensor):
                self.sources[target["target_id"], mr] = tensor

            def batch_write(self, target, mr, sources, destinations, lengths, *, stream):
                src = self.sources[target["target_id"], mr].view(torch.uint8)
                dst = sdk.targets[target["target_id"]][mr - 2].view(torch.uint8)
                sdk.writes.append((target["target_id"], mr, len(sources)))
                if sdk.failure is not None:
                    return "failed", sdk.failure
                for source, destination, nbytes in zip(sources, destinations, lengths):
                    dst[destination : destination + nbytes] = src[source : source + nbytes]
                return "done", ""

            def shutdown(self):
                self.sources.clear()

        return Initiator()


class TestPushPipeline(unittest.TestCase):
    def test_pipeline_binds_each_worker_before_admission_and_propagates_startup_failure(self):
        bound = []
        pipeline = flow.SENDER.PushPipeline("target", 2, activate=lambda: bound.append(get_native_id()))
        try:
            self.assertEqual(len(set(bound)), 2)
            pipeline.submit("d", "l0", [lambda: self.assertIn(get_native_id(), bound)]).result(timeout=2)
            self.assertEqual(len(bound), 2)
        finally:
            pipeline.shutdown(wait=True)
        with self.assertRaisesRegex(RuntimeError, "bind failed"):
            flow.SENDER.PushPipeline("target", 2, activate=Mock(side_effect=RuntimeError("bind failed")))

    def test_completion_and_window_preserve_chunk_cursor_and_release_order(self):
        ready, cpu = Future(), Future()
        ready.set_result(None)
        resume, started, release_write = Event(), Event(), Event()
        issued = [Event() for _ in range(5)]

        def finish():
            started.set()
            self.assertTrue(resume.wait(4))

        def slow_write():
            issued[3].set()
            self.assertTrue(release_write.wait(4))

        with ThreadPoolExecutor(max_workers=1) as completions:
            pipeline = flow.SENDER.PushPipeline(
                "target", 1, schedule_requests=True, completions=completions, wide_window=True
            )

            def submit(key, layer, start):
                return pipeline.submit_requests("d", layer, ready, [((key, key), start)])[0]

            try:
                head = submit("a", "l0", lambda: flow.SENDER.PendingPush(cpu, finish))
                second = submit("b", "l1", issued[0].set)
                self.assertTrue(issued[0].wait(2))
                duplicate = submit("b", "l1", issued[1].set)
                others = [submit("c", str(i), slow_write if i == 3 else issued[i].set) for i in range(2, 5)]
                self.assertTrue(issued[3].wait(2))
                cpu.set_result(None)
                self.assertTrue(started.wait(2), "Complete waited for a later WRITE")
                release_write.set()
                peer = pipeline.submit_requests("peer", "l0", ready, [(("d", "d"), lambda: None)])
                peer[0].result(timeout=2)
                self.assertFalse(issued[1].is_set())
                self.assertFalse(issued[4].is_set())
                self.assertFalse(head.done())
                self.assertFalse(second.done())
            finally:
                release_write.set()
                resume.set()
                if not cpu.done():
                    cpu.set_result(None)
                pipeline.shutdown(wait=True)
            for result in (head, second, duplicate, *others):
                result.result(timeout=1)
            self.assertTrue(all(event.is_set() for event in issued))

    def test_failed_completion_poison_is_scoped_to_one_peer(self):
        ready, cpu = Future(), Future()
        ready.set_result(None)
        completing, writing = Event(), Event()
        duplicate, drain = Mock(), Mock()

        def fail():
            completing.set()
            raise RuntimeError("lost completion")

        def write():
            writing.set()
            self.assertTrue(completing.wait(3))
            return flow.SENDER.PendingPush(None, drain)

        finish = Mock(side_effect=fail)
        with ThreadPoolExecutor(max_workers=1) as completions:
            pipeline = flow.SENDER.PushPipeline("target", 1, schedule_requests=True, completions=completions)
            try:
                results = pipeline.submit_requests(
                    "d",
                    "l0",
                    ready,
                    [
                        (("a", "g"), lambda: flow.SENDER.PendingPush(cpu, finish)),
                        (("a", "g"), duplicate),
                        (("b", "h"), write),
                    ],
                )
                self.assertTrue(writing.wait(2))
                cpu.set_result(None)
                for result in results:
                    with self.assertRaisesRegex(RuntimeError, "lost completion"):
                        result.result(timeout=2)
                finish.assert_called_once()
                drain.assert_called_once()
                duplicate.assert_not_called()
                pipeline.submit_requests("other", "l0", ready, [(("a", "g"), lambda: None)])[0].result(timeout=2)
            finally:
                if not cpu.done():
                    cpu.set_result(None)
                pipeline.shutdown(wait=True)

    def test_wide_window_stops_planning_on_non_head_pull_failure(self):
        ready, first, failed = Future(), Future(), Future()
        ready.set_result(None)
        started, busy, resume = Event(), Event(), Event()
        later = Mock()

        def second():
            started.set()
            return flow.SENDER.PendingPush(failed, failed.result)

        def pause():
            busy.set()
            self.assertTrue(resume.wait(3))

        pipeline = flow.SENDER.PushPipeline("target", 1, schedule_requests=True, wide_window=True)
        try:
            head, tail = pipeline.submit_requests(
                "d",
                "l0",
                ready,
                [(("a", "g"), lambda: flow.SENDER.PendingPush(first, first.result)), (("b", "g"), second)],
            )
            self.assertTrue(started.wait(2))
            # Occupy the only issuer while the non-head Pull fails. Stop
            # both an already queued issuer and the next admission.
            other = pipeline.submit_requests("other", "l0", ready, [(("d", "g"), pause)])[0]
            self.assertTrue(busy.wait(2))
            queued = pipeline.submit_requests("d", "l2", ready, [(("c", "g"), later)])[0]
            failed.set_exception(RuntimeError("lost Pull"))
            following = pipeline.submit_requests("d", "l4", ready, [(("c", "g"), later)])[0]
            resume.set()
            other.result(timeout=2)
            first.set_result(None)
            head.result(timeout=2)
            for result in (tail, queued, following):
                with self.assertRaisesRegex(RuntimeError, "lost Pull"):
                    result.result(timeout=2)
            later.assert_not_called()
        finally:
            resume.set()
            for dep in (first, failed):
                if not dep.done():
                    dep.set_result(None)
            pipeline.shutdown(wait=True)

    def test_ready_write_overlaps_complete_but_keeps_the_source_pinned(self):
        self._check_ready_write_overlap(scheduler=False)
        self._check_ready_write_overlap(scheduler=True)

    def _check_ready_write_overlap(self, *, scheduler):
        pipeline = flow.SENDER.PushPipeline("target", 2, schedule_requests=scheduler)
        ready, cpu = Future(), Future()
        ready.set_result(None)
        cpu.set_result(None)
        completing, writing, resume = Event(), Event(), Event()

        def complete():
            completing.set()
            self.assertTrue(resume.wait(3))

        def start():
            return flow.SENDER.PendingPush(cpu, complete)

        try:
            if scheduler:
                first, second = pipeline.submit_requests(
                    "d", "l0", ready, [(("a", "a1"), start), (("b", "b1"), writing.set)]
                )
            else:
                first = pipeline.submit("d", "l0", [start])
                second = pipeline.submit("d", "l2", [writing.set])
            self.assertTrue(completing.wait(2))
            self.assertTrue(writing.wait(2))
            self.assertFalse(first.done())
            self.assertFalse(second.done())
        finally:
            resume.set()
            pipeline.shutdown(wait=True)
        first.result(timeout=1)
        second.result(timeout=1)

    def test_pull_finishing_during_next_write_retires_on_free_worker(self):
        # Default two-slot window without a dedicated completion pool.
        pipeline = flow.SENDER.PushPipeline("target", 2, schedule_requests=True)
        ready, cpu = Future(), Future()
        ready.set_result(None)
        writing, resume, completed = Event(), Event(), Event()

        def write():
            writing.set()
            self.assertTrue(resume.wait(4))

        try:
            head = pipeline.submit_requests(
                "d", "l0", ready, [(("a", "a1"), lambda: flow.SENDER.PendingPush(cpu, completed.set))]
            )[0]
            sibling = pipeline.submit_requests("d", "l2", ready, [(("a", "a1"), write)])[0]
            self.assertTrue(writing.wait(2))
            self.assertFalse(head.done())
            cpu.set_result(None)
            head.result(timeout=2)
            self.assertTrue(completed.is_set())
            self.assertFalse(sibling.done())
        finally:
            resume.set()
            if not cpu.done():
                cpu.set_result(None)
            pipeline.shutdown(wait=True)
        sibling.result(timeout=1)

    def test_ready_requests_share_a_peer_without_bypassing_chunk_order(self):
        pipeline = flow.SENDER.PushPipeline("target", 1, schedule_requests=True)
        ready, pull, waiting = Future(), Future(), Future()
        ready.set_result(None)
        issued = Event()
        calls = []

        def submit(request, layer, start, gate=ready):
            return pipeline.submit_requests("d", layer, gate, [((request, request), start)])[0]

        def first():
            calls.append("first")
            return flow.SENDER.PendingPush(pull, lambda: calls.append("complete"))

        try:
            parked = submit("cold", "l0", lambda: calls.append("cold"), waiting)
            old = submit("a", "l0", first)
            next_chunk = submit("a", "l0", lambda: calls.append("next"))
            sibling = submit("b", "l0", issued.set)
            self.assertTrue(issued.wait(2))
            self.assertEqual(calls, ["first"])
            self.assertFalse(old.done())
            self.assertFalse(sibling.done())
            pull.set_result(None)
            next_chunk.result(timeout=2)
            sibling.result(timeout=2)
            self.assertEqual(calls, ["first", "complete", "next"])
            waiting.set_exception(RuntimeError("producer event failed"))
            with self.assertRaisesRegex(RuntimeError, "producer event failed"):
                parked.result(timeout=2)
            self.assertNotIn("cold", calls)
        finally:
            for gate in (waiting, pull):
                if not gate.done():
                    gate.set_result(None)
            pipeline.shutdown(wait=True)

    def test_window_and_chunk_order_do_not_pin_a_worker(self):
        pipeline = flow.SENDER.PushPipeline("target", 1)
        cpu, lookahead = Future(), Future()
        issued = Event()
        calls = []

        def begin(name, pull):
            calls.append(name)
            if pull is lookahead:
                issued.set()
            return flow.SENDER.PendingPush(pull, lambda: calls.append(f"complete {name}"))

        try:
            first = pipeline.submit("a", "l0", [lambda: begin("first", cpu)])
            second = pipeline.submit("a", "l2", [lambda: begin("second", lookahead)])
            third = pipeline.submit("a", "l4", [lambda: calls.append("third")])
            # Both slots can park without preventing an independent peer.
            self.assertTrue(issued.wait(2))
            pipeline.submit("b", "l0", [lambda: None]).result(timeout=2)
            self.assertEqual(calls, ["first", "second"])
            self.assertFalse(first.done())
            self.assertFalse(second.done())
            self.assertFalse(third.done())
            lookahead.set_result(None)
            self.assertFalse(second.done())
        finally:
            if not lookahead.done():
                lookahead.set_result(None)
            cpu.set_result(None)
            pipeline.shutdown(wait=True)
        self.assertEqual(calls, ["first", "second", "complete first", "complete second", "third"])
        third.result(timeout=1)

    def test_failed_cpu_preserves_write_proof_and_blocks_same_layer_and_followers(self):
        pipeline = flow.SENDER.PushPipeline("target", 1)
        cpu = Future()
        sender = flow.SENDER.Sender.__new__(flow.SENDER.Sender)
        sender.request_observer = None
        sender.diagnostics = None
        sender._push_cpu_executor = Mock()
        sender._push_cpu_executor.submit.return_value = cpu
        sender._issue_push_write = Mock(return_value={"state": "done"})
        sender._retry_push_metadata = Mock()
        sender._complete_job = Mock()
        started = Event()
        next_chunk = Mock(return_value=None)

        def begin():
            pending = sender._pipeline_target(
                "a", Mock(), {"generation": "g"}, {"job": "j", "count": {"npu": 1, "cpu": 1}}, Mock(), None, None
            )
            started.set()
            return pending

        try:
            first = pipeline.submit("a", "l0", [begin])
            second = pipeline.submit("a", "l0", [next_chunk])
            self.assertTrue(started.wait(2))
            pipeline.submit("b", "l0", [lambda: None]).result(timeout=2)
            next_chunk.assert_not_called()
            cpu.set_exception(RuntimeError("lost CPU proof"))
            for result in (first, second):
                with self.assertRaisesRegex(RuntimeError, "lost CPU proof"):
                    result.result(timeout=2)
            with self.assertRaisesRegex(RuntimeError, "unresolved"):
                pipeline.submit("a", "l2", [next_chunk])
            next_chunk.assert_not_called()
            sender._complete_job.assert_not_called()
            sender._retry_push_metadata.assert_called_once_with(
                "a", dict(op="push_result", job="j", generation="g", push_result={"state": "done"})
            )
        finally:
            if not cpu.done():
                cpu.set_result(None)
            pipeline.shutdown(wait=True)


class TestPDHbmPush(unittest.TestCase):
    def test_slow_write_samples_source_event_without_waiting(self):
        diag = diagnostics.diagnostic("P", verify=False)
        watch = flow.SENDER.PushWriteWatch(Mock())
        event = Mock()
        event.query.side_effect = [False, True]
        fields = {"job": "job", "generation": "generation", "native_tid": 123}
        with (
            patch.object(watch, "_schedule"),
            patch(f"{type(watch).__module__}.monotonic", side_effect=[0, 3, 11, 61]),
        ):
            watch.start("chunk", diag, fields, event)
            watch._sample()
            watch._sample()
            watch.finish("chunk")
            watch._sample()
        rows = diagnostics.events(diag)
        self.assertEqual([row["event"] for row in rows], ["PUSH_WRITE_STALLED", "PUSH_SOURCE_EVENT_STATUS"] * 2)
        self.assertEqual([row["source_ready"] for row in rows[1::2]], [False, True])
        self.assertTrue(all(row["write_outstanding"] for row in rows[1::2]))
        event.synchronize.assert_not_called()

    def fixture(self, *, tp_size=1, cross_layer_pull=False, push_sdk=None, **kwargs):
        fixture = flow.TestPDFlow()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp(
            tp_size=tp_size,
            cross_layer_pull=cross_layer_pull,
            push_sdk=PushSDK() if push_sdk is None else push_sdk,
            **kwargs,
        )
        return fixture

    def test_push_plan_and_retry_progress_while_decode_owns_runtime(self):
        f = self.fixture(cross_layer_pull=True, optimize_push_receive=True, optimize_cpu_pull=True)
        f.seed(257)
        sender = f.senders[0]
        call = sender._call
        planned, claimed = Event(), Event()
        pull = f.receiver._pull

        def on_pull(job, *args, **kwargs):
            if job.layer == "l0":
                claimed.set()
            return pull(job, *args, **kwargs)

        def retry(endpoint, message, **kwargs):
            result = call(endpoint, message, **kwargs)
            if message["op"] == "plan" and message["layer"] == "l0":
                self.assertEqual(call(endpoint, message, **kwargs), result)
                planned.set()
            return result

        with (
            patch.object(sender, "_call", retry),
            patch.object(f.receiver, "_pull", on_pull),
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            for first, end in ((0, 128), (128, 257)):
                planned.clear()
                claimed.clear()
                with f.runtime.lock:
                    wave = executor.submit(f.chunk, end, previous=first, final=end == 257)
                    self.assertTrue(planned.wait(2), "Plan or its retry waited for Decode Runtime")
                    self.assertTrue(claimed.wait(2), "Ready validation waited for Decode Runtime")
                    self.assertFalse(f.receiver.finished)
                    self.assertFalse(wave.done(), "CPU Pull published without Runtime")
                wave.result(timeout=5)
        self.assertEqual(f.receiver.get_finished(), {"r"})
        self.assertEqual(len(f.receiver.jobs), 2 * len(f.memories))
        f.assert_payload(257)
        f.receiver.release({"r"})
        self.assertFalse(f.receiver.jobs)

    def test_reserved_prepare_allows_target_and_mtp_before_publication(self):
        f = self.fixture(
            cross_layer_pull=True, optimize_push_receive=True, optimize_cpu_pull=True, optimize_cpu_pull_prepare=True
        )
        f.seed(257)
        access = f.receiver._decode_access
        preparing, resume = Event(), Event()
        prepare = f.native.prepare_parallel_cpu_pull

        def delay(keys, lengths):
            if not preparing.is_set():
                self.assertTrue(f.runtime.compute_done.synchronize.called)
                preparing.set()
                self.assertTrue(resume.wait(4))
            return prepare(keys, lengths)

        def compute():
            for phase in ("target", "sample_mtp"):
                with access.section(phase, compute=True):
                    access.record_compute(None)

        with patch.object(f.native, "prepare_parallel_cpu_pull", delay), ThreadPoolExecutor(max_workers=2) as pool:
            wave = pool.submit(f.chunk, 257)
            try:
                self.assertTrue(preparing.wait(2))
                pool.submit(compute).result(timeout=2)
                self.assertFalse(wave.done())
                self.assertIn("r", f.writer.receiving)
                self.assertFalse(f.receiver.get_finished())
            finally:
                resume.set()
            wave.result(timeout=5)
        self.assertEqual(access._rx["cpu_sdk_prepare_outside"].count, 4)
        self.assertEqual(f.receiver.get_finished(), {"r"})
        f.assert_payload(257)

    def test_cpu_prepare_pins_one_event_and_preserves_later_compute(self):
        access_module = importlib.import_module(f"{flow.PACKAGE}.pd.decode_access")
        original, spare = Mock(), Mock()
        runtime = SimpleNamespace(lock=RLock(), compute_done=original)
        access = access_module.DecodeAccess(runtime, spare_event=spare, log_interval=0, worker="D", logger=None)
        waiting, resume = Event(), Event()

        def fence():
            waiting.set()
            self.assertTrue(resume.wait(3))

        def prepare():
            with access.cpu_prepare(lambda: 42, lambda sync: sync(), pin_on_reserve=True) as slot:
                self.assertEqual(slot, 42)

        original.synchronize.side_effect = fence
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(prepare)
            try:
                self.assertTrue(waiting.wait(2))
                with access.section("target", compute=True):
                    access.record_compute(None)
                spare.record.assert_called_once()
                original.record.assert_not_called()
            finally:
                resume.set()
            first.result(timeout=3)
        prepare()
        prepare()
        original.synchronize.assert_called_once()
        spare.synchronize.assert_called_once()

    def test_slow_peer_does_not_pin_another_peers_chunks_or_source_blocks(self):
        self._check_slow_peer(scheduler=False)
        self._check_slow_peer(scheduler=True)

    def _check_slow_peer(self, *, scheduler):
        sdk = PushSDK()
        fast = self.fixture(tp_size=0, cross_layer_pull=True, push_sdk=sdk)
        slow = self.fixture(
            cross_layer_pull=True,
            prefill_overlap=True,
            push_sdk=sdk,
            extra_endpoints=(fast.endpoint,),
            optimize_push_dispatch=True,
            optimize_push_pipeline=scheduler,
            optimize_push_scheduler=scheduler,
            optimize_source_reuse=True,
            p_mtp=1,
        )
        sender = slow.senders[0]
        peers = {"slow": slow, "fast": fast}
        generations = {"slow": "a1", "fast": "b1"}
        fast.value = lambda i, plane, token: (slow.value(i, plane, token) + 7) % 113
        for name, peer in peers.items():
            peer.receiver.seed("r", name, SimpleNamespace(generation=generations[name], tokens=257, blocks=peer.blocks))
        entered, resume = Event(), Event()
        pull = slow.native.submit_cpu_pull

        def pause(*args):
            entered.set()
            self.assertTrue(resume.wait(3))
            return pull(*args)

        with patch.object(slow.native, "submit_cpu_pull", pause):
            try:
                for start, end in ((0, 128), (128, 257)):
                    requests = {}
                    for offset, (name, peer) in enumerate(peers.items()):
                        blocks = (tuple(range(offset * 4, offset * 4 + 4)),) * 4
                        peer.prefill(sender, end, blocks, start=start)
                        requests[name] = SimpleNamespace(
                            remote_tp_size=1,
                            remote_host="127.0.0.1",
                            remote_port=peer.receiver.server.port,
                            local_block_ids=blocks,
                            local_transed_tokens=start,
                            local_computed_tokens=end,
                            prompt_len=257,
                            chunk_finish=end == 257,
                        )
                    sender.bind(SimpleNamespace(requests=requests, generations=generations))
                    for layer in sender.memories:
                        sender.written(layer)
                    sender.complete_forward()
                    self.assertTrue(entered.wait(2))
                    # No cache write on an idle round. Page 7 is outside
                    # both peers' transmitted ranges, even on the last chunk.
                    sender.wait_cache_update(())
                    sender.wait_cache_update({7})
                    self.assertIn("slow", sender.active_requests)
                sender.wait_all({0: {4, 5, 6}})
                sender.wait_draft({2: {4, 5, 6}, 3: {4, 5, 6}})
                self.assertEqual(sender.get_finished(set(peers)), {"fast"})
                self.assertEqual(fast.receiver.get_finished(), {"r"})
                self.assertFalse(slow.receiver.get_finished())
            finally:
                resume.set()
            sender.wait_all()
        self.assertEqual(sender.get_finished(set()), {"slow"})
        self.assertEqual(slow.receiver.get_finished(), {"r"})
        for peer in peers.values():
            self.assertFalse(peer.receiver.get_errors())
            peer.assert_payload(257)
            peer.receiver.release({"r"})

    def test_pipeline_writes_next_layer_without_reusing_cpu_ready_or_completing_early(self):
        f = self.fixture(
            prefill_overlap=True,
            cross_layer_pull=True,
            optimize_push_dispatch=True,
            optimize_push_pipeline=True,
            optimize_push_receive=True,
            optimize_cpu_pull=True,
        )
        f.seed(257)
        sender = f.senders[0]
        owner = sender.registrations[f.endpoint, "l0"].owner
        self.assertIs(sender.registrations[f.endpoint, "l2"].owner, owner)
        pull_started, next_write, submitted, resume = Event(), Event(), Event(), Event()
        original_pull, original_write = sender._pull_batches, sender._write_hbm
        wait_layer = sender.wait_layer
        lost = set()
        call = sender._call

        def delay(endpoint, job, generation, registration, operations, context, planned):
            if context["layer"] == "l0" and context["final"]:
                pull_started.set()
                self.assertTrue(resume.wait(3))
            return original_pull(endpoint, job, generation, registration, operations, context, planned)

        def record(endpoint, registration, planned, event, identity, message):
            result = original_write(endpoint, registration, planned, event, identity, message)
            if message["layer"] == "l2" and message["final"]:
                next_write.set()
            return result

        def lose_once(endpoint, message, **kwargs):
            reply = call(endpoint, message, **kwargs)
            if message["op"] in ("plan", "complete") and message["op"] not in lost:
                lost.add(message["op"])
                raise ConnectionError("lost reply after delivery")
            return reply

        def wait_after_submission(layer):
            submitted.set()
            wait_layer(layer)

        with (
            patch.object(sender, "activate", side_effect=AssertionError("device rebound during Push")),
            patch.object(sender, "_pull_batches", delay),
            patch.object(sender, "_write_hbm", record),
            patch.object(sender, "_call", lose_once),
            patch.object(sender, "wait_layer", wait_after_submission),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            # The first frame includes CPU-only plans. Reusing these layers
            # on the final frame must preserve the D-side chunk cursor.
            f.chunk(128, final=False)
            submitted.clear()
            wave = pool.submit(f.chunk, 257, previous=128)
            try:
                self.assertTrue(submitted.wait(2))
                self.assertTrue(pull_started.wait(2))
                self.assertTrue(next_write.wait(2), "WRITE still queued behind the previous CPU Pull")
                self.assertEqual(owner.cpu.active.mr_id, sender.registrations[f.endpoint, "l0"].metadata.mr_id)
                self.assertFalse(sender.futures["l0", f.endpoint].done())
                self.assertFalse(sender.futures["l2", f.endpoint].done())
                self.assertFalse(f.receiver.get_finished())
                self.assertFalse(wave.done())
            finally:
                resume.set()
            wave.result(timeout=5)
        self.assertEqual(lost, {"plan", "complete"})
        self.assertEqual(f.receiver.get_finished(), {"r"})
        self.assertEqual(sender.get_finished({"r"}), {"r"})
        self.assertFalse(owner.batches)
        f.assert_payload(257)

    def test_uncommitted_push_plan_cannot_follow_a_recycled_tail_slot(self):
        f = self.fixture(cross_layer_pull=True, optimize_push_receive=True)
        f.seed(129)
        sender = f.senders[0]
        message = dict(
            op="plan",
            peer=f.receiver.identity,
            producer=sender.producer,
            layer="l0",
            request="r",
            generation="a1",
            cohort="P:0:0",
            member=0,
            ratio=1,
            job="a" * 32,
            first=0,
            final=True,
            tokens=129,
            tables=sender.memories["l0"].tables(((1, 6), (4, 0))),
        )
        entered, resume = Event(), Event()
        plan = flow.RECEIVER.plan_layer

        def pause(*args, **kwargs):
            entered.set()
            self.assertTrue(resume.wait(3))
            return plan(*args, **kwargs)

        with patch.object(flow.RECEIVER, "plan_layer", pause), ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(f.receiver.dispatch, message)
            try:
                self.assertTrue(entered.wait(2))
                f.receiver.dispatch(dict(message, op="cancel"))
                self.assertEqual(f.receiver.get_finished(), {"r"})
                f.receiver.release({"r"})
                f.seed(129, generation="a2")
            finally:
                resume.set()
            with self.assertRaisesRegex(ValueError, "no longer accepts"):
                pending.result(timeout=5)
        self.assertFalse(f.receiver.jobs)
        self.assertFalse(f.sdk.writes)
        f.chunk(129, generation="a2")
        f.assert_payload(129)

    def test_push_capture_pairs_job_before_plan_and_requires_write_and_completion(self):
        self._check_push_capture(pipeline=False)

    def test_pipeline_capture_attributes_deferred_cpu_time_separately(self):
        self._check_push_capture(pipeline=True)
        self._check_push_capture(pipeline=True, scheduler=True)
        self._check_push_capture(pipeline=True, scheduler=True, enhanced=True)

    def _check_push_capture(self, *, pipeline, scheduler=False, enhanced=False):
        import tempfile

        import test_kvaf_pd_scripts as stats
        from kvaf_pd_request_observer import ProducerObserver, WorkerObserver

        fixture = self.fixture(
            prefill_overlap=True,
            cross_layer_pull=True,
            optimize_source_reuse=True,
            optimize_push_dispatch=pipeline,
            optimize_push_pipeline=pipeline,
            optimize_push_scheduler=scheduler,
            optimize_push_completion=enhanced,
            optimize_push_window=enhanced,
            p_mtp=1,
        )
        sender = fixture.senders[0]
        with tempfile.TemporaryDirectory() as directory:
            config = stats.PERFORMANCE.CaptureConfig(
                enabled=True,
                sample_rate=1,
                detail_level="detail",
                writer=stats.PERFORMANCE.WriterConfig(output_dir=directory),
            )
            header = dict(role="P", host="p", boot_id="b", engine="run_dp0")
            producer = ProducerObserver(sender, config, header)
            worker = WorkerObserver(config, {}, lambda value: value)
            try:
                sender.request_observer = sender._call = producer
                sender.prefill_trace = producer.prefill_trace
                fixture.receiver.request_observer = worker
                fixture.seed(300)
                step = SimpleNamespace(kv_connector_metadata=SimpleNamespace(generations={"r": "a1"}))
                pending = flow.SENDER._SourceRead(0, "l0", (("old", "g"),), {0: {5}}, Mock())
                with patch.object(sender, "_pending_source_reads", return_value=[pending]):
                    sender.prefill_trace.record("entry", step=None)
                    sender.wait_cache_update(())
                    sender.prefill_trace.record("entry", step=step)
                    sender.wait_cache_update({2})
                pending.future.result.assert_not_called()
                fixture.chunk(128, final=False)
                sender.prefill_trace.record("entry", step=step)
                fixture.chunk(300, previous=128)
                fixture.assert_payload(300)
            finally:
                producer.capture.close()
                worker.capture.close()
            captures, _ = stats.PERFORMANCE_REPORT.snapshots([directory], 1 << 24, 10000)
            args = SimpleNamespace(request_id=[], input_tokens=None, max_records=10000, request_phase="all")
            report, _ = stats.PERFORMANCE_REPORT.analyze(captures, [], args, stats.TRANSFER_STATS)
            self.assertEqual(report["valid_requests"], 1, report["rejected"])
            self.assertTrue(all(row["samples"] for row in report["summary"]))
        by_role = {h["role"]: (h, rows) for h, _, rows, _ in captures}
        header, rows = by_role["P"]
        d_phases = {row["name"] for row in by_role["D_worker"][1] if row["kind"] == "phase"}
        self.assertTrue({"D.control.plan", "D.control.pull", "D.control.complete"} <= d_phases, d_phases)
        self.assertFalse(worker.events.jobs)
        events = stats.PERFORMANCE_REPORT._events(header, rows, 10000)
        self.assertEqual(producer.snapshot()["idle_source_skips"], 1)
        self.assertEqual([e["step_id"] for e in events if e["name"] == "P.execute_entry"], [2, 3])
        fence = next(e for e in events if e["name"] == "P.source_fence")
        self.assertEqual((fence["generation"], fence["reason"]), ("a1", "cache_update"))
        self.assertEqual((fence["pending_reads"], fence["waited_reads"]), (1, 0))
        names = {row["name"] for row in events + stats.PERFORMANCE_REPORT._wait_intervals(events)}
        self.assertEqual("P.ready_queue_wait" in names, scheduler)
        for name in (
            "P.executor_wait",
            "P.cpu_deferred" if pipeline else "P.previous_chunk_wait",
            "P.source_group_wait",
            "P.pool_wait.plan",
            "connector.push_write",
            "P.cpu_join_wait",
        ):
            self.assertIn(name, names)
        normalize = stats.PERFORMANCE_REPORT._normalize
        self.assertFalse(any(layer["errors"] for layer in normalize(header, rows, eligible=True)))
        write = next(row for row in rows if row.get("name") == "connector.push_write" and row["kind"] == "phase")
        missing = [row for row in rows if row is not write]
        for damaged in (
            missing,
            rows + [write],
            missing + [dict(write, success=False)],
            [row for row in rows if row["kind"] != "complete"],
        ):
            self.assertTrue(any(layer["errors"] for layer in normalize(header, damaged, eligible=True)))

    def test_push_and_pull_handoff_to_last_token_replay_with_both_policies(self):
        for push in (False, True):
            for optimize in (False, True):
                with self.subTest(push=push, optimize=optimize):
                    f = flow.TestPDFlow()
                    self.addCleanup(f.doCleanups)
                    f.setUp(tp_size=2, push_sdk=PushSDK() if push else None, optimize_decode_replay=optimize)
                    f.seed(300)
                    f.chunk(300)
                    self.assertEqual(f.receiver.get_finished(), {"r"})
                    f.assert_payload(300)
                    policy = f.pool.policy
                    request = SimpleNamespace(num_computed_tokens=299, num_prompt_tokens=300, block_ids=f.blocks)
                    f.writer.prepare_requests({"r": request}, {"r": 4})
                    f.manager.prepare(("r",), {"r": 4}, decode=False, padded_requests=1)
                    for i, cache in enumerate(policy.hot):
                        slots = policy.write_slots_for(i, 0)[:4]
                        cache.view(-1, 656)[slots] = f.value(i, 0, 299)
                    f.writer.put_requests({"r": request}, {"r": 4})
                    request.num_computed_tokens = 300
                    f.writer.prepare_requests({"r": request}, {"r": 4})
                    f.manager.prepare(("r",), {"r": 4}, decode=True, padded_requests=1)
                    self.assertTrue(policy.only_decode)
                    self.assertEqual(f.writer.phase_pages["prefill"], 0)
                    for i, cache in enumerate(policy.hot):
                        start = policy.owners["r"] * policy.slot_capacity + policy.tail_start + 256
                        tail = cache.view(-1, 656)[start : start + 44]
                        for offset, row in enumerate(tail):
                            self.assertTrue(torch.all(row == f.value(i, 0, 256 + offset)))
                    f.writer.release_requests(("r",))
                    self.assertNotIn("r", policy.receive_slots)

    def test_indexer_only_complete_overlaps_next_plan_on_same_source(self):
        f = self.fixture(
            tp_size=2,
            cross_layer_pull=True,
            prefill_overlap=True,
            optimize_push_dispatch=True,
            optimize_push_pipeline=True,
            optimize_push_scheduler=True,
            optimize_push_completion=True,
        )
        f.seed(257)
        sender = f.senders[1]
        sender.diagnostics = diagnostics.diagnostic("P", verify=False)
        overlap = Barrier(2, timeout=2)
        call = sender._call

        def observe(endpoint, message, **kwargs):
            if message["op"] == "complete" and f.receiver.jobs[message["job"]].layer == "l0":
                self.assertIn("push_result", message)
                overlap.wait()
            if message["op"] == "plan" and message["layer"] == "l2":
                overlap.wait()
            return call(endpoint, message, **kwargs)

        with (
            patch.object(sender, "_call", observe),
            patch.object(sender, "_send_push_cpu_pull", side_effect=AssertionError("unexpected CPU Ready")),
        ):
            f.chunk(257)
        self.assertEqual(f.receiver.get_finished(), {"r"})
        f.assert_payload(257)
        phases = [row["event"] for row in diagnostics.events(sender.diagnostics) if row["layer"] == "l0"]
        self.assertEqual(
            phases,
            [
                "PUSH_TARGET_SOURCE_SYNC_BEGIN",
                "PUSH_TARGET_SOURCE_SYNC_END",
                "PUSH_PIPELINE_ISSUED",
                "PUSH_COMPLETE_BEGIN",
                "PUSH_COMPLETE_END",
            ],
        )

    def test_tp_contributions_push_exact_ranges_and_commit_target_ddr(self):
        f = self.fixture(tp_size=8, cross_layer_pull=True)
        f.seed(385)
        with patch.object(f.native, "batch_get_raw_addr", side_effect=AssertionError("unexpected D READ")):
            f.chunk(128, final=False)
            self.assertFalse(f.receiver.get_finished())
            # Blocks 1–3 contribute Indexer data from TP1–3 and TP0 sends
            # the replicated main plane. All four must reach WRITE together.
            peers_ready = Barrier(4, timeout=3)
            for sender in f.senders[:4]:
                registration = sender.registrations[f.endpoint, "mtp"]
                draft_target = sender._push_groups[registration.owner.identity][0]["target_id"]
                initiator = sender._push_initiator

                def write(target, *args, draft_target=draft_target, native_write=initiator.batch_write, **kwargs):
                    if target["target_id"] == draft_target:
                        peers_ready.wait()
                    return native_write(target, *args, **kwargs)

                self.enterContext(patch.object(initiator, "batch_write", write))
            f.chunk(385, previous=128)
        f.assert_payload(385)
        self.assertEqual(f.receiver.get_finished(), {"r"})
        self.assertTrue(f.sdk.writes)

    def test_push_plans_before_waiting_for_production_and_fences_before_write(self):
        f = self.fixture(prefill_overlap=True)
        sender = f.senders[0]
        sender.diagnostics = diagnostics.diagnostic("P", verify=False)
        f.receiver.diagnostics = diagnostics.diagnostic("D", verify=False)
        events = {layer: Mock() for layer in sender.memories}
        sender.event_factory = Mock(side_effect=list(events.values()))
        dispatch_tid = get_native_id()
        for event in events.values():
            event.synchronize.side_effect = lambda: self.assertNotEqual(get_native_id(), dispatch_tid)
        call = sender._call
        native_write = sender._push_initiator.batch_write
        destination_fence = Mock()
        destination_fence.query.return_value = False
        event_by_mr = {}
        for (_, layer), registration in sender.registrations.items():
            target, _ = sender._push_groups[registration.owner.identity]
            event_by_mr[target["target_id"], registration.metadata.mr_id + 1] = events[layer]

        def verify_before_plan(endpoint, message, **kwargs):
            if message["op"] == "plan":
                events[message["layer"]].synchronize.assert_not_called()
            return call(endpoint, message, **kwargs)

        def verify_before_write(target, mr, *args, **kwargs):
            event_by_mr[target["target_id"], mr].synchronize.assert_called_once()
            destination_fence.synchronize.assert_called()
            return native_write(target, mr, *args, **kwargs)

        seed = SimpleNamespace(generation="a1", tokens=129, blocks=f.blocks)
        f.receiver.seed("r", "r", seed, push_fence=destination_fence)
        with (
            patch.object(sender, "_call", verify_before_plan),
            patch.object(sender._push_initiator, "batch_write", verify_before_write),
        ):
            f.chunk(129)
        self.assertEqual(f.receiver.get_finished(), {"r"})
        f.assert_payload(129)
        for _, stream in sender._push_groups.values():
            stream.wait_event.assert_not_called()
        phase = [row for row in diagnostics.events(sender.diagnostics) if row["layer"] == "mtp"]
        self.assertEqual(
            [row["event"] for row in phase[:3]],
            ["SEND_PLAN", "PUSH_MTP_SOURCE_SYNC_BEGIN", "PUSH_MTP_SOURCE_SYNC_END"],
        )
        self.assertEqual(phase[1]["event_origin"], "dispatch")
        self.assertGreaterEqual(phase[2]["elapsed_ms"], 0)

    def test_delayed_mtp_write_does_not_block_following_disjoint_chunks(self):
        self._check_disjoint_chunks(pipeline=False)

    def test_pipeline_keeps_mtp_independent_across_disjoint_chunks(self):
        self._check_disjoint_chunks(pipeline=True)

    def _check_disjoint_chunks(self, *, pipeline):
        f = self.fixture(
            prefill_overlap=True,
            cross_layer_pull=pipeline,
            optimize_push_dispatch=pipeline,
            optimize_push_pipeline=pipeline,
        )
        f.seed(257)
        sender = f.senders[0]
        draft_key = ("mtp", f.endpoint) if pipeline else "mtp"
        registration = sender.registrations[f.endpoint, "mtp"]
        draft_target = sender._push_groups[registration.owner.identity][0]["target_id"]
        native_write = sender._push_initiator.batch_write
        started, release = Event(), Event()
        tables = ((1, 6, 0), (4, 2, 7), (3, 0, 6), (5, 1, 0))

        def hold_first_draft(target, *args, **kwargs):
            if target["target_id"] == draft_target and not started.is_set():
                started.set()
                if not release.wait(5):
                    raise TimeoutError("subsequent chunks blocked on the first draft WRITE")
            return native_write(target, *args, **kwargs)

        with patch.object(sender._push_initiator, "batch_write", hold_first_draft):
            try:
                for index, (start, stop) in enumerate(((0, 128), (128, 256), (256, 257))):
                    request = SimpleNamespace(
                        remote_tp_size=1,
                        remote_host="127.0.0.1",
                        remote_port=f.receiver.server.port,
                        local_block_ids=tables,
                        local_transed_tokens=start,
                        local_computed_tokens=stop,
                        prompt_len=257,
                        chunk_finish=stop == 257,
                    )
                    sender.bind(SimpleNamespace(requests={"r": request}, generations={"r": "a1"}))
                    sender.wait_all({group: {tables[group][index]} for group in (0, 1)})
                    sender.wait_draft({group: {tables[group][index]} for group in (2, 3)})
                    sender.wait_layer_before_write("mtp")
                    f.prefill(sender, stop, tables, start=start)
                    for layer in sender.memories:
                        sender.written(layer)
                    sender.end_draft_writes()
                    sender.complete_drafting()
                    sender.complete_forward()
                    if index == 0:
                        first_write = sender.futures[draft_key]
                        self.assertTrue(started.wait(3))
                    self.assertFalse(first_write.done())
                self.assertEqual(len(sender._source_reads[draft_key]), 3)
                self.assertFalse(f.receiver.get_finished())
            finally:
                release.set()
            sender.wait_all()
        self.assertEqual(f.receiver.get_finished(), {"r"})
        f.assert_payload(257)

    def test_write_and_cpu_pull_overlap_with_lost_metadata_replies(self):
        f = self.fixture()
        sender = f.senders[0]
        cpu_started, write_finished = Event(), Event()
        submit_cpu, batch_write = f.native.submit_cpu_pull, sender._push_initiator.batch_write
        call = sender._call
        lost = set()

        def delayed_cpu(*args):
            cpu_started.set()
            self.assertTrue(write_finished.wait(2))
            return submit_cpu(*args)

        def wait_for_cpu(*args, **kwargs):
            self.assertTrue(cpu_started.wait(2))
            result = batch_write(*args, **kwargs)
            write_finished.set()
            return result

        def lose_reply(endpoint, message, **kwargs):
            reply = call(endpoint, message, **kwargs)
            op = message["op"]
            self.assertNotEqual(op, "push_result")
            if (op == "plan" or (op == "complete" and "push_result" in message)) and op not in lost:
                lost.add(op)
                raise ConnectionError("lost reply after delivery")
            return reply

        f.seed(129)
        with (
            patch.object(f.native, "submit_cpu_pull", delayed_cpu),
            patch.object(sender._push_initiator, "batch_write", wait_for_cpu),
            patch.object(sender, "_call", lose_reply),
        ):
            f.chunk(129)
        self.assertEqual(f.receiver.get_finished(), {"r"})
        self.assertEqual(len(f.sdk.writes), 5)
        self.assertEqual(lost, {"plan", "complete"})
        f.assert_payload(129)

    def test_fenced_write_failure_releases_ddr_and_receive_slots(self):
        f = self.fixture()
        f.receiver.diagnostics = diagnostics.diagnostic("D", verify=False)
        f.senders[0].diagnostics = diagnostics.diagnostic("P", verify=False)
        f.seed(129)
        f.sdk.failure = "WRITE queue fenced"
        f.chunk(129)
        self.assertEqual(f.receiver.get_finished(), {"r"})
        self.assertTrue(f.receiver.get_errors())
        self.assertFalse(f.receiver.requests["r"]["published"])
        outcomes = [
            event for event in diagnostics.events(f.senders[0].diagnostics) if event["event"] == "PUSH_WRITE_OUTCOME"
        ]
        self.assertTrue(outcomes)
        self.assertTrue(all(event["state"] == "failed" and event["error"] == f.sdk.failure for event in outcomes))
        f.receiver.release({"r"})
        self.assertFalse(f.native.pages)
        self.assertFalse(f.pool.policy.receive_slots)

    def test_existing_byte_audit_covers_write_and_cpu_pull(self):
        f = self.fixture()
        f.receiver.diagnostics = diagnostics.diagnostic("D")
        f.senders[0].diagnostics = diagnostics.diagnostic("P")
        f.seed(129)
        f.chunk(129)
        self.assertEqual(f.receiver.get_finished(), {"r"})
        self.assertEqual(
            diagnostics.AUDIT.audit(diagnostics.events(f.receiver.diagnostics), require_ddr=True),
            (1, ["cpu", "npu"]),
        )

        p_events = diagnostics.events(f.senders[0].diagnostics)
        d_events = diagnostics.events(f.receiver.diagnostics)
        for outcome in (event for event in p_events if event["event"] == "PUSH_WRITE_OUTCOME"):
            job = outcome["job"]
            p_phases = [event for event in p_events if event.get("job") == job]
            d_phases = [event for event in d_events if event.get("job") == job and event["event"].startswith("PUSH_")]
            self.assertEqual(p_phases[0]["event"], "PUSH_WAIT_GRANT")
            begins = {
                (event["batch"], event["chunk"]): event["native_tid"]
                for event in p_phases
                if event["event"] == "PUSH_WRITE_BEGIN"
            }
            ends = {
                (event["batch"], event["chunk"]): event["native_tid"]
                for event in p_phases
                if event["event"] == "PUSH_WRITE_END"
            }
            self.assertTrue(begins)
            self.assertTrue(all(tid > 0 for tid in begins.values()))
            self.assertEqual(begins, ends)
            self.assertEqual([event["event"] for event in d_phases][-2:], ["PUSH_GRANTED", "PUSH_RESULT_RECEIVED"])
            self.assertEqual(d_phases[-1]["generation"], outcome["generation"])
            self.assertEqual(d_phases[-1]["state"], "done")
        self.assertIn("PUSH_WRITE_OUTCOME", [event["event"] for event in p_events])
