# SPDX-License-Identifier: Apache-2.0
"""Verify producer-issued WRITE and K Pull through the real PD control socket."""

import unittest
from dataclasses import replace
from threading import Event, get_native_id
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

    def fixture(self, *, tp_size=1, cross_layer_pull=False, prefill_overlap=False):
        fixture = flow.TestPDFlow()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp(
            tp_size=tp_size,
            cross_layer_pull=cross_layer_pull,
            prefill_overlap=prefill_overlap,
            push_sdk=PushSDK(),
        )
        return fixture

    def test_tp_contributions_push_exact_ranges_and_commit_target_ddr(self):
        f = self.fixture(tp_size=4, cross_layer_pull=True)
        f.seed(300)
        with patch.object(f.native, "batch_get_raw_addr", side_effect=AssertionError("unexpected D READ")):
            f.chunk(128, final=False)
            self.assertFalse(f.receiver.get_finished())
            f.chunk(300, previous=128)
        f.assert_payload(300)
        self.assertEqual(f.receiver.get_finished(), {"r"})
        self.assertEqual(f.receiver._push_admission.snapshot()["in_flight"], 0)
        self.assertTrue(f.sdk.writes)
        written_targets = {target_id for target_id, _, _ in f.sdk.writes}
        for sender in f.senders:
            for target, stream in sender._push_groups.values():
                if target["target_id"] in written_targets:
                    stream.wait_event.assert_called()

    def test_mtp_host_wait_precedes_push_plan_and_preserves_layer_overlap(self):
        f = self.fixture(prefill_overlap=True)
        sender = f.senders[0]
        sender.config = replace(sender.config, npu_hbm_push_mtp_host_sync=True)
        sender.diagnostics = diagnostics.diagnostic("P", verify=False)
        f.receiver.diagnostics = diagnostics.diagnostic("D", verify=False)
        events = {layer: Mock() for layer in sender.memories}
        sender.event_factory = Mock(side_effect=list(events.values()))
        dispatch_tid = get_native_id()
        events["mtp"].synchronize.side_effect = lambda: self.assertNotEqual(get_native_id(), dispatch_tid)
        call = sender._call

        def verify_before_plan(endpoint, message, **kwargs):
            if message["op"] == "plan":
                layer = message["layer"]
                if layer == "mtp":
                    events[layer].synchronize.assert_called_once()
                else:
                    events[layer].synchronize.assert_not_called()
            return call(endpoint, message, **kwargs)

        f.seed(129)
        with patch.object(sender, "_call", verify_before_plan):
            f.chunk(129)
        self.assertEqual(f.receiver.get_finished(), {"r"})
        f.assert_payload(129)
        for (_, group), registration in sender.source_groups.items():
            _, stream = sender._push_groups[registration.identity]
            if group == "mtp":
                stream.wait_event.assert_not_called()
            else:
                stream.wait_event.assert_called()
        phase = [row for row in diagnostics.events(sender.diagnostics) if row["layer"] == "mtp"]
        self.assertEqual(
            [row["event"] for row in phase[:3]],
            ["PUSH_MTP_SOURCE_SYNC_BEGIN", "PUSH_MTP_SOURCE_SYNC_END", "SEND_PLAN"],
        )
        self.assertEqual(phase[0]["event_origin"], "dispatch")
        self.assertGreaterEqual(phase[1]["elapsed_ms"], 0)
        self.assertEqual(f.receiver._push_admission.snapshot()["in_flight"], 0)

    def test_write_and_cpu_pull_overlap_with_lost_metadata_replies(self):
        f = self.fixture()
        sender = f.senders[0]
        cpu_started, write_finished, push_reported = Event(), Event(), Event()
        submit_cpu, batch_write = f.native.submit_cpu_pull, sender._push_initiator.batch_write
        call = sender._call
        lost = set()

        def delayed_cpu(*args):
            cpu_started.set()
            self.assertTrue(write_finished.wait(2))
            self.assertTrue(push_reported.wait(2))
            return submit_cpu(*args)

        def wait_for_cpu(*args, **kwargs):
            self.assertTrue(cpu_started.wait(2))
            result = batch_write(*args, **kwargs)
            write_finished.set()
            return result

        def lose_reply(endpoint, message, **kwargs):
            reply = call(endpoint, message, **kwargs)
            op = message["op"]
            if op == "push_result":
                push_reported.set()
            if op in ("plan", "push_result") and op not in lost:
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
        self.assertEqual(f.receiver._push_admission.snapshot()["in_flight"], 0)
        self.assertEqual(lost, {"plan", "push_result"})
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
        self.assertEqual(f.receiver._push_admission.snapshot()["in_flight"], 0)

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
            self.assertEqual(p_phases[1]["event"], "PUSH_WAIT_SOURCE")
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
