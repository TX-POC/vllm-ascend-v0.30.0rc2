# SPDX-License-Identifier: Apache-2.0
"""V3 request Plans may cross frames without splitting a transfer or its ACK."""

import importlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_kvaf_pd_cpu_batch_flow as batch_flow
import test_kvaf_pd_flow as flow

control = flow.CONTROL
batch = importlib.import_module(f"{flow.PACKAGE}.pd.push_batch")


class TestPlanFrames(unittest.TestCase):
    def test_long_plan_requires_a_capable_peer(self):
        sender = flow.SENDER.Sender.__new__(flow.SENDER.Sender)
        sender.memories = range(79)
        sender._fragment_peers = {"new"}
        sender._check_plan_capacity("old", 208256)
        with self.assertRaisesRegex(ValueError, "plan_fragments=False"):
            sender._check_plan_capacity("old", 208257)
        sender._check_plan_capacity("new", 1048576)
        with self.assertRaisesRegex(ValueError, "control frame budget"):
            sender._check_plan_capacity("new", 2**21)

    def test_negotiation_preserves_one_plan_and_one_receipt(self):
        fixture = batch_flow.TestCpuBatchFlow()
        self.addCleanup(fixture.doCleanups)
        request = fixture._flow(4)
        sender = request.senders[0]
        self.assertTrue(sender._fragment_peers)
        send = sender._call
        messages = []

        def capture(endpoint, message, **kwargs):
            messages.append((message["op"], message.get(control.PLAN_FRAGMENTS_V1)))
            return send(endpoint, message, **kwargs)

        request.seed(257)
        # Reduce the conservative estimate only. A compact encoding can
        # still use one frame, even when the response needs several.
        with patch.object(batch, "MAX_MESSAGE_BYTES", 256), patch.object(sender, "_call", capture):
            request.chunk(257)
        self.assertEqual(request.receiver.get_finished(), {"r"})
        self.assertEqual(messages.count(("plan_transfer", True)), 1)
        self.assertEqual(messages.count(("complete_transfer", None)), 1)
        self.assertEqual(messages.count(("ack_transfer", None)), 1)
        request.assert_payload(257)
        request.receiver.release({"r"})

    def test_fragmented_plans_reuse_a_connection_with_binary_acks(self):
        seen = []

        def dispatch(message):
            seen.append(message["op"])
            if message["op"] == "plan_transfer":
                return ({"job": "j", "blob": b"x" * message["reply"]},)
            return True

        server = control.ControlServer("127.0.0.1", 0, dispatch, timeout=3)
        self.addCleanup(server.close)
        pool = control.ControlConnectionPool(f"127.0.0.1:{server.port}", v3=True)
        self.addCleanup(pool.close)
        with patch.object(control, "MAX_MESSAGE_BYTES", 256), patch.object(pool, "_dial", wraps=pool._dial) as dial:
            for size, reply in ((1000, 1000), (0, 1000), (1000, 0), (0, 0)):
                message = dict(op="plan_transfer", items=(("j", "layer", {}),), blob=b"y" * size, reply=reply)
                if size or reply:
                    message[control.PLAN_FRAGMENTS_V1] = True
                self.assertEqual(pool.call(message, timeout=3), ({"job": "j", "blob": b"x" * reply},))
                self.assertTrue(pool.call(dict(op="ack_transfer", job="j"), timeout=3))
            self.assertEqual(dial.call_count, 1)
        self.assertEqual(seen, ["plan_transfer", "ack_transfer"] * 4)

    def test_fragments_reject_wrong_identity_order_size_crc_and_truncation(self):
        wire = io.BytesIO()
        with patch.object(control, "MAX_MESSAGE_BYTES", 128):
            control._send(SimpleNamespace(sendall=wire.write), b"x" * 300, rpc_id=7, v3=True, plan=True)
            wire.seek(len(control._V3_MAGIC))
            rpc, size, crc = control._read_rpc_header(SimpleNamespace(recv=wire.read), True)
            self.assertTrue(size & control._FRAGMENTED)
            data = wire.read()

            def receive(payload, **kwargs):
                conn = SimpleNamespace(recv=io.BytesIO(payload).read)
                return control._receive_payload(conn, size, plan_rpc_id=rpc, **kwargs)

            self.assertEqual(receive(data, checksum=crc), b"x" * 300)
            for index in (0, 8, 12, 16, 20, 148):
                corrupted = bytearray(data)
                corrupted[index] ^= 1
                with self.subTest(index=index), self.assertRaises(control.ControlFrameError):
                    receive(corrupted, checksum=crc)
            with self.assertRaises(ConnectionError):
                receive(data[:-1], checksum=crc)
            with self.assertRaisesRegex(control.ControlFrameError, "control checksum"):
                receive(data, checksum=crc ^ 1)
            with self.assertRaisesRegex(control.ControlFrameError, "Plan size"):
                control._read_plan_parts(None, rpc, control.MAX_PLAN_BYTES + 1, None)

    def test_ordinary_rpcs_and_old_protocols_keep_existing_limit(self):
        with patch.object(control, "MAX_MESSAGE_BYTES", 128):
            for v3, plan in ((True, False), (False, True)):
                with self.assertRaisesRegex(ValueError, "control message limit"):
                    control._send(None, b"x" * 300, rpc_id=1, v3=v3, plan=plan)
            with self.assertRaisesRegex(ValueError, "invalid PD control message length"):
                control._receive_payload(None, control._FRAGMENTED | 512, checksum=0)
