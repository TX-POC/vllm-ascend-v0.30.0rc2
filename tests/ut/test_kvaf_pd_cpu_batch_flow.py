# SPDX-License-Identifier: Apache-2.0
"""Request-level CPU Pull over the PD control socket, using real slab offsets."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import test_kvaf_pd_flow as flow
import torch
from test_kvaf_pd_push import PushSDK


def _aligned(size):
    alignment = flow.MEMORY.CACHE_ALIGNMENT
    storage = torch.empty(size + alignment, dtype=torch.int8)
    return storage.narrow(0, -storage.data_ptr() % alignment, size)


def _memories(width, *, decode):
    # Five layers exercise the final short group with both supported batch widths.
    targets = ("l0", "l1", "l2", "l3", "l4")
    memories = flow.TestPDFlow.memories_for(decode=decode, targets=targets)
    if decode:
        return memories
    groups = {name: memories[name].groups for name in targets}
    slab = flow.MEMORY.PrefillSlab(groups, 8, _aligned, cpu_pull_batch_layers=width)
    for name in targets:
        memory = flow.MEMORY.allocate_layer(
            8,
            8 if "indexer" in groups[name] else 0,
            device="cpu",
            groups=groups[name],
            offload_main=True,
            allocator=partial(slab.view, name),
        )
        memory.tensor.fill_(-1)
        if width > 1:
            memory.cpu_tensor = slab.cpu_view(name)
        memories[name] = memory
    return memories


class TestCpuBatchFlow(unittest.TestCase):
    def _flow(self, width, *, decode_width=None, tp_size=1, completion_queue=True):
        f = flow.TestPDFlow()
        self.addCleanup(f.doCleanups)
        f.setUp(
            tp_size=tp_size,
            p_mtp=1,
            push_sdk=PushSDK(),
            memories_for=partial(_memories, width),
            prefill_overlap=True,
            final_contribution_fast_path=True,
            decode_priority_pull=True,
            optimize_push_receive=True,
            optimize_cpu_pull=True,
            optimize_cpu_pull_prepare=True,
            optimize_push_dispatch=True,
            optimize_push_pipeline=True,
            optimize_push_scheduler=True,
            optimize_push_completion=True,
            optimize_push_window=True,
            optimize_source_reuse=True,
            receiver_options=dict(
                request_level_transfer=True,
                optimize_push_control=True,
                optimize_push_retire=True,
                optimize_cpu_pull_publish=True,
                optimize_cpu_pull_fence_elision=True,
                optimize_cpu_pull_lane=True,
                optimize_cpu_pull_deferred_publish=True,
                cpu_pull_prepare_depth=2,
                cpu_pull_reserve_batch_layers=8,
                cpu_pull_publish_batch_layers=16,
                cpu_pull_batch_layers=width if decode_width is None else decode_width,
            ),
            sender_options=dict(
                request_level_transfer=True,
                optimize_request_completion_queue=completion_queue,
                push_after_prefill=True,
                optimize_push_batch_write=True,
                push_contiguous_slab=True,
                push_chunk_min_tokens={"tokens": "full", "layers": 1},
                cpu_pull_batch_layers=width,
            ),
        )
        return f

    def test_grouped_pull_and_per_layer_push_preserve_payload(self):
        for width, transactions in ((1, 5), (2, 3), (4, 2)):
            with self.subTest(width=width):
                f = self._flow(width)
                f.seed(257)
                f.chunk(257)
                self.assertEqual(f.receiver.get_finished(), {"r"})
                f.assert_payload(257)
                for call in ("prepare", "submit", "wait", "commit"):
                    self.assertEqual(f.native.calls.count(call), transactions, call)
                self.assertEqual(len(f.sdk.writes), 6)  # Five partial main pages plus MTP.
                self.assertEqual(sum(source.sequence for source in f.sdk.sources.values()), transactions)
                self.assertFalse(f.native.pending_puts)
                self.assertTrue(all(source.active is None for source in f.sdk.sources.values()))
                f.receiver.release({"r"})
                self.assertFalse(f.native.pages)
                self.assertFalse(f.writer.slots[656, 128].references)
                self.assertTrue(f.doCleanups())

    def test_segment_limit_splits_at_layer_boundary_and_retains_mr_offset(self):
        # Two complete pages per layer. The fourth layer must use its own
        # offset in the same MR after the first three fill the segment budget.
        with patch.object(flow.RECEIVER, "MAX_SEGMENTS", 6):
            f = self._flow(4)
            f.seed(257)
            f.chunk(257)
            self.assertEqual(f.receiver.get_finished(), {"r"})
            self.assertEqual(f.native.calls.count("submit"), 3)
            f.assert_payload(257)

    def test_tail_only_request_never_pulls(self):
        f = self._flow(4)
        f.seed(127)
        f.chunk(127)
        self.assertEqual(f.receiver.get_finished(), {"r"})
        self.assertFalse(f.native.calls)
        f.assert_payload(127)

    def test_tp2_to_tp1_waits_for_both_contributions_and_pulls_once(self):
        f = self._flow(4, tp_size=2)
        f.seed(384)
        f.chunk(384, participants=f.senders[1:])
        self.assertFalse(f.receiver.get_finished())
        f.chunk(384, participants=f.senders[:1])
        self.assertEqual(f.receiver.get_finished(), {"r"})
        self.assertEqual(f.native.calls.count("submit"), 2)
        f.assert_payload(384)

    def test_native_cancel_retains_grouped_slots_until_final_contributor_drains(self):
        f = self._flow(4, tp_size=2)
        f.seed(257)
        f.chunk(257, participants=f.senders[:1])
        f.writer.release_requests({"r"})
        f.receiver.release({"r"})
        self.assertFalse(f.receiver.get_finished())
        self.assertIn("r", f.writer.deferred_release)
        self.assertEqual(len(f.native.pages), 10)
        f.chunk(257, participants=f.senders[1:])
        self.assertEqual(f.receiver.get_finished(), {"r"})
        f.receiver.release(set())
        self.assertFalse(f.native.pages)
        self.assertFalse(f.pool.policy.receive_slots)
        self.assertFalse(f.writer.slots[656, 128].references)

    def test_mismatched_peers_reject_before_registration(self):
        with self.assertRaisesRegex(ValueError, "cpu_pull_batch_layers must match"):
            self._flow(2, decode_width=4)

    def test_lost_replies_do_not_repeat_grouped_dma(self):
        f = self._flow(4)
        sender = f.senders[0]
        call = sender._call
        pending = {"plan_transfer", "pull", "complete_transfer"}

        def drop_once(endpoint, message, **kwargs):
            reply = call(endpoint, message, **kwargs)
            if message["op"] in pending:
                pending.remove(message["op"])
                raise ConnectionError("lost reply after delivery")
            return reply

        f.seed(257)
        f.native.commit_lost = True
        with patch.object(sender, "_call", drop_once):
            f.chunk(257)
        self.assertFalse(pending)
        self.assertEqual(f.native.calls.count("submit"), 2)
        self.assertEqual(f.native.calls.count("commit"), 3)
        self.assertEqual(f.receiver.get_finished(), {"r"})
        f.assert_payload(257)
        f.receiver.release({"r"})
        self.assertFalse(f.writer.slots[656, 128].references)

    def test_same_endpoint_mixed_lengths_keep_separate_receipts_and_slots(self):
        for completion_queue in (False, True):
            with self.subTest(completion_queue=completion_queue):
                f = self._flow(4, completion_queue=completion_queue)
                sender = f.senders[0]
                requests, generations = {}, {"r": "a1", "s": "a2"}
                for name, tokens, start in (("r", 128, 0), ("s", 257, 4)):
                    pages = tuple(range(start, start + 4))
                    f.blocks = (pages,) * 4
                    f.seed(tokens, name, generations[name])
                    for i, memory in enumerate(sender.memories.values()):
                        memory.planes["main"][start : start + 4].fill_(start * 10 + i)
                    requests[name] = SimpleNamespace(
                        remote_tp_size=1,
                        remote_host="127.0.0.1",
                        remote_port=f.receiver.server.port,
                        local_block_ids=f.blocks,
                        local_transed_tokens=0,
                        local_computed_tokens=tokens,
                        prompt_len=tokens,
                        chunk_finish=True,
                    )
                sender.bind(SimpleNamespace(requests=requests, generations=generations))
                for layer in sender.memories:
                    sender.written(layer)
                sender.complete_drafting()
                sender.complete_forward()
                for layer in sender.memories:
                    sender.wait_layer(layer)
                self.assertEqual(f.receiver.get_finished(), {"r", "s"})
                self.assertEqual(f.native.calls.count("submit"), 4)
                for name, pages_per_layer, value in (("r", 1, 0), ("s", 2, 40)):
                    for i, directory in enumerate(f.writer.requests[name]):
                        self.assertEqual(len(directory.keys), pages_per_layer)
                        for key in directory.keys:
                            self.assertTrue(torch.all(f.native.pages[key] == value + i))
                    f.receiver.release({name})
                self.assertFalse(f.native.pages)
                self.assertFalse(f.writer.slots[656, 128].references)
                self.assertTrue(f.doCleanups())

    def test_failed_directory_lookup_after_commit_reclaims_all_pages(self):
        f = self._flow(4)
        f.seed(128)
        with patch.object(f.runtime, "read_committed_cpu_pull", side_effect=RuntimeError("invalid catalog")):
            f.chunk(128)
        self.assertIn("commit", f.native.calls)
        self.assertEqual(f.receiver.get_finished(), {"r"})
        self.assertTrue(f.receiver.errors)
        f.receiver.release({"r"})
        self.assertFalse(f.native.pending_puts)
        self.assertFalse(f.native.pages)
        self.assertFalse(f.writer.slots[656, 128].references)

    def test_grouped_dma_failure_releases_sources_without_publishing(self):
        f = self._flow(4)
        f.seed(129)
        f.native.fail_dma = True
        f.chunk(129)
        self.assertEqual(f.receiver.get_finished(), {"r"})
        self.assertTrue(f.receiver.errors)
        self.assertNotIn("commit", f.native.calls)
        self.assertFalse(f.native.pages)
        self.assertFalse(f.native.pending_puts)
        self.assertTrue(all(source.active is None for source in f.sdk.sources.values()))
        f.receiver.release({"r"})
        self.assertFalse(f.writer.slots[656, 128].references)
