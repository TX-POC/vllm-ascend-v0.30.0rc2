# SPDX-License-Identifier: Apache-2.0
"""Long-context PD plans and Decode replay without allocating a full model."""

import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_kvaf_pd_cpu_batch as batch
import test_kvaf_pd_cpu_batch_flow as batch_flow
import test_kvaf_pd_flow as flow
import torch

from tests.ut.kvaf.test_adapter import layout_module as cache_layout

push = importlib.import_module(f"{flow.PACKAGE}.pd.push")
CONTEXT = 1 << 20
PROMPT = CONTEXT - 1024
PAGES = PROMPT // cache_layout.BLOCK_SIZE


def _layout(base, main_pages):
    planes = []
    cursor = base
    for name, width in batch.layout.PLANE_BYTES:
        pages = main_pages if name == "main" else PAGES
        plane = batch.layout.Plane(name, cursor, pages, width)
        planes.append(plane)
        cursor += pages * plane.block_bytes
    return batch.layout.LayerLayout("layer", base, cursor - base, tuple(planes))


class TestPDLongContext(unittest.TestCase):
    def test_tp1_indexer_scale_and_replay_tail_fit_write_limits(self):
        source = _layout(1 << 32, PAGES)
        output = _layout(1 << 36, 1)
        src = dict.fromkeys(("main", "indexer", "scale"), tuple(reversed(range(PAGES))))
        dst = dict.fromkeys(("indexer", "scale"), tuple(range(PAGES)))
        dst["main"] = (0,) * PAGES
        plan = batch.layout.plan_layer(source, output, src, dst, PROMPT, bulk_offsets=True, replay_tail=True)
        self.assertEqual(len(plan.full_blocks), PAGES)
        self.assertEqual(plan.hbm.sources[0], plan.main_sources[-1])
        self.assertEqual(plan.hbm.lengths[0], 127 * 656)
        self.assertEqual(len(plan.hbm.sources), 2 * PAGES + 1)
        expected = PROMPT * (128 + 4) + 127 * 656
        limit = 40 << 20
        transferred = 0
        for segment in plan.hbm.batches():
            for arrays in push.write_batches(segment.sources, segment.destinations, segment.lengths, max_bytes=limit):
                write = batch.layout.Segments(*arrays)
                write.validate_call(source.nbytes, output.nbytes)
                self.assertLessEqual(sum(write.lengths), limit)
                transferred += sum(write.lengths)
        self.assertEqual(transferred, expected)

    def test_split_slab_offsets_feed_dense_replay_and_grouped_c8_writes(self):
        # Use the actual 4096-segment boundary. Each layer has a distinct
        # source offset in the same registered slab, including offsets >4 GiB.
        fixture = batch.TestCpuBatchPlan()
        jobs = fixture._plan(PAGES, width=4)
        receiver = fixture.receiver
        states = receiver.writer.requests["r"]
        self.assertEqual([job.count["cpu"] for job in jobs], [2] * 4)
        ready = SimpleNamespace(source=SimpleNamespace(mr_length=4 * batch.STRIDE))
        for layer, (job, state) in enumerate(zip(jobs, states, strict=True)):
            self.assertFalse(job.cpu_followers)
            for index in range(job.count["cpu"]):
                reservation = receiver._reserve_cpu_slots(job, index)
                receiver._prepare_cpu_pull(job, index, reservation)
                transfer = receiver._build_cpu_pull(job, index, ready, reservation)
                start = len(state.keys)
                stop = start + len(reservation.keys)
                expected = tuple(layer * batch.STRIDE + (PAGES - 1 - page) * batch.PAGE for page in range(start, stop))
                self.assertEqual(transfer.segments.sources, expected)
                # Stand in for a successful K Commit. The socket test below
                # exercises the real publication path with reduced payloads.
                state.keys.extend(reservation.keys)
                state.addresses.extend(transfer.segments.destinations)
            self.assertEqual(len(state.addresses), PAGES)

        names = tuple(job.layer for job in jobs)
        pool = flow.BACKEND.create_decode_cache(
            names,
            1,
            128,
            CONTEXT,
            "cpu",
            native=lambda *args: args[14].zero_(),
            hbm_groups=(names,),
            fused_history=cache_layout.fused_history_capacity(CONTEXT),
            num_spec_tokens=3,
            hot_tokens=16384,
            first_token_sparse_get=True,
            optimize_decode_replay=True,
            optimize_replay_directory=True,
        )
        policy = pool.policy
        self.assertEqual(policy.fused_history, CONTEXT)
        # The aligned last page is reconstructed in ABC for first-token replay.
        pages = PAGES - 1
        policy._upload_replay_directory(0, 1, states, pages)
        self.assertTrue(policy.valid[1, :, :pages].all())
        self.assertFalse(policy.valid[1, :, pages:].any())
        self.assertFalse(policy.addresses[0].any())
        self.assertFalse(policy.addresses[1, :, pages:].any())
        policy.plans = {"r": SimpleNamespace(begin=0, stop=4, owner=1, decode=True)}
        policy.only_decode = True
        policy.all_writes[:4].fill_(policy.slot_capacity)
        positions = torch.arange(CONTEXT - 4, CONTEXT)
        policy.align_decode_writes(positions)
        slots = policy.slot_capacity + policy.tail_start + positions % policy.tail_tokens
        for layer, state in enumerate(states):
            self.assertEqual(policy.addresses[1, layer, :pages].tolist(), state.addresses[:pages])
            self.assertEqual(policy.write_slots_for(layer, 0)[:4].tolist(), (slots * 4 + layer).tolist())

    def test_multiple_pulls_per_layer_publish_and_release_once(self):
        fixture = batch_flow.TestCpuBatchFlow()
        self.addCleanup(fixture.doCleanups)
        # Three full pages split 2+1 per layer. Cover Ready/Commit/release
        # over a real control socket without a multi-GiB in-memory SDK mock.
        with patch.object(flow.RECEIVER, "MAX_SEGMENTS", 2):
            request = fixture._flow(4)
            request.seed(385)
            request.chunk(385)
            self.assertEqual(request.receiver.get_finished(), {"r"})
            request.assert_payload(385)
            for name in ("submit", "wait", "commit"):
                self.assertEqual(request.native.calls.count(name), 10)
            request.receiver.release({"r"})
            self.assertFalse(request.native.pending_puts)
            self.assertFalse(request.native.pages)
            self.assertFalse(request.writer.slots[656, 128].references)

    def test_second_batch_directory_failure_reclaims_committed_prefix(self):
        fixture = batch_flow.TestCpuBatchFlow()
        self.addCleanup(fixture.doCleanups)
        with patch.object(flow.RECEIVER, "MAX_SEGMENTS", 2):
            request = fixture._flow(4)
            request.seed(385)
            read = request.runtime.read_committed_cpu_pull

            def read_prefix_only(writer, group, keys):
                if len(keys) == 1:  # Final batch, after two pages have already been published.
                    raise RuntimeError("injected final batch catalog failure")
                return read(writer, group, keys)

            with patch.object(request.runtime, "read_committed_cpu_pull", side_effect=read_prefix_only):
                request.chunk(385)
            self.assertGreaterEqual(request.native.calls.count("commit"), 2)
            self.assertEqual(request.receiver.get_finished(), {"r"})
            self.assertTrue(request.receiver.errors)
            self.assertFalse(request.receiver.requests["r"]["published"])
            request.receiver.release({"r"})
            self.assertFalse(request.native.pending_puts)
            self.assertFalse(request.native.pages)
            self.assertFalse(request.writer.slots[656, 128].references)
