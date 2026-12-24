# SPDX-License-Identifier: Apache-2.0
"""Exercise long prompts without allocating model-sized HBM or DDR buffers."""

import importlib
import unittest
from collections import deque
from types import SimpleNamespace as NS
from unittest.mock import Mock

import test_kvaf_pd_flow as flow

layout = importlib.import_module(f"{flow.PACKAGE}.pd.layout")
state = importlib.import_module(f"{flow.PACKAGE}.state")
PAGE = 128 * 656
STRIDE = 1 << 31


class TestCpuBatchPlan(unittest.TestCase):
    def _plan(self, pages, *, layers=4, width=4, capacity=None, reserve=8):
        indices = {f"l{i}": i for i in range(layers)}
        slots = state.DDRSlotPool(pages * layers if capacity is None else capacity)
        slots.partition(dict.fromkeys(range(layers), 1))
        writer = NS(
            configure_slot_regions=lambda: None,
            slots={(656, 128): slots},
            groups=[NS(geometry=(656, 128)) for _ in indices],
            requests={"r": [NS(keys=[], addresses=[], reserved=[]) for _ in indices]},
        )
        self.receiver = receiver = flow.RECEIVER.Receiver(
            flow.Runtime(flow.SDK()),
            writer,
            NS(indices=indices),
            {},
            host="",
            port=0,
            start_immediately=False,
            push_target_factory=Mock(),
            request_level_transfer=True,
            cross_layer_pull=True,
            optimize_push_control=True,
            optimize_push_receive=True,
            optimize_cpu_pull=True,
            optimize_cpu_pull_prepare=True,
            optimize_cpu_pull_publish=True,
            optimize_cpu_pull_fence_elision=True,
            optimize_cpu_pull_lane=True,
            optimize_cpu_pull_deferred_publish=True,
            cpu_pull_batch_layers=width,
            cpu_pull_reserve_batch_layers=reserve,
            decode_access=NS(priority=object(), interval=0),
        )
        receiver._exclusive_pool = self.slots = slots
        # All layers share a template with non-monotone source block IDs.
        self.plan = layout.LayerPlan(
            tuple(range(pages)), tuple(i * PAGE for i in reversed(range(pages))), layout.Segments()
        )
        prepared, plans, request = [], [], {"id": "r"}
        for layer, i in indices.items():
            msg = dict(
                job=layer,
                layer=layer,
                generation="1",
                producer="P",
                first=0,
                tokens=pages * 128,
                final=True,
                member=0,
                ratio=1,
            )
            job = receiver._new_plan_job(request, msg, self.plan, ())
            source = NS(group=i // width % 2, cpu_mr_id=i // (width * 2) + 1, cpu_mr_offset=i % width * STRIDE)
            plans.append(msg)
            prepared.append((job, (), source, None, False))
            receiver.jobs[layer] = job
        receiver._group_cpu_pulls(prepared)
        if reserve > 1:
            receiver._group_cpu_reservations(plans, prepared)
        receipt, publications = frozenset(indices), deque()
        for job in receiver.jobs.values():
            job.transfer_jobs = receipt
            if job.count["cpu"] == 1:
                job.cpu_publications = publications
        return [job for job in receiver.jobs.values() if job.count["cpu"]]

    def test_limit_rebases_singleton_and_preserves_layer_plans(self):
        for pages, expected in ((1015, [4060]), (1024, [4096]), (1040, [3120, 1040])):
            with self.subTest(pages=pages):
                owners = self._plan(pages)
                self.assertEqual(len(owners), len(expected))
                for owner, size in zip(owners, expected):
                    reservation = self.receiver._reserve_cpu_slots(owner, 0)
                    self.receiver._prepare_cpu_pull(owner, 0, reservation)
                    ready = NS(source=NS(mr_length=4 * STRIDE))
                    tx = self.receiver._build_cpu_pull(owner, 0, ready, reservation)
                    self.assertEqual(len(tx.segments.sources), size)
                    for i, member in enumerate((owner, *owner.cpu_followers)):
                        self.assertIs(member.plan, self.plan)
                        offset = int(member.layer[1:]) * STRIDE
                        self.assertEqual(
                            tx.segments.sources[i * pages : (i + 1) * pages],
                            tuple(offset + p * PAGE for p in reversed(range(pages))),
                        )
                self.assertEqual(len(self.slots.references), pages * 4)

    def test_no_group_crosses_lane_or_mr_and_reserve_counts_layers(self):
        owners = self._plan(1015, layers=78)
        self.assertEqual(len(owners), 20)
        self.assertEqual(len(owners[-1].cpu_followers), 1)
        self.assertEqual(len({id(owner.cpu_reserve_batch) for owner in owners}), 10)
        self.assertEqual(self.slots.references, {})
        self.assertEqual(self._plan(0), [])
        self.assertEqual([j.count["cpu"] for j in self._plan(4097)], [2] * 4)

    def test_reservation_exhaustion_rolls_back_both_groups(self):
        first, _ = self._plan(2, layers=8, capacity=15)
        with self.assertRaisesRegex(RuntimeError, "exhausted"):
            self.receiver._reserve_cpu_batch(first.cpu_reserve_batch, first)
        self.assertEqual(self.slots.references, {})
        self.assertEqual(self.slots.extents, [(0, 15)])
        self.assertEqual(first.cpu_reserve_batch.pending, {})
        self.assertFalse(any(job.transfers for job in self.receiver.jobs.values()))

    def test_cross_receipt_or_invalid_directory_cannot_publish(self):
        (owner,) = self._plan(2, reserve=1)
        owner.cpu_followers[-1].transfer_jobs = frozenset({"other"})
        with self.assertRaisesRegex(RuntimeError, "lost its request"):
            self.receiver._reserve_cpu_slots(owner, 0)
        self.assertFalse(self.slots.references)
        with self.assertRaisesRegex(RuntimeError, "does not cover"):
            self.receiver._queue_cpu_directories(owner, list(range(8)), list(range(7)))
        self.assertFalse(owner.cpu_publications)
