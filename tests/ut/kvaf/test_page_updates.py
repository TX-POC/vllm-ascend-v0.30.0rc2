# SPDX-License-Identifier: Apache-2.0
"""Incremental metadata publication preserves resident/permuted history."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from kvip.cache.page_updates import PageUpdates

from . import test_prefill as fixture


class TestPageUpdates(unittest.TestCase):
    def test_batched_groups_clear_and_fused_append(self):
        addresses = torch.zeros((3, 2, 4), dtype=torch.int64)
        valid = torch.zeros_like(addresses, dtype=torch.uint8)
        maps = torch.full((2, 3, 512), 7, dtype=torch.int32)
        fused = tuple(torch.full((3, 512), 999, dtype=torch.int64) for _ in range(2))
        updater = PageUpdates(torch, addresses, valid, maps, fused=fused, widths=(1, 4))
        rows = [(9, 1000000, 1 * 512 + 128), (22, 2000000, -1)]
        updater.submit(rows, 0)
        self.assertEqual(addresses[1, 0, 1], 1000000)
        self.assertEqual(addresses[2, 1, 2], 2000000)
        self.assertEqual(valid.sum(), 2)
        self.assertTrue((maps[0, 1, 128:256] == -1).all())
        self.assertTrue((maps[0, 1, 256:] == 7).all())
        self.assertTrue((maps[1] == 7).all())
        self.assertTrue((fused[0][1, :128] == 999).all())
        self.assertEqual(fused[1][2, 257], 2000000 + 2624)
        before = addresses.clone()
        updater.submit([], 1)
        self.assertTrue(torch.equal(addresses, before))

    def test_npu_matches_reference(self):
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            self.skipTest("requires Ascend NPU")
        addresses = torch.zeros((3, 2, 4), dtype=torch.int64)
        valid = torch.zeros_like(addresses, dtype=torch.uint8)
        maps = torch.full((2, 3, 512), 7, dtype=torch.int32)
        fused = tuple(torch.full((3, 512), 999, dtype=torch.int64) for _ in range(2))
        actual = [t.npu() for t in (addresses, valid, maps)]
        actual_fused = tuple(t.npu() for t in fused)
        cpu = PageUpdates(torch, addresses, valid, maps, fused=fused, widths=(1, 4))
        npu = PageUpdates(torch, *actual, fused=actual_fused, widths=(1, 4))
        for ring, rows in enumerate(([(9, 1000000, 640), (22, 2000000, -1)], [(10, 3000000, 768)])):
            cpu.submit(rows, ring)
            npu.submit(rows, ring)
        for expected, result in zip((addresses, valid, maps, *fused), (*actual, *actual_fused)):
            self.assertTrue(torch.equal(expected, result.cpu()))


class TestServicePublication(unittest.TestCase):
    setUp = fixture.TestWindow.setUp
    run_chunk = fixture.TestWindow.run_chunk

    def test_retirement_records_share_write_upload_without_touching_graph_slots(self):
        hot = self.hot
        launch = Mock()
        kernel = SimpleNamespace(publish_pages_kernel={(2,): launch})
        updates, slots = hot.page_updates, hot.all_writes
        hot.write_hosts[0][: slots.numel()].fill_(-3)
        hot.page_clear_rows.add(("a", 0))
        rows = [(3, 300, 128), (4, 400, -1)]
        with (
            patch.object(updates, "on_npu", True),
            patch.dict(sys.modules, {"kvip.cache._page_updates_kernel": kernel}),
            fixture.record_npu_transfers() as copies,
        ):
            hot._upload_writes(0, rows)
        self.assertEqual([src.numel() for src in copies], [slots.numel() + 6])
        self.assertTrue((slots == -3).all())
        launch.assert_called_once()
        table, addresses, valid, mapping, _ = launch.call_args.args
        self.assertEqual(table.view(-1, 3).tolist(), [list(row) for row in rows])
        self.assertIs(addresses, updates.addresses)
        self.assertIs(valid, updates.valid)
        self.assertIs(mapping, updates.token_to_slot)

    def test_upload_only_delta_and_skip_unchanged_history(self):
        self.run_chunk([("a", 0, 256, 512)])
        updater = self.hot.page_updates
        with patch.object(updater, "submit", wraps=updater.submit) as submit:
            self.run_chunk([("a", 256, 256, 512)])
            self.assertEqual(len(submit.call_args.args[0]), 2)
            self.run_chunk([("a", 512, 1, 512)])
            self.assertEqual(len(submit.call_args.args[0]), 2)
            submit.reset_mock()
            self.run_chunk([("a", 513, 1, 512)])
            submit.assert_not_called()
        owner = self.hot.owners["a"]
        self.assertEqual(self.hot.valid[owner, 0].sum(), 4)
        self.hot.release("a")
        self.assertNotIn(("a", 0), self.hot.published_pages)
