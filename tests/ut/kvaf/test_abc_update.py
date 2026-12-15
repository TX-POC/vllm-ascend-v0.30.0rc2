# SPDX-License-Identifier: Apache-2.0
"""Batched ABC updates preserve device-owned history and inactive request rows."""

import unittest
from unittest.mock import patch

import torch
from kvip.cache.abc import update_abc

from . import test_prefill as fixture


class TestABC(unittest.TestCase):
    def test_wrap_full_empty_and_nonidentity_groups(self):
        forward = torch.full((3, 5, 2048), 99, dtype=torch.int16)
        reverse = torch.full((3, 5, 1408), 88, dtype=torch.int32)
        expected_forward, expected_reverse = forward.clone(), reverse.clone()
        desc = torch.tensor(
            [[[2, 4, 350, 734], [2, 1, 768, 768]], [[0, 3, 383, 390], [0, 2, 128, 140]]], dtype=torch.int32
        )
        for group in desc:
            for layer, owner, begin, end in group.tolist():
                for token in range(begin, end):
                    expected_forward[layer, owner, token] = 1024 + token % 384
                expected_reverse[layer, owner, 1024:1408] = -1
                for token in range(begin, end):
                    expected_reverse[layer, owner, 1024 + token % 384] = token
        update_abc(forward, reverse, desc, 2, 1024, 384)
        torch.testing.assert_close(forward, expected_forward)
        torch.testing.assert_close(reverse, expected_reverse)


class TestBatchedPrepare(unittest.TestCase):
    setUp = fixture.TestWindow.setUp
    run_chunk = fixture.TestWindow.run_chunk
    assert_prefix = fixture.TestWindow.assert_prefix

    def test_sparse_put_keeps_abc_until_first_page_overwrite(self):
        layout = fixture.helpers.layout_module
        first, page = layout.TOPK, layout.BLOCK_SIZE
        # Five tokens of the last prompt page are carried over from prefill.
        # A Q4 decode then crosses the wrap boundary by exactly one token.
        prompt, wrap = first + 5, first + self.hot.tail_tokens
        for start in range(0, first, 512):
            self.run_chunk([("a", start, 512, prompt)])
        self.run_chunk([("a", first, prompt - first, prompt)])
        self.run_chunk([("a", prompt, 4, prompt)])
        owner = self.hot.owners["a"]
        maps = self.manager.groups[0].device
        forward, reverse = maps.token_to_slot[owner], maps.slot_to_token[owner]
        payload = self.hot.hot[0].view(-1, layout.TOKEN_BYTES)[owner * self.hot.slot_capacity :]
        self.assertEqual(self.hot.abc_descriptors[0, 0, 2:].tolist(), [first, prompt + 4])
        self.assertEqual(int(forward[first - 1]), first - 1)

        # The real CPU Put publishes one more page after the second page fills.
        index = first // page
        state = self.writer.requests["a"][0]
        with patch.object(self.hot.page_updates, "submit", wraps=self.hot.page_updates.submit) as submit:
            for start in range(prompt + 4, wrap - 3, 4):
                self.run_chunk([("a", start, 4, prompt)])
            self.assertEqual(len(state.addresses), index + 1)
            self.assert_prefix("a", first + page)
            self.assertFalse(self.hot.valid[owner, 0, index])
            submit.assert_not_called()
            tokens = torch.arange(first, wrap - 3)
            slots = self.hot.tail_start + tokens % self.hot.tail_tokens
            torch.testing.assert_close(forward[tokens].long(), slots)
            torch.testing.assert_close(reverse[slots].long(), tokens)
            torch.testing.assert_close(payload[slots, 0], tokens.remainder(127).to(payload.dtype))

            # A second Put is not needed to publish the address and clear T2S.
            self.run_chunk([("a", wrap - 3, 4, prompt)])
            submit.assert_called_once()
            self.assertEqual(len(submit.call_args.args[0]), 1)
            self.assertEqual(len(state.addresses), index + 1)
            self.assertTrue(self.hot.valid[owner, 0, index])
            self.assertEqual(int(self.hot.addresses[owner, 0, index]), state.addresses[index])
            self.assertTrue((forward[first : first + page] == -1).all())
            self.assertEqual(int(forward[wrap]), int(slots[0]))
            self.assertEqual(int(reverse[slots[0]]), wrap)
            self.assertTrue((reverse[slots[1:page]] == -1).all())
            self.assertEqual(int(payload[slots[0], 0]), wrap % 127)
            torch.testing.assert_close(forward[tokens[page:]].long(), slots[page:])

            # Rejected drafts can shorten the write end again. Never resurrect the retired page.
            self.run_chunk([("a", wrap - 2, 1, prompt)])
            submit.assert_called_once()
            self.assertEqual(self.hot.abc_descriptors[0, 0, 2:].tolist(), [first + page, wrap - 1])
            self.assertTrue((forward[first : first + page] == -1).all())

        self.writer.release_requests(("a",))
        self.run_chunk([("a", 0, 5, 5)])
        self.run_chunk([("a", 5, 1, 5)])
        self.assertEqual(self.hot.owners["a"], owner)
        self.assertEqual(self.hot.abc_descriptors[0, 0, 2:].tolist(), [0, 6])
        self.assertFalse(self.hot.valid[owner, 0, index])
        self.assertEqual(int(forward[wrap]), -1)

    def test_stable_decode_does_not_reupload_tables(self):
        self.run_chunk([("a", 0, 260, 260)])
        self.run_chunk([("b", 0, 260, 260)])
        self.run_chunk([("a", 260, 4, 260), ("b", 260, 4, 260)])
        calls = []
        original = torch.Tensor.copy_

        def copy(target, source, *args, **kwargs):
            calls.append(target.data_ptr())
            return original(target, source, *args, **kwargs)

        with patch.object(torch.Tensor, "copy_", copy):
            self.run_chunk([("a", 264, 4, 260), ("b", 264, 4, 260)])
        self.assertNotIn(self.hot.resident_tables.data_ptr(), calls)
        self.assertNotIn(self.hot.inputs["blocks"].data_ptr(), calls)
        for target in (self.hot.spare_slots, self.hot.spare_bitmap, self.hot.abc_descriptors):
            self.assertEqual(calls.count(target.data_ptr()), 1)
        # Reordering active requests must update request-row page tables.
        with patch.object(torch.Tensor, "copy_", copy):
            self.run_chunk([("b", 268, 4, 260), ("a", 268, 4, 260)])
        self.assertEqual(calls.count(self.hot.resident_tables.data_ptr()), 1)
        self.assertEqual(calls.count(self.hot.inputs["blocks"].data_ptr()), 1)


if __name__ == "__main__":
    unittest.main()
