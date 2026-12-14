# SPDX-License-Identifier: Apache-2.0
"""Check the KVIP LIFetchV2 service ABI with CPU tensors and no native launch."""

import unittest
from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from kvip.adapters.vllm import lifetch_v2 as v2

from . import test_prefill as fixture


class TestOwnerBinding(unittest.TestCase):
    histories = fixture.TestLayeredPrefill.histories
    setUp = fixture.TestLayeredPrefill.setUp

    def test_graphs_share_owner_inputs_but_pack_feedback_at_capture_batch(self):
        hot = self.hot
        hot.fused_history = hot.pool.max_tokens
        hot.fused_setup = NS(batch=2, aics=24, workers=2)
        hot.fused_outputs = torch.empty(2, 2, 8, 1, v2.TOPK, dtype=torch.int32)
        hot.fused_errors = torch.empty(2, 2, dtype=torch.int32)
        hot.fused_index_caches = [
            (torch.empty(1, 128, 1, 128, dtype=torch.float8_e4m3fn), torch.empty(1, 128, 1, 1)) for _ in hot.plan_layers
        ]
        hot._init_fused_bitmap()
        self.runtime.lease = NS(runtime=NS(batch_get_token_bytes=656))
        with patch.object(v2, "QueryInputs", partial(v2.QueryInputs, pin_memory=False)):
            ws = hot.fused_workspace = v2.V2Workspace(torch, hot, hot.fused_setup, 32)
            ws.launch = object()  # Simulate an already registered URMA workspace.
            ws.queues = {i: (torch.empty(1), torch.empty(1)) for i in hot.plan_layers}
            graphs = {batch: hot.bind_fused_selectors(NS(build_dir="."), batch) for batch in (2, 1)}

        # ABC runs in ascending capacity order. LRU and feedback stay in model order.
        self.assertEqual(hot.abc_rows, {1: 0, 0: 1})
        for batch, selectors in graphs.items():
            self.assertIs(selectors[0].inputs, selectors[1].inputs)
            bitmap = hot.fused_candidate_bitmap.flatten()
            for owner, history in enumerate(self.histories):
                selector = selectors[owner]
                bindings, state = selector.bindings.tolist(), selector.owner_state.tolist()
                table = hot._pages_for(owner)
                self.assertEqual(bindings[26] >> 32, history + hot.tail_tokens)
                self.assertEqual(bindings[27] & 0xFFFFFFFF, history)
                self.assertEqual(state[8:11], [table.data_ptr(), hot.inputs["entries"].data_ptr(), table.stride(0)])
                self.assertEqual(bindings[30], hot.abc_descriptors[1 - owner, :batch, 2:].data_ptr())
                self.assertEqual(bindings[28], bitmap.data_ptr())
                self.assertEqual(selector.lru_bitmap.shape, (batch, history // 32))
                self.assertTrue(selector.lru_bitmap.is_contiguous())
                bitmap = bitmap[hot.pool.max_requests * (history // 32) :]
                slots = hot.destinations.flatten(0, 1)[owner * batch * v2.QUERIES :]
                errors = hot.fused_errors.flatten()[owner * batch :]
                self.assertEqual(state[4], slots.data_ptr())
                self.assertEqual(state[6], errors.data_ptr())
            self.assertEqual(bitmap.numel(), 0)

        # Schedule the second row first without reordering model output or feedback.
        graphs[2][0].prepare(
            [
                NS(owner=1, begin=0, stop=2, decode=True, resident=True),
                NS(owner=2, begin=2, stop=6, decode=True, resident=False),
            ]
        )
        self.assertEqual(graphs[2][1].row_owners.tolist(), [2, 1])
        self.assertEqual(graphs[2][1].inputs.model_output_rows.tolist(), [2, 3, 4, 5, 0, 1, 6, 7])
