# SPDX-License-Identifier: Apache-2.0
"""Check the KVIP LIFetchV2 service ABI with CPU tensors and no native launch."""

import unittest
from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from kvip.adapters.vllm import lifetch_v2 as v2

from . import test_prefill as fixture


def bind_cpu_graphs(hot, runtime, workers=3, routes=None):
    """Use the installed KVIP Fetch ABI, replacing only device and library calls."""
    config = NS(build_dir=".")
    runtime.execution = ("urma", "aiv", "direct")
    runtime.get_execution_resources = Mock(return_value=NS(cores=workers))
    context = dict(worker_count=workers, jettys_per_core=1, device_channel_entity=100, device_queue_state=200)
    runtime.lease = Mock(runtime=NS(batch_get_token_bytes=656))
    runtime.lease.register_output.return_value = context
    runtime.lease.check_stream.return_value = NS(npu_stream=17)
    hot.writer.fetch_backends = routes or {}
    gather = Mock(runtime=runtime.lease.runtime)
    gather.register_output.return_value = dict(worker_count=2, device_gather_args=4096)

    def bind_runtime(*args, gather_capacity=None):
        if gather_capacity is None:
            return runtime.lease
        assert gather_capacity == 2 * v2.QUERIES * v2.TOPK
        return gather

    with (
        patch.object(v2, "QueryInputs", partial(v2.QueryInputs, pin_memory=False)),
        patch("kvip.runtime.build.kvaf_build_paths", return_value=("/cann", "/headers")),
        patch("kvip.runtime.device.query_device_resources", return_value={"effective_aic": 24, "aiv": 48}),
        patch.object(v2, "build_libraries", return_value=("lib.so",)),
        patch.object(v2.ctypes, "CDLL") as library,
        patch(f"{fixture.package}.packed_runtime.bind_v2_runtime", side_effect=bind_runtime),
    ):
        library.return_value.lifetch_v2_binding_words.return_value = 32
        library.return_value.lifetch_v2_launch_model_fetch.return_value = 0
        hot.initialize_fused_workspace(config, 0, "Ascend950PR_9599", index_heads=32)
        return {batch: hot.bind_fused_selectors(config, batch) for batch in (2, 1)}


class TestOwnerBinding(unittest.TestCase):
    histories = fixture.TestLayeredPrefill.histories
    setUp = fixture.TestLayeredPrefill.setUp

    def prepare_graphs(self, workers, routes=None):
        hot = self.hot
        hot.fused_history = hot.pool.max_tokens
        hot.fused_outputs = torch.empty(2, 2, 8, 1, v2.TOPK, dtype=torch.int32)
        hot.fused_errors = torch.empty(2, 2, dtype=torch.int32)
        hot.fused_index_caches = [
            (torch.empty(1, 128, 1, 128, dtype=torch.float8_e4m3fn), torch.empty(1, 128, 1, 1)) for _ in hot.plan_layers
        ]
        hot._init_fused_bitmap()
        return bind_cpu_graphs(hot, self.runtime, workers, routes)

    def test_mixed_graphs_share_scores_but_have_distinct_fetch_bindings(self):
        graphs = self.prepare_graphs(3, {1: "aiv_gather", 2: "aiv_direct"})
        for owner in self.hot.plan_layers:
            gather, direct = graphs[1][owner], graphs[2][owner]
            self.assertIs(gather.workspace.scores, direct.workspace.scores)
            self.assertEqual(gather.workspace.fetch.cores, 2)
            self.assertEqual(direct.workspace.fetch.cores, 3)
            self.assertEqual(gather.fetch_binding[8:10].tolist(), [4096, 0])
            self.assertEqual(int(gather.fetch_binding[12]), v2.QUERIES * v2.TOPK)
            self.assertEqual(direct.fetch_binding[8:10].tolist(), [100, 200])

    def test_gather_only_does_not_require_direct_workers(self):
        graphs = self.prepare_graphs(0, {1: "aiv_gather", 2: "aiv_gather"})
        self.runtime.get_execution_resources.assert_not_called()
        for owner in self.hot.plan_layers:
            self.assertIs(graphs[1][owner].fetch_binding, graphs[2][owner].fetch_binding)

    def bind_and_replay(self, workers):
        hot = self.hot
        graphs = self.prepare_graphs(workers)
        self.assertEqual(hot.fused_receipts.shape, (len(hot.plan_layers), workers, 32))
        self.assertEqual(hot.fused_workspace.fetch.remote.shape[0], workers)
        self.assertGreaterEqual(hot.fused_workspace.fetch.lane_stride * workers, 2 * v2.QUERIES * v2.TOPK)

        for owner in hot.plan_layers:
            fetch = graphs[2][owner].fetch_binding
            self.assertIs(fetch, graphs[1][owner].fetch_binding)
            self.assertEqual(fetch[8:11].tolist(), [100, 200, hot.bytes_outputs[owner].data_ptr()])
            for batch in (2, 1, 2):
                selector = graphs[batch][owner]
                shape = (batch * v2.QUERIES, 32)
                selector.select_decode(
                    torch.empty(*shape, 128, dtype=selector.keys.dtype),
                    torch.empty(shape, dtype=torch.bfloat16),
                    NS(block_table=torch.zeros(batch, 1, dtype=torch.int32)),
                    torch.empty(shape, dtype=selector.scales.dtype),
                )
                self.assertEqual(selector.workspace.launch.call_args.args[-2:], (fetch.data_ptr(), workers))
        self.assertEqual(self.runtime.lease.register_output.call_count, len(hot.plan_layers))
        self.runtime.get_execution_resources.assert_called_once_with(("urma", "aiv", "direct"))
        return graphs

    def test_remote_direct_uses_four_workers_across_graph_batches(self):
        self.bind_and_replay(4)

    def test_shared_fetch_uses_smallest_owner_budget_and_ignores_gather(self):
        hot = self.hot
        hot.fused_setup = NS(batch=2)
        hot.fused_workspace = NS(fetch=NS(cores=4), device="cpu")
        hot.plan_layers = (0, 1)
        direct = ("urma", "aiv", "direct")
        single, packed, follower = (656, 128), (656, 512), (656, 512, "gather_read")
        self.writer.groups = [NS(runtime_key=key) for key in (single, packed, follower)]
        self.writer.prefill_runtimes = {
            key: NS(execution=direct, get_execution_resources=Mock(return_value=NS(cores=cores)))
            for key, cores in ((single, 4), (packed, 3), (follower, 1))
        }
        hot._bind_fetch_workers()
        self.assertEqual(hot.fused_workspace.fetch.cores, 3)
        for key in (single, packed):
            self.writer.prefill_runtimes[key].get_execution_resources.assert_called_once_with(direct)
        self.writer.prefill_runtimes[follower].get_execution_resources.assert_not_called()

    def test_no_direct_workers_fails_before_registration(self):
        with self.assertRaisesRegex(RuntimeError, "no workers"):
            self.bind_and_replay(0)
        self.runtime.lease.register_output.assert_not_called()

    def test_graphs_share_owner_inputs_but_pack_feedback_at_capture_batch(self):
        hot = self.hot
        graphs = self.bind_and_replay(3)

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
