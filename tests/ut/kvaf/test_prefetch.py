# SPDX-License-Identifier: Apache-2.0
"""Layerwise prefetch dependencies and shared LIDU plans with byte-backed KV."""

import importlib
import json
import sys
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import torch
from kvip.adapters.vllm import lifetch_v2 as v2

from . import test_adapter as helpers
from . import test_prefill as fixture
from .test_owner_binding import bind_cpu_graphs

traffic = importlib.import_module(f"{fixture.package}.traffic")


class RecordedNPU:
    def __init__(self, log):
        self.log = log
        self.current = NS(name="compute", wait_event=lambda event: log.append(("wait", "compute", event)))
        self.streams = []

    def current_stream(self, device=None):
        return self.current

    def Stream(self, device=None):
        result = NS(
            name="prefetch",
            wait_event=lambda event: self.log.append(("wait", "prefetch", event)),
            synchronize=lambda: self.log.append(("synchronize_stream", "prefetch")),
        )
        self.streams.append(result)
        return result

    def Event(self):
        event = NS()
        event.record = lambda stream: self.log.append(("record", stream.name, event))
        event.synchronize = lambda: self.log.append(("synchronize", event))
        return event

    @contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous


class TestLayerwisePrefetch(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.npu = RecordedNPU(self.log)
        self.patch = patch.object(torch, "npu", self.npu, create=True)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.pool = fixture.Pool(tuple(f"l{i}" for i in range(4)), 3, 16384, "cpu")
        self.hot = fixture.Window(
            self.pool, 512, 8192, native=self.native, hbm_groups=getattr(self, "hbm_groups", None)
        )
        self.pool.policy = self.hot
        layouts = [helpers.layout(656, name) for name in self.pool.names]
        layouts = [
            replace(layout, planes=(replace(layout.planes[0], shape=tuple(cache.shape)),))
            for layout, cache in zip(layouts, self.hot.hot)
        ]
        self.runtime = fixture.Runtime()
        self.writer = fixture.Writer(
            {(656, 128): self.runtime}, {(656, 128): 512}, tuple(layouts), dict(zip(self.pool.names, self.hot.hot))
        )
        configure = getattr(self, "configure_writer", None)
        if configure is not None:
            configure()
        self.manager = fixture.Manager(self.writer)
        self.writer.feedback = self.manager
        self.manager.bind_device_pool(self.pool)
        self.addCleanup(self.manager.close)
        self.requests = {}
        original_get = self.runtime.batch_get

        def get(*args, **kwargs):
            layer = next(i for i, output in enumerate(self.hot.bytes_outputs) if output is args[-1])
            self.log.append(("get", layer, self.npu.current.name))
            return original_get(*args, **kwargs)

        self.runtime.batch_get = get
        for start in range(0, 4096, 512):
            self.chunk(start, 512)
        self.chunk(4096, 4)
        self.token = 1234
        self.impls = [NS(kvaf_hot=(self.hot, i), kvaf_group_offset=0) for i in range(4)]
        for impl in self.impls:
            impl.kvaf_index_owner = self.impls[0]
        self.bind()
        self.log.clear()

    def chunk(self, start, count):
        self.requests["a"] = NS(num_computed_tokens=start, num_prompt_tokens=4096, block_ids=(list(range(64)),))
        scheduled = {"a": count}
        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare(("a",), scheduled)
        for layer, cache in enumerate(self.hot.hot):
            plan = self.hot.plans["a"]
            values = (torch.arange(plan.start, plan.end) + layer * 29).remainder(127).to(torch.int8)
            cache.view(-1, 656)[self.hot.write_slots_for(layer, 0)[plan.begin : plan.stop]] = values[:, None]
        self.hot.after_forward(self.requests, scheduled)

    def bind(self, enabled=True):
        # Only stream/event creation sees an NPU pool; the transport stays CPU
        # so this test exercises real cache bytes without torch_npu/CANN.
        self.pool.on_npu = True
        try:
            self.hot.bind_second_layer_prefetch(enumerate(self.impls), enabled=enabled)
        finally:
            self.pool.on_npu = False

    def native(self, *args):
        layer = args[20]
        token, slot = int(args[0][0, 0, 0]), 7 + layer
        owner = self.hot.owners["a"]
        self.log.append(("plan", layer, self.npu.current.name))
        args[3][owner, token] = slot
        args[13].fill_(slot)
        args[14].zero_()
        args[14][-1] = 1
        args[15][0] = (owner * self.hot.group_count + layer) * self.hot.qcap + token // 128
        args[16][0] = token % 128 * 656
        args[17][0] = owner * self.hot.slot_capacity + slot

    def attention(self, layer, topk=None, *, prefetch_allowed=True):
        q = torch.zeros(4, 1, 2)
        if topk is None:
            topk = torch.full((4, 1, 2048), self.token, dtype=torch.int32)
        meta = NS(num_prefills=0, cum_query_lens=torch.tensor([4]), seq_lens=torch.tensor([4100]))
        module = ModuleType("vllm_ascend.device.device_op")

        def sfa(impl, q, rope, caches, indices, *args, **kwargs):
            self.log.append(("sfa", layer, self.npu.current.name))
            slot = self.hot.owners["a"] * self.hot.slot_capacity * self.hot.hbm.widths[layer]
            slot += int(indices.reshape(indices.shape[0], -1)[0, 0])
            row = caches[0].view(-1, 656)[slot]
            self.assertTrue(torch.all(row == (self.token + layer * 29) % 127))
            return q + layer

        module.DeviceOperator = NS(execute_sparse_flash_attention_process=sfa)
        with patch.dict(sys.modules, {module.__name__: module}):
            result = self.hot.attention(
                self.impls[layer], layer, q, q, topk, meta, meta.cum_query_lens, prefetch_allowed=prefetch_allowed
            )
        # The caller can enqueue MoE communication as soon as attention returns.
        self.log.append(("moe", layer, self.npu.current.name))
        return result

    def test_each_sfa_prefetches_next_layer_without_waiting_before_moe(self):
        for layer in range(4):
            torch.testing.assert_close(self.attention(layer), torch.full((4, 1, 2), float(layer)))
        work = [entry for entry in self.log if entry[0] in ("plan", "get", "sfa")]
        self.assertEqual(
            work,
            [
                ("plan", 0, "compute"),
                ("get", 0, "compute"),
                ("plan", 1, "prefetch"),
                ("get", 1, "prefetch"),
                ("sfa", 0, "compute"),
                ("plan", 2, "prefetch"),
                ("get", 2, "prefetch"),
                ("sfa", 1, "compute"),
                ("plan", 3, "prefetch"),
                ("get", 3, "prefetch"),
                ("sfa", 2, "compute"),
                ("sfa", 3, "compute"),
            ],
        )
        for source, target in ((0, 1), (1, 2), (2, 3)):
            produced, ready = self.hot.prefetch_events[source]
            fork = self.log.index(("record", "compute", produced))
            get = self.log.index(("get", target, "prefetch"))
            join = self.log.index(("wait", "compute", ready))
            self.assertLess(self.log.index(("wait", "prefetch", produced)), get)
            self.assertLess(get, self.log.index(("record", "prefetch", ready)))
            self.assertLess(get, self.log.index(("sfa", source, "compute")))
            self.assertLess(self.log.index(("sfa", source, "compute")), self.log.index(("moe", source, "compute")))
            self.assertLess(self.log.index(("moe", source, "compute")), join)
            self.assertLess(join, self.log.index(("sfa", target, "compute")))
            self.assertEqual(self.log.count(("wait", "compute", ready)), 1)
            if source:
                previous_ready = self.hot.prefetch_events[source - 1][1]
                self.assertLess(self.log.index(("wait", "compute", previous_ready)), fork)
                self.assertLess(self.log.index(("moe", source - 1, "compute")), get)
        self.assertIsNone(self.hot.pending_prefetch)
        self.assertNotIn(("synchronize_stream", "prefetch"), self.log)

    def bind_two_owners(self):
        for layer, impl in enumerate(self.impls):
            impl.kvaf_index_owner = self.impls[layer // 2 * 2]
            impl.skip_topk = bool(layer % 2)
        self.manager._bind_shared_plans(enumerate(self.impls))

    def fused_graphs(self, routes=None):
        self.bind_two_owners()
        hot = self.hot
        hot.fused_history = hot.pool.max_tokens
        hot.fused_outputs = torch.empty(4, 2, 8, 1, v2.TOPK, dtype=torch.int32)
        hot.fused_errors = torch.empty(4, 2, dtype=torch.int32)
        hot.resident_threshold = 512
        hot.resident_tables = torch.zeros((3, hot.slot_capacity // 128), dtype=torch.int32)
        hot.fused_candidate_bitmap = hot.spare_bitmap.new_zeros((2, 3, hot.history_capacity // 32))
        hot.fused_index_caches = {
            i: (torch.empty(1, 128, 1, 128, dtype=torch.float8_e4m3fn), torch.empty(1, 128, 1, 1))
            for i in hot.plan_layers
        }
        return bind_cpu_graphs(hot, self.runtime, routes=routes)

    def test_fused_feedback_uses_graph_stride_and_plan_order(self):
        graphs = self.fused_graphs()
        hot, manager = self.hot, self.manager
        graphs[2][0].prepare(
            [
                NS(owner=1, begin=0, stop=2, decode=True, resident=True),
                NS(owner=2, begin=2, stop=6, decode=True, resident=False),
            ]
        )
        self.assertEqual(graphs[2][2].row_owners.tolist(), [2, 1])
        self.assertEqual(graphs[2][2].inputs.model_output_rows.tolist(), [2, 3, 4, 5, 0, 1, 6, 7])
        hot.enabled = True
        for batch, queries in ((2, 8), (1, 4), (2, 3)):
            manager.generation += 1
            hot.indexer_selectors = graphs[batch]
            hot.decode_frames = (NS(query_offsets=[0, queries], rows=(), request_ids=()),) * 4
            for group, selector in hot.indexer_selectors.items():
                selector.physical.fill_(group + queries)
                selector.errors.fill_(group)
            with fixture.record_npu_transfers() as copied, patch.object(manager, "_commit", return_value=0) as commit:
                hot.finish(manager)
                manager.wait_pending()
            self.assertEqual(len(copied), 2 if queries == 4 * batch else 3)
            self.assertEqual(copied[0].data_ptr(), hot.fused_errors.data_ptr())
            self.assertEqual(copied[1].data_ptr(), hot.destinations.data_ptr())
            slots, errors = commit.call_args.args[1], commit.call_args.args[5]
            self.assertEqual(slots.shape, (2, queries, v2.TOPK))
            self.assertEqual(errors.tolist(), [[0] * batch, [2] * batch])
            self.assertEqual(slots[:, 0, 0].tolist(), [queries, 2 + queries])

    def test_fetch_profile_reuses_status_copy_and_never_drops_a_skipped_lru_step(self):
        hot, manager = self.hot, self.manager
        graphs = hot.fused_selectors_by_batch = self.fused_graphs({2: "aiv_direct", 1: "aiv_gather"})
        hot.indexer_selectors = graphs[2]
        hot.enabled = True
        runner = NS(kvaf_cache_state=self.pool)
        with tempfile.TemporaryDirectory() as directory, patch.object(traffic, "_counter_mhz", return_value=100):
            traffic.profile_traffic(runner, True, directory)
            lanes = hot.fused_receipts.view(torch.int64)
            for batch in (2, 1):
                manager.generation += 1
                hot.indexer_selectors = graphs[batch]
                hot.decode_frames = (NS(query_offsets=[0, 4 * batch], rows=(), request_ids=()),) * 4
                with hot.traffic_trace.mark(nullcontext(), manager.generation):
                    for group, selector in graphs[batch].items():
                        self.assertEqual(selector.bindings[22], lanes[hot.plan_rows[group]].data_ptr())
                        selector.errors.zero_()
                    hot.fused_completions[..., 0] = traffic._COMPLETED
                    hot.fused_completions[..., 3] = 32  # Fetch timeline entries
                    posts = hot.fused_posts.view(torch.int64)
                    posts[..., :9] = torch.tensor([600, 700, 800, 900, 1100, 0, 0, 100, 600])
                    posts[:, 1, :, 8] = 650
                    posts[:, 1, :, 4] = 1900
                    self.assertEqual(selector.bindings[23], posts[hot.plan_rows[group]].data_ptr())
                    lanes.zero_()
                    lanes[:, :, 3] = 1
                    lanes[0, 0, :3] = torch.tensor([1200, 3000, batch])
                    lanes[0, 1, :3] = torch.tensor([1000, 2800, 1])
                    if batch == 1:
                        lanes[0, 2, 2] = 99  # A stale Direct lane must not count towards Gather.
                with (
                    fixture.record_npu_transfers() as copied,
                    patch.object(manager, "_reserve_lru_slot", return_value=None),
                ):
                    hot.finish(manager)
                    manager.wait_pending()
                self.assertEqual(len(copied), 1)
                self.assertEqual(
                    copied[0].numel(), hot.fused_posts.numel() + 2 * hot.fused_receipts.numel() + 2 * batch
                )
            traffic.profile_traffic(runner, False, directory)
            record = json.loads(next(Path(directory).glob("kvaf_traffic_*.json")).read_text())
        self.assertEqual(record["owners"], [[0, 1], [2, 3]])
        self.assertEqual([f["tokens"] for f in record["frames"]], [[3, 0], [2, 0]])
        self.assertEqual(record["frames"][0]["fetch_us"], [20, None])
        first, second = record["frames"]
        self.assertEqual(first["stages"][0]["score_us"], 5.5)
        self.assertEqual(first["stages"][0]["post_last_us"], 18)
        self.assertEqual(first["stages"][0]["fetch_start_us"], 9)
        self.assertEqual(first["stages"][0]["fetch_end_us"], 29)
        self.assertEqual(second["stages"][0]["post_last_us"], 10)
        self.assertNotIn("fetch_end_us", second["stages"][1])
        self.assertEqual(second["config"]["fetch_aivs"], 2)
        for selectors in graphs.values():
            for selector in selectors.values():
                self.assertEqual(selector.bindings[23], 0)
                self.assertEqual(selector.fetch_binding[6], selector.workspace.fetch.completion.data_ptr())
        self.assertIsNone(hot.traffic_trace)
        self.assertTrue(all(s.bindings[22] == 0 for g in graphs.values() for s in g.values()))

    def test_profile_reuses_serial_get_totals_and_rejects_stale_receipts(self):
        counts = np.array([[2, 1, 3], [6, 2, 8]], dtype=np.int32)
        trace = traffic.TrafficTrace(self.hot)
        trace.collect(7, counts, None)
        counts.fill(0)
        self.assertEqual(list(trace._frames(None)), [{"step": 7, "tokens": [3, 8]}])
        self.hot.indexer_selectors = self.fused_graphs()[1]
        trace = traffic.TrafficTrace(self.hot)
        errors = self.hot.fused_feedback_by_batch[1][1]
        errors[1, 0] = 123
        packet = trace.packet(errors).numpy()
        self.assertEqual(trace.collect(8, None, packet).tolist(), [[0], [123]])
        self.assertEqual(list(trace._frames(None)), [])

    def test_stage_trace_detects_fetch_error_before_reusing_unmarked_feedback(self):
        hot = self.hot
        graphs = hot.fused_selectors_by_batch = self.fused_graphs()
        hot.indexer_selectors = graphs[2]
        trace = traffic.TrafficTrace(hot)
        packet = trace.packet(hot.fused_feedback_by_batch[2][1]).numpy()
        hot.fused_completions[..., 0] = traffic._COMPLETED
        hot.fused_completions[1, 0, 1] = 7
        with self.assertRaisesRegex(RuntimeError, "step=9 owner=1 lane=0"):
            trace.collect(9, None, packet)
        self.assertFalse(trace.frames)

    def test_stage_trace_skips_padding_and_keeps_partial_round(self):
        post = np.zeros((5, 4, 16), dtype=np.int64)
        post[..., :9] = [500, 600, 700, 800, 900, 0, 0, 500, 500]
        self.assertIsNone(traffic._stage_times(post, 0, 0, 100, 4))
        post[[0, 4], :, 7] = 100
        post[4, :, 7] = 300
        post[4, 2, 4] = 950
        result = traffic._stage_times(post, 0, 0, 100, 4)
        self.assertEqual(result["rounds"], [[0, 0, 4, 8], [1, 2, 4, 8.5]])
        self.assertEqual(result["post_first_us"], 8)
        self.assertEqual(result["post_lag_us"], 1)

    def test_counter_calibration_and_unstable_clock(self):
        selector = Mock(bindings=torch.zeros(1))
        selector.lease.library.kvip_counter_calibration.return_value = 0
        samples = [30, 20, 21, 20, 30, 20, 30, 40]
        with (
            patch.object(torch, "npu") as npu,
            patch.object(torch, "empty", return_value=torch.tensor([123, 20_000_123, 0, 0])),
        ):
            npu.Event.return_value.elapsed_time.side_effect = samples
            self.assertEqual(traffic._counter_mhz(selector), 1000)
            with self.assertRaisesRegex(RuntimeError, "Unstable"):
                traffic._counter_mhz(selector)

    def test_compact_lidu_input_preserves_physical_owner(self):
        self.bind_two_owners()
        row = self.manager.owners["a", 2]
        row.lru.hot_snapshot = (np.arange(2048, dtype=np.int32) + 7, np.array([-2], dtype=np.int32))
        self.manager.prepare(("a",), {"a": 4}, decode=True, padded_requests=2)
        host = self.hot.transfer_host[(self.hot.turn - 1) % 2]
        self.assertIs(self.manager.groups[3].rows[0].lru, row.lru)
        self.assertEqual(host["abc_batch"].shape[0], 2)
        self.assertEqual(host["victims_batch"].shape[0], 2)
        self.assertEqual(host["bitmap_batch"].shape[0], 2)
        with patch.object(self.hot, "prepare_op", wraps=self.hot.prepare_op) as prepare:
            self.attention(2)
        self.assertEqual(prepare.call_args.args[8][0, 0], 7)
        self.assertEqual(prepare.call_args.args[9][0, 0], -2)
        self.assertEqual(prepare.call_args.args[20], 2)

    def test_shared_owner_detects_new_pages_and_publishes_every_lane(self):
        for layer, impl in enumerate(self.impls):
            impl.skip_topk = layer != 0
        self.manager._bind_shared_plans(enumerate(self.impls))
        self.requests["a"].num_computed_tokens = 4224
        self.writer.prepare_requests(self.requests, {"a": 4})
        states = self.writer.requests["a"]
        states[0].addresses.append(100)
        with self.assertRaisesRegex(RuntimeError, "inconsistent request progress"):
            self.manager.prepare(("a",), {"a": 4}, decode=True)
        for lane, state in enumerate(states[1:], 1):
            state.addresses.append(100 + lane)
        self.manager.prepare(("a",), {"a": 4}, decode=True)
        owner = self.hot.owners["a"]
        # This page is still readable in ABC. All four lanes publish together
        # when the next write actually reaches its physical ring position.
        self.assertFalse(self.hot.valid[owner, :, 32].any())
        self.requests["a"].num_computed_tokens = 4096 + self.hot.tail_tokens
        self.writer.prepare_requests(self.requests, {"a": 4})
        self.manager.prepare(("a",), {"a": 4}, decode=True)
        self.assertEqual(self.hot.addresses[owner, :, 32].tolist(), [100, 101, 102, 103])

    def test_disabled_keeps_serial_get_order(self):
        self.bind(enabled=False)
        for layer in range(4):
            self.attention(layer)
        self.assertEqual([entry for entry in self.log if entry[0] == "get"], [("get", i, "compute") for i in range(4)])

    def test_failure_after_get_submission_drains_before_request_release(self):
        original = self.runtime.batch_get

        def fail_after_submit(*args, **kwargs):
            result = original(*args, **kwargs)
            if self.npu.current.name == "prefetch":
                self.log.append(("get_submitted", 1))
                raise RuntimeError("Get submitted but mapping failed")
            return result

        self.runtime.batch_get = fail_after_submit
        with self.assertRaisesRegex(RuntimeError, "Get submitted but mapping failed"):
            self.attention(0)
        # No ready event/result exists to let release() discover this Get.
        self.assertIsNone(self.hot.pending_prefetch)
        self.writer.release_requests(("a",))
        self.assertLess(self.log.index(("get_submitted", 1)), self.log.index(("synchronize_stream", "prefetch")))
        self.assertNotIn("a", self.hot.owners)
