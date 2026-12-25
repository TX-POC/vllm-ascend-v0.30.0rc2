# SPDX-License-Identifier: Apache-2.0
"""PD singleton DDR layout and native Get/tail continuation on CPU tensors."""

import importlib
import sys
import unittest
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from threading import Event
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from tests.ut.kvaf import test_adapter as helpers
from tests.ut.kvaf.test_grouped_get import Runtime
from tests.ut.kvaf.test_prefill import Manager, Writer

backend = importlib.import_module(f"{helpers.PACKAGE.__name__}.pd.backend")
pd_runtime = importlib.import_module(f"{helpers.PACKAGE.__name__}.pd.runtime")


class TestPDBackend(unittest.TestCase):
    def setUp(self):
        self.bind_pool(backend.create_decode_cache(("l0", "l1"), 2, 128, 8192, "cpu", native=lambda *a: a[14].zero_()))

    def bind_replay_pool(self, layers=("l0", "l1"), max_requests=2):
        self.bind_pool(
            backend.create_decode_cache(
                layers, max_requests, 384, 8192, "cpu", native=lambda *a: a[14].zero_(), optimize_decode_replay=True
            ),
            serialized=True,
        )

    def bind_pool(self, pool, *, serialized=False, ddr_slots=256):
        self.pool = pool
        self.hot = self.pool.policy
        self.runtime = Runtime(1)
        layouts = tuple(
            replace(
                helpers.layout(656, name),
                planes=(replace(helpers.layout(656, name).planes[0], shape=tuple(self.hot.hot[i].shape)),),
            )
            for i, name in enumerate(self.pool.names)
        )
        runtime = pd_runtime.SerializedRuntime(self.runtime, cross_layer_pull=True) if serialized else self.runtime
        writer_type = pd_runtime.PDTransfer if serialized else Writer
        self.writer = writer_type(
            {(656, 128): runtime},
            {(656, 128): ddr_slots},
            layouts,
            dict(zip(self.pool.names, self.hot.hot)),
        )
        self.manager = Manager(self.writer)
        self.writer.feedback = self.manager
        self.manager.bind_device_pool(self.pool)
        self.addCleanup(self.manager.close)
        self.requests = {}

    @staticmethod
    def values(tokens, layer):
        return (tokens + 29 * layer).remainder(251).to(torch.int8)

    def receive(self, tokens, *, bind_tail=True, req_id="r"):
        self.requests[req_id] = NS(num_computed_tokens=tokens, num_prompt_tokens=tokens, block_ids=(list(range(64)),))
        self.writer.prepare_requests(self.requests, {req_id: 4})
        for i, (group, state) in enumerate(zip(self.writer.groups, self.writer.requests[req_id])):
            # Emulate already committed CPU Pull payloads. SDK transaction and
            # exact-cover tests live in test_kvaf_pd.py; use the real publisher.
            keys = self.writer.slots[group.geometry].take(tokens // 128)
            for q, key in enumerate(keys):
                self.runtime.pages[key] = (
                    self.values(torch.arange(q * 128, (q + 1) * 128), i)[:, None]
                    .expand(-1, 656)
                    .reshape(-1)
                    .clone()
                    .view(torch.uint8)
                )
            state.keys.extend(keys)
            addresses = self.writer._read_addresses(group, keys)
            self.writer._publish_result(addresses, [(state, len(keys))])
            if tokens % 128 and bind_tail:
                tail = torch.full((128, 656), 120, dtype=torch.int8)
                tail[: tokens % 128] = self.values(torch.arange(tokens // 128 * 128, tokens), i)[:, None]
                self.hot.bind_received_tail(req_id, self.pool.names[i], tail, tokens)

    def prepare(self):
        self.manager.prepare(("r",), {"r": 4}, decode=True, padded_requests=1)

    def test_singleton_geometry_does_not_change_global_grouping(self):
        self.assertEqual(self.pool.groups, (("l0",), ("l1",)))
        self.assertEqual(self.hot.group_sizes, (1, 1))
        self.assertIsNone(self.hot.group_context)
        self.assertEqual(self.hot.addresses.shape[1], 2)
        self.assertEqual([g.geometry for g in self.writer.groups], [(656, 128)] * 2)
        native_layout = helpers.layout_module
        self.assertEqual(native_layout.GROUP_WIDTH, 4)
        names = ("a", "b", "c", "d")
        context = {name: NS(impl=NS(skip_topk=i > 0)) for i, name in enumerate(names)}
        self.assertEqual(native_layout.index_groups(names, context), (names,))

    def test_pd_decode_put_shares_window_and_drains_with_compute_lock_held(self):
        config = helpers.KVAFConfig()
        self.bind_pool(
            backend.create_decode_cache(
                ("l0", "l1"),
                2,
                128,
                8192,
                "cpu",
                native=lambda *a: a[14].zero_(),
                tail_tokens=config.abc_tokens(4),
                put_interval_steps=config.put_interval_steps,
            ),
            serialized=True,
        )
        self.assertEqual(self.hot.tail_tokens, 640)
        scheduled = {"r": 4, "s": 4}
        for req_id in scheduled:
            self.receive(384, req_id=req_id)
            self.hot.reserve_receive(req_id)
        self.manager.prepare(tuple(scheduled), scheduled, decode=True, padded_requests=2)
        for request in self.requests.values():
            request.num_computed_tokens = 640
        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare(tuple(scheduled), scheduled, decode=True, padded_requests=2)
        for layer, hot in enumerate(self.hot.hot):
            for index, req_id in enumerate(scheduled):
                slot = self.hot._source_offset(req_id, 3) // 656
                hot.view(-1, 656)[slot : slot + 128].fill_(index + layer + 1)
        started, allow_put = Event(), Event()
        execute = self.runtime.batch_put

        def delayed_put(**kwargs):
            started.set()
            if not allow_put.wait(3):
                raise TimeoutError("test timed out waiting for Decode")
            return execute(**kwargs)

        stream = Mock(device="cpu")
        npu = NS(
            Stream=Mock(return_value=stream),
            Event=Mock(),
            current_stream=Mock(),
            set_device=Mock(),
            stream=nullcontext,
        )
        with (
            patch.object(torch, "npu", npu, create=True),
            patch.object(self.runtime, "batch_put", side_effect=delayed_put) as put,
        ):
            self.writer.start_decode_put("cpu")
            try:
                self.writer.put_requests(self.requests, scheduled, dp_round=31)
                self.assertFalse(self.hot.submit_periodic_put(31))
                put.assert_not_called()
                with self.writer.lock:
                    self.assertTrue(self.hot.submit_periodic_put(32))
                    self.assertTrue(started.wait(2))
                    self.writer.put_requests(self.requests, scheduled, dp_round=32, periodic_attempted=True)
                    for states in self.writer.requests.values():
                        self.assertTrue(all(len(state.keys) == 4 and len(state.addresses) == 3 for state in states))
                    allow_put.set()
                    self.writer.pending_put[0].result(timeout=3)
                    self.writer.poll_put(wait=True)
                stream.wait_event.assert_called_once_with(self.hot.put_targets_ready)
            finally:
                allow_put.set()
                self.writer.close_put()
        self.assertEqual(put.call_count, 2)
        self.assertTrue(all(len(call.kwargs["keys"]) == 2 for call in put.call_args_list))
        for index, req_id in enumerate(scheduled):
            for layer, state in enumerate(self.writer.requests[req_id]):
                self.assertEqual(len(state.addresses), 4)
                self.assertTrue(torch.all(self.runtime.pages[state.keys[-1]] == index + layer + 1))

    def test_wide_mtp_fails_before_allocating_with_legacy_lidu(self):
        with patch.object(backend, "DeviceCacheState") as allocate:
            for mtp in (4, 5):
                with (
                    self.subTest(mtp=mtp),
                    self.assertRaisesRegex(ValueError, f"requires {mtp + 1} queries.*supports 4"),
                ):
                    backend.create_decode_cache(
                        ("l0",), 2, 128, 8192, "cpu", num_spec_tokens=mtp, native=lambda *a: None
                    )
            allocate.assert_not_called()

    def test_query_width_and_descriptor_stride_reach_lidu_and_get(self):
        for mtp in (2, 4, 5):
            with self.subTest(mtp=mtp):
                query_width = mtp + 1
                stride = (4 if mtp == 2 else 6) * 2048
                seen = []

                def lidu(*args, seen=seen):
                    seen.append((args[0].shape[0], args[15].numel()))
                    args[14].zero_()

                if mtp != 2:
                    lidu.pd_query_layout = (6, stride)
                    with self.assertRaisesRegex(ValueError, "requires hot_tokens"):
                        backend.create_decode_cache(("l0",), 2, 128, 8192, "cpu", num_spec_tokens=mtp, native=lidu)
                self.bind_pool(
                    backend.create_decode_cache(
                        ("l0",),
                        2,
                        128,
                        8192,
                        "cpu",
                        num_spec_tokens=mtp,
                        hot_tokens=max(8192, query_width * 2048),
                        native=lidu,
                    )
                )
                self.assertEqual(self.hot.destinations.shape[1], self.pool.max_requests * query_width)
                self.receive(2302)
                self.receive(4095, req_id="s")
                for request_ids in (("r", "s"), ("r",)):
                    scheduled = dict.fromkeys(request_ids, query_width)
                    self.writer.prepare_requests(self.requests, scheduled)
                    self.manager.prepare(request_ids, scheduled, decode=True, padded_requests=2)
                    self.assertEqual(int(self.hot.write_slots_for(0, 0).ge(0).sum()), len(request_ids) * query_width)
                    if len(request_ids) == 1:
                        self.assertEqual(self.hot.inputs["entries"][1].item(), self.pool.max_requests)
                    ends = torch.arange(1, 3, dtype=torch.int32) * query_width
                    metadata = NS(num_prefills=0, cum_query_lens=ends)
                    topk = torch.full((2 * query_width, 1, 2048), -1, dtype=torch.int32)
                    with patch.object(self.runtime, "batch_get", wraps=self.runtime.batch_get) as get:
                        self.assertEqual(self.hot.run(0, topk, metadata).shape, topk.shape)
                        self.assertEqual(get.call_args.args[2].numel(), 2 * stride)
                    self.assertEqual(seen[-1], (2 * query_width, 2 * stride))
                self.writer.prepare_requests(self.requests, {"r": query_width + 1})
                with self.assertRaisesRegex(ValueError, f"1..{query_width} decode queries"):
                    self.manager.prepare(("r",), {"r": query_width + 1}, decode=True)
                self.writer.release_requests(("r", "s"))
                self.assertFalse(self.hot.owners)

    def test_native_tail_block_binding_cannot_be_reused_by_another_live_receive(self):
        self.assertEqual(self.hot.reserve_receive("a", {"l0": 9, "l1": 7}), 0)
        self.assertEqual(self.hot.receive_slot_for("a", "l0", 9), 0)
        with self.assertRaisesRegex(RuntimeError, "still owned"):
            self.hot.reserve_receive("b", {"l0": 9})
        self.assertNotIn("b", self.hot.receive_slots)
        self.hot.release("a")
        self.assertEqual(self.hot.reserve_receive("b", {"l0": 9}), 0)
        self.assertEqual(self.hot.receive_slot_for("b", "l0", 9), 0)

    def test_resident_and_offload_decode_share_pages_without_mixing_request_bytes(self):
        pool = backend.create_decode_cache(
            ("l0", "l1"), 2, 128, 8192, "cpu", native=lambda *a: a[14].zero_(), resident_threshold=512
        )
        pool.policy.allocate_target_pool(84)
        self.bind_pool(pool)
        self.hot.hbm_bindings["r"] = (True, (3, 6, 8, 77))
        self.hot.hbm_bindings["s"] = (False, tuple(range(10, 77)))
        self.hot.reserve_receive("r")
        self.hot.reserve_receive("s")
        self.receive(300, req_id="r")
        self.receive(4096, req_id="s")
        self.manager.prepare(("r", "s"), {"r": 4, "s": 4}, decode=True)
        self.assertEqual(self.hot.inputs["entries"][0].item(), -1)
        self.assertGreater(self.hot.inputs["entries"][1].item(), 0)
        self.assertEqual(self.hot.resident_tables[0, :4].tolist(), [3, 6, 8, 77])
        for layer, cache in enumerate(self.hot.hot):
            for start, page, count in ((0, 3, 128), (128, 6, 128), (256, 8, 44)):
                data = cache.view(-1, 656)[page * 128 : page * 128 + count, 0]
                torch.testing.assert_close(data, self.values(torch.arange(start, start + count), layer))
        self.writer.release_requests(("r",))
        self.assertNotIn("r", self.hot.hbm_bindings)
        self.assertIn("s", self.hot.hbm_bindings)

        # A donor shares its Get registration with the borrower even at stride 1.
        # The aligned prompt's 127 replay rows must land in its own ABC pages.
        pool = backend.create_decode_cache(
            ("l0", "l1"),
            2,
            128,
            8192,
            "cpu",
            native=lambda *a: a[14].zero_(),
            resident_threshold=512,
            hot_tokens=(8192, 8448),
            first_token_sparse_get=True,
        )
        pool.policy.allocate_target_pool(84)
        self.bind_pool(pool, serialized=True)
        self.assertGreater(self.hot.get_output_lanes[0], 0)
        self.hot.hbm_bindings["r"] = (True, (3, 6, 8, 77))
        self.hot.hbm_bindings["s"] = (False, tuple(reversed(range(9, 77))))
        for req_id, length in (("r", 300), ("s", 2304)):
            self.hot.reserve_receive(req_id)
            self.receive(length, req_id=req_id)
        self.requests["s"].num_computed_tokens -= 1
        scheduled = {"r": 4, "s": 4}
        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare(("r", "s"), scheduled, decode=True)
        for layer, rows in enumerate(self.hot.hbm.layer_rows):
            slot = self.hot._hbm_slot("s", self.hot.tail_start + 2176 % self.hot.tail_tokens)
            torch.testing.assert_close(rows[slot : slot + 127, 0], self.values(torch.arange(2176, 2303), layer))
            torch.testing.assert_close(rows[8 * 128 : 8 * 128 + 44, 0], self.values(torch.arange(256, 300), layer))

    def test_tail_stays_in_receive_buffer_until_first_decode_prepare(self):
        for cache in self.hot.hot:
            cache.fill_(119)
        self.receive(300)
        for cache in self.hot.hot:
            self.assertTrue(torch.all(cache == 119))
        self.prepare()
        owner = self.hot.owners["r"]
        start = owner * self.hot.slot_capacity + self.hot.history_capacity + 256
        for i, cache in enumerate(self.hot.hot):
            rows = cache.view(-1, 656)
            expected = self.values(torch.arange(256, 300), i)
            torch.testing.assert_close(rows[start : start + 44, 0], expected)
            self.assertTrue(torch.all(rows[start + 44 : start + 128] == 119))
            self.assertEqual(self.hot.addresses[owner, i, :2].tolist(), self.writer.requests["r"][i].addresses)

    def test_missing_tail_stops_first_decode_before_using_uninitialized_abc(self):
        self.receive(300, bind_tail=False)
        with self.assertRaisesRegex(RuntimeError, "matching completed PD tail"):
            self.prepare()

    def test_missing_tail_stops_native_last_prompt_replay(self):
        self.receive(19, bind_tail=False)
        self.hot.reserve_receive("r")
        self.requests["r"].num_computed_tokens = 18
        self.writer.prepare_requests(self.requests, {"r": 1})
        with self.assertRaisesRegex(RuntimeError, "matching completed PD tail"):
            self.manager.prepare(("r",), {"r": 1}, decode=False, padded_requests=1)

    def test_concurrent_last_prompt_replays_reserve_disjoint_staging_pages(self):
        self.check_concurrent_replay(optimize=False)

    def test_paged_replay_merges_sfa_only_with_complete_hot_history(self):
        self.check_concurrent_replay(optimize=True)

    def test_paged_replay_extracts_one_interleaved_lane_per_request(self):
        self.check_concurrent_replay(optimize=True, interleaved=True)

    def check_concurrent_replay(self, *, optimize, interleaved=False):
        batch, block_size, queries = 8, 128, 4
        layers = ("l0", "l1", "l2", "l3") if interleaved else ("l0",)
        layer = len(layers) - 1
        pool = backend.create_decode_cache(
            layers,
            batch,
            block_size,
            8192,
            "cpu",
            native=lambda *a: a[14].zero_(),
            resident_threshold=128,
            optimize_decode_replay=optimize,
            hbm_groups=(layers,) if interleaved else None,
        )
        pages_per_request = pool.policy.slot_capacity // block_size
        pool.policy.allocate_target_pool(batch * pages_per_request)
        self.bind_pool(pool)
        prompt_tokens = 5 * block_size
        request_ids = tuple(f"r{i}" for i in range(batch))
        scheduled = dict.fromkeys(request_ids, queries)
        for index, req_id in enumerate(request_ids):
            first_page = 1 + index * pages_per_request
            self.hot.hbm_bindings[req_id] = (False, tuple(range(first_page, first_page + pages_per_request)))
            self.hot.reserve_receive(req_id)
            self.receive(prompt_tokens, req_id=req_id)
            self.requests[req_id].num_computed_tokens = prompt_tokens - 1

        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare(request_ids, scheduled, decode=False, padded_requests=batch)

        stages = [self.hot.stage_start + index * 2 * block_size for index in range(batch)]
        self.assertEqual([self.hot.plans[req_id].stage for req_id in request_ids], stages)
        source = self.hot.hbm.layer_rows[layer]
        self.assertLessEqual(stages[-1] + 2 * block_size, source.shape[0])
        prefix = block_size - 1
        expected_tail = self.values(torch.arange(prompt_tokens - block_size, prompt_tokens - 1), layer)
        for stage in stages:
            torch.testing.assert_close(source[stage : stage + prefix, 0], expected_tail)
        # Paged writes are still logical here. The runner expands lanes
        # in align_paged_writes after applying MTP position corrections.
        write_slots = self.hot.all_writes[: batch * queries].view(batch, queries)
        logical = torch.tensor(stages)[:, None] + prefix + torch.arange(queries)
        torch.testing.assert_close(write_slots, logical)
        # All historical pages are already hot. The replay and its padding
        # use two staging pages, including the imported partial-page prefix.
        self.runtime.reads.clear()
        query = torch.ones((batch * queries, 1, 1))
        metadata = NS(num_prefills=batch, seq_lens=torch.full((batch,), prompt_tokens + queries - 1))
        sfa = Mock(side_effect=lambda impl, q, *args, **kwargs: q)
        operator = NS(DeviceOperator=NS(execute_sparse_flash_attention_process=sfa))
        with patch.dict(sys.modules, {"vllm_ascend.device.device_op": operator}):
            self.hot.attention(NS(), layer, query, query, torch.zeros((batch * queries, 1, 2048)), metadata, None)
        if not optimize:
            self.assertIs(type(self.hot), backend.PDCachePolicy)
            self.assertEqual(self.runtime.reads, [4 * block_size] * batch)
            self.assertEqual(sfa.call_count, batch)
            return
        self.assertFalse(self.runtime.reads)
        if interleaved:
            self.assertEqual(sfa.call_count, batch)
            context = self.hot.context.view(-1, 656)
            expected = self.values(torch.arange(prompt_tokens - 1), layer)
            torch.testing.assert_close(context[: prompt_tokens - 1, 0], expected)
            return
        sfa.assert_called_once()
        call = sfa.call_args
        self.assertEqual(call.args[3][0].data_ptr(), source.data_ptr())
        self.assertEqual(call.args[6].tolist(), list(range(queries, batch * queries + 1, queries)))
        self.assertEqual(call.args[7].tolist(), [prompt_tokens + queries - 1] * batch)
        for index in range(batch):
            pages = self.hot.hbm_bindings[request_ids[index]][1]
            stage = stages[index] // block_size
            self.assertEqual(call.kwargs["block_table"][index].tolist(), [*pages[:4], stage, stage + 1])

    def test_paged_prefill_batches_variable_lengths_with_zero_padded_page_tables(self):
        self.bind_replay_pool(("l0",))
        scheduled = {"r": 1, "s": 129}
        for req_id, count in scheduled.items():
            self.requests[req_id] = NS(num_computed_tokens=0, num_prompt_tokens=count, block_ids=([1, 2],))
        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare(tuple(scheduled), scheduled, decode=False, padded_requests=2)
        (span,) = self.hot.mixed_sfa
        first, last, merged = span
        stage = self.hot.stage_start // 128
        self.assertEqual((first, last), (0, 2))
        self.assertEqual(merged.query_end.tolist(), [1, 130])
        self.assertEqual(merged.key_end.tolist(), [1, 129])
        self.assertEqual(merged.prefill_table.tolist(), [[stage, 0], [stage + 1, stage + 2]])

    def test_mixed_sfa_groups_adjacent_decodes_around_an_offloaded_replay(self):
        self.bind_replay_pool(("l0",), max_requests=5)
        scheduled = {"a": 1, "b": 4, "r": 4, "c": 2, "d": 1}
        for req_id in scheduled:
            self.receive(300, req_id=req_id)
            self.hot.reserve_receive(req_id)
        self.requests["r"].num_computed_tokens = 299
        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare(tuple(scheduled), scheduled, decode=False, padded_requests=5)
        self.runtime.reads.clear()
        query = torch.arange(14).view(-1, 1, 1)
        topk = torch.full((12, 1, 2048), -1, dtype=torch.int32)
        # Corrected Decode lengths come from the device, not the host plans.
        metadata = NS(num_prefills=1, seq_lens=torch.tensor([301, 302, 303, 301, 300], dtype=torch.int32))
        sfa = Mock(side_effect=lambda impl, q, *args, **kwargs: q + 1)
        operator = NS(DeviceOperator=NS(execute_sparse_flash_attention_process=sfa))
        with patch.dict(sys.modules, {"vllm_ascend.device.device_op": operator}):
            result = self.hot.attention(NS(), 0, query, query, topk, metadata, None)
        self.assertEqual(self.runtime.reads, [256])
        self.assertEqual([c.args[6].tolist() for c in sfa.call_args_list], [[1, 5], [4], [2, 3]])
        self.assertEqual([c.args[7].tolist() for c in sfa.call_args_list], [[301, 302], [303], [301, 300]])
        for call, start in ((sfa.call_args_list[0], 0), (sfa.call_args_list[2], 2)):
            torch.testing.assert_close(call.kwargs["block_table"], self.hot.resident_tables[start : start + 2])
        self.assertEqual(sfa.call_args_list[1].args[3][0].data_ptr(), self.hot.context.data_ptr())
        torch.testing.assert_close(result[:12], query[:12] + 1)
        self.assertTrue(result[12:].eq(0).all())

    def test_prefill_staging_rejects_a_short_layer_view_at_bind(self):
        self.hot.hbm.layer_rows[-1] = self.hot.hbm.layer_rows[-1][:-128]
        with self.assertRaisesRegex(RuntimeError, "prefill staging layout mismatch.*layer=1"):
            self.hot.bind(self.manager)

    def test_native_last_prompt_replay_then_mtp_keeps_received_and_new_bytes(self):
        self.assertIs(type(self.hot), backend.PDCachePolicy)
        self.check_replay_bytes((19, 127, 128, 129, 256, 300), optimized=False)

    def test_optimized_replay_keeps_unconfirmed_mtp_rows_in_abc(self):
        self.bind_replay_pool()
        self.check_replay_bytes((19, 127, 128, 129, 256, 300, 383, 4093, 4094, 4095), optimized=True)

    def test_interleaved_hbm_preserves_per_layer_pd_bytes_and_block_tables(self):
        layers = ("l0", "l1", "l2", "l3")
        pool = backend.create_decode_cache(
            layers, 2, 128, 8192, "cpu", native=lambda *a: a[14].zero_(), hbm_groups=(layers,)
        )
        self.bind_pool(pool, serialized=True)
        self.assertEqual(self.hot.get_output_lanes, (0, 1, 2, 3))
        self.assertEqual(len({output.data_ptr() for output in self.hot.get_outputs}), 1)
        self.assertEqual(self.hot.hbm.strides, (4,) * 4)
        diagnostics = importlib.import_module(f"{helpers.PACKAGE.__name__}.pd.diagnostics")
        self.hot.diagnostics = diagnostics.Diagnostics(1, True, "D")
        self.hot.diagnostics.select("r", "g")
        self.check_replay_bytes((127, 128, 129, 300), optimized=False)
        self.check_per_layer_get()

    def bind_lifetch(
        self,
        names,
        *,
        interleaved=False,
        sparse=False,
        mixed_replay=False,
        miss_stats=False,
        history=8192,
        ddr_slots=256,
        **options,
    ):
        from kvip.adapters.vllm import lifetch_v2 as v2

        batch = 3 if mixed_replay else 2
        capacity = helpers.layout_module.fused_history_capacity(history)
        pages = capacity // 128
        pool = backend.create_decode_cache(
            names,
            batch,
            128,
            history,
            "cpu",
            native=Mock(spec=(), side_effect=AssertionError("unexpected LIDU")),
            fused_history=capacity,
            first_token_sparse_get=sparse,
            optimize_decode_replay=mixed_replay,
            resident_threshold=512 if mixed_replay else 0,
            hbm_groups=tuple(names[i : i + 4] for i in range(0, len(names), 4)) if interleaved else None,
            **options,
        )
        if mixed_replay:
            pool.policy.allocate_target_pool(84)
        self.bind_pool(pool, serialized=True, ddr_slots=ddr_slots)
        keys = torch.empty((pages, 128, 1, 128), dtype=torch.float8_e4m3fn)
        scales = torch.empty((pages, 128, 1, 1), dtype=torch.float32)
        indexer = NS(topk_tokens=2048, k_cache=NS(kv_cache=(keys, scales)))
        context = {name: NS(impl=NS(skip_topk=True)) for name in names}
        owners = tuple(range(0, len(names), 4))
        for owner in owners:
            context[names[owner]].impl = NS(skip_topk=False, runtime_has_indexer=True, indexer=indexer)
        self.manager.bind(context, indexed_impls=self.hot.bind_index_owners(context))
        self.assertEqual(self.hot.plan_layers, owners)
        self.assertIs(self.hot.fused_index_caches[0][0], keys)
        self.runtime.batch_get_token_bytes = 656
        self.runtime.shutdown = Mock()
        self.runtime.execution = ("urma", "aiv", "direct")
        self.runtime.get_execution_resources = Mock(return_value=NS(cores=3))
        lease = Mock(runtime=self.runtime)
        lease.register_output.return_value = dict(
            worker_count=3, jettys_per_core=1, device_channel_entity=100, device_queue_state=200
        )
        lease.check_stream.return_value = NS(npu_stream=13, synchronize=Mock())
        lease.prepare_get.side_effect = lambda *args: partial(self.runtime.batch_get, *args)
        bridge = Mock()
        bridge.lifetch_v2_binding_words.return_value = 32
        bridge.lifetch_v2_launch_model_fetch.return_value = 0
        config = NS(build_dir="/sdk", enable_miss_stats=miss_stats)
        # Use KVIP's actual V2Workspace, selector, graph inputs and lease
        # adapter. Only CANN compilation, NPU streams and DMA are simulated.
        with (
            patch.object(v2, "QueryInputs", partial(v2.QueryInputs, pin_memory=False)),
            patch("kvip.runtime.build.kvaf_build_paths", return_value=("cann", "headers")),
            patch("kvip.runtime.device.query_device_resources", return_value={"effective_aic": 24, "aiv": 48}),
            patch.object(v2, "build_libraries", return_value=("bridge.so",)) as build,
            patch.object(v2.ctypes, "CDLL", return_value=bridge),
            patch.object(torch, "npu", NS(current_stream=lambda _: 13), create=True),
            patch("kvip.adapters.kvaf.KvafGetLease", return_value=lease) as create,
        ):
            self.hot.initialize_fused_workspace(config, 0, "soc", index_heads=32)
            self.hot.bind_fused_decode(config)
            self.hot.select_fused_batch(config, 1, dummy=True)
            self.hot.select_fused_batch(config, batch)
        self.assertEqual(build.call_args.kwargs["operator"], "lifetchv2")
        self.assertIsInstance(self.hot.indexer_selectors[0], v2.V2Selector)
        create.assert_called_once()
        self.assertIs(create.call_args.args[1], self.runtime)
        session = self.writer.runtimes[656, 128]
        self.assertIs(session, self.writer._pd_runtime)
        self.assertIs(session.lease, lease)
        self.assertIs(session.bind_v2_lease("bridge.so", self.hot.get_outputs[0]), lease)
        return bridge.lifetch_v2_launch_model_fetch

    def test_lifetch_launch_and_follower_get_use_per_layer_hbm(self):
        self.check_lifetch_launch_and_follower_get(1)

    def test_lifetch_1024k_first_token_with_resident_decode_and_padding(self):
        names = ("l0", "l1", "l2", "l3")
        history = 1 << 20
        prompt = history - 1024
        pages = prompt // 128
        launch = self.bind_lifetch(
            names,
            interleaved=True,
            sparse=True,
            mixed_replay=True,
            history=history,
            ddr_slots=pages * len(names),
            optimize_replay_graph=True,
            optimize_resident_replay_graph=True,
            optimize_replay_directory=True,
            optimize_decode_metadata=True,
        )
        self.assertEqual(self.hot.fused_workspace.scores.shape, (3, 4, history))
        resident_pages = (68, 69, 70, 71)
        self.hot.hbm_bindings["r"] = (True, resident_pages)
        self.hot.hbm_bindings["d"] = (False, tuple(range(1, 68)))
        # Place the resident request first in model order. The offloaded
        # request needs one extra Index page for the three draft positions.
        index = torch.zeros((3, history // 128), dtype=torch.int32)
        index[0, :4] = torch.arange(pages + 1, pages + 5)
        index[1, : pages + 1] = torch.arange(pages + 1)
        self.requests = {
            "r": NS(num_computed_tokens=300, num_prompt_tokens=300, block_ids=(index[0, :4].tolist(),)),
            "d": NS(
                num_computed_tokens=prompt - 1, num_prompt_tokens=prompt, block_ids=(index[1, : pages + 1].tolist(),)
            ),
        }
        scheduled = {"r": 4, "d": 4}
        for req_id in scheduled:
            self.hot.reserve_receive(req_id)
            self.writer.protect_receive(req_id)
        self.writer.prepare_requests(self.requests, scheduled)
        self.hot.bind_received_resident("r", 300, resident_pages)
        self.writer.complete_receive("r")

        # The SDK mock only checks lengths. Share page bytes while keeping
        # distinct slot IDs and addresses for all four DDR directories.
        payload = torch.zeros(128 * 656, dtype=torch.uint8)
        self.writer.configure_slot_regions()
        for layer, state in enumerate(self.writer.requests["d"]):
            group = self.writer.groups[layer]
            keys = self.writer.slots[group.geometry].take(pages, region=layer)
            self.runtime.pages.update(dict.fromkeys(keys, payload))
            state.keys.extend(keys)
            self.writer._publish_result(self.writer._read_addresses(group, keys), [(state, pages)])
            self.hot.bind_received_tail("d", names[layer], payload, prompt, replay=True)
        self.writer.complete_receive("d")
        self.hot.first_token_padding["d"] = 3
        self.assertTrue(self.hot.can_graph_decode("d"))
        self.manager.prepare(tuple(scheduled), scheduled, decode=True, padded_requests=3)
        self.assertEqual(self.hot.sparse_replay_pages, {"d": pages - 1})
        directory = self.hot.addresses[self.hot.owners["d"]]
        for layer, state in enumerate(self.writer.requests["d"]):
            self.assertEqual(directory[layer, : pages - 1].tolist(), state.addresses[:-1])
        self.assertFalse(directory[:, pages - 1 :].any())

        positions = torch.tensor([300, 301, 302, 303, prompt - 1, prompt, prompt + 1, prompt + 2])
        with patch.object(self.hot, "align_write_slots"):  # Paged NPU write kernel.
            self.hot.align_decode_writes(positions)
        metadata = NS(num_prefills=0, block_table=index, cum_query_lens=torch.tensor([4, 8]))
        self.hot.prepare_indexer_metadata(0, 0, metadata)
        selector = metadata.topk_selector
        self.assertEqual(selector.inputs.query_lengths.tolist(), [1, 4, 0])
        self.assertEqual(selector.inputs.key_lengths.tolist(), [prompt, 304, 0])
        self.assertEqual(selector.inputs.model_output_rows[:8].tolist(), [4, 5, 6, 7, 0, 1, 2, 3])
        selector.logical.fill_(7)
        selector(
            torch.empty((8, 32, 128), dtype=torch.float8_e4m3fn),
            torch.empty((8, 32), dtype=torch.bfloat16),
            None,
            metadata,
            torch.empty((8, 32), dtype=torch.float32),
        )
        launch.assert_called_once()
        self.assertEqual(launch.call_args.args[10], history // 128)  # Index page-table row stride.
        self.assertEqual(launch.call_args.args[14], history)

    def test_lifetch_miss_stats_preserve_owner_counts_and_restore_decode_order(self):
        names = ("l0", "l1", "l2", "l3", "l4")
        self.bind_lifetch(names, interleaved=True, mixed_replay=True, miss_stats=True)
        self.assertEqual(self.hot.plan_weights, (4, 1))
        # Both captured batch sizes must target the same two independent
        # ScoreBindings::missCounts outputs, not the shared LI scratch area.
        counts = self.hot.fused_misses
        self.assertEqual(set(self.hot.fused_selectors_by_batch), {1, 3})
        for selectors in self.hot.fused_selectors_by_batch.values():
            for row, owner in enumerate((0, 4)):
                self.assertEqual(selectors[owner].bindings[19].item(), counts[row].data_ptr())
                self.assertNotEqual(counts[row].data_ptr(), self.hot.fused_workspace.misses.data_ptr())
        self.hot.hbm_bindings["r"] = (True, (68, 69, 70, 71))
        self.hot.hbm_bindings["d"] = (False, tuple(range(1, 68)))
        self.receive(300, req_id="r")
        self.receive(4096, req_id="d")
        scheduled = {"r": 4, "d": 4}
        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare(tuple(scheduled), scheduled, decode=True, padded_requests=3)

        # V2 counts are in offload-first order. Poison the resident row,
        # padding and scratch. Slots are in model order and include the ABC.
        counts.fill_(999)
        counts[0, 0, 0], counts[1, 0, 0] = 1, 2
        self.hot.fused_workspace.misses.fill_(987)
        slots, errors = self.hot.fused_feedback_by_batch[3]
        errors.zero_()
        slots.fill_(-1)
        slots[0, 4:8, 0, 0] = torch.tensor([1, 2, 2, self.hot.history_capacity])
        slots[1, 4:8, 0, 0] = torch.tensor([1, 2, 3, 1])
        submit = self.manager.submit_feedback

        def cpu_feedback(destinations, *, generation, miss_counts, device_errors, owners_only):
            self.assertEqual(miss_counts.shape, (2, 3, 32))
            self.assertTrue(miss_counts.is_contiguous())
            submit(
                destinations.numpy(),
                generation=generation,
                miss_counts=miss_counts.numpy(),
                device_errors=device_errors.numpy(),
                owners_only=owners_only,
            )

        with patch.object(self.manager, "submit_feedback", side_effect=cpu_feedback):
            self.manager.after_forward()
        self.manager.wait_pending()
        stats = self.manager.miss_stats
        self.assertEqual(stats.misses.tolist(), [1, 1, 1, 1, 2])
        self.assertEqual(stats.references.tolist(), [2, 2, 2, 2, 3])
        self.assertEqual(stats.get_counts, {4: [1], 1: [2]})
        self.assertEqual(stats.invalid, 0)
        with self.assertLogs("vllm", level="INFO") as logs:
            stats.flush()
        self.assertIn("overall_miss_pct=54.545 hits=5 misses=6 references=11", logs.output[0])

    def test_lifetch_miss_feedback_copies_compact_owners_once(self):
        self.manager.feedback_layers = (0, 4)
        self.manager.groups = (None,) * 5
        self.manager._feedback_status = torch.zeros(5, 3, dtype=torch.int32)
        counters = torch.arange(2 * 3 * 32, dtype=torch.int32).reshape(2, 3, 32)
        buffer = {"counts": torch.empty(counters.numel(), dtype=torch.int32)}
        copy = Mock(side_effect=torch.Tensor.copy_)
        with (
            patch.object(torch.Tensor, "record_stream") as record,
            patch.object(torch.Tensor, "copy_", lambda dst, *a, **kw: copy(dst, *a, **kw)),
        ):
            result = self.manager._copy_status(buffer, "counts", counters)
        record.assert_called_once_with(self.manager.copy_stream)
        copy.assert_called_once()
        self.assertTrue(copy.call_args.kwargs["non_blocking"])
        self.assertEqual(result.tolist(), counters.tolist())

    def test_lifetch_launch_and_follower_get_use_interleaved_hbm(self):
        self.check_lifetch_launch_and_follower_get(4)

    def test_lifetch_mixed_replay_preserves_per_request_indexer_lengths(self):
        for interleaved in (True, False):
            with self.subTest(interleaved=interleaved):
                self.check_lifetch_mixed_replay(interleaved)

    def check_lifetch_mixed_replay(self, interleaved):
        self.bind_lifetch(("l0", "l1", "l2", "l3"), interleaved=interleaved, sparse=True, mixed_replay=True)
        # A continuing Decode followed by two resident last-token replays.
        self.hot.hbm_bindings["d"] = (False, tuple(range(1, 68)))
        self.hot.hbm_bindings["r"] = (True, (68, 69, 70, 71))
        self.hot.hbm_bindings["s"] = (True, (72, 73, 74, 75))
        for req_id, tokens in (("d", 4096), ("r", 300), ("s", 420)):
            self.hot.reserve_receive(req_id)
            self.receive(tokens, req_id=req_id)
        self.requests["r"].num_computed_tokens = 299
        self.requests["s"].num_computed_tokens = 419
        scheduled = {"d": 4, "r": 1, "s": 4}
        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare(tuple(scheduled), scheduled, decode=False, padded_requests=3)
        # Selectors pack request rows after graph selection. Skip only the NPU page-write kernel.
        with patch.object(self.hot, "align_write_slots"):
            self.hot.align_decode_writes(torch.tensor([4096, 4097, 4098, 4099, 299, 419, 420, 421, 422]))

        metadata = NS(block_table=torch.arange(3, dtype=torch.int32).view(3, 1))
        self.hot.prepare_indexer_metadata(0, 0, metadata)
        selector = metadata.topk_selector
        selector.logical.fill_(7)
        indexer = Mock()
        indexer.select_topk_native.side_effect = lambda q, *_: torch.zeros(len(q), 1, 2048, dtype=torch.int32)
        result = selector(
            torch.empty((9, 32, 128), dtype=torch.float8_e4m3fn),
            torch.empty((9, 32), dtype=torch.bfloat16),
            indexer,
            metadata,
            torch.empty((9, 32), dtype=torch.float32),
        )
        self.assertTrue(result[:4].eq(7).all())
        self.assertTrue(result[4:].eq(0).all())
        rows = [call.args[2] for call in indexer.select_topk_native.call_args_list]
        self.assertEqual([row.cum_query_lens.tolist() for row in rows], [[1], [4]])
        self.assertEqual([row.seq_lens.tolist() for row in rows], [[300], [423]])
        self.assertEqual([row.block_table.item() for row in rows], [1, 2])
        if interleaved:
            for row, (_, _, span) in zip(rows, self.hot.mixed_sfa[1:], strict=True):
                self.assertIs(row.cum_query_lens, span.query_end)
                self.assertIs(row.seq_lens, span.key_end)
        else:
            ((_, _, merged),) = self.hot.mixed_sfa[1:]
            self.assertEqual(merged.query_end.tolist(), [1, 5])
            self.assertEqual(merged.key_end.tolist(), [300, 423])

    def check_lifetch_launch_and_follower_get(self, width):
        names = ("l0", "l1", "l2", "l3")
        launch = self.bind_lifetch(names, interleaved=width == 4)
        self.assertIsNone(self.hot.fused_misses)
        self.assertEqual(self.hot.indexer_selectors[0].bindings[19].item(), self.hot.fused_workspace.misses.data_ptr())
        registered = {
            entry.args[0].data_ptr() for entry in self.writer._pd_runtime.lease.register_output.call_args_list
        }
        self.assertEqual(registered, {output.data_ptr() for output in self.hot.get_outputs})
        self.receive(2300)
        self.prepare()
        self.hot.align_decode_writes(torch.arange(2300, 2304))
        metadata = NS(
            num_prefills=0, block_table=torch.zeros(1, 64, dtype=torch.int32), cum_query_lens=torch.tensor([4])
        )
        self.hot.prepare_indexer_metadata(0, 0, metadata)
        selector = metadata.topk_selector
        owner, token, slot = self.hot.owners["r"], 37, 7
        selector.logical.fill_(token)
        selector.physical.fill_(slot)
        selector.sfa.fill_(slot * width)
        plan = selector.plan
        plan.count.fill_(1)
        plan.indices[0] = owner * len(names) * self.hot.qcap
        plan.offsets[0] = token * 656
        plan.destinations[0] = (owner * self.hot.slot_capacity + slot) * width
        topk = selector(
            torch.empty((4, 32, 128), dtype=torch.float8_e4m3fn),
            torch.empty((4, 32), dtype=torch.bfloat16),
            None,
            metadata,
            torch.empty((4, 32), dtype=torch.float32),
        )
        launch.assert_called_once()
        self.assertEqual(launch.call_args.args[:3], (13, selector.bindings.data_ptr(), plan.binding.data_ptr()))
        self.runtime.reads.clear()
        for _ in range(2):
            for i in range(4):
                mapped = self.hot.run(i, topk, metadata)
                self.assertTrue(torch.all(mapped == slot * width + i % width))
                if i:
                    row = self.hot.hbm.layer_rows[i][owner * self.hot.slot_capacity + slot]
                    self.assertTrue(torch.all(row == self.values(torch.tensor(token), i)))
        self.assertEqual(self.runtime.reads, [1] * 6)
        runtime = self.writer._pd_runtime
        self.assertEqual(runtime.lease.prepare_get.call_count, 3)
        self.hot.prepare_indexer_metadata(1, 0, metadata)
        self.assertIsNone(metadata.topk_selector)
        runtime.shutdown()
        runtime.lease.close.assert_called_once()
        self.runtime.shutdown.assert_called_once()

    def test_lifetch_masks_sparse_replay_padding_before_index_selection(self):
        self.bind_lifetch(("l0", "l1"), sparse=True)
        self.receive(4099)
        self.hot.reserve_receive("r")
        self.receive(2304, req_id="s")
        self.requests["r"].num_computed_tokens = 4098
        self.hot.first_token_padding = {"r": 3}
        scheduled = {"r": 4, "s": 1}
        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare(tuple(scheduled), scheduled, decode=False, padded_requests=2)
        self.hot.align_decode_writes(torch.tensor([4098, 4099, 4100, 4101, 2304]))
        inputs = self.hot.indexer_selectors[0].inputs
        self.assertEqual(inputs.query_lengths.tolist(), [1, 1])
        self.assertEqual(inputs.query_ends.tolist(), [4099, 0, 0, 0, 2305, 0, 0, 0])
        self.assertEqual(inputs.model_output_rows[4], 4)

    def test_interleaved_prefetch_keeps_per_layer_addresses_with_shared_lidu(self):
        layers = ("l0", "l1", "l2", "l3")
        pool = backend.create_decode_cache(
            layers, 2, 128, 8192, "cpu", native=lambda *a: a[14].zero_(), hbm_groups=(layers,)
        )
        self.bind_pool(pool, serialized=True)
        impls = [NS(kvaf_hot=(self.hot, i), skip_topk=i > 0) for i in range(4)]
        for impl in impls:
            impl.kvaf_index_owner = impls[0]
        self.manager._bind_shared_plans(list(enumerate(impls)))
        self.assertEqual(self.hot.plan_owners, (0, 0, 0, 0))
        self.writer.decode_prefetch_runtime = NS(batch_get=Mock(wraps=self.runtime.batch_get), check_status=Mock())
        self.check_per_layer_get(prefetch=True)
        self.assertEqual(self.writer.decode_prefetch_runtime.batch_get.call_count, 3)

    def check_replay_bytes(self, lengths, *, optimized):
        for tokens, queries in ((n, q) for n in lengths for q in (1, 4)):
            with self.subTest(tokens=tokens, queries=queries):
                self.receive(tokens)
                self.hot.reserve_receive("r")
                self.requests["r"].num_computed_tokens = tokens - 1
                self.writer.prepare_requests(self.requests, {"r": queries})
                self.manager.prepare(("r",), {"r": queries}, decode=False, padded_requests=1)
                owner = self.hot.owners["r"]
                for i, cache in enumerate(self.hot.hot):
                    plan = self.hot.plans["r"]
                    prefix = (tokens - 1) % 128
                    stage = self.hot.hbm.layer_rows[i][plan.stage : plan.stage + prefix]
                    expected = self.values(torch.arange(tokens - 1 - prefix, tokens - 1), i)
                    torch.testing.assert_close(stage[:, 0], expected)
                    slots = self.hot.write_slots_for(i, 0)[:queries]
                    cache.view(-1, 656)[slots] = self.values(torch.arange(tokens - 1, tokens - 1 + queries), i)[:, None]
                self.hot.after_forward(self.requests, {"r": queries})
                self.requests["r"].num_computed_tokens = tokens - 1 + queries
                self.writer.prepare_requests(self.requests, {"r": 4})
                self.prepare()
                for i, rows in enumerate(self.hot.hbm.layer_rows):
                    committed = len(self.writer.requests["r"][i].keys) * 128
                    bound = tokens if optimized else tokens - 1 + queries
                    self.assertEqual(committed, bound // 128 * 128)
                    positions = torch.arange(committed, tokens - 1 + queries)
                    slots = owner * self.hot.slot_capacity + self.hot.history_capacity + positions % 384
                    torch.testing.assert_close(rows[slots, 0], self.values(positions, i))
                    if committed > tokens:
                        key = self.writer.requests["r"][i].keys[-1]
                        actual = self.runtime.pages[key].view(torch.int8).view(128, 656)
                        expected = self.values(torch.arange(committed - 128, committed), i)
                        torch.testing.assert_close(actual, expected[:, None].expand_as(actual))
                self.writer.release_requests(("r",))

    def test_prompt_replay_skips_unrelated_put_but_checks_failure_and_source_ownership(self):
        self.bind_replay_pool()
        for tokens in (4096, 4097, 4100):
            with self.subTest(tokens=tokens):
                self.receive(tokens)
                self.hot.reserve_receive("r")
                self.requests["r"].num_computed_tokens = tokens - 1
                self.writer.prepare_requests(self.requests, {"r": 4})
                self.manager.prepare(("r",), {"r": 4}, decode=False, padded_requests=1)
                future = Mock()
                future.done.return_value = False
                future.result.side_effect = RuntimeError("background Put failed")
                self.writer.pending_put = (future, {"other": 128})
                try:
                    with patch.object(self.writer, "publish_batch") as publish:
                        self.writer.put_requests(self.requests, {"r": 4})
                        publish.assert_not_called()
                    future.result.assert_not_called()
                    future.done.return_value = True
                    with self.assertRaisesRegex(RuntimeError, "background Put failed"):
                        self.writer.put_requests(self.requests, {"r": 4})
                    future.done.return_value = False
                    self.writer.pending_put = (future, {"r": 128})
                    with self.assertRaisesRegex(RuntimeError, "background Put failed"):
                        self.writer.put_requests(self.requests, {"r": 4})
                finally:
                    self.writer.pending_put = None
                    self.writer.release_requests(("r",))

    def test_local_recompute_batches_pages_until_restored_history_end(self):
        self.bind_replay_pool()
        scheduled = {"r": 128, "s": 128}
        for req_id in scheduled:
            self.requests[req_id] = NS(num_computed_tokens=0, num_prompt_tokens=64, block_ids=(list(range(64)),))
            self.hot.replay_ends[req_id] = 255
        with patch.object(self.runtime, "batch_put", wraps=self.runtime.batch_put) as put:
            for start, count in ((0, 128), (128, 126), (254, 4)):
                scheduled = dict.fromkeys(scheduled, count)
                for request in self.requests.values():
                    request.num_computed_tokens = start
                self.writer.prepare_requests(self.requests, scheduled)
                self.manager.prepare(tuple(scheduled), scheduled, decode=False, padded_requests=2)
                self.assertFalse(self.hot.only_decode)
                for layer, cache in enumerate(self.hot.hot):
                    for row, plan in enumerate(self.hot.plans.values()):
                        self.assertEqual(plan.prompt_end, 255)
                        slots = self.hot.write_slots_for(layer, 0)[plan.begin : plan.stop]
                        cache.view(-1, 656)[slots] = 10 * layer + row + 1
                self.writer.put_requests(self.requests, scheduled)
            self.assertEqual(put.call_count, 2)  # One Put per layer across both requests.
            self.assertTrue(all(len(call.kwargs["keys"]) == 2 for call in put.call_args_list))
        for row, req_id in enumerate(scheduled):
            for layer, state in enumerate(self.writer.requests[req_id]):
                self.assertEqual(len(state.addresses), 1)
                self.assertTrue(self.runtime.pages[state.keys[0]].eq(10 * layer + row + 1).all())
            self.requests[req_id].num_computed_tokens = 255
        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare(tuple(scheduled), scheduled, decode=True, padded_requests=2)
        self.assertTrue(self.hot.only_decode)
        self.writer.release_requests(scheduled)
        self.assertFalse(self.hot.replay_ends)

    def test_intermediate_put_overlaps_decode_until_prefill_staging_reuse(self):
        self.bind_replay_pool(("l0",))
        self.receive(300, req_id="s")
        self.hot.reserve_receive("s")
        self.requests["r"] = NS(num_computed_tokens=0, num_prompt_tokens=256, block_ids=([1, 2],))
        started, resume = Event(), Event()
        execute = self.runtime.batch_put

        def hold(**kwargs):
            started.set()
            if not resume.wait(5):
                raise TimeoutError("intermediate Put did not overlap Decode")
            return execute(**kwargs)

        def prepare(req, count):
            self.writer.prepare_requests(self.requests, {req: count})
            self.manager.prepare((req,), {req: count}, decode=req == "s", padded_requests=1)

        npu = NS(
            Stream=Mock(return_value=Mock(device="cpu")),
            Event=Mock(),
            current_stream=Mock(),
            set_device=Mock(),
            stream=nullcontext,
        )
        with patch.object(torch, "npu", npu, create=True), patch.object(self.runtime, "batch_put", side_effect=hold):
            self.writer.start_decode_put("cpu")
            try:
                prepare("r", 128)
                rows = self.hot.hot[0].view(-1, 656)
                rows[self.hot.write_slots[:128]] = 17
                self.writer.put_requests(self.requests, {"r": 128})
                self.assertTrue(started.wait(2))
                future, targets = self.writer.pending_put
                self.assertEqual(targets, {"r": 128})
                prepare("s", 4)
                self.writer.put_requests(self.requests, {"s": 4})
                self.assertFalse(future.done())
                state = self.writer.requests["r"][0]
                self.assertFalse(state.addresses)
                self.requests["r"].num_computed_tokens = 128
                result = future.result

                def complete():
                    resume.set()
                    return result(timeout=3)

                with patch.object(future, "result", side_effect=complete):
                    prepare("r", 128)
                self.assertEqual(len(state.addresses), 1)
                rows[self.hot.write_slots[:128]] = 23
                self.writer.put_requests(self.requests, {"r": 128})
                self.assertIsNone(self.writer.pending_put)
                self.assertEqual(self.writer.phase_pages, {"decode": 0, "prefill": 2})
                self.assertEqual([int(self.runtime.pages[key][0]) for key in state.keys], [17, 23])
            finally:
                resume.set()
                self.writer.close_put()

    def test_get_uses_per_layer_directory_and_656_byte_offsets(self):
        self.check_per_layer_get()

    def check_per_layer_get(self, *, prefetch=False):
        self.receive(2300)
        self.prepare()
        owner = self.hot.owners["r"]
        token, slot = 37, 7

        def native_get(*args):
            layer, count, _, qcap = args[20:24]
            self.assertEqual(count, len(self.pool.names))
            args[3][owner, token] = slot
            args[14].zero_()
            args[14][-1] = 1
            args[15][0] = (owner * count + layer) * qcap + token // 128
            args[16][0] = token % 128 * 656
            args[17][0] = owner * self.hot.slot_capacity + slot

        self.hot.prepare_op = native_get
        topk = torch.full((4, 1, 2048), token, dtype=torch.int32)
        topk[:, :, -1] = -1
        metadata = NS(num_prefills=0, cum_query_lens=torch.tensor([4]))
        self.runtime.reads.clear()
        for i, width in enumerate(self.hot.hbm.widths):
            mapped = self.hot.run(i, topk, metadata, prefetch=prefetch and i > 0)
            self.assertTrue(torch.all(mapped[:, :, :-1] == slot * width + self.hot.hbm.offsets[i]))
            self.assertTrue(torch.all(mapped[:, :, -1] == -1))
            row = self.hot.hbm.layer_rows[i][owner * self.hot.slot_capacity + slot]
            self.assertTrue(torch.all(row == self.values(torch.tensor(token), i)))
        self.assertEqual(self.runtime.reads, [1] * len(self.pool.names))

    def test_sparse_first_token_mtp_padding_does_not_fail_lidu_feedback(self):
        def lidu(*args):
            topk, ends, entries, forward = args[:4]
            lengths, slots, counts = args[7], args[13], args[14]
            # A scheduled query with an invalid token fails the entire request.
            if torch.any((topk < 0) | (topk >= lengths[0])):
                counts.copy_(torch.tensor([-1, 0]))
                return
            self.assertEqual(ends.tolist(), [4])
            slots.copy_(forward[entries[0], topk.long()])
            self.assertTrue(torch.all(slots >= self.hot.tail_start))
            counts.zero_()

        self.bind_pool(
            backend.create_decode_cache(
                ("l0",),
                1,
                128,
                8192,
                "cpu",
                native=lidu,
                first_token_sparse_get=True,
                optimize_decode_replay=False,
            ),
            serialized=True,
        )
        self.receive(4099)
        self.hot.reserve_receive("r")
        self.requests["r"].num_computed_tokens = 4098
        self.hot.first_token_padding = {"r": 3}
        scheduled = {"r": 4}
        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare(("r",), scheduled, decode=False, padded_requests=1)
        meta = NS(num_prefills=0, cum_query_lens=torch.tensor([4]))
        topk = torch.full((4, 2048), -1, dtype=torch.int32)
        topk[0].fill_(4098)
        mapped = self.hot.run(0, topk, meta)
        counts = self.hot.inputs["miss_counts"][:, : self.hot.batch + 1].numpy()
        self.manager.submit_feedback(
            self.hot.destinations[:, :4].numpy(), generation=self.manager.generation, miss_counts=counts
        )
        self.manager.wait_pending()
        self.assertTrue(torch.all(mapped[0] >= self.hot.tail_start))
        self.assertTrue(torch.all(mapped[1:] == -1))
        self.assertTrue(torch.all(self.hot.destinations[0, 1:4] == -1))
        self.assertEqual(self.runtime.reads, [])

        # Invalid real selections must still reach the native error check.
        topk[0, 0] = -1
        self.hot.run(0, topk, meta)
        with self.assertRaisesRegex(RuntimeError, "LIDU expected nonnegative counts"):
            Manager._validate_miss_counts(counts)

    def test_sparse_first_token_padding_is_request_local_across_shared_layers(self):
        layers = ("l0", "l1", "l2", "l3")
        lidu = Mock(spec_set=[], side_effect=lambda *args: args[14].zero_())
        self.bind_pool(
            backend.create_decode_cache(
                layers,
                3,
                128,
                8192,
                "cpu",
                native=lidu,
                hbm_groups=(layers,),
                first_token_sparse_get=True,
                optimize_decode_replay=True,
            ),
            serialized=True,
        )
        impls = [NS(kvaf_hot=(self.hot, i), skip_topk=i > 0) for i in range(4)]
        for impl in impls:
            impl.kvaf_index_owner = impls[0]
        self.manager._bind_shared_plans(list(enumerate(impls)))
        for req_id, tokens in (("a", 2049), ("real", 2306), ("b", 2564)):
            self.receive(tokens, req_id=req_id)
            self.hot.reserve_receive(req_id)
            self.requests[req_id].num_computed_tokens = tokens - 1
        self.hot.first_token_padding = {"a": 3, "b": 1}
        scheduled = {"a": 4, "real": 4, "b": 2}
        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare(tuple(scheduled), scheduled, decode=False, padded_requests=3)
        meta = NS(num_prefills=0, cum_query_lens=torch.tensor([4, 8, 10]))
        tokens = torch.tensor([2048, -1, -1, -1, 2304, 2305, 2306, 2307, 2562, -1], dtype=torch.int32)
        topk = tokens[:, None].repeat(1, 2048)
        for layer in range(4):
            mapped = self.hot.run(layer, topk if layer == 0 else topk.unsqueeze(1), meta)
            self.assertTrue(torch.all(mapped[tokens == -1] == -1))
            self.assertTrue(torch.all(mapped[tokens >= 0] >= 0))
        lidu.assert_called_once()
        self.assertEqual(lidu.call_args.args[0][:, 0, 0].tolist(), [2048] * 4 + [2304, 2305, 2306, 2307, 2562, 2563])
        torch.testing.assert_close(topk[:, 0], tokens)
        self.assertEqual(self.runtime.reads, [])

    def test_graph_replay_separates_placeholders_decode_and_batch_padding(self):
        layers = ("l0", "l1", "l2", "l3")

        def select(*args):
            args[13].fill_(1)
            args[14].zero_()

        lidu = Mock(spec_set=[], side_effect=select)
        self.bind_pool(
            backend.create_decode_cache(
                layers,
                3,
                128,
                8192,
                "cpu",
                native=lidu,
                hbm_groups=(layers,),
                first_token_sparse_get=True,
                optimize_decode_replay=True,
                optimize_replay_graph=True,
            ),
            serialized=True,
        )
        impls = [NS(kvaf_hot=(self.hot, i), skip_topk=i > 0) for i in range(4)]
        for impl in impls:
            impl.kvaf_index_owner = impls[0]
        indexed = list(enumerate(impls))
        self.manager._bind_shared_plans(indexed)
        self.hot.bind_second_layer_prefetch(indexed, enabled=True)
        self.assertEqual(self.hot.prefetch_targets, {0: 1, 1: 2, 2: 3})
        self.receive(4099)
        self.hot.reserve_receive("r")
        self.receive(2304, req_id="s")
        self.requests["r"].num_computed_tokens = 4098
        scheduled = {"r": 4, "s": 4}
        self.writer.prepare_requests(self.requests, scheduled)
        self.assertFalse(self.hot.can_graph_decode("r"))
        self.hot.first_token_padding = {"r": 3}
        self.writer.protect_receive("r")
        self.assertFalse(self.hot.can_graph_decode("r"))
        self.writer.complete_receive("r")
        with patch.dict(self.hot.replay_ends, r=4200):
            self.assertFalse(self.hot.can_graph_decode("r"))
        self.assertTrue(all(self.hot.can_graph_decode(req_id) for req_id in scheduled))
        self.manager.prepare(tuple(scheduled), scheduled, decode=True, padded_requests=3)
        meta = NS(num_prefills=0, cum_query_lens=torch.tensor([4, 8, 12]))
        tokens = torch.tensor([4098, -1, -1, -1, 2304, 2305, 2306, 2307, -1, -1, -1, -1], dtype=torch.int32)
        topk = tokens[:, None].repeat(1, 2048)
        for layer in range(4):
            mapped = self.hot.run(layer, topk, meta)
            self.assertTrue(torch.all(mapped[1:4] == -1))
            self.assertTrue(torch.all(mapped[4:8] >= 0))
            self.assertTrue(torch.all(mapped[8:] == layer))
        lidu.assert_called_once()
        self.assertEqual(lidu.call_args.args[0][:4, 0, 0].tolist(), [4098] * 4)
        torch.testing.assert_close(topk[:, 0], tokens)
        with patch.object(self.manager, "submit_feedback") as feedback:
            self.manager.after_forward()
        self.assertTrue(torch.all(feedback.call_args.args[0][0, 1:4] == -1))
        self.assertFalse(self.hot._replay_mask.any())

    def test_sparse_first_token_in_a_decode_batch_reads_only_topk_misses(self):
        for tokens, width in ((4096, 1), (4099, 1), (4096, 4), (4099, 4)):
            with self.subTest(tokens=tokens, width=width):
                layers = tuple(f"l{i}" for i in range(width))
                layer = width - 1
                self.bind_pool(
                    backend.create_decode_cache(
                        layers,
                        2,
                        128,
                        8192,
                        "cpu",
                        native=lambda *a: a[14].zero_(),
                        first_token_sparse_get=True,
                        hbm_groups=(layers,) if width > 1 else None,
                    ),
                    serialized=True,
                )
                self.receive(tokens)
                self.hot.reserve_receive("r")
                self.receive(2304, req_id="s")
                self.requests["r"].num_computed_tokens = tokens - 1
                scheduled = {"r": 4, "s": 1}
                self.hot.first_token_padding = {"r": 3}
                self.writer.prepare_requests(self.requests, scheduled)
                self.runtime.reads.clear()
                self.manager.prepare(tuple(scheduled), scheduled, decode=False, padded_requests=2)
                self.assertEqual(self.runtime.reads, [127] * width if tokens % 128 == 0 else [])
                self.assertEqual(self.hot.sparse_replay_pages, {"r": (tokens - 1) // 128})
                self.assertTrue(self.hot.only_decode)

                owner = self.hot.owners["r"]
                last_slot = self.hot.tail_start + (tokens - 1) % self.hot.tail_tokens
                rows = self.hot.hbm.layer_rows[layer]
                rows[owner * self.hot.slot_capacity + last_slot].fill_(121)
                selected = (37, 51)
                topk = torch.arange(2048, dtype=torch.int32).repeat(5, 1, 1)
                topk[0, 0, :2] = torch.tensor([selected[0], tokens - 1])
                topk[1:4, 0, 0] = 100
                topk[4, 0, 0] = selected[1]

                lookups = tuple(zip(scheduled, selected, strict=True))

                def lidu(*args, lookups=lookups, topk=topk):
                    torch.testing.assert_close(args[0][0], topk[0])
                    torch.testing.assert_close(args[0][4], topk[4])
                    self.assertTrue(torch.all(args[0][1:4] >= 0))
                    self.assertTrue(torch.all(args[0][1:4] < args[7][0]))
                    padding_slots = args[3][args[2][0], args[0][1:4].long()]
                    self.assertTrue(torch.all(padding_slots >= self.hot.tail_start))
                    args[13][1:4].copy_(padding_slots)
                    args[14].copy_(torch.tensor([1, 1, 2], dtype=torch.int32))
                    group, count, _, qcap = args[20:24]
                    for i, (req_id, token) in enumerate(lookups):
                        request_owner = self.hot.owners[req_id]
                        args[3][request_owner, token] = 7
                        args[15][i] = (request_owner * count + group) * qcap + token // 128
                        args[16][i] = token % 128 * 656
                        args[17][i] = request_owner * self.hot.slot_capacity + 7

                self.hot.prepare_op = lidu
                query = torch.zeros((5, 1, 1))
                ends = torch.tensor([4, 5], dtype=torch.int32)
                metadata = NS(num_prefills=1, cum_query_lens=ends, seq_lens=torch.tensor([tokens + 3, 2305]))
                sfa = Mock(return_value=query)
                operator = NS(DeviceOperator=NS(execute_sparse_flash_attention_process=sfa))
                self.runtime.reads.clear()
                with patch.dict(sys.modules, {"vllm_ascend.device.device_op": operator}):
                    self.hot.attention(NS(), layer, query, query, topk, metadata, ends)
                self.assertEqual(self.runtime.reads, [2])
                mapped = sfa.call_args.args[4]
                self.assertEqual(mapped[0, 0, :2].tolist(), [7 * width + layer, last_slot * width + layer])
                self.assertTrue(torch.all(mapped[1:4] == -1))
                self.assertTrue(torch.all(self.hot.destinations[layer, 1:4] == -1))
                self.assertEqual(topk[1:4, 0, 0].tolist(), [100, 100, 100])
                self.assertEqual(rows[owner * self.hot.slot_capacity + 7, 0], self.values(torch.tensor(37), layer))
                self.assertEqual(rows[owner * self.hot.slot_capacity + last_slot, 0], 121)

                self.hot.after_forward(self.requests, scheduled)
                self.requests["r"].num_computed_tokens = tokens
                self.writer.prepare_requests(self.requests, {"r": 1})
                self.manager.prepare(("r",), {"r": 1}, decode=True, padded_requests=1)
                self.assertFalse(self.hot.sparse_replay_pages)
                self.assertEqual(self.hot._replay_query_count, 0)
                self.assertEqual(self.hot.published_pages["r", layer], tokens // 128)
                forward_map = self.pool.views[layers[layer]].token_to_slot[owner]
                self.assertEqual(forward_map[tokens - 1], last_slot if tokens % 128 else -1)
                self.writer.release_requests(("r", "s"))

    def test_received_tail_continues_mtp_writes_and_publishes_only_stable_full_block(self):
        self.receive(300)
        for start in range(300, 520, 4):
            self.requests["r"].num_computed_tokens = start
            self.writer.prepare_requests(self.requests, {"r": 4})
            self.prepare()
            for i, cache in enumerate(self.hot.hot):
                slots = self.hot.write_slots_for(i, 0)[:4]
                cache.view(-1, 656)[slots] = self.values(torch.arange(start, start + 4), i)[:, None]
            self.hot.after_forward(self.requests, {"r": 4})
        for i, state in enumerate(self.writer.requests["r"]):
            self.assertEqual(len(state.keys), 3)
            result = torch.cat([self.runtime.pages[key] for key in state.keys]).view(-1, 656)
            torch.testing.assert_close(result[:, 0].view(torch.int8), self.values(torch.arange(384), i))

    def test_release_drops_backend_receive_references_and_reclaims_same_key_pool(self):
        self.receive(300)
        self.prepare()
        self.writer.release_requests(("r",))
        self.assertFalse(self.hot._received_tails)
        self.assertFalse(self.hot._abc_states)
        self.assertFalse(self.runtime.pages)
        self.assertFalse(self.writer.slots[(656, 128)].references)

    def test_four_layer_group_cannot_bind_to_pd_backend(self):
        self.writer.groups[0] = replace(
            self.writer.groups[0], layout=replace(self.writer.groups[0].layout, layer_names=("l0", "l1"))
        )
        with self.assertRaisesRegex(ValueError, "one distinct Target layer"):
            self.hot.bind(self.manager)


if __name__ == "__main__":
    unittest.main()
