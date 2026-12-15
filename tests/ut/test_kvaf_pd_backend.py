# SPDX-License-Identifier: Apache-2.0
"""PD singleton DDR layout and native Get/tail continuation on CPU tensors."""

import importlib
import sys
import unittest
from contextlib import nullcontext
from dataclasses import replace
from threading import Event
from types import ModuleType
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

    def bind_pool(self, pool, *, serialized=False):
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
            {(656, 128): 256},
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
        self.requests[req_id] = NS(
            num_computed_tokens=tokens, num_prompt_tokens=tokens, block_ids=(list(range(max(64, tokens // 128 + 2))),)
        )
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

    def run_replay_attention(self, tokens):
        module = ModuleType("vllm_ascend.device.device_op")
        module.DeviceOperator = NS(execute_sparse_flash_attention_process=lambda impl, q, *a, **kw: q)
        q = torch.zeros(1, 1, 2)
        indices = torch.zeros(1, 1, 2048, dtype=torch.int32)
        ends = torch.tensor([1], dtype=torch.int32)
        metadata = NS(seq_lens=torch.tensor([tokens], dtype=torch.int32), num_prefills=1, cum_query_lens=ends)
        with patch.dict(sys.modules, {module.__name__: module}):
            for layer in range(len(self.hot.hot)):
                self.hot.attention(None, layer, q, q, indices, metadata, ends)

    def test_pd_replay_warms_from_one_history_get_without_draining_decode_put(self):
        self.receive(256, req_id="older")
        for tokens in (4096, 4097):
            with self.subTest(tokens=tokens):
                self.hot.reserve_receive("r")
                self.receive(tokens)
                self.requests["r"].num_computed_tokens = tokens - 1
                self.writer.prepare_requests(self.requests, {"r": 1})
                self.runtime.reads.clear()
                self.manager.prepare(("r",), {"r": 1}, decode=False)
                prefix = (tokens - 1) % 128
                self.assertEqual(self.runtime.reads, [127, 127] if prefix else [])
                self.runtime.reads.clear()
                for i, cache in enumerate(self.hot.hot):
                    cache.view(-1, 656)[self.hot.write_slots[0]].fill_(self.values(torch.tensor(tokens - 1), i))
                self.run_replay_attention(tokens)
                self.assertEqual(self.runtime.reads, [tokens - 1 - prefix] * 2)
                future = Mock()
                future.done.return_value = False
                future.result.side_effect = AssertionError("empty Put waited for another request")
                with patch.object(self.writer, "pending_put", (future, {"older": 256})):
                    self.hot.after_forward(self.requests, {"r": 1})
                    future.result.assert_not_called()
                base = self.hot.owners["r"] * self.hot.slot_capacity
                for i, cache in enumerate(self.hot.hot):
                    data = cache.view(-1, 656)[base : base + 4096, 0]
                    torch.testing.assert_close(data, self.values(torch.arange(4096), i))
                self.writer.release_requests(("r",))

    def test_layered_hot_replay_uses_shared_registration_and_keeps_abc_private(self):
        capacities = (8448, 8192)
        pool = backend.create_decode_cache(
            ("l0", "l1"),
            1,
            128,
            9216,
            "cpu",
            native=lambda *a: a[14].zero_(),
            hot_tokens=capacities,
            resident_threshold=512,
        )
        pages = pool.policy.slot_capacity // 128
        self.assertEqual(pages, 65 + pool.policy.tail_tokens // 128)
        pool.policy.allocate_target_pool(pages)
        self.bind_pool(pool)
        self.hot.hbm_bindings["r"] = (False, tuple(range(1, pages + 1)))
        self.hot.reserve_receive("r")
        tokens = max(capacities)
        self.receive(tokens)
        self.requests["r"].num_computed_tokens = tokens - 1
        self.writer.prepare_requests(self.requests, {"r": 1})
        self.manager.prepare(("r",), {"r": 1}, decode=False)
        for layer, cache in enumerate(self.hot.hot):
            rows = cache.view(-1, 656)
            stage = self.hot.plans["r"].stage
            expected = self.values(torch.arange(tokens - 128, tokens), layer)
            torch.testing.assert_close(rows[stage : stage + 127, 0], expected[:-1])
            rows[stage + 127].fill_(expected[-1])
        self.run_replay_attention(tokens)
        self.hot.after_forward(self.requests, {"r": 1})
        self.requests["r"].num_computed_tokens = tokens
        self.writer.prepare_requests(self.requests, {"r": 4})
        self.prepare()
        for layer, capacity in enumerate(capacities):
            table = self.hot._pages_for(layer)[0, : capacity // 128].long()
            rows = self.hot.attention_caches[layer].view(-1, 128, 656)
            actual = rows[table, :, 0].reshape(-1)
            torch.testing.assert_close(actual, self.values(torch.arange(tokens - capacity, tokens), layer))
            self.assertEqual(int(self.hot.layer_budgets[layer][0]), capacity + self.hot.tail_tokens)

    def test_layered_hot_requires_one_capacity_per_pd_layer(self):
        with self.assertRaisesRegex(ValueError, "one entry per Target layer"):
            backend.create_decode_cache(
                ("l0", "l1"), 1, 128, 8192, "cpu", native=lambda *a: None, hot_tokens=(8192,), resident_threshold=512
            )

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
        batch, block_size, queries = 8, 128, 4
        pool = backend.create_decode_cache(
            ("l0",), batch, block_size, 8192, "cpu", native=lambda *a: a[14].zero_(), resident_threshold=128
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
        source = self.hot.hbm.layer_rows[0]
        self.assertLessEqual(stages[-1] + 2 * block_size, source.shape[0])
        prefix = block_size - 1
        expected_tail = self.values(torch.arange(prompt_tokens - block_size, prompt_tokens - 1), 0)
        for stage in stages:
            torch.testing.assert_close(source[stage : stage + prefix, 0], expected_tail)
        write_slots = self.hot.write_slots_for(0, 0)[: batch * queries].view(batch, queries)
        torch.testing.assert_close(write_slots, torch.tensor(stages)[:, None] + prefix + torch.arange(queries))

    def test_prefill_staging_rejects_a_short_layer_view_at_bind(self):
        self.hot.hbm.layer_rows[-1] = self.hot.hbm.layer_rows[-1][:-128]
        with self.assertRaisesRegex(RuntimeError, "prefill staging layout mismatch.*layer=1"):
            self.hot.bind(self.manager)

    def test_native_last_prompt_replay_then_mtp_keeps_received_and_new_bytes(self):
        for tokens, queries in ((n, q) for n in (19, 127, 128, 129, 256, 300) for q in (1, 4)):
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
                    stage = cache.view(-1, 656)[plan.stage : plan.stage + prefix]
                    expected = self.values(torch.arange(tokens - 1 - prefix, tokens - 1), i)
                    torch.testing.assert_close(stage[:, 0], expected)
                    slots = self.hot.write_slots_for(i, 0)[:queries]
                    cache.view(-1, 656)[slots] = self.values(torch.arange(tokens - 1, tokens - 1 + queries), i)[:, None]
                self.hot.after_forward(self.requests, {"r": queries})
                self.requests["r"].num_computed_tokens = tokens - 1 + queries
                self.writer.prepare_requests(self.requests, {"r": 4})
                self.prepare()
                for i, cache in enumerate(self.hot.hot):
                    committed = len(self.writer.requests["r"][i].keys) * 128
                    positions = torch.arange(committed, tokens - 1 + queries)
                    slots = owner * self.hot.slot_capacity + self.hot.history_capacity + positions % 384
                    torch.testing.assert_close(cache.view(-1, 656)[slots, 0], self.values(positions, i))
                self.writer.release_requests(("r",))

    def test_get_uses_per_layer_directory_and_656_byte_offsets(self):
        self.receive(2300)
        self.prepare()
        owner = self.hot.owners["r"]
        token, slot = 37, 7

        def native_get(*args):
            layer, count, _, qcap = args[20:24]
            self.assertEqual(count, 2)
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
        for i in range(2):
            mapped = self.hot.run(i, topk, metadata)
            self.assertTrue(torch.all(mapped[:, :, :-1] == slot))
            self.assertTrue(torch.all(mapped[:, :, -1] == -1))
            row = self.hot.hot[i].view(-1, 656)[owner * self.hot.slot_capacity + slot]
            self.assertTrue(torch.all(row == self.values(torch.tensor(token), i)))
        self.assertEqual(self.runtime.reads, [1, 1])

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
