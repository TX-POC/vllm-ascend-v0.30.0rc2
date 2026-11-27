# SPDX-License-Identifier: Apache-2.0
"""Layerwise prefetch dependencies and shared LIDU plans with byte-backed KV."""

import sys
import unittest
from contextlib import contextmanager
from dataclasses import replace
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch
from kvip.cache.abc import update_abc

from . import test_adapter as helpers
from . import test_prefill as fixture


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

    def test_disabled_keeps_serial_get_order(self):
        self.bind(enabled=False)
        for layer in range(4):
            self.attention(layer)
        self.assertEqual([entry for entry in self.log if entry[0] == "get"], [("get", i, "compute") for i in range(4)])

    def test_selection_without_decode_reuse_does_not_prefetch(self):
        for layer in range(4):
            self.attention(layer, prefetch_allowed=False)
        self.assertEqual([entry for entry in self.log if entry[0] == "get"], [("get", i, "compute") for i in range(4)])

    def test_consumer_without_logical_reuse_recomputes_its_mapping(self):
        self.attention(0)
        self.token = 1023
        self.attention(1, prefetch_allowed=False)
        self.assertIn(("get", 1, "compute"), self.log)
        self.assertIsNone(self.hot.pending_prefetch)

    def test_fresh_indices_on_consecutive_forwards(self):
        for token in (1234, 1535, 1023):
            self.token = token
            for layer in range(4):
                self.attention(layer)
        for layer in (1, 2, 3):
            self.assertEqual(sum(entry == ("get", layer, "prefetch") for entry in self.log), 3)

    def test_two_dimensional_owner_and_three_dimensional_follower(self):
        topk = torch.full((4, 2048), self.token, dtype=torch.int32)
        self.attention(0, topk)
        for layer in (1, 2, 3):
            self.attention(layer)
        self.assertEqual(
            [entry for entry in self.log if entry[0] == "get"],
            [
                ("get", 0, "compute"),
                ("get", 1, "prefetch"),
                ("get", 2, "prefetch"),
                ("get", 3, "prefetch"),
            ],
        )

    def test_prepare_discards_an_abandoned_prefetch_before_next_round(self):
        self.attention(0)
        ready = self.hot.pending_prefetch[-1]
        self.chunk(4100, 4)
        self.assertIn(("wait", "compute", ready), self.log)
        self.assertIsNone(self.hot.pending_prefetch)
        self.token = 1023
        self.attention(0)
        self.attention(1)

    def test_all_adjacent_members_are_bound_without_crossing_group_boundary(self):
        self.hot.group_sizes = (1,) * 9
        self.impls = [NS(kvaf_hot=(self.hot, i)) for i in range(9)]
        for i, impl in enumerate(self.impls):
            impl.kvaf_index_owner = self.impls[i // 4 * 4]
        self.bind()
        self.assertEqual(self.hot.prefetch_targets, {0: 1, 1: 2, 2: 3, 4: 5, 5: 6, 6: 7})

    def test_glm_prefix_and_partial_tail_keep_original_logical_groups(self):
        self.hot.group_sizes = (1,) * 8
        self.impls = [NS(kvaf_hot=(self.hot, i)) for i in range(8)]
        for start, stop in ((0, 1), (1, 2), (2, 6), (6, 8)):
            for impl in self.impls[start:stop]:
                impl.kvaf_index_owner = self.impls[start]
        self.bind()
        self.assertEqual(self.hot.prefetch_targets, {2: 3, 3: 4, 4: 5, 6: 7})

    def test_packed_group_and_group_without_follower_do_not_prefetch(self):
        for impl in self.impls:
            impl.kvaf_hot = (self.hot, 0)
        self.hot.group_sizes = (4,)
        self.bind()
        self.assertEqual(self.hot.prefetch_targets, {})
        self.impls = self.impls[:1]
        self.bind()
        self.assertEqual(self.hot.prefetch_targets, {})

    def test_shape_mismatch_joins_then_uses_original_path(self):
        self.attention(0)
        ready = self.hot.pending_prefetch[-1]
        topk = torch.full((2, 1, 2048), self.token, dtype=torch.int32)
        meta = NS(num_prefills=0, cum_query_lens=torch.tensor([2]))
        self.hot.run(1, topk, meta)
        self.assertLess(self.log.index(("wait", "compute", ready)), self.log.index(("get", 1, "compute")))
        self.assertIsNone(self.hot.pending_prefetch)

    def test_other_get_also_joins_shared_transport_and_scratch(self):
        self.attention(0)
        ready = self.hot.pending_prefetch[-1]
        self.attention(3)
        self.assertLess(self.log.index(("wait", "compute", ready)), self.log.index(("plan", 3, "compute")))

    def test_prefill_is_not_prefetched(self):
        self.hot._prefetch_next_layer(0, None, NS(num_prefills=1))
        self.assertEqual(self.log, [])

    def test_release_drains_before_reusing_request_slots(self):
        self.attention(0)
        ready = self.hot.pending_prefetch[-1]
        self.writer.release_requests(("a",))
        self.assertIn(("synchronize", ready), self.log)
        self.assertIsNone(self.hot.pending_prefetch)

    def test_shutdown_drains_an_unconsumed_get(self):
        self.attention(0)
        ready = self.hot.pending_prefetch[-1]
        self.manager.close()
        self.assertIn(("synchronize", ready), self.log)
        self.assertIsNone(self.hot.pending_prefetch)

    def test_prefetch_get_error_is_not_silently_ignored(self):
        original = self.runtime.batch_get

        for target in (1, 2, 3):
            with self.subTest(target=target):
                self.log.clear()

                def fail(*args, target=target, **kwargs):
                    if self.npu.current.name == "prefetch" and args[-1] is self.hot.bytes_outputs[target]:
                        raise RuntimeError("next-layer Get failed")
                    return original(*args, **kwargs)

                self.runtime.batch_get = fail
                with self.assertRaisesRegex(RuntimeError, "next-layer Get failed"):
                    for source in range(target):
                        self.attention(source)
                self.assertNotIn(("sfa", target - 1, "compute"), self.log)
                self.assertIn(("synchronize_stream", "prefetch"), self.log)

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

    def test_completion_event_failure_also_drains_submitted_get(self):
        ready = self.hot.prefetch_events[0][1]
        with (
            patch.object(ready, "record", side_effect=RuntimeError("record failed")),
            self.assertRaisesRegex(RuntimeError, "record failed"),
        ):
            self.attention(0)
        self.assertIn(("get", 1, "prefetch"), self.log)
        self.assertIn(("synchronize_stream", "prefetch"), self.log)
        self.assertIsNone(self.hot.pending_prefetch)

    def test_config_rejects_non_boolean_switch(self):
        for value in (0, 1, "false", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "decode_prefetch_second_layer"):
                helpers.KVAFConfig.from_dict({"decode_prefetch_second_layer": value})
        self.assertFalse(
            helpers.KVAFConfig.from_dict({"decode_prefetch_second_layer": False}).decode_prefetch_second_layer
        )
        self.assertFalse(helpers.KVAFConfig().decode_prefetch_second_layer)


class TestSharedLiduPlan(unittest.TestCase):
    setUp = TestLayerwisePrefetch.setUp
    chunk = TestLayerwisePrefetch.chunk
    bind = TestLayerwisePrefetch.bind
    attention = TestLayerwisePrefetch.attention

    def native(self, *args):
        TestLayerwisePrefetch.native(self, *args)
        args[14][0] = 1  # Per-request count, in addition to the total.

    def share(self, *, enabled=True):
        for index, impl in enumerate(self.impls):
            impl.skip_topk = index != 0
        self.manager._bind_shared_plans(enumerate(self.impls))
        self.bind(enabled)
        self.chunk(4100, 4)
        self.log.clear()

    def forward(self):
        for layer in range(4):
            self.attention(layer)

    def request_chunk(self, name, start, count, prompt):
        self.requests[name] = NS(num_computed_tokens=start, num_prompt_tokens=prompt, block_ids=(list(range(64)),))
        scheduled = {name: count}
        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare((name,), scheduled)
        plan = self.hot.plans[name]
        for layer, cache in enumerate(self.hot.hot):
            values = torch.arange(plan.start, plan.end) + layer * 29 + (53 if name == "b" else 0)
            values = values.remainder(127).to(torch.int8)
            cache.view(-1, 656)[self.hot.write_slots_for(layer, 0)[plan.begin : plan.stop]] = values[:, None]
        self.hot.after_forward(self.requests, scheduled)

    def test_one_plan_four_distinct_layer_payloads(self):
        for enabled in (False, True):
            with self.subTest(prefetch=enabled):
                self.share(enabled=enabled)
                self.forward()
                self.assertEqual([entry[1] for entry in self.log if entry[0] == "plan"], [0])
                self.assertEqual([entry[1] for entry in self.log if entry[0] == "get"], [0, 1, 2, 3])
                self.assertEqual([entry[1] for entry in self.log if entry[0] == "sfa"], [0, 1, 2, 3])
                self.assertIsNone(self.hot.pending_prefetch)
                for layer in range(4):
                    self.assertEqual(self.hot.mapped[layer].data_ptr(), self.hot.mapped[0].data_ptr())
                    self.assertEqual(
                        int(self.hot.hot[layer].view(-1, 656)[self.hot.owners["a"] * 8576 + 7, 0]),
                        (self.token + layer * 29) % 127,
                    )

    def test_followers_do_not_run_lidu_or_add_gather(self):
        self.share()
        self.attention(0)
        with (
            patch.object(self.hot, "prepare_op", side_effect=AssertionError("follower ran LIDU")),
            patch.object(torch, "gather", side_effect=AssertionError("follower ran Gather")),
            patch.object(torch, "add", side_effect=AssertionError("follower ran Add")),
        ):
            for layer in (1, 2, 3):
                self.attention(layer)

    def test_views_cover_multiple_requests_last_page_without_copy(self):
        self.share()
        addresses = self.hot.addresses.view(-1)
        valid = self.hot.valid.view(-1)
        addresses.copy_(torch.arange(addresses.numel()))
        valid.fill_(1)
        for layer in range(4):
            shift = layer * self.hot.qcap
            view = self.hot.get_addresses[layer]
            self.assertTrue(view.is_contiguous())
            self.assertEqual(view.data_ptr(), addresses.data_ptr() + shift * addresses.element_size())
            self.assertEqual(self.hot.get_valid[layer].data_ptr(), valid.data_ptr() + shift)
            for row in range(self.pool.max_requests):
                for page in (0, self.hot.qcap - 1):
                    owner_index = row * self.hot.group_count * self.hot.qcap + page
                    self.assertEqual(int(view[owner_index]), owner_index + shift)

    def test_owner_is_recomputed_every_forward_and_prepare_clears_plan(self):
        self.share()
        pointers = tuple(view.data_ptr() for view in self.hot.get_addresses)
        for turn, token in enumerate((1234, 1535, 1023)):
            self.chunk(4104 + turn * 4, 4)
            self.assertIsNone(self.hot.shared_plan)
            self.token = token
            self.log.clear()
            self.forward()
            self.assertEqual([entry[1] for entry in self.log if entry[0] == "plan"], [0])
            self.assertEqual(tuple(view.data_ptr() for view in self.hot.get_addresses), pointers)
        self.hot.release("a")
        self.assertIsNone(self.hot.shared_plan)

    def test_shared_lru_feedback_commits_once_and_counts_all_layers(self):
        self.share()
        self.forward()
        row = self.manager.groups[0].rows[0]
        self.assertTrue(all(group.rows[0].lru is row.lru for group in self.manager.groups))
        self.assertTrue(all(group.device is self.manager.groups[0].device for group in self.manager.groups))
        self.assertEqual(self.manager.feedback_layers, (0,))
        original = self.manager.submit_feedback

        def submit(destinations, *, generation, miss_counts):
            original(destinations.numpy(), generation=generation, miss_counts=miss_counts.numpy())

        with (
            patch.object(row.lru, "commit", wraps=row.lru.commit) as commit,
            patch.object(self.manager, "submit_feedback", side_effect=submit),
        ):
            self.hot.finish(self.manager)
            self.manager.wait_pending()
            self.assertEqual(commit.call_count, 1)
        self.assertEqual(self.manager.miss_stats.misses.tolist(), [1] * 4)
        self.assertEqual(self.manager.miss_stats.references.tolist(), [1] * 4)

    def test_abc_updates_shared_map_once(self):
        self.share()
        with patch("kvip.cache.abc.update_abc", wraps=update_abc) as update:
            self.chunk(4104, 4)
        self.assertEqual(update.call_args.args[2].shape[0], 1)

    def test_short_history_seeds_each_layer_but_updates_one_map(self):
        self.share()
        self.request_chunk("b", 0, 256, 260)
        self.request_chunk("b", 256, 4, 260)
        with patch.object(self.hot, "_seed", wraps=self.hot._seed) as seed:
            self.request_chunk("b", 260, 4, 260)
        dense_calls = [call.args[0] for call in seed.call_args_list if call.args[-1] is False]
        self.assertEqual(dense_calls, [0, 1, 2, 3])
        owner = self.hot.owners["b"]
        for layer, cache in enumerate(self.hot.hot):
            data = cache.view(-1, 656)[owner * 8576 : owner * 8576 + 256, 0]
            expected = (torch.arange(256) + layer * 29 + 53).remainder(127).to(data.dtype)
            torch.testing.assert_close(data, expected)

    def test_inconsistent_group_progress_is_rejected(self):
        self.share()
        self.writer.requests["a"][1].addresses.pop()
        with self.assertRaisesRegex(RuntimeError, "inconsistent request progress"):
            self.manager.prepare(("a",), {"a": 4})

    def test_native_group_mixed_batch_preserves_shared_history_and_prefill(self):
        self.share()
        self.request_chunk("b", 0, 128, 260)
        self.requests["b"].num_computed_tokens = 128
        scheduled = {"a": 4, "b": 132}
        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare(("a", "b"), scheduled)
        self.assertFalse(self.hot.only_decode)
        plan = self.hot.plans["b"]
        for layer, cache in enumerate(self.hot.hot):
            values = (torch.arange(128, 260) + layer * 29 + 53).remainder(127).to(torch.int8)
            cache.view(-1, 656)[self.hot.write_slots[plan.begin : plan.stop]] = values[:, None]
        original_get = self.runtime.batch_get

        def get(*args, **kwargs):
            if any(args[-1] is output for output in self.hot.bytes_outputs):
                return original_get(*args, **kwargs)
            return fixture.Runtime.batch_get(self.runtime, *args, **kwargs)

        self.runtime.batch_get = get
        self.log.clear()
        topk = torch.full((136, 1, 2048), self.token, dtype=torch.int32)
        q = torch.zeros(136, 1, 1)
        meta = NS(num_prefills=1, seq_lens=torch.tensor([4104, 260]))
        module = ModuleType("vllm_ascend.device.device_op")
        observed = []

        def sfa(impl, query, rope, caches, mapped, *args, **kwargs):
            layer = impl.kvaf_hot[1]
            if query.shape[0] == 4:
                slot = self.hot.owners["a"] * self.hot.slot_capacity + int(mapped[0, 0, 0])
                actual = caches[0].view(-1, 656)[slot, 0]
                self.assertEqual(int(actual), (self.token + layer * 29) % 127)
            else:
                actual = caches[0].view(-1, 656)[:260, 0]
                expected = (torch.arange(260) + layer * 29 + 53).remainder(127)
                self.assertEqual(actual.tolist(), expected.tolist())
            observed.append((layer, query.shape[0]))
            return query

        module.DeviceOperator = NS(execute_sparse_flash_attention_process=sfa)
        with patch.dict(sys.modules, {module.__name__: module}):
            for layer in range(4):
                self.hot.attention(self.impls[layer], layer, q, q, topk, meta, None)
        self.assertEqual(observed, [(layer, size) for layer in range(4) for size in (4, 132)])
        self.assertEqual([entry[1] for entry in self.log if entry[0] == "plan"], [0])
        self.assertEqual([entry[1] for entry in self.log if entry[0] == "get"], [0, 1, 2, 3])

    def test_unsupported_forced_sharing_keeps_independent_maps(self):
        for impl in self.impls:
            impl.skip_topk = False
        self.manager._bind_shared_plans(enumerate(self.impls))
        self.assertEqual(self.hot.plan_owners, (0, 1, 2, 3))
        self.assertEqual(self.manager.feedback_layers, (0, 1, 2, 3))

    def test_mtp_queries_two_requests_misses_then_hits(self):
        self.share()
        for start in range(0, 4096, 512):
            self.request_chunk("b", start, 512, 4096)
        self.request_chunk("b", 4096, 4, 4096)
        scheduled = {"a": 4, "b": 4}
        self.writer.prepare_requests(self.requests, scheduled)
        # Each request needs 4096 unique misses across four MTP queries.
        # This exceeds one TopK row and catches accidental 2048-item truncation.
        rows = torch.arange(4096, dtype=torch.int32).view(2, 1, 2048)
        topk = rows.repeat(4, 1, 1)
        ends = torch.tensor([4, 8], dtype=torch.int32)
        meta = NS(num_prefills=0, cum_query_lens=ends, seq_lens=torch.tensor([4104, 4100]))
        q = torch.zeros(8, 1, 1)
        owner_rows = torch.tensor([self.hot.owners[name] for name in ("a",) * 4 + ("b",) * 4])

        def reference_plan(*args):
            # CPU reference: deduplicate all MTP queries of each request,
            # install identity slots, and emit the original LIDU ABI.
            layer = args[20]
            self.log.append(("plan", layer, self.npu.current.name))
            args[14].zero_()
            task, begin = 0, 0
            for row, end in enumerate(args[1].tolist()):
                owner = int(args[2][row])
                values = args[0][begin:end].reshape(-1).numpy()
                tokens = np.unique(values[values >= 0])
                for token in tokens.tolist():
                    if int(args[3][owner, token]) < 0:
                        args[3][owner, token] = token
                        args[4][owner, token] = token
                        args[15][task] = (owner * args[21] + layer) * args[23] + token // 128
                        args[16][task] = token % 128 * 656
                        args[17][task] = owner * self.hot.slot_capacity + token
                        args[14][row] += 1
                        task += 1
                args[13][begin:end].copy_(args[0][begin:end])
                begin = end
            args[14][-1] = task

        self.hot.prepare_op = reference_plan
        module = ModuleType("vllm_ascend.device.device_op")
        observed = []

        def sfa(impl, query, rope, caches, mapped, *args, **kwargs):
            layer = impl.kvaf_hot[1]
            slots = owner_rows * self.hot.slot_capacity * self.hot.hbm.widths[layer] + mapped.view(8, -1)[:, 0]
            values = caches[0].view(-1, 656)[slots.long(), 0]
            expected = topk[:, 0, 0] + layer * 29 + torch.tensor([0] * 4 + [53] * 4)
            self.assertEqual(values.tolist(), expected.remainder(127).tolist())
            observed.append(layer)
            return values.float().view_as(query)

        module.DeviceOperator = NS(execute_sparse_flash_attention_process=sfa)
        for expected_counts in ([4096, 4096, 8192], [0, 0, 0]):
            self.manager.prepare(("a", "b"), scheduled)
            self.log.clear()
            with patch.dict(sys.modules, {module.__name__: module}):
                for layer in range(4):
                    selected = topk[:, 0] if layer == 0 else topk
                    self.hot.attention(self.impls[layer], layer, q, q, selected, meta, ends, prefetch_allowed=True)
            self.assertEqual(self.hot.inputs["miss_counts"][0, :3].tolist(), expected_counts)
            self.assertEqual([entry[1] for entry in self.log if entry[0] == "plan"], [0])
            self.assertEqual([entry[1] for entry in self.log if entry[0] == "get"], [0, 1, 2, 3])
            self.assertIsNone(self.hot.pending_prefetch)
        self.assertEqual(observed, [0, 1, 2, 3] * 2)

    def test_follower_cannot_use_plan_from_another_forward_or_group(self):
        self.share(enabled=False)
        meta = NS(num_prefills=0, cum_query_lens=torch.tensor([4]))
        topk = torch.full((4, 1, 2048), self.token, dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "current owner's plan"):
            self.hot.run(1, topk, meta)
        self.hot.shared_plan = (3, 1, topk)
        with self.assertRaisesRegex(RuntimeError, "current owner's plan"):
            self.hot.run(1, topk, meta)


class TestSharedPlanTopology(unittest.TestCase):
    def make_policy(self, owners, *, packed=False):
        groups = []
        physical = []
        for index, owner in enumerate(owners):
            if not packed or index == owner:
                groups.append([])
            groups[-1].append(index)
            physical.append(len(groups) - 1)
        hot = fixture.Window.__new__(fixture.Window)
        hot.group_count = len(groups)
        hot.group_sizes = tuple(map(len, groups))
        hot.map_groups = list(range(len(groups)))
        hot.qcap = 3
        hot.addresses = torch.arange(3 * len(groups) * hot.qcap).view(3, len(groups), hot.qcap)
        hot.valid = torch.ones_like(hot.addresses, dtype=torch.uint8)
        impls = [NS(kvaf_hot=(hot, physical[i]), skip_topk=i != owner) for i, owner in enumerate(owners)]
        for index, owner in enumerate(owners):
            impls[index].kvaf_index_owner = impls[owner]
        hot.bind_shared_plans(enumerate(impls))
        return hot, impls

    def test_78_layer_native_groups_keep_physical_address_stride(self):
        owners = [0, 1] + [2 + (i - 2) // 4 * 4 for i in range(2, 78)]
        hot, _ = self.make_policy(owners)
        self.assertEqual(hot.group_count, 78)
        self.assertEqual(hot.plan_owners, tuple(owners))
        self.assertEqual(hot.plan_layers, (0, 1, *range(2, 78, 4)))
        self.assertEqual(hot.plan_weights, (1, 1, *([4] * 19)))
        index = (2 * 78 + 74) * hot.qcap + hot.qcap - 1
        self.assertEqual(int(hot.get_addresses[77][index]), hot.addresses.numel() - 1)
        packed, _ = self.make_policy(owners, packed=True)
        self.assertEqual(packed.group_count, 21)
        self.assertEqual(packed.plan_owners, tuple(range(21)))
        self.assertTrue(all(view.data_ptr() == packed.addresses.data_ptr() for view in packed.get_addresses))

    def test_prefix_partial_group_and_rebinding_preserve_original_map_rows(self):
        hot, impls = self.make_policy([0, 1, 2, 2, 2, 2, 6, 6])
        self.assertEqual(hot.plan_layers, (0, 1, 2, 6))
        self.assertEqual(hot.plan_weights, (1, 1, 4, 2))
        for impl in impls:
            impl.skip_topk = False
        hot.bind_shared_plans(enumerate(impls))
        self.assertEqual(hot.map_groups, list(range(8)))
        self.assertEqual(hot.plan_owners, tuple(range(8)))


if __name__ == "__main__":
    unittest.main()
