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

    def test_compact_lidu_input_preserves_physical_owner(self):
        for layer, impl in enumerate(self.impls):
            impl.kvaf_index_owner = self.impls[layer // 2 * 2]
            impl.skip_topk = bool(layer % 2)
        self.manager._bind_shared_plans(enumerate(self.impls))
        row = self.manager.owners["a", 2]
        row.lru.hot_snapshot = (np.arange(2048, dtype=np.int32) + 7, np.array([-2], dtype=np.int32))
        self.manager.prepare(("a",), {"a": 4}, decode=True, padded_requests=2)
        host = self.hot.transfer_host[(self.hot.turn - 1) % 2]
        self.assertEqual(host["victims_batch"].shape[0], 2)
        self.assertEqual(host["bitmap_batch"].shape[0], 2)
        with patch.object(self.hot, "prepare_op", wraps=self.hot.prepare_op) as prepare:
            self.attention(2)
        self.assertEqual(prepare.call_args.args[8][0, 0], 7)
        self.assertEqual(prepare.call_args.args[9][0, 0], -2)
        self.assertEqual(prepare.call_args.args[20], 2)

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
