# SPDX-License-Identifier: Apache-2.0
"""Byte-level chunk, mixed-batch, and completed-prefix lifecycle regression."""

import importlib
import inspect
import sys
import unittest
from contextlib import contextmanager
from dataclasses import replace
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from . import test_adapter as helpers

package = helpers.PACKAGE.__name__
HBMLayout = importlib.import_module(f"{package}.hbm_layout").HBMLayout
Window = importlib.import_module(f"{package}.cache_policy").KVCachePolicy
Pool = importlib.import_module(f"{package}.state").DeviceCacheState
Writer = importlib.import_module(f"{package}.transfer").KVTransfer
Manager = importlib.import_module(f"{package}.cache_policy").CacheFeedbackManager
Archive = helpers.load_prefix_module().RequestSnapshotStore


@contextmanager
def record_npu_transfers():
    """Run the asynchronous copy path on CPU and record each source tensor."""
    sources = []
    empty, copy = torch.empty, torch.Tensor.copy_

    def track(dst, src, *, non_blocking):
        assert non_blocking and src.is_contiguous()
        sources.append(src)
        return copy(dst, src)

    with (
        patch.object(torch, "npu", create=True) as npu,
        patch.object(torch, "empty", lambda *args, pin_memory=False, **kw: empty(*args, **kw)),
        patch.object(torch.Tensor, "device", NS(type="npu")),
        patch.object(torch.Tensor, "record_stream"),
        patch.object(torch.Tensor, "copy_", track),
    ):
        npu.Event.side_effect = lambda: Mock(**{"query.return_value": True})
        yield sources


class TestLiduCapacity(unittest.TestCase):
    def test_1024k_history_and_resident_limit(self):
        layout = helpers.layout_module
        pool = NS(names=["layer"], max_requests=1, device="cpu", max_tokens=(1 << 20) + 20 * layout.BLOCK_SIZE)
        adapter = helpers.adapter_module.NativeCacheAdapter(pool, native=object())
        self.assertEqual(adapter.inputs["blocks"].shape[-1], pool.max_tokens // layout.BLOCK_SIZE)
        with self.assertRaisesRegex(ValueError, "resident slot budget"):
            Window(pool, 128, 1 << 20, native=object(), hot_tokens=layout.NATIVE_SLOT_CAPACITY, tail_tokens=1)
        pool.max_tokens += 1
        with self.assertRaisesRegex(ValueError, "map entries"):
            helpers.adapter_module.NativeCacheAdapter(pool, native=object())


class Runtime:
    def __init__(self):
        self.pages = {}
        self.get_counts = []

    def batch_put(self, keys, source, input_offsets, lengths):
        for key, offset, size in zip(keys, input_offsets, lengths):
            self.pages[key] = source.view(torch.uint8).reshape(-1)[offset : offset + size].clone()

    def prepare_access_table(self, keys):
        return keys

    def access_table_view(self, keys, device=None):
        values = dict(
            addresses=[(k + 1) * 128 * 656 for k in keys],
            valid=[1] * len(keys),
            lengths=[len(self.pages[k]) for k in keys],
        )
        return values

    def release_access_table(self, handle):
        pass

    def batch_get(self, *args, **kwargs):
        if len(args) == 6:
            table, indices, offsets, count, destinations, output = args
            addresses, valid = table["addresses"], table["valid"]
        else:
            addresses, valid, indices, offsets, count, destinations, output = args
        assert output.ndim >= 2 and output[0].numel() == 656
        self.get_counts.append(int(count[0]))
        flat = output.view(-1, 656)
        for i in range(int(count[0])):
            entry = int(indices[i])
            assert valid[entry]
            key = int(addresses[entry]) // (128 * 656) - 1
            offset = int(offsets[i])
            flat[int(destinations[i])].copy_(self.pages[key][offset : offset + 656])

    def batch_free(self, keys):
        for key in keys:
            del self.pages[key]


class TestWindow(unittest.TestCase):
    def test_hot_fallback_has_no_temporary_kv_region(self):
        self.assertEqual(self.hot.tail_start, self.hot.history_capacity)
        self.assertEqual(self.hot.slot_capacity, self.hot.history_capacity + self.hot.tail_tokens)

    def setUp(self):
        tail_tokens = getattr(self, "tail_tokens", 384)
        histories = getattr(self, "histories", (helpers.layout_module.HISTORY,))
        names = tuple(f"target{i}" if i else "target" for i in range(len(histories)))
        pool = Pool(
            names,
            3,
            16384,
            "cpu",
            slot_capacity=max(histories) + tail_tokens,
            compact_forward=True,
        )
        self.hot = Window(
            pool,
            512,
            pool.max_tokens,
            native=lambda *args: args[14].zero_(),
            hot_tokens=histories if len(names) > 1 else histories[0],
            resident_threshold=512 if len(names) > 1 else 0,
            tail_tokens=tail_tokens,
            put_interval_steps=getattr(self, "put_interval_steps", 1),
        )
        pool.policy = self.hot
        sources = dict(zip(names, self.hot.hot))
        layouts = []
        for name, source in sources.items():
            layout = helpers.layout(656, name)
            plane = replace(layout.planes[0], shape=tuple(source.shape))
            layouts.append(replace(layout, planes=(plane,)))
        self.runtime = Runtime()
        self.writer = Writer({(656, 128): self.runtime}, {(656, 128): 256}, tuple(layouts), sources)
        self.manager = Manager(self.writer)
        self.writer.feedback = self.manager
        self.manager.bind_device_pool(pool)
        self.addCleanup(self.manager.close)
        self.requests = {}

    def test_prefill_warms_packed_follower_separately_from_single_layer(self):
        single_key = (656, 128)
        follower_key = (656, 512, "gather_read")
        follower = Runtime()
        layers = [NS(runtime_key=key) for key in (single_key, follower_key, follower_key)]
        with (
            patch.object(self.writer, "groups", layers),
            patch.dict(self.writer.runtimes, {follower_key: follower}),
            patch.object(self.hot, "group_sizes", (1, 1, 1)),
            patch.object(follower, "batch_get", wraps=follower.batch_get) as get,
        ):
            self.hot._warm_prefill_gets()
        get.assert_called_once()
        self.assertEqual(get.call_args.args[2].numel(), self.hot.pool.max_tokens)
        self.assertEqual(follower.get_counts, [0])
        self.assertTrue(get.call_args.kwargs["synchronize"])

    def test_fused_decode_reuses_only_row_layout(self):
        # Use the service packing implementation with CPU buffers and no native lease.
        v2 = importlib.import_module("kvip.adapters.vllm.lifetch_v2")
        inputs = v2.QueryInputs(torch, 2, torch.device("cpu"), pin_memory=False, model_layout=True)
        selector = v2.V2Selector.__new__(v2.V2Selector)
        selector.inputs, selector.owner_count, selector.paged_target = inputs, 3, True
        self.hot.indexer_selectors = {0: selector}
        self.hot.fused_setup = NS(batch=2)
        self.hot.fused_selectors_by_batch[2] = self.hot.indexer_selectors
        upload = self.manager.lru_upload = Mock(row_order=torch.empty(3, dtype=torch.int64))
        upload.missing_rows.return_value = []
        upload.copy_to.side_effect = [True, False, True, True, True]

        def step(ids, counts, position):
            scheduled = dict(zip(ids, counts))
            for name in ids:
                self.requests[name] = NS(num_computed_tokens=position, num_prompt_tokens=0, block_ids=([1, 2],))
            self.writer.prepare_requests(self.requests, scheduled)
            self.manager.prepare(ids, scheduled, decode=True)
            positions = torch.arange(position, position + 8)
            with patch.object(self.hot, "align_write_slots", wraps=self.hot.align_write_slots) as align:
                self.hot.align_write_slots(positions)
                self.hot.align_decode_writes(positions, slots_aligned=True)
                align.assert_called_once_with(positions)

        step(("a", "b"), (4, 4), 1)
        self.assertTrue(upload.copy_to.call_args.kwargs["defer_if_stale"])
        upload.gather.assert_not_called()
        owners = inputs.row_owners.tolist()
        self.assertIn("query_ends", self.hot.transfer_host[0])
        step(("a", "b"), (4, 4), 5)
        self.assertNotIn("query_ends", self.hot.transfer_host[1])
        upload.gather.assert_called_once()
        self.assertEqual(inputs.turn, 1)
        self.assertEqual(inputs.key_lengths.tolist(), [9, 13])
        self.assertIs(self.hot.decode_frames, self.manager.groups)
        for host in self.hot.transfer_host:
            self.assertTrue({"budgets", "lengths", "logical", "miss_counts", "bases", "writes"}.isdisjoint(host))
        step(("b", "a"), (4, 4), 9)
        self.assertEqual(inputs.row_owners.tolist(), owners[::-1])
        step(("b", "a"), (1, 4), 13)
        self.assertEqual(self.hot.inputs["query_ends"].tolist(), [1, 5, 5])
        self.assertEqual(inputs.query_lengths.tolist(), [1, 4])
        self.hot.select_fused_batch(NS(), 2, dummy=True)
        self.assertEqual(inputs.query_lengths.tolist(), [0, 0])
        step(("b", "a"), (1, 4), 17)
        upload.gather.assert_called_once()
        self.assertEqual(inputs.query_lengths.tolist(), [1, 4])
        self.assertEqual(inputs.turn, 5)

    def test_fused_dummy_prepare_updates_profiled_inputs(self):
        with torch.inference_mode():
            metadata = torch.zeros(4, dtype=torch.int64)
            query_ends = torch.ones(4, dtype=torch.int32)
        inputs = NS(metadata=metadata, query_ends=query_ends)

        def prepare(plans, *, prepare_inputs):
            self.assertEqual(plans, ())
            self.assertTrue(prepare_inputs)
            inputs.metadata.copy_(torch.arange(4))

        selectors = {0: NS(inputs=inputs, prepare=prepare)}
        self.hot.fused_setup = NS(batch=1)
        self.hot.indexer_selectors = selectors
        self.hot.fused_selectors_by_batch[1] = selectors
        self.manager.feedback_read_done = event = Mock()
        self.manager.copy_stream = Mock()
        with torch.inference_mode(False), patch.object(torch, "npu", create=True) as npu:
            self.hot.select_fused_batch(NS(), 1, dummy=True)
        npu.current_stream.return_value.wait_event.assert_called_once_with(event)
        self.assertIsNone(self.manager.feedback_read_done)
        self.assertEqual(metadata.tolist(), [0, 1, 2, 3])
        self.assertEqual(query_ends.tolist(), [0, 0, 0, 0])
        self.assertIsNone(self.hot.fused_layout)

    def test_indexer_selector_is_group_owned_and_clears_stale_binding(self):
        metadata = NS(topk_selector="stale")
        self.hot.prepare_indexer_metadata(0, 0, metadata)
        self.assertIsNone(metadata.topk_selector)
        selector = lambda *args: args
        self.hot.indexer_selectors[0] = selector
        self.hot.prepare_indexer_metadata(0, 0, metadata)
        self.assertIs(metadata.topk_selector, selector)
        self.hot.prepare_indexer_metadata(0, 1, metadata)
        self.assertIsNone(metadata.topk_selector)
        self.hot.prepare_indexer_metadata(1, 0, metadata)
        self.assertIsNone(metadata.topk_selector)

    def test_aclgraph_startup_headroom_is_reserved_before_hbm_pool_split(self):
        hbm_layout = importlib.import_module(f"{package}.hbm_layout")
        budget = 32 << 30
        remaining, reserved = hbm_layout.reserve_kvaf_startup_memory(budget, captures_graphs=True)
        self.assertEqual(reserved, 4 << 30)
        self.assertEqual(remaining + reserved, budget)
        self.assertEqual(hbm_layout.reserve_kvaf_startup_memory(budget, captures_graphs=False), (budget, 0))
        with self.assertRaisesRegex(ValueError, "before allocating KV pools"):
            hbm_layout.reserve_kvaf_startup_memory(reserved, captures_graphs=True)

    def test_ratio_budget_and_deferred_target_allocation(self):
        plan = importlib.import_module(f"{package}.hbm_layout").plan_shared_hbm_pages
        target_bytes, auxiliary_bytes, groups, ratio = 128 * 656, 2048, 2, 5
        stride = target_bytes + auxiliary_bytes * groups * ratio
        budget = 20 * stride + auxiliary_bytes + 17
        self.assertEqual(plan(budget, target_bytes, auxiliary_bytes, groups, ratio), (20, 201))
        self.assertEqual(plan(budget - 18, target_bytes, auxiliary_bytes, groups, ratio), (19, 191))

        pool = Pool(("target",), 3, 16384, "cpu")
        policy = Window(pool, 512, 8192, native=object(), resident_threshold=4096, defer_target_pool=True)
        self.assertEqual(policy.stage_start, 128)
        before = policy.nbytes
        policy.allocate_target_pool(20)
        self.assertEqual(policy.stage_start, 21 * 128)
        self.assertEqual(policy.nbytes - before, 20 * target_bytes)
        self.assertEqual(policy.hot[0].shape[0], (policy.stage_start + policy._prefill_staging_tokens) // 128)
        with self.assertRaisesRegex(RuntimeError, "already been finalized"):
            policy.allocate_target_pool(21)

    def test_device_maps_size_forward_and_reverse_independently(self):
        config = NS(physical_group_size=1, hbm_group_size=None, decode_backend="batch_get")
        pool = Pool.for_model(("target",), {}, config, 3, 526464, "cpu", slot_capacity=16896)
        forward = pool.storage["token_to_slot"]
        reverse = pool.storage["slot_to_token"]
        self.assertEqual(tuple(forward.shape), (1, 3, 526464))
        self.assertEqual(forward.dtype, torch.int16)
        self.assertEqual(reverse.dtype, torch.int32)
        wide = Pool.for_model(("target",), {}, config, 3, 526464, "cpu", slot_capacity=32769)
        self.assertEqual(wide.storage["token_to_slot"].dtype, torch.int32)
        config.decode_backend = "li_fetch"
        fused = Pool.for_model(("target",), {}, config, 3, 526464, "cpu", slot_capacity=16896)
        self.assertEqual(fused.storage["token_to_slot"].dtype, torch.int16)
        self.assertEqual(tuple(reverse.shape), (1, 3, 16896))
        self.assertEqual(pool.views["target"].slot_to_token.stride(0), 16896)
        self.assertTrue(reverse.eq(-1).all())

    def test_apc_history_budget_reserves_rounding_for_every_request(self):
        budget = importlib.import_module(f"{package}.hbm_layout").history_token_budget
        self.assertEqual(budget(18020, (128,)), 2306560)
        self.assertEqual(budget(18020, (128,), 32, 3), 2302400)
        self.assertEqual(budget(24000 - 2 * 32, (128,), 32, 3), 3059648)
        self.assertEqual(budget(20, (128, 128), 2, 3), 1020)
        self.assertEqual(budget(1, (128,), 32, 3), 0)

    def test_fused_reuses_ddr_page_table_without_token_address_storage(self):
        native = lambda *args: args[14].zero_()
        pool = Pool(("target",), 3, 16384, "cpu")
        baseline = Window(pool, 512, 8192, native=native)
        fused = Window(pool, 512, 8192, native=native, fused_history=16384)
        self.assertEqual(fused.addresses.shape, (3, 1, 128))
        self.assertIs(fused.page_updates.addresses, fused.addresses)
        self.assertEqual(fused.page_updates.fused, ())
        self.assertEqual(
            fused.nbytes - baseline.nbytes,
            sum(t.numel() * t.element_size() for t in (fused.fused_errors, fused.fused_outputs)),
        )
        self.assertEqual(fused.fused_index_caches, ())

    def test_fused_selection_bypasses_native_prepare_and_get(self):
        slots = torch.full((1, 1, 2048), -1, dtype=torch.int32)
        slots[0, 0, :2] = torch.tensor([3, 11])
        self.hot.destinations[0, :1].copy_(slots)
        self.hot.group_sizes = (4,)
        self.hot.hbm.widths[0] = 4
        self.hot.indexer_selectors[0] = NS(
            slots=lambda count: self.hot.destinations[0, :count],
            attention_slots=lambda count: self.hot.hbm.attention_indices(0, slots[:count]),
            plan=None,
        )
        metadata = NS(num_prefills=0)
        topk = torch.zeros_like(slots)
        self.runtime.get_counts.clear()  # Exclude output registration during bind.
        with patch.object(self.hot, "prepare_op", side_effect=AssertionError("duplicate LIDU")):
            first = self.hot.run(0, topk, metadata)
            later = self.hot.run(0, topk, metadata, local_layer=3)
        self.assertEqual(first[0, 0, :3].tolist(), [12, 44, -1])
        self.assertEqual(later[0, 0, :3].tolist(), [15, 47, -1])
        torch.testing.assert_close(self.hot.destinations[0, :1], slots)
        self.assertFalse(self.runtime.get_counts)

    def run_chunk(self, specs):
        scheduled = {}
        for name, start, count, prompt in specs:
            self.requests[name] = NS(num_computed_tokens=start, num_prompt_tokens=prompt, block_ids=(list(range(128)),))
            scheduled[name] = count
        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare(tuple(scheduled), scheduled, decode=False, padded_requests=len(scheduled))
        for layer, cache in enumerate(self.hot.hot):
            flat = cache.view(-1, 656)
            for p in self.hot.plans.values():
                values = (torch.arange(p.start, p.end) + layer).remainder(127).to(torch.int8)
                flat[self.hot.write_slots[p.begin : p.stop]] = values[:, None]
        self.writer.put_requests(self.requests, scheduled)

    def assert_prefix(self, request, tokens):
        state = self.writer.requests[request][0]
        data = torch.cat([self.runtime.pages[key] for key in state.keys]).view(-1, 656)
        expected = torch.arange(tokens).remainder(127).to(torch.uint8)
        torch.testing.assert_close(data[:tokens, 0], expected)

    def test_resident_prefill_keeps_noncontiguous_pages_and_publishes_ddr(self):
        self.hot.resident_threshold = 512
        self.hot.hbm_bindings["a"] = (True, (5, 2, 7, 4))
        with patch.object(self.hot, "_copy_slots", wraps=self.hot._copy_slots) as copy:
            self.run_chunk([("a", 0, 129, 260)])
            self.run_chunk([("a", 129, 131, 260)])
            copy.assert_not_called()
        self.assert_prefix("a", 256)
        slots = [self.hot._hbm_slot("a", token) for token in range(260)]
        payload = self.hot.hot[0].view(-1, 656)[slots, 0]
        torch.testing.assert_close(payload, torch.arange(260).remainder(127).to(torch.int8))
        self.assertEqual(sum(self.runtime.get_counts), 0)
        self.requests["a"].num_computed_tokens = 260
        self.writer.prepare_requests(self.requests, {"a": 1})
        self.manager.prepare(("a",), {"a": 1}, decode=True, padded_requests=1)
        self.assertEqual(self.hot.inputs["entries"][0].item(), -1)
        self.assertEqual(self.hot.resident_tables[0, :4].tolist(), [5, 2, 7, 4])
        self.assertEqual(sum(self.runtime.get_counts), 0)

    def test_resident_slot_gather_binds_triton_launch(self):
        launches = []

        class Kernel:
            def __init__(self, fn):
                self.signature = inspect.signature(fn)

            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    launches.append((grid, self.signature.bind(*args, **kwargs).arguments))

                return launch

        triton_utils = ModuleType("vllm.triton_utils")
        triton_utils.triton = NS(jit=Kernel, cdiv=lambda n, d: (n + d - 1) // d)
        triton_utils.tl = NS(constexpr=object())
        name = f"{package}.paged_writes"
        spec = importlib.util.find_spec(name)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {triton_utils.__name__: triton_utils}):
            spec.loader.exec_module(module)

        topk = torch.zeros((2, 1, 2048), dtype=torch.int32)
        bases = torch.tensor([-1, 16384])
        mapping = torch.empty(2, 16384, dtype=torch.int16)
        resident_slots = torch.empty_like(topk)
        output = torch.empty_like(topk)
        module.gather_forward_slots(topk, bases, mapping, output, resident_slots=resident_slots)

        [(grid, args)] = launches
        self.assertIs(args["resident_slots"], resident_slots)
        self.assertIs(args["output"], output)
        self.assertEqual(grid, (16,))
        self.assertEqual(args["tile"], 256)
        self.assertEqual(args["map_width"], 16384)
        self.assertEqual(args["map_elements"], 32768)

    def test_serial_slot_lookup_masks_out_of_range_tokens(self):
        self.run_chunk([("a", 0, 58, 58)])
        self.requests["a"].num_computed_tokens = 58
        self.writer.prepare_requests(self.requests, {"a": 1})
        self.manager.prepare(("a",), {"a": 1}, decode=True, padded_requests=1)
        width = self.hot.pool.max_tokens
        topk = torch.full((1, 1, 2048), -1, dtype=torch.int32)
        topk[0, 0, :4] = torch.tensor([0, width, 2**31 - 1, -2], dtype=torch.int32)

        mapped = self.hot.run(0, topk, NS(num_prefills=0, cum_query_lens=torch.tensor([1])))
        self.assertEqual(mapped[0, 0, :5].tolist(), [self.hot.tail_start, -1, -1, -1, -1])

    def test_serial_resident_decode_reads_lidu_slots(self):
        self.hot.resident_threshold = 512
        self.hot.hbm_bindings["a"] = (True, (5, 2, 7, 4))
        self.run_chunk([("a", 0, 58, 58)])
        self.requests["a"].num_computed_tokens = 58
        self.writer.prepare_requests(self.requests, {"a": 1})
        self.manager.prepare(("a",), {"a": 1}, decode=True, padded_requests=1)

        topk = torch.full((1, 1, 2048), -1, dtype=torch.int32)
        topk[0, 0, :59] = torch.arange(59)
        # The CPU fixture stubs out native LIDU, so provide its resident output.
        self.hot.destinations[0, :1].copy_(topk)
        mapped = self.hot.run(0, topk, NS(num_prefills=0, cum_query_lens=torch.tensor([1])))
        torch.testing.assert_close(mapped, topk)
        slots = mapped[0, 0, :58]
        table = self.hot.resident_tables[0]
        physical = table[slots // 128] * 128 + slots % 128
        payload = self.hot.hot[0].view(-1, 656)[physical, 0]
        torch.testing.assert_close(payload, torch.arange(58, dtype=payload.dtype))
        self.assertEqual(self.runtime.get_counts[-1], 0)

    def test_resident_prefill_reads_imported_prefix_from_paged_hbm(self):
        self.run_chunk([("a", 0, 256, 256)])
        archive = Archive(self.writer)
        archive.retain_pages("a", {0: 0, 1: 1})
        archive.borrow_pages("b", (0, 1))
        self.hot.resident_threshold = 512
        self.hot.hbm_bindings["b"] = (True, (5, 2, 7, 4))
        self.run_chunk([("b", 256, 4, 260)])
        self.assertEqual(self.runtime.get_counts[-1], 256)
        self.assertEqual(self.hot.write_slots[:4].tolist(), list(range(7 * 128, 7 * 128 + 4)))

        def attention(impl, q, rope, caches, indices, metadata, query_end, key_end, *, block_table, **kwargs):
            self.assertEqual(caches[0].data_ptr(), self.hot.hot[0].data_ptr())
            self.assertEqual(key_end.tolist(), [260])
            positions = indices[0, 0, :260]
            slots = block_table[0, positions // 128] * 128 + positions % 128
            actual = caches[0].view(-1, 656)[slots, 0]
            torch.testing.assert_close(actual, positions.remainder(127).to(actual.dtype))
            return q

        module = ModuleType("vllm_ascend.device.device_op")
        module.DeviceOperator = NS(execute_sparse_flash_attention_process=attention)
        topk = torch.arange(2048).view(1, 1, 2048).repeat(4, 1, 1)
        q = torch.zeros(4, 1, 2)
        before = len(self.runtime.get_counts)
        with patch.dict(sys.modules, {module.__name__: module}):
            self.hot.attention(None, 0, q, q, topk, NS(seq_lens=torch.tensor([260])), None)
        self.assertEqual(len(self.runtime.get_counts), before)

    def test_fixed_slots_keep_latest_prompt_pages_after_partial_prefix_hit(self):
        history = self.hot.history_capacity
        for start in range(0, history, 512):
            self.run_chunk([("a", start, 512, history)])
        self.assertEqual(self.hot.prefill_hot_ranges["a"], (0, history))
        self.assertEqual(sum(self.runtime.get_counts), 0)
        archive = Archive(self.writer)
        pages = tuple(range(history // 128))
        archive.retain_pages("a", dict(enumerate(pages)))
        self.writer.release_requests(("a",))
        self.assertNotIn("a", self.hot.prefill_hot_ranges)
        archive.borrow_pages("b", pages)
        prompt = history + 257
        self.run_chunk([("b", history, 129, prompt)])
        self.run_chunk([("b", history + 129, 128, prompt)])
        self.assertEqual(self.hot.prefill_hot_ranges["b"], (256, prompt - 1))
        self.run_chunk([("b", prompt, 4, prompt)])
        self.assertEqual(sum(self.runtime.get_counts), history - 256)
        owner = self.hot.owners["b"]
        maps = self.manager.groups[0].device
        tokens = torch.arange(256, prompt - 1, dtype=torch.int32)
        torch.testing.assert_close(maps.slot_to_token[owner, :history], tokens)
        torch.testing.assert_close(maps.token_to_slot[owner, tokens.long()], torch.arange(history, dtype=torch.int16))
        self.assertTrue(torch.all(maps.token_to_slot[owner, :256] == -1))
        base = self.hot._hbm_slot("b", 0)
        data = self.hot.hot[0].view(-1, 656)[base : base + self.hot.slot_capacity, 0]
        torch.testing.assert_close(data[:history], tokens.remainder(127).to(data.dtype))
        abc = self.hot.tail_start + (prompt - 1) % self.hot.tail_tokens
        self.assertEqual(int(maps.token_to_slot[owner, prompt - 1]), abc)
        self.assertEqual(int(data[abc]), (prompt - 1) % 127)

    def test_offload_warms_imported_and_new_pages_and_publishes_decode_maps(self):
        for start in range(0, 2048, 512):
            self.run_chunk([("a", start, 512, 2048)])
        archive = Archive(self.writer)
        archive.retain_pages("a", dict(enumerate(range(16))))
        archive.borrow_pages("b", tuple(range(16)))
        self.hot.resident_threshold = 512
        pages = tuple(range(1, self.hot.slot_capacity // 128 + 1))
        self.hot.hbm_bindings["b"] = (False, pages)
        self.run_chunk([("b", 2048, 129, 2305)])
        self.run_chunk([("b", 2177, 128, 2305)])
        self.assertEqual(self.hot.prefill_hot_ranges["b"], (0, 2304))
        self.assertEqual(self.runtime.get_counts.count(2048), 1)
        first_slot = self.hot._hbm_slot("b", 0)
        actual = self.hot.hot[0].view(-1, 656)[first_slot : first_slot + 2304, 0]
        torch.testing.assert_close(actual, torch.arange(2304).remainder(127).to(actual.dtype))
        abc_slot = self.hot._hbm_slot("b", self.hot.tail_start + 2304 % self.hot.tail_tokens)
        self.assertEqual(int(self.hot.hot[0].view(-1, 656)[abc_slot, 0]), 2304 % 127)

        self.requests["b"].num_computed_tokens = 2305
        self.writer.prepare_requests(self.requests, {"b": 1})
        self.manager.prepare(("b",), {"b": 1}, decode=True, padded_requests=1)
        row = self.hot.owners["b"]
        maps = self.manager.groups[0].device
        expected = torch.arange(2304, dtype=torch.int32)
        torch.testing.assert_close(maps.token_to_slot[row, :2304], expected.to(torch.int16))
        torch.testing.assert_close(maps.slot_to_token[row, :2304], expected)
        self.assertGreaterEqual(int(self.hot.spare_slots[0, 0, 0]), 2304)

    def test_offload_skips_chunks_before_the_hot_window(self):
        self.hot.hbm_bindings["a"] = (False, (5, 2, 7))
        self.hot.prefill_hot_ranges["a"] = (4096, 4096)
        stage = self.hot.stage_start
        with patch.object(self.hot, "_copy_slots") as copy:
            self.hot._warm_prefill_hot_pages(NS(request="a", start=3800, end=4010, prompt_end=4352, stage=stage))
            copy.assert_not_called()
            self.hot._warm_prefill_hot_pages(NS(request="a", start=4010, end=4352, prompt_end=4352, stage=stage))
            self.assertEqual(
                [call.args for call in copy.call_args_list],
                [
                    (stage + 128, 5 * 128, 128),
                    (stage + 256, 2 * 128, 128),
                ],
            )
        self.assertEqual(self.hot.prefill_hot_ranges["a"], (4096, 4352))

    def test_parallel_offload_prefill_reserves_separate_staging_pages(self):
        self.hot.resident_threshold = 512
        pages = self.hot.slot_capacity // 128
        self.hot.hbm_bindings["a"] = (False, tuple(range(1, pages + 1)))
        self.hot.hbm_bindings["b"] = (False, tuple(range(pages + 1, 2 * pages + 1)))
        self.run_chunk([("a", 0, 128, 1024), ("b", 0, 128, 1024)])
        self.assertEqual(self.hot.plans["b"].stage, self.hot.plans["a"].stage + 128)

    def test_unaligned_prefill_chunks_then_mixed_decode(self):
        self.run_chunk([("a", 0, 129, 260)])
        self.run_chunk([("a", 129, 131, 260)])
        self.assert_prefix("a", 256)
        self.run_chunk([("a", 260, 4, 260), ("b", 0, 200, 260)])
        self.assertEqual(self.hot.decode_frames[0].request_ids, ("a",))
        self.assertFalse(self.hot.only_decode)
        self.run_chunk([("a", 264, 4, 260), ("b", 200, 60, 260)])
        self.assert_prefix("b", 256)
        self.run_chunk([("a", 268, 4, 260), ("b", 260, 4, 260)])
        self.assertTrue(self.hot.only_decode)

    def test_write_slot_address_is_stable_across_capture_and_prepare(self):
        address = self.hot.write_slots.data_ptr()
        self.run_chunk([("a", 0, 260, 260)])
        self.assertEqual(self.hot.write_slots.data_ptr(), address)
        self.run_chunk([("a", 260, 4, 260)])
        self.assertEqual(self.hot.write_slots.data_ptr(), address)

    def test_async_mtp_corrected_positions_choose_tail_slots(self):
        self.run_chunk([("a", 0, 260, 260)])
        self.run_chunk([("a", 263, 4, 260)])  # Optimistic CPU length.
        self.hot.align_decode_writes(torch.arange(260, 264))
        owner = self.hot.owners["a"]
        expected = owner * self.hot.slot_capacity + self.hot.tail_start + torch.arange(260, 264) % 384
        torch.testing.assert_close(self.hot.write_slots[:4], expected)

    def test_prefill_history_read_once_and_mixed_decode_uses_hot(self):
        self.run_chunk([("a", 0, 260, 260), ("b", 0, 129, 260)])
        self.run_chunk([("a", 260, 4, 260), ("b", 129, 131, 260)])
        calls = []

        def attention(impl, q, rope, caches, indices, metadata, query_end, key_end, **kwargs):
            self.assertFalse(self.hot.only_decode)
            self.assertEqual(query_end.tolist(), [q.shape[0]])
            if caches[0].data_ptr() == self.hot.context.data_ptr():
                self.assertFalse(kwargs["kvaf_decode"])
                torch.testing.assert_close(kwargs["block_table"], self.hot.context_table)
                data = caches[0].view(-1, 656)[:260, 0]
                torch.testing.assert_close(data, torch.arange(260).remainder(127).to(data.dtype))
                self.assertEqual(caches[0].data_ptr(), self.hot.context.data_ptr())
            else:
                self.assertTrue(kwargs["kvaf_decode"])
                torch.testing.assert_close(kwargs["block_table"], self.hot._pages_for(0, attention=True)[:1])
                self.assertEqual(caches[0].data_ptr(), self.hot.hot[0].data_ptr())
            self.assertEqual(key_end.tolist(), [260] if q.shape[0] == 131 else [264])
            calls.append((q.shape[0], kwargs["sparse_mode"]))
            return q + 1

        module = ModuleType("vllm_ascend.device.device_op")
        module.DeviceOperator = NS(execute_sparse_flash_attention_process=attention)
        topk = torch.zeros(135, 1, 2048, dtype=torch.int64)
        q = torch.zeros(136, 1, 2)  # Includes one TP padding row.
        before = len(self.runtime.get_counts)
        with patch.dict(sys.modules, {module.__name__: module}):
            output = self.hot.attention(
                None, 0, q, q, topk, NS(num_prefills=1, seq_lens=torch.tensor([264, 260], dtype=torch.int32)), None
            )
        self.assertEqual(calls, [(4, 3), (131, 3)])
        self.assertEqual(self.runtime.get_counts[before:], [0, 128])
        torch.testing.assert_close(output[:135], torch.ones_like(q[:135]))
        torch.testing.assert_close(output[135:], torch.zeros_like(q[135:]))

    def test_glm53_decode_pairs_local_slots_with_request_pages(self):
        self.run_chunk([("a", 0, 260, 260)])
        self.run_chunk([("b", 0, 260, 260)])
        self.run_chunk([("b", 260, 1, 260), ("a", 260, 4, 260)])
        q = torch.zeros(5, 1, 2)
        topk = torch.full((5, 1, 2048), -1, dtype=torch.int32)
        # Both requests just wrote token 260 at the same local ABC slot.
        topk[:, 0, 0] = 260
        ends = torch.tensor([1, 5], dtype=torch.int32)
        meta = NS(num_prefills=0, cum_query_lens=ends, seq_lens=torch.tensor([261, 264]))
        module = ModuleType("vllm_ascend.device.device_op")
        attention = Mock(return_value=q)
        module.DeviceOperator = NS(execute_sparse_flash_attention_process=attention)
        with patch.dict(sys.modules, {module.__name__: module}):
            self.hot.attention(NS(is_glm53_hybrid=True), 0, q, q, topk, meta, ends)

        args, kwargs = attention.call_args
        self.assertTrue(kwargs["kvaf_decode"])
        self.assertFalse(kwargs.get("indices_are_physical", False))
        slot = self.hot.tail_start + 260 % self.hot.tail_tokens
        self.assertEqual(args[4][:, 0, 0].tolist(), [slot] * 5)
        torch.testing.assert_close(args[6], ends)
        torch.testing.assert_close(args[7], meta.seq_lens)
        for row, req in enumerate(("b", "a")):
            page = int(kwargs["block_table"][row, slot // 128])
            written = self.hot.write_slots[self.hot.plans[req].begin]
            self.assertEqual(page * 128 + slot % 128, int(written))

    def test_dp_prefill_padding_excluded_from_local_decode(self):
        self.run_chunk([("a", 0, 260, 260)])
        self.run_chunk([("b", 0, 260, 260)])
        self.run_chunk([("a", 260, 1, 260), ("b", 260, 4, 260)])
        calls = []
        original = self.hot.prepare_op

        def native(*args):
            calls.append((args[0].shape[0], args[1].tolist()))
            self.assertEqual(args[0].shape[0], 5)
            original(*args)

        self.hot.prepare_op = native
        module = ModuleType("vllm_ascend.device.device_op")

        def attention(impl, q, rope, caches, indices, metadata, query_end, key_end, **kwargs):
            self.assertEqual(q.shape[0], 5)
            self.assertEqual(indices.shape[0], 5)
            self.assertEqual(query_end.tolist(), [1, 5])
            self.assertEqual(kwargs["block_table"].shape[0], 2)
            self.assertEqual(kwargs["sparse_mode"], 3)
            self.assertEqual(key_end.tolist(), [261, 264])
            return q + 1

        module.DeviceOperator = NS(execute_sparse_flash_attention_process=attention)
        # Remote DP prefill pads local decode far beyond the 12-row pool.
        # Poison padding indices: they must never reach LIDU or gather.
        topk = torch.full((512, 1, 2048), 999999, dtype=torch.int64)
        topk[:5].zero_()
        q = torch.zeros(512, 1, 2)
        for token_rows, batch_rows in ((512, 2), (512, 128), (9, 2), (5, 3)):
            selected_topk = topk[:token_rows]
            metadata = NS(
                num_prefills=0,
                cum_query_lens=torch.zeros(batch_rows, dtype=torch.int32),
                seq_lens=torch.tensor([261, 264], dtype=torch.int32),
            )
            with patch.dict(sys.modules, {module.__name__: module}):
                result = self.hot.attention(None, 0, q, q, selected_topk, metadata, None)
            torch.testing.assert_close(result[:5], torch.ones_like(q[:5]))
            torch.testing.assert_close(result[5:], torch.zeros_like(q[5:]))
        self.assertEqual(calls, [(5, [1, 5])] * 4)

    def test_full_graph_keeps_capture_shapes_without_reading_host_plans(self):
        self.hot.only_decode = True

        class UnavailablePlans:
            def values(self):
                raise AssertionError("FULL graph must not read dynamic host plans")

            def __len__(self):
                raise AssertionError("FULL graph must not read dynamic host plans")

        self.hot.plans = UnavailablePlans()
        q = torch.zeros(8, 1, 2)
        topk = torch.zeros(8, 1, 2048, dtype=torch.int64)
        metadata = NS(
            num_prefills=0, cum_query_lens=torch.tensor([4, 8]), seq_lens=torch.tensor([60, 130000], dtype=torch.int32)
        )
        module = ModuleType("vllm_ascend.device.device_op")

        def attention(impl, q, rope, caches, indices, meta, query_end, key_end, **kwargs):
            self.assertEqual(kwargs["sparse_mode"], 3)
            self.assertEqual(key_end.tolist(), [60, 130000])
            self.assertEqual(key_end.data_ptr(), metadata.seq_lens.data_ptr())
            # Graph replay reuses baseline device lengths without a host read.
            self.assertEqual(metadata.seq_lens.tolist(), [60, 130000])
            return q

        module.DeviceOperator = NS(execute_sparse_flash_attention_process=attention)
        with (
            patch.dict(sys.modules, {module.__name__: module}),
            patch.object(self.hot, "run", return_value=topk) as run,
        ):
            result = self.hot.attention(None, 0, q, q, topk, metadata, metadata.cum_query_lens, full_graph=True)
        self.assertIs(result, q)
        self.assertIs(run.call_args.args[1], topk)
        self.assertIs(run.call_args.args[2], metadata)

    def test_eager_capture_warmup_keeps_synthetic_queries(self):
        self.assertFalse(self.hot.plans)
        self.assertTrue(self.hot.only_decode)
        calls = []

        def native(*args):
            # Match the original binding's shape validation before launch.
            tokens, batch = args[0].shape[0], args[1].shape[0]
            self.assertGreater(tokens, 0)
            self.assertLessEqual(batch, tokens)
            self.assertLessEqual(tokens, batch * 4)
            calls.append((tokens, batch))
            args[14].zero_()

        self.hot.prepare_op = native
        module = ModuleType("vllm_ascend.device.device_op")
        module.DeviceOperator = NS(execute_sparse_flash_attention_process=lambda impl, q, *a, **kw: q)
        for tokens, batch in ((1, 1), (4, 1), (8, 2), (12, 3)):
            topk = torch.zeros(tokens, 1, 2048, dtype=torch.int32)
            q = torch.zeros(tokens, 1, 2)
            metadata = NS(
                num_prefills=0,
                cum_query_lens=torch.zeros(batch, dtype=torch.int32),
                seq_lens=torch.ones(batch, dtype=torch.int32),
            )
            with patch.dict(sys.modules, {module.__name__: module}):
                result = self.hot.attention(None, 0, q, q, topk, metadata, metadata.cum_query_lens)
            self.assertIs(result, q)
        self.assertEqual(calls, [(1, 1), (4, 1), (8, 2), (12, 3)])

    def test_abc_backpressure_publishes_before_ring_overwrite(self):
        self.run_chunk([("a", 0, 129, 129)])
        owner = self.hot.owners["a"]
        # Delayed Put, but the full uncommitted tail is still resident.
        # Last after_forward already confirmed this boundary after MTP correction.
        self.hot.put_targets["a"] = 256
        tokens = torch.arange(128, 510)
        slots = owner * self.hot.slot_capacity + self.hot.tail_start + tokens % 384
        self.hot.hot[0].view(-1, 656)[slots] = tokens.remainder(127).to(torch.int8)[:, None]
        with self.assertLogs("vllm", level="WARNING") as logged:
            self.run_chunk([("a", 510, 4, 129)])
        self.assertIn("ABC backpressure", logged.output[0])
        self.assert_prefix("a", 256)

    def test_dummy_and_padding_map_to_initialized_guard(self):
        # Warmup has no plans. Exercise the real gather with a -1 LI sentinel
        # and ordinary short indices, rather than mocking its mapped output.
        self.hot.prepare_op = lambda *args: args[14].zero_()
        topk = torch.full((4, 1, 2048), -1, dtype=torch.int32)
        topk[:, 0, :4] = torch.arange(4, dtype=torch.int32)
        meta = NS(num_prefills=0, cum_query_lens=torch.tensor([4]))
        mapped = self.hot.run(0, topk, meta)
        self.assertTrue(torch.all(mapped == 0))
        self.assertTrue(torch.all(self.hot.hot[0][0] == 0))
        # Assigning real owners must not turn padded rows into real KV reads.
        self.run_chunk([("a", 0, 260, 260)])
        self.run_chunk([("a", 260, 4, 260)])
        self.assertTrue(torch.all(self.hot.query_bases[4:] == 1))
        self.assertTrue(torch.all(self.hot.pool.storage["token_to_slot"][:, 0, :-1] == 0))

    def test_grouped_slot_conversion_preserves_invalid_sentinel(self):
        self.hot.group_sizes = (4,)
        self.hot.hbm.widths[0] = 4
        self.hot.mapped[0] = torch.tensor([-1, 0, 8192], dtype=torch.int32)
        metadata = NS(num_prefills=0)
        for local in (1, 2, 3):
            result = self.hot.run(0, None, metadata, local)
            torch.testing.assert_close(result, torch.tensor([-1, local, 8192 * 4 + local], dtype=torch.int32))

    def test_short_decode_keeps_dense_history_after_abc_wrap(self):
        self.run_chunk([("a", 0, 260, 260)])
        self.run_chunk([("a", 260, 4, 260)])
        reads = list(self.runtime.get_counts)
        for start in range(264, 644, 4):
            self.run_chunk([("a", start, 4, 260)])
        self.assertEqual(self.runtime.get_counts, reads)
        owner = self.hot.owners["a"]
        table = self.hot.pool.views["target"].token_to_slot[owner, :640]
        self.assertTrue(torch.all(table >= 0))
        data = self.hot.hot[0].view(-1, 656)[owner * self.hot.slot_capacity + table.long(), 0]
        torch.testing.assert_close(data, torch.arange(640).remainder(127).to(data.dtype))

    def test_abc_promotion_wraps_and_preserves_other_owner(self):
        owner = 1
        flat = self.hot.bytes_outputs[0]
        flat.fill_(99)
        base = owner * self.hot.slot_capacity
        start, end = self.hot.tail_tokens - 20, self.hot.tail_tokens + 30
        for token in range(start, end):
            flat[base + self.hot.tail_start + token % self.hot.tail_tokens].fill_(token % 127)
        self.hot._promote_abc(0, owner, start, end)
        expected = torch.arange(start, end).remainder(127).to(flat.dtype)
        torch.testing.assert_close(flat[base + start : base + end, 0], expected)
        self.assertTrue(torch.all(flat[: self.hot.slot_capacity] == 99))

    def test_layered_abc_promotes_from_physical_tail_into_borrowed_page(self):
        hot = self.hot
        hot.hbm = HBMLayout([1, 1], None, 8 * 128, 128, "cpu", hot_tokens=(384, 128))
        hot.layered_hot, hot.tail_start, hot.tail_tokens = True, hot.hbm.history_capacity, 128
        hot.hbm_bindings["a"] = (False, (2, 3, 4))
        large, small = hot.hbm.buffers
        large[4].fill_(77)
        small[3].zero_()
        hot._promote_abc(0, 1, 256, 384, req_id="a")
        torch.testing.assert_close(small[3], large[4])
        with self.assertRaisesRegex(ValueError, "hot capacity"):
            hot._promote_abc(1, 1, 128, 256, req_id="a")

    def test_optional_put_verification_checks_actual_byte_offsets(self):
        verify = importlib.import_module(f"{package}.transfer").verify_put_block
        self.writer.verify = verify
        self.run_chunk([("a", 0, 260, 260)])
        self.assertEqual(self.writer._verified, {"prefill"})

    def test_archive_survives_request_release_and_shared_restore(self):
        self.run_chunk([("a", 0, 512, 512)])
        archive = Archive(self.writer)
        archive.retain_pages("a", dict(enumerate(range(4))))
        self.writer.release_requests(("a",))
        self.assertNotIn("a", self.writer.requests)
        self.assertEqual(len(self.runtime.pages), 4)
        archive.borrow_pages("b", (0, 1, 2))
        self.assert_prefix("b", 384)
        archive.release_pages(range(4))
        self.assertEqual(len(self.runtime.pages), 3)
        self.writer.release_requests(("b",))
        self.assertFalse(self.runtime.pages)


class TestLayeredPrefill(unittest.TestCase):
    histories = (8448, 8192)
    setUp = TestWindow.setUp
    run_chunk = TestWindow.run_chunk

    def test_prefix_restore_reverse_pages_and_decode_reorder(self):
        hot = self.hot
        prefix, prompt = 9216, 9473
        complete = prompt // 128 * 128
        pages = tuple(range(1, hot.slot_capacity // 128 + 1))
        hot.hbm_bindings["a"] = (False, pages)
        for start in range(0, prefix, 512):
            self.run_chunk([("a", start, 512, prefix)])
        archive = Archive(self.writer)
        blocks = tuple(range(prefix // 128))
        archive.retain_pages("a", dict(enumerate(blocks)))
        self.writer.release_requests(("a",))
        archive.borrow_pages("b", blocks)
        hot.hbm_bindings["b"] = (False, pages[::-1])
        hot.hbm_bindings["c"] = (True, (pages[-1] + 1, pages[-1] + 2))
        self.run_chunk([("b", prefix, 129, prompt), ("c", 0, 200, 200)])
        self.run_chunk([("b", prefix + 129, 128, prompt)])
        hot._upload_owner_tables = Mock(wraps=hot._upload_owner_tables)
        for step, ids in enumerate((("b", "c"), ("c", "b"), ("c", "b"))):
            scheduled = dict.fromkeys(ids, 4)
            for req in ids:
                self.requests[req].num_computed_tokens = self.requests[req].num_prompt_tokens + 4 * step
            self.writer.prepare_requests(self.requests, scheduled)
            staging = hot.transfer_host[hot.turn % 2]
            staging.pop("budgets", None)
            self.manager.prepare(ids, scheduled, decode=True, padded_requests=2)
            self.assertEqual("budgets" in staging, step < 2)  # Same order reuses all tier budgets.
            row, owner = ids.index("b"), hot.owners["b"]
            for layer, history in enumerate(self.histories):
                maps = self.manager.groups[layer].device
                tokens = torch.arange(complete - history, complete)
                slots = torch.arange(history)
                torch.testing.assert_close(maps.slot_to_token[owner, :history].long(), tokens)
                torch.testing.assert_close(maps.token_to_slot[owner, tokens].long(), slots)
                abc = history + complete % hot.tail_tokens
                self.assertEqual(int(maps.token_to_slot[owner, complete]), abc)
                self.assertEqual(int(hot.layer_budgets[layer][row]), history + hot.tail_tokens)
                self.assertEqual(int(hot.layer_budgets[layer][1 - row]), 0)
                table = hot._pages_for(layer)[row]
                data = hot.hbm.layer_rows[layer].view(-1, 128, 656)[table.long()].flatten(0, 1)
                expected = (tokens + layer).remainder(127).to(data.dtype)
                torch.testing.assert_close(data[:history], expected[:, None].expand(-1, 656))
                self.assertEqual(int(data[abc, 0]), (complete + layer) % 127)
        self.assertEqual(hot._upload_owner_tables.call_count, 2)  # Admission and reorder only.
        self.assertEqual([n for n in self.runtime.get_counts if n], [h - (complete - prefix) for h in self.histories])


if __name__ == "__main__":
    unittest.main()
