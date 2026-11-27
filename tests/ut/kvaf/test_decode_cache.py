# SPDX-License-Identifier: Apache-2.0
"""Resident HBM layout, hot-cache reads and byte-level serving integration."""

import importlib
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from . import test_adapter as helpers
from . import test_dual_runtime as dual
from . import test_prefetch as prefetch
from . import test_prefill as fixture
from . import test_prefill as serving


class TestHotGet(unittest.TestCase):
    setUp = fixture.TestWindow.setUp
    run_chunk = fixture.TestWindow.run_chunk
    assert_prefix = fixture.TestWindow.assert_prefix

    def prepare(self):
        for start in range(0, 4096, 512):
            self.run_chunk([("a", start, 512, 4096)])
        self.run_chunk([("a", 4096, 4, 4096)])

    def test_registration_and_fp8_view_share_storage(self):
        self.assertEqual(self.runtime.get_counts, [0, 0])
        self.writer.groups[0].source = self.writer.groups[0].source.view(torch.float8_e4m3fn)
        self.hot.bind(self.manager)
        self.assertEqual(self.hot.attention_caches[0].dtype, torch.float8_e4m3fn)
        self.assertEqual(self.hot.attention_caches[0].data_ptr(), self.hot.bytes_outputs[0].data_ptr())

    def test_get_result_and_sfa_index_share_hot_storage(self):
        self.prepare()
        owner = self.hot.owners["a"]
        token, slot = 1234, 3
        calls = []

        def produce(*args):
            calls.append(args)
            args[3][owner, token] = slot
            args[14].fill_(1)
            args[15][0] = owner * self.hot.qcap + token // 128
            args[16][0] = token % 128 * 656
            args[17][0] = owner * self.hot.slot_capacity + slot

        self.hot.prepare_op = produce
        topk = torch.full((4, 1, 2048), token, dtype=torch.int32)
        mapped = self.hot.run(0, topk, NS(num_prefills=0, cum_query_lens=torch.tensor([4])))
        self.assertIs(calls[0][0], topk)
        self.assertTrue(torch.all(mapped == slot))
        self.assertTrue(torch.all(self.hot.hot[0].view(-1, 656)[owner * self.hot.slot_capacity + slot] == token % 127))
        self.assertEqual(self.runtime.get_counts[-1], 1)

    def test_padding_and_query_layout(self):
        self.prepare()
        calls = []
        self.hot.prepare_op = lambda *args: (calls.append(args), args[14].zero_())
        self.manager.prepare(("a",), {"a": 4}, decode=True, padded_requests=2)
        topk = torch.full((8, 1, 2048), -1, dtype=torch.int32)
        mapped = self.hot.run(0, topk, NS(num_prefills=0, cum_query_lens=torch.tensor([4, 8])))
        self.assertTrue(torch.all(mapped[:4] == -1))
        self.assertTrue(torch.all(mapped[4:] == 0))
        self.assertEqual(calls[0][1].tolist(), [4, 4])
        self.assertEqual(calls[0][6].tolist(), [self.hot.slot_capacity, 0])

    def test_released_owner_maps_reset_before_reuse(self):
        self.prepare()
        owner = self.hot.owners["a"]
        self.hot.pool.views["target"].token_to_slot[owner, 100] = 7
        self.writer.release_requests(("a",))
        for start in range(0, 4096, 512):
            self.run_chunk([("b", start, 512, 4096)])
        self.run_chunk([("b", 4096, 4, 4096)])
        self.assertEqual(self.hot.owners["b"], owner)
        self.assertEqual(int(self.hot.pool.views["target"].token_to_slot[owner, 100]), -1)


hbm_module = importlib.import_module(f"{helpers.PACKAGE.__name__}.hbm_layout")
layout_module = importlib.import_module(f"{helpers.PACKAGE.__name__}.layout")
HBMLayout = hbm_module.HBMLayout


class TestHBMLayout(unittest.TestCase):
    def test_startup_log_reports_allocated_layout_and_get_sfa_views(self):
        cases = (
            ((1,) * 6, ((0,), (1,), (2, 3, 4, 5)), "{1: 2, 4: 4}", "(2, 3, 4, 5)", "(0, 656, 1312, 1968)", 2624),
            ((1,) * 6, None, "{1: 6}", "(0,)", "(0,)", 656),
            ((1, 1, 4), None, "{1: 2, 4: 1}", "(2,)", "(0,)", 2624),
        )
        policy_module = importlib.import_module(f"{helpers.PACKAGE.__name__}.cache_policy")
        for widths, groups, counts, members, offsets, stride in cases:
            with self.subTest(widths=widths, hbm_groups=groups):
                names = tuple(f"l{i}" for i in range(len(widths)))
                pool = serving.Pool(names, 1, 16384, "cpu")
                hot = serving.Window(pool, 128, 8192, native=object(), group_sizes=widths, hbm_groups=groups)
                writer = NS(
                    groups=[
                        NS(
                            layout=helpers.layout(656 * width, name),
                            geometry=(656 * width, 128),
                            source=hot.hot[i],
                            runtime_key=(656 * width, 128),
                        )
                        for i, (name, width) in enumerate(zip(names, widths))
                    ],
                    runtimes={(656 * width, 128): object() for width in widths},
                )
                with (
                    patch.object(policy_module, "get_tokens"),
                    patch.object(torch.Tensor, "item", side_effect=AssertionError("device scalar read")),
                    self.assertLogs(policy_module.logger.name, level="INFO") as captured,
                ):
                    hot.bind(NS(writer=writer))
                records = [record for record in captured.records if record.msg.startswith("KVAF resident layout:")]
                self.assertEqual(len(records), 1)
                message = records[0].getMessage()
                self.assertIn("KVAF resident layout: device=cpu", message)
                self.assertIn(f"HBM_width_counts={counts}", message)
                self.assertIn(f"sample_DDR_groups={members}", message)
                self.assertIn(f"Get_output_offset_bytes={offsets}", message)
                self.assertIn(f"HBM_token_stride_bytes=({stride},", message)
                self.assertIn("SFA_shared_buffer=True", message)
                self.assertIn(f"SFA_shape={tuple(hot.hot[-1].shape)}", message)

    def test_glm78_matches_original_resident_shapes_and_indices(self):
        names = tuple(str(i) for i in range(78))
        context = {name: NS(impl=NS(skip_topk=i >= 3 and (i - 2) % 4 != 0)) for i, name in enumerate(names)}
        native = layout_module.index_groups(names, context, 4)
        groups = tuple(tuple(int(name) for name in group) for group in native)
        resident = HBMLayout((1,) * 78, groups, 128, 128, "cpu")
        baseline = HBMLayout(tuple(map(len, native)), None, 128, 128, "cpu")
        self.assertEqual(resident.widths, [1, 1] + [4] * 76)
        self.assertEqual(resident.offsets, [0, 0] + [0, 1, 2, 3] * 19)
        slots = torch.tensor([-1, 0, 127], dtype=torch.int32)
        for group_index, group in enumerate(groups):
            for offset, layer in enumerate(group):
                self.assertEqual(resident.buffers[layer].shape, baseline.buffers[group_index].shape)
                torch.testing.assert_close(
                    resident.attention_indices(layer, slots), baseline.attention_indices(group_index, slots, offset)
                )
        actual_bytes = sum(t.numel() for i, t in enumerate(resident.buffers) if resident.owners[i] == i)
        self.assertEqual(actual_bytes, sum(t.numel() for t in baseline.buffers))
        self.assertEqual(resident.nbytes, actual_bytes + resident.put_buffer.numel() + 128 * 8)

    def test_get_views_write_only_the_selected_layer_including_last_slot(self):
        resident = HBMLayout((1,) * 4, ((0, 1, 2, 3),), 256, 128, "cpu")
        resident.buffers[0].fill_(99)
        for layer, output in enumerate(resident.outputs):
            self.assertTrue(output.is_contiguous())
            self.assertEqual(output.data_ptr(), resident.buffers[0].data_ptr() + layer * 656)
            output[torch.tensor([0, 255]) * 4] = layer + 1
        for layer, rows in enumerate(resident.layer_rows):
            self.assertTrue(torch.all(rows[[0, 255]] == layer + 1))
            self.assertTrue(torch.all(rows[1:255] == 99))

    def test_put_packs_selected_blocks_in_order_and_reuses_bounded_buffer(self):
        resident = HBMLayout((1,) * 4, ((0, 1, 2, 3),), 512, 256, "cpu")
        for layer, rows in enumerate(resident.layer_rows):
            rows.copy_(((torch.arange(512) + layer * 29) % 127).to(torch.int8)[:, None])
        pointer = resident.put_buffer.data_ptr()
        for layer in range(4):
            source, offsets = resident.put_source(layer, [128 * 656, 0])
            self.assertTrue(source.is_contiguous())
            self.assertEqual(source.data_ptr(), pointer)
            self.assertEqual(offsets, [0, 128 * 656])
            expected = torch.cat((torch.arange(128, 256), torch.arange(128)))
            expected = ((expected + layer * 29) % 127).to(torch.uint8)[:, None].expand(-1, 656)
            torch.testing.assert_close(source.view(-1, 656), expected)
        with self.assertRaisesRegex(ValueError, "preallocated"):
            resident.put_source(0, [0, 128 * 656, 256 * 656])

    def test_legacy_packed_ddr_has_no_put_copy(self):
        resident = HBMLayout((4, 1), None, 128, 128, "cpu")
        self.assertIsNone(resident.put_buffer)
        for layer in range(2):
            offsets = [0]
            source, returned = resident.put_source(layer, offsets)
            self.assertEqual(source.data_ptr(), resident.outputs[layer].data_ptr())
            self.assertIs(returned, offsets)

    def test_configuration_and_partition_failures(self):
        config = helpers.KVAFConfig(physical_group_size=1, hbm_group_size=4)
        self.assertEqual(config.hbm_group_size, 4)
        for values in (
            dict(hbm_group_size=True),
            dict(hbm_group_size=2),
            dict(physical_group_size=4, hbm_group_size=1),
            dict(physical_group_size=1, hbm_group_size=4, decode_backend="li_fetch"),
        ):
            with self.assertRaises(ValueError):
                helpers.KVAFConfig(**values)
        for groups in (((0, 1),), ((0, 1, 1, 3),), ((1, 0, 2, 3),)):
            with self.assertRaises(ValueError):
                HBMLayout((1,) * 4, groups, 128, 128, "cpu")


class TestInterleavedServing(unittest.TestCase):
    hbm_groups = ((0, 1, 2, 3),)
    setUp = prefetch.TestLayerwisePrefetch.setUp
    chunk = prefetch.TestLayerwisePrefetch.chunk
    bind = prefetch.TestLayerwisePrefetch.bind
    attention = prefetch.TestLayerwisePrefetch.attention
    native = prefetch.TestSharedLiduPlan.native
    share = prefetch.TestSharedLiduPlan.share
    forward = prefetch.TestSharedLiduPlan.forward
    request_chunk = prefetch.TestSharedLiduPlan.request_chunk
    test_mtp_queries_two_requests_misses_then_hits = (
        prefetch.TestSharedLiduPlan.test_mtp_queries_two_requests_misses_then_hits
    )

    def chunk_specs(self, specs):
        scheduled = {}
        for name, start, count, prompt in specs:
            self.requests[name] = NS(num_computed_tokens=start, num_prompt_tokens=prompt, block_ids=(list(range(64)),))
            scheduled[name] = count
        self.writer.prepare_requests(self.requests, scheduled)
        self.manager.prepare(tuple(scheduled), scheduled, padded_requests=len(scheduled))
        for layer, cache in enumerate(self.hot.hot):
            for plan in self.hot.plans.values():
                values = torch.arange(plan.start, plan.end) + layer * 29 + (53 if plan.request == "b" else 0)
                slots = self.hot.write_slots_for(layer, 0)[plan.begin : plan.stop]
                cache.view(-1, 656)[slots] = values.remainder(127).to(torch.int8)[:, None]
        self.hot.after_forward(self.requests, scheduled)

    def assert_ddr(self, request, tokens):
        for layer, group in enumerate(self.writer.groups):
            runtime = self.writer.runtimes[group.runtime_key]
            state = self.writer.requests[request][layer]
            data = torch.cat([runtime.pages[key] for key in state.keys[: tokens // 128]]).view(-1, 656)
            expected = torch.arange(tokens) + layer * 29 + (53 if request == "b" else 0)
            expected = expected.remainder(127).to(data.dtype)[:, None].expand_as(data)
            torch.testing.assert_close(data, expected)

    def test_shared_get_prefetch_and_prolog_keep_distinct_layer_payloads(self):
        for enabled in (False, True):
            self.share(enabled=enabled)
            with patch.object(torch, "mul", wraps=torch.mul) as scale:
                self.forward()
            self.assertEqual(scale.call_count, 1)  # One scaled miss-destination list, shared by all four Gets.
            self.assertEqual([entry[1] for entry in self.log if entry[0] == "plan"], [0])
            self.assertEqual([entry[1] for entry in self.log if entry[0] == "get"], [0, 1, 2, 3])
            self.assertEqual(self.hot.group_sizes, (1,) * 4)
            self.assertEqual(self.hot.hbm.widths, [4] * 4)
            self.assertIsNone(self.hot.pending_prefetch)
            for layer in range(4):
                self.assertEqual(self.hot.hot[layer].data_ptr(), self.hot.hot[0].data_ptr())
        self.assert_ddr("a", 4096)

    def test_partial_prefill_mixed_decode_and_history_restore(self):
        self.share(enabled=False)
        self.chunk_specs([("b", 0, 129, 260)])
        self.chunk_specs([("a", 4104, 4, 4096), ("b", 129, 131, 260)])
        module = ModuleType("vllm_ascend.device.device_op")
        observed = []

        def sfa(impl, q, rope, caches, indices, metadata, query_end, key_end, **kwargs):
            layer = impl.kvaf_hot[1]
            if q.shape[0] == 131:
                data = caches[0].view(-1, 656)[:260]
                expected = (torch.arange(260) + layer * 29 + 53).remainder(127).to(data.dtype)
                torch.testing.assert_close(data, expected[:, None].expand_as(data))
            else:
                self.assertEqual(kwargs["block_table"].shape[1], self.hot.slot_capacity * 4 // 128)
                self.assertEqual(key_end.tolist(), [4108])
            observed.append((layer, q.shape[0]))
            return q

        module.DeviceOperator = NS(execute_sparse_flash_attention_process=sfa)
        q, topk = torch.zeros(135, 1, 1), torch.full((135, 1, 2048), self.token, dtype=torch.int32)
        metadata = NS(num_prefills=1, seq_lens=torch.tensor([4108, 260]))
        # The fixture records only hot Get outputs; context restoration is a
        # separate shared prefill output, still using the actual byte transport.
        for runtime in self.writer.runtimes.values():
            raw = getattr(runtime, "native", runtime)
            original = raw.batch_get

            def get(*args, _original=original, _raw=raw, **kwargs):
                if any(args[-1] is output for output in self.hot.bytes_outputs):
                    return _original(*args, **kwargs)
                return serving.Runtime.batch_get(_raw, *args, **kwargs)

            raw.batch_get = get
        with patch.dict(sys.modules, {module.__name__: module}):
            for layer in range(4):
                self.hot.attention(self.impls[layer], layer, q, q, topk, metadata, None)
        self.assertEqual(observed, [(layer, count) for layer in range(4) for count in (4, 131)])
        self.assert_ddr("b", 256)

    def test_decode_put_batches_requests_and_prefix_references_survive_release(self):
        self.chunk_specs([("b", 0, 260, 260)])
        for start in range(4100, 4356, 4):
            self.chunk_specs([("a", start, 4, 4096), ("b", start - 3840, 4, 260)])
        self.assert_ddr("a", 4224)
        self.assert_ddr("b", 384)
        archive = serving.Archive(self.writer)
        self.assertEqual(archive.retain_pages("a", {0: 1, 1: 2}), (0, 1))
        self.writer.release_requests(("a",))
        archive.borrow_pages("restored", (1, 2))
        self.assert_ddr("restored", 256)
        self.requests["restored"] = NS(num_computed_tokens=256, num_prompt_tokens=256, block_ids=(list(range(64)),))
        self.writer.prepare_requests(self.requests, {"restored": 4})
        self.manager.prepare(("restored",), {"restored": 4})
        owner = self.hot.owners["restored"]
        for layer in range(4):
            data = self.hot.hbm.layer_rows[layer][owner * self.hot.slot_capacity : owner * self.hot.slot_capacity + 256]
            expected = (torch.arange(256) + layer * 29).remainder(127).to(data.dtype)
            torch.testing.assert_close(data, expected[:, None].expand_as(data))
        self.writer.release_requests(("restored", "b"))
        archive.release_pages((1, 2))
        self.assertTrue(all(not pool.references for pool in self.writer.slots.values()))

    def test_short_history_promotion_and_released_owner_reuse(self):
        self.chunk_specs([("b", 0, 260, 260)])
        for start in range(260, 644, 4):
            self.chunk_specs([("b", start, 4, 260)])
        self.assert_ddr("b", 512)
        owner = self.hot.owners["b"]
        for layer in range(4):
            slots = self.pool.views[self.pool.names[layer]].token_to_slot[owner, :640]
            actual = self.hot.hbm.layer_rows[layer][owner * self.hot.slot_capacity + slots.long(), 0]
            expected = (torch.arange(640) + layer * 29 + 53).remainder(127).to(actual.dtype)
            torch.testing.assert_close(actual, expected)
        self.writer.release_requests(("b",))
        self.chunk_specs([("b", 0, 260, 260)])
        self.assertEqual(self.hot.owners["b"], owner)
        self.assert_ddr("b", 256)

    def test_async_mtp_position_correction_updates_all_hbm_layer_writes(self):
        self.share()
        positions = torch.tensor([4098, 4099, 4100, 4101], dtype=torch.int64)
        self.hot.align_decode_writes(positions)
        base = self.hot.owners["a"] * self.hot.slot_capacity + self.hot.tail_start
        logical = base + positions.remainder(self.hot.tail_tokens)
        for layer in range(4):
            torch.testing.assert_close(self.hot.write_slots_for(layer, 0)[:4], logical * 4 + layer)

    def test_background_put_packs_live_blocks_before_publishing(self):
        self.hot.put_interval_steps = 10000
        for start in range(4100, 4352, 4):
            self.chunk_specs([("a", start, 4, 4096)])
        release, started = threading.Event(), threading.Event()
        original = self.writer._execute_put

        def delayed(policy, batches, produced):
            started.set()
            if not release.wait(5):
                raise TimeoutError("test did not release packed Put")
            return original(policy, batches, "decode"), 0.01

        def finish():
            release.set()
            self.writer.close_put()

        self.addCleanup(finish)
        self.writer.put_executor = ThreadPoolExecutor(max_workers=1)
        self.writer.put_stream = NS(device="cpu")
        self.writer._background_put = delayed
        self.hot.put_interval_steps = 1
        self.chunk_specs([("a", 4352, 4, 4096)])
        self.assertTrue(started.wait(1))
        for states in self.writer.requests.values():
            self.assertTrue(all(len(state.keys) > len(state.addresses) for state in states))
        self.chunk_specs([("a", 4356, 4, 4096)])
        release.set()
        self.writer.poll_put(wait=True)
        self.assert_ddr("a", 4224)


class TestDualInterleavedServing(TestInterleavedServing):
    configure_writer = dual.TestDualServingPolicy.configure_writer


if __name__ == "__main__":
    unittest.main()
