# SPDX-License-Identifier: Apache-2.0
"""KVAF Put lifecycle, backend routing, shared plans and native logging."""

import ast
import importlib
import logging
import unittest
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import torch

from . import test_adapter as helpers
from . import test_prefill as fixture


class TestKVAFPut(unittest.TestCase):
    setUp = fixture.TestWindow.setUp
    run_chunk = fixture.TestWindow.run_chunk
    assert_prefix = fixture.TestWindow.assert_prefix

    def test_failed_put_never_publishes_addresses(self):
        with (
            patch.object(self.runtime, "batch_put", side_effect=RuntimeError("Put failed")),
            self.assertRaisesRegex(RuntimeError, "Put failed"),
        ):
            self.run_chunk([("a", 0, 128, 256)])
        self.assertEqual(self.writer.requests["a"][0].addresses, [])
        self.assertEqual(self.writer.put_pages, 0)
        # Native completion is uncertain after failure: never retry/recycle its keys.
        self.assertFalse(self.runtime.pages)

    def test_invalid_address_table_never_published_and_keys_can_be_released(self):
        with (
            patch.object(
                self.runtime, "access_table_view", return_value=dict(addresses=[0], valid=[1], lengths=[128 * 656])
            ),
            self.assertRaisesRegex(RuntimeError, "address table is invalid"),
        ):
            self.run_chunk([("a", 0, 128, 128)])
        self.assertEqual(self.writer.requests["a"][0].addresses, [])
        self.assertEqual(len(self.runtime.pages), 1)
        self.writer.release_requests(("a",))
        self.assertFalse(self.runtime.pages)

    def test_ddr_full_does_not_publish_extra_pages(self):
        pool_type = type(self.writer.slots[(656, 128)])
        self.writer.slots[(656, 128)] = pool_type(1)
        with self.assertRaisesRegex(RuntimeError, "slots exhausted"):
            self.run_chunk([("a", 0, 128, 256)])
        self.assertEqual(len(self.writer.requests["a"][0].addresses), 0)
        self.assertEqual(self.writer.put_pages, 0)

    def test_failed_verification_preserves_keys_for_cleanup(self):
        self.writer.verify = lambda *args: (_ for _ in ()).throw(RuntimeError("readback mismatch"))
        with self.assertRaisesRegex(RuntimeError, "readback mismatch"):
            self.run_chunk([("a", 0, 256, 256)])
        self.writer.release_requests(("a",))
        self.assertFalse(self.runtime.pages)

    def test_request_release_reuses_slots_without_stale_prefix(self):
        self.run_chunk([("a", 0, 256, 256)])
        keys = set(self.runtime.pages)
        self.writer.release_requests(("a",))
        self.run_chunk([("b", 0, 256, 256)])
        self.assertEqual(set(self.runtime.pages), keys)
        self.assert_prefix("b", 256)

    def test_decode_put_only_at_stable_block_boundary(self):
        self.run_chunk([("a", 0, 260, 260)])
        self.run_chunk([("a", 260, 4, 260)])
        with patch.object(
            self.runtime, "prepare_access_table", side_effect=AssertionError("unexpected catalog lookup")
        ):
            self.run_chunk([("a", 264, 4, 260)])
        self.assertEqual(self.writer.phase_pages, {"prefill": 2, "decode": 0})
        for start in range(268, 516, 4):
            self.run_chunk([("a", start, 4, 260)])
        self.assertEqual(self.writer.phase_pages, {"prefill": 2, "decode": 1})
        self.assert_prefix("a", 384)

    def test_short_logical_table_rejected_before_put(self):
        state_module = __import__(self.writer.__class__.__module__, fromlist=["RequestCacheState"])
        state = state_module.RequestCacheState(128)
        with self.assertRaisesRegex(ValueError, "required=2 available=1"):
            state.prepare((0,), 0, 256)
        self.assertFalse(self.runtime.pages)


policy = importlib.import_module(f"{helpers.PACKAGE.__name__}.cache_policy")


class TestOptionalIntegration(unittest.TestCase):
    def test_defaults_preserve_original_backend_and_layout(self):
        config = helpers.KVAFConfig()
        self.assertEqual(config.decode_backend, "batch_get")
        self.assertEqual(config.physical_group_size, 4)
        self.assertIsNone(config.hbm_group_size)
        self.assertEqual(config.decode_index_share_group_size, 1)
        self.assertFalse(config.decode_prefetch_second_layer)
        self.assertFalse(config.dual_runtime)

    def test_prefetch_requires_a_compatible_explicit_configuration(self):
        for settings in ({}, {"physical_group_size": 1}, {"decode_index_share_group_size": 4}):
            with self.subTest(settings=settings), self.assertRaisesRegex(ValueError, "decode prefetch requires"):
                helpers.KVAFConfig(decode_prefetch_second_layer=True, **settings)
        for dual in (False, True):
            config = helpers.KVAFConfig(
                physical_group_size=1,
                hbm_group_size=4,
                decode_index_share_group_size=4,
                decode_prefetch_second_layer=True,
                dual_runtime=dual,
            )
            self.assertTrue(config.decode_prefetch_second_layer)

    def test_default_adapter_factory_does_not_inspect_model_layers(self):
        state = NS(groups=(("layer",),), policy=NS(indices=torch.empty(8192), context_indices=torch.empty(16384)))
        with patch.object(helpers.adapter_module.KVAFAdapter, "__init__", return_value=None) as initialize:
            helpers.adapter_module.KVAFAdapter.for_device_cache(
                helpers.KVAFConfig(), 0, (), cache_state=state, forward_context={}
            )
        self.assertEqual(initialize.call_args.kwargs["aicpu_layers"], frozenset())
        self.assertEqual(initialize.call_args.kwargs["max_get_requests"], 16384)

    def test_adapter_factory_selects_only_native_followers_and_excludes_draft(self):
        names = tuple(f"model.layers.{i}.attn" for i in range(78)) + ("model.layers.78.mtp",)
        owners = [0, 1] + [2 + (i - 2) // 4 * 4 for i in range(2, 78)]
        buffer = torch.empty((4, 2048), dtype=torch.int32)
        context = {
            name: NS(
                impl=NS(
                    _is_mtp_layer=i == 78,
                    skip_topk=i != owners[min(i, 77)],
                    runtime_has_indexer=i == owners[min(i, 77)],
                    topk_indices_buffer=buffer,
                    indexer=NS(topk_tokens=2048),
                )
            )
            for i, name in enumerate(names)
        }
        state = NS(
            groups=tuple((name,) for name in names),
            policy=NS(indices=torch.empty(32768), context_indices=torch.empty(8192)),
        )
        config = helpers.KVAFConfig(physical_group_size=1, decode_index_share_group_size=4, dual_runtime=True)
        manager = policy.CacheFeedbackManager.__new__(policy.CacheFeedbackManager)
        manager.writer = NS(groups=[NS(layout=NS(layer_names=(name,))) for name in names])
        manager.groups = [NS() for _ in names]
        manager.policy = NS(bind_second_layer_prefetch=Mock())
        manager._bind_shared_plans = Mock()
        manager.decode_index_share_group_size = 4
        manager.decode_prefetch_second_layer = True
        utils = ModuleType("vllm.model_executor.models.utils")
        utils.extract_layer_index = lambda name: int(name.split(".")[2])
        with (
            patch.dict("sys.modules", {utils.__name__: utils}),
            patch.object(helpers.adapter_module.KVAFAdapter, "__init__", return_value=None) as initialize,
            patch.object(
                policy, "bind_decode_index_groups", wraps=helpers.layout_module.bind_decode_index_groups
            ) as bind,
        ):
            helpers.adapter_module.KVAFAdapter.for_device_cache(
                config, 0, (), cache_state=state, forward_context=context
            )
            manager.bind(context)
        bind.assert_not_called()  # Reuse the validated owners from runtime routing.
        manager._bind_shared_plans.assert_called_once()
        manager.policy.bind_second_layer_prefetch.assert_called_once()
        expected = frozenset(names[i] for i, owner in enumerate(owners) if i != owner)
        self.assertEqual(initialize.call_args.kwargs["aicpu_layers"], expected)
        self.assertEqual(len(expected), 57)
        self.assertNotIn(names[-1], expected)


class TestNativeLogging(unittest.TestCase):
    def test_modules_keep_the_base_logger(self):
        for name in ("adapter", "cache_policy", "transfer", "metrics"):
            module = importlib.import_module(f"{helpers.PACKAGE.__name__}.{name}")
            self.assertIs(module.logger, logging.getLogger("vllm"))


class TestMergeCompatibility(unittest.TestCase):
    def make_cache(self):
        # Keep the real dispatch/Get logic; replace only the unavailable LIDU
        # implementation so a duplicate native dispatch is observable.
        source = Path(policy.__file__)
        tree = ast.parse(source.read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DecodeHotCache")
        cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "run"]

        class Native:
            def run(self, *args):
                self.native_calls.append(args[0])

        get = Mock()
        scope = dict(NativeCacheAdapter=Native, torch=torch, TOPK=2048, MAX_QUERIES=4, get_tokens=get)
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), "exec"), scope)
        cache = scope["DecodeHotCache"]()
        cache.native_calls = []
        cache._join_prefetch = lambda: None
        cache.group_sizes = (1, 1, 1, 1)
        cache.hbm = policy.HBMLayout(cache.group_sizes, None, 128, 128, "cpu")
        cache.get_output_indices = None
        cache.plan_owners = (0, 0, 0, 0)
        cache.shared_plan = None
        cache.indexer_selectors = {}
        cache.mapped = {}
        cache.writer = NS(runtimes={0: object()}, groups=[NS(geometry=0, runtime_key=0)] * 4)
        cache.indices = cache.offsets = cache.output_indices = torch.zeros(8192, dtype=torch.int64)
        cache.inputs = {"miss_counts": torch.ones((4, 2), dtype=torch.int32)}
        cache.bytes_outputs = [torch.empty((1, 656), dtype=torch.uint8) for _ in range(4)]
        addresses = torch.zeros(16, dtype=torch.int64)
        valid = torch.ones(16, dtype=torch.uint8)
        cache.get_addresses = tuple(addresses[i * 4 :] for i in range(4))
        cache.get_valid = tuple(valid[i * 4 :] for i in range(4))
        cache.query_bases = torch.zeros((1, 1, 1), dtype=torch.int64)
        cache.map_groups = (0, 0, 0, 0)
        cache.pool = NS(names=("owner",), views={"owner": NS(token_to_slot=torch.arange(32, dtype=torch.int32))})
        cache.destinations = torch.zeros((4, 1, 1, 2048), dtype=torch.int32)
        return cache, get

    def test_shared_batch_get_runs_one_lidu_and_four_distinct_gets(self):
        cache, get = self.make_cache()
        topk = torch.full((1, 2048), 7, dtype=torch.int64)
        metadata = NS(num_prefills=0, cum_query_lens=torch.tensor([1]))
        outputs = [cache.run(layer, topk, metadata) for layer in range(4)]
        self.assertEqual(cache.native_calls, [0])
        self.assertEqual(get.call_count, 4)
        for layer, (output, call) in enumerate(zip(outputs, get.call_args_list)):
            torch.testing.assert_close(output, torch.full_like(output, 7))
            self.assertEqual(output.data_ptr(), outputs[0].data_ptr())
            self.assertIs(call.args[1], cache.get_addresses[layer])
            self.assertIs(call.args[-1], cache.bytes_outputs[layer])

    def test_lifetch_does_not_repeat_lidu_or_get(self):
        cache, get = self.make_cache()
        slots = torch.full((1, 2048), 9, dtype=torch.int32)
        cache.indexer_selectors[0] = NS(slots=lambda queries: slots[:queries])
        output = cache.run(0, torch.zeros_like(slots), NS(num_prefills=0))
        self.assertEqual(cache.native_calls, [])
        get.assert_not_called()
        torch.testing.assert_close(output, slots)
        torch.testing.assert_close(cache.destinations[0, :, 0], slots)

    def test_aicpu_descriptor_bound_uses_query_shape_before_chunking(self):
        for queries in (1, 4):
            cache, get = self.make_cache()
            cache.writer.groups[1] = NS(geometry=0, runtime_key=1)
            cache.writer.runtimes[1] = object()
            topk = torch.full((queries, 2048), 7, dtype=torch.int64)
            metadata = NS(num_prefills=0, cum_query_lens=torch.tensor([queries]))
            cache.run(0, topk, metadata)
            cache.run(1, topk, metadata)
            self.assertEqual(get.call_args.args[3].numel(), queries * 2048)

    def test_feedback_keeps_base_group_counts_and_weighted_miss_summary(self):
        lru = NS(commit=Mock(), unique=np.zeros(1, dtype=np.int32), slots=np.array([[0]]), bitmap=np.array([[0]]))
        lru.commit.side_effect = lambda values: lru.unique.fill(len(np.unique(values)))
        stats = policy.HotMissStats(1, weights=(4,))
        frames = ((((lru, 8192),), np.array([0, 1], dtype=np.int32)),)
        accesses, misses = policy.CacheFeedbackManager._commit(
            frames,
            np.array([[[7]]], dtype=np.int32),
            None,
            np.array([[1, 1]], dtype=np.int32),
            stats,
        )
        self.assertEqual((accesses, misses), (1, 1))
        self.assertEqual(stats.misses.tolist(), [1, 1, 1, 1])
        lru.commit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
