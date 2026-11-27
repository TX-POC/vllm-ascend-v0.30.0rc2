# SPDX-License-Identifier: Apache-2.0
"""KVAF grouping, cache geometry and production decode index selection."""

import ast
import importlib
import importlib.util
import logging
import sys
import unittest
from enum import Enum, auto
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from tests.kvaf_test_utils import load_sfa_selection

from . import test_adapter as helpers
from . import test_prefill as fixture

MODULE_PATH = Path(__file__).resolve().parents[3] / "vllm_ascend/distributed/kv_transfer/kvaf/layout.py"
SPEC = importlib.util.spec_from_file_location("kvaf_layout_under_test", MODULE_PATH)
layout = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = layout
SPEC.loader.exec_module(layout)

CONFIG_PACKAGE = ModuleType("kvaf_layout_config_under_test")
CONFIG_PACKAGE.__path__ = [str(MODULE_PATH.parent)]
sys.modules[CONFIG_PACKAGE.__name__] = CONFIG_PACKAGE
sys.modules[f"{CONFIG_PACKAGE.__name__}.layout"] = layout
CONFIG_SPEC = importlib.util.spec_from_file_location(
    f"{CONFIG_PACKAGE.__name__}.config", MODULE_PATH.with_name("config.py")
)
config_module = importlib.util.module_from_spec(CONFIG_SPEC)
sys.modules[CONFIG_SPEC.name] = config_module
CONFIG_SPEC.loader.exec_module(config_module)


def load_group_binders():
    # Execute the production binders without importing torch/CANN. Binding only
    # inspects host topology and tensor shape metadata before graph capture.
    nodes = []
    for filename, class_name, function_name in (
        ("layout.py", None, "bind_decode_index_groups"),
        ("cache_policy.py", "DecodeHotCache", "bind_second_layer_prefetch"),
    ):
        tree = ast.parse(MODULE_PATH.with_name(filename).read_text(encoding="utf-8"))
        body = tree.body
        if class_name is not None:
            body = next(node.body for node in body if isinstance(node, ast.ClassDef) and node.name == class_name)
        nodes.append(next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == function_name))
    namespace = {"TOPK": layout.TOPK, "logger": logging.getLogger(__name__)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<production KVAF group binders>", "exec"), namespace)
    return namespace["bind_decode_index_groups"], namespace["bind_second_layer_prefetch"]


def load_runner_initializer():
    path = MODULE_PATH.parents[3] / "worker/model_runner_v1.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    runner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NPUModelRunner")
    method = next(
        node
        for node in runner.body
        if isinstance(node, ast.FunctionDef) and node.name == "_initialize_kvaf_cache_state"
    )
    namespace = {"logger": Mock()}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["_initialize_kvaf_cache_state"]


def tensor(width, pointer, *, item_bytes=1, strides=None):
    return NS(
        shape=(8, 128, 1, width),
        dtype=f"int{item_bytes * 8}",
        device="npu:0",
        stride=lambda: strides or (128 * width, width, width, 1),
        element_size=lambda: item_bytes,
        data_ptr=lambda: pointer,
    )


def config(specs):
    return NS(kv_cache_groups=[NS(layer_names=list(specs), kv_cache_spec=NS(kv_cache_specs=specs))])


class TestKVAFLayout(unittest.TestCase):
    def test_physical_group_size_defaults_and_strict_validation(self):
        self.assertEqual(config_module.KVAFConfig().physical_group_size, 4)
        for width in (1, 4):
            with self.subTest(width=width):
                parsed = config_module.KVAFConfig.from_dict({"physical_group_size": width})
                self.assertEqual(parsed.physical_group_size, width)
                # Splitting physical storage must not implicitly enable index reuse.
                self.assertEqual(parsed.decode_index_share_group_size, 1)
        for width in (0, 2, -1, True, False, 1.0, 4.0, "1", None):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "physical_group_size"):
                config_module.KVAFConfig.from_dict({"physical_group_size": width})

    def test_full_glm_single_layer_storage_preserves_logical_groups_and_binds_prefetch(self):
        bind_logical, bind_prefetch = load_group_binders()
        expected_owners = [0, 1] + [2 + (i - 2) // 4 * 4 for i in range(2, 78)]
        expected_pairs = {layer: layer + 1 for start in range(2, 78, 4) for layer in range(start, start + 3)}
        for width, group_count in ((4, 21), (1, 78)):
            with self.subTest(physical_group_size=width):
                names = tuple(f"l{i}" for i in range(78))
                impls = [
                    NS(
                        skip_topk=i != owner,
                        runtime_has_indexer=i == owner,
                        indexer=NS(topk_tokens=layout.TOPK),
                        topk_indices_buffer=NS(ndim=2, shape=(12, layout.TOPK)),
                        kvaf_index_owner=None,
                    )
                    for i, owner in enumerate(expected_owners)
                ]
                context = {name: NS(impl=impl) for name, impl in zip(names, impls)}
                original_skip_topk = [impl.skip_topk for impl in impls]
                groups = layout.index_groups(names, context, group_size=width)
                self.assertEqual(len(groups), group_count)
                self.assertEqual(tuple(name for group in groups for name in group), names)
                self.assertEqual(groups[:2], (("l0",), ("l1",)))
                if width == 4:
                    self.assertEqual(groups, layout.index_groups(names, context))
                    self.assertEqual(groups[2], ("l2", "l3", "l4", "l5"))
                    self.assertEqual(groups[-1], ("l74", "l75", "l76", "l77"))
                else:
                    self.assertTrue(all(len(group) == 1 for group in groups))
                hot = NS(
                    group_sizes=tuple(len(group) for group in groups),
                    prefetch_targets={},
                    pool=NS(on_npu=False),
                )
                for physical, group in enumerate(groups):
                    for local, name in enumerate(group):
                        context[name].impl.kvaf_hot = (hot, physical)
                        context[name].impl.kvaf_group_offset = local
                bind_logical(enumerate(impls), 4)
                self.assertTrue(
                    all(impl.kvaf_index_owner is impls[owner] for impl, owner in zip(impls, expected_owners))
                )
                self.assertEqual([impl.skip_topk for impl in impls], original_skip_topk)
                bind_prefetch(hot, enumerate(impls), enabled=True)
                self.assertEqual(hot.prefetch_targets, expected_pairs if width == 1 else {})
                self.assertEqual(len(hot.prefetch_targets), 57 if width == 1 else 0)
                bind_prefetch(hot, enumerate(impls), enabled=False)
                self.assertEqual(hot.prefetch_targets, {})

    def test_runner_initializes_selected_physical_layout_and_excludes_draft_and_indexer(self):
        initialize = load_runner_initializer()
        for width, hbm_width in ((1, None), (4, None), (1, 4), (1, 1)):
            with self.subTest(physical_group_size=width, hbm_group_size=hbm_width):
                names = tuple(f"l{i}" for i in range(78))
                context = {name: NS(impl=NS(skip_topk=i >= 3 and (i - 2) % 4 != 0)) for i, name in enumerate(names)}
                specs = {name: NS(block_size=128) for name in names}
                # These must not affect physical grouping or token alignment.
                specs["draft"] = NS(block_size=4096)
                specs["indexer"] = NS(block_size=4096, sfa_dcp_replicated_indexer_size=1)
                runner = NS(
                    ascend_config=NS(
                        kvaf_config=config_module.KVAFConfig(
                            enabled=True,
                            build_dir="unused",
                            physical_group_size=width,
                            decode_index_share_group_size=4,
                            hbm_group_size=hbm_width,
                        )
                    ),
                    kvaf_cache_state=None,
                    kv_cache_spec=specs,
                    drafter=NS(attn_layer_names=("draft",)),
                    compilation_config=NS(static_forward_context=context),
                    model_config=NS(max_model_len=131072),
                    num_spec_tokens=3,
                    speculative_config=object(),
                    _num_drafter_query_tokens=lambda: 4,
                    max_num_reqs=16,
                    max_num_tokens=512,
                    device="npu:0",
                )
                expected_groups = (
                    tuple((name,) for name in names)
                    if width == 1
                    else (("l0",), ("l1",)) + tuple(tuple(names[start : start + 4]) for start in range(2, 78, 4))
                )
                state_factory = Mock(side_effect=lambda names, *args: NS(names=tuple(names), indices={}, nbytes=0))
                state_class = importlib.import_module(f"{CONFIG_PACKAGE.__name__}.state").DeviceCacheState
                state_factory.for_model = lambda *args, cls=state_class, factory=state_factory: cls.for_model.__func__(
                    factory, *args
                )
                policy_factory = Mock()
                policy_module = ModuleType("vllm_ascend.distributed.kv_transfer.kvaf.cache_policy")
                policy_module.TAIL = layout.TAIL
                policy_module.KVCachePolicy = policy_factory
                state_module = ModuleType("vllm_ascend.distributed.kv_transfer.kvaf.state")
                state_module.DeviceCacheState = state_factory
                with patch.dict(
                    sys.modules,
                    {
                        policy_module.__name__: policy_module,
                        state_module.__name__: state_module,
                        "vllm_ascend.distributed.kv_transfer.kvaf.layout": layout,
                    },
                ):
                    initialize(runner)
                    initialize(runner)  # Profiling can re-enter; allocation stays idempotent.
                state = runner.kvaf_cache_state
                self.assertEqual(state.groups, expected_groups)
                self.assertEqual(len(state.groups), 78 if width == 1 else 21)
                self.assertEqual(state.names, tuple(group[0] for group in expected_groups))
                self.assertEqual(
                    state.indices, {name: group_id for group_id, group in enumerate(expected_groups) for name in group}
                )
                self.assertEqual(runner.kvaf_target_layer_names, set(names))
                # 131072 + 3 speculative tokens rounds to 131200; 2048 guard tokens follow.
                state_factory.assert_called_once_with([group[0] for group in expected_groups], 17, 133248, "npu:0")
                policy_factory.assert_called_once_with(
                    state,
                    512,
                    131072,
                    group_sizes=[len(group) for group in expected_groups],
                    hot_tokens=8192,
                    fused_history=0,
                    tail_tokens=640,
                    put_interval_steps=32,
                    hbm_groups=(
                        ((0,), (1,)) + tuple(tuple(range(start, start + 4)) for start in range(2, 78, 4))
                        if width == 1 and hbm_width == 4
                        else tuple((i,) for i in range(len(expected_groups)))
                    ),
                )
                self.assertIs(state.policy, policy_factory.return_value)

    def test_single_layer_storage_preserves_partial_glm_tail(self):
        names = tuple(f"l{i}" for i in range(8))
        context = {name: NS(impl=NS(skip_topk=i not in (0, 1, 2, 6))) for i, name in enumerate(names)}
        self.assertEqual(
            layout.index_groups(names, context),
            (("l0",), ("l1",), ("l2", "l3", "l4", "l5"), ("l6",), ("l7",)),
        )
        self.assertEqual(layout.index_groups(names, context, group_size=1), tuple((name,) for name in names))

    def test_packed_target_shared_with_draft_is_recorded_once(self):
        spec = NS(block_size=128, page_size_bytes=128 * 640, cache_sparse_sfa_c8=True)
        cache = tensor(640, 4096)
        result = layout.describe_cache_layouts(
            {"target": (cache,), "draft_alias": (cache,)},
            config({"target": spec, "draft_alias": spec}),
            ("draft_alias",),
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].roles, ("draft", "target"))
        self.assertEqual(result[0].cache_kind, "main")
        self.assertEqual(result[0].layer_names, ("target", "draft_alias"))
        self.assertTrue(result[0].packed_c8)
        self.assertEqual(result[0].planes[0].token_bytes, 640)

    def test_indexer_keeps_key_and_scale_separate(self):
        spec = NS(block_size=128, page_size_bytes=128 * 132, sfa_dcp_replicated_indexer_size=1)
        result = layout.describe_cache_layouts(
            {"index": (tensor(128, 4096), tensor(1, 8192, item_bytes=4))}, config({"index": spec})
        )[0]
        self.assertEqual(result.roles, ("indexer",))
        self.assertEqual(result.cache_kind, "indexer")
        self.assertEqual([plane.token_bytes for plane in result.planes], [128, 4])
        self.assertEqual(sum(plane.page_bytes for plane in result.planes), result.page_bytes)

    def test_draft_indexer_retains_its_cache_kind(self):
        spec = NS(block_size=128, page_size_bytes=128 * 128, sfa_dcp_replicated_indexer_size=1)
        result = layout.describe_cache_layouts(
            {"draft_index": tensor(128, 4096)}, config({"draft_index": spec}), ("draft_index",)
        )[0]
        self.assertEqual(result.roles, ("draft",))
        self.assertEqual(result.cache_kind, "indexer")

    def test_noncontiguous_token_is_not_direct_readable(self):
        spec = NS(block_size=128, page_size_bytes=128 * 16)
        result = layout.describe_cache_layouts(
            {"target": tensor(16, 4096, strides=(4096, 32, 32, 2))}, config({"target": spec})
        )[0]
        self.assertFalse(result.planes[0].direct_token_read)
        self.assertIsNone(result.planes[0].token_bytes)
        self.assertEqual(result.planes[0].page_stride_bytes, 4096)

    def test_live_layer_spec_overrides_group(self):
        group_spec = NS(block_size=128, page_size_bytes=128 * 16)
        index_spec = NS(block_size=128, page_size_bytes=128 * 16, sfa_dcp_replicated_indexer_size=1)
        result = layout.describe_cache_layouts(
            {"index": tensor(16, 4096)}, config({"index": group_spec}), layer_specs={"index": index_spec}
        )[0]
        self.assertEqual(result.roles, ("indexer",))

    def test_shared_views_cannot_disagree_about_page_size(self):
        cache = tensor(16, 4096)
        specs = {name: NS(block_size=128, page_size_bytes=size) for name, size in (("a", 2048), ("b", 4096))}
        with self.assertRaisesRegex(ValueError, "incompatible specs"):
            layout.describe_cache_layouts({"a": cache, "b": cache}, config(specs))


sharing = importlib.import_module(f"{helpers.PACKAGE.__name__}.layout")
policy = importlib.import_module(f"{helpers.PACKAGE.__name__}.cache_policy")
TOPK = sharing.TOPK


class State(Enum):
    DecodeOnly = auto()
    SpecDecoding = auto()
    PrefillNoCache = auto()
    ChunkedPrefill = auto()


SFA = load_sfa_selection(torch, State)


class Indexer:
    topk_tokens = TOPK

    def __init__(self, layer):
        self.layer = layer
        self.writes = []
        self.selections = 0

    def __call__(self, hidden, q_c, k_hidden, metadata, *, compute_topk, attn_q_gather_handle):
        self.writes.append(k_hidden.clone())
        if not compute_topk:
            return None
        self.selections += 1
        # Rows represent different requests or speculative query positions.
        # Changing the input changes the selected positions on every step.
        return (hidden[:, :1].to(torch.int32) + self.layer).expand(-1, TOPK).unsqueeze(1).clone()


def layers(count, *, static_shared=(), shared_buffer=False, buffer_3d=False):
    buffer = torch.full((12, TOPK), -99, dtype=torch.int32)
    if buffer_3d:
        buffer = buffer.unsqueeze(1)
    result = []
    for layer in range(count):
        impl = SFA()
        impl.layer_name = f"model.layers.{layer}.self_attn.attn"
        impl._is_mtp_layer = False
        impl.skip_topk = layer in static_shared
        impl.has_indexer = not impl.skip_topk
        impl.indexer = Indexer(layer) if impl.has_indexer else None
        impl.topk_indices_buffer = buffer if shared_buffer else buffer.clone()
        impl.use_index_cache = impl.skip_topk or shared_buffer
        impl.kvaf_index_owner = None
        impl._get_indexer_attn_q_gather_handle = lambda metadata: None
        result.append(impl)
    return result


def select(impl, values, *, state=State.DecodeOnly, prefills=0, actual=None):
    hidden = torch.tensor(values).view(-1, 1)
    metadata = NS(num_actual_tokens=len(values) if actual is None else actual, num_prefills=prefills, attn_state=state)
    return impl._select_topk_indices(hidden, hidden, hidden, NS(), metadata, NS(topk_num_tokens=len(values)))


class TestDecodeIndexShare(unittest.TestCase):
    def test_groups_partial_tail_and_fresh_decode_steps(self):
        impls = layers(10)
        sharing.bind_decode_index_groups(list(reversed(list(enumerate(impls)))), 4)
        for values in ([10], [30], [51]):
            for layer, impl in enumerate(impls):
                selected = select(impl, values)
                self.assertEqual(selected[0, 0, 0], values[0] + layer // 4 * 4)
        self.assertEqual([impl.indexer.selections for impl in impls], [3, 0, 0, 0, 3, 0, 0, 0, 3, 0])
        self.assertEqual([len(impl.indexer.writes) for impl in impls], [3] * 10)
        self.assertTrue(all(not impl.skip_topk and not impl.skip_indexer_pre_process for impl in impls))

    def test_disabled_and_non_decode_keep_original_selection(self):
        for group_size, state, prefills in (
            (1, State.DecodeOnly, 0),
            (4, State.PrefillNoCache, 1),
            (4, State.ChunkedPrefill, 1),
            (4, State.DecodeOnly, 1),
        ):
            with self.subTest(group_size=group_size, state=state, prefills=prefills):
                impls = layers(4)
                sharing.bind_decode_index_groups(enumerate(impls), group_size)
                for layer, impl in enumerate(impls):
                    selected = select(impl, [10, 11], state=state, prefills=prefills)
                    self.assertEqual(selected[:, 0, 0].tolist(), [10 + layer, 11 + layer])
                self.assertEqual([impl.indexer.selections for impl in impls], [1] * 4)

    def test_decode_prefill_decode_refreshes_owner_and_keeps_follower_k(self):
        impls = layers(4)
        sharing.bind_decode_index_groups(enumerate(impls), 4)
        for state, prefills, values in (
            (State.DecodeOnly, 0, [3]),
            (State.ChunkedPrefill, 1, [8, 9]),
            (State.DecodeOnly, 0, [16]),
        ):
            for layer, impl in enumerate(impls):
                actual = select(impl, values, state=state, prefills=prefills)
                expected = torch.tensor(values) + (layer if prefills else 0)
                torch.testing.assert_close(actual[:, 0, 0], expected.to(torch.int32))
        self.assertEqual([impl.indexer.selections for impl in impls], [3, 1, 1, 1])
        for impl in impls:
            self.assertEqual(impl.indexer.writes[-1].flatten().tolist(), [16])

    def test_mtp_rows_padding_reordering_and_3d_model_buffer(self):
        for buffer_3d in (False, True):
            impls = layers(4, buffer_3d=buffer_3d)
            sharing.bind_decode_index_groups(enumerate(impls), 4)
            for values in ([10, 11, 12, 13, 20, 21, 22, 23, -1, -1, -1, -1], [41, 42, 43, 44]):
                for impl in impls:
                    selected = select(impl, values, state=State.SpecDecoding)
                    self.assertEqual(selected[:, 0, 0].tolist(), values)
            self.assertEqual([impl.indexer.selections for impl in impls], [2, 0, 0, 0])

    def test_native_shared_prefix_and_model_buffer_aliases(self):
        # FFSSSFSSS: leading full layer 0, owners 1 and 5. All model
        # layers may alias one TopK tensor, consumed in forward order.
        impls = layers(9, static_shared=(2, 3, 4, 6, 7, 8), shared_buffer=True)
        sharing.bind_decode_index_groups(enumerate(impls), 4)
        for state, prefills in ((State.DecodeOnly, 0), (State.ChunkedPrefill, 1)):
            values = []
            for impl in impls:
                values.append(int(select(impl, [10], state=state, prefills=prefills)[0, 0, 0]))
            self.assertEqual(values, [10, 11, 11, 11, 11, 15, 15, 15, 15])
        self.assertEqual(
            [impl.kvaf_index_owner.layer_name for impl in impls],
            [impls[i].layer_name for i in (0, 1, 1, 1, 1, 5, 5, 5, 5)],
        )

    def test_empty_rank_writes_k_without_topk(self):
        impls = layers(4)
        sharing.bind_decode_index_groups(enumerate(impls), 4)
        for impl in impls:
            select(impl, [], actual=0)
            self.assertEqual(impl.indexer.selections, 0)
            self.assertEqual(len(impl.indexer.writes), 1)

    def test_shared_logical_positions_fetch_each_layers_own_kv(self):
        impls = layers(4)
        sharing.bind_decode_index_groups(enumerate(impls), 4)
        for layer, impl in enumerate(impls):
            case = fixture.TestWindow()
            case.setUp()
            self.addCleanup(case.doCleanups)
            for start in range(0, 4096, 512):
                case.run_chunk([("a", start, 512, 4096)])
            case.run_chunk([("a", 4096, 4, 4096)])
            # Deliberately distinct DDR contents and HBM slots for every layer.
            for page in case.runtime.pages.values():
                page.add_(layer)
            owner = case.hot.owners["a"]
            token, slot = 1234, 3 + layer

            def produce(*args, case=case, owner=owner, token=token, slot=slot):
                args[3][owner, token] = slot
                args[14].fill_(1)
                args[15][0] = owner * case.hot.qcap + token // 128
                args[16][0] = token % 128 * 656
                args[17][0] = owner * case.hot.slot_capacity + slot

            case.hot.prepare_op = produce
            logical = select(impl, [token] * 4, state=State.SpecDecoding)
            mapped = case.hot.run(0, logical, NS(num_prefills=0, cum_query_lens=torch.tensor([4])))
            self.assertTrue(torch.all(logical == token))
            self.assertTrue(torch.all(mapped == slot))
            hbm = case.hot.hot[0].view(-1, 656)[owner * case.hot.slot_capacity + slot]
            self.assertTrue(torch.all(hbm == token % 127 + layer))
            self.assertEqual(case.runtime.get_counts[-1], 1)
        self.assertEqual([impl.indexer.selections for impl in impls], [1, 0, 0, 0])

    def test_bad_topology_is_rejected_before_binding(self):
        for indices in ([], [1, 2], [0, 2], [0, 0]):
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, "contiguous"):
                sharing.bind_decode_index_groups(zip(indices, layers(len(indices))), 4)
        for invalid in (None, torch.empty(4), torch.empty(4, 2, TOPK), torch.empty(4, TOPK - 1)):
            impls = layers(5)
            impls[4].topk_indices_buffer = invalid
            with self.subTest(buffer=invalid), self.assertRaisesRegex(ValueError, "TopK buffer"):
                sharing.bind_decode_index_groups(enumerate(impls), 4)
            self.assertTrue(all(impl.kvaf_index_owner is None for impl in impls))
        impls = layers(8, static_shared=(1, 2, 3, 4))
        with self.assertRaisesRegex(ValueError, "computing Indexer"):
            sharing.bind_decode_index_groups(enumerate(impls), 4)
        impls = layers(4)
        impls[2].indexer.topk_tokens = TOPK // 2
        with self.assertRaisesRegex(ValueError, "same TopK width"):
            sharing.bind_decode_index_groups(enumerate(impls), 4)

    def test_config_validation(self):
        for value in (1, 4):
            self.assertEqual(
                helpers.KVAFConfig.from_dict({"decode_index_share_group_size": value}).decode_index_share_group_size,
                value,
            )
        for value in (0, 2, -4, True, 4.0, "4", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "must be 1 or 4"):
                helpers.KVAFConfig.from_dict({"decode_index_share_group_size": value})

    def test_feedback_binding_preserves_physical_groups_and_excludes_draft(self):
        impls = layers(5)
        impls[4]._is_mtp_layer = True
        names = [impl.layer_name for impl in impls]
        context = {name: NS(impl=impl) for name, impl in zip(names, impls)}
        groups = [NS(layout=NS(layer_names=(name,))) for name in names]
        # Only the layer-name utility requires vLLM; use its expected result.
        utils = ModuleType("vllm.model_executor.models.utils")
        utils.extract_layer_index = lambda name: int(name.split(".")[2])
        manager = policy.CacheFeedbackManager.__new__(policy.CacheFeedbackManager)
        manager.writer = NS(groups=groups)
        manager.groups = [NS() for _ in groups]
        manager.policy = NS(bind_second_layer_prefetch=Mock())
        manager._bind_shared_plans = Mock()
        manager.decode_index_share_group_size = 4
        manager.decode_prefetch_second_layer = True
        with patch.dict("sys.modules", {utils.__name__: utils}):
            manager.bind(context)
        self.assertIsNone(impls[4].kvaf_index_owner)
        for layer, impl in enumerate(impls):
            self.assertEqual(impl.kvaf_hot, (manager.policy, layer))
            self.assertEqual(impl.kvaf_group_offset, 0)
        self.assertTrue(all(impl.kvaf_index_owner is impls[0] for impl in impls[:4]))
        manager.policy.bind_second_layer_prefetch.assert_called_once()
        self.assertTrue(manager.policy.bind_second_layer_prefetch.call_args.kwargs["enabled"])
        self.assertEqual(manager._bind_shared_plans.call_args.args[0], list(enumerate(impls[:4])))


if __name__ == "__main__":
    unittest.main()
