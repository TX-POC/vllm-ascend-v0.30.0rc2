# SPDX-License-Identifier: Apache-2.0
"""CPU routing and SFA call-contract tests. No vLLM runtime or NPU is required."""

from __future__ import annotations

import ast
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

SRC = Path(__file__).resolve().parents[3] / "vllm_ascend"
LIB = str(Path(__file__).resolve())  # Existing absolute file. The loader itself is mocked.
# Keep this independent of the adapter's input list. The kernel expects this specific pointer order.
ABI = [
    "token_x",
    "weight_dq",
    "weight_uq_qr",
    "weight_uk",
    "weight_dkv_kr",
    "rmsnorm_gamma_cq",
    "rmsnorm_gamma_ckv",
    "rope_sin",
    "rope_cos",
    "cache_index",
    "dequant_scale_x",
    "dequant_scale_w_dq",
    "dequant_scale_w_uq_qr",
    "dequant_scale_w_dkv_kr",
]


def load_source(relative):
    spec = importlib.util.spec_from_file_location("_test_" + Path(relative).stem, SRC / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sfa_methods(torch_npu, quant_type, config):
    """Run the actual weight setup and forward methods without importing the worker stack."""
    path = SRC / "attention/sfa_v1.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendSFAImpl")
    names = ("process_weights_after_loading", "_sfa_preprocess_prolog_v3")
    tree.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    scope = dict(
        torch=torch,
        torch_npu=torch_npu,
        get_ascend_config=lambda: config,
        AscendW8A8MXFP8DynamicLinearMethod=quant_type,
        PreprocessType=SimpleNamespace(PROLOG_V3="v3", NATIVE="native"),
        ACL_FORMAT_FRACTAL_ND=2,
        replace_parameter=lambda layer, name, value, **kw: setattr(layer, name, value),
    )
    exec(compile(tree, str(path), "exec"), scope)
    return tuple(scope[name] for name in names)


class TestMlaPrologV3Opt(unittest.TestCase):
    def setUp(self):
        self.stock = Mock()
        self.op = Mock()
        self.npu = SimpleNamespace(npu_mla_prolog_v3=self.stock, npu_format_cast=lambda weight, fmt: weight)
        with patch.dict(sys.modules, {"torch_npu": self.npu, "vllm.logger": SimpleNamespace(logger=Mock())}):
            self.adapter = load_source("ops/mla_prolog_v3_opt.py")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.adapter.__file__ = str(self.root / "vllm_ascend/ops/mla_prolog_v3_opt.py")
        self.link = self.root / "build/mla950/test/libmla950.so"
        self.link.parent.mkdir(parents=True)
        self.link.with_name("libmla950_kernel.so").touch()
        self.adapter.library_path = lambda root: self.link
        self.props = SimpleNamespace(name="Ascend950DT", cube_core_num=32, vector_core_num=64)
        self.loader = Mock()
        self.adapter.torch = SimpleNamespace(
            npu=SimpleNamespace(
                current_device=Mock(return_value=3), get_device_properties=Mock(return_value=self.props)
            ),
            compiler=SimpleNamespace(is_compiling=Mock(return_value=False)),
            ops=SimpleNamespace(
                load_library=self.loader, mla950=SimpleNamespace(prolog=SimpleNamespace(default=self.op))
            ),
            bfloat16=torch.bfloat16,
        )
        dev = SimpleNamespace(type="npu", index=3)
        self.x = SimpleNamespace(device=dev, ndim=2, shape=(128, 6144))
        self.kr = SimpleNamespace(device=dev, numel=lambda: 0, dtype=torch.bfloat16)
        self.cache = object()
        self.kw = {key: object() for key in ABI}
        self.kw.update(
            token_x=self.x,
            kv_cache=self.cache,
            kr_cache=self.kr,
            weight_quant_mode=3,
            kv_cache_quant_mode=3,
            query_quant_mode=0,
            cache_mode="PA_BSND",
            ckvkr_repo_mode=1,
            quant_scale_repo_mode=1,
            query_norm_flag=True,
        )

    def test_incomplete_build_does_not_load(self):
        self.link.symlink_to(LIB)
        self.link.with_name("libmla950_kernel.so").unlink()
        self.assertIs(self.adapter.select(), self.stock)
        self.loader.assert_not_called()

    def test_missing_or_broken_link_does_not_touch_runtime(self):
        self.assertIs(self.adapter.select(), self.stock)
        self.link.symlink_to("missing.so")
        self.assertIs(self.adapter.select(), self.stock)
        self.adapter.torch.npu.current_device.assert_not_called()
        self.adapter.torch.npu.get_device_properties.assert_not_called()
        self.loader.assert_not_called()

    def test_default_link_resolves_to_same_library_as_preflight(self):
        self.link.symlink_to(LIB)
        self.assertIsNot(self.adapter.select(), self.stock)
        self.assertIsNot(self.adapter.select(LIB, require=True), self.stock)
        self.loader.assert_called_once_with(LIB)

    def test_load_failure_falls_back_except_in_strict_preflight(self):
        for path in ("relative.so", LIB + ".missing"):
            with self.subTest(path=path):
                self.assertIs(self.adapter.select(path), self.stock)
                with self.assertRaises(OSError):
                    self.adapter.select(path, require=True)
        self.props.cube_core_num = 28
        self.assertIs(self.adapter.select(LIB), self.stock)
        with self.assertRaises(RuntimeError):
            self.adapter.select(LIB, require=True)
        self.loader.assert_not_called()
        self.props.cube_core_num = 32
        self.loader.side_effect = OSError("unresolved symbol")
        self.assertIs(self.adapter.select(LIB), self.stock)
        with self.assertRaisesRegex(OSError, "unresolved symbol"):
            self.adapter.select(LIB, require=True)

    def test_non_target_forwards_original_kwargs(self):
        run = self.adapter.select(LIB)
        inputs = [
            dict(query_norm_flag=False),
            dict(weight_quant_mode=2),
            dict(kv_cache_quant_mode=0),
            dict(cache_mode="ND"),
            dict(tile_size=64),
            dict(k_nope_clip_alpha=1),
            dict(kr_cache=None),
            dict(dequant_scale_x=None),
            dict(rmsnorm_epsilon_cq=float("nan")),
            dict(new_attribute=True),
            dict(token_x=torch.empty(4, 6144)),
        ]
        for rows, hidden in [(0, 6144), (1, 6144), (67, 6144), (132, 6144), (4, 7168)]:
            inputs.append(dict(token_x=SimpleNamespace(device=self.x.device, shape=(rows, hidden), ndim=2)))
        for overrides in inputs:
            with self.subTest(fields=overrides.keys()):
                kw = self.kw | overrides
                self.stock.reset_mock()
                self.assertIs(run(**kw), self.stock.return_value)
                self.stock.assert_called_once_with(**kw)
        self.adapter.torch.compiler.is_compiling.return_value = True
        self.assertIs(run(**self.kw), self.stock.return_value)
        self.op.assert_not_called()

    def test_native_rejection_and_strict_preflight(self):
        self.op.return_value = []
        self.assertIs(self.adapter.select(LIB)(**self.kw), self.stock.return_value)
        self.stock.assert_called_once_with(**self.kw)
        self.stock.reset_mock()
        strict = self.adapter.select(LIB, require=True)
        with self.assertRaisesRegex(RuntimeError, "preflight"):
            strict(**self.kw)
        with self.assertRaisesRegex(RuntimeError, "preflight"):
            strict(**(self.kw | {"query_norm_flag": False}))
        self.stock.assert_not_called()
        self.loader.assert_called_once_with(LIB)

    def test_launch_failure_must_not_repeat_kv_write(self):
        self.op.side_effect = RuntimeError("launch failed after enqueue")
        with self.assertRaisesRegex(RuntimeError, "after enqueue"):
            self.adapter.select(LIB)(**self.kw)
        self.op.assert_called_once()
        self.stock.assert_not_called()

    def test_target_abi_and_fresh_arguments(self):
        run = self.adapter.select(LIB)
        self.op.return_value = [object() for _ in range(4)]
        q, r, norm, scale = self.op.return_value
        for rows in (4, 64, 68, 112, 128):
            self.x.shape = (rows, 6144)
            kw = self.kw | dict(cache_index=object(), kv_cache=object(), rmsnorm_epsilon_ckv=1e-6)
            self.assertEqual(run(**kw), (q, r, None, norm, scale))
            self.op.assert_called_with([kw[k] for k in ABI], kw["kv_cache"], 1e-5, 1e-6)
        self.stock.assert_not_called()

    def test_sfa_weight_setup_and_model_call(self):
        mx = object()
        config = SimpleNamespace(enable_mla_prolog_v3_opt=False)
        prepare, forward = sfa_methods(self.npu, mx, config)
        imports = {"vllm_ascend.ops.mla_prolog_v3_opt": self.adapter}
        hidden = torch.empty(128, 6144, dtype=torch.bfloat16)
        sin, cos = torch.empty(128, 64), torch.empty(128, 64)
        slots = torch.arange(128, dtype=torch.int32)
        slots[-1] = -1  # Padded graph row.
        self.npu.npu_dynamic_mx_quant = Mock(return_value=(self.x, torch.empty(128, 192, dtype=torch.uint8)))
        q, r, norm, scale = (torch.empty(128, width) for width in (64 * 512, 64 * 64, 2048, 64))
        self.op.return_value = [q, r, norm, scale]
        self.stock.return_value = (q, r, None, norm, scale)
        self.link.symlink_to(LIB)
        for enabled in (False, True):
            config.enable_mla_prolog_v3_opt = enabled
            layer = SimpleNamespace(
                kv_b_proj=SimpleNamespace(weight=torch.empty(64 * (192 + 128), 512, device="meta")),
                kv_lora_rank=512,
                q_lora_rank=2048,
                local_num_heads=64,
                qk_nope_head_dim=192,
                qk_rope_head_dim=64,
                v_head_dim=128,
                rl_weight_update_enabled=True,
                _init_oproj_prefetch=Mock(),
                _resolve_preprocess_type=lambda dtype: "v3",
                _quant_type=mx,
                enable_sparse_sfa_c8=True,
                has_indexer=True,
                indexer=Mock(),
                q_a_layernorm=SimpleNamespace(weight=torch.empty(2048), variance_epsilon=1e-6),
                kv_a_layernorm=SimpleNamespace(weight=torch.empty(512), variance_epsilon=1e-5),
                weight_dq=object(),
                weight_uq_qr=object(),
                weight_dkv_kr=object(),
                weight_dq_scale=torch.empty(2048, 192, dtype=torch.uint8),
                weight_uq_qr_scale=torch.empty(16384, 64, dtype=torch.uint8),
                weight_dkv_kr_scale=torch.empty(576, 192, dtype=torch.uint8),
                sfa_qsfa_tile_size=128,
                sfa_qsfa_k_nope_clip_alpha=None,
                sfa_qsfa_kr_cache_dummy=self.kr,
            )
            with (
                patch.dict(sys.modules, imports),
                patch.object(self.adapter, "select", wraps=self.adapter.select) as select,
            ):
                prepare(layer, torch.float32)
                layer._init_oproj_prefetch.assert_called_once_with()
                self.assertEqual(select.call_count, int(enabled))
            self.stock.reset_mock()
            out, qn, qr, (qc, scales) = forward(layer, hidden, (self.cache,), cos, sin, slots)
            self.assertIs(out, hidden)
            for actual, expected, shape in (
                (qn, q, (128, 64, 512)),
                (qr, r, (128, 64, 64)),
                (qc, norm, (128, 2048)),
                (scales, scale, (128, 64)),
            ):
                self.assertEqual(actual.shape, shape)
                self.assertEqual(actual.data_ptr(), expected.data_ptr())
            if not enabled:
                self.stock.assert_called_once()
                self.loader.assert_not_called()
                self.op.assert_not_called()
                continue
            self.stock.assert_not_called()
            self.loader.assert_called_once_with(LIB)
            self.op.assert_called_once()
            values, cache, eps_q, eps_kv = self.op.call_args.args
            self.assertIs(cache, self.cache)
            self.assertEqual((eps_q, eps_kv), (1e-6, 1e-5))
            self.assertIs(values[3], layer.W_UK_T)
            self.assertEqual(values[7].data_ptr(), sin.data_ptr())
            self.assertEqual(values[8].data_ptr(), cos.data_ptr())
            torch.testing.assert_close(values[9], slots.long())
            self.assertEqual(values[10].shape, (128, 192))
            self.assertTrue(all(s.dtype == torch.float8_e8m0fnu for s in values[10:]))
            # Turn off the optimization while leaving the library present and already loaded.
            config.enable_mla_prolog_v3_opt = False
            with patch.dict(sys.modules, imports):
                prepare(layer, torch.float32)
            forward(layer, hidden, (self.cache,), cos, sin, slots)
            self.stock.assert_called_once()
            self.op.assert_called_once()


if __name__ == "__main__":
    unittest.main()
