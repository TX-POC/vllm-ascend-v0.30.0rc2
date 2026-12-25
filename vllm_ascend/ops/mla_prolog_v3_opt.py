# SPDX-License-Identifier: Apache-2.0
"""Prefer the validated GLM MXFP8/C8 SplitN kernel on compatible SFA calls."""

import hashlib
import math
import platform
import sys
from functools import cache
from pathlib import Path

import torch
import torch_npu
from vllm.logger import logger

_INPUTS = (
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
)
_MODES = dict(
    weight_quant_mode=3,
    kv_cache_quant_mode=3,
    query_quant_mode=0,
    cache_mode="PA_BSND",
    ckvkr_repo_mode=1,
    quant_scale_repo_mode=1,
    query_norm_flag=True,
)
_DEFAULTS = dict(tile_size=128, qc_qr_scale=1.0, kc_scale=1.0)
_ALLOWED = set(_INPUTS).union(
    _MODES,
    _DEFAULTS,
    {
        "kv_cache",
        "kr_cache",
        "rmsnorm_epsilon_cq",
        "rmsnorm_epsilon_ckv",
        "k_nope_clip_alpha",
    },
)


@cache
def _report(route, reason):
    logger.info("MLA950 route=%s %s", route, reason)


def _dispatch(op, device, stock, **kw):
    def original(reason):
        _report("stock", reason)
        return stock(**kw)

    # Outside the opaque SFA op, keep symbolic/FakeTensor tracing on the registered stock path.
    if torch.compiler.is_compiling():
        return stock(**kw)
    if not _ALLOWED.issuperset(kw) or any(kw.get(k) != v for k, v in _MODES.items()):
        return original("policy")
    if kw.get("k_nope_clip_alpha") is not None or any(kw.get(k, v) != v for k, v in _DEFAULTS.items()):
        return original("attributes")
    x, kr, cache = kw["token_x"], kw["kr_cache"], kw["kv_cache"]
    if x.device.type != "npu" or x.device.index != device or x.ndim != 2 or x.shape[1] != 6144:
        return original("device or hidden size")
    rows = x.shape[0]
    if rows < 4 or rows > 128 or rows % 4:
        return original("T outside 4,8,...,128")
    if kr is None or kr.numel() or kr.dtype != torch.bfloat16 or kr.device != x.device:
        return original("KR cache")
    if any(kw.get(k) is None for k in _INPUTS):
        return original("missing tensor")
    eps = (kw.get("rmsnorm_epsilon_cq", 1e-5), kw.get("rmsnorm_epsilon_ckv", 1e-5))
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and 0 < v < 1 for v in eps):
        return original("epsilon")
    # [] is an explicit pre-launch rejection. Never catch a launch error and write KV twice.
    outputs = op([kw[k] for k in _INPUTS], cache, *eps)
    if not outputs:
        return original("unsupported shape, dtype, stride or NZ layout")
    q, rope, norm, scale = outputs
    _report("MlaPrologV3Opt", f"T={rows}")
    return q, rope, None, norm, scale


@cache
def library_path(root: Path) -> Path:
    """Only reuse a preflight result for the same sources and runtime ABI."""
    runtime = (
        platform.machine(),
        sys.implementation.cache_tag,
        torch.__version__,
        torch_npu.__version__,
        getattr(torch.version, "cann", None),
        torch._C._GLIBCXX_USE_CXX11_ABI,
    )
    digest = hashlib.sha256(repr(runtime).encode())
    kernel = root / "csrc/mla950"
    sources = [
        kernel / "prolog.asc",
        kernel / "bridge.cpp",
        kernel / "reuse.patch",
        *sorted((kernel / "vendor").rglob("*.h")),
        root / "scripts/mla950/build.sh",
        root / "scripts/mla950/preflight.py",
        Path(__file__).resolve(),
    ]
    for source in sources:
        digest.update(source.relative_to(root).as_posix().encode())
        digest.update(source.read_bytes())
    return root / "build/mla950" / digest.hexdigest() / "libmla950.so"


def supports_device(props):
    return (
        getattr(props, "name", "").startswith("Ascend950DT")
        and getattr(props, "cube_core_num", None) == 32
        and getattr(props, "vector_core_num", None) == 64
    )


@cache
def _load(path, device):
    props = torch.npu.get_device_properties(device)
    if not supports_device(props):
        raise RuntimeError(f"expected 950DT 32 AIC / 64 AIV, got {props}")
    torch.ops.load_library(path)
    return torch.ops.mla950.prolog.default


def select(path=None, *, require=False):
    """Use a verified build at model load. The isolated preflight passes an explicit candidate."""
    stock = torch_npu.npu_mla_prolog_v3
    try:
        if path is None:
            lib = library_path(Path(__file__).resolve().parents[2])
            if not lib.with_name("libmla950_kernel.so").is_file():
                raise OSError(f"missing MLA950 kernel next to {lib}")
        else:
            lib = Path(path)
        if not lib.is_absolute() or not lib.is_file():
            if path is None and not require:
                return stock
            raise OSError(f"expected absolute path to MLA950 library, got {lib}")
        resolved = str(lib.resolve(strict=True))
        device = torch.npu.current_device()
        op = _load(resolved, device)
    except (OSError, RuntimeError, AttributeError) as exc:
        if require:
            raise
        _report("stock", str(exc))
        return stock

    def reject(**kwargs):
        raise RuntimeError("preflight missed MlaPrologV3Opt")

    def run(**kwargs):
        return _dispatch(op, device, reject if require else stock, **kwargs)

    return run
