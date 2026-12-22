"""DeepGEMM-Ascend MegaMoe adapter (full takeover) for vllm-ascend v0.30.0rc2.

Activation:
- env VLLM_ASCEND_ENABLE_DG_MEGAMOE=1 turns the adapter on (default off).
- When on, every fused-MoE call that would take the CANN MegaMoe path
  (``_EXTRA_CTX.use_mega_moe`` -- i.e. ``enable_fused_mc2=2`` -> internal 1, on a
  w4a4_mxfp4 quant scheme that provides ``get_deepgemm_mega_moe_weights``) is
  taken over by DeepGEMM MegaMoe, independent of the batch size; other quant
  schemes and models keep the CANN MegaMoe path.
- DeepGEMM build: ``bash scripts/install_dg_megamoe.sh`` clones the pinned
  DeepGEMM-Ascend into ``<repo>/third_party/DeepGEMM-Ascend`` and builds it;
  that checkout is put on sys.path ahead of any installed deep_gemm
  (``VLLM_ASCEND_DG_MEGAMOE_DIR`` overrides the path).

Kernel mode (low latency vs high throughput). ``low_latency`` is a per-call
argument of ``deep_gemm.{fp8_fp4,fp4_fp4}_mega_moe`` that selects a JIT kernel variant;
DeepGEMM requires every rank in the group to pass the same value and
``low_latency=True`` needs <= 4096 tokens per rank with unique experts per token
(16 fast source slots per expert). Modes, from VLLM_ASCEND_DG_MEGAMOE_LOW_LATENCY:
- "adaptive" (single-node prefill+decode): per forward, decode-sized batches
  (max tokens across DP <= VLLM_ASCEND_DG_MEGAMOE_ADAPTIVE_MAX_TOKENS, default
  1024) run the low-latency kernel, prefill-sized batches the high-throughput
  kernel. Uses the DP-synced token count so all ranks agree.
- "1": force low latency; "0": force high throughput.
- "auto" (default when the env var is unset, upstream rule): decode node
  (kv_consumer / DecodeBenchConnector) and T_max <=
  VLLM_ASCEND_DG_MEGAMOE_LL_TOKEN_LIMIT (default 4096) -> low latency, else
  high throughput -- on a single node (no PD split) this is always high
  throughput, i.e. P nodes get high throughput and D nodes low latency.
- Activations are quantized BF16 -> FP8 E4M3 with E8M0/32 scales, packed into
  DG's x_sf layout; weights come pre-transformed from the quant method
  (get_deepgemm_mega_moe_weights).

Operand pair (VLLM_ASCEND_DG_MEGAMOE_MMA_TYPE, default "fp4xfp4"):
- "fp4xfp4" (default): W4A4 native, packed FP4 activations x FP4 weights ->
  deep_gemm.fp4_fp4_mega_moe with SymmBuffer(mma_type="fp4xfp4") and weights
  transformed with native_fp4=True in w4a4_mxfp4.process_weights_after_loading.
  Requires the DeepGEMM build with fp4_fp4_mega_moe. The three pieces (weight
  transform, SymmBuffer mma_type, kernel entry) all read the same env var.
- "fp8xfp4": W4A8, FP8 activations x FP4 weights -> deep_gemm.fp8_fp4_mega_moe
  (the original path, untouched); needs the stock DeepGEMM build.

SF packing: "lo_even" (low byte = first 32-group) == little-endian int16
bit-view of the [T, H/64, 2] uint8 scale bytes; bit-identical, no extra kernels.
"""

import importlib.util
import logging
import os
import sys
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

# <repo>/vllm_ascend/ops/fused_moe/dg_mega_moe.py -> <repo>
_REPO_ROOT = Path(__file__).resolve().parents[3]
_THIRD_PARTY_DG = _REPO_ROOT / "third_party" / "DeepGEMM-Ascend"
_DG_BISHENG_COMPAT_INCLUDE = (
    _REPO_ROOT / "third_party" / "deepgemm_build_deps" / "bisheng_compat_include")

DG_LL_TOKEN_LIMIT = int(os.environ.get("VLLM_ASCEND_DG_MEGAMOE_LL_TOKEN_LIMIT", "4096"))
# adaptive 模式下判定“decode 批次”的 token 上界（跨 DP 的每 rank 最大 token 数）。
# 必须 <= DG_LL_TOKEN_LIMIT（kernel 的 low_latency 硬约束：num_tokens <= 4096）。
DG_LL_ADAPTIVE_MAX_TOKENS = int(
    os.environ.get("VLLM_ASCEND_DG_MEGAMOE_ADAPTIVE_MAX_TOKENS", "1024"))


def dg_megamoe_mma_type() -> str:
    """Kernel operand pair selected by VLLM_ASCEND_DG_MEGAMOE_MMA_TYPE.

    - "fp4xfp4" (default): W4A4 native, packed FP4 activations x FP4 weights, calls
      deep_gemm.fp4_fp4_mega_moe with weights transformed with
      native_fp4=True and SymmBuffer(mma_type="fp4xfp4"). Needs the DeepGEMM
      build that ships fp4_fp4_mega_moe (i.e. the one built by
      csrc/moe/deepgemm_mega_moe/build.sh).
    - "fp8xfp4": W4A8, FP8 E4M3 activations x FP4 weights, calls
      deep_gemm.fp8_fp4_mega_moe with fp8xfp4 weights/SymmBuffer. Needs only the
      stock DeepGEMM build with fp8_fp4_mega_moe.
    """
    raw = os.environ.get("VLLM_ASCEND_DG_MEGAMOE_MMA_TYPE", "fp4xfp4").strip().lower()
    if raw in ("fp8xfp4", "fp8_fp4", "fp8", "w4a8"):
        return "fp8xfp4"
    return "fp4xfp4"


def dg_megamoe_native_fp4() -> bool:
    return dg_megamoe_mma_type() == "fp4xfp4"


def dg_low_latency_mode() -> str:
    return os.environ.get("VLLM_ASCEND_DG_MEGAMOE_LOW_LATENCY", "auto").strip().lower()


def dg_adaptive_low_latency_enabled() -> bool:
    return dg_low_latency_mode() in ("adaptive", "per-batch", "per_batch")


def dg_decode_only_node() -> bool:
    """PD 分离下本节点是否为 decode（kv_consumer / DecodeBenchConnector）。

    判定口径对齐 vllm_ascend 自带的 ``_is_decode_only_node()``（见 ascend_forward_context.py），
    但不要求 ``recompute_scheduler_enable``：任何 kv_consumer（或 decode bench）节点都算 decode 节点。
    取不到配置（单机部署 / 非 PD / kv_role 为 kv_both）时按 prefill（False）处理。
    """
    try:
        from vllm.config import get_current_vllm_config

        transfer = getattr(get_current_vllm_config(), "kv_transfer_config", None)
        if transfer is None:
            return False
        if getattr(transfer, "kv_connector", None) == "DecodeBenchConnector":
            return True
        kv_role = getattr(transfer, "kv_role", None)
        if kv_role is not None:
            return kv_role == "kv_consumer"
        return bool(
            getattr(transfer, "is_kv_consumer", False)
            and not getattr(transfer, "is_kv_producer", False)
        )
    except Exception:  # 配置未就绪/非 PD 部署
        return False


def dg_resolve_low_latency(max_tokens: int) -> bool:
    """低时延 or 高吞吐：按节点角色 + 注册容量决定，不用当前 token 数。

    ``max_tokens`` 是 SymmBuffer 的 T_max（每 rank 容量）。decode 节点恒走低时延；
    prefill 节点 / 单机恒走高吞吐。容量用 ``<=`` 比较：T_max 取不到时回退 4096，
    与低时延 kernel 的硬上限相等，应仍然算「放得下」。
    """
    forced = os.environ.get("VLLM_ASCEND_DG_MEGAMOE_LOW_LATENCY", "auto").strip().lower()
    if forced in ("1", "true", "yes", "on"):
        return True
    if forced in ("0", "false", "no", "off"):
        return False
    return dg_decode_only_node() and max_tokens <= DG_LL_TOKEN_LIMIT


def dg_megamoe_source_dir() -> str | None:
    """Which DeepGEMM-Ascend checkout to import, or None for the ambient one.

    Order: VLLM_ASCEND_DG_MEGAMOE_DIR (explicit) -> <repo>/third_party/DeepGEMM-Ascend
    (built by scripts/install_dg_megamoe.sh) -> whatever ``import deep_gemm``
    already resolves to (an image-installed build). The installed checkout goes
    first so a stale deep_gemm in site-packages cannot shadow it.
    """
    explicit = os.environ.get("VLLM_ASCEND_DG_MEGAMOE_DIR", "").strip()
    if explicit:
        return explicit
    if (_THIRD_PARTY_DG / "deep_gemm" / "__init__.py").is_file():
        return str(_THIRD_PARTY_DG)
    return None


def dg_megamoe_ensure_bisheng_compat() -> None:
    """Put the bisheng/libstdc++ compat header (written by install_dg_megamoe.sh) on CPATH.

    DeepGEMM JIT-compiles its Ascend kernels with CANN's bisheng (clang 15), which
    cannot parse the openEuler gcc-12 bits/stl_pair.h shipped by current images.
    csrc/moe/deepgemm_mega_moe/build.sh derives a guarded copy into
    third_party/deepgemm_build_deps/bisheng_compat_include; prepend it to CPATH so
    the bisheng subprocesses find it (the added guard is always true for gcc, so
    the header stays equivalent there). No-op when the header was not generated.
    """
    compat = _DG_BISHENG_COMPAT_INCLUDE / "bits" / "stl_pair.h"
    if not compat.is_file():
        return
    entry = str(_DG_BISHENG_COMPAT_INCLUDE)
    parts = [p for p in os.environ.get("CPATH", "").split(os.pathsep) if p]
    if entry not in parts:
        os.environ["CPATH"] = os.pathsep.join([entry, *parts])
        logger.info("DG MegaMoe: CPATH += %s (bisheng/libstdc++ compat header)", entry)


def dg_megamoe_ensure_import_path() -> None:
    dg_megamoe_ensure_bisheng_compat()
    path = dg_megamoe_source_dir()
    if path and path not in sys.path:
        sys.path.insert(0, path)
        importlib.invalidate_caches()


def dg_megamoe_enabled() -> bool:
    if os.environ.get("VLLM_ASCEND_ENABLE_DG_MEGAMOE", "0") != "1":
        return False
    dg_megamoe_ensure_import_path()
    return importlib.util.find_spec("deep_gemm") is not None


class DgMegaMoeSession:
    """Owns the DeepGEMM SymmBuffer and the per-forward DG MegaMoe call."""

    def __init__(self, moe_config, token_dispatcher):
        dg_megamoe_ensure_import_path()
        import deep_gemm

        # DeepGEMM-Ascend exposes the MegaMoe entry points under the ``mega``
        # submodule in the bundled 0.1.6 build, while other builds re-export them
        # at top level. Resolve either layout once so the call sites below stay
        # simple.
        try:
            from deep_gemm import mega as _dg_mega  # type: ignore[attr-defined]

            for _name in ("SymmBuffer", "fp8_fp4_mega_moe", "fp4_fp4_mega_moe",
                          "transform_weights_for_mega_moe"):
                if not hasattr(deep_gemm, _name) and hasattr(_dg_mega, _name):
                    setattr(deep_gemm, _name, getattr(_dg_mega, _name))
        except Exception:
            pass

        self.deep_gemm = deep_gemm
        self._mma_type = dg_megamoe_mma_type()
        self._native_fp4 = self._mma_type == "fp4xfp4"
        # Select the MegaMoE entry point once; the fp8_fp4 path is the default
        # and behaves exactly as before.
        self._mega_moe_fn = getattr(
            deep_gemm, "fp4_fp4_mega_moe" if self._native_fp4 else "fp8_fp4_mega_moe")
        self.moe_config = moe_config
        self.token_dispatcher = token_dispatcher
        self.num_experts = moe_config.num_experts
        self.num_topk = moe_config.experts_per_token
        self.hidden = moe_config.hidden_dim
        self.intermediate = moe_config.intermediate_size_per_partition
        self.ep_world_size = int(getattr(token_dispatcher, "ep_world_size", 8) or 8)
        self.num_local_experts = max(1, self.num_experts // self.ep_world_size)
        clamp = float(moe_config.swiglu_limit or 0.0)
        # Match the CANN MegaMoe path: models without swiglu_limit (e.g. GLM)
        # get no clamp (None -> the kernel keeps its infinity() default) instead
        # of a hard-coded 7.0 cutoff.
        self.activation_clamp = (
            torch.tensor(clamp, dtype=torch.bfloat16, device="cpu").item() if clamp > 0 else None
        )
        self._symm_buffer = None
        self._max_tokens = 0
        self.last_expert_tokens = None
        self._low_latency = None       # 固定模式：ensure_buffer 后由容量+角色决定；adaptive 时为 None
        self._ll_adaptive = dg_adaptive_low_latency_enabled()
        self._ll_logged = None         # adaptive 下上一次选的 kernel（避免刷日志）
        self._ll_no_digest_logged = False  # adaptive 下缺 num_tokens_across_dp 的 warning（只打一次）
        self._ll_kwarg_ok = None       # kernel 是否接受 low_latency 参数（首次调用探测）
        # SF packing (confirmed from DG tests/test_mega_moe.py make_npu_fp8):
        # U8 [T, H/32] viewed as int16 [T, H/64] -> low byte = first 32-group.
        self._sf_pack_mode = "lo_even"

    def _rank_invariant_max_tokens(self) -> int:
        cap = int(getattr(self.token_dispatcher, "max_num_tokens_per_rank", 0) or 0)
        if cap <= 0:
            cap = int(os.environ.get("VLLM_ASCEND_DG_MEGAMOE_MAX_TOKENS", "4096"))
        return cap

    def ensure_buffer(self):
        if self._symm_buffer is not None:
            return
        from vllm_ascend.distributed.parallel_state import get_mc2_group

        group = get_mc2_group().device_group
        t_max = self._rank_invariant_max_tokens()
        logger.info(
            "[dg-megamoe] SymmBuffer alloc: T_max=%d E=%d K=%d H=%d I=%d shared=0 mma_type=%s",
            t_max, self.num_experts, self.num_topk, self.hidden, self.intermediate,
            self._mma_type)
        symm_kwargs = {"mma_type": self._mma_type} if self._native_fp4 else {}
        self._symm_buffer = self.deep_gemm.SymmBuffer(
            group, self.num_experts, t_max, self.num_topk, self.hidden, self.intermediate,
            num_shared_experts=0, **symm_kwargs)
        self._max_tokens = t_max
        if not self._ll_adaptive:
            self._low_latency = dg_resolve_low_latency(t_max)
        logger.info(
            "[dg-megamoe] mode=%s (decode_node=%s, T_max=%d, ll_limit=%d, "
            "adaptive_max_tokens=%d, env=%s, mma=%s)",
            "adaptive" if self._ll_adaptive
            else ("low_latency" if self._low_latency else "high_throughput"),
            dg_decode_only_node(), t_max, DG_LL_TOKEN_LIMIT, DG_LL_ADAPTIVE_MAX_TOKENS,
            dg_low_latency_mode(), self._mma_type)

    def quantize_hidden(self, hidden: torch.Tensor):
        """BF16 -> MX quantized activation + E8M0/32 scales packed into DG x_sf (int16).

        - fp4xfp4 (default, native FP4): packed FP4, q is uint8 [T, H/2] viewed as
          int8 to match the int8 x buffer of a fp4xfp4 SymmBuffer.
        - fp8xfp4: FP8 E4M3, q is [T, H] fp8_e4m3fn.
        Both return scales as int16 pairs [T, H/64] (npu_dynamic_mx_quant
        already returns uint8 scales laid out as [T, H/64, 2]).
        """
        import torch_npu

        if self._native_fp4:
            q, s = torch_npu.npu_dynamic_mx_quant(
                hidden, dst_type=torch_npu.float4_e2m1fn_x2)
            q = q.view(torch.int8)
        else:
            q, s = torch_npu.npu_dynamic_mx_quant(hidden, dst_type=torch_npu.float8_e4m3fn)
        t = q.shape[0]
        # s is a 1-byte dtype, last dim 2 (the byte pair of one 64-group block).
        # "lo_even" packing is exactly a little-endian int16 bit-view of those
        # bytes -> zero device kernels (was 7 tiny torch ops + one cast per MoE
        # call: LeftShift/BitwiseOr/StridedSlice..., ~43 us per call).
        if self._sf_pack_mode == "lo_even" and s.shape[-1] == 2 and s.element_size() == 1:
            # view(torch.int16) yields [T, H/64, 1]; flatten the trailing 1.
            packed = s.contiguous().view(torch.int16).reshape(t, -1)
        else:
            s2 = s.reshape(t, -1, 2).to(torch.int16)
            lo, hi = s2[:, :, 0], s2[:, :, 1]
            if self._sf_pack_mode == "lo_even":
                packed = lo | (hi << 8)
            else:
                packed = hi | (lo << 8)
        return q, packed.contiguous()

    def forward(self, hidden: torch.Tensor, topk_ids: torch.Tensor,
                topk_weights: torch.Tensor, weights):
        self.ensure_buffer()
        buf = self._symm_buffer
        num_tokens = hidden.shape[0]
        if num_tokens > self._max_tokens:
            raise ValueError(
                f"[dg-megamoe] num_tokens {num_tokens} > buffer capacity {self._max_tokens}; "
                "raise VLLM_ASCEND_DG_MEGAMOE_MAX_TOKENS or lower prefill chunk.")

        q, sf = self.quantize_hidden(hidden)
        buf.x[:num_tokens].copy_(q)
        buf.x_sf[:num_tokens].copy_(sf)
        buf.topk_idx[:num_tokens].copy_(topk_ids.to(torch.int64))
        buf.topk_weights[:num_tokens].copy_(topk_weights.to(torch.float32))

        y = torch.empty_like(hidden)
        stats = torch.zeros(self.num_local_experts, dtype=torch.int32, device=hidden.device)
        low_latency = self._adaptive_low_latency() if self._ll_adaptive else bool(self._low_latency)
        kwargs = self._low_latency_kwargs(low_latency)
        self._mega_moe_fn(
            y, weights.w1, weights.w2, buf,
            cumulative_local_expert_recv_stats=stats,
            activation_clamp=self.activation_clamp,
            **kwargs)
        self.last_expert_tokens = stats
        return y

    def _adaptive_low_latency(self) -> bool:
        """adaptive: 按跨 DP 的最大 token 数选 kernel，保证同 group 各 rank 一致。

        DG 要求同 group 所有 rank 传同一个 low_latency；DP 下各 rank 的 token 数
        可能不同（相位也可能不同），所以不能看本 rank 的 hidden.shape[0]，要看 DP
        同步后的 num_tokens_across_dp（CPU tensor，读取无设备同步开销）。
        没有该摘要的路径（启动期 profile_run / graph capture 的 dummy forward 等）
        一律取高吞吐——它是一个与 token 数无关的常量，全 group 必然同值。
        """
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        tokens_across_dp = getattr(_EXTRA_CTX, "num_tokens_across_dp", None)
        limit = min(DG_LL_ADAPTIVE_MAX_TOKENS, DG_LL_TOKEN_LIMIT)
        if tokens_across_dp is None:
            max_tokens = -1
            low_latency = False
            if not self._ll_no_digest_logged:
                self._ll_no_digest_logged = True
                logger.warning(
                    "[dg-megamoe] adaptive: num_tokens_across_dp missing "
                    "(startup dummy forward?) -> high_throughput")
        else:
            max_tokens = int(tokens_across_dp.max().item())
            low_latency = max_tokens <= limit
        if low_latency != self._ll_logged:
            self._ll_logged = low_latency
            logger.info(
                "[dg-megamoe] adaptive kernel -> %s (max_tokens_across_dp=%s, limit=%d)",
                "low_latency" if low_latency else "high_throughput",
                str(max_tokens) if max_tokens >= 0 else "n/a", limit)
        return low_latency

    def _low_latency_kwargs(self, low_latency: bool) -> dict:
        """把 low_latency 传给 deep_gemm，试着探测它是否接受这个 kwarg。"""
        if self._ll_kwarg_ok is None:
            import inspect

            try:
                params = inspect.signature(self._mega_moe_fn).parameters
                self._ll_kwarg_ok = "low_latency" in params
            except (TypeError, ValueError):
                self._ll_kwarg_ok = False
            if not self._ll_kwarg_ok:
                logger.warning(
                    "[dg-megamoe] 当前 deep_gemm 的 %s 不接受 low_latency，"
                    "回退 kernels 默认模式；需要支持 LL 的 DeepGEMM 版本。",
                    self._mma_type.replace("x", "_") + "_mega_moe")
            else:
                logger.info("[dg-megamoe] kernel accepts low_latency (%s)", self._mma_type)
        if not self._ll_kwarg_ok:
            return {}
        return {"low_latency": bool(low_latency)}

class DgWeights:
    """(transformed_l1, transformed_l2) carrier for deep_gemm.fp8_fp4_mega_moe."""

    __slots__ = ("w1", "w2")

    def __init__(self, w1, w2):
        self.w1 = w1
        self.w2 = w2
