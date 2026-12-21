#!/usr/bin/env python3
"""DeepGEMM MegaMoE 单算子验证（EP=N）。

对比对象：一份与 kernel 等价的 bf16 稠密参考实现——它按
`deep_gemm/include/deep_gemm/simd/mega_moe.hpp` 的源码复刻了每一步量化：
  1. 输入激活 x：调用与 kernel 相同来源的 `torch_npu.npu_dynamic_mx_quant`
     （`--mma-type fp8xfp4` -> FP8 E4M3；`fp4xfp4` -> MXFP4），再按 E8M0/32 反量化；
  2. GMM1 输出先落 BF16（`vf_swiglu_quant` 的 input 是 `bfloat16_t`），再 clamp + SwiGLU；
  3. SwiGLU 结果乘 route weight 后按 kernel 的 E8M0 公式量化到 e4m3（fp8 路径）
     或先过 BF16 再 e2m1 RNA（fp4 路径）；
  4. GMM2 FP32 累加，输出 BF16。

判据（任一不满足即 FAIL）：
  1. per-rank relative RMSE < 1%
  2. cosine similarity > 0.999
  3. 输出非有限值计数 == 0
  4. 同一输入重复 N 次，输出逐位一致（SDC 检查，CRC）

用法：
  torchrun --nproc_per_node=4 validate_mega_moe.py \\
      --experts 384 --hidden 5120 --intermediate 2304 --topk 6 --tokens 2048 --repeats 3
  torchrun --nproc_per_node=1 validate_mega_moe.py --mma-type fp4xfp4 \\
      --experts 8 --hidden 5120 --intermediate 2304 --topk 2 --tokens 64
  # 指定 kernel 版本（默认不传，由 deep_gemm 自行决定）；--low-latency 0/1
  torchrun --nproc_per_node=1 validate_mega_moe.py --mma-type fp8xfp4 --low-latency 1 ...
"""
import argparse
import json
import os
import zlib

import torch
import torch_npu
import torch.distributed as dist

import deep_gemm

# E2M1 (fp4) 码表：0..15 -> 值
FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)
EXP_MASK = 0x7F800000
INV_BIAS = 0x7F000000


def unpack_fp4(packed_u8):
    """[.., K/2] uint8 -> [.., K] float32（低 nibble 在前）。"""
    lo = (packed_u8 & 0x0F).to(torch.long)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
    lut = FP4_LUT.to(packed_u8.device)
    out = torch.stack((lut[lo], lut[hi]), dim=-1)          # [..., K/2, 2]
    return out.reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] * 2)


def dequant_weights(w_packed, w_sf_u8):
    """[E, M, K/2] int8 + [E, M, K/32] uint8(E8M0) -> [E, M, K] bf16"""
    vals = unpack_fp4(w_packed.view(torch.uint8))
    scale = torch.pow(2.0, w_sf_u8.to(torch.float32) - 127.0)  # E8M0
    scale = scale.repeat_interleave(32, dim=-1)
    return (vals * scale).to(torch.bfloat16)


def mx_quant_dequant(x2d, fp4):
    """[M, K] bf16 -> 量化再反量化（与 kernel 输入同一来源的 npu_dynamic_mx_quant）"""
    dst = torch_npu.float4_e2m1fn_x2 if fp4 else torch_npu.float8_e4m3fn
    q, s = torch_npu.npu_dynamic_mx_quant(x2d.contiguous(), dst_type=dst)
    s = s.view(torch.uint8) if s.dtype != torch.uint8 else s
    m, k = x2d.shape
    e = s.contiguous().reshape(m, k // 32).to(torch.float32)
    scale = torch.pow(2.0, e - 127.0).repeat_interleave(32, dim=-1)
    vals = unpack_fp4(q.view(torch.uint8)) if fp4 else q.to(torch.float32)
    return (vals * scale).to(torch.bfloat16)


def kernel_swiglu_quant(v, fp4):
    """按 simd/mega_moe.hpp 的 E8M0 公式量化 SwiGLU 输出（v: float32，最后一维分组 32）。"""
    shape = v.shape
    k = shape[-1]
    a = v.reshape(*shape[:-1], k // 32, 32)
    amax = a.abs().amax(-1)
    if fp4:
        bits = (amax.contiguous().view(torch.int32) & EXP_MASK)
        bits = torch.clamp(bits, min=0x01000000) - 0x01000000
    else:
        amax = torch.clamp(amax, min=1e-4)
        bits = (amax.contiguous().view(torch.int32) + 0x001FFFFF) & EXP_MASK
        bits = bits - 0x04000000
        bits = torch.clamp(bits, max=0x7F000000)
    inv_scale = (INV_BIAS - bits).to(torch.int32).contiguous().view(torch.float32)
    inv_scale = inv_scale.repeat_interleave(32, dim=-1)
    scaled = v * inv_scale
    if fp4:
        # kernel: float -> bf16 (RN) -> e2m1 (RNA，ties away from zero)
        scaled = scaled.to(torch.bfloat16).float()
        thr = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=v.device)
        mag = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=v.device)
        idx = (scaled.abs().unsqueeze(-1) >= thr).sum(-1)
        qv = torch.sign(scaled) * mag[idx]
    else:
        # asc_float2e4m3_rn_sat
        qv = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
    scale = torch.pow(2.0, (bits >> 23).to(torch.float32) - 127.0).repeat_interleave(32, dim=-1)
    return (qv * scale).reshape(shape)


def build_ref(x_q_bf16, w1_bf16, w2_bf16, topk_ids, topk_weights, hidden, inter,
              clamp, expert_offset, local_experts, fp4):
    """参考 MoE（仅本地专家）：y = sum_k W2(swiglu(W1 x_q) * w_k)，量化按 kernel 复刻。"""
    T = x_q_bf16.shape[0]
    out = torch.zeros_like(x_q_bf16, dtype=torch.float32)
    xq = x_q_bf16.float()
    for token in range(T):
        acc = torch.zeros(hidden, dtype=torch.float32, device=x_q_bf16.device)
        for k in range(topk_ids.shape[1]):
            gid = int(topk_ids[token, k])
            if not (expert_offset <= gid < expert_offset + local_experts):
                continue                                    # 非本地专家由别的 rank 负责
            e = gid - expert_offset
            gg = (w1_bf16[e, :inter].float() @ xq[token]).to(torch.bfloat16).float()
            uu = (w1_bf16[e, inter:].float() @ xq[token]).to(torch.bfloat16).float()
            if clamp > 0:
                gg = torch.clamp(gg, max=clamp)
                uu = torch.clamp(uu, min=-clamp, max=clamp)
            act = (gg / (1.0 + torch.exp(-gg)) * uu) * float(topk_weights[token, k])
            if fp4:
                act = act.to(torch.bfloat16).float()        # kernel R106C1 bf16 boundary
            act_q = kernel_swiglu_quant(act, fp4)
            acc += w2_bf16[e].float() @ act_q
        out[token] = acc
    return out.to(torch.bfloat16)


def cos_rmse(a, b):
    fa = a.float().flatten()
    fb = b.float().flatten()
    cos = torch.dot(fa, fb) / (fa.norm() * fb.norm() + 1e-12)
    rmse = (fa - fb).pow(2).mean().sqrt()
    denom = fb.pow(2).mean().sqrt() + 1e-12
    return float(cos), float(rmse / denom)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=384)
    ap.add_argument("--hidden", type=int, default=5120)
    ap.add_argument("--intermediate", type=int, default=2304)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--clamp", type=float, default=7.0)
    ap.add_argument("--mma-type", choices=("fp8xfp4", "fp4xfp4"), default="fp4xfp4",
                    help="fp4xfp4=W4A4（库默认）/ fp8xfp4=W4A8")
    ap.add_argument("--low-latency", type=int, choices=(0, 1), default=None,
                    help="不传则用 deep_gemm 的默认选择；1=低时延 kernel（≤4096 token/rank）")
    ap.add_argument("--skip-ref", action="store_true", help="只做确定性与非有限值检查")
    args = ap.parse_args()

    fp4 = args.mma_type == "fp4xfp4"
    E, H, I, K, T = args.experts, args.hidden, args.intermediate, args.topk, args.tokens
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    group = dist.distributed_c10d._get_default_group()
    EL = E // world
    offset = rank * EL

    g = torch.Generator(device="npu").manual_seed(20261216 + rank)
    # 权重：MXFP4 打包 + E8M0 scale（exponent 必须 0..248 或 255）
    w1_p = torch.randint(-128, 128, (EL, 2 * I, H // 2), dtype=torch.int8, device="npu", generator=g)
    w1_s = torch.randint(120, 136, (EL, 2 * I, H // 32), dtype=torch.uint8, device="npu", generator=g)
    w2_p = torch.randint(-128, 128, (EL, H, I // 2), dtype=torch.int8, device="npu", generator=g)
    w2_s = torch.randint(120, 136, (EL, H, I // 32), dtype=torch.uint8, device="npu", generator=g)

    x = torch.randn((T, H), dtype=torch.bfloat16, device="npu", generator=g) * 0.5
    _, topk_ids = torch.topk(torch.randn((T, E), device="npu", generator=g), K, dim=-1)
    topk_weights = torch.softmax(torch.randn((T, K), device="npu", generator=g), dim=-1)

    l1, l2 = deep_gemm.transform_weights_for_mega_moe(
        (w1_p, w1_s.view(torch.int16)), (w2_p, w2_s.view(torch.int16)), native_fp4=fp4)
    buf = deep_gemm.SymmBuffer(group, E, T, K, H, I, num_shared_experts=0, mma_type=args.mma_type)

    dst = torch_npu.float4_e2m1fn_x2 if fp4 else torch_npu.float8_e4m3fn
    q, s = torch_npu.npu_dynamic_mx_quant(x, dst_type=dst)
    buf.x[:T].copy_(q.view(torch.int8) if fp4 else q)
    x_sf = s if s.dtype == torch.int16 else s.reshape(T, -1).contiguous().view(torch.int16)
    buf.x_sf[:T].copy_(x_sf)
    buf.topk_idx[:T].copy_(topk_ids.to(torch.int64))
    buf.topk_weights[:T].copy_(topk_weights.to(torch.float32))

    fn = deep_gemm.fp4_fp4_mega_moe if fp4 else deep_gemm.fp8_fp4_mega_moe
    kw = {} if args.low_latency is None else {"low_latency": bool(args.low_latency)}
    y = torch.zeros((T, H), dtype=torch.bfloat16, device="npu")
    crcs = []
    for _ in range(args.repeats):
        y.zero_()
        fn(y, l1, l2, buf, activation_clamp=args.clamp, **kw)
        torch.npu.synchronize()
        crcs.append(zlib.crc32(y.detach().cpu().view(torch.int16).numpy().tobytes()) & 0xFFFFFFFF)

    nonfinite = int((~torch.isfinite(y)).sum().item())
    uniq = len(set(crcs))
    result = {"rank": rank, "mma": args.mma_type, "low_latency": args.low_latency,
              "E": E, "H": H, "I": I, "topk": K, "tokens": T,
              "crc_unique": uniq, "nonfinite": nonfinite}

    if not args.skip_ref:
        w1_bf = dequant_weights(w1_p, w1_s)
        w2_bf = dequant_weights(w2_p, w2_s)
        xq = mx_quant_dequant(x, fp4)
        ref = build_ref(xq, w1_bf, w2_bf, topk_ids, topk_weights, H, I,
                        args.clamp, offset, EL, fp4)
        cos, rel_rmse = cos_rmse(y, ref)
        result.update({"cosine": round(cos, 7), "rel_rmse": round(rel_rmse, 7)})
        result["precision_ok"] = bool(cos > 0.999 and rel_rmse < 1e-2)

    result["sdc_ok"] = uniq == 1
    result["pass"] = bool(result["sdc_ok"] and nonfinite == 0 and result.get("precision_ok", True))
    print(json.dumps(result), flush=True)

    if rank == 0:
        print("MEGA_MOE_SUMMARY", json.dumps(
            {k: result.get(k) for k in ("mma", "low_latency", "tokens", "crc_unique",
                                        "nonfinite", "cosine", "rel_rmse", "pass")}), flush=True)
    buf.destroy()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
