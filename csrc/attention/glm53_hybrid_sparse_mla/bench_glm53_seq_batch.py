#!/usr/bin/env python3
"""Benchmark npu_glm53_hybrid_sparse_mla over seq_len / batch scenarios.

Output format follows bench_glm53_hybrid.py.

Fixed behavior:
  topk = 2048

seq_len only changes the KV cache size and block_table length.
"""
import argparse
import gc
import statistics

import torch


H_Q = 64
D_QK = 576
D_VO = 512
PACKED_BYTES = 656
PAGE_BLOCK_SIZE = 128
B_TOPK = 64
TOPK = 2048

SCENARIOS = [
    (131072, [32, 20, 16]),
    (49152, [64, 40, 32, 20, 16]),
    (16384, [126, 64, 32, 20, 16]),
]


def build_key(seq_len: int, num_blocks: int, device, seed: int) -> torch.Tensor:
    """Build packed C8 KV cache: [num_blocks, 128, 1, 656] fp8_e4m3fn view."""
    torch.manual_seed(seed)

    nope = (
        torch.randn(
            num_blocks,
            PAGE_BLOCK_SIZE,
            1,
            512,
            dtype=torch.float32,
            device=device,
        )
        * 0.5
    ).clamp(-2.0, 2.0)
    nope_bytes = nope.to(torch.float8_e4m3fn).view(torch.uint8)

    rope_bytes = torch.randn(
        num_blocks,
        PAGE_BLOCK_SIZE,
        1,
        64,
        dtype=torch.bfloat16,
        device=device,
    ).view(torch.uint8)

    scale_bytes = torch.full(
        (num_blocks, PAGE_BLOCK_SIZE, 1, 4),
        0.5,
        dtype=torch.float32,
        device=device,
    ).view(torch.uint8)

    raw = torch.cat([nope_bytes, rope_bytes, scale_bytes], dim=-1).contiguous()
    assert raw.shape[-1] == PACKED_BYTES
    return raw.view(torch.float8_e4m3fn)


def build_runtime_inputs(
    batch: int,
    seq_len: int,
    topk: int,
    num_blocks: int,
    device,
    seed: int,
    per_row_indices: bool,
):
    """Build query, indices, block_table and runtime tensors for one scenario."""
    torch.manual_seed(seed + batch)

    q = (
        torch.randn(
            batch,
            H_Q,
            D_QK,
            dtype=torch.float32,
            device=device,
        )
        * 0.02
    ).to(torch.bfloat16)

    if topk > seq_len:
        raise ValueError(f"topk={topk} > seq_len={seq_len}")
    if per_row_indices:
        # Match QSFA benchmark_qsfa_arch35.py:
        #   indices = full((q_rows, 1, topk), -1)
        #   for each row: torch.randint(0, kv_seq, (valid,), generator=gen)
        # Here valid == topk for every row. torch.randint samples with
        # replacement, same as QSFA benchmark.
        gen = torch.Generator().manual_seed(seed + batch)
        idx_cpu = torch.full((batch, topk), -1, dtype=torch.int32)
        for row in range(batch):
            idx_cpu[row, :topk] = torch.randint(
                0,
                seq_len,
                (topk,),
                generator=gen,
                dtype=torch.int32,
            )
        idx = idx_cpu.to(device).contiguous()
    else:
        # Legacy GLM benchmark behavior: all rows share one index set.
        idx_base = torch.randperm(seq_len, device=device).to(torch.int32)[:topk]
        idx = idx_base.unsqueeze(0).expand(batch, -1).contiguous()

    block_table = (
        torch.arange(num_blocks, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(batch, -1)
        .contiguous()
    )

    topk_length = torch.full((batch,), topk, dtype=torch.int32, device=device)
    seqused_kv = torch.full((batch,), seq_len, dtype=torch.int32, device=device)
    actual_q = torch.ones(batch, dtype=torch.int32, device=device)

    return q, idx, block_table, topk_length, seqused_kv, actual_q


def call_op(op, q, key, idx, block_table, scale, topk_length,
            seqused_kv, actual_q, seq_len, num_topk_blocks):
    return op(
        q,
        key,
        idx,
        block_table,
        scale,
        topk_length=topk_length,
        seqused_kv=seqused_kv,
        actual_seq_lengths_query=actual_q,
        page_block_size=PAGE_BLOCK_SIZE,
        s_kv_max=seq_len,
        num_topk_blocks_max=num_topk_blocks,
        return_softmax_lse=False,
    )


def time_op(op, q, key, idx, block_table, scale, topk_length,
            seqused_kv, actual_q, seq_len, num_topk_blocks, warmup, iters):
    for _ in range(warmup):
        call_op(
            op,
            q,
            key,
            idx,
            block_table,
            scale,
            topk_length,
            seqused_kv,
            actual_q,
            seq_len,
            num_topk_blocks,
        )
    torch.npu.synchronize()

    starts, ends = [], []
    for _ in range(iters):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        call_op(
            op,
            q,
            key,
            idx,
            block_table,
            scale,
            topk_length,
            seqused_kv,
            actual_q,
            seq_len,
            num_topk_blocks,
        )
        end.record()
        starts.append(start)
        ends.append(end)

    torch.npu.synchronize()
    elapsed_ms = [a.elapsed_time(b) for a, b in zip(starts, ends)]
    elapsed_ms.sort()
    median = statistics.median(elapsed_ms)
    p90 = elapsed_ms[min(len(elapsed_ms) - 1, int(0.9 * len(elapsed_ms)))]
    tmin = elapsed_ms[0]
    return median, p90, tmin


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="npu")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--per-row-indices",
        action="store_true",
        help="deprecated/no-op: per-row randint indices are now the default",
    )
    ap.add_argument(
        "--shared-indices",
        action="store_true",
        help="legacy behavior: share one randperm index set across batch rows",
    )
    return ap.parse_args()


def main():
    args = parse_args()

    if args.shared_indices and args.per_row_indices:
        raise ValueError("--shared-indices and --per-row-indices are mutually exclusive")

    use_per_row_indices = not args.shared_indices
    index_mode = "per_row_randint" if use_per_row_indices else "shared_randperm"

    from vllm_ascend.utils import bootstrap_custom_op_env
    bootstrap_custom_op_env(include_vendor_lib=True)
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    op = torch.ops._C_ascend.npu_glm53_hybrid_sparse_mla
    scale = 1.0 / (D_QK ** 0.5)

    print("=== glm53 seq_len/batch benchmark ===", flush=True)
    print(f"device={args.device} warmup={args.warmup} iters={args.iters} "
          f"seed={args.seed} topk={TOPK} index_mode={index_mode}", flush=True)

    for seq_len, batch_list in SCENARIOS:
        if seq_len % PAGE_BLOCK_SIZE != 0:
            raise ValueError(f"seq_len={seq_len} not divisible by {PAGE_BLOCK_SIZE}")
        num_blocks = seq_len // PAGE_BLOCK_SIZE

        topk = TOPK
        if topk > seq_len:
            raise ValueError(f"topk={topk} > seq_len={seq_len}")
        if topk % B_TOPK != 0:
            raise ValueError(f"topk={topk} must be multiple of {B_TOPK}")
        num_topk_blocks = topk // B_TOPK

        print(
            f"--- seq_len={seq_len} num_blocks={num_blocks} topk={topk} "
            f"num_topk_blocks={num_topk_blocks} ---",
            flush=True,
        )

        key = build_key(seq_len, num_blocks, args.device, args.seed)

        for batch in batch_list:
            q, idx, block_table, topk_length, seqused_kv, actual_q = \
                build_runtime_inputs(
                    batch, seq_len, topk, num_blocks, args.device, args.seed,
                    use_per_row_indices
                )

            median, p90, tmin = time_op(
                op,
                q,
                key,
                idx,
                block_table,
                scale,
                topk_length,
                seqused_kv,
                actual_q,
                seq_len,
                num_topk_blocks,
                args.warmup,
                args.iters,
            )

            tokens_s = batch / (median / 1000.0)
            print(
                f"seq_len={seq_len:6d} batch={batch:3d} topk={topk:6d} "
                f"blocks={num_blocks:4d} "
                f"median={median * 1000:8.3f} us "
                f"p90={p90 * 1000:8.3f} us "
                f"min={tmin * 1000:8.3f} us "
                f"tokens/s={tokens_s:10.2f}",
                flush=True,
            )

            del q, idx, block_table, topk_length, seqused_kv, actual_q

        del key
        gc.collect()
        if hasattr(torch.npu, "empty_cache"):
            torch.npu.empty_cache()


if __name__ == "__main__":
    main()
