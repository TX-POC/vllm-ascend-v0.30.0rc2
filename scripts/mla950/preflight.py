# SPDX-License-Identifier: Apache-2.0
"""Prepare a private 950DT library before the GLM workers start."""

import argparse
import fcntl
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch_npu

from vllm_ascend.ops.mla_prolog_v3_opt import library_path, select, supports_device

HE, CQ, H, D, R, L = 6144, 2048, 64, 192, 64, 512
NZ = ("weight_dq", "weight_dkv_kr", "weight_uq_qr")
PAGES = 7  # Exercise page counts outside the four-page microbenchmark.
UNSUPPORTED_DEVICE = 3
OPTS = dict(
    weight_quant_mode=3,
    kv_cache_quant_mode=3,
    query_quant_mode=0,
    cache_mode="PA_BSND",
    query_norm_flag=True,
    ckvkr_repo_mode=1,
    quant_scale_repo_mode=1,
    tile_size=128,
    qc_qr_scale=1.0,
    kc_scale=1.0,
    rmsnorm_epsilon_cq=1e-5,
    rmsnorm_epsilon_ckv=1e-5,
)


def make_inputs(t, seed):
    # Construct finite E4M3 data and *variable* power-of-two E8M0 scales, outside timed regions.
    g = torch.Generator().manual_seed(seed)

    def data(*s):
        return (torch.rand(s, generator=g) * 448.0 - 224.0).to(torch.float8_e4m3fn)

    def scale(n, k, e):
        return torch.randint(127 + e - 1, 127 + e + 2, (n, k // 32), dtype=torch.uint8, generator=g).view(
            torch.float8_e8m0fnu
        )

    def bf(*s):
        return (torch.rand(s, generator=g) - 0.5).bfloat16()

    angles = (torch.rand((t, R // 2), generator=g) * 6.28).repeat_interleave(2, -1)
    return dict(
        token_x=data(t, HE),
        dequant_scale_x=scale(t, HE, -7),
        weight_dq=data(HE, CQ),
        dequant_scale_w_dq=scale(CQ, HE, -14),
        weight_dkv_kr=data(HE, L + R),
        dequant_scale_w_dkv_kr=scale(L + R, HE, -14),
        weight_uq_qr=data(CQ, H * (D + R)),
        dequant_scale_w_uq_qr=scale(H * (D + R), CQ, -13),
        weight_uk=bf(H, D, L) / 8,
        rmsnorm_gamma_cq=bf(CQ) + 1,
        rmsnorm_gamma_ckv=bf(L) + 1,
        rope_sin=angles.sin().bfloat16(),
        rope_cos=angles.cos().bfloat16(),
        kr_cache=torch.empty(0, dtype=torch.bfloat16),
    )


def to_device(x, device):
    if x.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
        return x.view(torch.uint8).to(device).view(x.dtype)
    return x.to(device)


def raw(t):
    return t.contiguous().view(torch.uint8).cpu()


def compare(label, original, candidate, inputs, slots, fill):
    torch.npu.synchronize()
    for key, ref, got in zip(("Qn", "Qr", "unused", "Cq", "scale"), original, candidate, strict=True):
        if key == "unused":
            if any(x is not None and x.numel() for x in (ref, got)):
                raise ValueError(f"{label}: unexpected query scale")
            continue
        if ref.shape != got.shape or ref.dtype != got.dtype or not torch.equal(raw(ref), raw(got)):
            raise ValueError(f"{label}: {key} differs from torch_npu")
    gold, test = [raw(k["kv_cache"]).reshape(-1, 656) for k in inputs]
    if not torch.equal(gold, test):
        raise ValueError(f"{label}: C8 writes differ")
    actual = torch.where((test != fill).any(dim=1))[0].tolist()
    if actual != sorted(i for i in slots if i >= 0):
        raise ValueError(f"{label}: incorrect C8 write set")


def check_rows(rows, bank, funcs, device):
    kw = dict(bank, **OPTS)
    for k in ("token_x", "dequant_scale_x", "rope_sin", "rope_cos"):
        kw[k] = kw[k][:rows].view(torch.uint8).clone().view(kw[k].dtype)
    kw.update(
        cache_index=torch.empty(rows, dtype=torch.long, device=device),
        rmsnorm_epsilon_cq=1e-6 if rows > 64 else 1e-5,
    )
    inputs = [
        dict(
            kw,
            kv_cache=torch.empty((PAGES, 128, 1, 656), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn),
        )
        for _ in funcs
    ]

    def reset(turn):
        slots = (torch.arange(rows, dtype=torch.long) * 137 + 127 + 251 * turn) % (128 * PAGES)
        if turn == 2:
            slots[-1] = -1  # decode graph padding
        kw["cache_index"].copy_(slots)
        kw["token_x"].view(torch.uint8).copy_(bank["token_x"][turn : turn + rows].view(torch.uint8))
        fill = (85, 170, 51)[turn]
        for args in inputs:
            args["kv_cache"].view(torch.uint8).fill_(fill)
        torch.npu.synchronize()
        return slots.tolist(), fill

    slots, fill = reset(0)
    eager = [fn(**args) for fn, args in zip(funcs, inputs)]
    compare(f"eager T={rows}", *eager, inputs, slots, fill)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for fn, args in zip(funcs, inputs):
            fn(**args)
    stream.synchronize()
    graphs, results = [], []
    for fn, args in zip(funcs, inputs):
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=stream):
            results.append(fn(**args))
        graphs.append(g)
    for turn in (1, 2):
        slots, fill = reset(turn)
        # Compare both captured graphs with a fresh stock eager call on the changed inputs.
        reference = dict(inputs[0], kv_cache=inputs[0]["kv_cache"].view(torch.uint8).clone().view(torch.float8_e4m3fn))
        expected = funcs[0](**reference)
        for g in graphs:
            g.replay()
        for res, args in zip(results, inputs):
            compare(f"replay{turn} T={rows}", expected, res, (reference, args), slots, fill)
    print(f"PASS T={rows}: eager + 2 graph replays + C8", flush=True)


@torch.inference_mode()
def validate(lib, device_id, row_counts):
    torch.npu.set_device(device_id)
    torch.npu.config.allow_internal_format = True
    device = f"npu:{device_id}"
    candidate = select(str(lib.resolve()), require=True)
    print(
        device,
        torch.npu.get_device_name(device_id),
        torch.__version__,
        torch_npu.__version__,
        lib,
        flush=True,
    )
    data = make_inputs(max(row_counts) + 2, 3097)
    bank = {k: to_device(x, device) for k, x in data.items()}
    for key in NZ:
        bank[key] = torch_npu.npu_format_cast(bank[key], 29)
    for rows in row_counts:
        check_rows(rows, bank, (torch_npu.npu_mla_prolog_v3, candidate), device)


def prepare(root: Path) -> bool:
    props = torch.npu.get_device_properties(0)
    if not supports_device(props):
        print(f"MLA950 using stock V3 on {props}")
        return False
    lib = library_path(root)
    kernel = lib.with_name("libmla950_kernel.so")
    if lib.is_file() and kernel.is_file():
        print(f"MLA950 using verified build {lib.parent.name[:12]}")
        return True

    # The directory appears at its final path only after the validator exits successfully.
    cache = lib.parent.parent
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if lib.is_file() and kernel.is_file():
            return True
        print("MLA950 compiling and checking the first run on logical NPU 0", flush=True)
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            stage = Path(temp)
            subprocess.run(
                ["bash", "scripts/mla950/build.sh", str(stage.relative_to(root)), sys.executable],
                cwd=root,
                check=True,
            )
            subprocess.run(
                [sys.executable, "scripts/mla950/preflight.py", "--lib", str(stage / lib.name)],
                cwd=root,
                check=True,
            )
            if lib.parent.exists():
                # Preserve any incomplete cache entry without treating it as a verified pair.
                lib.parent.rename(cache / f"{stage.name}.incomplete")
            stage.rename(lib.parent)
            print(f"MLA950 verified build {lib.parent.name[:12]}")
            return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, help="Test an explicit candidate without publishing it")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rows", nargs="+", type=int)
    args = parser.parse_args()
    if args.lib is None:
        if args.rows or args.device:
            parser.error("custom device or row counts require --lib")
        if not prepare(Path(__file__).resolve().parents[2]):
            raise SystemExit(UNSUPPORTED_DEVICE)
        return
    if any(n not in range(4, 129, 4) for n in args.rows or []):
        parser.error("rows must be in 4,8,...,128")
    validate(args.lib, args.device, args.rows or range(4, 129, 4))


if __name__ == "__main__":
    main()
