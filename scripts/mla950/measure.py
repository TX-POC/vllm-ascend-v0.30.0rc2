#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Profile one GLM decode wave. Require device evidence and compare all generated token IDs."""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from . import timing
else:
    import timing


def fresh_files(root, before, expected, timeout):
    deadline = time.monotonic() + timeout
    last = None
    while True:
        files = []
        for _, group in timing.exported_files(root):
            new = [p for p in group if p not in before]
            if new:
                files = new
                break
        snapshot = [(p, p.stat().st_size, p.stat().st_mtime_ns) for p in files]
        if len(files) >= expected and snapshot == last and all(size for _, size, _ in snapshot):
            return files
        if time.monotonic() >= deadline:
            raise ValueError(
                f"本轮只有 {len(files)} 个新导出，期望 {expected} 个稳定的 worker 文件。"
                "检查服务目录或用 timing.py 单独解析"
            )
        last = snapshot
        time.sleep(2)


def benchmark_result(directory):
    """Develop writes directly to --result-dir. A release checkout uses a timestamp subdirectory."""
    path = directory / "result.json"
    if path.is_file():
        return path
    results = list(directory.glob("*/result.json"))
    if len(results) != 1:
        raise ValueError(f"{directory} 下需要唯一的 benchmark 结果，实际找到 {len(results)} 份")
    return results[0]


def fingerprints(report, count):
    result = {}
    for stage in ("levels", "profiles"):
        (wave,) = report[stage]
        requests = wave["requests"]
        if wave["status"] != "ok" or len(requests) != count:
            raise ValueError(f"{stage} 没有完成全部 {count} 条请求")
        for request in requests:
            key = f"{stage}/dp{request['dp_rank']}/{request['prompt_sha256']}"
            if key in result or request["status"] != "ok":
                raise ValueError(f"{key} 请求重复或失败")
            result[key] = request["generated_sha256"]
    return result


def verify_route(files, target, out):
    stats = timing.extract(files, out, require=target)
    counts = {op: sum(s["count"] for s in stats if s["op"] == op) for op in timing.OPS.values()}
    print("设备任务次数", counts)
    if target == "stock" and counts[timing.OPS["opt"]]:
        raise ValueError("原版基线内混入了新版")
    if target == "opt" and counts[timing.OPS["stock"]]:
        print("注意，本轮同时检测到原版和新版。请检查回退，并按相同 shape 对比。", file=sys.stderr)
    with (out / "samples.csv").open(newline="") as f:
        hit = {row["source"] for row in csv.DictReader(f) if row["op"] == timing.OPS[target]}
    missing = [str(p) for p in files if str(p) not in hit]
    if missing:
        raise ValueError(f"以下导出未找到指定设备任务 {missing}")


def compare_tokens(tokens, reference):
    diff = [key for key in tokens.keys() | reference.keys() if tokens.get(key) != reference.get(key)]
    if diff:
        raise ValueError(f"{len(diff)} 条请求的输入或生成结果与原版不同，首条 {min(diff)}")
    print(f"两轮共 {len(tokens)} 条请求输入和生成 token 一致")


def measure(args):
    script = args.repo.resolve() / "scripts/benchmark.py"
    if not script.is_file():
        raise ValueError("需要包含 --check-tokens 的 scripts/benchmark.py")
    if not args.profile.is_dir():
        raise ValueError("请指定本轮服务打印的 profiling 目录")
    workload = dict(
        dp=args.dp,
        tp=args.tp,
        batch=args.batch,
        model=args.model,
        input_tokens=1024,
        output_tokens=64,
        profile_tokens=32,
    )
    if args.mode == "opt":
        if not args.reference:
            raise ValueError("请用 --reference 指定原版测量目录中的 tokens.json")
        ref = json.loads(args.reference.read_text())
        if ref["mode"] != "stock" or ref["workload"] != workload or not isinstance(ref["tokens"], dict):
            raise ValueError("原版基线或负载参数不匹配")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    root = args.profile.resolve()
    before = {p for _, paths in timing.exported_files(root) for p in paths}
    cmd = [
        sys.executable,
        str(script),
        "--base-url",
        args.base_url,
        "--model",
        args.model,
        "--data-parallel-size",
        str(args.dp),
        "--tensor-parallel-size",
        str(args.tp),
        "--levels",
        str(args.batch),
        "--input-tokens",
        str(workload["input_tokens"]),
        "--output-tokens",
        str(workload["output_tokens"]),
        "--profile-decode",
        "--profile-decode-batch",
        str(args.batch),
        "--profile-decode-tokens",
        str(workload["profile_tokens"]),
        "--check-tokens",
        "--result-dir",
        str(out / "benchmark"),
    ]
    subprocess.run(cmd, cwd=script.parents[1], check=True)
    path = benchmark_result(out / "benchmark")
    tokens = fingerprints(json.loads(path.read_text()), args.dp * args.batch)
    files = fresh_files(root, before, args.dp * args.tp, args.wait)
    verify_route(files, args.mode, out)
    saved = dict(mode=args.mode, workload=workload, tokens=tokens)
    (out / "tokens.json").write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    if args.mode == "opt":
        compare_tokens(tokens, ref["tokens"])
    print(f"本轮完成，设备耗时见 {out / 'summary.csv'}，整网指标见 {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("stock", "opt"))
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--profile", type=Path, required=True, help="服务启动时打印的本轮 profiling 目录")
    p.add_argument("--out", type=Path, required=True, help="保存本轮结果的新目录")
    p.add_argument("--reference", type=Path)
    p.add_argument("--base-url", default="http://127.0.0.1:8080")
    p.add_argument("--model", default="glm")
    p.add_argument("--batch", type=int, default=16, help="每个 DP 副本的请求数")
    p.add_argument("--dp", type=int, default=8)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--wait", type=int, default=180, help="等待本轮 profiler 导出的秒数")
    args = p.parse_args()
    if min(args.dp, args.tp, args.batch, args.wait) < 1:
        p.error("dp、tp、batch、wait 必须为正")
    try:
        measure(args)
    except (ValueError, KeyError, OSError, csv.Error, EOFError, subprocess.CalledProcessError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
