#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Extract MlaPrologV3 device tasks from one exported NPU profiling run."""

import argparse
import csv
import gzip
import json
import statistics
import sys
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

import regex as re

SOURCES = {
    "kernel_details": ("kernel_details*.csv",),
    "op_summary": ("op_summary*.csv",),
    "trace": ("trace_view.json*", "*.pt.trace.json*"),
}
OPS = {"opt": "MlaPrologV3Opt", "stock": "MlaPrologV3"}
# Accept GE scope/name prefixes and generated kernel hashes, not ACL APIs or V30/Grad.
OP = re.compile(
    r"(?:^|[/.:_ ])mla_?prolog_?v3(_?opt)?"
    r"(?:_(?:0x[0-9a-f]+|[0-9a-f]{8,}|\d+|mix_aic|aic))*$",
    re.I,
)
AIC = re.compile(r"(?:kernel_)?(?:mix_aic|aic|ai[ _]?core)", re.I)
EXCLUDE = re.compile(r"cpu|host|mstx|annotation|memcpy|ai_vector_core|(?:^|_)aiv\b", re.I)
GROUP = ("dp", "rank", "device", "op", "model_id", "stream_id", "input_shapes", "input_dtypes")


def exported_files(root, source="auto"):
    for kind, patterns in SOURCES.items():
        if source in ("auto", kind):
            files = sorted(
                {
                    p
                    for pattern in patterns
                    for p in root.rglob(pattern)
                    if p.is_file() and p.name.endswith((".csv", ".json", ".json.gz"))
                }
            )
            if files:
                yield kind, files


def discover(root, source):
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise ValueError(f"找不到输入 {root}")
    for kind, files in exported_files(root, source):
        print(f"只读取 {kind}，共 {len(files)} 个文件")
        return files
    raise ValueError(f"{root} 下没有匹配的设备导出文件，请先完成 profiling 解析")


def field(k):
    return re.sub(r"[ _]", "", k.lower()).replace("μ", "u").replace("µ", "u")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [field(k) for k in reader.fieldnames or []]
        keys = set(reader.fieldnames)
        if {"opname", "taskstarttime(us)", "taskduration(us)"} <= keys:
            name, kind, start, dur = "opname", "optype", "taskstarttime(us)", "taskduration(us)"
        elif {"name", "starttime(us)", "duration(us)"} <= keys and (
            path.name.startswith("kernel_details") or "acceleratorcore" in keys
        ):
            name, kind, start, dur = "name", "type", "starttime(us)", "duration(us)"
        else:
            raise ValueError(f"{path} 缺少设备任务名称、开始时间或微秒时长")
        for i, raw in enumerate(reader, 2):
            if not any("prolog" in (raw.get(k) or "").lower() for k in (name, kind)):
                continue
            r = {k: v.strip() for k, v in raw.items() if k and v is not None}
            if any(EXCLUDE.search(r.get(k, "")) for k in ("acceleratorcore", "tasktype", kind)):
                continue
            yield i, r, r.get(name, ""), r.get(kind, ""), r.get(start), r.get(dur)


def trace_rows(path):
    # Chrome complete events are in us. displayTimeUnit only affects the viewer.
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as f:
        trace = json.load(f, parse_float=Decimal)
    procs, labels = {}, {}
    if isinstance(trace, dict):
        events = trace.get("traceEvents", trace.get("events"))
        metadata = trace.get("metadata", [])
    else:
        events, metadata = trace, []
    if not isinstance(events, list):
        raise ValueError(f"{path} 缺少 traceEvents")
    for source in (metadata, events):
        for e in source:
            if not isinstance(e, dict) or e.get("ph") != "M":
                continue
            args = e.get("args") or {}
            if e.get("name") == "process_name":
                procs[e.get("pid")] = str(args.get("name", ""))
            elif e.get("name") == "process_labels":
                labels[e.get("pid")] = str(args.get("labels", ""))
    for i, e in enumerate(events, 1):
        if not isinstance(e, dict) or e.get("ph") != "X":
            continue
        name = str(e.get("name", "")).strip()
        args = e.get("args") or {}
        if not isinstance(args, dict):
            continue
        if "prolog" not in name.lower() and not any(
            "prolog" in str(v).lower() for k, v in args.items() if k.lower().endswith("type")
        ):
            continue
        r = {field(k): str(v).strip() for k, v in args.items() if v is not None}
        kind = r.get("optype", r.get("type", ""))
        pid, cat = e.get("pid"), str(e.get("cat", ""))
        proc, label = procs.get(pid, ""), labels.get(pid, "")
        task = r.get("tasktype") or r.get("acceleratorcore", "")
        if (
            EXCLUDE.search(task)
            or EXCLUDE.search(" ".join((cat, proc, label)))
            or re.search(r"python|runtime|\bcann\b", cat + " " + proc, re.I)
        ):
            continue
        device = re.search(r"\bNPU\s*:?\s*(\d+)\b", label, re.I)
        if device:
            r.setdefault("deviceid", device[1])
        hardware = re.search("Ascend Hardware|NPU Hardware", proc, re.I)
        # The same MIX operation can expose a companion AIV row. Count only AIC.
        aic = AIC.fullmatch(task)
        kernel = re.fullmatch(r"(npu[ _]?)?kernel", cat, re.I)
        if not (hardware or aic or (kernel and ("deviceid" in r or "device" in r or "npu" in cat.lower()))):
            continue
        r.setdefault("streamid", r.get("physicstreamid", str(e.get("tid", ""))))
        yield i, r, name, kind, e.get("ts"), e.get("dur")


def samples(path):
    def path_id(key):
        found = re.findall(rf"(?:^|[/_.-]){key}[_-]?(\d+)(?=$|[/_.-])", str(path), re.I)
        return found[-1] if found else ""

    dp, rank, device = map(path_id, ("(?:hy4)?dp", "rank", "device"))
    if not rank:
        run = next((p for p in path.parents if p.name.endswith("_ascend_pt")), None)
        if run:
            hints = [p.stem.rsplit("_", 1)[1] for p in run.glob("profiler_info_*.json")]
            if len(hints) == 1 and hints[0].isdigit():
                rank = hints[0]
    records = csv_rows if path.suffix == ".csv" else trace_rows
    for i, r, name, kind, ts, dur in records(path):
        match = OP.search(name) or OP.search(kind)
        if not match:
            continue
        op = OPS["opt" if match.group(1) else "stock"]
        try:
            start, duration = Decimal(str(ts)), Decimal(str(dur))
            if not start.is_finite() or not duration.is_finite() or duration <= 0:
                raise ValueError
        except (ValueError, InvalidOperation):
            raise ValueError(f"{path} 第 {i} 行或事件的 {op} 时间无效") from None
        yield dict(
            dp=r.get("dprank") or dp,
            rank=r.get("rankid") or r.get("rank") or rank,
            device=r.get("deviceid") or r.get("device") or device,
            op=op,
            model_id=r.get("modelid", ""),
            stream_id=r.get("streamid", ""),
            input_shapes=r.get("inputshapes") or r.get("inputshape", ""),
            input_dtypes=r.get("inputdatatypes") or r.get("inputdtypes", ""),
            start_us=start,
            duration_us=duration,
            task_id=r.get("taskid", ""),
            task_type=r.get("tasktype") or r.get("acceleratorcore", ""),
            step_id=r.get("stepid", ""),
            name=name,
            type=kind,
            source=str(path),
            record=i,
        )


def percentile(ordered, q):
    pos = (len(ordered) - 1) * Decimal(q) / 100
    i = int(pos)
    return ordered[i] + (pos - i) * (ordered[min(i + 1, len(ordered) - 1)] - ordered[i])


def extract(files, out, skip=0, require=None):
    groups, seen = defaultdict(list), {}
    duplicates = 0
    for path in files:
        for row in samples(path):
            key = tuple(row[k] for k in GROUP)
            identity = key + (row["start_us"], row["task_id"])
            if identity in seen:
                if seen[identity] != row["duration_us"]:
                    raise ValueError(f"{path} 重复设备任务的耗时不一致，请指定单次导出")
                duplicates += 1
                continue
            seen[identity] = row["duration_us"]
            groups[key].append(row)
    if duplicates:
        print(f"排除 {duplicates} 条重复导出")
    if not groups:
        raise ValueError("未找到 MlaPrologV3 / MlaPrologV3Opt 的 NPU 任务，不能证明命中")
    kept, summary = [], []
    for key, rows in sorted(groups.items()):
        rows.sort(key=lambda row: row["start_us"])
        values = sorted(row["duration_us"] for row in rows[skip:])
        if not values:
            print(f"组 {key[:6]} 仅 {len(rows)} 次，跳过后无样本", file=sys.stderr)
            continue
        kept.extend(rows[skip:])
        summary.append(
            dict(
                zip(GROUP, key),
                skipped=skip,
                count=len(values),
                p50_us=percentile(values, 50),
                p95_us=percentile(values, 95),
                mean_us=round(statistics.mean(values), 6),
                total_us=sum(values),
            )
        )
    if not summary:
        raise ValueError("--skip 后没有有效样本")
    out.mkdir(parents=True, exist_ok=True)
    for filename, data in (("samples.csv", kept), ("summary.csv", summary)):
        with (out / filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for row in summary:
        print(
            "{op} dp={dp} rank={rank} device={device} model={model_id} stream={stream_id} "
            "shape={input_shapes:.42} n={count} P50={p50_us:.3f} P95={p95_us:.3f} "
            "mean={mean_us:.3f} total={total_us:.3f} us".format(**row)
        )
    if require and not any(row["op"] == OPS[require] for row in summary):
        raise ValueError(f"未命中 {OPS[require]}，请检查选路或回退记录")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="单次 profile 目录、设备 CSV 或 Chrome trace JSON[.gz]")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip", type=int, default=0, help="每组按时间顺序排除前 N 次调用")
    parser.add_argument("--require", choices=OPS, help="至少一组必须命中指定设备任务名")
    parser.add_argument(
        "--source",
        choices=["auto", *SOURCES],
        default="auto",
        help="目录默认按 kernel_details、op_summary、trace 顺序选择一类",
    )
    args = parser.parse_args()
    if args.skip < 0:
        parser.error("--skip 不能为负数")
    try:
        extract(discover(args.input, args.source), args.out, args.skip, args.require)
    except (ValueError, OSError, csv.Error, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
