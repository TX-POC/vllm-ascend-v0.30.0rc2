# SPDX-License-Identifier: Apache-2.0
"""Print a compact FULL Decode report from TorchNPU traces. No NPU or service required."""

import argparse
import csv
import gzip
import json
import sqlite3
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from statistics import mean

if __package__:
    from . import analyse_profiling_with_kvaf_bandwidth as trace
else:
    import analyse_profiling_with_kvaf_bandwidth as trace

MAX_SKEW_NS = 5_000_000
MB = 1_000_000
BUCKETS_MB = (0.5, 1, 2, 4, 8, 16)
V2 = "lifetch_v2_0"


@dataclass
class Read:
    kind: str
    layer: int
    owner: int | None
    us: float
    size: int | None
    fetch: float | None
    wait: float | None
    stages: dict | None = None


@dataclass
class Replay:
    dp: int
    end_ns: int
    step: int | None
    model: str
    reads: list[Read]


def graph_shapes(path, models):
    """Only recognize the GLM C8 SFA layout. Graph BS may include padding."""
    shapes = {}
    if path.is_file():
        with path.open(newline="", encoding="utf-8-sig") as src:
            for row in csv.DictReader(src):
                model = row.get("Model ID")
                if model not in models or row.get("Name") != "KvQuantSparseFlashAttention":
                    continue
                dims = (row.get("Input Shapes") or "").strip('"').split(";")
                if len(dims) < 9 or dims[6].split(",")[0] != dims[7] or dims[7] != dims[8]:
                    continue
                bs, tokens = dims[7], dims[0].split(",")[0]
                if bs.isdigit() and tokens.isdigit() and int(bs) and int(tokens) % int(bs) == 0:
                    shapes[model] = f"{bs}/Q{int(tokens) // int(bs)}"
                    if len(shapes) == len(models):
                        break
    return shapes


def main_waits(tasks):
    # Only count the main stream's dependency immediately before KV concat.
    streams = Counter(e["tid"] for e in tasks if "MlaProlog" in e["name"])
    if not streams:
        return {}
    main = streams.most_common(1)[0][0]
    waits = {}
    layer = -1
    stream = (e for e in tasks if e["tid"] == main and e["name"] not in ("EVENT_RESET", "EVENT RECORD"))
    for prev, e in pairwise(stream):
        if "MlaProlog" in prev["name"]:
            layer += 1
        if "ConcatD" in e["name"] and prev["name"] == "EVENT WAIT":
            waits[layer] = float(prev["dur"])
    return waits


def read_graphs(events, dp):
    models, starts, ends = defaultdict(list), {}, []
    for e in events:
        if e.get("ph") != "X" or "dur" not in e or trace.model_id(e) is None:
            continue
        model = str(trace.model_id(e))
        key = model, e["tid"], trace.connection(e)
        if e["name"] == trace.EXECUTE:
            starts[key] = trace.start(e)
        elif e["name"] == trace.WAIT:
            ends.append((key, trace.end(e)))
        else:
            models[model].append(e)
    for model in {k[0] for k, _ in ends}:
        models[model].sort(key=trace.start)
    for key, end in sorted(ends, key=lambda pair: pair[1]):
        if key not in starts or key[2] is None:
            continue
        model = key[0]
        tasks = trace.window(models[model], starts[key], end)
        kernels = [e for e in tasks if e["name"] == V2 or e["name"].startswith(trace.GETS)]
        if not kernels:
            continue
        waits = main_waits(tasks)
        reads = []
        steps = set()
        for idx, e in enumerate(kernels):
            args = e["args"]
            steps.add(args.get("step"))
            # Older captures have time only. Positions are ordinals, not physical layer IDs.
            size = args.get("size(Byte)") if "step" in args else None
            layer = int(args["layer"]) if "step" in args else idx
            kind = "V2" if e["name"] == V2 else "Gather" if e["name"].startswith("KvafAicpuGatherRead") else "Get"
            us = float(e["dur"])
            fetch = float(args.get("fetch_us") or 0)
            reads.append(
                Read(
                    kind,
                    layer,
                    args.get("owner"),
                    us,
                    size,
                    fetch if size and 0 < fetch <= us else None,
                    waits.get(layer),
                    trace.stage_row(e, dp),
                )
            )
        if len(steps) != 1 or len({r.layer for r in reads}) != len(reads):
            raise ValueError(f"DP{dp} has conflicting steps or layers in one replay")
        yield Replay(dp, int(end), steps.pop(), model, reads)


def db_events(path):
    """Reconstruct only the FULL graph inputs from a merged TorchNPU DB."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for table, name in (("PYTORCH_API", trace.MARKER + "%"), ("CANN_API", "aclmdlRIExecuteAsync")):
            rows = db.execute(
                f"""
                SELECT CAST(a.startNs AS INTEGER), CAST(a.endNs AS INTEGER), a.globalTid, s.value, a.connectionId
                FROM {table} a JOIN STRING_IDS s ON a.name=s.id WHERE s.value LIKE ?
            """,
                (name,),
            )
            for start, end, tid, label, cid in rows:
                yield dict(
                    name=trace.REPLAY if table == "CANN_API" else label,
                    ph="X",
                    pid=tid >> 32,
                    tid=tid & 0xFFFFFFFF,
                    ts=Decimal(start) / 1000,
                    dur=(end - start) / 1000,
                    args={"connection_id": cid},
                )
        rows = db.execute("""
            SELECT t.startNs,t.endNs,t.streamId,COALESCE(n.value,op.value,kind.value,''),
                   t.connectionId,t.modelId,t.taskId
            FROM TASK t LEFT JOIN COMPUTE_TASK_INFO k USING(globalTaskId)
            LEFT JOIN STRING_IDS n ON n.id=k.name LEFT JOIN STRING_IDS op ON op.id=k.opType
            LEFT JOIN STRING_IDS kind ON kind.id=t.taskType
            WHERE t.modelId IN (SELECT modelId FROM TASK JOIN STRING_IDS ON taskType=id WHERE value='MODEL_EXECUTE')
        """)
        for start, end, stream, name, cid, model, task in rows:
            yield dict(
                name=name,
                ph="X",
                tid=stream,
                ts=Decimal(start) / 1000,
                dur=(end - start) / 1000,
                args={"connection_id": cid, "Model Id": model, "Task Id": task},
            )


def audit(path, dp, events, records, probes):
    markers, reads = set(), []
    launches = 0
    for event in events:
        if event.get("ph") != "X" or "dur" not in event:
            continue
        name = event["name"]
        if name.startswith(trace.MARKER):
            markers.add((event["pid"], int(name[len(trace.MARKER) :])))
        elif name == trace.REPLAY:
            launches += 1
        elif name == V2 or name.startswith(trace.GETS):
            reads.append(event)
    matches = [r for r in records if any((r["pid"], f["step"]) in markers for f in r["frames"])]
    labelled = {id(e) for e in reads if "effective_BW(GB/s)" in (e.get("args") or {})}
    info = (
        f"DP{dp} {path.name} reads={len(reads)} on_disk_BW={len(labelled)} "
        f"markers={len(markers)} graph_launches={launches}"
    )
    if len(matches) == 1:
        record = matches[0]
        info += f" frames={len(record['frames'])} clock_MHz={record.get('counter_mhz')}"
    else:
        info += f" matched_sidecars={len(matches)}"
    if len(labelled) < len(reads) and markers and matches:
        try:
            info += " in-memory " + trace.annotate_capture(events, matches)
        except ValueError as exc:
            info += f" WARNING {exc}"
    elif reads and not labelled:
        if not markers:
            info += " | no FULL traffic markers"
        elif not records:
            info += " | no kvaf_traffic files under this root"
        elif not matches:
            info += " | no recorded frame matches marker PID and step"
    print(info, flush=True)
    if not probes:
        return
    for event in reads:
        start = int(trace.start(event))
        for target, hits in probes.items():
            if abs(start - target) <= 1000:  # UI exports may round to a microsecond.
                args = event["args"]
                fields = " ".join(
                    f"{k}={args[k]}"
                    for k in (
                        "step",
                        "owner",
                        "layer",
                        "tokens",
                        "size(Byte)",
                        "effective_BW(GB/s)",
                        "fetch_us",
                        "fetch_BW(GB/s)",
                        *trace.STAGES,
                    )
                    if k in args
                )
                task = args.get("Task Id", args.get("taskId"))
                hits.append(
                    (
                        abs(start - target),
                        f"DP{dp} {event['name']} start_ns={start} us={float(event['dur']):.3f} "
                        f"model={trace.model_id(event)} task={task} stream={event['tid']} "
                        f"on_disk_BW={id(event) in labelled} {fields or 'no KVAF fields'} file={path}",
                    )
                )


def load_capture(path, records, probes):
    prefixes = (parent.name.partition("_")[0] for parent in path.absolute().parents)
    dp = next((int(p[2:]) for p in prefixes if p.startswith("dp") and p[2:].isdigit()), None)
    if dp is None:
        raise ValueError(f"Cannot identify DP rank in {path}")
    if path.suffix == ".db":
        events = list(db_events(path))
    else:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as src:
            data = json.load(src)
        events = data if isinstance(data, list) else data["traceEvents"]
    audit(path, dp, events, records, probes)
    return list(read_graphs(events, dp))


def aligned(ranks):
    # Local generation numbers differ across ranks. Match each synchronized end only once.
    cursors = [iter(rows) for rows in ranks.values()]
    current = [next(it, None) for it in cursors]
    while all(current):
        latest = max(r.end_ns for r in current)
        late_cutoff = latest - MAX_SKEW_NS
        match = all(r.end_ns >= late_cutoff for r in current)
        if match:
            yield tuple(current)
        for i, row in enumerate(current):
            if match or row.end_ns < late_cutoff:
                current[i] = next(cursors[i], None)


def pct(values, *levels):
    values = sorted(values)
    if not values:
        return "-"
    result = []
    for level in levels:
        pos = (len(values) - 1) * level / 100
        lo = int(pos)
        result.append(f"{values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (pos - lo):.2f}")
    return "/".join(result)


def bandwidth(samples):
    # Ratio of sums, in decimal GB/s. Include zero-load calls in full-kernel time.
    valid = [(size, us) for size, us in samples if size is not None and us > 0]
    if not valid or not any(size for size, _ in valid):
        return "-"
    return f"{sum(n for n, _ in valid) / sum(t for _, t in valid) / 1000:.2f}"


def peak_mean(groups, attr):
    ratios = []
    for ops in groups:
        values = [getattr(op, attr) for op in ops]
        if None not in values and sum(values):
            ratios.append(max(values) / mean(values))
    return pct(ratios, 50, 99)


def payload_mb(ops, rounds):
    if any(op.size is None for op in ops):
        return "-"
    return f"{sum(op.size for op in ops) / rounds / MB:.3f}"


def wait_ms(ops, rounds):
    waits = [op.wait for op in ops if op.wait is not None]
    return f"{sum(waits) / rounds / 1000:.3f}" if waits else "-"


def operator_stats(kind, ops, rounds):
    pairs = [(op.size, op.fetch if kind == "Fetch" else op.us) for op in ops]
    times = [us for _, us in pairs]
    print(
        f"{kind:6} {len(ops):5} {len(ops) / rounds:10.2f} {payload_mb(ops, rounds):>10} "
        f"{sum(times) / rounds / 1000:12.3f}  "
        f"{mean(times):.2f}/{pct(times, 50, 90, 99, 100):<31} {bandwidth(pairs)}"
    )
    bins = defaultdict(list)
    for size, us in pairs:
        if size:
            bins[bisect_left(BUCKETS_MB, size / MB)].append((size, us))
    for i, bucket in sorted(bins.items()):
        low, high = (0, *BUCKETS_MB)[i], (*BUCKETS_MB, "inf")[i]
        bw = [n / t / 1000 for n, t in bucket if t > 0]
        print(
            f"  {kind} ({low},{high}]MB n={len(bucket)} p50/p99 us={pct((t for _, t in bucket), 50, 99)} "
            f"GB/s={bandwidth(bucket)} p10/p50={pct(bw, 10, 50)}"
        )


def rank_stats(dp, ops, rounds):
    gather = [op for op in ops if op.kind == "Gather"]
    print(
        f"{dp:2} {payload_mb(ops, rounds):>11} {sum(op.us for op in ops if op.kind == 'V2') / rounds / 1000:7.3f} "
        f"{bandwidth((op.size, op.fetch) for op in ops if op.fetch):>11} "
        f"{sum(op.us for op in gather) / rounds / 1000:11.3f} {bandwidth((op.size, op.us) for op in gather):>12} "
        f"{wait_ms(ops, rounds):>9} {pct((op.us for op in gather), 99):>12}"
    )


def tails(kind, groups):
    peers = defaultdict(list)
    calls = []
    for idx, group in enumerate(groups, 1):
        for row in group:
            for op in row.reads:
                if op.kind == kind:
                    peers[idx, op.layer].append(op)
                    calls.append((idx, row, op))
    dp_count = len(groups[0])
    if dp_count > 1:
        full = [ops for ops in peers.values() if len(ops) == dp_count]
        print(
            f"{kind} same-layer DP peak/mean p50/p99 ({len(full)}/{len(peers)}) "
            f"bytes={peak_mean(full, 'size')} time={peak_mean(full, 'us')} Fetch={peak_mean(full, 'fetch')}"
        )
    for idx, row, op in sorted(calls, key=lambda p: p[2].us, reverse=True)[:3]:
        details = (
            f"step={row.step} owner={op.owner} layer={op.layer} bytes={op.size}"
            if op.size is not None
            else f"read_index={op.layer}"
        )
        if op.fetch:
            details += f" fetch_us={op.fetch:.2f} fetch_GB/s={bandwidth([(op.size, op.fetch)])}"
        if op.wait is not None:
            details += f" wait_us={op.wait:.2f}"
        print(f"  {kind} round={idx} DP{row.dp} us={op.us:.2f} GB/s={bandwidth([(op.size, op.us)])} {details}")


def report(ranks):
    groups = list(aligned(ranks))
    print(
        "DP:replays",
        " ".join(f"{dp}:{len(rank)}" for dp, rank in sorted(ranks.items())),
        f"| aligned={len(groups)} (end skew <=5ms)",
    )
    if not groups:
        print("No aligned replays. Check rank clocks and capture ranges.")
        return
    by_kind, by_dp = defaultdict(list), defaultdict(list)
    followers = defaultdict(list)
    for idx, group in enumerate(groups):
        for row in group:
            by_dp[row.dp].extend(row.reads)
            for op in row.reads:
                by_kind[op.kind].append(op)
                if op.kind == "Gather" and op.owner is not None:
                    followers[idx, row.dp, op.owner].append(op)
    ops = [op for calls in by_kind.values() for op in calls]
    sizes = sum(op.size is not None for op in ops)
    fetch = [op for op in by_kind.get("V2", []) if op.fetch]
    expected = sum(op.kind == "V2" and bool(op.size) for op in ops)
    waits = [op.wait for op in ops if op.wait is not None]
    rounds = len(groups) * len(ranks)
    print(
        f"Payload={sizes}/{len(ops)} zero={sum(op.size == 0 for op in ops)} "
        f"Fetch timing={len(fetch)}/{expected} positive V2 | main wait proxy n={len(waits)} "
        f"ms/rank-round={wait_ms(ops, rounds)} p99/max us={pct(waits, 99, 100)}"
    )
    if sizes < len(ops):
        print("WARNING missing payload. BW covers labelled tasks only. Unlabelled layers are read ordinals.")
    print("Op      N    calls/round   MB/round  sum_ms/round  mean/p50/p90/p99/max us             GB/s")
    for kind, calls in sorted(by_kind.items()):
        operator_stats(kind, calls, rounds)
    if fetch:
        operator_stats("Fetch", fetch, rounds)
    trace.print_stages([op.stages for op in by_kind.get("V2", []) if op.stages])
    print("DP | MB/round | V2 ms | Fetch GB/s | Gather ms | Gather GB/s | wait ms | Gather p99 us")
    for dp, calls in sorted(by_dp.items()):
        rank_stats(dp, calls, len(groups))
    same = [g for g in followers.values() if len(g) > 1 and g[0].size and len({op.size for op in g}) == 1]
    if same:
        print(f"Equal bytes, same DP/round/owner: groups={len(same)} time peak/mean p50/p99={peak_mean(same, 'us')}")
    for kind in sorted(by_kind):
        tails(kind, groups)


def run(root, timestamps=()):
    records = [json.loads(p.read_bytes()) for p in root.rglob("kvaf_traffic_*.json")]
    paths = {}
    probes = {int(t): [] for t in timestamps}
    for name in (
        "ascend_pytorch_profiler_*.db",
        "trace_view_kvaf.json.gz",
        "trace_view_kvaf.json",
        "trace_view.json.gz",
        "trace_view.json",
    ):
        for path in root.rglob(name):
            paths[path.parent] = path
    if root.is_file():
        paths[root.parent] = root
    print(
        f"=== KVAF input check | {root} | sources={len(paths)} sidecars={len(records)} "
        f"frames={sum(len(r['frames']) for r in records)} ==="
    )
    captures = []
    for path in sorted(paths.values()):
        rows = load_capture(path, records, probes)
        if rows:
            shapes = graph_shapes(path.with_name("kernel_details.csv"), {r.model for r in rows})
            captures.append((rows, shapes))
    for target, hits in probes.items():
        if not hits:
            print(f"CHECK {target}: no KVAF read within 1 us")
            continue
        for diff, text in sorted(hits):
            print(f"CHECK {target} delta_ns={diff} {text}")
    if not captures:
        raise ValueError(f"No FULL KVAF decode graphs in {root}. Run analyse_profiling_with_kvaf_bandwidth.py first.")
    groups = []
    last = 0
    for rows, shapes in sorted(captures, key=lambda item: item[0][0].end_ns):
        if not groups or rows[0].end_ns > last + MAX_SKEW_NS:
            groups.append(({}, set()))
            last = rows[-1].end_ns
        ranks, labels = groups[-1]
        dp = rows[0].dp
        if dp in ranks:
            raise ValueError(f"Overlapping captures for DP{dp}. Select one TP1 service directory.")
        ranks[dp] = rows
        labels.update(shapes.values())
        last = max(last, rows[-1].end_ns)
    for i, (ranks, labels) in enumerate(groups, 1):
        print(f"=== KVAF #{i} graph BS/Q={','.join(sorted(labels)) or '?'} | {root.name} ===")
        report(ranks)
    print("=== END KVAF ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--at-ns", type=int, nargs="+", default=(), help="Raw kernel start timestamps in ns")
    args = parser.parse_args()
    try:
        run(args.directory, args.at_ns)
    except (ValueError, sqlite3.Error) as error:
        parser.error(str(error))
