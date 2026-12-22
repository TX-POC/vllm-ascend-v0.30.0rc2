# SPDX-License-Identifier: Apache-2.0
"""Analyse TorchNPU profiling data and add KVAF payload and bandwidth to the traces.

Run python3 scripts/analyse_profiling_with_kvaf_bandwidth.py profiling/<run> after stop_profile.
Whole-kernel throughput includes computation and waits. Only fetch_BW uses
LIFetchV2's device Fetch window. Updates trace_view.json or trace_view.json.gz in place.
"""

import argparse
import csv
import gzip
import json
import shutil
from bisect import bisect_left, bisect_right
from collections import defaultdict
from decimal import Decimal
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

CONFIG = ("backend", "batch", "bpr", "score_aics", "post_aivs", "fetch_aivs")
STAGES = (
    "score_us",
    "post_start_us",
    "post_first_us",
    "post_last_us",
    "post_lag_us",
    "topk_us",
    "lidu_us",
    "post_finish_us",
    "fetch_start_us",
    "fetch_end_us",
    "post_gap_us",
    "cq_gap_us",
)
BUCKETS_MB = (0, 0.5, 1, 2, 4, 8, 16, float("inf"))
MARKER = "kvaf: traffic "
EXECUTE = "MODEL_EXECUTE"
WAIT = "MODEL_WAIT_COMPLETE"
REPLAY = "AscendCL@aclmdlRIExecuteAsync"
LAUNCH = "AscendCL@aclrtLaunchKernelWithHostArgs"
GETS = ("KvafExecuteBatchGet", "KvafAicpuGatherRead", "KvafAicpuCpuPushScatter", "KvafGatherBatchGet")
PUTS = ("KvafExecuteBatchPut", "KvafAicpuBatchPut")


def start(event):
    # ts can be a microsecond string with 16 digits before the decimal point.
    return Decimal(str(event["ts"])) * 1000


def end(event):
    return start(event) + Decimal(str(event["dur"])) * 1000


def connection(event):
    fields = event.get("args") or {}
    return fields.get("connection_id", fields.get("connectionId"))


def model_id(event):
    fields = event.get("args") or {}
    return fields.get("Model Id", fields.get("modelId"))


def window(events, lo, hi):
    return events[bisect_left(events, lo, key=start) : bisect_right(events, hi, key=start)]


def annotate(event, layer, size):
    fields = event["args"]
    fields.update({"layer": layer, "size(Byte)": size})
    if float(event["dur"]) > 0:
        fields["effective_BW(GB/s)"] = round(size / (float(event["dur"]) * 1000), 6)


def annotate_graph(tasks, record, frame, samples=None):
    groups, widths, tokens = record["owners"], record["token_bytes"], frame["tokens"]
    fetch = frame.get("fetch_us") or [None] * len(groups)
    if not len(groups) == len(widths) == len(tokens) == len(fetch) or any(n < 0 for n in tokens):
        return False
    # The owner produces the next layer's plan. Each follower joins the last
    # Get before it submits the next, including when the owner is also Gather.
    layout = [(i, layer) for i, group in enumerate(groups) for layer in group]
    if len(tasks) != len(layout) or any(start(a) == start(b) for a, b in zip(tasks, tasks[1:])):
        return False
    fused = record["backend"] == "li_fetch"
    for task, (i, layer) in zip(tasks, layout, strict=True):
        if task["name"].startswith("lifetch_v2_") != (fused and layer == groups[i][0]):
            return False
    for task, (i, layer) in zip(tasks, layout, strict=True):
        size = tokens[i] * widths[i]
        annotate(task, layer, size)
        fields = task["args"]
        fields.update(owner=i, step=frame["step"], tokens=tokens[i])
        owner = fused and layer == groups[i][0]
        if owner and "score_us" in fields:
            for field in (*STAGES, *CONFIG):
                fields.pop(field, None)
        if owner and fetch[i] and 0 < fetch[i] <= float(task["dur"]) and size:
            fields["fetch_us"] = fetch[i]
            fields["fetch_BW(GB/s)"] = round(size / (fetch[i] * 1000), 6)
        else:
            fields.pop("fetch_us", None)
            fields.pop("fetch_BW(GB/s)", None)
        stages = frame.get("stages")
        if owner and stages and len(stages) == len(groups) and stages[i]:
            stage = stages[i]
            if not 0 < stage["score_us"] <= stage["post_last_us"] <= float(task["dur"]):
                continue
            fields.update(frame["config"])
            fields.update({key: stage[key] for key in STAGES if key in stage})
            fields["post_gap_us"] = round(stage["post_last_us"] - stage["score_us"], 3)
            if "fetch_us" in fields and "fetch_end_us" in stage and stage["fetch_end_us"] <= float(task["dur"]):
                fields["cq_gap_us"] = round(stage["fetch_end_us"] - stage["post_last_us"], 3)
            else:
                fields.pop("fetch_start_us", None)
                fields.pop("fetch_end_us", None)
            if samples is not None:
                samples.append(dict(stage_row(task, None), rounds=stage["rounds"]))
    return True


def replay_tasks(marker, replay, boundaries, reads):
    lo, hi = start(marker), end(marker)
    launches = [x for x in window(replay, lo, hi) if x["tid"] == marker["tid"] and end(x) <= hi]
    if len(launches) != 1 or connection(launches[0]) is None:
        return []
    key = connection(launches[0])
    pair = boundaries[EXECUTE, key] + boundaries[WAIT, key]
    if len(pair) != 2 or pair[0]["name"] != EXECUTE or pair[1]["name"] != WAIT:
        return []
    first, last = pair
    model = model_id(first)
    if model is None or model_id(last) != model or first["tid"] != last["tid"]:
        return []
    lo, hi = start(first), end(last)
    return [x for x in window(reads, lo, hi) if model_id(x) == model and end(x) <= hi]


def annotate_eager(calls, launches, kernels, covered, *, write):
    by_id = defaultdict(list)
    for event in kernels:
        if connection(event) is not None:
            by_id[connection(event)].append(event)
    matched = 0
    for call in calls:
        lo, hi = call["start_ns"], call["end_ns"]
        ids = {connection(x) for x in window(launches, lo, hi) if x["tid"] == call["tid"]}
        selected = [x for cid in ids for x in by_id[cid]]
        # BatchPut finishes before returning, even when the worker thread
        # has no CPU scope in the trace. An asynchronous Get can finish later.
        if not ids and write:
            selected = [x for x in window(kernels, lo, hi) if end(x) <= hi]
        if len(selected) != 1:
            continue
        if id(selected[0]) in covered:
            raise ValueError("two transfers matched the same kernel")
        covered.add(id(selected[0]))
        annotate(selected[0], call["layer"], call["bytes"])
        matched += 1
    return matched


def annotate_capture(events, records, samples=None):
    markers, boundaries = defaultdict(list), defaultdict(list)
    reads, writes, replay, launches = [], [], [], []
    for event in events:
        if event.get("ph") != "X" or "dur" not in event:
            continue
        name = event.get("name", "")
        if name.startswith(MARKER):
            markers[event["pid"], int(name[len(MARKER) :])].append(event)
        elif name == REPLAY:
            replay.append(event)
        elif name == LAUNCH:
            launches.append(event)
        elif name in (EXECUTE, WAIT):
            boundaries[name, connection(event)].append(event)
        elif name.startswith(GETS) or name == "lifetch_v2_0":
            reads.append(event)
        elif name.startswith(PUTS):
            writes.append(event)
    matches = [record for record in records if any((record["pid"], f["step"]) in markers for f in record["frames"])]
    for tasks in (reads, writes, replay, launches):
        tasks.sort(key=start)
    if not matches and launches:
        # A pure Prefill capture has no FULL graph markers.
        pids = {e.get("pid") for e in events if e.get("cat") == "cpu_op"}
        matches = [
            r
            for r in records
            if r["pid"] in pids
            and any(
                start(launches[0]) <= c["end_ns"] and c["start_ns"] <= end(launches[-1])
                for c in r["puts"] + r.get("gets", [])
            )
        ]
    if len(matches) != 1:
        raise ValueError(f"expected one matching KVAF sidecar, found {len(matches)}")
    record = matches[0]
    covered = set()
    steps = 0
    for frame in record["frames"]:
        spans = markers[record["pid"], frame["step"]]
        if len(spans) == 1:
            tasks = replay_tasks(spans[0], replay, boundaries, reads)
            if any(id(task) in covered for task in tasks):
                raise ValueError("two frames matched the same graph replay")
            if tasks and annotate_graph(tasks, record, frame, samples):
                covered.update(map(id, tasks))
                steps += 1
    gets = record.get("gets", [])
    prefill = annotate_eager(gets, launches, reads, covered, write=False)
    puts = annotate_eager(record["puts"], launches, writes, covered, write=True)
    if not steps and not puts and not prefill:
        raise ValueError("no unambiguous KVAF match")
    return (
        f"graphs {steps}/{len(record['frames'])}, prefill Get {prefill}/{len(gets)}, Put {puts}/{len(record['puts'])}"
    )


def annotate_file(path, records, rows):
    # Keep only one worker's trace in memory.
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as src:
        data = json.load(src)
    samples = []
    summary = annotate_capture(data if isinstance(data, list) else data["traceEvents"], records, samples)
    if samples:
        prefixes = (parent.name.partition("_")[0] for parent in path.absolute().parents)
        dp = next((int(p[2:]) for p in prefixes if p.startswith("dp") and p[2:].isdigit()), None)
        rows.extend(dict(row, dp=dp, capture=str(path)) for row in samples)
    # Close the entire stream (including any gzip footer) before replacing the input.
    with TemporaryDirectory(dir=path.parent) as temp:
        output = Path(temp) / path.name
        with opener(output, "wt", encoding="utf-8") as dst:
            json.dump(data, dst, ensure_ascii=False, separators=(",", ":"))
        shutil.copymode(path, output)
        output.replace(path)
    print(f"{summary} -> {path}")

    # Older exports left a second, uncompressed trace. Only remove an exact duplicate.
    legacy = path.with_name("trace_view_kvaf.json")
    if legacy.is_file() and not legacy.is_symlink():
        with opener(path, "rb") as current, legacy.open("rb") as previous:
            while chunk := current.read(shutil.COPY_BUFSIZE):
                if previous.read(len(chunk)) != chunk:
                    return
            if previous.read(1):
                return
        legacy.unlink()


def stage_row(event, dp):
    """Extract one owner call. Never derive missing stages from kernel duration."""
    args = event.get("args", {})
    if event.get("name") != "lifetch_v2_0" or "score_us" not in args:
        return None
    fields = {
        key: args.get(key)
        for key in (*CONFIG, "step", "owner", "layer", "tokens", "size(Byte)", "fetch_us", "fetch_BW(GB/s)", *STAGES)
    }
    return dict(dp=dp, start_ns=int(start(event)), v2_us=float(event["dur"]), **fields)


def print_stages(rows):
    if not rows:
        return
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in CONFIG)].append(row)
    print("LIFetchV2 stages | us from first Score | PostFirst/Last = row completion before CQ wait")
    print("Score = last Score end | PostGap = PostLast - Score | CQGap = FetchEnd - PostLast (signed)")
    print("P50 per call | PostLag = Post start - Score ready | Lag/TopK/LIDU/Finish averaged over scored Q lanes")
    columns = (
        ("V2", "v2_us"),
        ("Score", "score_us"),
        ("PostFirst", "post_first_us"),
        ("PostLast", "post_last_us"),
        ("PostGap", "post_gap_us"),
        ("FetchStart", "fetch_start_us"),
        ("FetchEnd", "fetch_end_us"),
        ("FetchUs", "fetch_us"),
        ("CQGap", "cq_gap_us"),
        ("PostLag", "post_lag_us"),
        ("TopK", "topk_us"),
        ("LIDU", "lidu_us"),
        ("Finish", "post_finish_us"),
    )
    titles = " ".join(f"{name:>{max(7, len(name))}}" for name, _ in columns)
    for config, calls in sorted(groups.items()):
        print(" ".join(f"{k}={v}" for k, v in zip(CONFIG, config)))
        rounds = defaultdict(list)
        for call in calls:
            previous = None
            for index, begin, finish, post in call.get("rounds", ()):
                interval = finish - previous if previous is not None else None
                rounds[index].append((begin, finish, post, interval))
                previous = finish
        if rounds:
            print("BPR group P50 | n | ScoreStart ScoreEnd PostLast ScoreEndDelta (us)")
            for index, group in sorted(rounds.items()):
                starts, ends, posts, intervals = zip(*group, strict=True)
                deltas = [x for x in intervals if x is not None]
                delta = f"{median(deltas):.1f}" if deltas else "-"
                print(
                    f"{index:13} {len(group):5} {median(starts):10.1f} {median(ends):8.1f} "
                    f"{median(posts):8.1f} {delta:>13}"
                )
        print(f"       MB     n {titles}  Score/PostLast/CQ p99")
        bins = defaultdict(list)
        for call in calls:
            bins[bisect_left(BUCKETS_MB, call["size(Byte)"] / 1e6)].append(call)
        for idx, samples in sorted(bins.items()):
            label = "zero" if not idx else f"({BUCKETS_MB[idx - 1]},{BUCKETS_MB[idx]}]"
            values = []
            for name, key in columns:
                data = [s[key] for s in samples if s[key] is not None]
                value = f"{median(data):.1f}" if data else "-"
                values.append(value.rjust(max(7, len(name))))
            tail = []
            for key in ("score_us", "post_last_us", "fetch_end_us"):
                data = sorted(s[key] for s in samples if s[key] is not None)
                tail.append(f"{data[ceil(0.99 * len(data)) - 1]:.1f}" if data else "-")
            print(f"{label:>9} {len(samples):5} " + " ".join(values) + "  " + "/".join(tail))


def export_stages(root, rows):
    if not rows:
        return
    print_stages(rows)
    path = root / "lifetch_v2_stages.csv"
    # A round is a BPR group inside one invocation, not a graph replay.
    round_path = root / "lifetch_v2_rounds.csv"
    with (
        path.open("w", newline="", encoding="utf-8") as dst,
        round_path.open("w", newline="", encoding="utf-8") as detail,
    ):
        writer = csv.DictWriter(dst, fieldnames=[k for k in rows[0] if k != "rounds"], extrasaction="ignore")
        writer.writeheader()
        rounds = csv.writer(detail)
        ids = ("capture", "dp", "step", "owner", "layer", "start_ns")
        rounds.writerow((*ids, "bpr_round", "score_start_us", "score_end_us", "post_end_us"))
        for row in rows:
            writer.writerow(row)
            for group in row["rounds"]:
                rounds.writerow([row[k] for k in ids] + group)
    print(f"LIFetchV2 {len(rows)} calls -> {path} and {round_path}")


def trace_paths(root):
    return sorted(root.rglob("trace_view.json")) + sorted(root.rglob("trace_view.json.gz"))


def run(root):
    records = [json.loads(p.read_bytes()) for p in root.rglob("kvaf_traffic_*.json")]
    if not records:
        raise ValueError(f"No KVAF traffic sidecars in {root}")
    traces = trace_paths(root)
    if not traces and any(root.rglob("*_ascend_pt")):
        from torch_npu.profiler.profiler import analyse

        analyse(profiler_path=str(root))
        traces = trace_paths(root)
    if not traces:
        raise ValueError(f"No TorchNPU trace_view.json in {root}")
    count = 0
    rows = []
    for path in traces:
        try:
            annotate_file(path, records, rows)
        except ValueError as exc:
            print(f"Skipping {path} ({exc})")
            continue
        count += 1
    if not count:
        raise ValueError("No KVAF traces matched")
    export_stages(root, rows)
    if not rows and any(record["backend"] == "li_fetch" for record in records):
        print("No valid LIFetchV2 stage timings. Check for new FULL Decode captures and calibrated clocks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if not args.root and not args.directory:
        parser.error("pass the profile root containing both the KVAF sidecars and TorchNPU captures")
    try:
        run(args.root or args.directory)
    except ValueError as error:
        parser.error(str(error))
