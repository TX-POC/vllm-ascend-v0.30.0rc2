# SPDX-License-Identifier: Apache-2.0
"""Inspect committed D scheduler admission records without loading worker traces."""

import argparse
import math
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from benchmark_metrics import linear_quantile
from kvaf_pd_performance_report import snapshots

STAGES = (
    "queue_to_dispatch_ms",
    "frontend_to_queue_ms",
    "queue_to_first_attempt_ms",
    "pd_admission_wait_ms",
    "block_alloc_wait_ms",
    "queue_to_bound_ms",
    "metadata_dispatch_wait_ms",
)
STATE = (
    "running",
    "waiting",
    "skipped",
    "pd_requests",
    "max_num_seqs",
    "free_blocks",
    "total_blocks",
    "reserved_blocks",
    "watermark_blocks",
)


def _wall_ns(value):
    try:
        seconds = float(value)
    except ValueError:
        seconds = datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    if not math.isfinite(seconds * 1e9) or seconds < 0:
        raise ValueError("invalid wall time")
    return round(seconds * 1_000_000_000)


def _number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _count(value):
    return str(value) if type(value) is int and value >= 0 else "-"


def _state(snapshot):
    if not isinstance(snapshot, dict):
        return "-"
    return "/".join(_count(snapshot.get(key)) for key in STATE)


def _reason(row):
    # Schedulers without decision hooks still emit queue and dispatch times.
    return row.get("first_reason") or ("none" if row.get("admitted") is not None else "unknown")


def _collect(captures, args):
    rows, ranks, missing_wall = [], Counter(), 0
    print("Capture counters cover all phases and the entire checkpoint, including outside the selected window.")
    for header, checkpoint, records, _ in captures:
        rank = header.get("dp_rank")
        count = 0
        for record in records:
            if record["kind"] != "d_admission":
                continue
            for name in ("first", "admitted"):
                if record.get(name) is not None and not isinstance(record[name], dict):
                    raise ValueError(f"{header['capture_id']}: invalid {name} snapshot")
            wall = record.get("queued_wall_ns")
            if args.since is not None or args.until is not None:
                if type(wall) is not int or wall <= 0:
                    missing_wall += 1
                    continue
                if (args.since is not None and wall < args.since) or (args.until is not None and wall >= args.until):
                    continue
            queued, dispatch = record.get("queued_ns"), record.get("dispatch_ns")
            elapsed = None
            if type(queued) is int and type(dispatch) is int and 0 < queued <= dispatch:
                elapsed = (dispatch - queued) / 1e6
            rows.append(dict(record, dp=rank, queue_to_dispatch_ms=elapsed))
            count += 1
        if count:
            ranks[rank] += 1
        print(
            f"DP={rank} capture={header['capture_id']} selected={count} "
            f"dropped={checkpoint['dropped']} errors={checkpoint['errors']} "
            f"unwritten={checkpoint['enqueued'] - checkpoint['written']} "
            f"admission_pending={_count(checkpoint.get('admission_pending'))} "
            f"cancelled={_count(checkpoint.get('admission_cancelled'))} closed={checkpoint.get('closed', '-')} "
            f"reason={checkpoint.get('reason') or '-'} drops={checkpoint.get('drop_reasons', {})}"
        )
        if count and (checkpoint["dropped"] or checkpoint["errors"] or checkpoint.get("reason")):
            print("NOTE: incomplete capture. Retained observations may not represent the full request population.")
    if missing_wall:
        print(f"NOTE: excluded {missing_wall} rows with unknown queue wall time")
    if any(n > 1 for n in ranks.values()):
        print("NOTE: multiple captures per DP rank, possibly mixed runs. Narrow --since/--until or select directories.")
    return rows


def _report(rows, top):
    print(f"D scheduler admissions={len(rows)} (all request phases, scheduler timing only)")
    print("Queue to dispatch includes queue to bound plus metadata dispatch. Retry intervals overlap queue to bound.")
    print(f"{'Stage (ms)':<30} {'N':>6} {'Mean':>11} {'P50':>11} {'P90':>11} {'P99':>11} {'Max':>11}")
    for stage in STAGES:
        values = sorted(r[stage] for r in rows if _number(r.get(stage)))
        if values:
            metrics = [statistics.fmean(values), *(linear_quantile(values, q) for q in (0.50, 0.90, 0.99)), values[-1]]
            print(f"{stage:<30} {len(values):>6}", " ".join(f"{v:11.3f}" for v in metrics))
        else:
            print(f"{stage:<30} {0:>6} UNAVAILABLE")
    reasons = Counter(map(_reason, rows))
    print("First observed reason", dict(reasons.most_common()))
    for field in ("pd_rejections", "block_alloc_failures"):
        counts = [row[field] for row in rows if type(row.get(field)) is int]
        if counts:
            print(f"{field}  affected={sum(n > 0 for n in counts)}/{len(counts)}  rejections={sum(counts)}")
        else:
            print(f"{field}  UNAVAILABLE")
    ranked = sorted(
        (r for r in rows if r["queue_to_dispatch_ms"] is not None),
        key=lambda r: r["queue_to_dispatch_ms"],
        reverse=True,
    )
    print(f"Slowest admissions (ms), unranked={len(rows) - len(ranked)}. State: {'/'.join(STATE)}")
    print(
        "Queued(local) DP Generation Tokens Total Frontend FirstAttempt PDWait BlockWait Bound Dispatch "
        "Reason PDReject BlockFail FirstState AdmittedState AllocatedBlocks Scheduler Request"
    )
    for row in ranked[:top]:
        wall = row.get("queued_wall_ns")
        stamp = datetime.fromtimestamp(wall / 1e9).isoformat(timespec="milliseconds") if _number(wall) else "-"
        times = [f"{row[k]:.3f}" if _number(row.get(k)) else "-" for k in STAGES]
        print(
            stamp,
            row["dp"],
            row.get("generation") or "-",
            _count(row.get("tokens")),
            *times,
            _reason(row),
            _count(row.get("pd_rejections")),
            _count(row.get("block_alloc_failures")),
            _state(row.get("first")),
            _state(row.get("admitted")),
            _count((row.get("admitted") or {}).get("allocated_blocks")),
            row.get("scheduler") or "-",
            row.get("request") or "-",
        )


def main(argv):
    parser = argparse.ArgumentParser(prog="kvaf_pd_transfer_stats.py admission", description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--since", type=_wall_ns, help="inclusive queue time, Unix seconds or local ISO datetime")
    parser.add_argument("--until", type=_wall_ns, help="exclusive queue time, Unix seconds or local ISO datetime")
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--max-input-bytes", type=int, default=268435456)
    parser.add_argument("--max-records", type=int, default=1000000)
    args = parser.parse_args(argv)
    if min(args.top, args.max_input_bytes, args.max_records) < 1:
        parser.error("top and input limits must be positive")
    if args.since is not None and args.until is not None and args.since >= args.until:
        parser.error("--since must precede --until")
    try:
        captures, notes = snapshots(args.captures, args.max_input_bytes, args.max_records, admission_only=True)
        for note in notes:
            print(f"NOTE: {note}")
        rows = _collect(captures, args)
        if not rows:
            raise ValueError("no committed D admissions in this window")
        _report(rows, args.top)
        return 0
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        print(f"Cannot analyze D admission: {error}", file=sys.stderr)
        return 2
