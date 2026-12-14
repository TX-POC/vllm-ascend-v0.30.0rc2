#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""P-side diagnostics for a single vLLM API process with internal DP.

  python scripts/p_dp_audit.py metrics before.prom after.prom
  python scripts/p_dp_audit.py serve MODEL [usual vllm serve options] 2>&1 | tee p.log
  python scripts/p_dp_audit.py report p.log

metrics reads offline Prometheus snapshots from the same P endpoint. Capture
both when idle, before and after one run. report needs only the standard library.
serve runs the original vLLM CLI in this process with two observation hooks.
No prompt text, request IDs, model outputs, or headers are logged. A pick is an
API routing decision, not an acknowledgment of delivery. A finish is a native
engine completion (including cancellations), not the end of KV transfer.
Use a short diagnostic replica. Revert by using the original vllm command.
"""

import argparse
import collections
import inspect
import json
import os
import sys
import time

MARK = "P_DP_AUDIT "


def emit(event, **fields):
    try:
        row = dict(event=event, pid=os.getpid(), t_ns=time.monotonic_ns(), **fields)
        print(MARK + json.dumps(row, separators=(",", ":")), file=sys.stderr, flush=True)
    except Exception:
        pass


def install(client_class):
    pick = client_class.get_core_engine_for_request
    handler = inspect.getattr_static(client_class, "process_engine_outputs", None)

    def trace_pick(self, request):
        try:
            engines = list(self.core_engines)
            ranks = list(self.engine_ranks_managed)
            counts = [list(x) for x in self.lb_engines]
            before = getattr(self, "engine_inflight", None)
            inflight = [before.get(e, 0) for e in engines] if before is not None else None
            token_ids = getattr(request, "prompt_token_ids", None)
            args = dict(
                ranks=ranks,
                counts=counts,
                inflight=inflight,
                start=getattr(self, "eng_start_index", None),
                pinned=getattr(request, "data_parallel_rank", None) is not None,
                tokens=len(token_ids) if token_ids is not None else None,
            )
        except Exception as err:
            args = None
            emit("error", where="snapshot", kind=type(err).__name__)
        chosen = pick(self, request)
        if args is not None:
            try:
                emit("pick", rank=ranks[engines.index(chosen)], **args)
            except Exception as err:
                emit("error", where="pick", kind=type(err).__name__)
        return chosen

    # The native listener obtains this callback from the class, not from an instance.
    if not isinstance(handler, staticmethod) or not inspect.iscoroutinefunction(handler.__func__):
        raise RuntimeError("Incompatible vLLM completion callback. Use metrics mode instead.")
    original = handler.__func__

    async def trace_finish(self, outputs):
        counts = collections.Counter()
        missing = 0
        try:
            done = outputs.finished_requests
            if done:
                # Do not consume an iterator shared with the original handler.
                if not isinstance(done, (set, tuple, list, frozenset, dict)):
                    raise TypeError("unexpected finished_requests container")
                ranks = dict(zip(self.core_engines, self.engine_ranks_managed))
                for rid in done:
                    rank = ranks.get(self.reqs_in_flight.get(rid))
                    if rank is None:
                        missing += 1
                    else:
                        counts[rank] += 1
        except Exception as err:
            emit("error", where="finish", kind=type(err).__name__)
        result = await original(self, outputs)
        if counts or missing:
            emit("finish", counts=dict(counts), missing=missing)
        return result

    client_class.get_core_engine_for_request = trace_pick
    client_class.process_engine_outputs = staticmethod(trace_finish)


def serve():
    import vllm
    from vllm.entrypoints.cli.main import main
    from vllm.v1.engine.core_client import DPLBAsyncMPClient

    install(DPLBAsyncMPClient)
    emit("start", version=str(vllm.__version__))
    sys.argv[0] = "vllm"
    return main()


def report(filename):
    picked, finished, first, pinned, tokens = (collections.Counter() for _ in range(5))
    ranks, pids, unknown_tokens = set(), set(), set()
    seen_finish, errors, missing, starts = False, 0, 0, 0
    decoder = json.JSONDecoder()
    with open(filename, encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if MARK not in line:
                continue
            try:
                row, _ = decoder.raw_decode(line.split(MARK, 1)[1])
            except ValueError:
                errors += 1
                continue
            if not isinstance(row, dict) or "pid" not in row or "event" not in row:
                errors += 1
                continue
            pids.add(row["pid"])
            event = row["event"]
            if event == "start":
                starts += 1
            elif event == "pick":
                rank = row["rank"]
                ranks.update(row["ranks"])
                picked[rank] += 1
                first[rank] += int(not seen_finish)
                pinned[rank] += int(row["pinned"])
                if row["tokens"] is None:
                    unknown_tokens.add(rank)
                else:
                    tokens[rank] += row["tokens"]
            elif event == "finish":
                seen_finish = True
                missing += row["missing"]
                for k, v in row["counts"].items():
                    finished[int(k)] += v
            elif event == "error":
                errors += 1
    if not picked or len(pids) != 1 or starts > 1:
        raise ValueError("Need one API process, one launch and at least one pick. Check internal DP and stderr.")
    print("DP   picks   pick%   pre_first_finish   pinned   native_done   pick-done   prompt_tokens")
    for rank in sorted(ranks):
        p, f = picked[rank], finished[rank]
        tok = "-" if rank in unknown_tokens else tokens[rank]
        print(
            f"{rank:2} {p:7} {100 * p / sum(picked.values()):6.1f} {first[rank]:18} "
            f"{pinned[rank]:8} {f:13} {p - f:11} {tok:>15}"
        )
    print(f"Unmapped finishes={missing}, probe errors={errors}. pre_first_finish counts picks before any completion.")
    if missing or errors or picked != finished:
        print("Check for a partial log, aborts, submission errors, or a run still in progress.")


def read_prom(filename):
    from prometheus_client.parser import text_string_to_metric_families

    names = {
        "vllm:request_success_total": "done",
        "vllm:prompt_tokens_total": "prompt",
        "vllm:prompt_tokens_by_source_total": "computed",
        "vllm:num_requests_running": "run",
        "vllm:num_requests_waiting": "wait",
    }
    rows = collections.defaultdict(dict)
    with open(filename, encoding="utf-8") as stream:
        for family in text_string_to_metric_families(stream.read()):
            for sample in family.samples:
                key = names.get(sample.name)
                labels = sample.labels
                if not key or "engine" not in labels:
                    continue
                if key == "computed" and labels.get("source") != "local_compute":
                    continue
                group = (labels.get("model_name", "?"), labels["engine"])
                row = rows[group]
                if key != "done" and key in row:
                    raise ValueError(f"Ambiguous {key} series for {group}. Use one P endpoint.")
                row[key] = row.get(key, 0) + sample.value
    return dict(rows)


def compare(a, b):
    if not a or set(a) != set(b):
        raise ValueError("Missing or changed engine labels. Use two snapshots from the same P process.")
    print("model engine   done   prompt_tokens   local_compute   run_start/end   wait_start/end")
    for key in sorted(a):
        old, new = a[key], b[key]
        vals = []
        for name in ("done", "prompt", "computed"):
            if name not in old or name not in new:
                vals.append("-")
            elif new[name] < old[name]:
                raise ValueError("Counters decreased. Check for restarts or a reversed interval.")
            else:
                vals.append(str(int(new[name] - old[name])))
        for k in ("run", "wait"):
            vals.append("/".join(str(int(row[k])) if k in row else "-" for row in (old, new)))
        print(*key, *vals, sep="\t")
    print("done is completion count across finish reasons. Use a fully drained, error-free workload for comparison.")


def main():
    if sys.argv[1:2] == ["serve"]:
        return serve()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("serve", help="run the original vllm serve command with temporary routing probes")
    modes.add_parser("report").add_argument("log")
    metrics = modes.add_parser("metrics")
    metrics.add_argument("before")
    metrics.add_argument("after")
    args = parser.parse_args()
    try:
        if args.mode == "report":
            report(args.log)
        else:
            compare(read_prom(args.before), read_prom(args.after))
    except (OSError, ValueError, ImportError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
