# SPDX-License-Identifier: Apache-2.0
"""Read-only terminal analysis and single-file trace export, standard library only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4

MAX_LINE_BYTES = 1048576
MAX_FILES = 1024
CONTEXT = ("request", "generation", "layer", "first", "tokens", "final", "member", "ratio", "peer")


def snapshots(inputs, max_bytes, max_records, *, admission_only=False):
    """Freeze each file at its last complete checkpoint, without flushing writers."""
    paths = set()
    for value in inputs:
        value = Path(value)
        if not value.exists():
            raise ValueError(f"capture path does not exist: {value}")
        for path in value.rglob("*.jsonl") if value.is_dir() else (value,):
            paths.add(path.resolve())
            if len(paths) > MAX_FILES:
                raise ValueError("too many capture files; select one run")
    remaining, total_records = max_bytes, 0
    parts, fingerprints, notes = {}, set(), []
    for path in sorted(paths):
        header, checkpoint, records, committed, signature = None, None, [], 0, None
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            boundary = os.fstat(stream.fileno()).st_size
            if admission_only:
                # Exclude worker traces before charging the input budget. The
                # normal reader still validates every selected shard in full.
                raw = stream.readline(min(MAX_LINE_BYTES + 1, boundary))
                if not raw.endswith(b"\n"):
                    notes.append(f"{path}: missing or incomplete header, skipped")
                    continue
                row = json.loads(raw)
                if not isinstance(row, dict) or row.get("role") != "D_scheduler":
                    continue
                config = row.get("config")
                if not isinstance(config, dict) or config.get("decode_admission") is not True:
                    continue
                stream.seek(0)
            if boundary > remaining:
                raise ValueError("input byte budget exceeded; select a smaller run or increase --max-input-bytes")
            remaining -= boundary
            while stream.tell() < boundary:
                raw = stream.readline(min(MAX_LINE_BYTES + 1, boundary - stream.tell()))
                if len(raw) > MAX_LINE_BYTES:
                    raise ValueError(f"{path.name}: record exceeds 1 MiB")
                if not raw.endswith(b"\n"):
                    notes.append(f"{path.name}: uncommitted tail excluded")
                    break
                try:
                    row = json.loads(raw)
                except ValueError as error:
                    raise ValueError(f"{path.name}: malformed complete JSON record") from error
                if not isinstance(row, dict):
                    raise ValueError(f"{path.name}: record must be an object")
                digest.update(raw)
                kind = row.get("kind")
                if header is None:
                    if kind != "header" or row.get("schema") not in (1, 2, 3):
                        raise ValueError(f"{path.name}: unsupported/missing capture header")
                    header = row
                elif kind == "header":
                    raise ValueError(f"{path.name}: repeated header")
                elif kind == "checkpoint":
                    checkpoint = dict(row, committed_file_bytes=stream.tell())
                    committed, signature = len(records), digest.hexdigest()
                else:
                    total_records += 1
                    if total_records > max_records:
                        raise ValueError("record budget exceeded; select fewer requests/files")
                    records.append(row)
        if checkpoint is None:
            notes.append(f"{path.name}: no committed checkpoint yet; this file excluded")
            continue
        if committed != len(records):
            notes.append(f"{path.name}: records after last checkpoint excluded")
        if signature in fingerprints:
            continue  # A byte-identical copied snapshot is not another contributor.
        fingerprints.add(signature)
        identity = header.get("capture_id", signature)
        part = header.get("part", 0)
        if type(part) is not int or part < 0:
            raise ValueError("invalid capture part")
        key = identity, part
        if key in parts:
            raise ValueError("conflicting copies of the same capture part")
        parts[key] = (header, checkpoint, records[:committed], path.name)
    grouped = defaultdict(list)
    for (identity, part), capture in parts.items():
        grouped[identity].append((part, capture))
    result = []
    for identity, fragments in grouped.items():
        fragments.sort()
        if [part for part, _ in fragments] != list(range(len(fragments))):
            raise ValueError("missing capture shard; supply the entire run directory")
        headers = [capture[0] for _, capture in fragments]
        if any(
            {k: v for k, v in header.items() if k not in ("part", "created_ns")}
            != {k: v for k, v in headers[0].items() if k not in ("part", "created_ns")}
            for header in headers
        ):
            raise ValueError("capture shard identity/config changed")
        rows = [row for _, capture in fragments for row in capture[2]]
        checkpoint = dict(
            fragments[-1][1][1],
            committed_file_bytes=sum(capture[1]["committed_file_bytes"] for _, capture in fragments),
        )
        for field in ("written", "enqueued", "dropped", "errors"):
            if type(checkpoint.get(field)) is not int or checkpoint[field] < 0:
                raise ValueError("invalid capture checkpoint counters")
        if checkpoint["written"] != len(rows) or checkpoint["enqueued"] < checkpoint["written"]:
            raise ValueError("checkpoint/data mismatch or missing capture shards")
        result.append(
            (dict(headers[0], capture_id=identity), checkpoint, rows, ",".join(capture[3] for _, capture in fragments))
        )
    if not result and admission_only:
        raise ValueError("no committed D_scheduler capture with decode_admission=true; check path and flush interval")
    if not result:
        raise ValueError("no committed capture snapshots; check the path or wait for the configured flush interval")
    return result, notes


def _normalize(header, records, *, eligible=False):
    """Translate schema 2/3 jobs into the validated layer/chunk contract."""
    if header["schema"] == 1:
        return records
    milestones = defaultdict(list)
    if eligible:
        for row in records:
            if row.get("kind") == "milestone" and row.get("name") == "TRANSFER_ELIGIBLE":
                milestones[tuple(row.get(key) for key in CONTEXT)].append(row["time_ns"])
    layers, jobs, cancelled = {}, defaultdict(list), []
    for row in records:
        if row["kind"] == "cancel":
            cancelled.append(dict(kind="cancel", request=row["request"], generation=row["generation"]))
        elif row.get("job") and (
            row["kind"] in ("plan", "pull", "complete", "status")
            or (row["kind"] == "phase" and row.get("name") == "connector.push_write")
        ):
            jobs[row["job"]].append(row)
    for events in jobs.values():
        plans = [row for row in events if row["kind"] == "plan" and row["success"] is True]
        if len(plans) != 1:
            raise ValueError("missing or duplicate job plan")
        plan = plans[0]
        key = plan["request"], plan["generation"], plan["layer"], plan["member"]
        layer = layers.setdefault(
            key,
            dict(
                kind="layer",
                **{key: plan[key] for key in ("request", "generation", "layer", "peer", "member", "ratio")},
                chunks=[],
                errors=[],
                input_tokens=0,
            ),
        )
        errors = layer["errors"]
        if any(any(row.get(key) != plan.get(key) for key in CONTEXT) for row in events):
            errors.append("job context changed")
        done = any(
            row["kind"] == "complete"
            and row["success"] is True
            or row["kind"] == "status"
            and row.get("done")
            and row["success"] is True
            for row in events
        )
        if not done:
            errors.append("job has no confirmed completion")
        spans = {}
        for path in ("npu", "cpu"):
            push = path == "npu" and plan.get("hbm_push") is True
            batches = [row for row in events if row["kind"] in ("pull", "phase") and row.get("path") == path]
            expected = plan["count"][path]
            seen = [row["batch"] for row in batches]
            if (
                type(expected) is not int
                or not 0 <= expected <= len(records)
                or len(seen) != expected
                or any(type(batch) is not int for batch in seen)
                or len(set(seen)) != expected
                or (seen and (min(seen) != 0 or max(seen) != expected - 1))
                or any((row["kind"] == "phase") != push or row["success"] is not True for row in batches)
            ):
                evidence = "WRITE completion" if push else "Pull ACK"
                errors.append(f"{path}: failed, duplicate or missing {evidence}")
            spans[path] = (
                [min(row["start_ns"] for row in batches), max(row["end_ns"] for row in batches)] if batches else None
            )
            if eligible and batches:
                starts = milestones.get(tuple(plan.get(key) for key in CONTEXT), [])
                deadline = plan["start_ns"]
                if plan.get("request_plan") is True:
                    # Planning and layer production may overlap. Both must
                    # finish before the first WRITE or CPU Pull for the job.
                    deadline = spans[path][0]
                    if not 0 < plan["start_ns"] <= plan["end_ns"] <= deadline:
                        errors.append("request Plan not confirmed before transfer")
                if len(starts) != 1 or not 0 < starts[0] <= deadline <= spans[path][0]:
                    errors.append("missing/ambiguous or late TRANSFER_ELIGIBLE")
                else:
                    spans[path][0] = starts[0]
        layer["chunks"].append(dict(first=plan["first"], tokens=plan["tokens"], final=plan["final"], spans=spans))
        if plan["final"]:
            layer["input_tokens"] = plan["tokens"]
    return [*layers.values(), *cancelled]


def event_members(event):
    if event.get("members"):
        return [(member["request"], member["generation"]) for member in event["members"]]
    if event.get("request") is not None:
        return [(event["request"], event["generation"])]
    return []


def _resolve_proxy_generations(captures, notes):
    generations = defaultdict(set)
    for _, _, rows, _ in captures:
        for row in rows:
            if row.get("request") and isinstance(row.get("generation"), str):
                generations[row["request"]].add(row["generation"])
    result = []
    for header, checkpoint, rows, source in captures:
        if header["role"] == "Proxy":
            resolved, unknown = [], set()
            for row in rows:
                if row.get("request") and row.get("generation") is None:
                    choices = generations[row["request"]]
                    unique = len(choices) == 1
                    row = dict(
                        row,
                        generation=next(iter(choices)) if unique else "unresolved:" + header["capture_id"],
                        association="exact ID and unique observed generation" if unique else "unresolved",
                    )
                    if not unique:
                        unknown.add(row["request"])
                resolved.append(row)
            if unknown:
                notes.append(
                    f"{source}: {len(unknown)} Proxy IDs have unknown/ambiguous generations; local evidence only"
                )
            rows = resolved
        result.append((header, checkpoint, rows, source))
    return result


def _select_rows(rows, request_ids, length, known_lengths):
    selected = [
        row
        for row in rows
        if row.get("request") is not None
        and (not request_ids or row["request"] in request_ids)
        and (length is None or known_lengths.get((row["request"], row.get("generation"))) == length)
    ]
    batches = {row["batch_id"] for row in selected if row["kind"] == "membership"}
    return [
        *selected,
        *(row for row in rows if row["kind"] in ("batch_span", "batch_begin") and row["batch_id"] in batches),
    ]


def _events(header, rows, limit):
    """Rebuild same-clock Host events; incomplete begins stay failed milestones.

    Shared batches retain one duration and exact scalar membership. Layer RPC
    envelopes remain distinct from confirmed eligible-to-ACK core samples.
    """
    identity = [header.get("host"), header.get("boot_id")]
    if not all(identity):
        identity = ["unknown host/boot", header["capture_id"]]
    domain = json.dumps([*identity, "perf_counter_ns"], separators=(",", ":"))
    actor = f"{header.get('host', '?')}/TP{header.get('tp_rank', '?')}/{header['capture_id']}"
    memberships = defaultdict(list)
    ended = {
        row.get("span_id") or row.get("batch_id")
        for row in rows
        if row["kind"] not in ("rpc_begin", "phase_begin", "batch_begin", "membership") and "end_ns" in row
    }
    for row in rows:
        if row["kind"] == "membership":
            memberships[row["batch_id"]].append(
                {
                    key: row[key]
                    for key in (
                        "request",
                        "generation",
                        "layer",
                        "first",
                        "tokens",
                        "association",
                        "parent_request",
                        "request_phase",
                    )
                    if key in row
                }
            )
    result = []
    for row in rows:
        if row["kind"] == "membership":
            continue
        if "rpc_index" in row:
            # _normalize needs every logical Plan/Complete. The host timeline
            # counts their shared wire interval once, without a spurious owner.
            if row["rpc_index"]:
                continue
            row = {key: value for key, value in row.items() if key not in ("layer", "job")}
        if row["kind"] in ("rpc_begin", "phase_begin", "batch_begin"):
            if (row.get("span_id") or row.get("batch_id")) in ended:
                continue
            row = dict(
                row,
                kind="batch_span" if row["kind"] == "batch_begin" else "phase",
                end_ns=row["start_ns"],
                instant=True,
                unfinished=True,
                success=False,
            )
        if row["kind"] in ("milestone", "batch_span"):
            item = {
                key: row[key]
                for key in (
                    "request",
                    "generation",
                    "layer",
                    "first",
                    "tokens",
                    "final",
                    "member",
                    "ratio",
                    "path",
                    "batch",
                    "batch_id",
                    "batch_size",
                    "name",
                    "success",
                    "observation",
                    "step_id",
                    "unfinished",
                    "association",
                    "parent_request",
                    "request_phase",
                )
                if key in row
            }
            stamp = row["time_ns"] if row["kind"] == "milestone" else row["start_ns"]
            item.update(
                start_ns=stamp,
                end_ns=row.get("end_ns", stamp),
                domain=domain,
                actor=actor,
                instant=row["kind"] == "milestone" or row.get("instant", False),
            )
            if row["kind"] == "batch_span":
                item.update(
                    members=memberships[row["batch_id"]],
                    shared_batch=True,
                    selected_members=len(memberships[row["batch_id"]]),
                )
            elif item["name"] == "P_PREFILL_READY_OBSERVED" and header["role"] == "P":
                # The shared Event covers every layer's contribution. Keep
                # one wait span and use its timestamp for each layer queue.
                for layer in header["layer_roles"]:
                    result.append(dict(item, name="P_SOURCE_READY_OBSERVED", layer=layer, observation="prefill_event"))
                    if len(result) > limit:
                        raise ValueError("event budget exceeded; reduce input scope")
                continue
            result.append(item)
            if len(result) > limit:
                raise ValueError("event budget exceeded; reduce input scope")
            continue
        if row["kind"] == "layer":
            for chunk in row["chunks"]:
                for path, interval in chunk["spans"].items():
                    if interval:
                        result.append(
                            dict(
                                request=row["request"],
                                generation=row["generation"],
                                layer=row["layer"],
                                member=row["member"],
                                peer=row["peer"],
                                first=chunk["first"],
                                paired_rpc=row.get("paired_rpc", False),
                                name=f"PullRPC.{path}.chunk_envelope",
                                request_phase=row.get("request_phase", "unknown"),
                                path=path,
                                success=not row["errors"],
                                start_ns=interval[0],
                                end_ns=interval[1],
                                domain=domain,
                                actor=actor,
                            )
                        )
                        if len(result) > limit:
                            raise ValueError("event budget exceeded; reduce input scope")
        elif "start_ns" in row:
            result.append(
                dict(
                    {
                        key: row[key]
                        for key in (
                            "request",
                            "generation",
                            "layer",
                            "member",
                            "peer",
                            "first",
                            "path",
                            "success",
                            "job",
                            "span_id",
                            "step_id",
                            "reason",
                            "pending_reads",
                            "waited_reads",
                            "association",
                            "batch_size",
                            "paired_rpc",
                            "batch",
                            "instant",
                            "unfinished",
                            "tokens",
                            "final",
                            "ratio",
                            "request_phase",
                        )
                        if key in row
                    },
                    name=row.get("name", row.get("stage", "connector." + row["kind"]))
                    + (
                        "." + row["path"]
                        if row.get("path")
                        and (row["kind"] == "pull" or row.get("name") in ("connector.pull", "D.control.pull"))
                        else ""
                    ),
                    start_ns=row["start_ns"],
                    end_ns=row["end_ns"],
                    domain=domain,
                    actor=actor,
                )
            )
            if len(result) > limit:
                raise ValueError("event budget exceeded; reduce input scope")
    for event in result:
        event["role"] = header["role"]
        if event["name"].startswith("connector."):
            event["control_op"] = event["name"].split(".")[1]
        elif event["name"].startswith("D.control."):
            event["control_op"] = event["name"].split(".")[2]
        if event.get("layer"):
            event["layer_role"] = header.get("layer_roles", {}).get(event["layer"], "unknown")
        if (
            type(event["start_ns"]) is not int
            or type(event["end_ns"]) is not int
            or not 0 < event["start_ns"] <= event["end_ns"] < 2**63
        ):
            raise ValueError("invalid host timing interval")
    return result


def _wait_intervals(events):
    points = defaultdict(lambda: defaultdict(list))
    for event in events:
        if event.get("instant"):
            for request, generation in event_members(event):
                key = (
                    event["domain"],
                    event["actor"] if event["name"].startswith(("P_", "PROXY_")) else None,
                    request,
                    generation,
                    event.get("layer"),
                    event.get("first"),
                    event.get("tokens"),
                )
                points[key][event["name"]].append(event)
    derived = []
    for markers in points.values():
        for begin, end, name in (
            ("P_SEND_QUEUED", "P_SEND_STARTED", "P.send_queue_wait"),
            ("P_SEND_QUEUED", "P_EXECUTOR_ENTER", "P.executor_wait"),
            ("P_SOURCE_READY_OBSERVED", "P_EXECUTOR_ENTER", "P.ready_queue_wait"),
            ("D_REQUEST_BLOCKS_READY", "RECEIVE_GATE_READY", "D.remote_kv_wait"),
            ("RECEIVE_GATE_READY", "D_DECODE_STARTED", "D.gate_to_decode_host"),
            ("PROXY_HANDLER_ENTER", "PROXY_DECODER_SELECTED", "Proxy.route_and_prepare"),
            ("PROXY_HANDLER_ENTER", "PROXY_PREFILL_HTTP_DISPATCHED", "Proxy.handler_to_prefill_dispatch"),
            ("PROXY_DECODER_SELECTED", "PROXY_DECODE_HTTP_DISPATCHED", "Proxy.dispatch_wait"),
            ("PROXY_PREFILL_TASK_QUEUED", "PROXY_PREFILL_TASK_STARTED", "Proxy.prefill_task_queue"),
        ):
            first, last = markers.get(begin, []), markers.get(end, [])
            if end == "PROXY_PREFILL_HTTP_DISPATCHED" and last:
                # Retries have their own dispatch points. TTFT attribution
                # uses the first HTTP attempt, including attempts that fail.
                last = [min(last, key=lambda item: item["start_ns"])]
            if len(first) == len(last) == 1 and last[0]["start_ns"] >= first[0]["start_ns"]:
                derived.append(
                    dict(
                        first[0],
                        name=name,
                        instant=False,
                        end_ns=last[0]["start_ns"],
                        observation="matched milestones in same host/boot clock domain",
                    )
                )
    return derived


def _prefill_intervals(events, sources):
    """Pair native scheduler timestamps and final source readiness on P."""
    scheduler_points = defaultdict(lambda: defaultdict(list))
    final_points = defaultdict(lambda: defaultdict(list))
    worker_sources = defaultdict(lambda: defaultdict(list))

    def engine_key(header):
        return header.get("host"), header.get("boot_id"), header.get("engine")

    for capture, header in sources.items():
        if header["role"] == "P" and type(header.get("tp_rank")) is int:
            worker_sources[engine_key(header)][header["tp_rank"]].append((capture, header))

    for event in events:
        name = event["name"]
        if name not in ("P_PREFILL_QUEUED", "P_PREFILL_FIRST_SCHEDULED", "P_SOURCE_READY_OBSERVED"):
            continue
        if event["success"] is not True or not event["instant"]:
            continue
        capture = event["actor"].rsplit("/", 1)[-1]
        header = sources.get(capture)
        if header is None:
            continue
        identity = (event["request"], event["generation"])
        if header["role"] == "P_scheduler" and name != "P_SOURCE_READY_OBSERVED":
            scheduler_points[identity][name].append(event)
        elif header["role"] == "P" and name == "P_SOURCE_READY_OBSERVED" and event.get("final") is True:
            final_points[engine_key(header), identity][capture, event["layer"]].append(event["start_ns"])

    spans = []
    for identity, points in scheduler_points.items():
        queued = points["P_PREFILL_QUEUED"]
        scheduled = points["P_PREFILL_FIRST_SCHEDULED"]
        if len(queued) != 1 or len(scheduled) != 1:
            continue
        queued, scheduled = queued[0], scheduled[0]
        start = scheduled["start_ns"]
        if scheduled["actor"] != queued["actor"] or start < queued["start_ns"]:
            continue
        header = sources[scheduled["actor"].rsplit("/", 1)[-1]]
        rank = header.get("dp_rank")
        spans.append(dict(queued, name="P.prefill_queue_wait", dp_rank=rank, instant=False, end_ns=start))
        # Require one final observation for every layer of every contributing
        # TP worker. A missing rank/layer, or ambiguous replay, leaves no sample.
        engine = engine_key(header)
        tp_size = header.get("tp_size")
        if not all(engine) or type(tp_size) is not int or tp_size < 1:
            continue
        required_ranks = 1 if header.get("source_tp0_only") else tp_size
        workers = [actors for rank_id, actors in worker_sources[engine].items() if 0 <= rank_id < required_ranks]
        if len(workers) != required_ranks or any(
            len(actors) != 1 or not actors[0][1].get("layer_roles") for actors in workers
        ):
            continue
        required = {
            (worker, layer)
            for actors in workers
            for worker, worker_header in actors
            for layer in worker_header["layer_roles"]
        }
        ready = final_points.get((engine, identity), {})
        if not required <= ready.keys() or any(len(ready[key]) != 1 or ready[key][0] < start for key in required):
            continue
        spans.append(
            dict(
                scheduled,
                name="P.first_schedule_to_final_kv_ready",
                dp_rank=rank,
                instant=False,
                end_ns=max(ready[key][0] for key in required),
                observation="native scheduler event to final required Host-observed source KV layer",
            )
        )
    return spans


def _statistics(api, layers, requests, basis):
    return [
        dict(metric=metric, scope=scope, basis=basis, **api.distribution([row[f"{metric}_ms"] for row in samples]))
        for metric in ("t1", "t2")
        for scope, samples in (("request_layer", layers), ("request", requests))
    ]


def _union_ms(intervals):
    end, elapsed = -1, 0
    for left, right in sorted(intervals):
        elapsed += max(0, right - max(left, end))
        end = max(end, right)
    return elapsed / 1e6


def _role_statistics(api, layers, roles, basis):
    result = []
    for role in sorted({roles.get(row["layer"], "unknown") for row in layers}):
        selected = [row for row in layers if roles.get(row["layer"], "unknown") == role]
        grouped = defaultdict(list)
        for row in selected:
            grouped[row["request"], row["generation"]].append(row)
        totals = []
        for rows in grouped.values():
            total = {}
            for metric in ("t1", "t2"):
                values = [row[f"{metric}_ms"] for row in rows if row[f"{metric}_ms"] is not None]
                total[f"{metric}_ms"] = sum(values) if values else None
            totals.append(total)
        result.append(dict(role=role, summary=_statistics(api, selected, totals, basis)))
    return result


def _layer_statistics(api, layers, names, roles, basis):
    """Use already validated contributor/chunk samples, never raw RPC sums."""
    grouped = defaultdict(list)
    for row in layers:
        grouped[row["layer"]].append(row)
    return [
        dict(
            layer=name,
            role=roles.get(name, "unknown"),
            summary=(
                _role_statistics(api, grouped[name], {name: name}, basis)[0]["summary"]
                if grouped[name]
                else _statistics(api, [], [], basis)
            ),
        )
        for name in sorted(names)
    ]


def analyze(captures, notes, args, api, *, client_rows=()):
    """Filter explicit request purposes before deriving any statistic.

    Native layer/contributor validation owns the core transmission samples;
    successful local spans can still explain incomplete captures without
    promoting them to complete KV requests or aligned device measurements.
    """
    from kvaf_pd_request_phase import select_request_phase

    # Admission records can cover requests outside the normal transfer sample.
    captures = [
        (header, checkpoint, [r for r in rows if r.get("kind") != "d_admission"], source)
        if header["role"] == "D_scheduler"
        else (header, checkpoint, rows, source)
        for header, checkpoint, rows, source in captures
    ]
    captures = _resolve_proxy_generations(captures, notes)
    desired_phase = getattr(args, "request_phase", "measure")
    client_scope = bool(client_rows) or getattr(args, "client_records", None) is not None
    captures, phase_quality = select_request_phase(
        captures, client_rows, desired_phase, args.request_id, client_scope=client_scope
    )
    if client_scope:
        omitted = sum(not rows for _, _, rows, _ in captures)
        captures = [capture for capture in captures if capture[2]]
        notes = [*notes, f"Client cohort: excluded {omitted} capture sources without matching selected requests"]
    if any(row.get("paired_rpc") for _, _, rows, _ in captures for row in rows):
        notes = [
            *notes,
            "Paired Pull: P paths share one combined RPC envelope; "
            "use D path observations for separate Host intervals, not DMA timings",
        ]
    canonical, full_canonical, events, problems, batch = [], [], [], [], {}
    if not phase_quality["selected_requests"] and desired_phase == "measure":
        problems.append(
            "no explicitly identified measurement requests; provide tagged Proxy captures or --client-records; "
            "unlabelled requests are unknown, not measurements"
        )
    lengths_by_request = {}
    contracts = set()
    for header, _, rows, _ in captures:
        if header["role"] == "P" and rows and header.get("config"):
            config = header["config"]
            contracts.add((config["sample_rate"], config["sample_seed"], config["detail_level"]))
        for row in rows:
            if args.request_id and row.get("request") not in args.request_id:
                continue
            tokens = (
                row.get("input_tokens")
                if row["kind"] == "layer"
                else (
                    row.get("tokens")
                    if (row["kind"] == "plan" and row.get("final"))
                    or row.get("name") in ("P_REQUEST_BOUND", "D_REQUEST_BLOCKS_READY", "D_RECEIVE_SEEDED")
                    else None
                )
            )
            if type(tokens) is int and tokens > 0:
                key = row["request"], row["generation"]
                if key in lengths_by_request and lengths_by_request[key] != tokens:
                    raise ValueError("request final token length changed")
                lengths_by_request[key] = tokens
    if len(contracts) > 1:
        raise ValueError("P workers use inconsistent sampling/detail configuration")
    lengths = set(lengths_by_request.values())
    if args.input_tokens is None and len(lengths) > 1:
        raise ValueError("multiple prompt lengths; specify --input-tokens to compare one cohort")
    length = args.input_tokens if args.input_tokens is not None else next(iter(lengths), None)
    for header, checkpoint, rows, source in captures:
        selected = _select_rows(rows, args.request_id, args.input_tokens, lengths_by_request)
        damaged = checkpoint["dropped"] or checkpoint["errors"] or checkpoint.get("reason")
        if damaged:
            problems.append(
                f"{source}: dropped/error/stopped capture; its core samples excluded "
                f"capture={header['capture_id']} role={header['role']} dp={header.get('dp_rank')} "
                f"tp={header.get('tp_rank')} dropped={checkpoint['dropped']} errors={checkpoint['errors']} "
                f"drop_reasons={checkpoint.get('drop_reasons', {})} reason={checkpoint.get('reason')}"
            )
        if (
            checkpoint["enqueued"] > checkpoint["written"]
            or checkpoint.get("pending_jobs")
            or checkpoint.get("pending_layers")
            or checkpoint.get("pending_phase_records")
            or checkpoint.get("pending_requests")
        ):
            notes.append(f"{source}: pending records/jobs; completed requests only")
        events.extend(_events(header, selected, args.max_records - len(events)))
        if header["role"] == "P" and not damaged and selected:
            normalized = _normalize(header, selected)
            canonical.append(
                (
                    header,
                    dict(
                        checkpoint, enqueued=len(normalized), written=len(normalized), pending_jobs=0, pending_layers=0
                    ),
                    normalized,
                    source,
                )
            )
        elif header["role"] == "D_scheduler":
            histogram = defaultdict(int)
            for row in selected:
                if row["kind"] == "batch_span" and row["name"] == "D_SCHEDULED":
                    histogram[str(row["batch_size"])] += 1
            batch[header["capture_id"]] = dict(
                dp_rank=header.get("dp_rank"),
                histogram=dict(histogram),
                scope="batches containing selected requests; actual size includes all real batch members",
            )
        if header["role"] == "P" and not damaged and selected and header.get("eligible_observation"):
            full = _normalize(header, selected, eligible=True)
            full_canonical.append(
                (
                    header,
                    dict(checkpoint, enqueued=len(full), written=len(full), pending_jobs=0, pending_layers=0),
                    full,
                    source,
                )
            )
    layers, requests, rejected = [], [], []
    if canonical and length is not None:
        layers, requests, rejected, _, issues = api.collect_samples(canonical, length)
        problems.extend(issues)
    rpc_summary = _statistics(api, layers, requests, "pull_rpc_compat")
    full_layers, full_requests, full_rejected = [], [], []
    if full_canonical and length is not None:
        full_layers, full_requests, full_rejected, _, issues = api.collect_samples(full_canonical, length)
        problems.extend(issues)
    full_summary = _statistics(api, full_layers, full_requests, "transfer_eligible_to_ack")
    expects_eligible = any(
        header["role"] == "P"
        and bool(rows)
        and header.get("eligible_observation")
        and header.get("config", {}).get("detail_level") != "stage"
        for header, _, rows, _ in captures
    )
    summary = full_summary if expects_eligible else rpc_summary
    basis = "transfer_eligible_to_ack" if expects_eligible else "pull_rpc_compat"
    if expects_eligible:
        layers, requests, rejected = full_layers, full_requests, full_rejected
    roles = {}
    for header, _, _, _ in captures:
        if header["role"] != "P":
            continue
        for layer, role in header.get("layer_roles", {}).items():
            if layer in roles and roles[layer] != role:
                raise ValueError("P workers disagree on Target/MTP layer ownership")
            roles[layer] = role
    damaged_sources = {
        header["capture_id"]
        for header, checkpoint, _, _ in captures
        if checkpoint["errors"] or checkpoint["dropped"] or checkpoint.get("reason")
    }
    clean_sources = {
        header["capture_id"]: header for header, _, _, _ in captures if header["capture_id"] not in damaged_sources
    }
    prefill = _prefill_intervals(events, clean_sources)
    waits = _wait_intervals(events)
    if len(events) + len(waits) + len(prefill) > args.max_records:
        raise ValueError("derived event budget exceeded; reduce input scope")
    events.extend(waits)
    events.extend(prefill)
    prefill_ranks = defaultdict(list)
    for event in prefill:
        if type(event["dp_rank"]) is int:
            key = event["domain"], event["dp_rank"], event["name"]
            prefill_ranks[key].append((event["end_ns"] - event["start_ns"]) / 1_000_000)
    intervals = defaultdict(list)
    quality = defaultdict(set)
    for event in events:
        for identity in event_members(event):
            if event.get("success") is False or event.get("unfinished"):
                quality[identity].add("failed or unfinished observed event")
            if event["actor"].rsplit("/", 1)[-1] in damaged_sources:
                quality[identity].add("incomplete capture source")
        if event.get("success") is True and not event.get("instant"):
            for request, generation in event_members(event):
                intervals[event["domain"], event["name"], request, generation].append(
                    (event["start_ns"], event["end_ns"])
                )
    stages = defaultdict(list)
    for (domain, name, _, _), spans in intervals.items():
        stages[domain, name].append(_union_ms(spans))
    observed_requests = {member for event in events for member in event_members(event)}
    if damaged_sources:
        for identity in observed_requests:
            quality[identity].add("run has incomplete capture sources; stage coverage may be partial")
    valid_keys = {(request["request"], request["generation"]) for request in requests}
    cancelled = {
        (event["request"], event["generation"])
        for event in events
        if event["name"] == "connector.cancel" and event.get("success") is True
    }
    report = dict(
        schema=1,
        scope="request host phases and confirmed transfers; device timing/E2E require separate evidence",
        status="INCOMPLETE"
        if problems or rejected or cancelled or any(event.get("success") is False for event in events)
        else "LOCAL_ONLY",
        input_tokens=length,
        selection=dict(
            request_ids=args.request_id,
            request_phase=desired_phase,
            input_tokens_filter=args.input_tokens,
            event_scope="all selected observed calls, including incomplete/failed requests",
            core_sample_scope="complete, validated KV requests only",
        ),
        selected_events=len(events),
        request_phase_quality=phase_quality,
        failed_events=sum(event.get("success") is False and not event.get("unfinished") for event in events),
        unfinished_events=sum(bool(event.get("unfinished")) for event in events),
        valid_requests=len(requests),
        outcomes=dict(
            observed_requests=len(observed_requests),
            confirmed_cancellations=len(cancelled),
            incomplete_or_unverified_requests=len(observed_requests - valid_keys - cancelled),
        ),
        summary=summary,
        summary_basis=basis,
        layer_role_summary=_role_statistics(api, layers, roles, basis),
        layer_statistics=_layer_statistics(
            api,
            layers,
            {name for header, _, _, _ in captures if header["role"] == "P" for name in header.get("layers", ())}
            | set(roles),
            roles,
            basis,
        ),
        pull_rpc_summary=rpc_summary,
        eligible_summary=full_summary,
        rejected=rejected,
        problems=problems,
        notes=sorted(set(notes)),
        stages=[
            dict(
                name=name,
                clock_domain=domain,
                aggregation="per-request union of observed intervals; shared batches are not divided",
                completeness="named host boundaries only; device execution and unobserved stages remain unknown",
                **api.distribution(values),
            )
            for (domain, name), values in sorted(stages.items())
        ],
        prefill_by_dp_rank=[
            dict(clock_domain=domain, dp_rank=rank, name=name, **api.distribution(values))
            for (domain, rank, name), values in sorted(prefill_ranks.items())
        ],
        unavailable={
            "client_e2e": "no correlated client send/receive evidence",
            **(
                {}
                if any(row["samples"] for row in full_summary)
                else {"transfer_eligible_to_ack": "no complete request with verified eligible/ACK evidence"}
            ),
            "P_device_compute": "no existing device timing evidence imported",
            **{
                name: reason
                for name, reason in (
                    ("P.prefill_queue_wait", "no exact native QUEUED/SCHEDULED pair in a clean P scheduler capture"),
                    (
                        "P.first_schedule_to_final_kv_ready",
                        "no first schedule paired with all final layer observations on the same P engine/clock",
                    ),
                    ("Proxy.handler_to_prefill_dispatch", "no matching Proxy handler and P HTTP dispatch observations"),
                )
                if not any(stage == name for _, stage in stages)
            },
            **(
                {}
                if any(event["name"] == "D_DECODE_STARTED" for event in events)
                else {"D_decode_started": "no sampled receive gate and host model-forward entry observed"}
            ),
            "D_device_decode_started": "host model-forward entry is not a device execution timestamp",
            "D_physical_block_allocation": "observed callback runs after native block allocation",
            **(
                {}
                if any(event["name"] == "Proxy.route_and_prepare" for event in events)
                else {"proxy_routing_queue": "no exact Proxy handler/dispatch observations provided"}
            ),
            "proxy_pre_handler_wait": "no socket ingress or ASGI server queue evidence",
            "proxy_connection_pool_wait": "included in HTTP calls; no separate transport-pool timing",
        },
        d_scheduled_batches=batch,
        sources=[
            dict(
                name=source,
                capture_id=header["capture_id"],
                role=header["role"],
                host=header.get("host"),
                boot_id=header.get("boot_id"),
                engine=header.get("engine"),
                config=header.get("config"),
                decode_batch_mode=header.get("decode_batch_mode"),
                deployment={
                    key: header.get(key)
                    for key in (
                        "tp_size",
                        "dp_size",
                        "ep_size",
                        "ep_size_basis",
                        "dp_rank",
                        "tp_rank",
                        "model",
                        "max_num_seqs",
                        "max_model_len",
                        "enforce_eager",
                    )
                },
                checkpoint=checkpoint,
            )
            for header, checkpoint, _, source in captures
        ],
    )
    from kvaf_pd_stage_breakdown import build_breakdown

    report["stage_breakdown"] = build_breakdown(
        intervals, observed_requests, api.distribution, _union_ms, quality, valid_keys, cancelled
    )
    # Preserve actual D rank evidence in compact exports as well as full traces.
    d_sources = {
        f"{header.get('host', '?')}/TP{header.get('tp_rank', '?')}/{header['capture_id']}": (
            header.get("host"),
            header.get("engine"),
            header["dp_rank"],
        )
        for header, _, _, _ in captures
        if header["role"].startswith("D") and type(header.get("dp_rank")) is int and header["dp_rank"] >= 0
    }
    request_ranks = defaultdict(set)
    for event in events:
        if event["actor"] in d_sources:
            for identity in event_members(event):
                request_ranks[identity].add(d_sources[event["actor"]])
    for row in report["stage_breakdown"]["requests"]:
        row["d_ranks"] = [
            dict(host=host, engine=engine, dp_rank=rank)
            for host, engine, rank in sorted(request_ranks[row["request"], row["generation"]], key=str)
        ]
    return report, events


def attach_client_records(report, events, rows, digest, args, api):
    from kvaf_pd_client_records import client_events
    from kvaf_pd_request_phase import request_phase

    known = defaultdict(set)
    for event in events:
        for member in event.get("members", [event]):
            if member.get("request") and member.get("association") != "unresolved":
                known[member["request"]].add(member["generation"])
    desired = report["selection"].get("request_phase", "measure")
    filtered = [row for row in rows if desired == "all" or request_phase(row) in (desired, "unknown")]
    client, summary = client_events(filtered, digest, known, args.request_id, api.distribution)
    summary["phase_excluded_records"] = len(rows) - len(filtered)
    for event in client:
        if desired != "all":
            event["request_phase"] = desired
    if len(events) + len(client) > args.max_records:
        raise ValueError("client/derived event budget exceeded; reduce input scope")
    report["client"] = summary
    from kvaf_pd_stage_breakdown import attach_clients

    attach_clients(report["stage_breakdown"], summary)
    report["outcomes"]["client_failed_requests"] = summary["failed_records"]
    report["failed_events"] += sum(event.get("success") is False for event in client)
    if summary["failed_records"]:
        report["status"] = "INCOMPLETE"
    if summary["e2e"]["samples"]:
        report["unavailable"].pop("client_e2e", None)
    else:
        report["unavailable"]["client_e2e"] = (
            "no successful client record with an exact native request/generation association"
        )
    events.extend(client)
    report["selected_events"] = len(events)


def trace_document(report, events, *, detail="full", timeline_request_ids=()):
    from kvaf_pd_trace_links import build_links

    if detail not in ("full", "stages"):
        raise ValueError("trace detail must be full or stages")
    if detail == "stages" and timeline_request_ids:
        raise ValueError("--timeline-request-id requires --trace-detail full")
    # Statistics always describe the complete analysis cohort. Selecting timeline
    # evidence here must never recompute means/quantiles from that smaller set.
    cohort_events = len(events)
    domains = sorted({event["domain"] for event in events})
    reference = next((event["domain"] for event in events if event.get("role") == "P"), domains[0] if domains else None)
    if reference:
        domains = [reference, *(domain for domain in domains if domain != reference)]
    origins = {}
    for event in events:
        domain = event["domain"]
        origins[domain] = min(origins.get(domain, event["start_ns"]), event["start_ns"])
    if detail == "stages":
        events = []
    elif timeline_request_ids:
        requested = set(timeline_request_ids)
        found = set()
        selected = []
        for event in events:
            matches = requested.intersection(request for request, _ in event_members(event))
            if matches:
                found.update(matches)
                selected.append(event)
        if requested - found:
            raise ValueError("timeline request ID not in analysis cohort: " + ", ".join(sorted(requested - found)))
        events = selected
    actors, lanes, standard, local = {}, {}, [], defaultdict(list)
    indexed = {}
    for index, row in enumerate(events):
        domain = row["domain"]
        pid = actors.setdefault(row["actor"], len(actors) + 1)
        lane = row["actor"], row.get("layer", "request"), row["name"]
        tid = lanes.setdefault(lane, len(lanes) + 1)
        event = dict(
            name=row["name"],
            cat="KVAF request",
            ph="i" if row.get("instant") else "X",
            pid=pid,
            tid=tid,
            ts=(row["start_ns"] - origins[domain]) / 1000,
            dur=(row["end_ns"] - row["start_ns"]) / 1000,
            args={key: value for key, value in row.items() if key not in ("start_ns", "end_ns")},
        )
        if row.get("instant"):
            event.pop("dur")
            event["s"] = "t"
        event["args"].update(raw_start_ns=str(row["start_ns"]), raw_end_ns=str(row["end_ns"]))
        event["args"]["event_id"] = str(index)
        indexed[str(index)] = event
        (standard if domain == reference else local[domain]).append(event)
    links = build_links(events)
    for number, link in enumerate(links):
        left, right = indexed[link["source"]], indexed[link["target"]]
        if (
            link["kind"] != "identity"
            and link["aligned"]
            and left["args"]["domain"] == reference
            and left["ts"] <= right["ts"]
        ):
            identity = f"flow-{number}"
            standard.extend(
                [
                    dict(ph="s", name=link["relation"], id=identity, pid=left["pid"], tid=left["tid"], ts=left["ts"]),
                    dict(
                        ph="f",
                        bp="e",
                        name=link["relation"],
                        id=identity,
                        pid=right["pid"],
                        tid=right["tid"],
                        ts=right["ts"],
                    ),
                ]
            )
    for actor, pid in actors.items():
        standard.append(dict(ph="M", name="process_name", pid=pid, tid=0, args=dict(name=actor)))
    for (actor, layer, name), tid in lanes.items():
        standard.append(
            dict(ph="M", name="thread_name", pid=actors[actor], tid=tid, args=dict(name=f"{layer} / {name}"))
        )
    return dict(
        traceEvents=standard,
        displayTimeUnit="ms",
        kvaf_pd=dict(
            format_version=2,
            summary=report,
            event_export=dict(
                detail=detail,
                statistics_scope="entire selected analysis cohort, independent of timeline selection",
                cohort_events=cohort_events,
                included_events=len(events),
                omitted_events=cohort_events - len(events),
                timeline_request_ids=sorted(set(timeline_request_ids)),
            ),
            reference_clock=reference,
            clocks=[
                dict(
                    domain=domain,
                    origin_ns=str(origins[domain]),
                    alignment="reference"
                    if domain == reference
                    else "unaligned local clock; do not compare cross-host offsets",
                )
                for domain in domains
            ],
            unaligned_domains=[dict(domain=domain, events=rows) for domain, rows in local.items()],
            links=links,
        ),
    )


def export_trace(path, document, max_bytes, *, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise ValueError("Trace output already exists; use --overwrite or choose a new filename")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        size = 0
        with temporary.open("xb") as stream:
            for chunk in json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":")).iterencode(
                document
            ):
                data = chunk.encode("utf-8")
                size += len(data)
                if size > max_bytes:
                    raise ValueError("Trace size budget exceeded; reduce the selected data or raise --max-trace-bytes")
                stream.write(data)
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)  # Atomic publication, refusing even a racing overwrite.
    finally:
        temporary.unlink(missing_ok=True)


def main(argv, api):
    """Read bounded snapshots and export only after validating the whole cohort.

    Analysis and trace selection never flush writers or contact live services;
    focused raw events leave whole-cohort statistics unchanged.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("summary", "export-trace"))
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--request-id", action="append", default=[])
    parser.add_argument("--input-tokens", type=int)
    parser.add_argument(
        "--request-phase",
        choices=("measure", "warmup", "profile", "unknown", "all"),
        default="measure",
        help="default: explicitly labelled measurements only; all includes every purpose in the selected cohort",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true", help="atomically replace an existing exported Trace")
    parser.add_argument(
        "--client-records",
        type=Path,
        help="restrict analysis to requests in this JSON/JSONL result; IDs/generations must correlate exactly",
    )
    parser.add_argument("--max-input-bytes", type=int, default=268435456)
    parser.add_argument("--max-records", type=int, default=100000)
    parser.add_argument("--max-trace-bytes", type=int, default=268435456)
    parser.add_argument(
        "--trace-detail",
        choices=("full", "stages"),
        default="full",
        help="stages exports all cohort statistics without raw timeline events; does not change the analysis cohort",
    )
    parser.add_argument(
        "--timeline-request-id",
        action="append",
        default=[],
        help="export raw events for these exact IDs while preserving statistics for the entire analysis cohort",
    )
    args = parser.parse_args(argv)
    try:
        if min(args.max_input_bytes, args.max_records, args.max_trace_bytes) <= 0 or (
            args.input_tokens is not None and args.input_tokens <= 0
        ):
            raise ValueError("length and resource budgets must be positive")
        if args.command == "export-trace" and args.output is None:
            raise ValueError("export-trace requires --output")
        if args.command == "summary" and args.output is not None:
            raise ValueError("summary writes only to the terminal; use export-trace for a file")
        if args.command != "export-trace" and args.overwrite:
            raise ValueError("--overwrite applies only to export-trace")
        if args.output is not None:
            destination = args.output.resolve()
            if args.client_records is not None and destination == args.client_records.resolve():
                raise ValueError("Trace output must not overwrite client records")
            for source in args.captures:
                if destination == source.resolve() or (
                    source.is_dir() and destination.is_relative_to(source.resolve()) and destination.suffix == ".jsonl"
                ):
                    raise ValueError("Trace output must not overwrite raw capture files")
        if args.command != "export-trace" and (args.trace_detail != "full" or args.timeline_request_id):
            raise ValueError("timeline selection and trace detail apply only to export-trace")
        if args.trace_detail == "stages" and args.timeline_request_id:
            raise ValueError("--timeline-request-id requires --trace-detail full")
        client_rows, client_digest, client_size = [], None, 0
        if args.client_records is not None:
            from kvaf_pd_client_records import read_client_records

            client_rows, client_digest, client_size = read_client_records(args.client_records, args.max_input_bytes)
            if client_size >= args.max_input_bytes or len(client_rows) >= args.max_records:
                raise ValueError("client records exhaust the input budget; increase budget or reduce selection")
        captures, notes = snapshots(
            args.captures, args.max_input_bytes - client_size, args.max_records - len(client_rows)
        )
        report, events = analyze(captures, notes, args, api, client_rows=client_rows)
        if args.client_records is not None:
            attach_client_records(report, events, client_rows, client_digest, args, api)
        print(f"{report['status']} | scope={report['scope']} | complete KV requests={report['valid_requests']}")
        print("Request outcomes: " + json.dumps(report["outcomes"], sort_keys=True))
        if report["rejected"]:
            reasons = Counter(row["reason"] for row in report["rejected"])
            print("NOTE: rejected KV requests " + json.dumps(reasons.most_common(10)))
        print("Request phase selection: " + json.dumps(report["request_phase_quality"], sort_keys=True))
        print("Main transfer basis: " + report["summary_basis"])
        print("metric / scope                    mean ms       P90 ms       P99 ms    valid N")
        for row in report["summary"]:
            values = [
                "UNAVAILABLE" if row[field] is None else f"{row[field]:.3f}"
                for field in ("mean_ms", "p90_ms", "p99_ms")
            ]
            label = "P→D KV (D2D)" if row["metric"] == "t1" else "P→K DDR KV (D2H)"
            scope = "请求-层样本" if row["scope"] == "request_layer" else "每请求累计"
            print(f"{label} / {scope:25} {values[0]:>12} {values[1]:>12} {values[2]:>12} {row['samples']:8}")
        for row in report["stages"]:
            print(
                f"stage {row['name']}: mean={row['mean_ms']:.3f} P90={row['p90_ms']:.3f} "
                f"P99={row['p99_ms']:.3f} N={row['samples']} (request interval union)"
            )
        for row in report["prefill_by_dp_rank"]:
            print("P DP rank timing: " + json.dumps(row))
        if report["summary_basis"] == "transfer_eligible_to_ack":
            print(
                "Pull RPC / Push WRITE host intervals (excludes earlier owner/plan waiting): "
                + json.dumps(report["pull_rpc_summary"])
            )
        if report.get("client"):
            print("Client E2E: " + json.dumps(report["client"]["e2e"]))
            print("Client TTFT: " + json.dumps(report["client"]["ttft"]))
            print("Client request TPOT (ms/token): " + json.dumps(report["client"]["request_tpot"]))
            for group in report["client"]["overlap_groups"]:
                print(
                    "Client common-window TPOT: "
                    + json.dumps({key: group.get(key) for key in ("group", "status", "reason", "tpot_ms", "tps")})
                )
            print(
                f"Client association: matched={len(report['client']['matched'])} "
                f"unmatched={len(report['client']['rejected'])}"
            )
        print("Business-stage statistics (observed interval unions; concatenation is not E2E):")
        for row in report["stage_breakdown"]["summary"]:
            print(json.dumps(row, ensure_ascii=False))
        source_wait = report["stage_breakdown"]["source_reuse_wait"]
        if source_wait["samples"]:
            print("P.source_reuse_wait (per-request observed interval union):", json.dumps(source_wait))
        for key, reason in report["unavailable"].items():
            print(f"UNAVAILABLE {key}: {reason}")
        for problem in [*report["notes"], *report["problems"]]:
            print(f"NOTE: {problem}")
        if args.command == "export-trace":
            document = trace_document(
                report, events, detail=args.trace_detail, timeline_request_ids=args.timeline_request_id
            )
            export_trace(args.output, document, args.max_trace_bytes, overwrite=args.overwrite)
            print("Trace event selection: " + json.dumps(document["kvaf_pd"]["event_export"], sort_keys=True))
            print(f"Trace: {args.output}")
        return 2 if report["status"] == "INCOMPLETE" else 0
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"Cannot analyze request capture: {error}", file=sys.stderr)
        return 2
