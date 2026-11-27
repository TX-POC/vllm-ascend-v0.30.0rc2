# SPDX-License-Identifier: Apache-2.0
"""Startup-only, process-isolated BatchGet backend calibration."""

import argparse
import json
import logging
import math
import subprocess
import sys
import time
from collections import Counter
from itertools import groupby
from pathlib import Path

logger = logging.getLogger("vllm")
# Match the SDK benchmark defaults; this search changes backend, not core budgets.
BACKENDS = {
    "aiv": ("urma", "aiv", "direct", 2),
    "ubmem": ("ubmem", "aiv", "direct", 16),
    "gather_read": ("urma", "aicpu", "gather", 5),
    "cpu_push_scatter": ("urma", "aicpu", "scatter", 5),
}
GET_WINDOW_CAPACITY = 65536
MISS_PERCENT = 5
TOPK = 2048
QUERIES = 4
GRAPH_CALLS = 10
REPLAYS = 100
SAMPLES = 5
TIMEOUT_SECONDS = 300


def execution_options(sdk, backend, build_dir, capacity=GET_WINDOW_CAPACITY):
    transport, executor, algorithm, cores = BACKENDS[backend]
    get = sdk.GetExecutionConfig(transport, executor, algorithm)
    resources = dict(cores=cores, request_capacity=min(capacity, GET_WINDOW_CAPACITY))
    if executor == "aiv":
        resources["kernel_path"] = str(Path(build_dir) / "bin/kvaf_execute_batch_get_kernels.o")
        if transport == "urma":
            resources["jettys"] = 2
    return get, sdk.ExecutionResources(**resources)


def workload(batch, history, token_bytes, block_size):
    if min(batch, history, token_bytes, block_size) <= 0:
        raise ValueError("Invalid autotune workload")
    # Fixed synthetic assumption: four distinct TopK demand sets, capped by history.
    per_request = math.ceil(min(QUERIES * TOPK, history) * MISS_PERCENT / 100)
    return dict(
        batch=batch,
        history=history,
        token_bytes=token_bytes,
        block_size=block_size,
        count=batch * per_request,
        capacity=batch * QUERIES * TOPK,
    )


def choose(results):
    valid = {
        name: max(row["mean_us"] for row in rows)
        for name, rows in results.items()
        if rows
        and all(
            not row.get("error") and math.isfinite(row.get("mean_us", 0)) and row.get("mean_us", 0) > 0 for row in rows
        )
    }
    if not valid:
        raise RuntimeError("KVAF autotune: no backend passed on every card; see candidate logs")
    return min(valid, key=valid.get)


def gather_cards(value):
    # TP then DP forms the full TP x DP product (KVAF already requires PP/CP=1).
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_dp_group, get_tp_group

    rows = [value]
    for group in (get_tp_group(), get_dp_group()):
        if group.world_size > 1:
            gathered = [None] * group.world_size
            dist.all_gather_object(gathered, rows, group=group.cpu_group)
            rows = [item for part in gathered for item in part]
    return rows


def publish(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


class Candidate:
    def __init__(self, spec, directory):
        self.directory = directory
        self.process = None
        self.log = None
        self.spec = spec

    def start(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        publish(self.directory / "spec.json", self.spec)
        self.log = (self.directory / "worker.log").open("w")
        self.process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker", str(self.directory)],
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )

    def poll(self, name):
        error = self.directory / "error.json"
        if error.exists():
            raise RuntimeError(json.loads(error.read_text())["error"])
        path = self.directory / name
        if path.exists():
            return json.loads(path.read_text())
        if self.process.poll() is not None:
            raise RuntimeError(f"candidate exited {self.process.returncode}; log={self.directory / 'worker.log'}")
        return None

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.log is not None:
            self.log.close()


def wait_cards(candidate, name, gather, initial_error=None):
    # Poll collectively: an early failure must not leave a rank inside a long
    # collective while peers initialize a backend or wait for a native timeout.
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while True:
        data, error = None, initial_error
        if error is None:
            try:
                data = candidate.poll(name)
                if data is None and time.monotonic() >= deadline:
                    raise TimeoutError(f"candidate timed out waiting for {name}")
            except Exception as exc:
                error = str(exc)
        states = gather({"error": error, "ready": data is not None})
        if any(row["error"] for row in states):
            raise RuntimeError(next(row["error"] for row in states if row["error"]))
        if all(row["ready"] for row in states):
            return data
        time.sleep(0.01)


def tune(adapter, batch, history, gather=gather_cards):
    """Run identical candidates on all ranks before any business graph is captured."""
    geometries = Counter(key for key in adapter.runtime_keys.values() if len(key) == 2)
    batches = sorted({batch, *(1 << n for n in range(batch.bit_length()))})
    identity = dict(batch=batch, batches=batches, history=history, geometries=sorted(geometries.items()))
    peers = gather(identity)
    if any(peer != identity for peer in peers):
        raise RuntimeError("KVAF autotune requires matching graph geometry across participating cards")
    by_batch = {size: {} for size in batches}
    reporter = adapter.is_autotune_reporter
    started = time.monotonic()
    group_count = sum(geometries.values())
    root = adapter.log_path.parent / (adapter.log_path.stem + "-autotune")
    for ordinal, backend in enumerate(BACKENDS, 1):
        if reporter:
            logger.info(
                "KVAF autotune [%d/%d] testing %s on %d cards (BS=%s history=%d miss=%d%%)",
                ordinal,
                len(BACKENDS),
                backend,
                len(peers),
                batches,
                history,
                MISS_PERCENT,
            )
        cases = []
        for (token_bytes, block_size), weight in sorted(geometries.items()):
            for size in batches:
                spec = workload(size, history, token_bytes, block_size)
                spec.update(
                    backend=backend,
                    put_transport=adapter.config.transport,
                    resource_capacity=spec["capacity"],
                    device=adapter.device_id,
                    address=adapter.cpu_address,
                    build_dir=adapter.config.build_dir,
                    output_tokens=(size + 1) * (adapter.config.hot_tokens + adapter.config.abc_tokens(QUERIES)),
                    weight=weight,
                    name=f"bs{size}-{token_bytes}-{block_size}",
                )
                cases.append(spec)
        candidate = Candidate(dict(backend=backend, cases=cases), root / backend)
        totals = {size: dict(mean_us=0.0, bytes=0, error=None, completed=0) for size in batches}
        error = None
        try:
            candidate.start()
        except Exception as exc:
            error = str(exc)
        try:
            for spec in cases:
                prefix = spec["name"] + "-"
                wait_cards(candidate, prefix + "ready.json", gather, error)
                for sample in range(SAMPLES):
                    error = None
                    try:
                        publish(candidate.directory / f"{prefix}go-{sample}.json", {})
                    except Exception as exc:
                        error = str(exc)
                    wait_cards(candidate, f"{prefix}sample-{sample}.json", gather, error)
                row = wait_cards(candidate, prefix + "result.json", gather)
                total = totals[spec["batch"]]
                phase_rows = gather(row.get("phase_seconds", {}))
                if reporter and all(phase_rows):
                    phases = " ".join(f"{name}={max(item[name] for item in phase_rows):.3f}s" for name in phase_rows[0])
                    logger.info(
                        "KVAF autotune timing backend=%s case=%s %s (max across cards)", backend, spec["name"], phases
                    )
                total["completed"] += 1
                total["mean_us"] += row["mean_us"] * spec["weight"]
                total["bytes"] += spec["count"] * spec["token_bytes"] * spec["weight"]
            wait_cards(candidate, "done.json", gather)
        except Exception as exc:
            for size in batches:
                if totals[size]["completed"] < len(geometries) or size == batch:
                    totals[size]["error"] = f"{spec['name']}: {exc}"
        finally:
            candidate.close()
            gather({"closed": backend})
        for size in batches:
            by_batch[size][backend] = gather(totals[size])
    results = by_batch[batch]
    try:
        winner = choose(results)
    except RuntimeError:
        winner = None
    publish(root / "summary.json", dict(workload=identity, results=results, by_batch=by_batch, selected=winner))
    if reporter:
        lines = [
            f"KVAF autotune result ({time.monotonic() - started:.1f} s, {group_count} KV groups)",
            "BS | Backend          | Worst card total ms | Per-card effective GB/s | Result",
        ]
        for size, measured in by_batch.items():
            try:
                fastest = choose(measured)
            except RuntimeError:
                fastest = None
            for backend, rows in measured.items():
                failure = next((row["error"] for row in rows if row["error"]), None)
                valid = all(math.isfinite(row["mean_us"]) and row["mean_us"] > 0 for row in rows)
                if failure or not valid:
                    lines.append(f"{size:2} | {backend:16} | -- | -- | {failure or 'invalid timing'}")
                    continue
                worst = max(row["mean_us"] for row in rows) / 1000
                rates = ", ".join(f"{row['bytes'] / row['mean_us'] / 1000:.2f}" for row in rows)
                status = "fastest" if backend == fastest else "pass"
                lines.append(f"{size:2} | {backend:16} | {worst:20.3f} | {rates} | {status}")
        lines.append(f"KVAF autotune selected={winner} (service policy: max BS={batch})")
        logger.info("%s", "\n".join(lines))
    if winner is None:
        choose(results)  # Raise the same failure on every participating worker.
    return winner


def run_worker(directory):
    # Isolated imports: unsupported plugins/native failures cannot terminate vLLM.
    import kvaf
    import torch
    import torch_npu  # noqa: F401

    cases = json.loads((directory / "spec.json").read_text())["cases"]
    for _, geometry_cases in groupby(cases, key=lambda spec: (spec["token_bytes"], spec["block_size"])):
        run_geometry(directory, list(geometry_cases), kvaf, torch)
    publish(directory / "done.json", {})


def run_geometry(directory, cases, kvaf, torch):
    spec = max(cases, key=lambda case: case["batch"])
    started = time.monotonic()
    torch.npu.set_device(spec["device"])
    device = f"npu:{spec['device']}"
    transport, executor, _, _ = BACKENDS[spec["backend"]]
    get, resources = execution_options(kvaf, spec["backend"], spec["build_dir"], spec["resource_capacity"])
    put_transport = spec["put_transport"]
    put = kvaf.PutExecutionConfig(put_transport, "aiv")
    put_budget = dict(
        cores=2 if put_transport == "urma" else 16,
        kernel_path=str(Path(spec["build_dir"]) / "bin/kvaf_execute_batch_put_kernels.o"),
    )
    if put_transport == "urma":
        put_budget["jettys"] = 2
    runtime = kvaf.NpuRuntime(
        batch_get_token_bytes=spec["token_bytes"],
        batch_get_tokens_per_block=spec["block_size"],
        device_id=spec["device"],
        transport_mode=transport if transport == put_transport else "urma+ubmem",
        default_put=put,
        default_get=get,
        put_resources=[(put, kvaf.ExecutionResources(**put_budget))],
        get_resources=[(get, resources)],
    )
    runtime.link_to(spec["address"])
    # Spread deterministic reads over the configured history of every request.
    generator = torch.Generator().manual_seed(2026)
    per_request = spec["count"] // spec["batch"]
    selected = torch.cat(
        [
            torch.randperm(spec["history"], generator=generator)[:per_request]
            + b * math.ceil(spec["history"] / spec["block_size"]) * spec["block_size"]
            for b in range(spec["batch"])
        ]
    )
    pages, indices = torch.unique(selected // spec["block_size"], sorted=True, return_inverse=True)
    block_bytes = spec["token_bytes"] * spec["block_size"]
    slot_bytes = math.ceil(block_bytes / 4096) * 4096
    runtime.initialize(len(pages) * slot_bytes, slot_bytes)
    init_seconds = time.monotonic() - started
    started = time.monotonic()
    byte = torch.arange(spec["token_bytes"], device=device, dtype=torch.int64)
    for begin in range(0, len(pages), 16):
        page = pages[begin : begin + 16].to(device)
        tokens = page[:, None] * spec["block_size"] + torch.arange(spec["block_size"], device=device)
        source = ((tokens[..., None] * 17 + byte) % 251).to(torch.uint8).reshape(len(page), block_bytes)
        runtime.batch_put(
            list(range(begin, begin + len(page))),
            source,
            [i * block_bytes for i in range(len(page))],
            [block_bytes] * len(page),
        )
    table_handle = runtime.prepare_access_table(torch.arange(len(pages), dtype=torch.int64))
    table = runtime.access_table_view(table_handle, device="npu")
    put_seconds = time.monotonic() - started
    try:
        for index, case in enumerate(cases):
            phases = {"init": init_seconds, "put": put_seconds} if index == 0 else {"init": 0.0, "put": 0.0}
            run_case(directory, case, torch, runtime, table, get, executor, selected, indices, byte, phases)
    finally:
        try:
            runtime.release_access_table(table_handle)
        finally:
            runtime.shutdown()


def run_case(directory, spec, torch, runtime, table, get, executor, selected, active_indices, byte, phases):
    prefix = spec["name"] + "-"
    started = time.monotonic()
    device = f"npu:{spec['device']}"
    selected = selected[: spec["count"]]
    active_indices = active_indices[: spec["count"]]
    generator = torch.Generator().manual_seed(2026)
    indices = torch.zeros(spec["capacity"], device=device, dtype=torch.int32)
    indices[: spec["count"]].copy_(active_indices.to(device=device, dtype=torch.int32))
    offsets = torch.zeros_like(indices)
    offsets[: spec["count"]].copy_(
        ((selected % spec["block_size"]) * spec["token_bytes"]).to(device=device, dtype=torch.int32)
    )
    count = torch.tensor([spec["count"]], device=device, dtype=torch.int32)
    destinations = torch.zeros_like(indices)
    output_slots = torch.randperm(spec["output_tokens"], generator=generator)[: spec["count"]]
    destinations[: spec["count"]].copy_(output_slots.to(device=device, dtype=torch.int32))
    # Repeated nodes use the same stable destination, as graph replays do.
    output = torch.zeros((spec["output_tokens"], spec["token_bytes"]), device=device, dtype=torch.uint8)
    outputs = [output] * GRAPH_CALLS
    stream = torch.npu.Stream(device=spec["device"])
    stream.wait_stream(torch.npu.current_stream(spec["device"]))
    owner = runtime.graph_resources()
    graph = torch.npu.NPUGraph()

    def submit():
        for output in outputs:
            runtime.batch_get(table, indices, offsets, count, destinations, output, stream=stream, execution=get)

    with torch.npu.stream(stream):
        with owner.prepare(stream):
            submit()
        stream.synchronize()
        with owner.capture(stream), torch.npu.graph(graph, stream=stream):
            submit()
        phases["capture"] = time.monotonic() - started
        started = time.monotonic()
        for _ in range(3):
            graph.replay()
        stream.synchronize()
        phases["warmup"] = time.monotonic() - started
        started = time.monotonic()
        if executor == "aicpu":
            for lease in owner.leases:
                runtime.check_batch_get_status(stream, execution=get, graph_lease=lease)
        expected = ((selected.to(device)[:, None] * 17 + byte) % 251).to(torch.uint8).cpu()
        device_slots = output_slots.to(device)
        if not torch.equal(output.index_select(0, device_slots).cpu(), expected):
            raise RuntimeError("BatchGet payload mismatch")
        phases["check"] = time.monotonic() - started
        phases["measure"] = 0.0
        publish(directory / (prefix + "ready.json"), {})
        samples = []
        for sample in range(SAMPLES):
            deadline = time.monotonic() + TIMEOUT_SECONDS
            while not (directory / f"{prefix}go-{sample}.json").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("coordinator did not release sample")
                time.sleep(0.001)
            started = time.monotonic()
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            start.record(stream)
            for _ in range(REPLAYS):
                graph.replay()
            end.record(stream)
            end.synchronize()
            phases["measure"] += time.monotonic() - started
            started = time.monotonic()
            if executor == "aicpu":
                for lease in owner.leases:
                    runtime.check_batch_get_status(stream, execution=get, graph_lease=lease)
            phases["check"] += time.monotonic() - started
            samples.append(start.elapsed_time(end) * 1000 / (GRAPH_CALLS * REPLAYS))
            publish(directory / f"{prefix}sample-{sample}.json", {})
        started = time.monotonic()
        if not torch.equal(output.index_select(0, device_slots).cpu(), expected):
            raise RuntimeError("BatchGet replay payload mismatch")
        phases["check"] += time.monotonic() - started
        graph.reset()
        owner.close()
    publish(
        directory / (prefix + "result.json"),
        {
            "mean_us": sum(samples) / len(samples),
            "samples_us": samples,
            "phase_seconds": phases,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path, required=True)
    directory = parser.parse_args().worker
    try:
        run_worker(directory)
    except Exception as exc:
        publish(directory / "error.json", {"error": f"{type(exc).__name__}: {exc}"})
        raise
