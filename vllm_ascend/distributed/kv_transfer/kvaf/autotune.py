# SPDX-License-Identifier: Apache-2.0
"""Startup-only, process-isolated KVAF Get backend calibration."""

import argparse
import json
import logging
import math
import subprocess
import sys
import time
from collections import Counter
from functools import partial
from itertools import groupby
from pathlib import Path

logger = logging.getLogger("vllm")
# Autotune and serving must use the same provider defaults.
BACKENDS = {
    "aiv_direct": ("urma", "aiv", "direct"),
    "ubmem_direct": ("ubmem", "aiv", "direct"),
    "aicpu_gather": ("urma", "aicpu", "gather"),
    "aicpu_scatter": ("urma", "aicpu", "scatter"),
    "aiv_gather": ("urma", "aiv", "gather"),
    "aiv_scatter": ("urma", "aiv", "scatter"),
    "aiv_gather_scatter": ("urma", "aiv", "gather_scatter"),
}
BACKEND_ALIASES = {
    "aiv": "aiv_direct",
    "ubmem": "ubmem_direct",
    "gather_read": "aicpu_gather",
    "cpu_push_scatter": "aicpu_scatter",
}
MISS_PERCENT = 5
TOPK = 2048
QUERIES = 4
GRAPH_CALLS = 10
REPLAYS = 100
SAMPLES = 5
TIMEOUT_SECONDS = 300


def supported_backends(decode):
    if decode == "li_fetch":
        return ("aiv_direct", "aiv_gather")
    return tuple(BACKENDS)


def execution_options(sdk, backend, build_dir, *, decode="batch_get"):
    transport, executor, algorithm = BACKENDS[backend]
    get = sdk.GetExecutionConfig(transport, executor, algorithm)
    resources = {}
    if executor == "aiv":
        kernel = {"direct": "execute", "gather": "gather", "scatter": "scatter", "gather_scatter": "scatter"}
        resources["kernel_path"] = str(Path(build_dir) / f"bin/kvaf_{kernel[algorithm]}_batch_get_kernels.o")
    if decode == "li_fetch" and backend == "aiv_gather":
        # BatchGet-only workers do not require KVIP.
        from kvip.adapters.vllm.lifetch_v2 import GATHER_FETCH_AIVS

        resources["cores"] = GATHER_FETCH_AIVS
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


def initialize_pd_ddr(runtime, size, slot_size, *, retire_mapping_failure):
    """Return a rejected UBMem allocation only after the SDK confirms retirement."""
    try:
        runtime.initialize_ddr(size, slot_size)
    except RuntimeError as exc:
        if not retire_mapping_failure or "reserve virtual address failed" not in str(exc):
            raise
        # A coordinated initializer can release its slot only after synchronous
        # cleanup. All other errors must reach the gate and block further access.
        runtime.shutdown()
        return exc
    return None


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


def wait_cards(candidate, name, gather, initial_error=None, *, admission_timeout=0):
    # Poll collectively: an early failure must not leave a rank inside a long
    # collective while peers initialize a backend or wait for a native timeout.
    deadline = time.monotonic() + max(TIMEOUT_SECONDS, admission_timeout)
    while True:
        data, error = None, initial_error
        if error is None:
            try:
                data = candidate.poll(name)
                if data is None and time.monotonic() >= deadline:
                    raise TimeoutError(f"candidate timed out waiting for {name}")
            except Exception as exc:
                error = str(exc)
        state = {"error": error, "ready": data is not None}
        if admission_timeout and error is None and data is None:
            # Terminating a live slot owner on a peer's rejection would block
            # that K endpoint for the next candidate and for serving.
            state["initializing"] = True
        states = gather(state)
        if not any(row.get("initializing") for row in states):
            if any(row["error"] for row in states):
                raise RuntimeError(next(row["error"] for row in states if row["error"]))
            if all(row["ready"] for row in states):
                return data
        time.sleep(0.01)


def tune(adapter, batches, history, gather=gather_cards):
    """Run identical candidates on all ranks before any business graph is captured."""
    geometries = Counter(key for key in adapter.runtime_keys.values() if len(key) == 2)
    batches = sorted(set(batches))
    decode = getattr(adapter.config, "decode_backend", "batch_get")
    candidates = adapter.config.autotune_backends or supported_backends(decode)
    # Use one graph API across candidates, including KVAF's ACL-only benchmarks.
    acl_graph = decode == "li_fetch" or any(
        name in ("aicpu_scatter", "aiv_gather", "aiv_scatter", "aiv_gather_scatter") for name in candidates
    )
    identity = dict(
        decode=decode, batches=batches, history=history, geometries=sorted(geometries.items()), candidates=candidates
    )
    peers = gather(identity)
    if any(peer != identity for peer in peers):
        raise RuntimeError("KVAF autotune requires matching graph geometry and candidates across participating cards")
    by_batch = {size: {} for size in batches}
    reporter = adapter.is_autotune_reporter
    started = time.monotonic()
    group_count = sum(geometries.values())
    root = adapter.log_path.parent / (adapter.log_path.stem + "-autotune")
    for ordinal, backend in enumerate(candidates, 1):
        if reporter:
            logger.info(
                "KVAF autotune [%d/%d] testing %s on %d cards (BS=%s history=%d miss=%d%%)",
                ordinal,
                len(candidates),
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
                    acl_graph=acl_graph,
                    decode=decode,
                    device=adapter.device_id,
                    address=adapter.cpu_address,
                    build_dir=adapter.config.build_dir,
                    output_tokens=(size + 1) * (adapter.config.max_hot_tokens + adapter.config.abc_tokens(QUERIES)),
                    weight=weight,
                    name=f"bs{size}-{token_bytes}-{block_size}",
                )
                # Routing is local to each card, outside the common workload identity.
                if eid := getattr(adapter, "cpu_eid", ""):
                    spec["npu_eids"] = [eid]
                if coordinator := getattr(adapter, "initialization_coordinator", ""):
                    spec.update(coordinator=coordinator, admission_timeout=adapter.initialization_timeout)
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
                wait_cards(
                    candidate, prefix + "ready.json", gather, error, admission_timeout=spec.get("admission_timeout", 0)
                )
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
                    logger.debug(
                        "KVAF autotune timing backend=%s case=%s %s (max across cards)", backend, spec["name"], phases
                    )
                total["completed"] += 1
                total["mean_us"] += row["mean_us"] * spec["weight"]
                total["bytes"] += spec["count"] * spec["token_bytes"] * spec["weight"]
            wait_cards(candidate, "done.json", gather)
        except Exception as exc:
            for size in batches:
                if totals[size]["completed"] < len(geometries) or all(
                    totals[other]["completed"] == len(geometries) for other in batches
                ):
                    totals[size]["error"] = f"{spec['name']}: {exc}"
        finally:
            candidate.close()
            gather({"closed": backend})
        for size in batches:
            by_batch[size][backend] = gather(totals[size])
    publish(root / "summary.json", dict(workload=identity, by_batch=by_batch))
    if reporter:
        logger.info(
            "KVAF autotune measured in %.1f s (%d KV groups); details=%s",
            time.monotonic() - started,
            group_count,
            root / "summary.json",
        )
    return by_batch


def spread_tokens(torch, spec):
    """Sample the full max-BS slot span while excluding history padding."""
    count = spec["count"]
    tokens = spec["batch"] * spec["history"]
    boundaries = torch.arange(count + 1, dtype=torch.int64) * tokens // count
    rng = torch.Generator().manual_seed(2026)
    offsets = (torch.rand(count, generator=rng) * boundaries.diff()).long()
    logical = boundaries[:-1] + offsets
    slots_per_request = math.ceil(spec["history"] / spec["block_size"])
    selected = logical + (logical // spec["history"]) * (slots_per_request * spec["block_size"] - spec["history"])
    return selected, spec["batch"] * slots_per_request


def sample_positions(torch, count, max_count, generator):
    # Pick evenly spaced strata from the max-BS sample, then shuffle issue order.
    return (torch.arange(count, dtype=torch.int64) * max_count // count)[torch.randperm(count, generator=generator)]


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
    transport, _, algorithm = BACKENDS[spec["backend"]]
    get, resources = execution_options(kvaf, spec["backend"], spec["build_dir"], decode=spec["decode"])
    put = kvaf.PutExecutionConfig("urma", "aiv")
    put_kernel = Path(spec["build_dir"]) / "bin/kvaf_execute_batch_put_kernels.o"
    runtime = kvaf.NpuRuntime(
        batch_get_token_bytes=spec["token_bytes"],
        batch_get_tokens_per_block=spec["block_size"],
        device_id=spec["device"],
        transport_mode="urma" if transport == "urma" else "urma+ubmem",
        default_put=put,
        default_get=get,
        put_resources=[(put, kvaf.ExecutionResources(kernel_path=str(put_kernel)))],
        get_resources=[(get, resources)],
        npu_eids=spec.get("npu_eids", []),
    )
    selected, slots = spread_tokens(torch, spec)
    pages, indices = torch.unique(selected // spec["block_size"], sorted=True, return_inverse=True)
    block_bytes = spec["token_bytes"] * spec["block_size"]
    slot_bytes = math.ceil(block_bytes / 4096) * 4096
    if "coordinator" in spec:
        # The isolated worker runs this file directly. Release admission before
        # the parent waits for all cards, including peers sharing this endpoint.
        from pd.initialization import initialization_slot

        with initialization_slot(spec["coordinator"], spec["address"], timeout=spec["admission_timeout"]):
            runtime.link_to(spec["address"])
            runtime.initialize()
            error = initialize_pd_ddr(
                runtime, slots * slot_bytes, slot_bytes, retire_mapping_failure=transport == "ubmem"
            )
        if error is not None:
            raise error
    else:
        runtime.link_to(spec["address"])
        runtime.initialize(slots * slot_bytes, slot_bytes)
    init_seconds = time.monotonic() - started
    started = time.monotonic()
    byte = torch.arange(spec["token_bytes"], device=device, dtype=torch.int64)
    for begin in range(0, len(pages), 16):
        page = pages[begin : begin + 16].to(device)
        tokens = page[:, None] * spec["block_size"] + torch.arange(spec["block_size"], device=device)
        source = ((tokens[..., None] * 17 + byte) % 251).to(torch.uint8).reshape(len(page), block_bytes)
        runtime.batch_put(
            pages[begin : begin + len(page)].tolist(),
            source,
            [i * block_bytes for i in range(len(page))],
            [block_bytes] * len(page),
        )
    table_handle = runtime.prepare_access_table(pages)
    table = runtime.access_table_view(table_handle, device="npu")
    put_seconds = time.monotonic() - started
    try:
        for index, case in enumerate(cases):
            phases = {"init": init_seconds, "put": put_seconds} if index == 0 else {"init": 0.0, "put": 0.0}
            run_case(directory, case, torch, runtime, table, get, algorithm, selected, indices, byte, phases)
    finally:
        try:
            runtime.release_access_table(table_handle)
        finally:
            runtime.shutdown()


def run_case(directory, spec, torch, runtime, table, get, algorithm, selected, active_indices, byte, phases):
    prefix = spec["name"] + "-"
    started = time.monotonic()
    device = f"npu:{spec['device']}"
    generator = torch.Generator().manual_seed(2026)
    positions = sample_positions(torch, spec["count"], selected.numel(), generator)
    selected = selected[positions]
    active_indices = active_indices[positions]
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
    if spec["acl_graph"]:
        import kvaf

        graph = kvaf.AclGraph()
        replay = partial(graph.replay, stream)
    else:
        graph = torch.npu.NPUGraph()
        replay = graph.replay

    def submit():
        for output in outputs:
            runtime.batch_get(table, indices, offsets, count, destinations, output, stream=stream, execution=get)

    with torch.npu.stream(stream):
        with owner.prepare(stream):
            submit()
        stream.synchronize()
        with owner.capture(stream):
            if spec["acl_graph"]:
                graph.capture_begin(stream)
                try:
                    submit()
                finally:
                    graph.capture_end()
            else:
                with torch.npu.graph(graph, stream=stream):
                    submit()
        phases["capture"] = time.monotonic() - started
        started = time.monotonic()
        for _ in range(3):
            replay()
        stream.synchronize()
        phases["warmup"] = time.monotonic() - started
        started = time.monotonic()
        if algorithm != "direct":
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
            if spec["acl_graph"]:
                start.synchronize()  # Flush the Torch event before native ACL submissions.
            for _ in range(REPLAYS):
                replay()
            end.record(stream)
            end.synchronize()
            phases["measure"] += time.monotonic() - started
            started = time.monotonic()
            if algorithm != "direct":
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
