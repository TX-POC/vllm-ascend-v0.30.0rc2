# SPDX-License-Identifier: Apache-2.0
"""Real official SDK Put/Get and mutable graph replay, with two DDR owners.

Source KVIP/scripts/env.sh and start a matching CPU service before execution.
The consumer is a byte operation; timings do not represent model SFA latency.
"""

import argparse
from contextlib import ExitStack
from pathlib import Path

import kvaf
import torch
import torch_npu  # noqa: F401

from vllm_ascend.distributed.kv_transfer.kvaf.hbm_layout import HBMLayout
from vllm_ascend.distributed.kv_transfer.kvaf.runtime import AICPURuntime

TOKEN_BYTES = 656
BLOCK_SIZE = 128
TOKENS = 4096
LAYERS = 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peer", required=True)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--descriptor-capacity", type=int, default=17 * 4 * 2048)
    parser.add_argument("--prefetch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--hbm-group-size", type=int, choices=(1, 4), default=4)
    args = parser.parse_args()
    if args.descriptor_capacity < TOKENS or args.iterations < 1:
        parser.error("descriptor-capacity must be >= 4096 and iterations positive")
    torch.npu.set_device(args.device_id)

    def make_runtime(executor):
        put = kvaf.PutExecutionConfig("urma", executor)
        get = kvaf.GetExecutionConfig("urma", executor, "gather" if executor == "aicpu" else "direct")
        resources = {direction: dict(cores=2) for direction in ("put", "get")}
        if executor == "aiv":
            for direction, values in resources.items():
                values.update(
                    jettys=2, kernel_path=str(args.build_dir / "bin" / f"kvaf_execute_batch_{direction}_kernels.o")
                )
        return kvaf.NpuRuntime(
            batch_get_token_bytes=TOKEN_BYTES,
            batch_get_tokens_per_block=BLOCK_SIZE,
            device_id=args.device_id,
            transport_mode="urma",
            default_put=put,
            default_get=get,
            put_resources=[(put, kvaf.ExecutionResources(**resources["put"]))],
            get_resources=[(get, kvaf.ExecutionResources(**resources["get"]))],
        )

    aiv = make_runtime("aiv")
    native_aicpu = make_runtime("aicpu")
    aicpu = None
    graph = None
    graphs = []
    graph_owners = []
    captured = False
    pages = TOKENS // BLOCK_SIZE
    slot_size = (TOKEN_BYTES * BLOCK_SIZE + 4095) // 4096 * 4096
    try:
        for runtime, layer_count in ((aiv, 1), (native_aicpu, 3)):
            runtime.link_to(args.peer)
            runtime.initialize(slot_size * pages * layer_count, slot_size)
        aicpu = AICPURuntime(native_aicpu, f"npu:{args.device_id}", args.descriptor_capacity)
        runtimes = [aiv, aicpu, aicpu, aicpu]
        keys = [
            list(range((layer - 1) * pages, layer * pages)) if layer else list(range(pages)) for layer in range(LAYERS)
        ]
        # Owner and first follower deliberately reuse key IDs in different Runtime regions.
        sources = [torch.empty((TOKENS, TOKEN_BYTES), dtype=torch.uint8, device="npu") for _ in range(LAYERS)]
        addresses = [torch.empty(pages, dtype=torch.int64, device="npu") for _ in range(LAYERS)]
        valid = [torch.ones(pages, dtype=torch.uint8, device="npu") for _ in range(LAYERS)]
        hbm_rows = (args.descriptor_capacity + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
        hbm = HBMLayout(
            (1,) * LAYERS, (tuple(range(LAYERS)),) if args.hbm_group_size == 4 else None, hbm_rows, TOKENS, "npu"
        )
        outputs = [rows[: args.descriptor_capacity].view(torch.uint8) for rows in hbm.layer_rows]
        consumed = [
            torch.empty((args.descriptor_capacity, TOKEN_BYTES), dtype=torch.uint8, device="npu") for _ in range(LAYERS)
        ]
        row = torch.arange(args.descriptor_capacity, dtype=torch.int32, device="npu")
        indices, offsets = torch.zeros_like(row), torch.zeros_like(row)
        count = torch.zeros(1, dtype=torch.int32, device="npu")
        source_offsets = [i * BLOCK_SIZE * TOKEN_BYTES for i in range(pages)]
        lengths = [BLOCK_SIZE * TOKEN_BYTES] * pages
        written = False

        def publish():
            nonlocal written
            torch.npu.synchronize()
            for layer, runtime in enumerate(runtimes):
                if written:
                    runtime.batch_free(keys[layer])
                sources[layer].copy_(torch.randint(0, 256, sources[layer].shape, dtype=torch.uint8, device="npu"))
                hbm.layer_rows[layer][:TOKENS].copy_(sources[layer].view(torch.int8))
                source, put_offsets = hbm.put_source(layer, source_offsets)
                runtime.batch_put(keys[layer], source, put_offsets, lengths)
                handle = runtime.prepare_access_table(keys[layer])
                try:
                    table = runtime.access_table_view(handle, device="npu")
                    addresses[layer].copy_(table.addresses)
                    valid[layer].copy_(table.valid)
                    torch.npu.synchronize()
                finally:
                    runtime.release_access_table(handle)
            written = True

        def get(layer, synchronize=False):
            destinations = row if hbm.strides[layer] == 1 else row * hbm.strides[layer]
            runtimes[layer].batch_get(
                addresses[layer],
                valid[layer],
                indices,
                offsets,
                count,
                destinations,
                hbm.outputs[layer],
                synchronize=synchronize,
            )

        publish()
        for layer in range(LAYERS):
            get(layer, True)  # Warm and register every eventual output before capture.
        produced = [torch.npu.Event() for _ in range(LAYERS - 1)]
        ready = [torch.npu.Event() for _ in range(LAYERS - 1)]

        def forward():
            compute = torch.npu.current_stream()
            get(0)
            for layer in range(LAYERS):
                if args.prefetch and layer + 1 < LAYERS:
                    produced[layer].record(compute)
                    aicpu.stream.wait_event(produced[layer])
                    with torch.npu.stream(aicpu.stream):
                        get(layer + 1)
                        ready[layer].record(aicpu.stream)
                elif not args.prefetch and layer:
                    get(layer)
                consumed[layer].copy_(outputs[layer] + 1)
                if args.prefetch and layer + 1 < LAYERS:
                    compute.wait_event(ready[layer])

        compute = torch.npu.current_stream()
        # Model serving captures several batch graphs but may only use one.
        # Keep the first graph unused to exercise per-owner status/retirement.
        for _ in range(2):
            owners = [(aiv.graph_resources(), compute), (aicpu.graph_resources(), aicpu.stream)]
            graph_owners.extend(owners)
            with ExitStack() as scopes:
                for owner, stream in owners:
                    scopes.enter_context(owner.prepare(stream))
                forward()
            graph = torch.npu.NPUGraph()
            graphs.append(graph)
            with ExitStack() as scopes:
                for owner, stream in owners:
                    scopes.enter_context(owner.capture(stream))
                with torch.npu.graph(graph, stream=compute):
                    forward()
        captured = True
        torch.npu.synchronize()
        for turn, active in enumerate((0, 1, 2049, args.descriptor_capacity, 17)):
            publish()
            row.copy_(torch.arange(args.descriptor_capacity, dtype=torch.int32, device="npu").roll(turn * 7))
            selected = (row + turn * 13).remainder(TOKENS)
            indices.copy_(selected.div(BLOCK_SIZE, rounding_mode="floor"))
            offsets.copy_(selected.remainder(BLOCK_SIZE) * TOKEN_BYTES)
            count.fill_(active)
            for output in outputs:
                output.fill_(203)
            graph.replay()
            torch.npu.synchronize()
            aicpu.check_status()
            for layer, output in enumerate(outputs):
                expected = torch.full((args.descriptor_capacity, TOKEN_BYTES), 203, dtype=torch.uint8, device="npu")
                expected.index_copy_(0, row[:active].long(), sources[layer][selected[:active].long()])
                torch.testing.assert_close(output, expected)
                torch.testing.assert_close(consumed[layer], expected + 1)
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        count.fill_(TOKENS)
        start.record()
        for _ in range(args.iterations):
            graph.replay()
        end.record()
        end.synchronize()
        aicpu.check_status()
        print(
            f"DUAL_RUNTIME_PASS prefetch={args.prefetch} hbm_group_size={args.hbm_group_size} "
            f"unused_graphs=1 graph_ms={start.elapsed_time(end) / args.iterations:.3f}"
        )
    finally:
        if graphs:
            torch.npu.synchronize()
            for captured_graph in reversed(graphs):
                captured_graph.reset()
        try:
            if captured:
                aicpu.check_status()  # Never discard an unchecked device error.
            for owner, stream in reversed(graph_owners):
                owner.close(discard_result=not captured or stream is aicpu.stream)
        finally:
            try:
                native_aicpu.shutdown()
            finally:
                aiv.shutdown()


if __name__ == "__main__":
    main()
