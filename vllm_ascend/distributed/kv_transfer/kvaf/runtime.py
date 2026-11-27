# SPDX-License-Identifier: Apache-2.0
"""Use the official AICPU Runtime on one stable stream, including graph replay."""

import torch

AICPU_MAX_GET_REQUESTS = 65536
# The pinned SDK exposes this per-lease InvalidState as a Python ValueError.
GATHER_GRAPH_NOT_REPLAYED = "Gather graph has not been replayed"


class AICPURuntime:
    """Own one official SDK session; its DDR belongs only to follower layers.

    SDK GatherRead requires warmup and replay on the same stream. Prefill and
    serial Get callers bridge to that stream using device events. Put and key
    metadata retain the official SDK's interfaces and ownership.
    """

    def __init__(self, runtime, device, descriptor_capacity):
        if descriptor_capacity < 1:
            raise ValueError("AICPU descriptor capacity must be positive")
        self.native = runtime
        self.device = torch.device(device)
        self.stream = torch.npu.Stream(device=self.device)
        self.produced, self.ready = torch.npu.Event(), torch.npu.Event()
        self.chunk_counts = torch.empty(
            ((descriptor_capacity + AICPU_MAX_GET_REQUESTS - 1) // AICPU_MAX_GET_REQUESTS,),
            dtype=torch.int32,
            device=self.device,
        )
        self.max_capacity = descriptor_capacity
        self.submitted = False
        self.graph_owners = []

    def __getattr__(self, name):
        return getattr(self.native, name)

    def graph_resources(self):
        owner = self.native.graph_resources()
        self.graph_owners.append(owner)
        return owner

    def batch_get(self, *args, synchronize=False):
        if len(args) not in (6, 7):
            raise ValueError("AICPU Get expects DeviceAccessTable or addresses/valid arguments")
        tables, (indices, offsets, count, destinations, output) = args[:-5], args[-5:]
        capacity = indices.numel()
        if not 0 < capacity <= self.max_capacity:
            raise ValueError("AICPU Get exceeds the initialized descriptor capacity")
        caller = torch.npu.current_stream(self.device)
        bridge = caller != self.stream
        if bridge:
            self.produced.record(caller)
            self.stream.wait_event(self.produced)
        with torch.npu.stream(self.stream):
            try:
                for chunk, start in enumerate(range(0, capacity, AICPU_MAX_GET_REQUESTS)):
                    end = min(start + AICPU_MAX_GET_REQUESTS, capacity)
                    selected_count = count
                    if capacity > AICPU_MAX_GET_REQUESTS:
                        selected_count = self.chunk_counts[chunk : chunk + 1]
                        torch.sub(count, start, out=selected_count)
                        selected_count.clamp_(min=0, max=end - start)
                    self.native.batch_get(
                        *tables,
                        indices[start:end],
                        offsets[start:end],
                        selected_count,
                        destinations[start:end],
                        output,
                        synchronize=synchronize,
                    )
                    self.submitted = True
                if bridge:
                    self.ready.record(self.stream)
                for tensor in args:
                    if isinstance(tensor, torch.Tensor) and tensor.device.type == "npu":
                        tensor.record_stream(self.stream)
            except Exception:
                self.stream.synchronize()  # Retain descriptors/DDR until already submitted work exits.
                raise
        if bridge:
            caller.wait_event(self.ready)

    def check_status(self):
        if self.submitted:
            self.native.check_batch_get_status(stream=self.stream)
            for owner in self.graph_owners:
                unreplayed_error = None
                replayed = False
                for lease in owner.leases:
                    try:
                        self.native.check_batch_get_status(stream=self.stream, graph_lease=lease)
                    except ValueError as exc:
                        # vLLM captures several batch shapes but need not replay
                        # all of them. An unused lease has no result to check.
                        # Keep checking the remaining leases for actual errors.
                        if str(exc) != GATHER_GRAPH_NOT_REPLAYED:
                            raise
                        unreplayed_error = exc
                    else:
                        replayed = True
                # Every node of one model graph runs on replay, including
                # zero-miss Gets. A partially executed graph is not unused.
                if replayed and unreplayed_error is not None:
                    raise unreplayed_error
