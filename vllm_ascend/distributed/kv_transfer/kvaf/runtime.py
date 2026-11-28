# SPDX-License-Identifier: Apache-2.0
"""Use the official AICPU Runtime on one stable stream, including graph replay."""

import torch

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
        capacity = args[-5].numel()
        if not 0 < capacity <= self.max_capacity:
            raise ValueError("AICPU Get exceeds the initialized descriptor capacity")
        caller = torch.npu.current_stream(self.device)
        bridge = caller != self.stream
        if bridge:
            self.produced.record(caller)
            self.stream.wait_event(self.produced)
        with torch.npu.stream(self.stream):
            try:
                # The pinned KVAF SDK processes large Gather requests in device windows.
                self.native.batch_get(*args, synchronize=synchronize)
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
            # Main and follower may share the same native Gather execution.
            # Its eager state belongs to the last submission, not this wrapper.
            self.native.drain_get()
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
