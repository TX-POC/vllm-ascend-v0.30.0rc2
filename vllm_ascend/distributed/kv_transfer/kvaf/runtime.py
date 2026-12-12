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
        self.pending_graph_replays = None

    def __getattr__(self, name):
        return getattr(self.native, name)

    def graph_resources(self):
        owner = self.native.graph_resources()
        self.graph_owners.append(owner)
        return owner

    def graph_replay_callback(self, owner):
        """Track PD follower graphs by the model replay that submitted them."""
        if self.pending_graph_replays is None:
            self.pending_graph_replays = {}
        if not owner.leases:
            return None
        done = torch.npu.Event()
        replay = 0

        def on_replay(batch_descriptor):
            nonlocal replay
            # The graph joins its follower nodes before finishing on the
            # replay stream. Read their reports after this actual replay.
            launch_stream = torch.npu.current_stream(self.device)
            done.record(launch_stream)
            replay += 1
            self.pending_graph_replays[owner] = (done, launch_stream, batch_descriptor, replay)

        return on_replay

    def _check_replayed_graphs(self):
        for owner, (done, launch_stream, batch_descriptor, replay) in tuple(self.pending_graph_replays.items()):
            self.stream.wait_event(done)
            for node, lease in enumerate(owner.leases):
                try:
                    self.native.check_batch_get_status(stream=self.stream, graph_lease=lease)
                except (RuntimeError, ValueError) as exc:
                    raise RuntimeError(
                        f"KVAF Decode prefetch batch={batch_descriptor!r} replay={replay} "
                        f"node={node} lease={lease} launch_stream={launch_stream} prefetch_stream={self.stream}: {exc}"
                    ) from exc
            del self.pending_graph_replays[owner]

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
            if self.pending_graph_replays is not None:
                self._check_replayed_graphs()
                return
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
