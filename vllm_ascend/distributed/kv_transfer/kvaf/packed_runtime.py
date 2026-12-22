# SPDX-License-Identifier: Apache-2.0
"""Single-layer reads from group-packed DDR, with independent Get streams."""

from contextlib import contextmanager

import torch

from .layout import GROUP_WIDTH


class PackedGetRuntime:
    """Select a Get execution without creating a second DDR session.

    Native automatic graph scopes allow only one stream per runtime. Explicit
    node leases keep main Get and prefetch on their existing separate streams.
    Put ownership and key lifetime remain with the shared native session.
    """

    def __init__(self, native, execution, *, owns_native, source_stride=GROUP_WIDTH):
        self.native = native
        self.execution = execution
        self.owns_native = owns_native
        self.source_stride = source_stride
        self.active_graph = None
        self.offset_buffers = {}

    def __getattr__(self, name):
        return getattr(self.native, name)

    def batch_get(self, *args, synchronize=False):
        if self.source_stride != 1:
            args = list(args)
            offsets = args[-4]
            key = (offsets.numel(), offsets.dtype, offsets.device)
            scaled = self.offset_buffers.get(key)
            if scaled is None:
                if self.active_graph is not None and self.active_graph.capturing:
                    raise RuntimeError("Packed Get offset buffer was not prepared before capture")
                scaled = torch.empty_like(offsets)
                self.offset_buffers[key] = scaled
            torch.mul(offsets, self.source_stride, out=scaled)
            args[-4] = scaled
        options = dict(synchronize=synchronize, execution=self.execution)
        if self.active_graph is not None:
            options.update(self.active_graph.before_get(args, synchronize))
        return self.native.batch_get(*args, **options)

    def graph_resources(self):
        return PackedGraphResources(self)

    def check_batch_get_status(self, **kwargs):
        return self.native.check_batch_get_status(execution=self.execution, **kwargs)

    def shutdown(self):
        if self.owns_native:
            self.native.shutdown()


class PackedV2Runtime(PackedGetRuntime):
    """Keep normal packed reads on their original execution and offsets."""

    def __init__(self, lease, packed):
        super().__init__(
            packed.native,
            packed.execution,
            owns_native=packed.owns_native,
            source_stride=packed.source_stride,
        )
        self.lease = lease

    def shutdown(self):
        self.lease.close()
        super().shutdown()


def bind_v2_runtime(writer, key, library, output, *, gather_capacity=None):
    from kvip.adapters.kvaf import KvafGetLease, LeasedRuntime

    runtime = writer.runtimes[key]
    if gather_capacity is not None:
        if key not in writer.gather_leases:
            if hasattr(runtime, "bind_v2_gather_lease"):
                lease = runtime.bind_v2_gather_lease(library, output, gather_capacity)
            else:
                native = writer.prefill_runtimes[key].native
                stream = torch.npu.current_stream(output.device)
                lease = KvafGetLease(torch, native, library, output, stream, gather_capacity=gather_capacity)
            writer.gather_leases[key] = lease
        return writer.gather_leases[key]

    # A PD session owns the receive lock and compute fence for its lifetime.
    # It must retain its identity while KVIP leases the underlying SDK queues.
    if hasattr(runtime, "bind_v2_lease"):
        return runtime.bind_v2_lease(library, output)
    if not isinstance(runtime, (LeasedRuntime, PackedV2Runtime)):
        packed = isinstance(runtime, PackedGetRuntime)
        native = runtime.native if packed else runtime
        lease = KvafGetLease(torch, native, library, output, torch.npu.current_stream(output.device))
        runtime = PackedV2Runtime(lease, runtime) if packed else LeasedRuntime(lease)
        writer.runtimes[key] = runtime
    return runtime.lease


class PackedGraphResources:
    def __init__(self, runtime):
        self.runtime = runtime
        self.nodes = []
        self.leases = []
        self.capturing = False
        self.prepared = False
        self.captured = False
        self.cursor = 0
        self.stream = None

    @contextmanager
    def prepare(self, stream):
        if self.runtime.active_graph is not None or self.prepared or self.nodes:
            raise RuntimeError("Packed Get graph preparation is already active or used")
        self.stream = stream
        self.runtime.active_graph = self
        try:
            yield self
            stream.synchronize()
            for output, capacity, _, _ in self.nodes:
                self.leases.append(
                    self.runtime.native.begin_get_graph(self.runtime.execution, output, capacity, stream=stream)
                )
            self.prepared = True
        finally:
            self.runtime.active_graph = None

    @contextmanager
    def capture(self, stream):
        if not self.prepared or stream != self.stream or self.runtime.active_graph is not None:
            raise RuntimeError("Packed Get capture requires its prepared stream")
        self.capturing = True
        self.cursor = 0
        self.runtime.active_graph = self
        try:
            yield self
            if self.cursor != len(self.nodes):
                raise RuntimeError("Packed Get capture omitted prepared nodes")
            self.captured = True
        finally:
            self.runtime.active_graph = None
            self.capturing = False

    def before_get(self, args, synchronize):
        if torch.npu.current_stream() != self.stream:
            raise RuntimeError("Packed Get submitted on an unprepared stream")
        output, capacity = args[-1], args[-5].numel()
        pointer, size = output.data_ptr(), output.numel() * output.element_size()
        if not self.capturing:
            self.nodes.append((output, capacity, pointer, size))
            return {}
        if synchronize or self.cursor >= len(self.nodes):
            raise RuntimeError("Packed Get capture differs from prepared calls")
        _, expected_capacity, expected_pointer, expected_size = self.nodes[self.cursor]
        if (capacity, pointer, size) != (expected_capacity, expected_pointer, expected_size):
            raise RuntimeError("Packed Get capture changed output storage or capacity")
        lease = self.leases[self.cursor]
        self.cursor += 1
        return {"graph_lease": lease}

    def close(self, *, discard_result=False):
        error = None
        for lease in tuple(self.leases):
            try:
                self.runtime.native.end_get_graph(
                    lease, stream=self.stream, discard_result=discard_result or not self.captured
                )
                self.leases.remove(lease)
            except Exception as exc:
                error = error or exc
        if error is not None:
            raise error
        self.nodes.clear()
