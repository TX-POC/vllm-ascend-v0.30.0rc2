# SPDX-License-Identifier: Apache-2.0
"""Layer MRs and exclusive Ready ownership within each source group."""

from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from typing import Any
from uuid import uuid4

from .layout import LayerLayout
from .memory import CACHE_ALIGNMENT, layer_order

# v4 splits the producer sources and receiver streams into independent groups.
PULL_API_VERSION = 4
LEGACY_PULL_API_VERSION = 3
PULL_LANES_PER_ROLE = 2
MAX_SOURCE_MRS = 4096


def pull_api_version(cross_layer_pull):
    return PULL_API_VERSION if cross_layer_pull else LEGACY_PULL_API_VERSION


def pull_groups(memories, *, cross_layer_pull, cpu_pull_batch_layers=1):
    """Alternate consecutive Target MRs between the two independent Pull lanes."""
    groups = {}
    counts = dict(target=0, mtp=0)
    key = layer_order if cpu_pull_batch_layers > 1 else None
    for layer in sorted(memories, key=key) if cross_layer_pull else memories:
        memory = memories[layer]
        role = "target" if memory.offload_main else "mtp"
        width = cpu_pull_batch_layers if memory.offload_main else 1
        lane = counts[role] // width % PULL_LANES_PER_ROLE if cross_layer_pull else 0
        counts[role] += 1
        groups.setdefault(role if lane == 0 else f"{role}-{lane}", {})[layer] = memory
    return groups


def validate_disjoint_layer_layouts(layouts):
    ranges = sorted((layout.pa_base, layout.pa_base + layout.nbytes) for layout in layouts)
    if any(end > following for (_, end), (following, _) in zip(ranges, ranges[1:])):
        raise ValueError("registered layer tensors must not overlap")


def batch_identity(path, ready):
    source = ready.source
    if path == "cpu":
        identity = source.source_id, source.region_id, source.region_epoch
    elif path == "npu":
        identity = source.source_id, source.source_epoch
    else:
        raise ValueError("source path must be cpu or npu")
    return identity, ready.sequence, ready.mr_id


@dataclass(frozen=True)
class SourceMetadata:
    peer: str
    layout: LayerLayout
    group: str
    mr_id: int
    region_id: int
    region_epoch: int
    cpu_mr_id: int = 0
    cpu_mr_offset: int = 0
    cpu_mr_length: int = 0

    def check_ready(self, path: str, ready: Any):
        identity, sequence, mr_id = batch_identity(path, ready)
        expected = self.cpu_mr_id if path == "cpu" and self.cpu_mr_id else self.mr_id
        if mr_id != expected or sequence <= 0 or any(value <= 0 for value in identity):
            raise ValueError("Ready does not belong to the registered P layer/MR")
        if path == "cpu" and (
            (ready.source.region_id, ready.source.region_epoch) != (self.region_id, self.region_epoch)
            or ready.source.mr_length != (self.cpu_mr_length or self.layout.nbytes)
        ):
            raise ValueError("Ready does not belong to the registered DDR region/MR length")
        return identity


def validate_cpu_mr_group(metadata, width):
    """Validate one complete slab view in the lane's registered layer order."""
    if width not in (2, 4) or not 1 <= len(metadata) <= width:
        raise ValueError("invalid CPU Pull MR group size")
    head = metadata[0]
    if not 1 <= head.mr_id <= MAX_SOURCE_MRS or (head.mr_id - 1) % width:
        raise ValueError("CPU Pull MR must start at a layer group boundary")
    expected_id = (head.mr_id - 1) // width + 1
    base = head.layout.pa_base
    end = 0
    for index, item in enumerate(metadata):
        offset = end + (-end % CACHE_ALIGNMENT)
        if (
            (item.peer, item.group, item.region_id, item.region_epoch)
            != (head.peer, head.group, head.region_id, head.region_epoch)
            or any(type(n) is not int for n in (item.mr_id, item.cpu_mr_id, item.cpu_mr_offset, item.cpu_mr_length))
            or item.mr_id != head.mr_id + index
            or item.cpu_mr_id != expected_id
            or item.cpu_mr_length != head.cpu_mr_length
            or item.cpu_mr_offset != offset
            or item.layout.pa_base != base + offset
            or item.layout.pa_base % CACHE_ALIGNMENT
            or item.layout.nbytes <= 0
        ):
            raise ValueError("inconsistent CPU Pull MR identity or layer range")
        end = offset + item.layout.nbytes
    if end != head.cpu_mr_length:
        raise ValueError("CPU Pull MR length does not match registered layer payloads")


class LayerRegistration:
    """Business layer view; hardware and batch ownership belong to its group."""

    def __init__(self, owner, name, memory, mr_id, cpu_mr_id=0):
        self.owner, self.tensor = owner, memory.tensor
        self.layout = memory.describe(name)
        offset = length = 0
        if cpu_mr_id:
            tensor = memory.cpu_tensor
            if (
                tensor is None
                or not tensor.is_contiguous()
                or tensor.device != self.tensor.device
                or tensor.untyped_storage().data_ptr() != self.tensor.untyped_storage().data_ptr()
            ):
                raise ValueError("grouped CPU Pull requires a contiguous view of the same P slab")
            offset = self.layout.pa_base - tensor.data_ptr()
            length = tensor.numel() * tensor.element_size()
        self.metadata = SourceMetadata(
            owner.peer,
            self.layout,
            owner.identity,
            mr_id,
            owner.ticket["region_id"],
            owner.ticket["epoch"],
            cpu_mr_id,
            offset,
            length,
        )

    def ready(self, path, production_event):
        owner = self.owner
        if not owner.registered or owner.closed or path in owner.batches:
            raise RuntimeError("source unavailable or previous shared-source batch unresolved")
        source = owner.source(path)
        production_event.synchronize()
        # Pin even a Ready whose reply is lost. No other MR may replace it.
        owner.batches[path] = None
        tensor = self.tensor
        if path == "cpu" and self.metadata.cpu_mr_id:
            tensor = owner.cpu_tensors[self.metadata.cpu_mr_id - 1]
            owner.cpu_owner = self
        ready = source.ready(tensor)
        identity = self.metadata.check_ready(path, ready)
        if owner.identities.setdefault(path, identity) != identity:
            raise ValueError("SDK source identity changed inside a shared MR group")
        owner.batches[path] = ready
        return ready

    def release(self, path, ready):
        self._check_batch(path, ready)
        self.owner.source(path).release_batch(ready)
        del self.owner.batches[path]
        if path == "cpu" and self.metadata.cpu_mr_id:
            self.owner.cpu_owner = None

    def cancel(self, path, ready):
        self._check_batch(path, ready)
        self.owner.source(path).cancel_batch(ready)

    def _check_batch(self, path, ready):
        current = self.owner.batches.get(path)
        self.metadata.check_ready(path, ready)
        if current is None or batch_identity(path, current) != batch_identity(path, ready):
            raise ValueError("completion does not match the active source/sequence/MR")
        if path == "cpu" and self.metadata.cpu_mr_id and self.owner.cpu_owner is not self:
            raise ValueError("only the issuing layer can release a grouped CPU Pull")


class PeerRegistration:
    def __init__(
        self,
        sdk,
        peer,
        memories,
        ticket,
        *,
        device_id,
        cpu_eid,
        npu_eid,
        enable_cpu=True,
        push=False,
        cpu_pull_batch_layers=1,
    ):
        if not peer or not 1 <= len(memories) <= MAX_SOURCE_MRS or ticket.get("version") != 2:
            raise ValueError("multi-MR sources require a peer, 1..4096 layers and DDR ticket v2")
        self.peer, self.ticket, self.identity = peer, ticket, uuid4().hex
        width = cpu_pull_batch_layers if enable_cpu else 1
        self.layers = {
            name: LayerRegistration(self, name, memory, i, (i - 1) // width + 1 if width > 1 else 0)
            for i, (name, memory) in enumerate(memories.items(), 1)
        }
        validate_disjoint_layer_layouts(view.layout for view in self.layers.values())
        self.cpu_owner = self.cpu_tensors = None
        if width > 1:
            self.cpu_tensors = []
            names = tuple(memories)
            for start in range(0, len(names), width):
                group = names[start : start + width]
                tensor = memories[group[0]].cpu_tensor
                if any(memories[name].cpu_tensor is not tensor for name in group):
                    raise ValueError("grouped CPU Pull layers must reference one shared slab view")
                validate_cpu_mr_group([self.layers[name].metadata for name in group], width)
                self.cpu_tensors.append(tensor)
        self.cpu = sdk.CpuPullHbmSource(device_id=device_id, npu_eid=cpu_eid) if enable_cpu else None
        self.npu = None if push else sdk.NpuPullHbmSource(device_id=device_id, npu_eid=npu_eid)
        self.batches = {}
        self.identities = {}
        self.lock = Lock()
        self.failure = None
        self.stage = "created"
        self.attempted = self.cpu_registered = self.registered = self.closed = False
        self.npu_closed = self.npu is None
        self.cpu_closed = self.cpu is None

    def register(self, receiver, stream):
        if self.attempted or self.closed:
            raise RuntimeError("source registration cannot repeat; resolve/close the original group")
        self.attempted = True
        tensors = [view.tensor for view in self.layers.values()]
        if self.cpu is not None:
            self.stage = "cpu_register"
            self.cpu.register(self.ticket, self.cpu_tensors or tensors, stream)
            self.cpu_registered = True
        if self.npu is not None:
            self.stage = "npu_register"
            self.npu.register(tensors, receiver=receiver, stream=stream)
        self.registered = True
        self.stage = "registered"

    @contextmanager
    def operation(self, timeout):
        if not self.lock.acquire(timeout=timeout):
            raise TimeoutError("shared source group is still occupied; retain the waiting layer")
        try:
            if self.failure is not None or self.closed:
                raise RuntimeError("shared source group retains an unresolved operation") from self.failure
            try:
                yield
            except Exception as exc:
                self.failure = exc
                raise
        finally:
            self.lock.release()

    def source(self, path):
        if path == "npu" and self.npu is not None:
            return self.npu
        if path == "cpu" and self.cpu is not None:
            return self.cpu
        raise ValueError(f"source path {path!r} is not available in this group")

    def close(self):
        if self.batches:
            raise RuntimeError("shared source still has active or unresolved Ready batches")
        if not self.npu_closed:
            self.npu.shutdown()  # SDK coordinates reader retirement, including partial register failures.
            self.npu_closed = True
        if not self.cpu_closed:
            self.cpu.shutdown()
            self.cpu_closed = True
        self.closed = True
