# SPDX-License-Identifier: Apache-2.0
"""Prefill WRITE into the final resident Decode HBM pages."""

from contextlib import nullcontext
from threading import Lock

from ..layout import BLOCK_SIZE, GROUP_WIDTH, TOKEN_BYTES
from .layout import MAX_SEGMENTS

_PAGE_BYTES = BLOCK_SIZE * TOKEN_BYTES


class _LayerEvents:
    """All producers of one interleaved page, including different streams."""

    def __init__(self, events):
        self.events = events

    def synchronize(self):
        for event in self.events:
            event.synchronize()

    def query(self):
        return all(event.query() for event in self.events)


class ResidentLayerGroups:
    """Collect layer events on the producer thread before taking any issuer slots."""

    def __init__(self):
        self.threshold = 0
        self.groups = {}
        self.pending = {}
        self.active = False

    def register(self, bindings, threshold):
        for _, names, _ in bindings:
            if len(names) == 1:
                continue
            self.threshold = max(self.threshold, threshold)
            for name in names:
                if self.groups.setdefault(name, names) != names:
                    raise ValueError("inconsistent interleaved HBM groups across D endpoints")

    def begin(self, requests, contributors):
        if self.pending:
            raise RuntimeError("previous resident HBM group is missing a source layer")
        # Only D knows the final admission decision (including max_tokens).
        # A longer prompt can never use the resident pool.
        self.active = any(
            request.prompt_len <= self.threshold and contributors(request)[1] == 0 for request in requests
        )

    def collect(self, names, name, event):
        events = self.pending.setdefault(names[0], {})
        events[name] = event
        if len(events) < len(names):
            return None
        del self.pending[names[0]]
        return _LayerEvents(tuple(events.values()))


class ResidentTargets:
    """Expose the Decode page pool, excluding prefill staging and duplicate lanes."""

    def __init__(self, pool, memories):
        policy = pool.policy
        self.capacity, partial = divmod(policy.stage_start, BLOCK_SIZE)
        layout = policy.hbm
        names = pool.names
        if (
            not policy.resident_threshold
            or partial
            or self.capacity <= 1
            or set(names) != {name for name, memory in memories.items() if memory.offload_main}
            or len(names) != len(layout.owners)
        ):
            raise ValueError("resident HBM WRITE requires a shared Target pool with per-layer DDR")
        self.groups = {}
        # A WRITE covers every lane of one physical page. Choose its real
        # owner in model order, independently of P's layer-to-lane sharding.
        index = 0
        while index < len(names):
            width = layout.widths[index]
            buffer = layout.buffers[index]
            if (
                width not in (1, GROUP_WIDTH)
                or index + width > len(names)
                or not buffer.is_contiguous()
                or buffer.element_size() != 1
                or buffer.shape[1:] != (BLOCK_SIZE, 1, TOKEN_BYTES)
                or len(buffer) < self.capacity * width
                or any(
                    layout.owners[i] != index
                    or layout.offsets[i] != i - index
                    or layout.strides[i] != width
                    or layout.buffers[i] is not buffer
                    for i in range(index, index + width)
                )
            ):
                raise ValueError("incompatible Target HBM interleave layout")
            self.groups[names[index]] = (names[index : index + width], buffer[: self.capacity * width].view(-1))
            index += width

    def append_bindings(self, layers, tensors):
        bindings = []
        for layer in layers:
            if layer in self.groups:
                names, buffer = self.groups[layer]
                tensors.append(buffer)
                # The SDK inserts its probe as MR 1 before the layer MRs.
                bindings.append((len(tensors) + 1, names, self.capacity))
        return tuple(bindings)


class ResidentWriter:
    """One Push target and stream. The caller fences all source layers first."""

    def __init__(self, initiator, target, stream, memories, bindings, max_bytes):
        import torch

        self._initiator, self._target, self._stream = initiator, target, stream
        self._lock = Lock()
        self._unresolved = False
        self._groups = {}
        self._max_bytes = max_bytes
        used_names, used_mrs = set(), set()
        scratch_pages = 0
        template = None
        for mr_id, names, capacity in bindings:
            if (
                type(mr_id) is not int
                or mr_id < 2
                or mr_id in used_mrs
                or type(capacity) is not int
                or capacity <= 1
                or len(names) not in (1, GROUP_WIDTH)
                or len(set(names)) != len(names)
                or used_names.intersection(names)
                or any(name not in memories or not memories[name].offload_main for name in names)
                or max_bytes < len(names) * _PAGE_BYTES
            ):
                raise ValueError("invalid resident HBM WRITE binding")
            used_names.update(names)
            used_mrs.add(mr_id)
            planes = tuple(memories[name].planes["main"] for name in names)
            if template is None:
                template = planes[0]
            for name, plane in zip(names, planes, strict=True):
                if (
                    plane.shape[1:] not in ((BLOCK_SIZE, TOKEN_BYTES), (BLOCK_SIZE, 1, TOKEN_BYTES))
                    or plane.element_size() != 1
                    or not plane.is_contiguous()
                    or plane.device != template.device
                    or plane.dtype != template.dtype
                ):
                    raise ValueError(
                        f"{name}: resident HBM WRITE requires contiguous C8 main planes, "
                        f"got shape={tuple(plane.shape)} dtype={plane.dtype} device={plane.device} "
                        f"stride={plane.stride()}"
                    )
            # Native SFA exposes a singleton KV head and may use FP8. Pack
            # raw bytes without changing the model views or registered storage.
            planes = tuple(plane.view(torch.int8).view(len(plane), BLOCK_SIZE, TOKEN_BYTES) for plane in planes)
            if len(names) == 1 and planes[0].data_ptr() != memories[names[0]].tensor.data_ptr():
                raise ValueError("resident HBM WRITE requires the main plane at the start of the P layer")
            main_groups = tuple(memories[name].groups["main"] for name in names)
            self._groups[names[0]] = (mr_id, main_groups, planes, capacity)
            if len(names) == GROUP_WIDTH:
                scratch_pages = max(scratch_pages, capacity - 1)

        # A target MR has exactly one local binding. All interleaved groups
        # on this lane share a scratch allocation until fenced SDK completion.
        self._scratch = None
        if scratch_pages:
            pages = min(scratch_pages, MAX_SEGMENTS, max_bytes // (GROUP_WIDTH * _PAGE_BYTES))
            self._scratch = template.new_empty((pages, BLOCK_SIZE, GROUP_WIDTH, TOKEN_BYTES), dtype=torch.int8)
        for leader, (mr_id, _, planes, _) in self._groups.items():
            # Reuse the exact (address, length) already registered for the
            # layer's auxiliary planes when its main bytes can be sent in place.
            source = memories[leader].tensor if len(planes) == 1 else self._scratch.view(-1)
            initiator.bind_source(target, mr_id, source)

    def write(self, leader, pages, block_ids, tokens, first=0):
        """Return the SDK outcome. Never reuse scratch after an uncertain WRITE."""
        mr_id, main_groups, planes, capacity = self._groups[leader]
        if (
            type(tokens) is not int
            or tokens <= 0
            or type(first) is not int
            or first < 0
            or len(pages) != (tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
            or any(type(page) is not int or not 0 < page < capacity for page in pages)
            or len(set(pages)) != len(pages)
        ):
            raise ValueError("invalid resident HBM destination page table")
        # The D reply contains only this chunk's destination pages. Source
        # block tables are still absolute, including any cached prefix.
        blocks = tuple(block_ids[group][first : first + len(pages)] for group in main_groups)
        for ids, plane in zip(blocks, planes):
            if len(ids) != len(pages) or any(type(i) is not int or not 0 <= i < len(plane) for i in ids):
                raise ValueError("invalid resident HBM source page table")

        stride = len(planes) * _PAGE_BYTES
        limit = min(MAX_SEGMENTS, self._max_bytes // stride) if len(planes) == 1 else len(self._scratch)
        with self._lock:
            if self._unresolved:
                return "unresolved", "resident HBM WRITE retains an unresolved submission"
            for start in range(0, len(pages), limit):
                stop = min(start + limit, len(pages))
                destinations = tuple(page * stride for page in pages[start:stop])
                lengths = (stride,) * (stop - start - 1) + (
                    min(BLOCK_SIZE, tokens - (stop - 1) * BLOCK_SIZE) * len(planes) * TOKEN_BYTES,
                )
                self._unresolved = True
                if len(planes) == 1:
                    sources = tuple(page * stride for page in blocks[0][start:stop])
                else:
                    self._pack(planes, blocks, start, stop)
                    sources = tuple(range(0, (stop - start) * stride, stride))
                state, detail = self._initiator.batch_write(
                    self._target, mr_id, sources, destinations, lengths, stream=self._stream
                )
                self._unresolved = state not in ("done", "failed")
                if state != "done":
                    return state, detail
        return state, detail

    def _pack(self, planes, blocks, start, stop):
        import torch

        # HBMLayout interleaves layers inside each token. Gather the actual
        # physical P pages per layer, including noncontiguous prefix hits.
        device = self._scratch.device
        stream = torch.npu.stream(self._stream) if device.type == "npu" else nullcontext()
        with torch.inference_mode(), stream:
            try:
                indices = torch.tensor([ids[start:stop] for ids in blocks], dtype=torch.int64, device=device)
                gathered = [plane.index_select(0, index) for plane, index in zip(planes, indices.unbind())]
                torch.stack(gathered, dim=2, out=self._scratch[: stop - start])
            finally:
                # AICPU can consume the local MR independently of the PyTorch
                # task queue. Fence this eager Push stream only, including errors.
                if device.type == "npu":
                    self._stream.synchronize()
