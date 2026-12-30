# SPDX-License-Identifier: Apache-2.0
"""Bind Target DDR pages to the native vLLM prefix cache lifecycle."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from math import lcm

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
    SupportsHMA,
)

from .layout import RuntimeKey
from .state import DDRSlotPool, RequestCacheState, RequestGroupState, target_hbm_request_shape

DDR_REQUEST_GUARD_PAGES = 2


def _ceildiv(value, divisor):
    return (value + divisor - 1) // divisor


@dataclass(frozen=True)
class Capacity:
    block_size: int
    capacities: dict[RuntimeKey, int]
    slots_per_block: dict[RuntimeKey, int]
    hbm_pages: int = 0
    offload_pages: int = 0
    resident_threshold: int = 0

    @classmethod
    def from_writer(cls, writer) -> Capacity:
        """Read the bound pools without creating a prefix archive on a PD decoder."""
        geometry = writer.groups[0].geometry
        weights = Counter(
            layer.runtime_key
            for i, layer in enumerate(writer.groups)
            if i not in getattr(writer, "packed_followers", ())
        )
        policy = getattr(writer, "policy", None)
        threshold = getattr(policy, "resident_threshold", 0)
        return cls(
            geometry[1],
            {g: writer.slots[g].capacity for g in weights},
            dict(weights),
            ((policy.stage_start - geometry[1]) // geometry[1]) if threshold else 0,
            (policy.slot_capacity // geometry[1]) if threshold else 0,
            threshold,
        )

    @property
    def logical_pages(self):
        return min(self.capacities[geometry] // layers for geometry, layers in self.slots_per_block.items())

    def cost(self, num_tokens):
        blocks = _ceildiv(max(0, num_tokens), self.block_size)
        return {geometry: blocks * count for geometry, count in self.slots_per_block.items()}


@dataclass
class PrefixBinding:
    """Target DDR page generation owned by a set of native HBM cache blocks."""

    binding_id: int
    owner: str
    page: int
    members: frozenset[int]
    ready: bool = False


class NativePrefixBindings:
    """Track resource ownership by native block ID, with no hash lookup."""

    def __init__(self, pool):
        self.pool = pool
        self.by_block: dict[int, set[int]] = {}
        self.entries: dict[int, PrefixBinding] = {}
        self.retired: set[int] = set()
        self.next_id = 0

    def install(self):
        # Scope the hooks to this connector's pool. Both allocation reuse and
        # explicit invalidation enter the native eviction method.
        evict = self.pool._maybe_evict_cached_block
        reset = self.pool.reset_prefix_cache

        def evict_with_binding(block):
            siblings = self.invalidate((block.block_id,))
            for block_id in siblings - {block.block_id}:
                evict(self.pool.blocks[block_id])
            return evict(block)

        def reset_with_bindings():
            if not reset():
                return False
            self.invalidate(self.by_block)
            return True

        self.pool._maybe_evict_cached_block = evict_with_binding
        self.pool.reset_prefix_cache = reset_with_bindings

    def select(self, members, page=0):
        """Resolve the DDR owner for blocks already selected by vLLM."""
        candidates = None
        for block_id in members:
            owners = self.by_block.get(block_id)
            if not owners:
                return None
            candidates = set(owners) if candidates is None else candidates & owners
            if not candidates:
                return None
        return next(
            (
                entry_id
                for entry_id in sorted(candidates or ())
                if self.entries[entry_id].ready and self.entries[entry_id].page == page
            ),
            None,
        )

    def attach(self, owner, page, members):
        binding = PrefixBinding(self.next_id, owner, page, frozenset(members))
        self.next_id += 1
        self.entries[binding.binding_id] = binding
        for block_id in binding.members:
            self.by_block.setdefault(block_id, set()).add(binding.binding_id)
        return binding

    def invalidate(self, block_ids):
        """Detach all linked pages before removing their native hash entries."""
        pending = set(block_ids)
        invalidated = set()
        while pending:
            block_id = pending.pop()
            for binding_id in self.by_block.pop(block_id, ()):
                binding = self.entries.pop(binding_id)
                self.retired.add(binding_id)
                invalidated.update(binding.members)
                for sibling in binding.members - {block_id}:
                    bindings = self.by_block[sibling]
                    bindings.remove(binding_id)
                    if not bindings:
                        del self.by_block[sibling]
                    else:
                        pending.add(sibling)
        return invalidated


class RequestSnapshotStore:
    def __init__(self, writer):
        self.writer = writer
        self.pages = {}
        self.capacity = Capacity.from_writer(writer)

    def retain_pages(self, request_id, pages):
        """Retain published Target pages once for their native prefix owners."""
        states = self.writer.requests.get(request_id)
        if not pages or not states:
            return ()
        published = min(len(state.addresses) for state in states)
        pages = {page: binding for page, binding in pages.items() if page < published}
        if not pages:
            return ()
        ordinals = tuple(pages)
        targets = []
        for layer, state in zip(self.writer.groups, states, strict=True):
            keys = [state.keys[page] for page in ordinals]
            addresses = [state.addresses[page] for page in ordinals]
            self.writer.slots[layer.runtime_key].retain(keys)
            targets.append(zip(keys, addresses, strict=True))
        self.pages.update(zip(pages.values(), zip(*targets, strict=True), strict=True))
        return tuple(pages)

    def borrow_pages(self, request_id, binding_ids):
        """Attach a native prefix hit to the request's Target address table."""
        pages = [self.pages[binding_id] for binding_id in binding_ids]
        if request_id in self.writer.requests:
            raise RuntimeError(f"KVAF request {request_id!r} already has a Target binding")
        states = []
        for i, layer in enumerate(self.writer.groups):
            keys = [page[i][0] for page in pages]
            addresses = [page[i][1] for page in pages]
            self.writer.slots[layer.runtime_key].retain(keys)
            states.append(RequestGroupState(RequestCacheState(layer.geometry[1]), addresses, keys))
        self.writer.requests[request_id] = states

    def release_pages(self, binding_ids):
        retired_by_geometry = {}
        for binding_id in binding_ids:
            for layer, (key, _) in zip(self.writer.groups, self.pages.pop(binding_id, ())):
                retired = self.writer.slots[layer.runtime_key].release((key,))
                retired_by_geometry.setdefault(layer.runtime_key, []).extend(retired)
        for geometry, keys in retired_by_geometry.items():
            if keys:
                self.writer.runtimes[geometry].batch_free(keys)
                self.writer.slots[geometry].recycle(keys)


@dataclass
class ArchiveMetadata(KVConnectorMetadata):
    retain_before: dict[str, dict[int, int]]
    retain_after: dict[str, dict[int, int]]
    borrow: dict[str, tuple[int, ...]]
    evict: tuple[int, ...]
    drop: tuple[str, ...]
    finish_tokens: dict[str, int] = field(default_factory=dict)
    hbm_bindings: dict[str, tuple[bool, tuple[int, ...]]] = field(default_factory=dict)


@dataclass
class ArchiveHandshake(KVConnectorHandshakeMetadata):
    capacity: Capacity


@dataclass
class ArchiveWorkerMetadata(KVConnectorWorkerMetadata):
    ready: dict[int, set[int]] = field(default_factory=dict)
    evicted: dict[int, set[int]] = field(default_factory=dict)
    dropped: dict[str, set[int]] = field(default_factory=dict)
    unavailable: set[int] = field(default_factory=set)

    def aggregate(self, other):
        for name in ("ready", "evicted", "dropped"):
            target = getattr(self, name)
            for ID, ranks in getattr(other, name).items():
                target.setdefault(ID, set()).update(ranks)
        self.unavailable.update(other.unavailable)
        return self


class KVAFConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.world_size = vllm_config.parallel_config.tensor_parallel_size
        self.max_model_len = vllm_config.model_config.max_model_len
        self.spec_tokens = getattr(vllm_config.speculative_config, "num_speculative_tokens", 0)
        self.capacity = None
        self.archive = None
        self.rank = 0
        self.bindings = None
        self._reservations = {}
        self._hbm_pool = None
        self._hbm_bindings = {}
        self._new_hbm_bindings = {}
        self._request_pages = {}
        self._admitted = {}
        self._lookup = None
        self._cursors = {}
        self._retains = {}
        self._borrows = {}
        self._drops = set()
        self._finish_tokens = {}
        self._waiting_retains = {}
        self._pending_drops = {}
        self._pending_evictions = {}
        self._ready_ranks = {}
        self._dispatched = set()
        self._processed_metadata = None
        self._worker_meta = ArchiveWorkerMetadata()

    def bind_kv_cache_manager(self, manager):
        super().bind_kv_cache_manager(manager)
        if not manager.enable_caching:
            return
        self.bindings = NativePrefixBindings(manager.block_pool)
        self.bindings.install()
        coordinator = manager.coordinator
        self._groups = tuple(
            (i, group.block_size) for i, group in enumerate(coordinator.single_type_managers) if group.enable_caching
        )
        cache_blocks = coordinator.cache_blocks
        get_computed_blocks = manager.get_computed_blocks

        def cache_with_target(request, num_tokens):
            cache_blocks(request, num_tokens)
            self._stage_bindings(request.request_id, coordinator.get_blocks(request.request_id), num_tokens)

        def lookup_with_target(request):
            blocks, tokens, boundary = get_computed_blocks(request)
            matched, bindings = self._select_pages(blocks.blocks, tokens)
            self._lookup = (request.request_id, bindings)
            if matched < tokens:
                blocks = manager.truncate_computed_blocks(blocks, matched)
                boundary = 0
            return blocks, matched, boundary

        coordinator.cache_blocks = cache_with_target
        manager.get_computed_blocks = lookup_with_target

    def _members(self, blocks, start, stop):
        return tuple(
            block
            for group, size in self._groups
            for block in blocks[group][start // size : stop // size]
            if not block.is_null
        )

    def _stage_bindings(self, request_id, blocks, tokens):
        if self.capacity is None or request_id not in self._reservations:
            return
        step = self._binding_tokens
        selected = self._lookup[1] if self._lookup and self._lookup[0] == request_id else ()
        start = max(self._cursors.get(request_id, 0), len(selected) * self.capacity.block_size)
        while start + step <= tokens:
            stop = start + step
            members = self._members(blocks, start, stop)
            if not members or any(block.block_hash is None for block in members):
                break
            ids = tuple(block.block_id for block in members)
            first = start // self.capacity.block_size
            pages = self._request_pages[request_id]
            for page in range(first, stop // self.capacity.block_size):
                if page not in pages:
                    entry = self.bindings.attach(request_id, page, ids)
                    pages[page] = entry.binding_id
                    self._retains.setdefault(request_id, {})[page] = entry.binding_id
            start = stop
        self._cursors[request_id] = start

    def _select_pages(self, blocks, tokens):
        bindings = []
        if self.capacity is None:
            return 0, ()
        step = self._binding_tokens
        for start in range(0, tokens - step + 1, step):
            stop = start + step
            members = self._members(blocks, start, stop)
            ids = [block.block_id for block in members]
            first = start // self.capacity.block_size
            selected = [self.bindings.select(ids, page) for page in range(first, stop // self.capacity.block_size)]
            if any(binding_id is None for binding_id in selected):
                break
            bindings.extend(selected)
        return len(bindings) * self.capacity.block_size, tuple(bindings)

    @property
    def requires_kv_delivery(self):
        return False

    def bind_archive(self, archive, rank=0):
        self.archive = archive
        self.rank = rank

    def get_handshake_metadata(self):
        return ArchiveHandshake(self.archive.capacity)

    def set_xfer_handshake_metadata(self, metadata):
        if len(metadata) != self.world_size:
            raise ValueError("KVAF capacity handshake must include every TP worker")
        capacities = [value.capacity for value in metadata.values()]
        first = capacities[0]
        if any(
            (
                value.block_size,
                value.slots_per_block,
                value.capacities.keys(),
                value.hbm_pages,
                value.offload_pages,
                value.resident_threshold,
            )
            != (
                first.block_size,
                first.slots_per_block,
                first.capacities.keys(),
                first.hbm_pages,
                first.offload_pages,
                first.resident_threshold,
            )
            for value in capacities
        ):
            raise ValueError("KVAF workers disagree on Target cache geometry")
        self.capacity = Capacity(
            first.block_size,
            {geometry: min(value.capacities[geometry] for value in capacities) for geometry in first.capacities},
            first.slots_per_block,
            first.hbm_pages,
            first.offload_pages,
            first.resident_threshold,
        )
        if first.resident_threshold:
            self._hbm_pool = DDRSlotPool(first.hbm_pages)

        if self.bindings is not None:
            self._binding_tokens = lcm(first.block_size, *(size for _, size in self._groups))

    def _usage_pages(self, request_id, horizon, selected):
        retained = set(self._dispatched)
        if self.bindings is not None:
            retained.update(self.bindings.entries)
        pages = sum(self._reservations.values()) - self._reservations.get(request_id, 0)
        for owner, attachments in self._request_pages.items():
            if owner != request_id:
                owned = set(attachments.values())
                retained.update(owned)
                pages -= len(owned)
        retained.update(selected)
        return pages + len(retained) + horizon - len(selected)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        # Target pages are attached to the native local hit. This connector
        # never supplies additional (external) computed tokens.
        return 0, False

    def admit_target_ddr(self, request):
        capacity = self.capacity
        if capacity is None:
            raise RuntimeError("KVAF capacity handshake was not completed before scheduling")
        request_id = request.request_id
        if request_id in self._pending_drops or request_id in self._drops:
            return False
        generation = getattr(request, "num_preemptions", 0)
        if request_id in self._admitted and self._admitted[request_id] != generation:
            self._drops.add(request_id)
            return False
        selected = self._lookup[1] if self._lookup and self._lookup[0] == request_id else ()
        horizon = (
            _ceildiv(
                min(request.num_prompt_tokens + request.max_tokens, self.max_model_len) + self.spec_tokens,
                capacity.block_size,
            )
            + DDR_REQUEST_GUARD_PAGES
        )
        limit = capacity.logical_pages
        if horizon > limit:
            raise ValueError(f"KVAF DDR cannot hold request {request_id!r}: pages={horizon}, capacity={limit}")
        needed = self._usage_pages(request_id, horizon, selected) - limit
        if needed > 0:
            if self.bindings is not None:
                # The free queue is the native eviction order. Attached blocks
                # in use by another request keep their physical DDR refs.
                protected = set(selected)
                for pages in self._request_pages.values():
                    protected.update(pages.values())
                needed -= len((self._dispatched - self.bindings.entries.keys()) - protected)
                free_queue = self._kv_cache_manager.block_pool.free_block_queue
                for block in free_queue.get_all_free_blocks() if needed > 0 else ():
                    if needed <= 0:
                        break
                    related = self.bindings.by_block.get(block.block_id)
                    if related and not related.intersection(protected):
                        before = len(self.bindings.retired - protected)
                        self._kv_cache_manager.evict_blocks({block.block_id})
                        needed -= len(self.bindings.retired - protected) - before
            return False
        if self._hbm_pool is not None and request_id not in self._hbm_bindings:
            length = min(request.num_prompt_tokens + request.max_tokens, self.max_model_len)
            resident, count = target_hbm_request_shape(
                length, capacity.resident_threshold, capacity.offload_pages, self.spec_tokens
            )
            if count > capacity.hbm_pages:
                raise ValueError(f"KVAF request {request_id!r} needs {count} HBM pages, pool has {capacity.hbm_pages}")
            if count > capacity.hbm_pages - len(self._hbm_pool.references):
                return False
            # Page zero stays reserved for invalid and padded lookups.
            self._hbm_bindings[request_id] = (resident, tuple(page + 1 for page in self._hbm_pool.take(count)))
        self._reservations[request_id] = horizon
        self._request_pages.setdefault(request_id, {})
        return True

    def _release_hbm_binding(self, request_id):
        binding = self._hbm_bindings.pop(request_id, None)
        if binding is not None:
            self._hbm_pool.recycle(self._hbm_pool.release(page - 1 for page in binding[1]))

    def cancel_target_ddr_admission(self, request_id):
        if request_id not in self._admitted:
            self._release_hbm_binding(request_id)
            self._reservations.pop(request_id, None)
            self._request_pages.pop(request_id, None)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        request_id = request.request_id
        if request_id not in self._admitted and request_id in self._hbm_bindings:
            self._new_hbm_bindings[request_id] = self._hbm_bindings[request_id]
        self._admitted[request_id] = getattr(request, "num_preemptions", 0)
        selected = self._lookup[1] if self._lookup and self._lookup[0] == request_id else ()
        self._lookup = None
        if selected:
            self._request_pages[request_id].update(enumerate(selected))
            self._borrows[request_id] = selected

    def request_finished_all_groups(self, request, block_ids):
        if request.request_id in self._reservations:
            self._drops.add(request.request_id)
            computed = max(0, request.num_computed_tokens - getattr(request, "num_in_flight_tokens", 0))
            self._finish_tokens[request.request_id] = min(
                computed, max(request.num_prompt_tokens, request.num_tokens - 1)
            )
        return False, None

    def request_finished(self, request, block_ids):
        return self.request_finished_all_groups(request, (block_ids,))

    def build_connector_meta(self, scheduler_output):
        for request_id in self._reservations.keys() - self._admitted.keys():
            self.cancel_target_ddr_admission(request_id)
        self._lookup = None
        preempted = getattr(scheduler_output, "preempted_req_ids", None) or ()
        self._drops.update(request_id for request_id in preempted if request_id in self._reservations)
        before, after = {}, {}
        for request_id, pages in self._retains.items():
            live = {page: binding for page, binding in pages.items() if binding in self.bindings.entries}
            if live:
                target = after if request_id in scheduler_output.num_scheduled_tokens else before
                target[request_id] = live
                self._dispatched.update(live.values())
        self._retains.clear()
        evict = ()
        if self.bindings is not None:
            evict = tuple(sorted(self.bindings.retired & self._dispatched))
            for binding_id in evict:
                self._pending_evictions[binding_id] = set()
            self.bindings.retired.clear()
        drops = tuple(sorted(self._drops - self._pending_drops.keys()))
        for request_id in drops:
            self._pending_drops[request_id] = set()
            self._cursors.pop(request_id, None)
        self._drops.clear()
        borrow, self._borrows = self._borrows, {}
        finish_tokens, self._finish_tokens = self._finish_tokens, {}
        hbm_bindings, self._new_hbm_bindings = self._new_hbm_bindings, {}
        return ArchiveMetadata(before, after, borrow, evict, drops, finish_tokens, hbm_bindings)

    def update_connector_output(self, connector_output):
        metadata = connector_output.kv_connector_worker_meta
        if metadata is None:
            return
        for binding_id in metadata.unavailable:
            entry = self.bindings.entries.get(binding_id)
            if entry is not None:
                self._kv_cache_manager.evict_blocks(entry.members)
        for binding_id, ranks in metadata.ready.items():
            entry = self.bindings.entries.get(binding_id)
            if entry is not None:
                done = self._ready_ranks.setdefault(binding_id, set())
                done.update(ranks)
                if len(done) == self.world_size:
                    entry.ready = True
                    del self._ready_ranks[binding_id]
        for binding_id, ranks in metadata.evicted.items():
            done = self._pending_evictions[binding_id]
            done.update(ranks)
            if len(done) == self.world_size:
                del self._pending_evictions[binding_id]
                self._dispatched.remove(binding_id)
                self._ready_ranks.pop(binding_id, None)
        for request_id, ranks in metadata.dropped.items():
            done = self._pending_drops[request_id]
            done.update(ranks)
            if len(done) == self.world_size:
                del self._pending_drops[request_id]
                self._reservations.pop(request_id, None)
                self._request_pages.pop(request_id, None)
                self._admitted.pop(request_id, None)
                self._release_hbm_binding(request_id)

    def has_pending_push_work(self):
        return bool(
            self._retains
            or self._drops
            or self._pending_drops
            or self._pending_evictions
            or (self.bindings is not None and self.bindings.retired)
        )

    def has_pending_block_frees(self):
        return self.has_pending_push_work()

    def reset_cache(self):
        if self._reservations:
            return False
        return self.bindings is None or self.bindings.pool.reset_prefix_cache()

    def _queue_retains(self, jobs):
        for request_id, pages in jobs.items():
            self._waiting_retains.setdefault(request_id, {}).update(pages)

    def _retain_published(self, request_id, metadata):
        pages = self._waiting_retains.get(request_id)
        if not pages:
            return
        for page in self.archive.retain_pages(request_id, pages):
            metadata.ready[pages.pop(page)] = {self.rank}
        if not pages:
            del self._waiting_retains[request_id]

    def handle_preemptions(self, kv_connector_metadata):
        metadata = kv_connector_metadata
        if metadata is self._processed_metadata:
            return
        self._queue_retains(metadata.retain_before)
        if metadata.evict:
            evicted = set(metadata.evict)
            for request_id, pages in tuple(self._waiting_retains.items()):
                remaining = {page: binding for page, binding in pages.items() if binding not in evicted}
                if remaining:
                    self._waiting_retains[request_id] = remaining
                else:
                    del self._waiting_retains[request_id]
        writer = self.archive.writer
        for request_id in metadata.drop:
            pages = self._waiting_retains.get(request_id)
            if pages:
                block_size = self.archive.capacity.block_size
                valid_pages = metadata.finish_tokens.get(request_id, 0) // block_size
                end = max((page + 1 for page in pages if page < valid_pages), default=0)
                states = writer.requests.get(request_id)
                # Preserve the old finish-time flush for finalized pages. A
                # preemption can only keep pages already published by Put.
                if end and states and any(len(state.addresses) < end for state in states):
                    writer.policy.publish(request_id, end * block_size)
                elif writer.pending_put is not None and request_id in writer.pending_put[1]:
                    writer.poll_put(wait=True)
                self._retain_published(request_id, self._worker_meta)
                self._worker_meta.unavailable.update(self._waiting_retains.pop(request_id, {}).values())
        writer.release_requests(metadata.drop)
        if metadata.hbm_bindings:
            writer.policy.hbm_bindings.update(metadata.hbm_bindings)
        self._worker_meta.dropped.update({request_id: {self.rank} for request_id in metadata.drop})
        for request_id, bindings in metadata.borrow.items():
            self.archive.borrow_pages(request_id, bindings)
        # Request references acquired by this step survive cache eviction.
        self.archive.release_pages(metadata.evict)
        self._worker_meta.evicted.update({binding_id: {self.rank} for binding_id in metadata.evict})
        self._processed_metadata = metadata

    def publish_prefix_pages(self, metadata, output):
        self._queue_retains(metadata.retain_after)
        if self._waiting_retains:
            worker_meta = output.kv_connector_worker_meta or ArchiveWorkerMetadata()
            for request_id in tuple(self._waiting_retains):
                self._retain_published(request_id, worker_meta)
            if worker_meta.ready:
                output.kv_connector_worker_meta = worker_meta

    def start_load_kv(self, forward_context, **kwargs):
        self.handle_preemptions(self._get_connector_metadata())

    def get_finished(self, finished_req_ids):
        return None, None

    def build_connector_worker_meta(self):
        metadata, self._worker_meta = self._worker_meta, ArchiveWorkerMetadata()
        return metadata if metadata.ready or metadata.evicted or metadata.dropped or metadata.unavailable else None

    def register_kv_caches(self, kv_caches):
        # The runner binds the finalized Target pools later.
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        # Archive tasks finish before forward. No per-layer save or decode wait.
        pass
