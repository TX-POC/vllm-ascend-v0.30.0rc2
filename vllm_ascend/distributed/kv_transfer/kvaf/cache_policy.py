# SPDX-License-Identifier: Apache-2.0
"""Prefill/decode residency, ABC mapping, and asynchronous LRU feedback."""

import logging
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, field, replace
from threading import Lock
from time import perf_counter_ns, thread_time_ns, time_ns
from types import SimpleNamespace

import numpy as np
import torch

from .adapter import NativeCacheAdapter
from .hbm_layout import HBMLayout, charged_history
from .layout import (
    BLOCK_SIZE,
    HISTORY,
    MAX_QUERIES,
    NATIVE_BITMAP_WORDS,
    NATIVE_SLOT_CAPACITY,
    SLOTS,
    TAIL,
    TOKEN_BYTES,
    TOPK,
    bind_decode_index_groups,
)
from .lru_upload import LRUUpload, OwnerBitmaps
from .metrics import LOG_INTERVAL_SECONDS, HotMissStats
from .native_lru import NativeLRU
from .traffic import allocate_receipts
from .transfer import get_tokens

logger = logging.getLogger("vllm")

# LIFetchV2 post_group.h publishes each row's unique count in word zero.
_V2_MISS_ROW_WORDS = 32

# Retain the previous protection if an installed mask is unavailable.
LAGGED_VICTIM_PREFIX = 768


class DecodeHotCache(NativeCacheAdapter):
    slot_capacity = SLOTS
    history_capacity = HISTORY
    share_get_registration = False
    decode_metadata = None
    warm_fixed_slots = True

    def __init__(
        self,
        pool,
        native=None,
        staging_tokens=0,
        group_sizes=None,
        hot_tokens=HISTORY,
        tail_tokens=TAIL,
        hbm_groups=None,
        defer_target_pool=False,
        query_width=MAX_QUERIES,
        descriptor_slots=TOPK * MAX_QUERIES,
    ):
        self.group_sizes = tuple(group_sizes or [1] * len(pool.names))
        self.layered_hot = not isinstance(hot_tokens, int)
        self.owner_hot = tuple(hot_tokens) if self.layered_hot else None
        self.history_capacity = (
            charged_history(self.group_sizes, hbm_groups, hot_tokens) if self.layered_hot else hot_tokens
        )
        self.max_history = max(hot_tokens) if self.layered_hot else hot_tokens
        self.tail_tokens = tail_tokens
        self.tail_start = self.history_capacity
        self.slot_capacity = self.tail_start + self.tail_tokens
        if self.max_history + tail_tokens > NATIVE_SLOT_CAPACITY:
            raise ValueError(f"LIDU resident slot budget exceeds {NATIVE_SLOT_CAPACITY}")
        if self.max_history + tail_tokens > pool.max_tokens:
            raise ValueError("KVAF hot slots exceed the token/slot map capacity")
        super().__init__(pool, native=native, query_width=query_width, descriptor_slots=descriptor_slots)
        layers, batch = len(pool.names), pool.max_requests
        self._hbm_groups = hbm_groups
        self._prefill_staging_tokens = staging_tokens
        self._put_capacity = max(staging_tokens, batch * tail_tokens)
        self._target_pool_tokens = BLOCK_SIZE if defer_target_pool else batch * self.slot_capacity
        self.hbm = HBMLayout(
            self.group_sizes,
            hbm_groups,
            self._target_pool_tokens + staging_tokens,
            self._put_capacity,
            pool.device,
            self.owner_hot,
        )
        self.hot = self.hbm.buffers
        self.get_output_indices = (
            torch.empty_like(self.output_indices) if any(s > 1 for s in self.hbm.strides) else None
        )
        # Capture warmup has query lengths but no request plans or valid maps.
        # Reserve row zero and the first physical block for dummy/padded queries.
        # A base of one also maps LI's -1 sentinel inside the guard row; it must
        # not point at a real owner's mapping when a padded graph is replayed.
        pool.storage["token_to_slot"][:, 0].zero_()
        # Real owner 1 + LI(-1) still addresses this sentinel.
        pool.storage["token_to_slot"][:, 0, -1].fill_(-1)
        for cache in self.hot:
            cache[0].zero_()
        self.mapped = {}
        self.addresses = torch.zeros((batch, layers, self.qcap), dtype=torch.int64, device=pool.device)
        self.valid = torch.zeros_like(self.addresses, dtype=torch.uint8)
        self.write_slots = torch.full((self.max_queries,), -1, dtype=torch.int64, device=pool.device)
        self.query_bases = torch.ones((self.max_queries, 1, 1), dtype=torch.int64, device=pool.device)
        self.spare_slots = torch.zeros((layers, batch, TOPK), dtype=torch.int32, device=pool.device)
        self.spare_bitmap = torch.zeros((layers, batch, NATIVE_BITMAP_WORDS), dtype=torch.int32, device=pool.device)
        self.resident_tables = torch.zeros(
            (batch, self.slot_capacity // BLOCK_SIZE), dtype=torch.int32, device=pool.device
        )
        self.owners = {}
        self.free = list(range(batch - 1, 0, -1))  # Row zero guards LI's -1 entries.
        self.abc_begin = {}
        self.replay_pending = set()
        self.prefill_hot_ranges = {}
        self.published_pages = {}
        self.page_clear_rows = set()
        self.abc_changed = set()
        self.writer = None
        self.traffic_trace = None
        self.put_targets = {}
        self.bytes_outputs = []
        self.attention_caches = []
        self.abc_descriptors = torch.empty((layers, batch, 4), dtype=torch.int32, device=pool.device)
        self.uploaded_table_owners = None
        self.uploaded_query_layout = None
        self.uploaded_budgets = None
        self.transfer_host = [{}, {}]
        self.deferred_lru = None
        self.current_ids = ()
        self.prepared = False
        self.prefetch_targets = {}
        self.prefetch_stream = None
        self.prefetch_events = {}
        self.pending_prefetch = None
        self.plan_owners = tuple(range(layers))
        self.plan_layers = tuple(range(layers))
        self.plan_rows = {i: i for i in range(layers)}
        self.owner_bitmaps = None
        self.abc_rows = self.plan_rows
        self.abc_runs = ((None, self.tail_start),)
        self.plan_weights = tuple(self.group_sizes)
        self.plan_members = {i: (i,) for i in range(layers)}
        self.shared_plan = None
        addresses, valid = self.addresses.view(-1), self.valid.view(-1)
        self.get_addresses = tuple(addresses for _ in range(layers))
        self.get_valid = tuple(valid for _ in range(layers))

    def bind_shared_plans(self, indexed_impls):
        """Share residency within native index groups, keeping physical KV separate.

        Native followers also share TopK in mixed batches. Do not alias maps
        for decode-only forced sharing: its mixed-batch selections can differ.
        The physical layer count remains the stride of the remote address table.
        """
        members = {}
        for _, impl in sorted(indexed_impls, key=lambda item: item[0]):
            owner = getattr(impl, "kvaf_index_owner", None)
            if owner is not None:
                members.setdefault(id(owner), []).append(impl)
        owners = list(range(self.group_count))
        for group in members.values():
            physical = [impl.kvaf_hot[1] for impl in group]
            if (
                len(physical) < 2
                or len(set(physical)) != len(physical)
                or physical != list(range(physical[0], physical[0] + len(physical)))
                or any(self.group_sizes[i] != 1 for i in physical)
                or group[0].skip_topk
                or any(not impl.skip_topk for impl in group[1:])
            ):
                continue
            for layer in physical:
                owners[layer] = physical[0]
        self.plan_owners = tuple(owners)
        self.plan_layers = tuple(i for i, owner in enumerate(owners) if i == owner)
        self.plan_rows = {owner: row for row, owner in enumerate(self.plan_layers)}
        if not self.layered_hot:
            self.abc_rows = self.plan_rows
        self.plan_members = {
            owner: tuple(i for i, value in enumerate(owners) if value == owner) for owner in self.plan_layers
        }
        self.plan_weights = tuple(
            sum(self.group_sizes[i] for i in self.plan_members[owner]) for owner in self.plan_layers
        )
        if not hasattr(self, "physical_map_groups"):
            self.physical_map_groups = tuple(self.map_groups)
        original_maps = self.physical_map_groups
        self.map_groups = [original_maps[owner] for owner in owners]
        addresses, valid = self.addresses.view(-1), self.valid.view(-1)
        # These contiguous views only change the table base pointer. Owner
        # indices then address each target layer without an Add/Copy kernel.
        self.get_addresses = tuple(addresses[(i - owner) * self.qcap :] for i, owner in enumerate(owners))
        self.get_valid = tuple(valid[(i - owner) * self.qcap :] for i, owner in enumerate(owners))
        logger.debug(
            "KVAF shared LIDU plans: physical_groups=%s planning_groups=%s shared_followers=%s; "
            "Get uses fixed address-table views",
            self.group_count,
            len(self.plan_layers),
            self.group_count - len(self.plan_layers),
        )

    def bind_second_layer_prefetch(self, indexed_impls, *, enabled):
        """Bind adjacent layers within each logical group before graph capture.

        Packed physical groups already fetch all member layers together. Keep
        them unchanged, including groups spanning a proposed pair. The method
        and configuration names retain compatibility with second-layer prefetch.
        """
        self.prefetch_targets.clear()
        members = {}
        for _, impl in sorted(indexed_impls, key=lambda item: item[0]):
            owner = getattr(impl, "kvaf_index_owner", None)
            if owner is not None:
                members.setdefault(id(owner), []).append(impl)
        if enabled:
            for group in members.values():
                for current, following in zip(group, group[1:]):
                    source, target = current.kvaf_hot[1], following.kvaf_hot[1]
                    if source != target and self.group_sizes[source] == self.group_sizes[target] == 1:
                        self.prefetch_targets[source] = target
        if self.prefetch_targets and self.pool.on_npu:
            runtime = getattr(self.writer, "decode_prefetch_runtime", None) or getattr(
                self.writer, "aicpu_runtime", None
            )
            self.prefetch_stream = runtime.stream if runtime is not None else torch.npu.Stream(device=self.pool.device)
            self.prefetch_events = {source: (torch.npu.Event(), torch.npu.Event()) for source in self.prefetch_targets}
        logger.debug(
            "KVAF layerwise prefetch: enabled=%s pair_count=%s; join before consumption",
            enabled,
            len(self.prefetch_targets),
        )

    def _join_prefetch(self):
        """Join before ANY subsequent Get: the SDK reuses transport state.

        The same ordering also protects the serial LIDU descriptor scratch.
        Returning the result lets the intended consumer skip LIDU/Get entirely.
        Both record and wait are device operations captured by ACLGraph.
        """
        pending = self.pending_prefetch
        if pending is not None:
            _, mapped, _, ready = pending
            torch.npu.current_stream(self.pool.device).wait_event(ready)
            if mapped.device.type == "npu":
                mapped.record_stream(torch.npu.current_stream(self.pool.device))
            self.pending_prefetch = None
        return pending

    def _prefetch_next_layer(self, layer, topk, metadata):
        target = self.prefetch_targets.get(layer)
        if target is None or self.prefetch_stream is None or metadata.num_prefills:
            return
        compute = torch.npu.current_stream(self.pool.device)
        produced, ready = self.prefetch_events[layer]
        # The owner's Get and descriptor reads must finish before the next Get
        # starts, even when the two layers share the same native runtime.
        produced.record(compute)
        self.prefetch_stream.wait_event(produced)
        with torch.npu.stream(self.prefetch_stream):
            try:
                mapped = self.run(target, topk, metadata, prefetch=True)
                ready.record(self.prefetch_stream)
                if topk.device.type == "npu":
                    topk.record_stream(self.prefetch_stream)
            except Exception:
                # Planning/Get may already be queued even though no pending
                # result/event was published. Drain before exception cleanup
                # can free DDR slots, shared descriptors or the SDK runtime.
                self.prefetch_stream.synchronize()
                raise
        self.pending_prefetch = (target, mapped, metadata.cum_query_lens.shape[0], ready)

    @property
    def nbytes(self):
        return super().nbytes + self.hbm.nbytes + self.abc_descriptors.numel() * self.abc_descriptors.element_size()

    def bind(self, manager):
        super().bind(manager)
        self.writer = manager.writer
        if self.group_count != len(self.pool.names):
            raise ValueError("Hot Get requires one Target layout per allocated layer")
        for i, layer in enumerate(self.writer.groups):
            if (
                layer.geometry != (TOKEN_BYTES * self.group_sizes[i], BLOCK_SIZE)
                or not layer.layout.packed_c8
                or layer.layout.planes[0].page_stride_bytes != BLOCK_SIZE * TOKEN_BYTES * self.group_sizes[i]
            ):
                raise ValueError("Original LIDU/Get requires block-128 packed C8 with 656 bytes/token")
        # Prolog/SFA require the original dtype (e.g. FP8), not the raw int8 storage.
        self.attention_caches = [
            self.hbm.read_buffers[i].view(layer.source.dtype) for i, layer in enumerate(self.writer.groups)
        ]
        # BatchGet addresses output rows by token; each row must be token_bytes.
        self.bytes_outputs = self.hbm.outputs
        # All AICPU followers of an interleaved group register the allocation base.
        followers = {i for i, layer in enumerate(self.writer.groups) if len(layer.runtime_key) == 3}
        self.get_outputs, self.get_output_lanes = zip(
            *(
                self.hbm.get_target(i, self.share_get_registration or self.layered_hot or i in followers)
                for i in range(len(self.bytes_outputs))
            )
        )
        zero = torch.zeros(1, dtype=torch.int32, device=self.pool.device)
        for i, layer in enumerate(self.writer.groups):
            get_tokens(
                self.writer.runtimes[layer.runtime_key],
                self.addresses.view(-1),
                self.valid.view(-1),
                self.indices,
                self.offsets,
                zero,
                self.output_indices,
                self.get_outputs[i],
                synchronize=True,
            )
        logger.debug(
            "KVAF Get enabled: independent Target hot slots=%s+%s per request",
            self.history_capacity,
            self.tail_tokens,
        )
        # Inspect allocated views once at startup; never read device tensor values.
        sample = next((i for i, width in enumerate(self.hbm.widths) if width > 1), 0)
        owner = self.hbm.owners[sample]
        members = tuple(i for i, value in enumerate(self.hbm.owners) if value == owner)
        logger.info(
            "KVAF resident layout: device=%s DDR_width_counts=%s HBM_width_counts=%s "
            "sample_DDR_groups=%s HBM_layer_offsets=%s HBM_token_stride_bytes=%s "
            "Get_output_offset_bytes=%s Get_output_lanes=%s SFA_shared_buffer=%s SFA_shape=%s",
            self.pool.device,
            dict(Counter(self.group_sizes)),
            dict(Counter(self.hbm.widths)),
            members,
            tuple(self.hbm.offsets[i] for i in members),
            tuple(self.hbm.layer_rows[i].stride(0) * self.hbm.layer_rows[i].element_size() for i in members),
            tuple(self.get_outputs[i].data_ptr() - self.hot[sample].data_ptr() for i in members),
            tuple(self.get_output_lanes[i] for i in members),
            len({self.attention_caches[i].data_ptr() for i in members}) == 1,
            tuple(self.attention_caches[sample].shape),
        )

    def _hbm_binding(self, req_id):
        return getattr(self, "hbm_bindings", {}).get(req_id)

    def history_for(self, layer):
        return self.hbm.history_by_layer[layer] if self.layered_hot else self.history_capacity

    def _hbm_slot(self, req_id, local_slot, layer=None):
        binding = self._hbm_binding(req_id)
        if binding is None:
            return self.owners[req_id] * self.slot_capacity + local_slot
        page, offset = divmod(local_slot, BLOCK_SIZE)
        if layer is not None and self.layered_hot and not binding[0]:
            return int(self._hbm_table(req_id, layer)[page]) * BLOCK_SIZE + offset
        return binding[1][page] * BLOCK_SIZE + offset

    def _hbm_table(self, req_id, layer=None):
        binding = self._hbm_binding(req_id)
        if binding is not None:
            if layer is not None and self.layered_hot and not binding[0]:
                return self.hbm.owner_pages(layer, binding[1])
            return np.asarray(binding[1], dtype=np.int32)
        pages = self.slot_capacity // BLOCK_SIZE
        start = self.owners[req_id] * pages
        return np.arange(start, start + pages, dtype=np.int32)

    def release(self, req_id):
        pending = self._join_prefetch()
        if pending is not None:
            pending[-1].synchronize()  # Exceptional unfinished forward; DDR slots are about to be freed.
        self.shared_plan = None
        self.writer.check_aicpu_status()
        self.put_targets.pop(req_id, None)
        self.prefill_hot_ranges.pop(req_id, None)
        if getattr(self, "resident_threshold", 0):
            self.hbm_bindings.pop(req_id, None)
            self.resident_ready.discard(req_id)
            if self.decode_metadata is None or not self.decode_metadata.delta:
                self.uploaded_table_owners = self.table_ids = None
        owner = self.owners.pop(req_id, None)
        if owner is not None:
            self.free.append(owner)
        self.abc_changed.discard(req_id)
        self.replay_pending.discard(req_id)
        for key in tuple(self.abc_begin):
            if key[0] == req_id:
                del self.abc_begin[key]
        for key in tuple(self.published_pages):
            if key[0] == req_id:
                del self.published_pages[key]

    def _restore_first_decode_tail(self, layer, req_id, state, start, end):
        # The local Prefill path already wrote the partial page into ABC.
        pass

    def prepare(self, manager, *, decode, padded_requests, replay_pages=None):
        self._join_prefetch()
        self.shared_plan = None
        frame = manager.groups[0]
        ids = frame.request_ids
        self.enabled, self.batch, self.current_ids = decode, padded_requests, ids
        self.prepared = True
        ring = self.turn % 2
        event = self.done[ring]
        if event is not None and not event.query():
            event.synchronize()
        host = self.transfer_host[ring]

        def staging(key, target):
            source = host.get(key)
            if source is None or source.shape != target.shape or source.dtype != target.dtype:
                source = host[key] = torch.empty(target.shape, dtype=target.dtype, pin_memory=self.pool.on_npu)
            return source

        def upload(key, target, values):
            source = staging(key, target)
            source.numpy()[...] = values
            target.copy_(source, non_blocking=self.pool.on_npu)

        # Only offloaded decode rows cache a device-visible ABC boundary.
        pages_changed = not decode
        batch = self.pool.max_requests
        reuse = self.decode_metadata is not None and self.decode_metadata.reuse
        if not reuse:
            entries = np.full(batch, batch, np.int32)
            ends = np.zeros(batch, np.int32)
        # V2 owns its counts, lengths and slot outputs. Eager DP padding
        # still needs query ends, and paged V2 reads the entry flags.
        fused = bool(getattr(self, "indexer_selectors", None))
        shared_pages = getattr(self, "resident_threshold", 0)
        if not fused:
            lengths = np.zeros(batch, np.int32)
            logical = np.ones(batch, np.int32)
            if not reuse:
                budgets = np.zeros(batch, np.int32)
                if not shared_pages:
                    writes = np.full(self.max_queries, -1, np.int64)
                bases = np.ones((self.max_queries, 1, 1), np.int64)
        if decode:
            slots = self.spare_slots[: len(self.plan_layers)]
            candidate_bitmap = getattr(self, "fused_candidate_bitmap", None)
            bitmaps = self.spare_bitmap[: len(self.plan_layers)] if candidate_bitmap is None else candidate_bitmap
            lru_upload = getattr(manager, "lru_upload", None)
            inline_rows = None
            if lru_upload is not None:
                if reuse:
                    requests = self.decode_metadata.lru_rows
                else:
                    for req_id in ids:
                        if req_id not in self.owners:
                            self.owners[req_id] = self.free.pop()
                            self.addresses[self.owners[req_id]].zero_()
                            self.valid[self.owners[req_id]].zero_()
                    requests = tuple(
                        (req_id, 0 if (self._hbm_binding(req_id) or (False,))[0] else self.owners[req_id])
                        for req_id in ids
                    )
                inline_rows = lru_upload.missing_rows(requests)
            inline_ordinals = {} if inline_rows is None else {row: i for i, row in enumerate(inline_rows)}
            if inline_rows is None or inline_rows:
                candidates_host = staging("victims_batch", slots)
                bitmap_host = staging("bitmap_batch", bitmaps)
                if inline_rows is not None:
                    candidates_host = lru_upload.compact(candidates_host, len(inline_rows))
                    bitmap_host = lru_upload.compact(bitmap_host, len(inline_rows))
                candidate_values = candidates_host.numpy()
                bitmap_values = bitmap_host.numpy()
                candidate_values.fill(0)
                bitmap_values.fill(0)
            abc = self.abc_descriptors[: len(self.plan_layers)]
            descriptors_host = staging("abc_batch", abc)
            descriptors = descriptors_host.numpy()
            descriptors.fill(0)
            table_owners = ids if shared_pages else None
            if shared_pages and self.decode_metadata is not None:
                # The scheduler can issue a new page reservation for the same
                # request ID. begin() already checked every binding on a hit.
                table_owners = (
                    self.uploaded_table_owners if reuse else tuple((req, self.hbm_bindings[req]) for req in ids)
                )
            steady_abc = (
                reuse
                and inline_rows is not None
                and not inline_rows
                and self.decode_metadata.advance_abc(self, descriptors)
            )
            if not steady_abc:
                self._validate_shared_progress(manager)
            if not reuse:
                ends.fill(frame.query_offsets[-1])
                ends[: len(ids)] = frame.query_offsets[1:]
            for row_index, req_id in enumerate(ids):
                state = frame.rows[row_index].state
                progress = state.progress
                if steady_abc:
                    if not fused:
                        logical[row_index] = progress.write_end
                        if not self.plans[req_id].resident:
                            lengths[row_index] = progress.write_end
                    continue
                if req_id not in self.owners:
                    self.owners[req_id] = self.free.pop()
                    self.addresses[self.owners[req_id]].zero_()
                    self.valid[self.owners[req_id]].zero_()
                pool_row = self.owners[req_id]
                begin, end = frame.query_offsets[row_index : row_index + 2]
                if not 1 <= end - begin <= self.query_width:
                    raise ValueError(f"Hot Get supports 1..{self.query_width} decode queries per request")
                binding = self._hbm_binding(req_id)
                resident_row = binding is not None and binding[0]
                sparse = progress.computed_tokens >= TOPK
                if not reuse:
                    if resident_row:
                        entries[row_index] = -1
                    elif sparse:
                        entries[row_index] = pool_row
                if not fused and not reuse:
                    if not shared_pages:
                        tokens = np.arange(progress.computed_tokens, progress.write_end)
                        writes[begin:end] = pool_row * self.slot_capacity + self.tail_start + tokens % self.tail_tokens
                    bases[begin:end] = -1 if resident_row else pool_row * self.pool.max_tokens
                    if not resident_row and sparse:
                        budgets[row_index] = self.slot_capacity
                if not fused and (resident_row or sparse):
                    logical[row_index] = progress.write_end
                    if not resident_row:
                        lengths[row_index] = progress.write_end
                if resident_row:
                    # A resident row has neither an ABC ring nor a rolling
                    # DDR directory. Its HBM tags survive position correction.
                    pages_changed |= not reuse
                    descriptors[:, row_index, 1] = -1
                    continue
                replay_prefix = replay_pages.get(req_id) if replay_pages else None
                # Only short contexts seed/promote each physical layer.
                # Above TOPK the validated followers share their owner's maps
                # and ABC bounds. DDR publication still visits every layer.
                # A page-aligned last-token replay borrows ABC for one forward.
                # Retire its page on this request's next actual Decode step.
                rolling = sparse and req_id not in self.replay_pending
                layers = self.plan_layers if sparse else range(len(manager.groups))
                # Keep committed KV in the ring until the next writes touch its page.
                # The monotone lower bound also covers rejected MTP positions.
                oldest_page = (progress.write_end - self.tail_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
                oldest = oldest_page * BLOCK_SIZE
                for i in layers:
                    inputs = manager.groups[i]
                    item = inputs.rows[row_index]
                    source_state = item.state
                    maps = inputs.device
                    owns_map = i == self.plan_owners[i]
                    key = (req_id, i)
                    old = self.abc_begin.get(key)
                    tail_begin = (len(source_state.addresses) if replay_prefix is None else replay_prefix) * BLOCK_SIZE
                    if progress.write_end - tail_begin > self.tail_tokens:
                        raise RuntimeError(
                            "ABC tail exceeds configured capacity; "
                            f"request={req_id} layer={i} first_hot_round={old is None} "
                            f"computed={progress.computed_tokens} write_end={progress.write_end} "
                            f"scheduled={end - begin} committed_pages={len(source_state.addresses)} "
                            f"tail_begin={tail_begin} pending_tokens={progress.write_end - tail_begin} "
                            f"previous_snapshot={old}; Put must complete before tail reuse"
                        )
                    # The first decode starts at the real committed boundary.
                    # Earlier prompt pages were never populated in this ABC ring.
                    if rolling and old is not None:
                        tail_begin = max(old, oldest)
                    if old is None:
                        if owns_map:
                            maps.token_to_slot[pool_row].fill_(-1)
                            maps.slot_to_token[pool_row].fill_(-1)
                        # Short contexts cannot enter original fixed-2048 LIDU.
                        # Their committed prefix is copied once; SFA uses hot.
                        dense = min(tail_begin, progress.computed_tokens) if progress.computed_tokens < TOPK else 0
                        warm = self.prefill_hot_ranges.get(req_id)
                        if dense:
                            # A short prompt's warmed window starts at token zero.
                            copied = min(warm[1], dense) if warm is not None else 0
                            self._seed(i, pool_row, source_state, copied, dense, req_id=req_id)
                            if owns_map:
                                upload(("dense_t", i, pool_row), maps.token_to_slot[pool_row, :dense], np.arange(dense))
                                upload(("dense_s", i, pool_row), maps.slot_to_token[pool_row, :dense], np.arange(dense))
                        elif owns_map and warm is not None:
                            first, warm_end = warm
                            if self.layered_hot:
                                first = self._warm_start(self.plans[req_id], i)
                            warm_end = min(warm_end, tail_begin)
                            if warm_end > first:
                                hot_slots = np.arange(warm_end - first, dtype=np.int32)
                                upload(("warm_t", i, pool_row), maps.token_to_slot[pool_row, first:warm_end], hot_slots)
                                upload(
                                    ("warm_s", i, pool_row),
                                    maps.slot_to_token[pool_row, : len(hot_slots)],
                                    np.arange(first, warm_end, dtype=np.int32),
                                )
                        self._restore_first_decode_tail(i, req_id, source_state, tail_begin, progress.computed_tokens)
                    elif tail_begin > old:
                        if not sparse:
                            # Short contexts bypass LIDU: keep committed pages
                            # densely mapped when they leave the ABC ring.
                            self._promote_abc(i, pool_row, old, tail_begin, req_id=req_id)
                            dense_tokens = np.arange(old, tail_begin)
                            if owns_map:
                                upload(
                                    ("dense_t", i, pool_row),
                                    maps.token_to_slot[pool_row, old:tail_begin],
                                    dense_tokens,
                                )
                                upload(
                                    ("dense_s", i, pool_row),
                                    maps.slot_to_token[pool_row, old:tail_begin],
                                    dense_tokens,
                                )
                        elif owns_map:
                            self.page_clear_rows.add(key)
                    if owns_map:
                        descriptors[self.abc_rows[i], row_index] = (
                            self.map_groups[i],
                            pool_row,
                            tail_begin,
                            progress.write_end,
                        )
                    if owns_map and (inline_rows is None or row_index in inline_ordinals):
                        plan_row = self.plan_rows[i]
                        snapshot = getattr(item.lru, "hot_snapshot", None)
                        candidates, bitmap = snapshot if snapshot is not None else (None, None)
                        if candidates is None:
                            candidates = np.arange(TOPK, dtype=np.int32)
                            bitmap = np.zeros(NATIVE_BITMAP_WORDS, np.int32)
                            bitmap[: TOPK // 32] = -1
                        target_row = inline_ordinals.get(row_index, row_index)
                        candidate_values[plan_row, target_row] = candidates
                        if self.owner_bitmaps is None:
                            row_bitmap = bitmap_values[plan_row, target_row]
                        elif lru_upload is None:
                            width = self.owner_bitmaps.widths[plan_row]
                            start = self.owner_bitmaps.slices[plan_row].start * batch + target_row * width
                            row_bitmap = bitmap_values.reshape(-1)[start : start + width]
                        else:
                            row_bitmap = bitmap_values[0, target_row, self.owner_bitmaps.slices[plan_row]]
                        nwords = min(len(bitmap), len(row_bitmap))
                        row_bitmap[:nwords] = bitmap[:nwords]
                    if old != tail_begin:
                        self.abc_changed.add(req_id)
                        pages_changed = True
                        self.abc_begin[key] = tail_begin
            if self.replay_pending:
                self.replay_pending.difference_update(ids)
            if replay_pages:
                self.replay_pending.update(replay_pages)
            if inline_rows is None:
                with torch.profiler.record_function("kvaf: lru_inline_h2d"):
                    slots.copy_(candidates_host, non_blocking=self.pool.on_npu)
                    bitmaps.copy_(bitmap_host, non_blocking=self.pool.on_npu)
            else:
                order_host = staging("lru_row_order", lru_upload.row_order)
                seed = None
                if inline_rows:
                    indices = staging("lru_inline_rows", lru_upload.row_order[: len(inline_rows)])
                    indices.numpy()[:] = [requests[row][1] for row in inline_rows]
                    seed = inline_rows, indices, (candidates_host, bitmap_host)
                if not lru_upload.copy_to(
                    requests, slots, bitmaps, order_host, seed, defer_if_stale=getattr(self, "only_decode", False)
                ):
                    self.deferred_lru = (lru_upload, slots, bitmaps)
            abc.copy_(descriptors_host, non_blocking=self.pool.on_npu)
            from kvip.cache.abc import update_abc

            for rows, history in self.abc_runs:
                update_abc(
                    self.pool.storage["token_to_slot"],
                    self.pool.storage["slot_to_token"],
                    abc if rows is None else abc[rows],
                    len(ids),
                    history,
                    self.tail_tokens,
                )
            if not shared_pages:
                table_owners = tuple(self.owners[req] for req in ids)
            if self.uploaded_table_owners != table_owners:
                if shared_pages and self.decode_metadata is not None and self.decode_metadata.delta:
                    self._upload_changed_tables(
                        ring, self.resident_tables, ids, self.uploaded_table_owners, table_owners
                    )
                else:
                    resident = np.zeros(self.resident_tables.shape, dtype=np.int32)
                    for row, req_id in enumerate(ids):
                        table = self._hbm_table(req_id)
                        resident[row, : len(table)] = table
                    upload("tables_batch", self.resident_tables, resident)
                if self.layered_hot:
                    self._upload_owner_tables(ids, upload)
                if not shared_pages and not fused:
                    blocks = np.zeros(self.inputs["blocks"].shape, dtype=np.int32)
                    blocks[:, : len(ids), : resident.shape[1]] = resident[None, : len(ids)]
                    upload("blocks_batch", self.inputs["blocks"], blocks)
                self.uploaded_table_owners = table_owners
        if not reuse:
            # These fixed-address tables are read-only on device. Compare their
            # full CPU values, including padded rows and the short-context sentinel.
            layout = (ends.tobytes(), entries.tobytes()) if fused else None
            if not fused or layout != self.uploaded_query_layout:
                upload("query_ends", self.inputs["query_ends"], ends)
                if shared_pages or not fused:
                    upload("entries", self.inputs["entries"], entries)
                self.uploaded_query_layout = layout
            if not fused:
                # Tier capacities are fixed. Only the offload mask can change between calls.
                budget_key = budgets.tobytes()
                if self.uploaded_budgets != budget_key:
                    if self.layered_hot:
                        budgets = self.tier_capacities * (budgets != 0)
                    upload("budgets", self.inputs["budgets"], budgets)
                    self.uploaded_budgets = budget_key
        if not fused:
            upload("lengths", self.inputs["lengths"], lengths)
            upload("logical", self.inputs["logical"], logical)
            upload("miss_counts", self.inputs["miss_counts"], -1)
            if not reuse:
                if not shared_pages:
                    upload("writes", self.write_slots, writes)
                upload("bases", self.query_bases, bases)
            self.cursors.zero_()  # Start the LIDU extra-victim scan in history.
        if self.pool.on_npu:
            if self.done[ring] is None:
                self.done[ring] = torch.npu.Event()
            self.done[ring].record(torch.npu.current_stream(self.pool.device))
        self.turn += 1
        return pages_changed

    def _validate_shared_progress(self, manager):
        # Validate a complete shared group before changing its maps or
        # seeding any layer. DDR publication must advance all members.
        for owner, members in self.plan_members.items():
            for layer in members[1:]:
                for base_row, row in zip(manager.groups[owner].rows, manager.groups[layer].rows):
                    base, state = base_row.state, row.state
                    if (
                        len(base.addresses) != len(state.addresses)
                        or base.progress.computed_tokens != state.progress.computed_tokens
                        or base.progress.write_end != state.progress.write_end
                    ):
                        raise RuntimeError("Shared LIDU group has inconsistent request progress")

    def run(self, layer, topk, metadata, local_layer=0, *, prefetch=False):
        pending = self._join_prefetch()
        if metadata.num_prefills:
            return topk
        if pending is not None:
            target, mapped, batch, _ = pending
            if (
                target == layer
                and mapped.shape[0] == topk.shape[0]
                and mapped.numel() == topk.numel()
                and batch == metadata.cum_query_lens.shape[0]
            ):
                # An owner may return [T,K], while its follower reads the
                # model cache as [T,1,K]. They describe the same selection.
                return mapped.view(topk.shape)
        width = self.group_sizes[layer]
        if local_layer:
            # Preserve the SFA invalid-index sentinel after interleaving layers.
            return self.hbm.attention_indices(layer, self.mapped[layer], local_layer)
        selector = self.indexer_selectors.get(layer)
        if selector is not None:
            # Fetch has written the KV, but both slot outputs are request-local.
            # Only attention_slots includes the interleaved layer offset.
            mapped = selector.slots(topk.shape[0]).view_as(topk)
            self.mapped[layer] = mapped
            if selector.plan is not None:
                self.shared_plan = (layer, metadata.cum_query_lens.shape[0], mapped)
            return selector.attention_slots(topk.shape[0]).view_as(topk)
        batch = metadata.cum_query_lens.shape[0]
        owner = self.plan_owners[layer]
        runtime = self.writer.runtimes[self.writer.groups[layer].runtime_key]
        if prefetch and getattr(self.writer, "decode_prefetch_runtime", None) is not None:
            runtime = self.writer.decode_prefetch_runtime
        if owner != layer:
            plan = self.shared_plan
            if plan is None or plan[0] != owner or plan[1] != batch or plan[2].numel() != topk.numel():
                raise RuntimeError("Shared LIDU follower must consume its current owner's plan")
            owner_selector = self.indexer_selectors.get(owner)
            if owner_selector is not None:
                fetch = owner_selector.plan
                capacity = min(fetch.indices.numel(), topk.numel())
                destinations = fetch.destinations[:capacity]
                if lane := self.get_output_lanes[layer]:
                    # A leased Get caches bindings by tensor address. Reuse
                    # the stream-ordered scratch across layers and forwards.
                    torch.add(destinations, lane, out=self.get_output_indices[:capacity])
                    destinations = self.get_output_indices[:capacity]
                get_tokens(
                    runtime,
                    self.get_addresses[layer],
                    self.get_valid[layer],
                    fetch.indices[:capacity],
                    fetch.offsets[:capacity],
                    fetch.count,
                    destinations,
                    self.get_outputs[layer],
                    synchronize=False,
                )
                mapped = plan[2].view_as(topk)
                self.mapped[layer] = mapped
                return self.hbm.attention_indices(layer, mapped)
        else:
            # Always capture/execute this node for an owner, including zero
            # misses and warmup. Replay never runs Python cache-valid checks.
            super().run(layer, topk, metadata, plan_row=self.plan_rows[layer])
        descriptor_count = batch * self.descriptor_slots_per_request
        if self.writer.groups[layer].runtime_key != self.writer.groups[layer].geometry:
            # The compact miss list cannot exceed the supplied TopK entries.
            # Avoid splitting an oversized MTP reserve for a smaller query shape.
            descriptor_count = min(descriptor_count, topk.numel())
        if width != 1:
            # The unchanged LIDU emits offsets in 656-byte rows.
            self.offsets[: batch * self.descriptor_slots_per_request].mul_(width)
        output_indices = self.output_indices[:descriptor_count]
        stride = self.hbm.strides[layer]
        if stride > 1:
            if owner == layer or stride != self.hbm.strides[owner]:
                torch.mul(output_indices, stride, out=self.get_output_indices[:descriptor_count])
            output_indices = self.get_output_indices[:descriptor_count]
        if lane := self.get_output_lanes[layer]:
            output_indices = output_indices + lane
        get_tokens(
            runtime,
            self.get_addresses[layer],
            self.get_valid[layer],
            self.indices[:descriptor_count],
            self.offsets[:descriptor_count],
            self.inputs["miss_counts"][owner, batch : batch + 1],
            output_indices,
            self.get_outputs[layer],
            synchronize=False,
        )
        if owner != layer:
            mapped = plan[2].view(topk.shape)
            self.mapped[layer] = mapped
            return self.hbm.attention_indices(layer, mapped)
        # Keep original LI order. No external sorting/compaction.
        shape = topk.shape
        queries = shape[0]
        maps = self.pool.views[self.pool.names[self.map_groups[layer]]].token_to_slot
        bases = self.query_bases[:queries]
        resident_slots = self.destinations[layer, :queries]
        mixed_residency = bool(getattr(self, "resident_threshold", 0))
        if self.pool.on_npu and (maps.dtype == torch.int16 or mixed_residency):
            from .paged_writes import gather_forward_slots

            mapped = torch.empty(shape, device=topk.device, dtype=torch.int32)
            gather_forward_slots(topk, bases, maps, mapped, resident_slots=resident_slots)
        else:
            logical = topk.view(queries, 1, TOPK)
            width = maps.shape[-1]
            valid = (bases >= width) & (bases <= maps.numel() - width) & (logical >= 0) & (logical < width)
            indices = torch.where(valid, bases + logical, 0)
            mapped = torch.gather(maps.view(-1), 0, indices.reshape(-1)).view(shape).to(torch.int32)
            mapped.masked_fill_(~valid.view(shape), -1)
            mapped.masked_fill_((bases == 1).expand_as(logical).reshape(shape), 0)
            if mixed_residency:
                mapped = torch.where(bases.view_as(topk[..., :1]) < 0, resident_slots.view_as(topk), mapped)
        self.mapped[layer] = mapped
        self.shared_plan = (layer, batch, mapped)
        return self.hbm.attention_indices(layer, mapped)


class _OwnerOutput:
    """Expose dense graph outputs to KVIP under the original sparse group IDs."""

    def __init__(self, storage, plan_rows, width):
        self.plan_rows = plan_rows
        self.rows = storage.view(-1, *storage.shape[2:])[: len(plan_rows) * width].view(
            len(plan_rows), width, *storage.shape[2:]
        )

    def __getitem__(self, key):
        group, *columns = key
        return self.rows[(self.plan_rows[group], *columns)]


class KVCachePolicy(DecodeHotCache):
    archive_resident = True
    _put_phases = None

    @staticmethod
    def _staging_tokens(max_tokens, max_requests):
        return ((max_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE + max_requests) * BLOCK_SIZE

    def __init__(
        self,
        pool,
        max_tokens,
        max_model_len,
        native=None,
        group_sizes=None,
        hot_tokens=HISTORY,
        fused_history=0,
        tail_tokens=TAIL,
        put_interval_steps=1,
        hbm_groups=None,
        resident_threshold=0,
        spec_tokens=0,
        defer_target_pool=False,
        query_width=MAX_QUERIES,
        descriptor_slots=TOPK * MAX_QUERIES,
    ):
        super().__init__(
            pool,
            native,
            staging_tokens=self._staging_tokens(max_tokens, pool.max_requests),
            group_sizes=group_sizes,
            hot_tokens=hot_tokens,
            tail_tokens=tail_tokens,
            hbm_groups=hbm_groups,
            defer_target_pool=defer_target_pool,
            query_width=query_width,
            descriptor_slots=descriptor_slots,
        )
        self.put_interval_steps = put_interval_steps
        self.put_step = 0
        self.put_targets_ready = None
        self.resident_threshold = resident_threshold
        self.hbm_bindings = {}
        self.resident_ready = set()
        if resident_threshold:
            pages = max(
                (self.max_history + tail_tokens) // BLOCK_SIZE,
                (resident_threshold + spec_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE,
            )
            self.resident_tables = torch.zeros((pool.max_requests, pages), dtype=torch.int32, device=pool.device)
        if self.layered_hot:
            if not resident_threshold:
                raise ValueError("Per-owner KVAF hot slots require shared Target pages")
            self._init_owner_tables()
        from kvip.cache.page_updates import PageUpdates

        self.page_updates = PageUpdates(
            torch,
            self.addresses,
            self.valid,
            self.pool.storage["token_to_slot"],
            block_size=BLOCK_SIZE,
        )

        self.stage_start = self._target_pool_tokens
        self.decode_writes = self.write_slots
        # Reserve one retiring page per active request and physical layer.
        # Larger first-admission and prefill deltas use the normal PageUpdates buffer.
        write_count = max(max_tokens, self.max_queries)
        update_words = pool.max_requests * len(self.group_sizes) * self.page_updates.device.shape[1]
        self.write_packet = torch.full((write_count + update_words,), -1, dtype=torch.int64, device=pool.device)
        packet_slots = self.write_packet[:write_count]
        if resident_threshold and self.decode_metadata is not None:
            # Keep row/residency tags in the DMA packet across Decode steps.
            # Paged writes do not need fixed-slot bases, so use that storage
            # budget for the graph-visible, position-dependent result.
            self.decode_write_bases = packet_slots
            self.all_writes = torch.full_like(packet_slots, -1)
        else:
            self.all_writes = packet_slots
            self.decode_write_bases = torch.empty_like(packet_slots)
        self.write_slots = self.all_writes  # The same address is captured and updated at runtime.
        self.write_hosts = [torch.empty_like(self.write_packet, device="cpu", pin_memory=pool.on_npu) for _ in range(2)]
        length = (max_model_len + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
        self.context = torch.empty(
            (length // BLOCK_SIZE, BLOCK_SIZE, 1, TOKEN_BYTES), dtype=torch.int8, device=pool.device
        )
        tokens = torch.arange(length, dtype=torch.int32, device=pool.device)
        self.context_indices = tokens // BLOCK_SIZE
        self.context_offsets = tokens % BLOCK_SIZE * TOKEN_BYTES
        self.context_destinations = tokens
        self.context_count = torch.zeros(1, dtype=torch.int32, device=pool.device)
        self.context_table = torch.arange(length // BLOCK_SIZE, dtype=torch.int32, device=pool.device).view(1, -1)
        self.group_context = None
        self.group_writes = {}
        self.group_write_hosts = {}
        self.group_tables = {}
        self.write_factors = {}
        self.local_offsets = {}
        self.table_ids = None
        for width in set(self.hbm.widths):
            if width == 1:
                continue
            self.group_writes[width] = torch.full(
                (width, self.all_writes.numel()), -1, dtype=torch.int64, device=pool.device
            )
            self.group_write_hosts[width] = [
                torch.empty_like(self.group_writes[width], device="cpu", pin_memory=pool.on_npu) for _ in range(2)
            ]
            self.group_tables[width] = torch.zeros(
                (pool.max_requests, self.resident_tables.shape[1] * width), dtype=torch.int32, device=pool.device
            )
            self.write_factors[width] = torch.full((width, 1), width, dtype=torch.int64, device=pool.device)
            self.local_offsets[width] = torch.arange(width, dtype=torch.int64, device=pool.device)[:, None]
        if max(self.group_sizes) > 1:
            width = max(self.group_sizes)
            # KVAF's scheduler admits one prompt computation per step. Keep
            # its four-layer history until the group's last layer consumes it;
            # subsequent steps reuse this address on the ordered compute stream.
            self.group_context = torch.empty((1, length, width, TOKEN_BYTES), dtype=torch.int8, device=pool.device)
        self.context_offsets_by_width = {w: self.context_offsets * w for w in set(self.group_sizes)}
        self.plans = {}
        self.decode_frames = ()
        self.only_decode = True
        self.indexer_selectors = {}
        self.fused_selectors_by_batch = {}
        self.fused_feedback_by_batch = {}
        self.fused_layout = None
        self.fused_history = fused_history
        self.fused_index_caches = ()
        self.fused_workspace = None
        self.gather_workspace = None
        self.fused_setup = None
        self.fused_outputs = None
        self.sparse_replay_pages = None
        self.replay_rows = None
        self.fused_misses = None
        self.fused_errors = None
        self.fused_candidate_bitmap = None
        if fused_history:
            # Stable TND outputs survive subsequent shared-layer consumers and
            # are budgeted before HBM profiling, not allocated during capture.
            self.fused_outputs = torch.zeros(
                (len(self.group_sizes), 2, (pool.max_requests - 1) * MAX_QUERIES, 1, TOPK),
                dtype=torch.int32,
                device=pool.device,
            )
            self.fused_errors = torch.zeros(
                (len(self.group_sizes), pool.max_requests - 1),
                dtype=torch.int32,
                device=pool.device,
            )

    def _init_owner_tables(self):
        # Keep graph rows, map IDs and feedback in model order. Only ABC
        # descriptors are grouped by size to reuse KVIP's scalar-history op.
        owners = tuple(dict.fromkeys(self.hbm.owners))
        tiers = sorted(set(self.owner_hot))
        self.abc_rows = {}
        self.abc_runs = []
        for size in tiers:
            first = len(self.abc_rows)
            for owner in owners:
                if self.history_for(owner) == size:
                    self.abc_rows[owner] = len(self.abc_rows)
            self.abc_runs.append((slice(first, len(self.abc_rows)), size))
        self.tier_capacities = np.asarray(tiers, np.int32)[:, None] + self.tail_tokens
        self.inputs["budgets"] = self.resident_tables.new_zeros((len(tiers), self.pool.max_requests))
        self.layer_budgets = tuple(self.inputs["budgets"][tiers.index(size)] for size in self.hbm.history_by_layer)
        # One compact upload on admission/reorder, none on stable decode.
        # Keep the original shared table for current writes and resident rows.
        self.owner_tables = {}
        words = 0
        for owner in owners:
            if self.history_for(owner) != self.history_capacity:
                width = self.hbm.widths[owner]
                self.owner_tables[owner] = words
                words += 1 + (width if width > 1 else 0)
        self.table_storage = self.resident_tables.new_zeros((words, *self.resident_tables.shape))

    def _pages_for(self, layer, *, attention=False):
        owner = self.hbm.owners[layer]
        width = self.hbm.widths[layer] if attention else 1
        if self.layered_hot and owner in self.owner_tables:
            offset = self.owner_tables[owner]
            if width > 1:
                return self.table_storage[offset + 1 : offset + 1 + width].view(self.pool.max_requests, -1)
            return self.table_storage[offset]
        return self.group_tables[width] if width > 1 else self.resident_tables

    def _upload_owner_tables(self, ids, upload):
        if not self.owner_tables:
            return
        tables = np.zeros(self.table_storage.shape, np.int32)
        for owner, offset in self.owner_tables.items():
            width = self.hbm.widths[owner]
            for row, req_id in enumerate(ids):
                pages = self._hbm_table(req_id, owner)
                tables[offset, row, : len(pages)] = pages
            if width > 1:
                expanded = tables[offset + 1 : offset + 1 + width].reshape(self.pool.max_requests, -1, width)
                expanded[:] = tables[offset, :, :, None] * width + np.arange(width, dtype=np.int32)
        upload("owner_tables", self.table_storage, tables)

    def allocate_target_pool(self, usable_pages):
        """Finalize backing storage before cache views and stream leases are bound."""
        if self.writer is not None or self.stage_start != BLOCK_SIZE:
            raise RuntimeError("KVAF Target pool has already been finalized")
        self.stage_start = (usable_pages + 1) * BLOCK_SIZE
        self.hot = ()
        self.hbm = None
        self.hbm = HBMLayout(
            self.group_sizes,
            self._hbm_groups,
            self.stage_start + self._prefill_staging_tokens,
            self._put_capacity,
            self.pool.device,
            self.owner_hot,
        )
        self.hot = self.hbm.buffers

    def _publish_page_updates(self, ring):
        rows = []
        counts = []
        for plan in self.plans.values():
            if plan.decode and not plan.resident and plan.request not in self.abc_changed:
                continue
            for group, state in enumerate(self.writer.requests[plan.request]):
                key = (plan.request, group)
                previous = self.published_pages.get(key)
                # Host publication and Put backpressure still use state.addresses.
                # Publish to Get only as pages retire, clearing the owner's stale
                # T2S entries in the same transfer. Followers share its boundary.
                if plan.decode and not plan.resident:
                    count = self.abc_begin[plan.request, self.plan_owners[group]] // BLOCK_SIZE
                else:
                    count = len(state.addresses)
                if previous == count:
                    continue
                first = 0 if previous is None else previous
                if first < count:
                    base = (plan.owner * len(self.group_sizes) + group) * self.qcap
                    map_base = (self.map_groups[group] * self.pool.max_requests + plan.owner) * self.pool.max_tokens
                    clear_retired = key in self.page_clear_rows
                    for page in range(first, count):
                        clear = map_base + page * BLOCK_SIZE if clear_retired else -1
                        rows.append((base + page, state.addresses[page], clear))
                counts.append((key, count))
        self._upload_writes(ring, rows)
        for key, count in counts:
            self.published_pages[key] = count

    def _upload_writes(self, ring, rows):
        # ABC retirements can be staggered across requests. Append their
        # page records to the existing write-slot H2D, without another DMA.
        host = self.write_hosts[ring]
        updates = self.page_updates
        start = self.all_writes.numel()
        stop = start + len(rows) * updates.device.shape[1]
        if not self.page_clear_rows or not rows or not updates.on_npu or stop > host.numel():
            self.write_packet[:start].copy_(host[:start], non_blocking=self.pool.on_npu)
            if rows:
                updates.submit(rows, ring)
            return

        from kvip.cache._page_updates_kernel import publish_pages_kernel

        host[start:stop].view(len(rows), -1).numpy()[:] = rows
        self.write_packet[:stop].copy_(host[:stop], non_blocking=True)
        # Same KVIP kernel and format as PageUpdates.submit. Both backends
        # use the shared page table, without a separate dense address table.
        publish_pages_kernel[(len(rows),)](
            self.write_packet[start:stop],
            updates.addresses,
            updates.valid,
            updates.token_to_slot,
            updates.fused_table,
            GROUPS=self.addresses.shape[1],
            PAGES=self.qcap,
            BLOCK=BLOCK_SIZE,
            FUSED=False,
            HISTORY=0,
        )

    @property
    def nbytes(self):
        # context/group_context are counted by NativeCacheAdapter; dictionaries are not.
        tensors = [
            t
            for d in (
                self.group_writes,
                self.group_tables,
                self.context_offsets_by_width,
                self.write_factors,
                self.local_offsets,
            )
            for t in d.values()
        ]
        return (
            super().nbytes
            + sum(t.numel() * t.element_size() for t in tensors)
            + self.decode_write_bases.numel() * self.decode_write_bases.element_size()
            # One equal-sized slot buffer aliases the head of write_packet.
            - self.all_writes.numel() * self.all_writes.element_size()
            + self.page_updates.nbytes
            + (0 if self.fused_workspace is None else self.fused_workspace.nbytes)
        )

    def initialize_fused_workspace(self, config, device_id, soc, index_heads=64):
        """Allocate shared LI work memory before the runner profiles HBM."""
        from kvip.adapters.vllm.lifetch_v2 import V2Workspace
        from kvip.runtime.build import kvaf_build_paths
        from kvip.runtime.device import query_device_resources

        if not self.fused_history or self.fused_workspace is not None:
            raise RuntimeError("Fused Index storage must be initialized exactly once")
        cann, headers = kvaf_build_paths(config.build_dir)
        resources = query_device_resources(cann, device_id)
        # DDR is not connected yet. Let KVIP reserve its device-limited Fetch
        # capacity for HBM profiling, then apply the Direct Get budget at bind.
        self.fused_setup = SimpleNamespace(
            cann=cann,
            headers=headers,
            soc=soc,
            aics=resources["effective_aic"],
            batch=self.pool.max_requests - 1,
            workers=resources["aiv"],
        )
        binding = copy(self)
        binding.history_capacity = self.max_history
        self.fused_workspace = V2Workspace(torch, binding, self.fused_setup, index_heads)

        if getattr(config, "enable_miss_stats", False):
            # Budget the maximum owner count before HBM profiling. Only the
            # compact prefix bound to actual index owners is copied back.
            counts = self.fused_workspace.misses
            self.fused_misses = counts.new_zeros((len(self.group_sizes), *counts.shape))

    def _bind_fused_misses(self, selectors):
        # KVIP normally reuses one missCounts output across all indexers.
        # Locate its pointer once at startup, before graph capture. Each
        # graph size then binds the same persistent per-owner output rows.
        setup = self.fused_setup
        if not hasattr(setup, "miss_binding"):
            shared = self.fused_workspace.misses
            words = selectors[self.plan_layers[0]].bindings.cpu().tolist()
            if (
                shared.dtype != torch.int32
                or shared.shape != (setup.batch, _V2_MISS_ROW_WORDS)
                or not shared.is_contiguous()
                or words.count(shared.data_ptr()) != 1
            ):
                raise RuntimeError("Cannot identify the LIFetchV2 missCounts binding for enable_miss_stats")
            setup.miss_binding = words.index(shared.data_ptr())
            logger.info("KVAF LIFetchV2 enable_miss_stats=True owners=%d", len(self.plan_layers))
        pointers = torch.tensor(
            [self.fused_misses[row].data_ptr() for row in range(len(self.plan_layers))],
            dtype=torch.int64,
            device=self.pool.device,
        )
        for row, layer in enumerate(self.plan_layers):
            bindings = selectors[layer].bindings
            bindings[setup.miss_binding : setup.miss_binding + 1].copy_(pointers[row : row + 1])

    def _bind_fetch_workers(self, backends=("aiv_direct",)):
        from kvip.adapters.vllm.lifetch_v2 import GATHER_FETCH_AIVS, FetchWorkspace

        workspace = self.fused_workspace
        if "aiv_direct" in backends:
            keys = {self.writer.groups[owner].runtime_key for owner in self.plan_layers}
            readers = getattr(self.writer, "direct_get_runtimes", None)
            direct = (readers[key] if readers else self._prefill_runtime(key) for key in keys)
            workers = min(runtime.get_execution_resources(runtime.execution).cores for runtime in direct)
            if workers < 1:
                raise RuntimeError("KVAF Direct Get returned no workers for LIFetchV2")
            self.fused_setup.workers = workers
            if workers < workspace.fetch.cores:
                workspace.fetch = FetchWorkspace(torch, self.fused_setup.batch, workers, workspace.device)

        if "aiv_gather" in backends:
            # Graphs replay serially. Share Score, Post and Fetch storage, but
            # keep the lane stride, launch entry and output leases per backend.
            gather = copy(workspace)
            if workspace.fetch.cores < GATHER_FETCH_AIVS:
                gather.fetch = FetchWorkspace(torch, self.fused_setup.batch, GATHER_FETCH_AIVS, workspace.device)
            else:
                gather.fetch = copy(workspace.fetch)
                gather.fetch.cores = GATHER_FETCH_AIVS
                gather.fetch.lane_stride = self.fused_setup.batch * MAX_QUERIES * TOPK // GATHER_FETCH_AIVS
            gather.fetch_bindings = {}
            gather.fetch_leases = {}
            self.gather_workspace = gather
            if "aiv_direct" not in backends:
                self.fused_workspace = gather

    def _init_fused_bitmap(self):
        widths = tuple(self.history_for(i) // 32 for i in self.plan_layers)
        batch = self.pool.max_requests
        if self.layered_hot:
            self.fused_candidate_bitmap = self.spare_bitmap.new_zeros((1, batch, sum(widths)))
            self.owner_bitmaps = OwnerBitmaps(self.fused_candidate_bitmap, widths)
        else:
            self.fused_candidate_bitmap = self.spare_bitmap.new_zeros((len(widths), batch, widths[0]))

    def bind_fused_selectors(self, config, batch):
        from kvip.adapters.vllm.lifetch_v2 import bind_v2_selectors

        from .packed_runtime import bind_v2_runtime

        # KVIP records raw output addresses once per graph. Reuse the same
        # backing tensors across batch sizes, with no follower or capacity gaps.
        routes = getattr(self.writer, "fetch_backends", {})
        default = routes[max(routes)] if routes else getattr(config, "main_transport", None) or "aiv_direct"
        if not self.fused_feedback_by_batch:
            self._bind_fetch_workers(set(routes.values()) or {default})
            allocate_receipts(self)
        binding = copy(self)
        gather = routes.get(batch, default) == "aiv_gather"
        if gather:
            binding.fused_workspace = self.gather_workspace
        options = dict(bind_runtime=bind_v2_runtime, fetch_backend="aiv_gather" if gather else "direct")
        binding.destinations = _OwnerOutput(self.destinations, self.plan_rows, batch * MAX_QUERIES)
        binding.fused_errors = _OwnerOutput(self.fused_errors, self.plan_rows, batch)
        if self.layered_hot:
            binding.abc_descriptors = _OwnerOutput(
                self.abc_descriptors,
                {row: self.abc_rows[i] for i, row in self.plan_rows.items()},
                self.pool.max_requests,
            )
            binding.fused_candidate_bitmap = self.owner_bitmaps
        selectors = bind_v2_selectors(torch, binding, config, batch, **options)
        # The first bind registers all output ranges and queues once. Reuse
        # that workspace and the same graph inputs for owner-specific views.
        if self.layered_hot:
            for owner in self.owner_tables:
                binding.plan_layers = (owner,)
                binding.history_capacity = self.history_for(owner)
                binding.slot_capacity = binding.history_capacity + self.tail_tokens
                binding.resident_tables = self._pages_for(owner)
                selectors.update(bind_v2_selectors(torch, binding, config, batch, **options))
        self.fused_feedback_by_batch[batch] = (binding.destinations.rows, binding.fused_errors.rows)
        if self.fused_misses is not None:
            self._bind_fused_misses(selectors)
        if self.traffic_trace is not None:
            self.traffic_trace.bind(selectors)
        return selectors

    def bind_fused_decode(self, config):
        batch = self.fused_setup.batch
        self.indexer_selectors = self.bind_fused_selectors(config, batch)
        self.fused_selectors_by_batch[batch] = self.indexer_selectors

    @torch.inference_mode()
    def select_fused_batch(self, config, batch, *, dummy=False):
        if not self.indexer_selectors:
            return
        if not 1 <= batch <= self.fused_setup.batch:
            raise ValueError(f"LIFetch graph batch {batch} exceeds service capacity {self.fused_setup.batch}")
        if batch not in self.fused_selectors_by_batch:
            self.fused_selectors_by_batch[batch] = self.bind_fused_selectors(config, batch)
        self.indexer_selectors = self.fused_selectors_by_batch[batch]
        # V2 preparation only touches inputs. Protect the shared graph outputs
        # here so the previous D2H is not a dependency of prepare_inputs_event.
        # Dummy replays write those same outputs without running prepare().
        self.writer.feedback.wait_for_feedback_read()
        if dummy:
            self.fused_layout = None
            for index, selector in enumerate(self.indexer_selectors.values()):
                selector.prepare((), prepare_inputs=index == 0)
            selector.inputs.query_ends.zero_()

    def prepare_indexer_metadata(self, layer, local_layer, metadata):
        # Indexer metadata can be reused across layers/steps. Always overwrite
        # the selector, including native/prefill steps, rather than leaving a
        # stale callback from a previous group attached to the shared object.
        metadata.topk_selector = self.indexer_selectors.get(layer) if local_layer == 0 else None

    def write_slots_for(self, layer, local_layer):
        width = self.hbm.widths[layer]
        return self.all_writes if width == 1 else self.group_writes[width][self.hbm.offsets[layer] + local_layer]

    def _copy_slots(self, source, destination, count):
        self.hbm.copy_slots(source, destination, count)

    def bind(self, manager):
        staging_end = self.stage_start + self._prefill_staging_tokens
        for layer, rows in enumerate(self.hbm.layer_rows):
            # A read view may cover an adjacent owner for borrowed hot pages.
            # Staging always belongs to the underlying allocation of this layer.
            width = self.hbm.widths[layer]
            actual = self.hbm.buffers[layer].shape[0] * BLOCK_SIZE // width
            read_rows = self.hbm.read_buffers[layer].shape[0] * BLOCK_SIZE // width
            if actual != staging_end or rows.shape[0] != read_rows:
                raise RuntimeError(
                    f"KVAF prefill staging layout mismatch: device={self.pool.device} layer={layer} "
                    f"expected_rows={staging_end} actual_rows={actual} "
                    f"expected_view={read_rows} actual_view={rows.shape[0]}"
                )
        super().bind(manager)
        self.writer.policy = self
        self._warm_prefill_gets()
        logger.info(
            "KVAF grouped Get: groups=%s widths=%s; one LIDU/Get per group; "
            "max_prefill_requests=1; prefill history workspace=%.2f MiB",
            len(self.group_sizes),
            self.group_sizes,
            (self.context.numel() + (0 if self.group_context is None else self.group_context.numel())) / (1 << 20),
        )
        if self.pool.on_npu:
            self.writer.start_decode_put(self.pool.device)
        logger.info(
            "KVAF decode Put schedule: interval_steps=%s ABC_tokens=%s background=%s",
            self.put_interval_steps,
            self.tail_tokens,
            self.writer.put_executor is not None,
        )
        logger.info(
            "KVAF Target HBM: original full-length pages removed; transient prefill tokens=%s; "
            "shared history tokens=%s; hot slots=%s per request/layer",
            self.hot[0].shape[0] * BLOCK_SIZE // self.hbm.widths[0] - self.stage_start,
            self.context.shape[0] * BLOCK_SIZE,
            self.slot_capacity,
        )

    def _prefill_runtime(self, key):
        return getattr(self.writer, "prefill_runtimes", self.writer.runtimes)[key]

    def _prefill_get(self, layer, tokens, *args, synchronize):
        group = self.writer.groups[layer]
        runtime = self._prefill_runtime(group.runtime_key)
        trace = self.traffic_trace
        if trace is not None:
            start = time_ns()
        get_tokens(runtime, *args, synchronize=synchronize)
        if trace is not None:
            trace.eager(layer, start, tokens * group.geometry[0], write=False)

    def _warm_prefill_gets(self):
        # A packed follower can use a different Get execution even when its
        # payload width matches a regular single-layer read. Warm each route
        # before Decode graph leases pin its native workspace.
        warmed = set()
        for layer, width in zip(self.writer.groups, self.group_sizes):
            key = layer.runtime_key
            if key in warmed:
                continue
            context = self.context if width == 1 else self.group_context[0]
            get_tokens(
                self._prefill_runtime(key),
                self.addresses.view(-1),
                self.valid.view(-1),
                self.context_indices,
                self.context_offsets_by_width[width],
                self.context_count,
                self.context_destinations,
                context.view(torch.uint8).view(-1, width * TOKEN_BYTES),
                synchronize=True,
            )
            warmed.add(key)

    def prefill_end(self, req_id):
        return self.requests[req_id].num_prompt_tokens

    def _prepare_mixed_attention(self, frame):
        self.mixed_sfa = []
        for index, plan in enumerate(self.plans.values()):
            plan.query_end = torch.tensor([plan.stop - plan.begin], dtype=torch.int32, device=self.pool.device)
            plan.key_end = torch.tensor([plan.end], dtype=torch.int32, device=self.pool.device)
            if hasattr(plan, "resident_pages") and 1 in self.hbm.widths:
                pages = plan.resident_pages[: (plan.end + BLOCK_SIZE - 1) // BLOCK_SIZE]
                plan.prefill_table = torch.from_numpy(pages.reshape(1, -1)).to(self.pool.device)
            self.mixed_sfa.append((index, index + 1, plan))

    def prepare(self, manager, *, decode, padded_requests, replay_pages=None, resident_replays=None):
        self._join_prefetch()
        # Phase is request-local. Never stall/reject a normal mixed batch.
        self.writer.poll_put()
        self.page_clear_rows.clear()
        self.abc_changed.clear()
        self.sparse_replay_pages = replay_pages
        # Both kinds of replay share the verifier layout and MTP masks.
        # Only offloaded rows participate in DDR publication and ABC rollover.
        self.replay_rows = resident_replays.union(replay_pages or ()) if resident_replays else replay_pages
        frame = manager.groups[0]
        reuse = self.decode_metadata is not None and self.decode_metadata.reuse
        if not reuse:
            self.plans = {}
        selected = []
        stage = self.stage_start
        for index, req_id in enumerate(frame.request_ids):
            state = frame.rows[index].state
            start, end = frame.query_offsets[index : index + 2]
            progress = state.progress
            prompt_end = self.prefill_end(req_id)
            is_decode = progress.computed_tokens >= prompt_end or (
                self.replay_rows is not None and req_id in self.replay_rows
            )
            if req_id not in self.owners:
                self.owners[req_id] = self.free.pop()
                owner = self.owners[req_id]
                self.addresses[owner].zero_()
                self.valid[owner].zero_()
            owner = self.owners[req_id]
            if reuse:
                # The selector holds these worker-local plan objects. Row
                # membership and query offsets were checked by begin().
                plan = self.plans[req_id]
                plan.start, plan.end = progress.computed_tokens, progress.write_end
                plan.prompt_end = prompt_end
            else:
                plan = SimpleNamespace(
                    request=req_id,
                    owner=owner,
                    start=progress.computed_tokens,
                    end=progress.write_end,
                    begin=int(start),
                    stop=int(end),
                    decode=is_decode,
                    prompt_end=prompt_end,
                    stage=stage,
                )
                self.plans[req_id] = plan
            binding = self._hbm_binding(req_id)
            resident_row = binding is not None and binding[0]
            plan.resident = resident_row
            if self.resident_threshold and binding is None:
                raise RuntimeError(f"KVAF request {req_id!r} has no HBM page reservation")
            if resident_row and req_id not in self.resident_ready:
                for layer, inputs in enumerate(manager.groups):
                    source = inputs.rows[index].state
                    count = min(len(source.addresses) * BLOCK_SIZE, progress.computed_tokens)
                    self._seed(layer, owner, source, 0, count, req_id=req_id)
                self.resident_ready.add(req_id)
            if (
                (binding is not None or self.warm_fixed_slots)
                and not resident_row
                and (req_id, 0) not in self.abc_begin
            ):
                if req_id not in self.prefill_hot_ranges:
                    self._init_prefill_hot_pages(plan, manager.groups, index)
                if is_decode:
                    self._init_hot_lru(plan, manager.groups, index)
            if resident_row and is_decode:
                selected.append(index)
                continue
            if is_decode:
                # The high-water end also covers asynchronous MTP correction:
                # positions may move backwards, but never beyond this scheduled end.
                committed = min(len(states.addresses) for states in self.writer.requests[req_id]) * BLOCK_SIZE
                if progress.write_end - committed > self.tail_tokens:
                    self.writer.poll_put(wait=True)
                    committed = min(len(s.addresses) for s in self.writer.requests[req_id]) * BLOCK_SIZE
                if (
                    progress.write_end - committed > self.tail_tokens
                    and progress.computed_tokens - committed <= self.tail_tokens
                ):
                    logger.warning(
                        "KVAF ABC backpressure: request=%s committed=%s computed=%s; "
                        "publishing stable tail before the next forward",
                        req_id,
                        committed,
                        progress.computed_tokens,
                    )
                    # Use only lengths confirmed after prior MTP corrections;
                    # prepare-time computed_tokens may still be optimistic.
                    targets = {req: tokens for req, tokens in self.put_targets.items() if req in frame.request_ids}
                    self.writer.publish_batch(self, targets, "decode")
                selected.append(index)
            elif resident_row:
                plan.resident_pages = self._hbm_table(req_id)
            else:
                query_tokens = plan.stop - plan.begin
                context_rows = self.context.shape[0] * BLOCK_SIZE
                if plan.end - plan.start != query_tokens or not 0 <= plan.start < plan.end <= context_rows:
                    raise RuntimeError(
                        f"KVAF invalid prefill KV range: request={req_id!r} device={self.pool.device} "
                        f"start={plan.start} end={plan.end} query_tokens={query_tokens} context_rows={context_rows}"
                    )
                prefix = plan.start % BLOCK_SIZE
                stage += (prefix + query_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
                staging_end = self.stage_start + self._prefill_staging_tokens
                if stage > staging_end:
                    raise RuntimeError(
                        f"KVAF prefill staging capacity exceeded: request={req_id!r} device={self.pool.device} "
                        f"range=[{plan.stage},{stage}) staging_end={staging_end} "
                        f"prefix_tokens={prefix} query_tokens={query_tokens}"
                    )
        self.only_decode = len(selected) == len(frame.request_ids)
        if self.only_decode:
            # No compaction needed. submit_feedback snapshots rows before reuse.
            ids = frame.request_ids
            self.decode_frames = manager.groups
        else:
            ids = tuple(frame.request_ids[i] for i in selected)
            offsets = np.zeros(len(ids) + 1, np.int32)
            np.cumsum([frame.query_offsets[i + 1] - frame.query_offsets[i] for i in selected], out=offsets[1:])
            self.decode_frames = tuple(
                replace(f, request_ids=ids, rows=tuple(f.rows[i] for i in selected), query_offsets=offsets)
                for f in manager.groups
            )
            self._prepare_mixed_attention(frame)
        self.write_slots = self.decode_writes
        pages_changed = super().prepare(
            SimpleNamespace(groups=self.decode_frames, lru_upload=manager.lru_upload),
            decode=bool(ids),
            padded_requests=padded_requests if self.only_decode else len(ids),
            replay_pages=replay_pages,
        )
        ring = (self.turn - 1) % 2
        if not reuse or pages_changed:
            self._stage_write_slots(ring, ids, pages_changed)
        self.write_slots = self.all_writes
        if self.pool.on_npu:
            self.done[ring].record(torch.npu.current_stream(self.pool.device))

    def _upload_changed_tables(self, ring, tables, ids, previous, current, width=1):
        # Both ends are dense graph rows. Include holes between dirty rows
        # in one contiguous DMA, and clear the retired suffix on shrink.
        first, stop = 0, tables.shape[0]
        if previous is not None:
            common = min(len(previous), len(current))
            while first < common and previous[first] == current[first]:
                first += 1
            stop = max(len(previous), len(current))
            if len(previous) == len(current):
                while stop > first and previous[stop - 1] == current[stop - 1]:
                    stop -= 1
        if first == stop:
            return
        key = ("page_table_delta", width)
        host = self.transfer_host[ring]
        source = host.get(key)
        if source is None:
            source = host[key] = torch.empty_like(tables, device="cpu", pin_memory=self.pool.on_npu)
        array = source.numpy()
        array[first:stop].fill(0)
        lanes = np.arange(width, dtype=np.int32) if width > 1 else None
        for row in range(first, min(stop, len(ids))):
            pages = self._hbm_table(ids[row])
            if width > 1:
                pages = (pages[:, None] * width + lanes).reshape(-1)
            array[row, : len(pages)] = pages
        tables[first:stop].copy_(source[first:stop], non_blocking=self.pool.on_npu)

    def _stage_write_slots(self, ring, ids, pages_changed):
        if (
            self.resident_threshold
            and self.decode_metadata is not None
            and self.decode_metadata.incremental
            and self.decode_metadata.stage_tags(self, ring, pages_changed)
        ):
            # A row's tags encode its ordinal and residency only. A different
            # request may still need fresh physical page tables for that row.
            self._stage_group_tables(ring, ids, None)
            return
        host = self.write_hosts[ring][: self.all_writes.numel()]
        host.fill_(-1)
        values = host.numpy()
        decode_row = 0
        for plan in self.plans.values():
            if plan.decode and self.resident_threshold:
                values[plan.begin : plan.stop] = -2 - 2 * decode_row - int(self.hbm_bindings[plan.request][0])
                decode_row += 1
            elif plan.decode:
                values[plan.begin : plan.stop] = (
                    plan.owner * self.slot_capacity
                    + self.tail_start
                    + np.arange(plan.start, plan.end) % self.tail_tokens
                )
            elif hasattr(plan, "resident_pages"):
                positions = np.arange(plan.start, plan.end)
                values[plan.begin : plan.stop] = (
                    plan.resident_pages[positions // BLOCK_SIZE] * BLOCK_SIZE + positions % BLOCK_SIZE
                )
            else:
                # The batch's staging ranges are now validated. Carry only the unfinished page.
                prefix = plan.start % BLOCK_SIZE
                if prefix:
                    position = plan.start - prefix
                    source = self._hbm_slot(plan.request, self.tail_start + position % self.tail_tokens)
                    self._copy_slots(source, plan.stage, prefix)
                values[plan.begin : plan.stop] = plan.stage + prefix + np.arange(plan.stop - plan.begin)
        if pages_changed or not self.only_decode:
            self._publish_page_updates(ring)
        else:
            self.write_packet[: host.numel()].copy_(host, non_blocking=self.pool.on_npu)
        self._stage_group_tables(ring, ids, values)

    def _stage_group_tables(self, ring, ids, values):
        if self.resident_threshold and self.decode_metadata is not None and ids:
            table_ids = self.uploaded_table_owners
        else:
            table_ids = tuple((req, self.owners[req]) for req in ids)
        for width, target in self.group_writes.items():
            if not self.resident_threshold:
                source = self.group_write_hosts[width][ring]
                array = source.numpy()
                array.fill(-1)
                active = values >= 0
                array[:, active] = values[active][None, :] * width + np.arange(width)[:, None]
                target.copy_(source, non_blocking=self.pool.on_npu)
            if ids and self.table_ids != table_ids:
                tables = self.group_tables[width]
                if self.resident_threshold and self.decode_metadata is not None and self.decode_metadata.delta:
                    self._upload_changed_tables(ring, tables, ids, self.table_ids, table_ids, width)
                    continue
                source = self.transfer_host[ring].get(("group_tables", width))
                if source is None:
                    source = self.transfer_host[ring][("group_tables", width)] = torch.empty_like(
                        tables, device="cpu", pin_memory=self.pool.on_npu
                    )
                array = source.numpy()
                array.fill(0)
                for row, req in enumerate(ids):
                    physical = (self._hbm_table(req)[:, None] * width + np.arange(width)[None, :]).reshape(-1)
                    array[row, : len(physical)] = physical
                tables.copy_(source, non_blocking=self.pool.on_npu)
        # A prefill-only step does not touch group_tables. Preserve the last
        # uploaded row count so a subsequent delta clears the retired suffix.
        if ids or self.decode_metadata is None or not self.decode_metadata.delta:
            self.table_ids = table_ids

    def align_decode_writes(self, positions, *, slots_aligned=False):
        # A snapshot may have arrived during Target Gloo. Check once more
        # without waiting, then gather exactly once even if it is still stale.
        if self.deferred_lru is not None:
            upload, slots, bitmaps = self.deferred_lru
            self.deferred_lru = None
            upload.gather(slots, bitmaps)
        # Graph choice is known only after DP coordination. All V2 owners
        # share one QueryInputs per graph. Cache row packing, never positions.
        if self.indexer_selectors:
            inputs = next(iter(self.indexer_selectors.values())).inputs
            plans = tuple(self.plans.values())
            layout = None
            if self.only_decode:
                layout = (id(inputs), tuple((p.owner, p.begin, p.stop, p.resident) for p in plans))
            repack = layout is None or layout != self.fused_layout
            rebind = repack or self.decode_metadata is None or not self.decode_metadata.reuse
            for index, selector in enumerate(self.indexer_selectors.values()):
                if rebind:
                    selector.prepare(plans, prepare_inputs=repack and index == 0)
                selector.positions = positions
            self.fused_layout = layout
            if self.replay_rows:
                self._prepare_replay_mask(self.replay_rows, inputs)
                self.fused_layout = None
            inputs.bind_positions(positions)
        if not slots_aligned:
            self.align_write_slots(positions)

    def align_write_slots(self, positions):
        if self.resident_threshold and self.plans:
            from .paged_writes import align_paged_writes

            align_paged_writes(
                self.all_writes,
                self.group_writes,
                positions,
                self.resident_tables,
                self.all_writes.numel(),
                self.tail_start,
                self.tail_tokens,
                tags=self.write_packet,
            )
            return
        if self.only_decode and self.plans:
            # Pure decode plans cover a contiguous prefix. Recover each token's
            # owner from its staged slot before applying MTP-corrected positions.
            stop = max(plan.stop for plan in self.plans.values())
            slots = self.all_writes[:stop]
            bases = self.decode_write_bases[:stop]
            if self.decode_metadata is None or not self.decode_metadata.reuse:
                torch.floor_divide(slots, self.slot_capacity, out=bases)
                bases.mul_(self.slot_capacity).add_(self.tail_start)
            torch.remainder(positions[:stop], self.tail_tokens, out=slots)
            slots.add_(bases)
            for width, writes in self.group_writes.items():
                target = writes[:, :stop]
                torch.mul(slots[None, :], self.write_factors[width], out=target)
                target.add_(self.local_offsets[width])
            return
        for plan in self.plans.values():
            if plan.decode:
                slots = self.all_writes[plan.begin : plan.stop]
                torch.remainder(positions[plan.begin : plan.stop], self.tail_tokens, out=slots)
                slots.add_(plan.owner * self.slot_capacity + self.tail_start)
                for width, writes in self.group_writes.items():
                    torch.mul(slots[None, :], self.write_factors[width], out=writes[:, plan.begin : plan.stop])
                    writes[:, plan.begin : plan.stop].add_(self.local_offsets[width])

    def _promote_abc(self, layer, owner, start, end, *, req_id=None):
        """Copy committed ABC bytes before this forward can reuse their ring slots."""
        if not 0 <= end - start <= self.tail_tokens or end > self.history_for(layer):
            raise ValueError("Retired ABC range exceeds retained ring or hot capacity")
        flat = self.hbm.layer_rows[layer]
        base = owner * self.slot_capacity
        while start < end:
            offset = start % self.tail_tokens
            count = min(end - start, self.tail_tokens - offset)
            if self._hbm_binding(req_id) is not None:
                count = min(count, BLOCK_SIZE - start % BLOCK_SIZE)
                # ABC has a common physical offset. The hot destination follows this owner's table.
                source = self._hbm_slot(req_id, self.tail_start + offset)
                destination = self._hbm_slot(req_id, start, layer=layer)
            else:
                source = base + self.tail_start + offset
                destination = base + start
            flat[destination : destination + count].copy_(flat[source : source + count])
            start += count

    def _seed(self, layer, owner, state, start, end, *, req_id=None, destination_start=None):
        if start == end:
            return
        first_page, first_offset = divmod(start, BLOCK_SIZE)
        last_page = (end + BLOCK_SIZE - 1) // BLOCK_SIZE
        # Packed followers share the owner's DDR keys. Their published
        # addresses include the layer lane, which a key lookup would discard.
        addresses = torch.tensor(state.addresses[first_page:last_page], dtype=torch.int64, device=self.pool.device)
        valid = torch.ones_like(addresses, dtype=torch.uint8)
        count = torch.tensor([end - start], dtype=torch.int32, device=self.pool.device)
        binding = self._hbm_binding(req_id)
        destination_start = start if destination_start is None else destination_start
        if binding is None:
            destinations = self.context_destinations[: end - start] + (owner * self.slot_capacity + destination_start)
        else:
            logical = np.arange(destination_start, destination_start + end - start, dtype=np.int64)
            resident, pages = binding
            if not resident and getattr(self, "layered_hot", False):
                pages = self._hbm_table(req_id, layer=layer)
            pages = np.asarray(pages, dtype=np.int64)
            destinations = torch.from_numpy(pages[logical // BLOCK_SIZE] * BLOCK_SIZE + logical % BLOCK_SIZE).to(
                device=self.pool.device, dtype=self.context_destinations.dtype
            )
        if self.hbm.strides[layer] > 1 or self.get_output_lanes[layer]:
            destinations = destinations * self.hbm.strides[layer] + self.get_output_lanes[layer]
        self._prefill_get(
            layer,
            end - start,
            addresses,
            valid,
            self.context_indices[first_offset : first_offset + end - start],
            self.context_offsets_by_width[self.group_sizes[layer]][first_offset : first_offset + end - start],
            count,
            destinations,
            self.get_outputs[layer],
            synchronize=True,
        )

    def finish(self, manager):
        if not self.enabled:
            return
        original = manager.groups
        manager.groups = self.decode_frames
        try:
            if self.indexer_selectors:
                queries = int(manager.groups[0].query_offsets[-1])
                batch = next(iter(self.indexer_selectors.values())).inputs.batch
                destinations, errors = self.fused_feedback_by_batch[batch]
                manager.submit_feedback(
                    destinations if queries == destinations.shape[1] else destinations[:, :queries],
                    generation=manager.generation,
                    miss_counts=None if self.fused_misses is None else self.fused_misses[: len(self.plan_layers)],
                    device_errors=errors,
                    owners_only=True,
                )
            else:
                super().finish(manager)
        finally:
            manager.groups = original

    def _warm_start(self, plan, layer):
        return max(0, plan.prompt_end // BLOCK_SIZE * BLOCK_SIZE - self.history_for(layer))

    def _init_prefill_hot_pages(self, plan, groups, row):
        # Fixed and paged offload both retain the latest complete prompt pages.
        # A partial final page stays in ABC. Track progress for the widest window.
        first = min(self._warm_start(plan, layer) for layer in self.plan_layers)
        committed = min(len(inputs.rows[row].state.addresses) for inputs in groups)
        end = max(first, min(plan.start // BLOCK_SIZE, plan.prompt_end // BLOCK_SIZE, committed) * BLOCK_SIZE)
        if end > first:
            for layer, inputs in enumerate(groups):
                start = self._warm_start(plan, layer)
                if start < end:
                    self._seed(
                        layer, plan.owner, inputs.rows[row].state, start, end, req_id=plan.request, destination_start=0
                    )
        self.prefill_hot_ranges[plan.request] = (first, end)

    def _init_hot_lru(self, plan, groups, row):
        first, end = self.prefill_hot_ranges[plan.request]
        if end <= first:
            return
        hot_slots = np.arange(end - first, dtype=np.int32)
        for layer in self.plan_layers:
            lru = groups[layer].rows[row].lru
            count = end - self._warm_start(plan, layer)
            if count > 0 and lru.active == 0:
                capacity = self.history_for(layer)
                lru.resize(capacity, capacity)
                if count < capacity:
                    lru.commit(hot_slots[:count])
                lru.hot_snapshot = (lru.slots[0].copy(), lru.bitmap[0].copy())

    def _warm_prefill_hot_pages(self, plan):
        first, previous_end = self.prefill_hot_ranges[plan.request]
        start = max(first, plan.start // BLOCK_SIZE * BLOCK_SIZE, previous_end)
        end = min(plan.end, plan.prompt_end) // BLOCK_SIZE * BLOCK_SIZE
        if end <= start:
            return
        if start != previous_end:
            raise RuntimeError("KVAF prefill hot window has a gap")
        if self.layered_hot:
            for layer, owner in enumerate(self.hbm.owners):
                if layer == owner:
                    local_first = self._warm_start(plan, layer)
                    if local_first < end:
                        self._copy_prefill_window(plan, local_first, max(start, local_first), end, layer)
        else:
            self._copy_prefill_window(plan, first, start, end)
        self.prefill_hot_ranges[plan.request] = (first, end)

    def _copy_prefill_window(self, plan, first, start, end, layer=None):
        pages = self._hbm_table(plan.request, layer=layer)
        staging_begin = plan.start // BLOCK_SIZE * BLOCK_SIZE
        if layer is not None:
            flat = self.hbm.read_buffers[layer].view(-1, self.hbm.widths[layer] * TOKEN_BYTES)
        while start < end:
            page = (start - first) // BLOCK_SIZE
            stop = start + BLOCK_SIZE
            while stop < end and pages[(stop - first) // BLOCK_SIZE] == pages[page] + (stop - start) // BLOCK_SIZE:
                stop += BLOCK_SIZE
            source = plan.stage + start - staging_begin
            destination = int(pages[page]) * BLOCK_SIZE
            if layer is None:
                self._copy_slots(source, destination, stop - start)
            else:
                flat[destination : destination + stop - start].copy_(flat[source : source + stop - start])
            start = stop

    def _source_offset(self, req_id, page):
        plan = self.plans.get(req_id)
        binding = self._hbm_binding(req_id)
        if (
            plan is not None
            and not plan.decode
            and page >= plan.start // BLOCK_SIZE
            and not (binding is not None and binding[0])
        ):
            return (plan.stage + (page - plan.start // BLOCK_SIZE) * BLOCK_SIZE) * TOKEN_BYTES
        position = page * BLOCK_SIZE
        slot = position if binding is not None and binding[0] else self.tail_start + position % self.tail_tokens
        return self._hbm_slot(req_id, slot) * TOKEN_BYTES

    def publish(self, req_id, tokens):
        self.writer.publish(self, req_id, tokens)

    def configure_put_stagger(self, groups, dp_rank, dp_size):
        """Spread complete requests across one Put interval without splitting shared layers."""
        # Owner zero guards graph padding. Real owners survive batch reordering.
        # Interleave DP ranks within a group and rotate the first owner so
        # even lightly loaded ranks do not all submit at the interval start.
        self._put_phases = tuple(
            (((owner - 1 + dp_rank) % groups) * dp_size + dp_rank) * self.put_interval_steps // (groups * dp_size)
            for owner in range(self.pool.max_requests)
        )
        self._put_windows = frozenset(self._put_phases[1:])
        self._last_put_check = None
        logger.info("KVAF staggered Decode Put: dp=%d groups=%d interval=%d", dp_rank, groups, self.put_interval_steps)

    def _submit_staggered_put(self, put_round, targets):
        # Only remember the clock. Re-read active plans and confirmed prefixes
        # after a dummy round or a busy executor, never hold a recycled slot.
        previous = self._last_put_check
        if previous is None or put_round <= previous:
            previous = put_round - 1
        elapsed = put_round - previous
        phase = put_round % self.put_interval_steps
        if elapsed == 1 and phase not in self._put_windows:
            self._last_put_check = put_round
            return
        if self.writer.pending_put is not None:
            self.writer.poll_put()
            if self.writer.pending_put is not None:
                self._last_put_check = previous
                return
        self._last_put_check = put_round
        if self.put_targets_ready is None:
            return
        due = {}
        for req, plan in self.plans.items():
            if not plan.decode or plan.resident or req not in targets:
                continue
            if (phase - self._put_phases[plan.owner]) % self.put_interval_steps >= elapsed:
                continue
            # A partial page or a rejected draft can leave every layer clean.
            # Skip per-layer SDK batch preparation unless a sealed page is new.
            pages = targets[req] // BLOCK_SIZE
            if any(len(state.keys) < pages for state in self.writer.requests[req]):
                due[req] = targets[req]
        if due:
            self.writer.submit_decode(self, due, produced=self.put_targets_ready)

    def submit_periodic_put(self, dp_round):
        """Try this round's window using the last confirmed ABC prefix."""
        put_round = self.put_step + 1 if dp_round is None else dp_round
        if not self.only_decode or self.writer.put_executor is None:
            return False
        if self._put_phases is not None:
            self._submit_staggered_put(put_round, self.put_targets)
            return True  # Never submit the same window again after draft corrections.
        if put_round % self.put_interval_steps:
            return False
        if self.put_targets_ready is not None:
            targets = {req: self.put_targets[req] for req in self.plans if req in self.put_targets}
            self.writer.submit_decode(self, targets, produced=self.put_targets_ready)
        return True

    def after_forward(self, requests, scheduled, *, dp_round=None, periodic_attempted=False, prefills_published=False):
        if dp_round is None:
            self.put_step += 1
        put_round = self.put_step if dp_round is None else dp_round
        decode = {}
        for req_id, plan in self.plans.items():
            if not self.archive_resident and plan.resident:
                continue
            request = requests[req_id]
            if plan.decode:
                safe = max(request.num_prompt_tokens // BLOCK_SIZE, request.num_computed_tokens // BLOCK_SIZE - 1)
                decode[req_id] = max(0, safe) * BLOCK_SIZE
            elif not prefills_published:
                binding = self._hbm_binding(req_id)
                self.publish(req_id, plan.end // BLOCK_SIZE * BLOCK_SIZE)
                if req_id in self.prefill_hot_ranges:
                    self._warm_prefill_hot_pages(plan)
                if plan.end % BLOCK_SIZE and (binding is None or not binding[0]):
                    prefix = plan.end % BLOCK_SIZE
                    page = plan.end // BLOCK_SIZE
                    source = self._source_offset(req_id, page) // TOKEN_BYTES
                    destination = self._hbm_slot(req_id, self.tail_start + page * BLOCK_SIZE % self.tail_tokens)
                    self._copy_slots(source, destination, prefix)
        if self.writer.put_executor is not None and any(
            self.put_targets.get(req) != tokens for req, tokens in decode.items()
        ):
            # This stream boundary covers writes that produced the newly
            # confirmed pages. Future Put windows reuse it across dummy rounds.
            self.put_targets_ready = torch.npu.Event()
            self.put_targets_ready.record(torch.npu.current_stream(self.writer.put_stream.device))
        self.put_targets.update(decode)
        if decode and not periodic_attempted:
            if self._put_phases is not None and self.writer.put_executor is not None:
                self._submit_staggered_put(put_round, decode)
            elif put_round % self.put_interval_steps == 0:
                self.writer.submit_decode(self, decode)

    def attention(self, impl, layer, q, rope, topk, metadata, query_ends, *, full_graph=False, prefetch_allowed=False):
        from vllm_ascend.device.device_op import DeviceOperator

        cache = self.attention_caches[layer]
        width = self.group_sizes[layer]
        hbm_width = self.hbm.widths[layer]
        local = getattr(impl, "kvaf_group_offset", 0)
        tables = self._pages_for(layer, attention=True)
        # Keep slots relative to this layer's table in both decode paths.
        # QSFA consumes the logical lengths. GLM53 maps slots in the adaptor.
        lengths = metadata.seq_lens
        if self.only_decode:
            output_rows = q.shape[0]
            batch = metadata.cum_query_lens.shape[0]
            # FULL replay must retain capture-time shapes. Eager attention
            # (including piecewise execution) uses this round's local plans.
            # Capture warmup also runs eagerly, but has synthetic inputs and
            # no request plans. Preserve those inputs rather than trim to zero.
            trim_local = not full_graph and bool(self.plans)
            queries = max(p.stop for p in self.plans.values()) if trim_local else topk.shape[0]
            dp_padding = trim_local and (topk.shape[0] != queries or q.shape[0] != queries or batch != len(self.plans))
            if dp_padding:
                # Another DP rank can still be prefilling: MoE pads this rank
                # to its token count. LIDU only owns local decode queries.
                # Use host plans and existing device query ends; never read a
                # device scalar or resize graph-stable decode buffers here.
                batch = len(self.plans)
                topk, q, rope = topk[:queries], q[:queries], rope[:queries]
                query_ends = self.inputs["query_ends"][:batch]
            if dp_padding or (self.replay_rows and metadata.num_prefills):
                metadata = SimpleNamespace(num_prefills=0, cum_query_lens=query_ends)
            if not prefetch_allowed:
                self._join_prefetch()  # Do not consume a selection when logical reuse is inactive.
            mapped = self.run(layer, topk, metadata, local)
            # Fetch the next member's immutable history during this layer's
            # SFA. Its current-token KV is still written by its own prolog.
            # Capture records this fork and the next member's consumer wait.
            # Let the transfer continue through output projection/MoE if needed.
            if prefetch_allowed:
                self._prefetch_next_layer(layer, topk, metadata)
            result = DeviceOperator.execute_sparse_flash_attention_process(
                impl,
                q,
                rope,
                (cache,),
                mapped,
                metadata,
                query_ends,
                lengths[:batch],
                block_table=tables[:batch],
                sparse_mode=3,
                kvaf_decode=True,
            )
            if dp_padding and result.shape[0] < output_rows:
                result = torch.cat((result, result.new_zeros((output_rows - result.shape[0], *result.shape[1:]))))
            return result
        decodes = [p for p in self.plans.values() if p.decode]
        mapped = None
        if decodes:
            selected = torch.cat([topk[p.begin : p.stop] for p in decodes])
            native_meta = SimpleNamespace(num_prefills=0, cum_query_lens=self.inputs["query_ends"][: len(decodes)])
            mapped = self.run(layer, selected, native_meta, local)
        results, offset, decode_row = [], 0, 0
        for first, last, p in self.mixed_sfa:
            count = p.stop - p.begin
            if p.decode:
                indices = mapped[offset : offset + count]
                offset += count
                # PD may group adjacent Decode requests. Pages are compacted
                # by Decode request, while lengths retain full-batch order.
                storage, table, key_end, mode = (
                    cache,
                    tables[decode_row : decode_row + last - first],
                    lengths[first:last],
                    3,
                )
                decode_row += last - first
            elif hasattr(p, "prefill_table") or hasattr(p, "resident_pages"):
                indices = topk[p.begin : p.stop]
                key_end, mode = p.key_end, 3
                if hbm_width == 1:
                    storage, table = cache, p.prefill_table
                else:
                    # SFA uses the KV length to size GEMM and softmax. Read a
                    # single lane in logical token order before calling SFA.
                    target = self.context.view(-1, TOKEN_BYTES)
                    source = cache.view(-1, hbm_width, TOKEN_BYTES)[:, self.hbm.offsets[layer] + local]
                    start = 0
                    while start < p.end:
                        page_idx = start // BLOCK_SIZE
                        page = int(p.resident_pages[page_idx])
                        stop = min(start + BLOCK_SIZE, p.end)
                        while (
                            stop < p.end and p.resident_pages[stop // BLOCK_SIZE] == page + (stop - start) // BLOCK_SIZE
                        ):
                            stop = min(stop + BLOCK_SIZE, p.end)
                        physical = page * BLOCK_SIZE
                        target[start:stop].copy_(source[physical : physical + stop - start].view(target.dtype))
                        start = stop
                    storage, table = self.context.view(cache.dtype), self.context_table
            else:
                history = p.start // BLOCK_SIZE * BLOCK_SIZE
                context = self.context.view(-1, 1, TOKEN_BYTES) if width == 1 else self.group_context[0]
                if history and local == 0:
                    self.context_count.fill_(history)
                    self._prefill_get(
                        layer,
                        history,
                        self.addresses[p.owner, layer],
                        self.valid[p.owner, layer],
                        self.context_indices,
                        self.context_offsets_by_width[width],
                        self.context_count,
                        self.context_destinations,
                        context.view(torch.uint8).view(-1, width * TOKEN_BYTES),
                        synchronize=False,
                    )
                if width > 1 and history:
                    # Preserve original causal SFA/token numbering. Only HBM
                    # extraction repeats; DDR is fetched once for all four layers.
                    self.context.view(-1, TOKEN_BYTES)[:history].copy_(context[:history, local])
                size = p.end - history
                context_rows = self.context.view(-1, TOKEN_BYTES)
                hbm_rows = self.hbm.layer_rows[layer].view(-1, width, TOKEN_BYTES)
                target = context_rows[history : p.end]
                source = hbm_rows[p.stage : p.stage + size, local]
                try:
                    target.copy_(source)
                except RuntimeError:
                    logger.error(
                        "KVAF prefill KV stitch failed: request=%s layer=%d device=%s "
                        "start=%d end=%d prompt_end=%d query_range=[%d,%d) history=%d copy_tokens=%d "
                        "stage=%d stage_base=%d staging_budget=%d width=%d local=%d "
                        "source_range=[%d,%d) source_capacity=%d source_shape=%s "
                        "target_range=[%d,%d) target_capacity=%d target_shape=%s",
                        p.request,
                        layer,
                        source.device,
                        p.start,
                        p.end,
                        p.prompt_end,
                        p.begin,
                        p.stop,
                        history,
                        size,
                        p.stage,
                        self.stage_start,
                        self._prefill_staging_tokens,
                        width,
                        local,
                        p.stage,
                        p.stage + size,
                        hbm_rows.shape[0],
                        tuple(source.shape),
                        history,
                        p.end,
                        context_rows.shape[0],
                        tuple(target.shape),
                    )
                    raise
                storage, table, key_end, mode = self.context.view(cache.dtype), self.context_table, p.key_end, 3
                indices = topk[p.begin : p.stop]
            results.append(
                DeviceOperator.execute_sparse_flash_attention_process(
                    impl,
                    q[p.begin : p.stop],
                    rope[p.begin : p.stop],
                    (storage,),
                    indices,
                    metadata,
                    p.query_end,
                    key_end,
                    block_table=table,
                    sparse_mode=mode,
                    kvaf_decode=p.decode,
                )
            )
        result = torch.cat(results)
        # TP sequence padding has no real request, but O-proj still expects its
        # rows. Keep it out of DDR descriptors and return zero attention there.
        if result.shape[0] < q.shape[0]:
            result = torch.cat((result, result.new_zeros((q.shape[0] - result.shape[0], *result.shape[1:]))))
        return result


@dataclass
class RequestFeedback:
    state: object
    lru: object


@dataclass
class GroupFeedback:
    """Stable holder attached to SFA.impl, with host rows and device tensors.

    Rows follow the runner's final request order, including prefill rows.
    query_offsets defines each request's real queries; graph padding is absent.
    ``device`` exposes fixed-address NPU arrays staged before forward.
    """

    request_ids: tuple = ()
    query_offsets: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.int32))
    rows: tuple = ()
    generation: int = 0
    device: object = None


class CacheFeedbackManager:
    # Limit speculative pinned allocations for large configured batches.
    # Above this budget each slot grows on first use as in native feedback.
    _PREALLOCATED_SLOT_BYTES = 64 * 1024 * 1024
    # Single-DMA V2 feedback may carry graph padding. Limit the excess to
    # both 25% of useful bytes and 1 MiB per round, including all owners.
    _FEEDBACK_PADDING_BYTES = 1024 * 1024

    def __init__(
        self,
        writer,
        *,
        log_context="",
        decode_index_share_group_size=1,
        decode_prefetch_second_layer=False,
        lossless_feedback=False,
    ):
        # KVAF-disabled startup must not import/compile Numba or require KVIP.
        from kvip.cache.lru import SlotLRU, warmup

        warmup()
        self.row_factory = SlotLRU
        self.writer = writer
        self.log_context = log_context
        self.decode_index_share_group_size = decode_index_share_group_size
        self.decode_prefetch_second_layer = decode_prefetch_second_layer
        self.miss_stats = HotMissStats(
            len(writer.groups), log_context, weights=[len(layer.layout.layer_names) for layer in writer.groups]
        )
        self.groups = tuple(GroupFeedback() for _ in writer.groups)
        self.feedback_layers = tuple(range(len(writer.groups)))
        self.hot_kv_waves = None
        self.lossless_feedback = lossless_feedback
        self.decode_metadata = None
        self._feedback_bindings = None
        self.owners = {}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvaf-lru")
        self.generation = 0
        self.submitted_generation = -1
        self.device_pool = None
        self.policy = None
        self.logged_feedback = False
        self.logged_get = False
        self.inflight = deque()
        self.feedback_buffers = [{}, {}]
        self.lru_buffers = [{}, {}, {}]
        self.lru_slots = {}
        self.lru_slots_lock = Lock()
        self.lru_skipped_full = 0
        self.lru_skipped_old = 0
        self.feedback_turn = 0
        self.copy_stream = None
        self.feedback_read_done = None
        self.lru_upload = None
        self._feedback_status = None
        self._feedback_rows = None
        self.native_lru = None
        self.last_lru_log = perf_counter_ns()

    def bind(self, forward_context, *, indexed_impls=None):
        for index, (layer, inputs) in enumerate(zip(self.writer.groups, self.groups)):
            for local_layer, name in enumerate(layer.layout.layer_names):
                forward_context[name].impl.kvaf_hot = (self.policy, index)
                forward_context[name].impl.kvaf_group_offset = local_layer
        if indexed_impls is None and self.decode_index_share_group_size > 1:
            from vllm.model_executor.models.utils import extract_layer_index

            indexed_impls = [
                (extract_layer_index(name), forward_context[name].impl)
                for layer in self.writer.groups
                for name in layer.layout.layer_names
                if not forward_context[name].impl._is_mtp_layer
            ]
            # Dual-runtime routing binds owners before native session creation.
            if not indexed_impls or any(getattr(impl, "kvaf_index_owner", None) is None for _, impl in indexed_impls):
                bind_decode_index_groups(indexed_impls, self.decode_index_share_group_size)
        if indexed_impls is not None:
            self._bind_shared_plans(indexed_impls)
            self.policy.bind_second_layer_prefetch(indexed_impls, enabled=self.decode_prefetch_second_layer)
            logger.debug(
                "KVAF decode logical TopK sharing enabled: group_size=%s; per-layer KV storage unchanged",
                self.decode_index_share_group_size,
            )

        if self.policy.layered_hot and tuple(self.policy.hbm.owners) != self.policy.plan_owners:
            raise ValueError("Per-owner KVAF hot slots require matching HBM and Index sharing groups")
        if getattr(self.policy, "fused_history", 0):
            self.policy._init_fused_bitmap()
            self.policy.fused_index_caches = {
                group: forward_context[self.writer.groups[group].layout.layer_names[0]].impl.indexer.k_cache.kv_cache
                for group in self.policy.plan_layers
            }

        bitmap = getattr(self.policy, "fused_candidate_bitmap", None)
        if self.device_pool.on_npu and not self.lossless_feedback:
            count = len(self.feedback_layers)
            if bitmap is None:
                bitmap = self.policy.spare_bitmap[:count]
            widths = tuple((self.policy.history_for(i) + 31) // 32 for i in self.feedback_layers)
            self.lru_upload = LRUUpload(
                self.policy.spare_slots[:count],
                bitmap,
                self.policy.owner_bitmaps,
                mask_widths=widths if self.native_lru is not None else (),
            )

    def configure_decode_feedback(self, *, optimize_mtp_continuity=False, optimize_decode_buffers=False):
        """Bind optional PD Decode resources once, after layer sharing has been resolved."""
        if not (optimize_mtp_continuity or optimize_decode_buffers) or not self.device_pool.on_npu:
            return
        fused = self.policy.fused_errors is not None
        status = self.policy.fused_errors if fused else self.policy.inputs["miss_counts"]
        owners = len(self.feedback_layers)
        if optimize_mtp_continuity and status.is_contiguous():
            # Native feedback passes a column slice of this graph-stable table.
            # Copy it contiguously even when every layer owns a row, avoiding
            # a strided D2H for partial batches.
            self._feedback_status = status
            if owners < len(self.groups):
                self._feedback_rows = np.asarray(self.feedback_layers, dtype=np.intp)
        if not optimize_decode_buffers:
            return

        # Miss diagnostics need every frame. Otherwise status still arrives
        # on skipped LRU rounds and only the active LRU ring is preallocated.
        lossless = self.lossless_feedback or self.hot_kv_waves is not None or self.policy.fused_misses is not None
        buffers = self.feedback_buffers if lossless else self.lru_buffers
        queries = (self.device_pool.max_requests - 1) * self.policy.query_width
        slots = owners * queries * self.policy.destinations.shape[-1]
        limit = self._PREALLOCATED_SLOT_BYTES // (self.policy.destinations.element_size() * len(buffers))
        if slots > limit:
            logger.debug("KVAF Decode feedback preallocating %d of %d elements per slot", limit, slots)
            slots = limit
        status_size = status.numel() if self._feedback_status is not None else owners * status.shape[1]
        self.copy_stream = torch.npu.Stream(device=self.device_pool.device)
        for buffer in buffers:
            buffer["produced"], buffer["copied"] = torch.npu.Event(), torch.npu.Event()
            # TorchNPU initializes native events on the first record.
            buffer["produced"].record(self.copy_stream)
            buffer["copied"].record(self.copy_stream)
            buffer["slots"] = torch.empty(slots, dtype=torch.int32, device="cpu", pin_memory=True)
            buffer["errors" if fused else "counts"] = torch.empty(
                status_size, dtype=torch.int32, device="cpu", pin_memory=True
            )
            if fused and self.policy.fused_misses is not None:
                buffer["counts"] = torch.empty(
                    self.policy.fused_misses[:owners].numel(), dtype=torch.int32, device="cpu", pin_memory=True
                )
        self.copy_stream.synchronize()  # Initialization only, before the first ring checkout.

    def _bind_shared_plans(self, indexed_impls):
        self.policy.bind_shared_plans(indexed_impls)
        self.feedback_layers = self.policy.plan_layers
        for index, inputs in enumerate(self.groups):
            inputs.request_ids = ()  # Rebind follower LRU rows on the next prepare.
            inputs.device = self.device_pool.views[self.device_pool.names[self.policy.map_groups[index]]]
        self.miss_stats = HotMissStats(
            len(self.feedback_layers), self.miss_stats.context, weights=self.policy.plan_weights
        )

    def bind_device_pool(self, pool):
        self.device_pool = pool
        self.policy = pool.policy
        self.decode_metadata = getattr(self.policy, "decode_metadata", None)
        if self.decode_metadata is not None:
            self.decode_metadata.clear()
        if pool.on_npu:
            self.native_lru = NativeLRU.create()
            if self.native_lru is not None and self.decode_metadata is not None:
                self.native_lru.allow_owner_padding = self.decode_metadata.incremental
        self.policy.bind(self)
        for layer, inputs in zip(self.writer.groups, self.groups):
            inputs.device = pool.views[layer.layout.layer_names[0]]

    def poll_feedback(self):
        while self.inflight and self.inflight[0].done():
            self._finish_oldest()

    def _finish_oldest(self, *, buffer_wait=False):
        wait_start = perf_counter_ns() if buffer_wait else None
        accesses, timing = self.inflight[0].result()
        if wait_start is not None:
            generation, queued, started, ready, committed, finished, cpu = timing
            # Emit on the model thread so the split is visible even when
            # TorchNPU does not trace record_function on the executor thread.
            label = (
                f"kvaf: feedback_buffer_breakdown generation={generation}"
                f" queue_ms={(started - queued) / 1e6:.3f}"
                f" d2h_wait_ms={(ready - started) / 1e6:.3f}"
                f" commit_ms={(committed - ready) / 1e6:.3f}"
                f" stage_ms={(finished - committed) / 1e6:.3f}"
                f" cpu_ms={cpu / 1e6:.3f}"
                f" worker_start_from_wait_ms={(started - wait_start) / 1e6:+.3f}"
                f" copied_from_wait_ms={(ready - wait_start) / 1e6:+.3f}"
                f" committed_from_wait_ms={(committed - wait_start) / 1e6:+.3f}"
                f" finished_from_wait_ms={(finished - wait_start) / 1e6:+.3f}"
            )
            with torch.profiler.record_function(label):
                pass
        self.inflight.popleft()
        if isinstance(accesses, tuple):
            accesses, misses = accesses
            if misses and not self.logged_get:
                logger.debug(
                    "KVAF DDR Get completed: fetched_tokens=%s across Target cache groups; "
                    "SFA uses independent hot slots",
                    misses,
                )
                self.logged_get = True
        if accesses and not self.logged_feedback:
            logger.debug(
                "KVAF cache feedback committed: accessed_slots=%s; original LRU updated",
                accesses,
            )
            self.logged_feedback = True

    def wait_pending(self):
        while self.inflight:
            self._finish_oldest()

    def wait_for_feedback_read(self):
        if self.feedback_read_done is not None:
            # Sampling/draft work already queued on the producer can overlap
            # D2H. Wait only before resetting/reusing the next round's outputs.
            torch.npu.current_stream(self.copy_stream.device).wait_event(self.feedback_read_done)
            self.feedback_read_done = None

    def prepare(self, request_ids, scheduled_tokens, *, decode=False, padded_requests=None):
        self.poll_feedback()
        if not getattr(self.policy, "indexer_selectors", None):
            self.wait_for_feedback_read()
        ids = tuple(req_id for req_id in request_ids if scheduled_tokens.get(req_id, 0) > 0)
        if self.decode_metadata is not None and self.decode_metadata.incremental and decode:
            offsets = self.decode_metadata.query_offsets(ids, scheduled_tokens)
        else:
            offsets = np.zeros(len(ids) + 1, dtype=np.int32)
            np.cumsum([scheduled_tokens[req_id] for req_id in ids], out=offsets[1:])
        self.generation += 1
        padded = padded_requests or len(ids)
        if self.decode_metadata is not None and self.decode_metadata.begin(self, ids, offsets, decode, padded):
            for inputs in self.groups:
                inputs.query_offsets = offsets
                inputs.generation = self.generation
        else:
            self._bind_rows(ids, offsets)
        self.policy.prepare(self, decode=decode, padded_requests=padded)

    def _bind_rows(self, ids, offsets):
        if self.decode_metadata is not None:
            self.decode_metadata.feedback = None
        retained = self.decode_metadata.retained if self.decode_metadata is not None else None
        changed = tuple(req for req in ids if req not in retained) if retained else ids
        for index, inputs in enumerate(self.groups):
            inputs.query_offsets, inputs.generation = offsets, self.generation
            # Rows hold live request states. release() drops the binding
            # before an ID or a physical slot can be reused.
            if self.decode_metadata is None and inputs.request_ids == ids:
                continue
            rows = []
            for req_id in changed:
                state = self.writer.requests[req_id][index]
                key = (req_id, index)
                row = self.owners.get(key)
                plan_owner = self.policy.plan_owners[index]
                shared_lru = self.owners[req_id, plan_owner].lru if plan_owner != index else None
                if row is None or row.state is not state or (shared_lru is not None and row.lru is not shared_lru):
                    row = self.owners[key] = RequestFeedback(
                        state, shared_lru if shared_lru is not None else self.row_factory()
                    )
                rows.append(row)
            if retained:
                updated = iter(rows)
                inputs.rows = tuple(retained[req][index] if req in retained else next(updated) for req in ids)
            else:
                inputs.rows = tuple(rows)
            inputs.request_ids = ids

    def after_forward(self):
        """Enqueue access feedback from the completed serving forward."""
        self.policy.finish(self)

    def _reserve_lru_slot(self, generation):
        with self.lru_slots_lock:
            for index in range(len(self.lru_buffers)):
                if index not in self.lru_slots:
                    self.lru_slots[index] = (generation, None)
                    return index
        return None

    def _feedback_frames(self):
        metadata = self.decode_metadata
        # A failed alignment, replay, rebind or release destroys the proof.
        # Never cache LRU masks, counts, errors or the slot values themselves.
        if metadata is not None and metadata.ready and metadata.reuse and metadata.feedback is not None:
            return metadata.feedback
        # prepare() and mixed-batch compaction give every owner the same
        # offsets. Only a verified Decode partition has immutable offsets.
        groups = tuple(self.groups[index] for index in self.feedback_layers)
        if not groups:
            return ()
        offsets = groups[0].query_offsets
        retain = metadata is not None and metadata.ready and offsets is metadata.offsets
        if not retain:
            offsets = offsets.copy()
        bindings = getattr(self.policy, "hbm_bindings", {})
        resident = tuple((bindings.get(req_id) or (False,))[0] for req_id in groups[0].request_ids)
        cached = self._feedback_bindings
        # Row tuples are replaced on reorder/rebind. Compare by identity to
        # avoid inspecting the live LRU state being updated by the worker.
        if (
            cached is None
            or cached[0] != resident
            or any(group.rows is not rows for group, rows in zip(groups, cached[1], strict=True))
        ):
            rows = tuple(group.rows for group in groups)
            owners = []
            for layer, group_rows in zip(self.feedback_layers, rows, strict=True):
                history = self.policy.history_for(layer)
                capacity = history + self.policy.tail_tokens
                owners.append(
                    tuple(
                        (None if local else row.lru, capacity, history, history)
                        for local, row in zip(resident, group_rows, strict=True)
                    )
                )
            owners = tuple(owners)
            self._feedback_bindings = resident, rows, owners
        else:
            owners = cached[2]
        frames = tuple((owner, offsets) for owner in owners)
        if retain:
            metadata.feedback = frames
        return frames

    def _copy_status(self, buffer, name, values):
        # Native BatchGet and LIFetchV2 pass [:layers, :active_columns].
        # Preserve compact copies for other producers, including LIFetch V1.
        table = self._feedback_status
        packed = (
            table is not None
            and values.dtype == table.dtype
            and values.ndim == 2
            and values.shape[0] == table.shape[0]
            and values.shape[1] <= table.shape[1]
            and values.stride() == table.stride()
            and values.data_ptr() == table.data_ptr()
        )
        source = table if packed else values
        rows = source.shape[0] if packed else len(self.feedback_layers)
        elements = source.numel() if packed else rows * source[0].numel()
        if name not in buffer or buffer[name].numel() < elements:
            buffer[name] = torch.empty(elements, dtype=torch.int32, device="cpu", pin_memory=True)
        staging = buffer[name][:elements].view(rows, *source.shape[1:])
        # LIFetchV2 counters are already compacted in feedback_layers order.
        if rows == source.shape[0]:
            staging.copy_(source, non_blocking=True)
        else:
            for row, layer in enumerate(self.feedback_layers):
                staging[row].copy_(source[layer], non_blocking=True)
        source.record_stream(self.copy_stream)
        # A view only. The consumer selects owner rows after copied.synchronize().
        return staging.numpy()[:, : values.shape[1]] if packed else staging.numpy()

    def _feedback_source(self, destinations):
        """Recover the dense V2 graph view only for a bounded, owner-major prefix."""
        if destinations.is_contiguous() or not self.policy.indexer_selectors:
            return destinations
        batch = next(iter(self.policy.indexer_selectors.values())).inputs.batch
        full = self.policy.fused_feedback_by_batch[batch][0].squeeze(2)
        padding = full.numel() - destinations.numel()
        if (
            0 < padding <= destinations.numel() // 4
            and padding * full.element_size() <= self._FEEDBACK_PADDING_BYTES
            and full.is_contiguous()
            and full.shape[0] == destinations.shape[0]
            and full.shape[2:] == destinations.shape[2:]
            and full.stride() == destinations.stride()
            and full.data_ptr() == destinations.data_ptr()
        ):
            return full
        return destinations

    def submit_feedback(
        self, destinations, *, generation, miss_counts=None, device_errors=None, fetch_rows=None, owners_only=False
    ):
        """Accept real LIDU feedback [layers, queries, (1), topk].

        For owners_only, all input tensors already follow feedback_layers order.
        NPU feedback copies on a separate stream; the worker waits for its
        event before touching host arrays. Before reusing graph-stable outputs,
        prepare enqueues a device-side wait, not a host synchronization.
        BatchGet and V2 can skip LRU observations under load. Every round
        still delivers counts or device status before request reclamation.
        No synthetic feedback is generated by the current service path.
        """
        if generation != self.generation or generation == self.submitted_generation:
            raise RuntimeError("Stale or duplicate LIDU feedback")
        if destinations.ndim == 4 and destinations.shape[2] == 1:
            destinations = destinations.squeeze(2)  # Metadata view, no device kernel.
        frames = self._feedback_frames()
        queries = int(frames[0][1][-1]) if frames else 0
        layers = len(frames) if owners_only else len(self.groups)
        if destinations.ndim != 3 or destinations.shape[:2] != (layers, queries):
            raise ValueError("LIDU feedback must be [layers, real queries, topk]")
        self.poll_feedback()
        cohorts = self.hot_kv_waves
        latest_lru = (
            not self.lossless_feedback
            and cohorts is None
            and not isinstance(destinations, np.ndarray)
            and fetch_rows is None
            and (device_errors is None or miss_counts is None)
        )
        slot = None
        if latest_lru:
            slot = self._reserve_lru_slot(generation)
            if slot is None:
                self.lru_skipped_full += 1
                with torch.profiler.record_function("kvaf: feedback_skip_full"):
                    pass
                # Keep the small count/error transfer for every round.
                buffer = {}
            else:
                buffer = self.lru_buffers[slot]
        else:
            # Legacy per-fetch traffic statistics and host callers require every frame.
            if len(self.inflight) >= len(self.feedback_buffers):
                with torch.profiler.record_function("kvaf: feedback_wait_for_buffer"):
                    while len(self.inflight) >= len(self.feedback_buffers):
                        self._finish_oldest(buffer_wait=True)
            buffer = self.feedback_buffers[self.feedback_turn % len(self.feedback_buffers)]
        traffic = fetch_rows is not None
        if traffic:
            miss_counts = fetch_rows
        capture = self.policy.traffic_trace
        if capture is not None:
            # Diagnose mode also returns Fetch failures on unmarked eager steps.
            if device_errors is not None and capture.fused:
                device_errors = capture.packet(device_errors)
            elif generation not in capture.steps:
                capture = None
        all_layers = len(self.feedback_layers) == layers
        ready = None
        errors = None
        if isinstance(destinations, np.ndarray):
            if destinations.dtype != np.int32:
                raise TypeError("LIDU feedback must use int32")
            host = destinations.copy() if all_layers else destinations[list(self.feedback_layers)].copy()
            counts = (
                None
                if miss_counts is None
                else np.array(miss_counts if all_layers else miss_counts[list(self.feedback_layers)], copy=True)
            )
            errors = (
                None
                if device_errors is None
                else np.array(device_errors if all_layers else device_errors[list(self.feedback_layers)], copy=True)
            )
        else:
            if destinations.dtype != torch.int32 or destinations.device.type != "npu":
                raise TypeError("LIDU feedback must be an int32 NPU tensor or NumPy array")
            if self.copy_stream is None:
                self.copy_stream = torch.npu.Stream(device=destinations.device)
            # Reuse each ring slot's events only after its CPU consumer exits.
            if "produced" not in buffer:
                buffer["produced"], buffer["copied"] = torch.npu.Event(), torch.npu.Event()
            produced, ready = buffer["produced"], buffer["copied"]
            produced.record(torch.npu.current_stream(destinations.device))
            staging = None
            incremental = owners_only and self.decode_metadata is not None and self.decode_metadata.incremental
            # Fully resident V2 batches never update an eviction chain.
            # Preserve the event and status copy even on these rounds.
            status_only = (
                incremental
                and latest_lru
                and device_errors is not None
                and miss_counts is None
                and all(row[0] is None for row in frames[0][0])
            )
            if not status_only and (not latest_lru or slot is not None):
                if incremental:
                    destinations = self._feedback_source(destinations)
                feedback_shape = (len(frames), *destinations.shape[1:])
                elements = len(frames) * destinations[0].numel()
                if "slots" not in buffer or buffer["slots"].numel() < elements:
                    buffer["slots"] = torch.empty(elements, dtype=torch.int32, device="cpu", pin_memory=True)
                staging = buffer["slots"][:elements].view(feedback_shape)
            counts = None
            self.copy_stream.wait_event(produced)
            with torch.npu.stream(self.copy_stream):
                if device_errors is not None:
                    errors = self._copy_status(buffer, "errors", device_errors)
                if staging is not None:
                    if all_layers and destinations.is_contiguous():
                        staging.copy_(destinations, non_blocking=True)
                    else:
                        # Partial graphs copy only real queries. Avoid a
                        # device-side contiguous() or padding traffic.
                        for row, layer in enumerate(range(layers) if owners_only else self.feedback_layers):
                            staging[row].copy_(destinations[layer], non_blocking=True)
                    destinations.record_stream(self.copy_stream)
                if miss_counts is not None:
                    counts = self._copy_status(buffer, "counts", miss_counts)
                ready.record(self.copy_stream)
            self.feedback_read_done = ready
            # Keep the owner pitch for native LRU, but exclude graph padding
            # from offset validation, the Python fallback and all statistics.
            host = None if staging is None else staging.numpy()
            if host is not None and host.shape[1] != queries:
                host = host[:, :queries]
        if slot is not None:
            with self.lru_slots_lock:
                self.lru_slots[slot] = (generation, ready)
        self.submitted_generation = generation
        request_ids = self.groups[0].request_ids if self.lru_upload is not None and ready is not None else None
        cohort_rows = None
        if cohorts is not None and counts is not None and not traffic:
            cohort_rows = tuple(cohorts.requests.get(req_id) for req_id in self.groups[0].request_ids)
        # Freeze the masks *installed* for this forward before the next gather.
        # The worker may run later, after a reorder or a skipped refresh.
        masks = None
        if request_ids is not None and host is not None and self.native_lru is not None:
            installed = self.lru_upload.device_masks
            masks = tuple(installed[self.policy.owners[req_id]] for req_id in request_ids)
        future = self.executor.submit(
            self._consume_feedback,
            generation,
            perf_counter_ns(),
            request_ids,
            frames,
            host,
            ready,
            counts,
            errors,
            traffic,
            slot=slot,
            snapshot=(self.lru_upload.step if request_ids is not None else 0, masks),
            capture=capture,
            cohort_rows=cohort_rows,
        )
        self.inflight.append(future)
        if not latest_lru:
            self.feedback_turn += 1

    def _consume_feedback(
        self,
        generation,
        queued,
        request_ids,
        frames,
        host,
        ready,
        counts,
        errors,
        traffic,
        *,
        slot=None,
        snapshot=None,
        capture=None,
        cohort_rows=None,
    ):
        started = perf_counter_ns()
        if ready is not None:
            ready.synchronize()
        # Only the worker can return a slot, and only after DMA has completed.
        try:
            if self._feedback_rows is not None:
                # Only packed tables contain follower rows. These entries can be
                # stale or -1 and must never enter error checks or statistics.
                if counts is not None and len(counts) > len(frames):
                    counts = counts[self._feedback_rows]
                if errors is not None and len(errors) > len(frames):
                    errors = errors[self._feedback_rows]
            if capture is not None:
                errors = capture.collect(generation, counts, errors)
            return self._process_feedback(
                generation,
                queued,
                request_ids,
                frames,
                host,
                started,
                counts,
                errors,
                traffic,
                slot,
                snapshot,
                cohort_rows,
            )
        finally:
            if slot is not None:
                with self.lru_slots_lock:
                    del self.lru_slots[slot]

    def _process_feedback(
        self,
        generation,
        queued,
        request_ids,
        frames,
        host,
        started,
        counts,
        errors,
        traffic,
        slot,
        snapshot,
        cohort_rows=None,
    ):
        source_step, masks = snapshot or (0, None)
        copied = perf_counter_ns()
        cpu_start = thread_time_ns()
        if slot is not None:
            with self.lru_slots_lock:
                newer_events = [
                    event
                    for candidate, event in self.lru_slots.values()
                    if candidate > generation and event is not None
                ]
            if any(event.query() for event in newer_events):
                self.lru_skipped_old += 1
                host = None
        if host is None:
            # A full ring or a newer snapshot only invalidates the LRU sample.
            # V2 failures (including padding rows) must still reach the runner.
            if errors is not None:
                self._validate_device_errors(frames, errors, counts, traffic)
            self._validate_miss_counts(counts)
            result = None
        else:
            # Once the foreground has already gathered for the next step,
            # this update cannot be installed at +1. Never wait for it.
            lagged = (
                self.native_lru is not None and self.lru_upload is not None and self.lru_upload.expect_lag(source_step)
            )
            result = self._commit(
                frames,
                host,
                None,
                counts,
                self.miss_stats,
                errors,
                traffic,
                self.native_lru,
                LAGGED_VICTIM_PREFIX if lagged else 0,
                masks,
                **({"cohort_rows": cohort_rows} if cohort_rows is not None else {}),
            )
        committed = perf_counter_ns()
        if host is not None and request_ids is not None:
            requests = tuple((req_id, self.policy.owners[req_id]) for req_id in request_ids)
            snapshots = tuple(
                tuple(None if row[0] is None else row[0].hot_snapshot for row in rows) for rows, _ in frames
            )
            self.lru_upload.stage(requests, snapshots, source_step=source_step)
        finished = perf_counter_ns()
        cpu = thread_time_ns() - cpu_start
        if self.lru_upload is not None and finished - self.last_lru_log >= LOG_INTERVAL_SECONDS * 1e9:
            self._log_refreshes()
            self.last_lru_log = finished
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "KVAF LRU feedback %s generation=%d queue_ms=%.3f d2h_wait_ms=%.3f "
                "commit_ms=%.3f stage_ms=%.3f cpu_ms=%.3f",
                self.log_context,
                generation,
                (started - queued) / 1e6,
                (copied - started) / 1e6,
                (committed - copied) / 1e6,
                (finished - committed) / 1e6,
                cpu / 1e6,
            )
        return result, (generation, queued, started, copied, committed, finished, cpu)

    def _log_refreshes(self):
        logger.info(
            "KVAF LRU cumulative %s native=%s installed(+1/+2/older)=%s reused=%s",
            self.log_context,
            self.native_lru is not None,
            self.lru_upload.installed,
            self.lru_upload.reused,
        )

    @staticmethod
    def _validate_miss_counts(counts):
        if counts is not None and np.any(counts < 0):
            raise RuntimeError(
                f"LIDU expected nonnegative counts; got {counts.tolist()}. "
                "Negative counts indicate native errors or missing layer execution."
            )

    @staticmethod
    def _validate_device_errors(frames, device_errors, miss_counts, traffic):
        if np.any(device_errors):
            failures = np.argwhere(device_errors != 0)
            details = []
            # Prioritize real requests when a shared Fetch lane also reports
            # its failure on padding rows. Keep the total across all rows.
            active_failures = [(g, r) for g, r in failures if r < len(frames[g][0])]
            padding_failures = [(g, r) for g, r in failures if r >= len(frames[g][0])]
            for group, request in (active_failures + padding_failures)[:8]:
                status = int(device_errors[group, request])
                item = {"group": int(group), "row": int(request), "status": status}
                item["active"] = bool(request < len(frames[group][0]))
                if traffic and miss_counts is not None:
                    row = miss_counts[group, request]
                    errors = [(int(row[249]) >> shift) & 0xFF for shift in (0, 8, 16, 24)]
                    item.update(
                        prefetch_error=int(row[11]),
                        prefetch_reads=int(row[9]),
                        prefetch_pending=int(row[211]),
                        final_reads=int(row[247]),
                        final_pending=int(row[248]),
                        final_q_errors=[code & 0x3F for code in errors],
                        final_q_sources=[
                            ("pipeline", "safe_get", "conflict_get", "unknown")[code >> 6] if code else None
                            for code in errors
                        ],
                    )
                if not traffic:
                    code, cq = status & 0x1FF, (status >> 9) & 0x7F
                    cqe = (status >> 16) & 0xFFFF
                    if cq and cqe:
                        item["cq_status"] = cqe >> 8
                        item["cq_sub_status"] = cqe & 0xFF
                    elif not cq:
                        cq = cqe  # Older KVIP builds only publish the CQ result.
                    item["v2_status"] = {
                        1: "invalid_candidate",
                        2: "insufficient_slots",
                        3: "queue_capacity",
                        4: "transport_failure",
                        5: "invalid_transport_address",
                    }.get(code & 0xFF, "unknown" if code & 0xFF else "ok")
                    if code & 0x100:
                        item["gather_capacity"] = True
                    if cq:
                        item["cq_error"] = cq
                        item["cq_reason"] = {1: "invalid_arguments", 6: "timeout", 7: "error_completion"}.get(
                            cq, "unknown"
                        )
                details.append(item)
            backend = "LIFetch" if traffic else "LIFetchV2"
            raise RuntimeError(
                f"{backend} device execution failed: failed_rows={len(failures)} "
                f"active_failed_rows={len(active_failures)} details={details}; "
                "Counts are from the same feedback copy."
            )

    @staticmethod
    def _commit(
        frames,
        host,
        ready,
        miss_counts=None,
        stats=None,
        device_errors=None,
        traffic=False,
        native=None,
        protect=0,
        masks=None,
        cohort_rows=None,
    ):
        if ready is not None:
            ready.synchronize()  # Background thread only, not the model launch thread.
        if device_errors is not None:
            CacheFeedbackManager._validate_device_errors(frames, device_errors, miss_counts, traffic)
        if traffic:
            # Original v9 ABI: word 9 counts prefetch requests, 247 final reads.
            # Ignore graph padding; sum on CPU after the existing copy event.
            requests = len(frames[0][0])
            reads = miss_counts[:, :requests, 9].astype(np.int64) + miss_counts[:, :requests, 247]
            miss_counts = np.concatenate((reads, reads.sum(axis=1, keepdims=True)), axis=1)
        elif miss_counts is not None and miss_counts.ndim == 3:
            # V2 writes word 0 per operator row. Its stable partition puts
            # offloaded requests first, unlike LRU slots in Decode order.
            # Exclude resident rows and unused graph capacity from the sum.
            rows = frames[0][0]
            offloaded = [i for i, row in enumerate(rows) if row[0] is not None]
            counts = np.zeros((len(frames), len(rows) + 1), dtype=np.int64)
            counts[:, offloaded] = miss_counts[:, : len(offloaded), 0]
            counts[:, -1] = counts[:, :-1].sum(axis=1)
            miss_counts = counts
        CacheFeedbackManager._validate_miss_counts(miss_counts)
        if native is not None and cohort_rows is None:
            result = native.commit(frames, host, miss_counts, stats, traffic, protect, masks=masks)
            if result is not None:
                return result
            native.clear()
        jobs = []
        for layer, (rows, offsets) in enumerate(frames):
            for index, row in enumerate(rows):
                lru, capacity = row[:2]
                if lru is None:
                    if miss_counts is not None and miss_counts[layer, index] != 0:
                        raise RuntimeError("KVAF resident row emitted a historical Get")
                    continue
                values = host[layer, offsets[index] : offsets[index + 1]].reshape(-1)
                minimum = int(values.min(initial=0))
                if minimum < -1 or int(values.max(initial=-1)) >= capacity:
                    raise ValueError("LIDU feedback points outside request HBM slots")
                # The worker owns the D2H buffer through commit. Only copy rows with padding.
                if minimum < 0:
                    values = values[values >= 0]
                jobs.append((lru, values, row[2:], layer, index))
        # Validate the complete frame before changing any LRU chain.
        references = (
            np.zeros((len(frames), len(frames[0][0])), dtype=np.int64)
            if stats is not None and miss_counts is not None
            else None
        )
        for lru, values, resize, layer, index in jobs:
            if resize and not (lru.active == resize[0] == resize[1]):
                lru.resize(*resize)  # FIFO worker exclusively owns native-mode LRU.
            if references is not None:
                lru.unique[0] = 0  # commit() may early-return for an ABC-only row.
            lru.commit(values)
            if references is not None:
                references[layer, index] = lru.unique[0]
            lru.hot_snapshot = (lru.slots[0].copy(), lru.bitmap[0].copy())
        if references is not None:
            stats.record(
                miss_counts[:, : references.shape[1]],
                references,
                get_counts=miss_counts[:, -1],
                ddr_fetch=traffic,
                **({"cohort_rows": cohort_rows} if cohort_rows is not None else {}),
            )
        accesses = sum(values.size for _, values, _, _, _ in jobs)
        misses = 0 if miss_counts is None else int(miss_counts[:, -1].sum())
        return accesses if miss_counts is None else (accesses, misses)

    def release(self, req_id):
        self.wait_pending()
        if self.native_lru is not None:
            self.native_lru.clear()
        if self.lru_upload is not None and req_id in self.policy.owners:
            self.lru_upload.discard(self.policy.owners[req_id])
        self.policy.release(req_id)
        self.generation += 1  # Reject feedback captured before the release.
        for index in range(len(self.groups)):
            self.owners.pop((req_id, index), None)
        # Drop borrowed map references so finished requests cannot be consumed.
        self._feedback_bindings = None
        for inputs in self.groups:
            inputs.request_ids, inputs.rows = (), ()
            inputs.query_offsets = np.zeros(1, dtype=np.int32)

    def close(self):
        try:
            if self.policy is not None:
                pending = self.policy._join_prefetch()
                if pending is not None:
                    pending[-1].synchronize()  # Drain before destroying the native runtime.
                self.policy.shared_plan = None
            self.wait_pending()
            if self.policy is not None:
                self.writer.check_aicpu_status()
        finally:
            self.executor.shutdown(wait=True)
            if self.lru_upload is not None:
                self.lru_upload.close()
                self._log_refreshes()
            self.miss_stats.flush()
            if self.lru_skipped_full or self.lru_skipped_old:
                logger.info(
                    "KVAF LRU feedback %s skipped_full=%d skipped_old=%d",
                    self.log_context,
                    self.lru_skipped_full,
                    self.lru_skipped_old,
                )
