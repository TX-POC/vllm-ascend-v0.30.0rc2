# SPDX-License-Identifier: Apache-2.0
"""Worker-only C8 Backend for the explicitly selected PD path.

One model layer owns one DDR group with geometry (656, 128). The existing
directory and Get implementation use that geometry without four-layer token
interleaving. Import this only from an enabled PD Worker/Runner extension.
"""

from threading import RLock
from types import SimpleNamespace

import torch

from ..adapter import NativeCacheAdapter
from ..cache_policy import KVCachePolicy
from ..layout import BLOCK_SIZE, HISTORY, MAX_QUERIES, NATIVE_SLOT_CAPACITY, TAIL, TOKEN_BYTES, TOPK
from ..state import DeviceCacheState
from ..transfer import get_tokens
from .config import D_MTP_WIDTHS


class PDCachePolicy(KVCachePolicy):
    # D has no local Prefix archive. Preserve resident data in its HBM pages
    # until request teardown; a preempted resident request recomputes.
    archive_resident = False

    def __init__(
        self,
        pool,
        max_tokens,
        max_model_len,
        *,
        native,
        hot_tokens,
        query_width,
        descriptor_slots,
        num_spec_tokens=0,
        resident_threshold=0,
        tail_tokens=TAIL,
        put_interval_steps=1,
    ):
        super().__init__(
            pool,
            max_tokens,
            max_model_len,
            native=native,
            group_sizes=(1,) * len(pool.names),
            hot_tokens=hot_tokens,
            tail_tokens=tail_tokens,
            put_interval_steps=put_interval_steps,
            query_width=query_width,
            descriptor_slots=descriptor_slots,
            resident_threshold=resident_threshold,
            spec_tokens=num_spec_tokens,
            defer_target_pool=bool(resident_threshold),
        )
        self._received_tails = {}
        self._abc_states = {}
        self.diagnostics = None
        self.receive_slots = {}
        self.receive_blocks = {}
        self._receive_lock = RLock()
        self._receive_free = list(reversed(range(pool.max_requests - 1)))

    def reserve_receive(self, req_id, blocks=None):
        with self._receive_lock:
            bindings = tuple((layer, block) for layer, block in (blocks or {}).items())
            if any(key in self.receive_blocks and self.receive_blocks[key][0] != req_id for key in bindings):
                raise RuntimeError("native tail block is still owned by another PD receive")
            if req_id not in self.receive_slots:
                if not self._receive_free:
                    raise RuntimeError("PD ordinary tail receive capacity exhausted")
                self.receive_slots[req_id] = self._receive_free.pop()
            for key in bindings:
                self.receive_blocks[key] = (req_id, self.receive_slots[req_id])
            return self.receive_slots[req_id]

    def receive_slot_for(self, req_id, layer, native_block):
        with self._receive_lock:
            owner, slot = self.receive_blocks[layer, native_block]
            if owner != req_id:
                raise ValueError("ordinary receive block belongs to another request")
            return slot

    def bind(self, manager):
        names = tuple(layer.layout.layer_names for layer in manager.writer.groups)
        if names != tuple((name,) for name in self.pool.names):
            raise ValueError("PD requires one distinct Target layer per DDR group in pool order")
        super().bind(manager)
        runtime = self.writer.decode_prefetch_runtime
        if runtime is not None:
            # Warm the configured follower execution before ACLGraph capture
            # or accepting requests. No KV page is read for a zero count.
            get_tokens(
                runtime,
                self.addresses.view(-1),
                self.valid.view(-1),
                self.indices,
                self.offsets,
                self.context_count,
                self.output_indices,
                self.get_outputs[0],
                synchronize=True,
            )

    @torch.inference_mode()
    def verify_resident_lidu(self):
        # Exercise the actual loaded kernel before graph capture. The old
        # KVIP LIDU reports an invalid row for the resident input contract.
        if not self.pool.on_npu:
            return
        entries, ends = self.inputs["entries"], self.inputs["query_ends"]
        counts = self.inputs["miss_counts"][0, :2]
        entries[0] = -1
        ends[0] = 1
        counts.fill_(-1)
        try:
            NativeCacheAdapter.run(
                self,
                0,
                torch.zeros((1, 1, TOPK), dtype=torch.int32, device=self.pool.device),
                SimpleNamespace(num_prefills=0, cum_query_lens=ends[:1]),
                plan_row=0,
            )
            if counts.tolist() != [0, 0]:
                raise RuntimeError("PD resident pages require the resident-row LIDU from the release KVIP build")
        finally:
            entries[0] = self.pool.max_requests
            ends[0] = 0

    def bind_received_tail(self, req_id, layer_name, tensor, tokens):
        """Retain a completed ordinary HBM receive; do not preload Hot here.

        The caller owns the DMA completion proof and request generation. The
        native compute preparation installs the tail before last-token replay
        or Decode. The source remains alive until request release, also
        allowing stream-ordered asynchronous copies on the worker stream.
        """
        if type(tokens) is not int or tokens < 0:
            raise ValueError("invalid received token length")
        tail = tokens % BLOCK_SIZE
        if not tail:
            raise ValueError("a complete-block prompt has no main KV tail")
        if layer_name not in self.pool.indices or req_id not in self.writer.requests:
            raise ValueError("tail has no existing request/layer owner")
        index = self.pool.indices[layer_name]
        state = self.writer.requests[req_id][index]
        if len(state.keys) != tokens // BLOCK_SIZE or len(state.addresses) != len(state.keys):
            raise ValueError("publish all complete main blocks before binding the tail")
        if (
            tensor.device != self.pool.device
            or not tensor.is_contiguous()
            or not tail * TOKEN_BYTES <= tensor.numel() * tensor.element_size() <= BLOCK_SIZE * TOKEN_BYTES
        ):
            raise ValueError("tail must be a contiguous receive on the Backend device with valid C8 bytes")
        key = (req_id, index)
        if key in self._received_tails:
            raise ValueError("tail already bound; do not replace live receive storage")
        self._received_tails[key] = (state, tensor, tokens)

    def prepare(self, manager, *, decode, padded_requests):
        frame = manager.groups[0]
        for row, req_id in enumerate(frame.request_ids):
            if req_id not in self.receive_slots:
                continue
            if req_id not in self.owners:
                self.owners[req_id] = self.free.pop()
                self.addresses[self.owners[req_id]].zero_()
                self.valid[self.owners[req_id]].zero_()
            owner = self.owners[req_id]
            binding = self._hbm_binding(req_id)
            resident = binding is not None and binding[0]
            for layer, inputs in enumerate(manager.groups):
                state = inputs.rows[row].state
                if self._abc_states.get((req_id, layer)) is state:
                    continue
                tokens = self.requests[req_id].num_prompt_tokens
                committed = tokens // BLOCK_SIZE * BLOCK_SIZE
                if resident:
                    self._seed(layer, owner, state, 0, committed, req_id=req_id)
                if committed != tokens:
                    self._import_received_tail(req_id, layer, state, committed, tokens, resident=resident)
                elif not resident and state.progress.computed_tokens < tokens:
                    # Native PD replays the final prompt token. For an aligned
                    # prompt its preceding partial page lives in committed DDR.
                    end = state.progress.computed_tokens
                    self._seed_replay_prefix(req_id, layer, state, end // BLOCK_SIZE * BLOCK_SIZE, end)
                self._abc_states[req_id, layer] = state
            if resident:
                self.resident_ready.add(req_id)
        super().prepare(manager, decode=decode, padded_requests=padded_requests)
        # Native local recomputation after preemption owns its new ABC state.
        for req_id, plan in self.plans.items():
            if not plan.decode:
                for layer, state in enumerate(self.writer.requests[req_id]):
                    self._abc_states[req_id, layer] = state

    def _init_prefill_hot_pages(self, plan, groups, row):
        # Last-token replay already reads the full DDR history for attention.
        # Warm each singleton layer from that stream instead of a blocking Get
        # in prepare. A direct Decode or local recompute keeps the normal seed.
        if (
            plan.request in self.receive_slots
            and plan.start == plan.prompt_end - 1
            and plan.start >= BLOCK_SIZE
            and all(len(group.rows[row].state.addresses) >= plan.start // BLOCK_SIZE for group in groups)
        ):
            plan.replay_layers = set()
            return
        super()._init_prefill_hot_pages(plan, groups, row)

    def _read_prefill_history(self, plan, layer, history, context):
        super()._read_prefill_history(plan, layer, history, context)
        if not hasattr(plan, "replay_layers"):
            return
        first = self._warm_start(plan, layer)
        rows = context.view(-1, TOKEN_BYTES)
        if self.resident_threshold:
            self._copy_prefill_window(plan, first, first, history, layer, history_rows=rows)
        else:
            base = plan.owner * self.slot_capacity
            self.hbm.layer_rows[layer][base : base + history - first].copy_(rows[first:history])
        plan.replay_layers.add(layer)
        # Do not expose uninitialized rows if a forward skips a layer.
        if len(plan.replay_layers) == len(self.group_sizes):
            earliest = min(self._warm_start(plan, i) for i in self.plan_layers)
            self.prefill_hot_ranges[plan.request] = (earliest, history)

    def publish(self, req_id, tokens):
        # The receiver already published complete prompt pages, including an
        # aligned final page. An empty Put would drain unrelated Decode work.
        if req_id in self.receive_slots and all(
            len(state.addresses) * BLOCK_SIZE >= tokens for state in self.writer.requests[req_id]
        ):
            return
        super().publish(req_id, tokens)

    def _seed_replay_prefix(self, req_id, layer, state, start, end):
        if start == end:
            return
        runtime = self._prefill_runtime(self.writer.groups[layer].runtime_key)
        handle = runtime.prepare_access_table(state.keys)
        try:
            table = runtime.access_table_view(handle, device="npu")
            destinations = self.context_destinations[start:end] - start
            slot = self._hbm_slot(req_id, self.tail_start + start % self.tail_tokens)
            destinations = destinations + (slot + self.get_output_lanes[layer])
            get_tokens(
                runtime,
                table,
                self.context_indices[start:end],
                self.context_offsets_by_width[1][start:end],
                torch.tensor([end - start], dtype=torch.int32, device=self.pool.device),
                destinations,
                self.get_outputs[layer],
                synchronize=True,
            )
            if self.diagnostics:
                if self.diagnostics.active(req_id):
                    self.diagnostics.emit(
                        "ABC_REPLAY_DDR",
                        (req_id, layer),
                        request=req_id,
                        layer=layer,
                        start=start,
                        end=end,
                        bytes=(end - start) * TOKEN_BYTES,
                        operator="batch_get",
                        directory_pages=len(state.keys),
                    )
        finally:
            runtime.release_access_table(handle)

    def _restore_first_decode_tail(self, layer, req_id, state, start, end):
        if start != end:
            self._import_received_tail(req_id, layer, state, start, end, resident=False)

    def _import_received_tail(self, req_id, layer, state, start, end, *, resident):
        if self._abc_states.get((req_id, layer)) is state:
            return  # Native replay/Decode has continued writing this ABC ring.
        received = self._received_tails.get((req_id, layer))
        if (
            received is None
            or received[0] is not state
            or received[2] != end
            or start != end // BLOCK_SIZE * BLOCK_SIZE
        ):
            raise RuntimeError("first Decode requires the matching completed PD tail")
        # Hot/ABC addressing is confined to this Backend, at computation time.
        # Both start and the ABC ring size are block aligned. This partial
        # page cannot wrap around the end of the ring.
        position = start if resident else self.tail_start + start % self.tail_tokens
        first = self._hbm_slot(req_id, position)
        source = received[1].view(torch.int8).reshape(-1)[: (end - start) * TOKEN_BYTES]
        self.hot[layer].view(-1, TOKEN_BYTES)[first : first + end - start].copy_(source.view(-1, TOKEN_BYTES))
        if self.diagnostics and self.diagnostics.active(req_id):
            fields = dict(request=req_id, layer=layer, start=start, end=end, bytes=(end - start) * TOKEN_BYTES)
            self.diagnostics.emit("ABC_IMPORT", (req_id, layer), **fields, status="DONE")
            if self.diagnostics.verify:
                expected = self.diagnostics.hashes(source, (0,), ((end - start) * TOKEN_BYTES,))
                actual = self.diagnostics.hashes(
                    self.hot[layer], (first * TOKEN_BYTES,), ((end - start) * TOKEN_BYTES,)
                )
                self.diagnostics.compare(
                    expected, actual, (req_id, layer, "abc"), path="ordinary_tail_to_ABC", **fields
                )
        self._abc_states[req_id, layer] = state

    def _copy_slots(self, source, destination, count):
        super()._copy_slots(source, destination, count)
        if self.diagnostics is None or not count:
            return
        row = source if source < self.stage_start else destination
        owner = row // self.slot_capacity
        req_id = next((req for req, index in self.owners.items() if index == owner), None)
        if not self.diagnostics.active(req_id):
            return
        direction = "ABC_TO_STAGE" if source < self.stage_start else "STAGE_TO_ABC"
        for layer, tensor in enumerate(self.hot):
            key = (req_id, layer, direction)
            if not self.diagnostics.fresh("copy_check", key):
                continue
            self.diagnostics.emit(
                direction,
                key,
                request=req_id,
                layer=layer,
                tokens=count,
                source_slot=source,
                destination_slot=destination,
            )
            if self.diagnostics.verify:
                expected = self.diagnostics.hashes(tensor, (source * TOKEN_BYTES,), (count * TOKEN_BYTES,))
                actual = self.diagnostics.hashes(tensor, (destination * TOKEN_BYTES,), (count * TOKEN_BYTES,))
                self.diagnostics.compare(expected, actual, key, request=req_id, layer=layer, path=direction)

    def attention(self, impl, layer, q, rope, topk, metadata, query_ends, *, full_graph=False, prefetch_allowed=False):
        if self.diagnostics:
            for req_id, plan in self.plans.items():
                if self.diagnostics.active(req_id) and req_id in self.diagnostics.context:
                    self.diagnostics.emit(
                        "SFA_CALL",
                        (req_id, layer, plan.decode),
                        request=req_id,
                        layer=layer,
                        phase="decode" if plan.decode else "prefill_replay",
                        start=plan.start,
                        end=plan.end,
                        operator="DeviceOperator.execute_sparse_flash_attention_process",
                        full_graph=full_graph,
                        cache_dtype=str(self.attention_caches[layer].dtype),
                    )
        result = super().attention(
            impl, layer, q, rope, topk, metadata, query_ends, full_graph=full_graph, prefetch_allowed=prefetch_allowed
        )
        if self.diagnostics:
            for req_id, plan in self.plans.items():
                if self.diagnostics.active(req_id) and req_id in self.diagnostics.context:
                    self.diagnostics.emit(
                        "SFA_DONE",
                        (req_id, layer, plan.decode),
                        request=req_id,
                        layer=layer,
                        phase="decode" if plan.decode else "prefill_replay",
                    )
        return result

    def run(self, layer, topk, metadata, local_layer=0, *, prefetch=False):
        result = super().run(layer, topk, metadata, local_layer, prefetch=prefetch)
        if self.diagnostics and not metadata.num_prefills:
            for req_id in self.plans:
                if self.diagnostics.active(req_id) and req_id in self.diagnostics.context:
                    self.diagnostics.emit(
                        "HOT_GET_SUBMITTED",
                        (req_id, layer),
                        request=req_id,
                        layer=layer,
                        api="batch_get",
                        completion="stream_ordered",
                        miss_count="device_resident",
                        topk_shape=list(topk.shape),
                    )
        return result

    def release(self, req_id):
        # Worker must drain/resolve DMA before invoking the native release path.
        super().release(req_id)
        for key in tuple(self._abc_states):
            if key[0] == req_id:
                del self._abc_states[key]
        for key in tuple(self._received_tails):
            if key[0] == req_id:
                del self._received_tails[key]
        with self._receive_lock:
            slot = self.receive_slots.pop(req_id, None)
            if slot is not None:
                self._receive_free.append(slot)
            for key, (owner, _) in tuple(self.receive_blocks.items()):
                if owner == req_id:
                    self.receive_blocks.pop(key)


def create_decode_cache(
    layer_names,
    max_requests,
    max_tokens,
    max_model_len,
    device,
    *,
    num_spec_tokens=3,
    hot_tokens=HISTORY,
    native=None,
    resident_threshold=0,
    tail_tokens=TAIL,
    put_interval_steps=1,
):
    """Allocate before memory profiling, using the native state/shape budget.

    max_requests excludes the native dummy row. layer_names are actual Target
    owners from resolved cache specs, with draft/indexer-only layers excluded.
    """
    names = tuple(layer_names)
    if not names or len(names) != len(set(names)) or min(max_requests, max_tokens, max_model_len) <= 0:
        raise ValueError("PD requires distinct layer owners and positive cache capacities")
    if type(num_spec_tokens) is not int or num_spec_tokens not in D_MTP_WIDTHS:
        raise ValueError(f"PD Decode requires num_speculative_tokens in {D_MTP_WIDTHS}")
    query_width = 1 + num_spec_tokens
    if native is None:
        from kvip import lidu

        native = lidu
    # The original out-parameter operator uses fixed four-query descriptor
    # slices. A newer KVIP wrapper can publish its capacity and stride.
    query_layout = getattr(native, "pd_query_layout", (MAX_QUERIES, TOPK * MAX_QUERIES))
    if not isinstance(query_layout, tuple) or len(query_layout) != 2:
        raise ValueError("KVIP LIDU pd_query_layout must be (max query width, descriptor slots per request)")
    native_width, descriptor_slots = query_layout
    if (
        type(native_width) is not int
        or native_width < 1
        or type(descriptor_slots) is not int
        or descriptor_slots < native_width * TOPK
    ):
        raise ValueError("invalid KVIP LIDU pd_query_layout (max query width, descriptor slots per request)")
    if query_width > native_width:
        raise ValueError(
            f"PD Decode MTP {num_spec_tokens} requires {query_width} queries per request; "
            f"the loaded KVIP LIDU supports {native_width}"
        )
    min_hot_tokens = max(HISTORY, query_width * TOPK)
    capacities = (hot_tokens,) if isinstance(hot_tokens, int) else tuple(hot_tokens)
    if not isinstance(hot_tokens, int) and len(capacities) != len(names):
        raise ValueError("PD hot_tokens requires one entry per Target layer")
    if min(capacities) < min_hot_tokens or max(capacities) + tail_tokens > NATIVE_SLOT_CAPACITY:
        raise ValueError(
            f"PD Decode MTP {num_spec_tokens} requires hot_tokens in "
            f"[{min_hot_tokens}, {NATIVE_SLOT_CAPACITY - tail_tokens}] for LIDU and the ABC tail"
        )
    tokens = (max_model_len + num_spec_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
    tokens = max(max(TOPK, tokens) + TOPK, max(capacities) + tail_tokens)
    pool = DeviceCacheState(names, max_requests + 1, tokens, device)
    pool.groups = tuple((name,) for name in names)
    pool.policy = PDCachePolicy(
        pool,
        max_tokens,
        max_model_len,
        native=native,
        hot_tokens=hot_tokens,
        query_width=query_width,
        descriptor_slots=descriptor_slots,
        num_spec_tokens=num_spec_tokens,
        resident_threshold=resident_threshold,
        tail_tokens=tail_tokens,
        put_interval_steps=put_interval_steps,
    )
    # Charge the compact ordinary receiver to native profiling, independently
    # of Hot. Runner replaces this reservation with the final layer arenas.
    pool.storage["pd_receive_reservation"] = torch.empty(
        (len(names), max_requests, BLOCK_SIZE, TOKEN_BYTES), dtype=torch.int8, device=device
    )
    return pool
