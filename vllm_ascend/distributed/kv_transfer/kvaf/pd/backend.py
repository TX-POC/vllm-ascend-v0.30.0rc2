# SPDX-License-Identifier: Apache-2.0
"""Worker-only C8 Backend for the explicitly selected PD path.

One model layer owns one DDR group with geometry (656, 128). Only the
compute-side Hot/ABC and staging buffers can interleave Target layers.
"""

import logging
from threading import RLock
from types import SimpleNamespace

import numpy as np
import torch

from ..adapter import NativeCacheAdapter
from ..cache_policy import KVCachePolicy
from ..layout import BLOCK_SIZE, HISTORY, MAX_QUERIES, NATIVE_SLOT_CAPACITY, TAIL, TOKEN_BYTES, TOPK
from ..state import DeviceCacheState
from ..transfer import get_tokens
from .config import D_MTP_WIDTHS
from .decode_metadata import DecodeMetadata, DeltaDecodeMetadata


class PDCachePolicy(KVCachePolicy):
    # D has no local Prefix archive. Preserve resident data in its HBM pages
    # until request teardown; a preempted resident request recomputes.
    archive_resident = False
    # Keep one registered output base per shared allocation for both Get
    # streams. The destination slot selects the layer, never a shifted MR.
    share_get_registration = True
    # An offloaded PD prompt already has a remote directory. Fixed slots
    # should fetch its TopK on demand instead of re-reading the hot window.
    warm_fixed_slots = False

    @staticmethod
    def _staging_tokens(max_tokens, max_requests):
        # Each real replay can carry a partial history page and leave another
        # partial page unused after alignment. Owner row zero is a guard.
        staging_bound = max_tokens + 2 * (BLOCK_SIZE - 1) * (max_requests - 1)
        return staging_bound // BLOCK_SIZE * BLOCK_SIZE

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
        fused_history=0,
        num_spec_tokens=0,
        resident_threshold=0,
        tail_tokens=TAIL,
        put_interval_steps=1,
        first_token_sparse_get=False,
        optimize_replay_graph=False,
        optimize_resident_replay_graph=False,
        optimize_short_resident_replay=False,
        optimize_replay_directory=False,
        optimize_decode_metadata=False,
        optimize_decode_metadata_delta=False,
        optimize_decode_incremental=False,
        optimize_mtp_replay_launch=False,
        optimize_mtp_continuity=False,
    ):
        if optimize_decode_metadata:
            metadata = DeltaDecodeMetadata if optimize_decode_metadata_delta else DecodeMetadata
            self.decode_metadata = metadata(incremental=optimize_decode_incremental)
        super().__init__(
            pool,
            max_tokens,
            max_model_len,
            native=native,
            group_sizes=(1,) * len(pool.names),
            hbm_groups=pool.hbm_groups,
            hot_tokens=hot_tokens,
            fused_history=fused_history,
            tail_tokens=tail_tokens,
            put_interval_steps=put_interval_steps,
            # V2 writes all four output rows, including inactive MTP lanes.
            query_width=MAX_QUERIES if fused_history else query_width,
            descriptor_slots=descriptor_slots,
            resident_threshold=resident_threshold,
            spec_tokens=num_spec_tokens,
            defer_target_pool=bool(resident_threshold),
        )
        self.query_width = query_width
        self._received_tails = {}
        self._abc_states = {}
        self._resident_prompts = {}
        self.optimize_resident_replay_graph = optimize_resident_replay_graph
        self.optimize_short_resident_replay = optimize_short_resident_replay
        self.diagnostics = None
        self.receive_slots = {}
        self.receive_blocks = {}
        self._receive_lock = RLock()
        self._receive_free = list(reversed(range(pool.max_requests - 1)))
        self.first_token_sparse_get = first_token_sparse_get
        self.first_token_padding = {}
        self.optimize_mtp_replay_launch = optimize_mtp_replay_launch
        self.optimize_mtp_continuity = optimize_mtp_continuity
        self._replay_directories = None
        if optimize_replay_directory:
            # A native delta carries three int64 values (index, address,
            # old mapping). Use dense rows only if they transfer fewer bytes.
            delta_bytes = 3 * self.addresses.element_size()
            row_bytes = self.qcap * (self.addresses.element_size() + self.valid.element_size())
            self._dense_min_pages = row_bytes // delta_bytes + 1
            # Use the native input ring and its completion events. Owner zero
            # is the graph guard and never receives a request directory.
            self._replay_directories = tuple(
                (
                    torch.empty_like(self.addresses[1:], device="cpu", pin_memory=pool.on_npu),
                    torch.empty_like(self.valid[1:], device="cpu", pin_memory=pool.on_npu),
                )
                for _ in self.transfer_host
            )
        self._replay_query_count = 0
        self._dummy_masked_turn = 0
        # LIFetchV2 already receives query_valid and query_lengths in its
        # graph inputs. Only BatchGet needs a static TopK selection node.
        self._graph_replay_mask = optimize_replay_graph and not fused_history
        if first_token_sparse_get:
            self._replay_mask = torch.empty(self.max_queries, dtype=torch.bool, device=pool.device)
            self._replay_topk = torch.empty((self.max_queries, TOPK), dtype=torch.int32, device=pool.device)
            self._replay_tokens = torch.empty(self.max_queries, dtype=torch.int32, device=pool.device)
            if self._graph_replay_mask:
                self._replay_mask.zero_()
                self._replay_tokens.fill_(-1)

    def mask_dummy_cache_inputs(self):
        """Restore captured padding rows before a dummy can read a retired directory."""
        if self.turn == self._dummy_masked_turn:
            return
        # Native dummy slot_mapping does not cover KVAF's graph inputs.
        # Restore the complete LIDU padding tuple and mask every ABC view
        # in place on the worker stream. A real prepare advances turn.
        self.uploaded_budgets = self.uploaded_query_layout = self.fused_layout = None
        self.inputs["entries"].fill_(self.pool.max_requests)
        self.inputs["query_ends"].zero_()
        self.inputs["budgets"].zero_()
        self.inputs["lengths"].zero_()
        self.inputs["logical"].fill_(1)
        self.query_bases.fill_(1)
        self.all_writes.fill_(-1)
        for writes in self.group_writes.values():
            writes.fill_(-1)
        if self.decode_metadata is not None:
            self.decode_metadata.clear()
        if self._graph_replay_mask and self._replay_query_count:
            self._replay_mask.zero_()
        self._replay_query_count = 0
        self.replay_rows = self.sparse_replay_pages = None
        if self.optimize_mtp_replay_launch:
            self._mtp_replay_batch = None
        self._dummy_masked_turn = self.turn

    def bind_index_owners(self, forward_context):
        """Use the checkpoint's actual TopK runs, including partial groups.

        PD gives every Target layer its own DDR table. Only the computing
        indexer can launch V2. Followers consume its descriptors on their own
        tables, even when next-layer prefetch is disabled.
        """
        indexed = [(i, forward_context[name].impl) for i, name in enumerate(self.pool.names)]
        owner = None
        for layer, impl in indexed:
            if not impl.skip_topk:
                if not impl.runtime_has_indexer or impl.indexer.topk_tokens != TOPK:
                    raise ValueError(f"LIFetchV2 needs a computing TopK-{TOPK} indexer at {self.pool.names[layer]}")
                impl.kvaf_index_owner = None
                owner = layer
            if owner is None or self.hbm.strides[layer] != self.hbm.strides[owner]:
                raise ValueError(f"Invalid LIFetchV2 shared index layout at {self.pool.names[layer]}")
            if layer != owner:
                leader = indexed[owner][1]
                leader.kvaf_index_owner = impl.kvaf_index_owner = leader
        return indexed

    def bind_fused_decode(self, config):
        super().bind_fused_decode(config)
        # KVIP registers the computing indexers. Bind the independent
        # follower outputs on the same stream before graph capture.
        lease = self.writer.runtimes[TOKEN_BYTES, BLOCK_SIZE].lease
        for layer, owner in enumerate(self.plan_owners):
            if layer != owner:
                lease.register_output(self.get_outputs[layer])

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

    def can_receive_replay_tail(self, req_id: str, tokens: int) -> bool:
        """Only offloaded prompts ending on a complete page need a replay prefix."""
        if tokens <= 0 or tokens % BLOCK_SIZE:
            return False
        binding = self._hbm_binding(req_id)
        if binding is None:
            return not self.resident_threshold
        return not binding[0]

    def resident_receive_pages(self, req_id: str, tokens: int) -> tuple[int, ...]:
        """Snapshot scheduler ownership before granting any remote writes."""
        binding = self._hbm_binding(req_id)
        if binding is None:
            raise ValueError("missing Target HBM reservation for PD receive")
        resident, pages = binding
        if not resident:
            return ()
        if (
            type(tokens) is not int
            or not 0 < tokens <= self.resident_threshold
            or type(pages) is not tuple
            or len(pages) * BLOCK_SIZE < tokens
            or len(set(pages)) != len(pages)
            or any(type(page) is not int or not 0 < page < self.stage_start // BLOCK_SIZE for page in pages)
        ):
            raise ValueError("invalid resident prompt length or Target HBM pages")
        return pages

    def bind_received_resident(self, req_id: str, tokens: int, pages: tuple[int, ...]) -> None:
        """Publish a complete prompt already written into its final Target pages.

        The receiver holds Runtime and verifies generation and DMA completion
        before this call. Reuse the layer state identities checked by prepare()
        so replay skips both DDR seeding and the ordinary tail copy. Release
        retires these identities even if the request never enters Decode.
        """
        if (
            req_id not in self.receive_slots
            or req_id not in self.writer.receiving
            or not pages
            or self.resident_receive_pages(req_id, tokens) != pages
        ):
            raise ValueError("resident receive no longer owns its Target HBM reservation")
        states = self.writer.requests.get(req_id)
        if states is None or len(states) != len(self.pool.names):
            raise ValueError("resident receive requires one live state per Target layer")
        for layer, state in enumerate(states):
            key = (req_id, layer)
            if state.keys or state.addresses or state.reserved or state.block_ids:
                raise ValueError("resident receive cannot share Target KV with DDR")
            if key in self._received_tails or key in self._abc_states:
                raise ValueError("resident receive cannot replace live Target KV")
        for layer, state in enumerate(states):
            self._abc_states[req_id, layer] = state
        if self.optimize_resident_replay_graph:
            self._resident_prompts[req_id] = tokens, pages

    def bind_received_tail(self, req_id, layer_name, tensor, tokens, *, replay=False):
        """Retain a completed ordinary HBM receive; do not preload Hot here.

        The caller owns the DMA completion proof and request generation. The
        native compute preparation installs the tail before last-token replay
        or Decode. The source remains alive until request release, also
        allowing stream-ordered asynchronous copies on the worker stream.
        """
        if type(tokens) is not int or tokens < 0:
            raise ValueError("invalid received token length")
        if replay and (not tokens or tokens % BLOCK_SIZE):
            raise ValueError("a replay prefix requires an aligned nonempty prompt")
        # The complete page still belongs to the committed DDR directory.
        # Only the rows preceding the final query belong in the ABC ring.
        end = tokens - 1 if replay else tokens
        tail = end % BLOCK_SIZE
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
        self._received_tails[key] = (state, tensor, end)

    def prepare(self, manager, *, decode, padded_requests):
        frame = manager.groups[0]
        replay_pages = {} if self.first_token_sparse_get else None
        # The previous ordinary step already installed every received tail
        # for the same owner and layer states. New rows take the full path.
        reuse = self.decode_metadata is not None and self.decode_metadata.reuse
        resident_replays = None
        if not reuse:
            resident_replays = self._prepare_received_rows(manager, frame, replay_pages, decode)
        super().prepare(
            manager,
            decode=decode,
            padded_requests=padded_requests,
            replay_pages=replay_pages,
            resident_replays=resident_replays,
        )
        if self._graph_replay_mask and self._replay_query_count:
            # A failed/abandoned forward may not have submitted feedback.
            self._replay_mask.zero_()
        self._replay_query_count = 0
        if self.replay_rows and self.first_token_padding and not self.indexer_selectors:
            self._prepare_replay_mask(self.replay_rows)
        # Native local recomputation after preemption owns its new ABC state.
        for req_id, plan in self.plans.items():
            if not plan.decode:
                for layer, state in enumerate(self.writer.requests[req_id]):
                    self._abc_states[req_id, layer] = state

    def _prepare_received_rows(self, manager, frame, replay_pages, decode):
        resident_replays = None
        retained = self.decode_metadata.retained if self.decode_metadata is not None else None
        for row, req_id in enumerate(frame.request_ids):
            if req_id not in self.receive_slots or (retained and req_id in retained):
                continue
            if req_id not in self.owners:
                self.owners[req_id] = self.free.pop()
                self.addresses[self.owners[req_id]].zero_()
                self.valid[self.owners[req_id]].zero_()
            owner = self.owners[req_id]
            binding = self._hbm_binding(req_id)
            resident = binding is not None and binding[0]
            tokens = self.requests[req_id].num_prompt_tokens
            committed = tokens // BLOCK_SIZE * BLOCK_SIZE
            start = frame.rows[row].state.progress.computed_tokens
            queries = frame.query_offsets[row + 1] - frame.query_offsets[row]
            # Resident rows use their final HBM pages. Only the native FULL
            # dispatch may promote them, and they never own a replay DDR prefix.
            if resident and decode and self.optimize_resident_replay_graph and start == tokens - 1:
                if queries != self.query_width or not self.can_graph_decode(req_id):
                    raise RuntimeError(f"PD resident replay lost its Decode binding for {req_id!r}")
                if resident_replays is None:
                    resident_replays = set()
                resident_replays.add(req_id)
            if (
                replay_pages is not None
                and not resident
                and start == tokens - 1
                and start >= TOPK
                and 1 <= queries <= self.query_width
            ):
                if req_id in self.writer.receiving or any(
                    len(state.addresses) != committed // BLOCK_SIZE for state in self.writer.requests[req_id]
                ):
                    raise RuntimeError(f"PD sparse first token requires completed prompt KV for {req_id!r}")
                # The last prompt query writes into ABC even when its page
                # already exists in DDR. Publish only the prefix before ABC.
                replay_pages[req_id] = start // BLOCK_SIZE
                if binding is not None:
                    self.prefill_hot_ranges.setdefault(req_id, (0, 0))
            for layer, inputs in enumerate(manager.groups):
                state = inputs.rows[row].state
                if self._abc_states.get((req_id, layer)) is state:
                    continue
                if resident:
                    self._seed(layer, owner, state, 0, committed, req_id=req_id)
                if committed != tokens:
                    self._import_received_tail(req_id, layer, state, committed, tokens, resident=resident)
                elif not resident and state.progress.computed_tokens < tokens:
                    # The optional Push covers exactly one last-token replay.
                    # Other recovery positions still use committed DDR.
                    end = state.progress.computed_tokens
                    base = end // BLOCK_SIZE * BLOCK_SIZE
                    if end == tokens - 1 and (req_id, layer) in self._received_tails:
                        self._import_received_tail(req_id, layer, state, base, end, resident=False)
                        if layer == 0 and not getattr(self, "_logged_replay_tail", False):
                            self._logged_replay_tail = True
                            logging.getLogger("vllm").info(
                                "KVAF PD replay tail HBM import submitted: prompt_tokens=%d prefix_tokens=%d",
                                tokens,
                                end - base,
                            )
                    else:
                        self._seed_replay_prefix(req_id, layer, state, base, end)
                self._abc_states[req_id, layer] = state
            if resident:
                self.resident_ready.add(req_id)
        return resident_replays

    def align_decode_writes(self, positions, *, slots_aligned=False):
        super().align_decode_writes(positions, slots_aligned=slots_aligned)
        if self.decode_metadata is not None:
            self.decode_metadata.aligned(self)

    def _publish_page_updates(self, ring):
        if self.decode_metadata is not None and self.decode_metadata.directory_current and not self.sparse_replay_pages:
            return
        if self._replay_directories is not None and self.sparse_replay_pages:
            for req_id, pages in self.sparse_replay_pages.items():
                if pages < self._dense_min_pages:
                    continue
                states = self.writer.requests[req_id]
                owner = self.owners[req_id]
                if not 0 < owner < self.pool.max_requests or pages > self.qcap or len(states) != len(self.group_sizes):
                    raise RuntimeError(f"Invalid PD replay directory for {req_id!r}: owner={owner} pages={pages}")
                keys = [(req_id, layer) for layer in range(len(states))]
                if any(key in self.published_pages or key in self.page_clear_rows for key in keys):
                    continue
                with torch.profiler.record_function("kvaf: replay_directory_upload"):
                    self._upload_replay_directory(ring, owner, states, pages)
                self.published_pages.update(dict.fromkeys(keys, pages))
        # Keep the native update path for other rows, subsequent appends
        # and retirement of ABC mappings (including page-aligned replay).
        super()._publish_page_updates(ring)

    def _upload_replay_directory(self, ring, owner, states, pages):
        # prepare() validated the committed directory for every Target layer.
        # The final prompt query belongs to ABC, even on a page boundary.
        addresses, valid = self._replay_directories[ring]
        source = addresses[owner - 1]
        flags = valid[owner - 1]
        values = source.numpy()
        for layer, state in enumerate(states):
            row = state.addresses
            values[layer, :pages] = row if len(row) == pages else row[:pages]
        values[:, pages:] = 0
        mask = flags.numpy()
        mask[:, :pages] = 1
        mask[:, pages:] = 0
        # The caller has waited for done[ring] and records it again after
        # all uploads. Keep graph addresses and compute-stream order intact.
        self.addresses[owner].copy_(source, non_blocking=self.pool.on_npu)
        self.valid[owner].copy_(flags, non_blocking=self.pool.on_npu)

    def _prepare_replay_mask(self, replay_rows, inputs=None):
        frame = self.decode_frames[0]
        offsets = frame.query_offsets
        ranges = {}
        for req_id, start, end in zip(frame.request_ids, offsets[:-1], offsets[1:], strict=True):
            padding = self.first_token_padding.get(req_id, 0)
            if req_id in replay_rows and padding and end - start == 1 + padding:
                ranges[req_id] = (int(start) + 1, int(end))
        if not ranges:
            return
        if inputs is not None:
            # V2 runs before SFA sees TopK. Exclude draft placeholders at
            # the query source, keeping the original TND output row mapping.
            # KVIP stably partitions nonresident rows ahead of resident rows.
            decodes = [plan for plan in self.plans.values() if plan.decode]
            if self.resident_threshold:
                decodes.sort(key=lambda plan: plan.resident)
            for row, plan in enumerate(decodes):
                if plan.request in ranges:
                    inputs.query_lengths[row : row + 1].fill_(1)
                    inputs.query_valid.view(-1, MAX_QUERIES)[row, 1:].zero_()
            return
        ring = (self.turn - 1) % 2
        host = self.transfer_host[ring]
        if "replay_tokens" not in host:
            host["replay_tokens"] = torch.empty_like(self._replay_tokens, device="cpu", pin_memory=self.pool.on_npu)
        count = int(frame.query_offsets[-1])
        tokens = host["replay_tokens"][:count]
        tokens.fill_(-1)
        for req_id, (start, end) in ranges.items():
            # The last prompt token is in the resident page table or ABC,
            # outside the evictable hot slots, even on a page boundary.
            tokens[start:end] = int(self.plans[req_id].start)
        self._replay_tokens[:count].copy_(tokens, non_blocking=self.pool.on_npu)
        torch.ge(self._replay_tokens[:count], 0, out=self._replay_mask[:count])
        if self._graph_replay_mask:
            # The existing slot gather maps base 0 to -1 for every member of
            # a shared selection. Base 1 remains reserved for graph padding.
            self.query_bases[:count].masked_fill_(self._replay_mask[:count, None, None], 0)
        if self.pool.on_npu:
            self.done[ring].record(torch.npu.current_stream(self.pool.device))
        self._replay_query_count = count

    def _seed_replay_prefix(self, req_id, layer, state, start, end):
        if start == end:
            return
        runtime = self._prefill_runtime(self.writer.groups[layer].runtime_key)
        handle = runtime.prepare_access_table(state.keys)
        try:
            table = runtime.access_table_view(handle, device="npu")
            destinations = self.context_destinations[start:end] - start
            destinations = destinations + self._hbm_slot(req_id, self.tail_start + start % self.tail_tokens)
            if self.hbm.strides[layer] > 1 or self.get_output_lanes[layer]:
                destinations.mul_(self.hbm.strides[layer]).add_(self.get_output_lanes[layer])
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
        self.hbm.layer_rows[layer][first : first + end - start].copy_(source.view(-1, TOKEN_BYTES))
        if self.diagnostics and self.diagnostics.active(req_id):
            fields = dict(request=req_id, layer=layer, start=start, end=end, bytes=(end - start) * TOKEN_BYTES)
            self.diagnostics.emit("ABC_IMPORT", (req_id, layer), **fields, status="DONE")
            if self.diagnostics.verify:
                expected = self.diagnostics.hashes(source, (0,), ((end - start) * TOKEN_BYTES,))
                actual = self._hash_rows(layer, first, end - start)
                self.diagnostics.compare(
                    expected, actual, (req_id, layer, "abc"), path="ordinary_tail_to_ABC", **fields
                )
        self._abc_states[req_id, layer] = state

    def _hash_rows(self, layer, first, count):
        # Slice the lane before flattening, including for a non-contiguous view.
        rows = self.hbm.layer_rows[layer][first : first + count]
        return self.diagnostics.hashes(rows, (0,), (int(count) * TOKEN_BYTES,))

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
        for layer in range(len(self.hot)):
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
                expected = self._hash_rows(layer, source, count)
                actual = self._hash_rows(layer, destination, count)
                self.diagnostics.compare(expected, actual, key, request=req_id, layer=layer, path=direction)

    def bind_second_layer_prefetch(self, indexed_impls, *, enabled):
        super().bind_second_layer_prefetch(indexed_impls, enabled=enabled)
        if self._graph_replay_mask:
            # Only followers can prefetch without writing the owner's scratch.
            # Keep the final member's incoming prefetch even with no successor.
            self.prefetch_targets = {
                layer: target
                for layer, target in self.prefetch_targets.items()
                if self.plan_owners[target] == self.plan_owners[layer]
            }

    def attention(self, impl, layer, q, rope, topk, metadata, query_ends, *, full_graph=False, prefetch_allowed=False):
        replays = self.replay_rows or ()
        if self.diagnostics:
            for req_id, plan in self.plans.items():
                if self.diagnostics.active(req_id) and req_id in self.diagnostics.context:
                    phase = "decode" if plan.decode and req_id not in replays else "prefill_replay"
                    self.diagnostics.emit(
                        "SFA_CALL",
                        (req_id, layer, phase),
                        request=req_id,
                        layer=layer,
                        phase=phase,
                        sparse_replay=req_id in (self.sparse_replay_pages or ()),
                        resident_replay=plan.resident and req_id in replays,
                        start=plan.start,
                        end=plan.end,
                        operator="DeviceOperator.execute_sparse_flash_attention_process",
                        full_graph=full_graph,
                        cache_dtype=str(self.attention_caches[layer].dtype),
                    )
        result = super().attention(
            impl,
            layer,
            q,
            rope,
            topk,
            metadata,
            query_ends,
            full_graph=full_graph,
            prefetch_allowed=prefetch_allowed and not replays,
        )
        if self.diagnostics:
            for req_id, plan in self.plans.items():
                if self.diagnostics.active(req_id) and req_id in self.diagnostics.context:
                    phase = "decode" if plan.decode and req_id not in replays else "prefill_replay"
                    self.diagnostics.emit(
                        "SFA_DONE",
                        (req_id, layer, phase),
                        request=req_id,
                        layer=layer,
                        phase=phase,
                    )
        return result

    def run(self, layer, topk, metadata, local_layer=0, *, prefetch=False):
        count = self._replay_query_count
        if self._graph_replay_mask:
            # Capture at the graph's padded shape, including during warmup
            # when no request is present. The mask is an input on every replay.
            count = 0 if metadata.num_prefills else topk.shape[0]
        if count and self.plan_owners[layer] == layer:
            # LIDU validates every token in a scheduled query, including MTP
            # placeholders. Preserve query offsets and the indexer's real TopK.
            mask = self._replay_mask[:count, None]
            masked = self._replay_topk[:count]
            torch.where(mask, self._replay_tokens[:count, None], topk.view_as(masked), out=masked)
            topk = masked.view_as(topk)
        result = super().run(layer, topk, metadata, local_layer, prefetch=prefetch)
        if count and not self._graph_replay_mask:
            # Only the owner feeds LRU. Each layer returns its own SFA indices
            # when HBM is interleaved, so mask followers as well.
            if self.plan_owners[layer] == layer:
                self.destinations[layer, :count].masked_fill_(self._replay_mask[:count, None, None], -1)
            result.view(count, TOPK).masked_fill_(self._replay_mask[:count, None], -1)
        if self.diagnostics and not metadata.num_prefills:
            for req_id in self.plans:
                if self.diagnostics.active(req_id) and req_id in self.diagnostics.context:
                    self.diagnostics.emit(
                        "HOT_GET_SUBMITTED",
                        (req_id, layer),
                        request=req_id,
                        layer=layer,
                        api="lifetchv2" if layer in self.indexer_selectors else "batch_get",
                        completion="stream_ordered",
                        miss_count="device_resident",
                        topk_shape=list(topk.shape),
                    )
        return result

    def finish(self, manager):
        if self._graph_replay_mask and self._replay_query_count:
            # Filter feedback once per replay batch, outside the captured
            # layers. Clear every row before a smaller or dummy graph runs.
            count = self._replay_query_count
            self.destinations[:, :count].masked_fill_(self._replay_mask[None, :count, None, None], -1)
            self._replay_mask.zero_()
            self._replay_query_count = 0
        super().finish(manager)

    def release(self, req_id):
        # Worker must drain/resolve DMA before invoking the native release path.
        if self.decode_metadata is not None:
            if self.decode_metadata.delta:
                self.decode_metadata.release(self, req_id)
            else:
                self.decode_metadata.clear()
        super().release(req_id)
        self._resident_prompts.pop(req_id, None)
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


class PDReplayCachePolicy(PDCachePolicy):
    """Optional D replay optimizations. Steady Decode stays on the native policy."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.replay_ends = {}
        self._mtp_replay_batch = None

    def release(self, req_id):
        self._mtp_replay_batch = None
        super().release(req_id)
        self.replay_ends.pop(req_id, None)

    def prepare(self, manager, *, decode, padded_requests):
        if self.optimize_mtp_replay_launch:
            self._mtp_replay_batch = None
        frame = manager.groups[0]
        if self.writer.pending_put_phase == "prefill":
            # Publish the previous chunk's directory before reading its history.
            if not self.writer.pending_put[1].keys().isdisjoint(frame.request_ids):
                self.writer.poll_put(wait=True)
        super().prepare(manager, decode=decode, padded_requests=padded_requests)
        # A first-token replay reaches prepare(decode=True) only after the
        # runner's FULL graph decision. only_decode alone also admits short
        # eager replay. Bind the real row order before sampling changes state.
        if (
            self.optimize_mtp_replay_launch
            and decode
            and self.replay_rows
            and self.only_decode
            and all(plan.stop - plan.begin == self.query_width for plan in self.plans.values())
            and all(
                self.plans[req_id].start == self.requests[req_id].num_computed_tokens and self.can_graph_decode(req_id)
                for req_id in self.replay_rows
            )
        ):
            self._mtp_replay_batch = manager.generation, frame.request_ids

    def take_mtp_replay_rows(self):
        """Consume the Target batch once, before preparing later draft steps."""
        batch, self._mtp_replay_batch = self._mtp_replay_batch, None
        if batch is None or batch[0] != self.writer.feedback.generation:
            return None
        return batch[1]

    def prefill_end(self, req_id):
        return self.replay_ends.get(req_id, self.requests[req_id].num_prompt_tokens)

    def can_graph_decode(self, req_id):
        request = self.requests[req_id]
        start = request.num_computed_tokens
        if start >= max(request.num_prompt_tokens, self.prefill_end(req_id)):
            return True
        # Only a complete remote prompt with native placeholder drafts can
        # reuse the verifier graph. Local preemption replay stays eager.
        binding = self._hbm_binding(req_id)
        if (
            req_id in self.replay_ends
            or start != request.num_prompt_tokens - 1
            or start <= 0
            or self.first_token_padding.get(req_id) != self.query_width - 1
            or req_id not in self.receive_slots
            or req_id in self.writer.receiving
            or (self.resident_threshold and binding is None)
        ):
            return False
        if binding is None or not binding[0]:
            return start >= TOPK
        if not self.optimize_resident_replay_graph or len(binding[1]) * BLOCK_SIZE < start + self.query_width:
            return False
        states = self.writer.requests.get(req_id)
        if not states or len(states) != len(self.pool.names):
            return False
        # Direct Push publishes all layers only after DMA completion. A
        # reservation alone does not prove that these pages contain this KV.
        prompt = self._resident_prompts.get(req_id)
        # LIFetchV2 enumerates all visible keys below TopK and masks the
        # remaining lanes. Require the complete Direct Push receipt even for
        # sub-page prompts, where an empty DDR directory proves nothing.
        if start < TOPK and not (
            self.optimize_short_resident_replay and prompt is not None and self.fused_selectors_by_batch
        ):
            return False
        if prompt is not None:
            return prompt == (request.num_prompt_tokens, binding[1]) and all(
                self._abc_states.get((req_id, i)) is state for i, state in enumerate(states)
            )
        # Without direct Push, prepare() seeds the resident pages from the
        # committed DDR prefix and a matching partial tail on the worker stream.
        pages, tail = divmod(request.num_prompt_tokens, BLOCK_SIZE)
        for i, state in enumerate(states):
            if len(state.addresses) != pages:
                return False
            if tail:
                received = self._received_tails.get((req_id, i))
                if received is None or received[0] is not state or received[2] != request.num_prompt_tokens:
                    return False
        return True

    def _prepare_mixed_attention(self, frame):
        # Build spans once per eager batch. Keep original request/query order
        # and separate the compact Decode tables from the full-batch lengths.
        self.mixed_sfa = []
        plans = tuple(self.plans.values())
        # KVIP selects Prefill rows individually only in a mixed batch.
        mixed_indexer = bool(self.indexer_selectors and self.decode_frames[0].request_ids)
        if self.writer.pending_put_phase == "prefill" and any(not p.decode and not p.resident for p in plans):
            self.writer.poll_put(wait=True)  # Reusing the shared staging range.
        pages = [None if p.decode else self._prefill_pages(p) for p in plans]
        first = 0
        while first < len(plans):
            last = first + 1
            plan = plans[first]
            if plan.decode:
                while last < len(plans) and plans[last].decode:
                    last += 1
            elif pages[first] is not None and not self.group_writes:
                while last < len(plans) and pages[last] is not None:
                    last += 1
            # A DDR Get reuses the same context buffer, so each such row
            # must finish attention before the next Get overwrites it.
            if last > first + 1:
                # SFA alone consumes the merged view. KV writes and feedback
                # still use the individual requests and their original slots.
                plan = SimpleNamespace(decode=plan.decode, begin=plan.begin, stop=plans[last - 1].stop)
            merged_indexer = mixed_indexer and not plan.decode and last > first + 1
            if not plan.decode:
                if self.group_writes and pages[first] is not None:
                    # Interleaved SFA extracts one lane into a single reusable
                    # context. Keep its table off the original plan so staging
                    # still imports partial ABC pages before the prolog.
                    plan = SimpleNamespace(
                        decode=False, begin=plan.begin, stop=plan.stop, end=plan.end, resident_pages=pages[first]
                    )
                if not merged_indexer:
                    lengths = [p.end for p in plans[first:last]]
                    plan.key_end = torch.tensor(lengths, dtype=torch.int32, device=self.pool.device)
                if pages[first] is not None and 1 in self.hbm.widths:
                    rows = pages[first:last]
                    table = np.zeros((len(rows), max(map(len, rows))), dtype=np.int32)
                    for row, blocks in enumerate(rows):
                        table[row, : len(blocks)] = blocks
                    plan.prefill_table = torch.from_numpy(table).to(self.pool.device)
            ends = frame.query_offsets[first + 1 : last + 1] - plan.begin
            if merged_indexer:
                # SFA needs cumulative query ends. Pack the request-local
                # lengths for KVIP alongside them in the same transfer.
                requests = plans[first:last]
                packed = np.asarray(
                    [ends, [p.stop - p.begin for p in requests], [p.end for p in requests]], dtype=np.int32
                )
                plan.query_end, counts, plan.key_end = torch.from_numpy(packed).to(self.pool.device).unbind(0)
                for i, request in enumerate(requests):
                    request.query_end = counts[i : i + 1]
                    request.key_end = plan.key_end[i : i + 1]
            else:
                plan.query_end = torch.from_numpy(ends).to(self.pool.device)
                if mixed_indexer and not plan.decode and plan is not plans[first]:
                    # A single interleaved span can share both tensors, but
                    # its SFA page table must stay off the request plan.
                    plans[first].query_end = plan.query_end
                    plans[first].key_end = plan.key_end
            self.mixed_sfa.append((first, last, plan))
            first = last

    def _prefill_pages(self, plan):
        pages = (plan.end + BLOCK_SIZE - 1) // BLOCK_SIZE
        if plan.resident:
            return plan.resident_pages[:pages]
        # Only a complete HBM prefix can replace the DDR context Get.
        # The unfinished page (including its old tail) lives in staging.
        history = plan.start // BLOCK_SIZE
        first, end = self.prefill_hot_ranges.get(plan.request, (0, 0))
        if history and (first or end < history * BLOCK_SIZE):
            return None
        # A merged SFA span has only one table for all layers. With different
        # hot windows a donor may not retain the prefix or a borrower may
        # address its neighbour. Use the existing per-layer DDR context then.
        if history and self.layered_hot:
            prefix = self._hbm_table(plan.request)[:history]
            if any(
                self._warm_start(plan, layer)
                or not np.array_equal(self._hbm_table(plan.request, layer)[:history], prefix)
                for layer in self.plan_layers
            ):
                return None
        stage = plan.stage // BLOCK_SIZE
        table = np.empty(pages, dtype=np.int32)
        if history:
            table[:history] = self._hbm_table(plan.request)[:history]
        table[history:] = np.arange(stage, stage + pages - history, dtype=np.int32)
        return table

    def _save_prefill_tail(self, plan, committed):
        req_id = plan.request
        if req_id in self.prefill_hot_ranges:
            self._warm_prefill_hot_pages(plan)
        if plan.resident:
            return
        # A replay with speculative queries can straddle two ABC pages.
        # Resolve each page separately for both ring wrap and paged HBM.
        for position in range(committed, plan.end, BLOCK_SIZE):
            source = self._source_offset(req_id, position // BLOCK_SIZE) // TOKEN_BYTES
            destination = self._hbm_slot(req_id, self.tail_start + position % self.tail_tokens)
            self._copy_slots(source, destination, min(BLOCK_SIZE, plan.end - position))

    def _finish_prefills(self):
        # D replays the last prompt token alongside MTP queries. Scheduled
        # rows beyond the confirmed history belong in ABC, never in DDR.
        tails = {}
        targets = {}
        writer = self.writer
        writer.poll_put()
        for req_id, plan in self.plans.items():
            if plan.decode or plan.resident:
                continue
            pages = min(plan.end, plan.prompt_end) // BLOCK_SIZE
            tails[req_id] = pages * BLOCK_SIZE
            # An in-flight Put owns its keys but has not published addresses.
            # Never overwrite its ABC source, even on a replay with no new page.
            if writer.pending_put is not None and req_id in writer.pending_put[1]:
                writer.poll_put(wait=True)
            if any(len(state.addresses) < pages for state in writer.requests[req_id]):
                targets[req_id] = tails[req_id]
        if targets:
            if writer.put_executor is not None and all(self.plans[r].end < self.plans[r].prompt_end for r in targets):
                writer.submit_intermediate_prefill(self, targets)
            else:
                writer.publish_batch(self, targets, "prefill")
        for req_id, committed in tails.items():
            self._save_prefill_tail(self.plans[req_id], committed)

    def after_forward(self, requests, scheduled, *, dp_round=None, periodic_attempted=False):
        if not self.only_decode:
            self._finish_prefills()
        elif self.optimize_mtp_continuity and self.sparse_replay_pages and self.writer.put_executor is not None:
            # The receive already published full prompt pages. They have no
            # local ABC producer to fence. Seed only that prefix so a newly
            # sealed page on ANY row still records the native Put event.
            for req_id in self.sparse_replay_pages:
                if req_id in self.put_targets or req_id in self.replay_ends:
                    continue
                pages = requests[req_id].num_prompt_tokens // BLOCK_SIZE
                if all(len(state.keys) == len(state.addresses) == pages for state in self.writer.requests[req_id]):
                    self.put_targets[req_id] = pages * BLOCK_SIZE
        super().after_forward(
            requests, scheduled, dp_round=dp_round, periodic_attempted=periodic_attempted, prefills_published=True
        )


def create_decode_cache(
    layer_names,
    max_requests,
    max_tokens,
    max_model_len,
    device,
    *,
    num_spec_tokens=3,
    hot_tokens=HISTORY,
    fused_history=0,
    hbm_groups=None,
    native=None,
    resident_threshold=0,
    tail_tokens=TAIL,
    put_interval_steps=1,
    first_token_sparse_get=False,
    optimize_decode_replay=False,
    optimize_replay_graph=False,
    optimize_resident_replay_graph=False,
    optimize_short_resident_replay=False,
    optimize_replay_directory=False,
    optimize_decode_metadata=False,
    optimize_decode_metadata_delta=False,
    optimize_decode_incremental=False,
    optimize_mtp_replay_launch=False,
    optimize_mtp_continuity=False,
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
    if optimize_replay_graph and not (first_token_sparse_get and optimize_decode_replay):
        raise ValueError("optimize_replay_graph requires first_token_sparse_get and optimize_decode_replay")
    if optimize_resident_replay_graph and not (optimize_replay_graph and resident_threshold):
        raise ValueError(
            "optimize_resident_replay_graph requires optimize_replay_graph and positive resident_threshold"
        )
    if optimize_mtp_replay_launch and not optimize_replay_graph:
        raise ValueError("optimize_mtp_replay_launch requires optimize_replay_graph")
    if optimize_short_resident_replay and not (optimize_resident_replay_graph and fused_history):
        raise ValueError("optimize_short_resident_replay requires optimize_resident_replay_graph and LIFetchV2")
    if optimize_decode_incremental and not optimize_decode_metadata:
        raise ValueError("optimize_decode_incremental requires optimize_decode_metadata")
    if optimize_decode_metadata_delta and not (optimize_decode_metadata and resident_threshold):
        raise ValueError(
            "optimize_decode_metadata_delta requires optimize_decode_metadata and positive resident_threshold"
        )
    if optimize_replay_directory and not first_token_sparse_get:
        raise ValueError("optimize_replay_directory requires first_token_sparse_get")
    if fused_history and query_width > MAX_QUERIES:
        raise ValueError("LIFetchV2 supports at most four queries per request")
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
    budgets = hot_tokens if isinstance(hot_tokens, tuple) else (hot_tokens,)
    if min(budgets) < min_hot_tokens or max(budgets) + tail_tokens > NATIVE_SLOT_CAPACITY:
        raise ValueError(
            f"PD Decode MTP {num_spec_tokens} requires hot_tokens in "
            f"[{min_hot_tokens}, {NATIVE_SLOT_CAPACITY - tail_tokens}] for LIDU and the ABC tail"
        )
    tokens = (max_model_len + num_spec_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
    tokens = max(max(TOPK, tokens) + TOPK, max(budgets) + tail_tokens)
    pool = DeviceCacheState(
        names, max_requests + 1, tokens, device, slot_capacity=max(budgets) + tail_tokens, compact_forward=True
    )
    pool.groups = tuple((name,) for name in names)
    pool.hbm_groups = (
        tuple(tuple(pool.indices[name] for name in group) for group in hbm_groups) if hbm_groups is not None else None
    )
    policy_type = PDReplayCachePolicy if optimize_decode_replay else PDCachePolicy
    pool.policy = policy_type(
        pool,
        max_tokens,
        max_model_len,
        native=native,
        hot_tokens=hot_tokens,
        query_width=query_width,
        descriptor_slots=descriptor_slots,
        fused_history=fused_history,
        num_spec_tokens=num_spec_tokens,
        resident_threshold=resident_threshold,
        tail_tokens=tail_tokens,
        put_interval_steps=put_interval_steps,
        first_token_sparse_get=first_token_sparse_get,
        optimize_replay_graph=optimize_replay_graph,
        optimize_resident_replay_graph=optimize_resident_replay_graph,
        optimize_short_resident_replay=optimize_short_resident_replay,
        optimize_replay_directory=optimize_replay_directory,
        optimize_decode_metadata=optimize_decode_metadata,
        optimize_decode_metadata_delta=optimize_decode_metadata_delta,
        optimize_decode_incremental=optimize_decode_incremental,
        optimize_mtp_replay_launch=optimize_mtp_replay_launch,
        optimize_mtp_continuity=optimize_mtp_continuity,
    )
    # Charge the compact ordinary receiver to native profiling, independently
    # of Hot. Runner replaces this reservation with the final layer arenas.
    pool.storage["pd_receive_reservation"] = torch.empty(
        (len(names), max_requests, BLOCK_SIZE, TOKEN_BYTES), dtype=torch.int8, device=device
    )
    return pool
