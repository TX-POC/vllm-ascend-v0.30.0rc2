# SPDX-License-Identifier: Apache-2.0
"""Worker-local bindings for consecutive fixed-slot or paged Decode steps."""

from operator import is_

import numpy as np

from ..layout import BLOCK_SIZE, TOPK


class DecodeMetadata:
    """Reuse row ownership only after a complete prepare/align pair."""

    retained = None
    delta = False

    def __init__(self, *, incremental=False):
        self.incremental = incremental
        self.clear()

    def clear(self):
        self.decode = self.ready = self.reuse = False
        self.rows = self.lru_rows = ()
        self.pages = None
        self.plan_owners = self.groups = None
        self.directory_current = False
        self.widths = self.offsets = self.feedback = None
        self._tags = None

    def query_offsets(self, ids, scheduled_tokens):
        # A query partition depends only on widths in final batch order.
        # Replace it on change, never mutate one held by the feedback thread.
        widths = tuple(scheduled_tokens[req] for req in ids)
        if self.widths != widths:
            offsets = np.zeros(len(ids) + 1, dtype=np.int32)
            np.cumsum(widths, out=offsets[1:])
            offsets.flags.writeable = False
            self.widths, self.offsets = widths, offsets
        return self.offsets

    def stage_tags(self, policy, ring, pages_changed):
        """Only paged Decode keeps immutable input tags separate from output slots."""
        if not policy.only_decode or pages_changed or policy.replay_rows:
            # Page publication and prefill own the whole write packet.
            self._tags = None
            return False
        tags = tuple((plan.stop, plan.resident) for plan in policy.plans.values())
        if not tags:
            self._tags = None
            return False
        previous = self._tags
        if previous == tags:
            return True
        first = 0
        stop = policy.all_writes.numel()
        if previous:
            # Clear retired queries even if a smaller graph is selected.
            stop = max(previous[-1][0], tags[-1][0])
            while first < min(len(tags), len(previous)) and tags[first] == previous[first]:
                first += 1
        begin = tags[first - 1][0] if first else 0
        host = policy.write_hosts[ring]
        values = host.numpy()
        cursor = begin
        for row in range(first, len(tags)):
            end, resident = tags[row]
            values[cursor:end] = -2 - 2 * row - int(resident)
            cursor = end
        values[cursor:stop] = -1
        policy.write_packet[begin:stop].copy_(host[begin:stop], non_blocking=policy.pool.on_npu)
        self._tags = tags
        return True

    def begin(self, manager, ids, offsets, decode, padded):
        # Consume the previous binding. A failed or skipped alignment must
        # never leave partially overwritten graph inputs eligible for reuse.
        ready, self.ready = self.ready, False
        self.reuse = False
        self.directory_current = False
        self.decode = decode
        if not ready or not decode:
            return False
        policy = manager.policy
        frame = manager.groups[0]
        if (
            ids != frame.request_ids
            or padded != policy.batch
            or self.plan_owners is not policy.plan_owners
            or (offsets is not frame.query_offsets and not np.array_equal(offsets, frame.query_offsets))
        ):
            return False
        receiving = getattr(manager.writer, "receiving", ())
        for row, (req, (owner, states, binding)) in enumerate(zip(ids, self.rows, strict=True)):
            current = manager.writer.requests[req]
            progress = states[0].progress
            if (
                policy.owners.get(req) != owner
                or req in receiving
                or policy._hbm_binding(req) is not binding
                or len(current) != len(states)
                or not all(map(is_, current, states))
                or progress.computed_tokens < max(policy.prefill_end(req), policy.requests[req].num_prompt_tokens)
                or (progress.computed_tokens < TOPK and not (binding and binding[0]))
                or progress.write_end - progress.computed_tokens != offsets[row + 1] - offsets[row]
            ):
                return False
        self.reuse = True
        return True

    def aligned(self, policy):
        # Replay masks, unlike ordinary Decode inputs, only live for one step.
        if not self.decode or not policy.only_decode or not policy.plans or policy.replay_rows:
            self.clear()
            return
        if not self.reuse:
            if any(
                p.start < max(p.prompt_end, policy.requests[p.request].num_prompt_tokens)
                or (not p.resident and p.start < TOPK)
                for p in policy.plans.values()
            ):
                self.clear()
                return
            self.rows = tuple(
                (p.owner, tuple(policy.writer.requests[p.request]), policy._hbm_binding(p.request))
                for p in policy.plans.values()
            )
            self.lru_rows = tuple((p.request, 0 if p.resident else p.owner) for p in policy.plans.values())
            self.plan_owners = policy.plan_owners
            # Layered Hot groups descriptors by history capacity, not layer ID.
            self.groups = np.empty(len(policy.plan_layers), dtype=np.int32)
            for i in policy.plan_layers:
                self.groups[policy.abc_rows[i]] = policy.map_groups[i]
        if not self.reuse or policy.abc_changed:
            self.pages = None
        if self.pages is None:
            # Independent DDR layers can advance at different times. Only
            # cache a common boundary when every layer installed that map.
            pages = []
            for req, (_, states, binding) in zip(policy.plans, self.rows, strict=True):
                if binding and binding[0]:
                    pages.append(None)
                    continue
                first = policy.abc_begin[req, 0] // BLOCK_SIZE
                # Put can commit before the corresponding page retires from ABC.
                committed = len(states[0].addresses)
                if committed < first or any(
                    len(state.addresses) != committed
                    or policy.abc_begin[req, self.plan_owners[i]] != first * BLOCK_SIZE
                    or policy.published_pages.get((req, i)) != first
                    for i, state in enumerate(states)
                ):
                    break
                pages.append((first, committed))
            else:
                self.pages = tuple(pages)
        self.ready = True

    def advance_abc(self, policy, descriptors):
        """Refresh dynamic ABC bounds. Fall back on any new Put or changed progress."""
        if self.pages is None:
            return False
        for (_, states, _), pages in zip(self.rows, self.pages, strict=True):
            progress = states[0].progress
            committed = len(states[0].addresses) if pages is None else pages[1]
            if (pages is not None and progress.write_end - pages[0] * BLOCK_SIZE > policy.tail_tokens) or any(
                len(s.addresses) != committed
                or s.progress.computed_tokens != progress.computed_tokens
                or s.progress.write_end != progress.write_end
                for s in states
            ):
                self.pages = None
                return False
        active = descriptors[: len(self.groups), : len(self.rows)]
        for row, ((owner, states, _), pages) in enumerate(zip(self.rows, self.pages, strict=True)):
            if pages is None:
                active[:, row, 1] = -1
                continue
            active[:, row, 0] = self.groups
            active[:, row, 1:] = owner, pages[0] * BLOCK_SIZE, states[0].progress.write_end
        # The previous align checked the published boundary. This step
        # checked the live addresses for every owner and every layer.
        self.directory_current = True
        return True


class DeltaDecodeMetadata(DecodeMetadata):
    """Keep immutable row bindings across changes to the Decode batch.

    Only the whole-batch fast path may reuse query layouts or ABC bounds.
    A partial hit still goes through ordinary position, LRU and page updates.
    """

    delta = True

    def clear(self):
        super().clear()
        self._saved = self.retained = None
        self._aligned = False
        self._owners = None

    def release(self, policy, req_id):
        # Drop all full-batch proofs. Surviving requests own their own states.
        super().clear()
        if self._saved:
            self._saved.pop(req_id, None)
        self.retained = None
        # Tombstones preserve row offsets while forcing a refresh on ID
        # reuse, even with an identical physical page assignment.
        for name in ("uploaded_table_owners", "table_ids"):
            keys = getattr(policy, name)
            if keys:
                setattr(policy, name, tuple(None if key and key[0] == req_id else key for key in keys))

    def begin(self, manager, ids, offsets, decode, padded):
        aligned, self._aligned = self._aligned, False
        self.retained = None
        if super().begin(manager, ids, offsets, decode, padded):
            return True
        policy = manager.policy
        if not aligned or not decode or not self._saved or self._owners is not policy.plan_owners:
            return False
        retained = {}
        for req in ids:
            if req not in self._saved or req in manager.writer.receiving:
                continue
            owner, binding, states, feedback, received = self._saved[req]
            current = manager.writer.requests[req]
            if (
                policy.owners.get(req) == owner
                and policy._hbm_binding(req) is binding
                and received == (req in policy.receive_slots)
                and len(current) == len(states)
                and all(map(is_, current, states))
                and states[0].progress.computed_tokens
                >= max(policy.prefill_end(req), policy.requests[req].num_prompt_tokens)
            ):
                retained[req] = feedback
        self.retained = retained
        return False

    def aligned(self, policy):
        if self.reuse:
            super().aligned(policy)
            self._aligned = self.ready
            return
        keep = self.decode and policy.only_decode and policy.plans
        retained, saved = self.retained, self._saved
        super().aligned(policy)
        if not keep:
            return
        self._owners = policy.plan_owners
        self._saved = {}
        for row, plan in enumerate(policy.plans.values()):
            req = plan.request
            if (
                plan.start < max(plan.prompt_end, policy.requests[req].num_prompt_tokens)
                or (not plan.resident and plan.start < TOPK)
                or req in policy.writer.receiving
            ):
                continue
            if retained and req in retained:
                self._saved[req] = saved[req]
                continue
            feedback = tuple(group.rows[row] for group in policy.decode_frames)
            self._saved[req] = (
                plan.owner,
                policy._hbm_binding(req),
                tuple(item.state for item in feedback),
                feedback,
                req in policy.receive_slots,
            )
        self.retained = None
        self._aligned = True
