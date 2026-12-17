# SPDX-License-Identifier: Apache-2.0
"""Worker-local bindings for consecutive fixed-slot Decode steps."""

from operator import is_

import numpy as np

from ..layout import BLOCK_SIZE, TOPK


class DecodeMetadata:
    """Reuse row ownership only after a complete prepare/align pair."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.decode = self.ready = self.reuse = False
        self.rows = ()
        self.pages = None
        self.plan_owners = self.groups = None
        self.directory_current = False
        self.feedback_layers = self.feedback_frames = None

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
            or not np.array_equal(offsets, frame.query_offsets)
        ):
            return False
        for row, (req, (owner, states)) in enumerate(zip(ids, self.rows, strict=True)):
            current = manager.writer.requests[req]
            progress = states[0].progress
            if (
                policy.owners.get(req) != owner
                or len(current) != len(states)
                or not all(map(is_, current, states))
                or progress.computed_tokens < max(TOPK, policy.prefill_end(req), policy.requests[req].num_prompt_tokens)
                or progress.write_end - progress.computed_tokens != offsets[row + 1] - offsets[row]
            ):
                return False
        self.reuse = True
        return True

    def aligned(self, policy):
        # Only a long, ordinary Decode step establishes stable query bases,
        # LIDU entries, budgets and write bases. Replay may mask those inputs.
        if not self.decode or not policy.only_decode or not policy.plans or policy.sparse_replay_pages:
            self.clear()
            return
        if not self.reuse:
            if any(
                p.start < max(TOPK, p.prompt_end, policy.requests[p.request].num_prompt_tokens)
                for p in policy.plans.values()
            ):
                self.clear()
                return
            self.rows = tuple((p.owner, tuple(policy.writer.requests[p.request])) for p in policy.plans.values())
            self.plan_owners = policy.plan_owners
            self.groups = np.asarray([policy.map_groups[i] for i in policy.plan_layers], dtype=np.int32)
            self.pages = None
            self.feedback_layers = self.feedback_frames = None
        if self.pages is None:
            # Independent DDR layers can advance at different times. Only
            # cache a common boundary when every layer installed that map.
            pages = []
            for req, (_, states) in zip(policy.plans, self.rows, strict=True):
                first = policy.snapshots[req, 0]
                if any(
                    policy.snapshots[req, i] != first or policy.published_pages.get((req, i)) != first[1]
                    for i in range(len(states))
                ):
                    break
                pages.append(first[1])
            else:
                self.pages = tuple(pages)
        self.ready = True

    def advance_abc(self, policy, descriptors):
        """Refresh dynamic ABC bounds. Fall back on any new Put or changed progress."""
        if self.pages is None:
            return False
        for (_, states), pages in zip(self.rows, self.pages, strict=True):
            progress = states[0].progress
            if progress.write_end - pages * BLOCK_SIZE > policy.tail_tokens or any(
                len(s.addresses) != pages
                or s.progress.computed_tokens != progress.computed_tokens
                or s.progress.write_end != progress.write_end
                for s in states
            ):
                self.pages = None
                return False
        active = descriptors[: len(self.groups), : len(self.rows)]
        active[:, :, 0] = self.groups[:, None]
        for row, ((owner, states), pages) in enumerate(zip(self.rows, self.pages, strict=True)):
            active[:, row, 1:] = owner, pages * BLOCK_SIZE, states[0].progress.write_end
        # The previous align checked the published boundary. This step
        # checked the live addresses for every owner and every layer.
        self.directory_current = True
        return True
