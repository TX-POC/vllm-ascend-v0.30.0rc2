# SPDX-License-Identifier: Apache-2.0
"""Cache LRU candidates by stable request slot on the device."""

from math import gcd

import numpy as np
import torch


class OwnerBitmaps:
    """Stage by request slot and gather directly into V2's compact owner rows."""

    def __init__(self, bitmap, widths):
        self.widths = widths
        self.grain = gcd(*widths)
        batch = bitmap.shape[1]
        self.chunks = sum(widths) // self.grain
        self.views = []
        self.slices = []
        chunks = []
        start = 0
        for width in widths:
            stop = start + width
            self.slices.append(slice(start, stop))
            self.views.append(bitmap.view(-1)[start * batch : stop * batch].view(batch, width))
            chunks.append(np.arange(start // self.grain, stop // self.grain))
            start = stop
        # Same permutation for every step of a stable batch. Split into
        # equal-size chunks so all owners share the original single gather.
        self.offsets = np.concatenate([np.tile(part, batch) for part in chunks])
        self.rows = np.concatenate([np.repeat(np.arange(batch), len(part)) for part in chunks])

    def __getitem__(self, key):
        owner, rows = key
        return self.views[owner][rows]

    def fill_order(self, order, batch):
        order[batch:] = order[:batch][self.rows] * self.chunks + self.offsets

    def gather(self, source, order, target):
        torch.index_select(source.view(-1, self.grain), 0, order, out=target.view(-1, self.grain))


class LRUUpload:
    # A fresh upload allocates new device tensors. Keep two installs alive
    # so the worker can stage t+1 while the compute stream still reads t.
    MAX_IN_FLIGHT = 2

    def __init__(self, slots, bitmap, owner_bitmaps=None, *, mask_widths=()):
        self.owner_bitmaps = owner_bitmaps
        self.device = slots.device
        self.stream = torch.npu.Stream(device=self.device)
        self.host = tuple(torch.empty_like(table, device="cpu", pin_memory=True) for table in (slots, bitmap))
        self.device_tables = tuple(torch.zeros_like(table) for table in (slots, bitmap))
        order_count = slots.shape[1] + (len(owner_bitmaps.rows) if owner_bitmaps is not None else 0)
        self.row_order = torch.empty(order_count, dtype=torch.int64, device=self.device)
        self.uploaded_order = None
        self.background_rows = torch.empty_like(self.row_order[: slots.shape[1]], device="cpu", pin_memory=True)
        self.ready = torch.npu.Event()
        self.consumed = [torch.npu.Event() for _ in range(self.MAX_IN_FLIGHT)]
        self.device_ids = [None] * slots.shape[1]
        self.mask_widths = mask_widths
        self.device_masks = [None] * slots.shape[1]
        self.uploaded = False
        # Count actual offloaded decode gathers. Request releases and
        # prefill-only steps also advance the manager's generation.
        self.step = self.last_age = 0
        self.installed = [0, 0, 0]  # +1, +2, older
        self.reused = 0
        self.pending = None
        self.active_refresh = [None] * self.MAX_IN_FLIGHT
        self.next_refresh = 0

    @staticmethod
    def compact(table, count):
        owners, _, words = table.shape
        return table.view(-1)[: owners * count * words].view(owners, count, words)

    def _capture_masks(self, bitmap):
        # The pinned transfer buffer can be reused before feedback arrives.
        # Keep only the history words, packed per request in Index order.
        if not self.mask_widths:
            return None
        if self.owner_bitmaps is not None:
            return bitmap[0].copy()
        return np.concatenate([bitmap[i, :, :width] for i, width in enumerate(self.mask_widths)], axis=1)

    def expect_lag(self, source_step):
        # A gather can race CPU update/H2D. Use the last observed installation
        # age to cover that case without delaying either stream.
        return self.step > source_step or self.last_age >= 2

    def stage(self, requests, snapshots, *, source_step=0):
        """Refresh available rows without replacing candidates seeded by the foreground."""
        if (
            not requests
            or self.pending is not None
            or (self.uploaded and not self.ready.query())
            or (self.active_refresh[self.next_refresh] is not None and not self.consumed[self.next_refresh].query())
        ):
            return
        rows = [row for row in range(len(requests)) if all(owner[row] is not None for owner in snapshots)]
        if not rows:
            return
        slots, bitmap = (self.compact(table, len(rows)) for table in self.host)
        slot_values, bitmap_values = slots.numpy(), bitmap.numpy()
        if self.owner_bitmaps is None:
            common_words = min(len(owner[row][1]) for owner in snapshots for row in rows)
            if common_words < bitmap_values.shape[-1]:
                bitmap_values[:, :, common_words:].fill(0)
        for owner, row_snapshots in enumerate(snapshots):
            masks = (
                bitmap_values[owner]
                if self.owner_bitmaps is None
                else bitmap_values[0, :, self.owner_bitmaps.slices[owner]]
            )
            for index, row in enumerate(rows):
                ids, words = row_snapshots[row]
                slot_values[owner, index] = ids
                masks[index, : len(words)] = words[: masks.shape[-1]]
        # Reclaim only the completed install. The other one may still be in use.
        self.active_refresh[self.next_refresh] = None
        indices = self.background_rows[: len(rows)]
        indices.numpy()[:] = [requests[row][1] for row in rows]
        with (
            torch.npu.device(self.device),
            torch.inference_mode(),
            torch.npu.stream(self.stream),
            torch.profiler.record_function("kvaf: lru_stage_h2d"),
        ):
            device_rows = indices.to(self.device, non_blocking=True)
            tables = tuple(table.to(self.device, non_blocking=True) for table in (slots, bitmap))
            self.ready.record(self.stream)
        self.uploaded = True
        # One producer publishes after enqueue, and only the compute thread
        # clears this reference. The producer never mutates the stable table.
        self.pending = (
            tuple(requests[row] for row in rows),
            device_rows,
            tables,
            source_step,
            self._capture_masks(bitmap_values),
        )

    def _install(self, indices, tables):
        for target, source in zip(self.device_tables, tables):
            target.index_copy_(1, indices, source)

    def missing_rows(self, requests):
        return [row for row, (request_id, slot) in enumerate(requests) if slot and self.device_ids[slot] != request_id]

    def copy_to(self, requests, slots, bitmap, order_host, seed=None, *, defer_if_stale=False):
        if not any(slot for _, slot in requests):
            return True
        # Only the permutation is reusable. Seeds and refreshes still
        # validate the request identity even on reuse of the same slot.
        slots_by_row = tuple(slot for _, slot in requests)
        if self.uploaded_order != slots_by_row:
            order = order_host.numpy()
            order.fill(0)
            order[: len(requests)] = slots_by_row
            if self.owner_bitmaps is not None:
                self.owner_bitmaps.fill_order(order, slots.shape[1])
            self.row_order.copy_(order_host, non_blocking=True)
            self.uploaded_order = slots_by_row
        return self.gather(slots, bitmap, requests=requests, seed=seed, defer_if_stale=defer_if_stale)

    def gather(self, slots, bitmap, *, requests=(), seed=None, defer_if_stale=False):
        """Return False only when a second readiness check should follow DP coordination."""
        pending = self.pending
        if pending is not None and self.ready.query():
            identities, device_rows, tables, source_step, masks = pending
            if all(self.device_ids[slot] == request_id for request_id, slot in identities):
                self._install(device_rows, tables)
                if masks is not None:
                    for (_, slot), mask in zip(identities, masks):
                        self.device_masks[slot] = mask
                # Hold the H2D allocation until the compute stream is done.
                self.last_age = self.step + 1 - source_step
                self.installed[min(2, self.last_age - 1)] += 1
                index = self.next_refresh
                self.active_refresh[index] = device_rows, tables
                self.consumed[index].record(torch.npu.current_stream(self.device))
                self.next_refresh = (index + 1) % self.MAX_IN_FLIGHT
            self.pending = None
        elif defer_if_stale and seed is None:
            return False
        elif seed is None:
            self.reused += 1
        self.step += 1
        if seed is not None:
            rows, indices, tables = seed
            with torch.profiler.record_function("kvaf: lru_inline_h2d"):
                self._install(
                    indices.to(self.device, non_blocking=True),
                    tuple(table.to(self.device, non_blocking=True) for table in tables),
                )
            masks = self._capture_masks(tables[1].numpy())
            for index, row in enumerate(rows):
                request_id, slot = requests[row]
                if masks is not None:
                    self.device_masks[slot] = masks[index]
                self.device_ids[slot] = request_id
        with torch.profiler.record_function("kvaf: lru_stage_d2d"):
            order = self.row_order
            if self.owner_bitmaps is None:
                for target, source in zip((slots, bitmap), self.device_tables):
                    torch.index_select(source, 1, order, out=target)
            else:
                batch = slots.shape[1]
                torch.index_select(self.device_tables[0], 1, order[:batch], out=slots)
                self.owner_bitmaps.gather(self.device_tables[1], order[batch:], bitmap)
        return True

    def discard(self, slot):
        # Request release drains the feedback worker before returning the slot.
        self.device_ids[slot] = None
        self.device_masks[slot] = None
        if self.pending is not None and any(index == slot for _, index in self.pending[0]):
            self.pending = None

    def close(self):
        self.stream.synchronize()
        for tables, event in zip(self.active_refresh, self.consumed):
            if tables is not None and not event.query():
                event.synchronize()
