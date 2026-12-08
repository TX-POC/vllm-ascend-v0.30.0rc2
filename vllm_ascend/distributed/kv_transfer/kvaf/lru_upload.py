# SPDX-License-Identifier: Apache-2.0
"""Cache LRU candidates by stable request slot on the device."""

import torch


class LRUUpload:
    def __init__(self, slots, bitmap):
        self.device = slots.device
        self.stream = torch.npu.Stream(device=self.device)
        self.host = tuple(torch.empty_like(table, device="cpu", pin_memory=True) for table in (slots, bitmap))
        self.device_tables = tuple(torch.zeros_like(table) for table in (slots, bitmap))
        self.row_order = torch.empty(slots.shape[1], dtype=torch.int64, device=self.device)
        self.background_rows = torch.empty_like(self.row_order, device="cpu", pin_memory=True)
        self.ready = torch.npu.Event()
        self.consumed = torch.npu.Event()
        self.device_ids = [None] * slots.shape[1]
        self.uploaded = False
        self.pending = None
        self.active_refresh = None

    @staticmethod
    def compact(table, count):
        owners, _, words = table.shape
        return table.view(-1)[: owners * count * words].view(owners, count, words)

    def stage(self, requests, snapshots):
        """Refresh available rows without replacing candidates seeded by the foreground."""
        if (
            not requests
            or self.pending is not None
            or (self.uploaded and not self.ready.query())
            or (self.active_refresh is not None and not self.consumed.query())
        ):
            return
        rows = [row for row in range(len(requests)) if all(owner[row] is not None for owner in snapshots)]
        if not rows:
            return
        slots, bitmap = (self.compact(table, len(rows)) for table in self.host)
        slot_values, bitmap_values = slots.numpy(), bitmap.numpy()
        bitmap_values.fill(0)
        for owner, row_snapshots in enumerate(snapshots):
            for index, row in enumerate(rows):
                ids, words = row_snapshots[row]
                slot_values[owner, index] = ids
                nwords = min(len(words), bitmap_values.shape[-1])
                bitmap_values[owner, index, :nwords] = words[:nwords]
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
        self.pending = tuple(requests[row] for row in rows), device_rows, tables

    def _install(self, indices, tables):
        for target, source in zip(self.device_tables, tables):
            target.index_copy_(1, indices, source)

    def missing_rows(self, requests):
        return [row for row, (request_id, slot) in enumerate(requests) if slot and self.device_ids[slot] != request_id]

    def copy_to(self, requests, slots, bitmap, order_host, seed=None):
        if not any(slot for _, slot in requests):
            return
        order = order_host.numpy()
        order.fill(0)
        order[: len(requests)] = [slot for _, slot in requests]
        stream = torch.npu.current_stream(self.device)
        if self.active_refresh is not None and self.consumed.query():
            self.active_refresh = None
        pending = self.pending
        if pending is not None and self.ready.query():
            identities, device_rows, tables = pending
            if all(self.device_ids[slot] == request_id for request_id, slot in identities):
                self._install(device_rows, tables)
                # Hold the H2D allocation until the compute stream is done.
                self.active_refresh = pending
                self.consumed.record(stream)
            self.pending = None
        if seed is not None:
            rows, indices, tables = seed
            with torch.profiler.record_function("kvaf: lru_inline_h2d"):
                self._install(
                    indices.to(self.device, non_blocking=True),
                    tuple(table.to(self.device, non_blocking=True) for table in tables),
                )
            for row in rows:
                request_id, slot = requests[row]
                self.device_ids[slot] = request_id
        with torch.profiler.record_function("kvaf: lru_stage_d2d"):
            self.row_order.copy_(order_host, non_blocking=True)
            for target, source in zip((slots, bitmap), self.device_tables):
                torch.index_select(source, 1, self.row_order, out=target)

    def discard(self, slot):
        # Request release drains the feedback worker before returning the slot.
        self.device_ids[slot] = None
        if self.pending is not None and any(index == slot for _, index in self.pending[0]):
            self.pending = None

    def close(self):
        self.stream.synchronize()
        if self.active_refresh is not None:
            self.consumed.synchronize()
