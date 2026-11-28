# SPDX-License-Identifier: Apache-2.0
"""Stage a complete LRU snapshot off the model's compute stream."""

from threading import Lock

import torch


class LRUUpload:
    def __init__(self, slots, bitmap):
        self.device = slots.device
        self.stream = torch.npu.Stream(device=self.device)
        self.host = tuple(torch.empty_like(table, device="cpu", pin_memory=True) for table in (slots, bitmap))
        self.device_tables = tuple(torch.empty_like(table) for table in (slots, bitmap))
        self.ready = torch.npu.Event()
        self.consumed = torch.npu.Event()
        self.lock = Lock()
        self.batch = None
        self.uploaded = False
        self.read = False

    def stage(self, request_ids, snapshots):
        if not snapshots or any(snapshot is None for snapshot in snapshots) or not self.lock.acquire(blocking=False):
            return
        try:
            with torch.npu.device(self.device):
                self._stage(request_ids, snapshots)
        finally:
            self.lock.release()

    def _stage(self, request_ids, snapshots):
        # Let the normal H2D path handle the round if either buffer is busy.
        if (self.uploaded and not self.ready.query()) or (self.read and not self.consumed.query()):
            return
        self.batch = None
        slots, bitmap = (table.numpy() for table in self.host)
        slots.fill(0)
        bitmap.fill(0)
        for index, (ids, words) in enumerate(snapshots):
            owner, row = divmod(index, len(request_ids))
            slots[owner, row] = ids
            bitmap[owner, row, : len(words)] = words
        with (
            torch.inference_mode(),
            torch.npu.stream(self.stream),
            torch.profiler.record_function("kvaf: lru_stage_h2d"),
        ):
            for host, device in zip(self.host, self.device_tables):
                device.copy_(host, non_blocking=True)
            self.ready.record(self.stream)
        self.uploaded = True
        self.batch = (request_ids, snapshots)

    def copy_to(self, request_ids, snapshots, slots, bitmap):
        if not self.lock.acquire(blocking=False):
            return False
        try:
            if self.batch is None:
                return False
            staged_ids, staged_snapshots = self.batch
            if staged_ids != request_ids or len(snapshots) != len(staged_snapshots) or any(
                current is not staged for current, staged in zip(snapshots, staged_snapshots)
            ):
                return False
            stream = torch.npu.current_stream(self.device)
            with torch.profiler.record_function("kvaf: lru_stage_d2d"):
                stream.wait_event(self.ready)
                for target, source in zip((slots, bitmap), self.device_tables):
                    target.copy_(source, non_blocking=True)
                self.consumed.record(stream)
            self.read = True
            self.batch = None
            return True
        finally:
            self.lock.release()

    def close(self):
        self.stream.synchronize()
        if self.read:
            self.consumed.synchronize()
