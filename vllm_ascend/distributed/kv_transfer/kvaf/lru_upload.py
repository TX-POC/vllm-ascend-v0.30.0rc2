# SPDX-License-Identifier: Apache-2.0
"""Stage a complete LRU snapshot off the model's compute stream."""

from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import numpy as np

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
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvaf-lru-upload")
        defaults = np.arange(slots.shape[-1], dtype=np.int32)
        self.default_snapshot = (defaults, np.full((len(defaults) + 31) // 32, -1, dtype=np.int32))
        self.batch = None
        self.uploaded = False
        self.read = False

    def stage(self, request_ids, snapshots):
        if not snapshots or any(snapshot is None for snapshot in snapshots) or not self.lock.acquire(blocking=False):
            return
        try:
            with torch.npu.device(self.device):
                if (self.uploaded and not self.ready.query()) or (self.read and not self.consumed.query()):
                    return
                self._stage(request_ids, snapshots)
        finally:
            self.lock.release()

    def _stage(self, request_ids, snapshots):
        slots, bitmap = (table.numpy() for table in self.host)
        slots.fill(0)
        bitmap.fill(0)
        for index, snapshot in enumerate(snapshots):
            ids, words = self.default_snapshot if snapshot is None else snapshot
            owner, row = divmod(index, len(request_ids))
            slots[owner, row] = ids
            nwords = min(len(words), bitmap.shape[-1])
            bitmap[owner, row, :nwords] = words[:nwords]
        with (
            torch.inference_mode(),
            torch.npu.stream(self.stream),
            torch.profiler.record_function("kvaf: lru_stage_h2d"),
        ):
            if self.read:
                self.stream.wait_event(self.consumed)
            for host, device in zip(self.host, self.device_tables):
                device.copy_(host, non_blocking=True)
            self.ready.record(self.stream)
        self.uploaded = True
        self.read = False
        self.batch = (request_ids, snapshots)

    def _stage_required(self, request_ids, snapshots):
        # The producer owns the pinned buffer until its previous H2D finishes.
        with torch.npu.device(self.device):
            if self.uploaded and not self.ready.query():
                self.ready.synchronize()
            self._stage(request_ids, snapshots)

    def copy_to(self, request_ids, snapshots, slots, bitmap):
        with self.lock:
            staged_ids, staged_snapshots = self.batch if self.batch is not None else ((), ())
            if self.batch is None or staged_ids != request_ids or len(snapshots) != len(staged_snapshots) or any(
                current is not staged for current, staged in zip(snapshots, staged_snapshots)
            ):
                # A new layout or snapshot may arrive before the speculative
                # upload. Wait for submission on the producer thread.
                with torch.profiler.record_function("kvaf: lru_stage_wait_for_submit"):
                    self.executor.submit(self._stage_required, request_ids, snapshots).result()
            stream = torch.npu.current_stream(self.device)
            with torch.profiler.record_function("kvaf: lru_stage_d2d"):
                stream.wait_event(self.ready)
                for target, source in zip((slots, bitmap), self.device_tables):
                    target.copy_(source, non_blocking=True)
                self.consumed.record(stream)
            self.read = True

    def close(self):
        self.executor.shutdown(wait=True)
        self.stream.synchronize()
        if self.read:
            self.consumed.synchronize()
