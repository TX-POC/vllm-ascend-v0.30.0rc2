# SPDX-License-Identifier: Apache-2.0
"""Metadata and bounded WRITE batches for the PD HBM path."""

from dataclasses import dataclass, field
from threading import Lock, Timer
from time import monotonic

HBM_PUSH_PROTOCOL = "hbm_write_v1"
TARGET_ACK_BATCH_V1 = "target_ack_batch_v1"
TARGET_BATCH_V1 = "target_batch_v1"
MAX_TARGET_ACKS = 32  # Bound confirmation bookkeeping under D's completion lock.
PUSH_BATCH_BYTES = 8 * 1024 * 1024
_WRITE_SAMPLE_SECONDS = (2, 10, 60)


class PushWriteWatch:
    """Sample source-event readiness while a selected native WRITE is outstanding."""

    def __init__(self, activate):
        self._activate = activate
        self._lock = Lock()
        self._pending = {}
        self._scheduled = False

    def start(self, key, diagnostics, fields, event):
        with self._lock:
            self._pending[key] = (monotonic(), diagnostics, fields, event, 0)
            if not self._scheduled:
                self._schedule()

    def finish(self, key):
        with self._lock:
            self._pending.pop(key, None)

    def _schedule(self):
        self._scheduled = True
        timer = Timer(_WRITE_SAMPLE_SECONDS[0], self._sample)
        timer.daemon = True
        timer.start()

    def _sample(self):
        now = monotonic()
        due = []
        with self._lock:
            for key, (started, diag, fields, event, index) in self._pending.items():
                elapsed = now - started
                if index < len(_WRITE_SAMPLE_SECONDS) and elapsed >= _WRITE_SAMPLE_SECONDS[index]:
                    due.append((key, diag, fields, event, index, round(elapsed * 1000)))
                    self._pending[key] = (started, diag, fields, event, index + 1)

        # Report all affected jobs before invoking ACL, which can itself stall.
        for key, diag, fields, _, index, elapsed_ms in due:
            diag.emit("PUSH_WRITE_STALLED", (key, index), **fields, sample=index, elapsed_ms=elapsed_ms)
        for key, diag, fields, event, index, elapsed_ms in due:
            with self._lock:
                if key not in self._pending:
                    continue
            ready, query_error = None, None
            try:
                self._activate()
                ready = event.query()
            except Exception as exc:
                query_error = str(exc)
            with self._lock:
                outstanding = key in self._pending
            diag.emit(
                "PUSH_SOURCE_EVENT_STATUS",
                (key, index),
                **fields,
                sample=index,
                elapsed_ms=elapsed_ms,
                source_ready=ready,
                query_error=query_error,
                write_outstanding=outstanding,
            )
        with self._lock:
            self._scheduled = False
            if any(entry[-1] < len(_WRITE_SAMPLE_SECONDS) for entry in self._pending.values()):
                self._schedule()


@dataclass
class PushReceive:
    lock: Lock = field(default_factory=Lock)
    granted: bool = False
    outcome: str | None = None


@dataclass
class PushTarget:
    owner: object
    layers: tuple[str, ...]
    lock: Lock = field(default_factory=Lock)
    ticket: dict | None = None


def write_batches(sources, destinations, lengths):
    """Bound the data submitted by one native WRITE call."""
    first, size = 0, 0
    for i, length in enumerate(lengths):
        if not 0 < length <= PUSH_BATCH_BYTES:
            raise ValueError("HBM WRITE span exceeds the batch byte limit")
        if size + length > PUSH_BATCH_BYTES:
            yield sources[first:i], destinations[first:i], lengths[first:i]
            first, size = i, 0
        size += length
    if size:
        yield sources[first:], destinations[first:], lengths[first:]
