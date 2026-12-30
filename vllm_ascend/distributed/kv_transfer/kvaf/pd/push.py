# SPDX-License-Identifier: Apache-2.0
"""Metadata and bounded WRITE batches for the PD HBM path."""

from bisect import bisect_right
from dataclasses import dataclass, field
from itertools import accumulate
from threading import Lock, Timer
from time import monotonic

from .layout import MAX_SEGMENTS

HBM_PUSH_PROTOCOL = "hbm_write_v1"
TARGET_ACK_BATCH_V1 = "target_ack_batch_v1"
TARGET_BATCH_V1 = "target_batch_v1"
TARGET_REQUEST_PLAN_V1 = "target_request_plan_v1"
REQUEST_TRANSFER_V1 = "request_transfer_v1"
SOURCE_PUSH_V1 = "source_push_v1"
RESIDENT_PUSH_V1 = "resident_direct_push_v1"
RESIDENT_LAYER_PUSH_V1 = "resident_layer_push_v1"
MAX_TARGET_ACKS = 32  # Bound confirmation bookkeeping under D's completion lock.
MIB = 1024 * 1024
DEFAULT_PUSH_WRITE_MIB = 8
PUSH_BATCH_BYTES = DEFAULT_PUSH_WRITE_MIB * MIB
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


def write_batches(sources, destinations, lengths, *, max_bytes=PUSH_BATCH_BYTES):
    """Keep one MR's address vectors intact when they fit one native WRITE."""
    count = len(lengths)
    if len(sources) != count or len(destinations) != count:
        raise ValueError("HBM WRITE descriptor counts differ")
    if not count or min(lengths) <= 0:
        raise ValueError("HBM WRITE requires positive lengths")
    if count <= MAX_SEGMENTS and sum(lengths) <= max_bytes:
        yield sources, destinations, lengths
        return

    if max(lengths) > max_bytes:
        raise ValueError("HBM WRITE span exceeds the batch byte limit")
    # Prefix sums let us find the largest whole-span batch without a Python loop over every page.
    offsets = list(accumulate(lengths, initial=0))
    first = 0
    while first < count:
        stop = bisect_right(offsets, offsets[first] + max_bytes, lo=first) - 1
        stop = min(stop, first + MAX_SEGMENTS)
        yield sources[first:stop], destinations[first:stop], lengths[first:stop]
        first = stop
