# SPDX-License-Identifier: Apache-2.0
"""Worker-local admission for NPU or CPU READs during Decode."""

import time
from collections import deque
from threading import Condition, Lock

DECODE_IDLE_GRACE_SECONDS = 0.05
BUSY_READ_LIMIT = 1
MAX_REPLY_RESERVE_SECONDS = 1.0
REPLY_RESERVE_FRACTION = 0.1


class _PullAdmission:
    def __init__(self, path, *, idle_limit, busy_limit):
        self.path = path
        self.idle_limit = idle_limit
        self.busy_limit = busy_limit
        self._changed = Condition(Lock())
        self._waiters = deque()
        self._in_flight = 0
        self._decode_calls = 0
        self._sample_pending = False
        self._idle_at = 0.0
        self._peak_busy = self._peak_idle = 0

    def begin_decode(self):
        with self._changed:
            self._decode_calls += 1
            # Retain credits admitted before Decode started until those READs drain.
            self._peak_busy = max(self._peak_busy, self._in_flight)

    def end_decode(self, *, sample_pending):
        with self._changed:
            self._sample_pending = sample_pending
            self._decode_calls -= 1
            if not self._decode_calls and not sample_pending:
                self._idle_at = time.monotonic() + DECODE_IDLE_GRACE_SECONDS
                self._changed.notify_all()

    @staticmethod
    def deadline(timeout):
        reserve = min(MAX_REPLY_RESERVE_SECONDS, timeout * REPLY_RESERVE_FRACTION)
        return time.monotonic() + timeout - reserve

    def _grant_if_available(self, now, cost):
        busy = self._decode_calls > 0 or self._sample_pending or now < self._idle_at
        # A grouped CPU READ is indivisible. Permit one oversized transfer
        # only after earlier admissions (including idle traffic) have drained.
        limit = max(self.busy_limit, cost) if busy else self.idle_limit
        if limit is not None and self._in_flight + cost > limit:
            return False
        self._in_flight += cost
        if busy:
            self._peak_busy = max(self._peak_busy, self._in_flight)
        else:
            self._peak_idle = max(self._peak_idle, self._in_flight)
        return True

    def acquire(self, deadline, rejection, cost=1):
        """Wait with only the admission lock. Rejection must read host state without taking other locks."""
        waiter = object()
        with self._changed:
            self._waiters.append(waiter)
            try:
                while True:
                    error = rejection()
                    if error is not None:
                        raise RuntimeError(str(error))
                    now = time.monotonic()
                    if now >= deadline:
                        raise TimeoutError(f"timed out waiting for D {self.path} Pull admission")
                    if self._waiters[0] is waiter and self._grant_if_available(now, cost):
                        return
                    wake_at = deadline
                    if not self._decode_calls and not self._sample_pending and now < self._idle_at:
                        wake_at = min(wake_at, self._idle_at)
                    self._changed.wait(wake_at - now)
            finally:
                was_first = self._waiters[0] is waiter
                self._waiters.remove(waiter)
                if was_first:
                    self._changed.notify_all()

    def release(self, cost=1):
        with self._changed:
            self._in_flight -= cost
            self._changed.notify_all()

    def wake_waiters(self):
        with self._changed:
            self._changed.notify_all()

    def snapshot(self):
        with self._changed:
            return dict(
                in_flight=self._in_flight,
                waiting=len(self._waiters),
                peak_busy=self._peak_busy,
                peak_idle=self._peak_idle,
            )


class NpuPullAdmission(_PullAdmission):
    def __init__(self, idle_limit):
        super().__init__("NPU", idle_limit=idle_limit, busy_limit=BUSY_READ_LIMIT)

    def try_acquire(self, deadline):
        """Preserve FIFO when a paired CPU Pull can overlap an immediately eligible READ."""
        with self._changed:
            now = time.monotonic()
            return now < deadline and not self._waiters and self._grant_if_available(now, 1)


class CpuPullAdmission(_PullAdmission):
    """Charge exact READ bytes. Idle concurrency is already bounded by the SDK lanes."""

    def __init__(self, budget_mib):
        super().__init__("CPU", idle_limit=None, busy_limit=budget_mib << 20)
