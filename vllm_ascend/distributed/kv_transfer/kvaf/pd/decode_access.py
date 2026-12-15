# SPDX-License-Identifier: Apache-2.0
"""Optional D worker arbitration at the outermost compute/receive boundaries."""

import time
from contextlib import contextmanager
from threading import Condition, Lock

# When both classes are queued, allow two compute entries (Target and
# sampling) before a receive turn. There is no reservation between calls.
MAX_COMPUTE_BURST = 2


class _ComputePriority:
    """Hand off to one waiter. Never hold the queue mutex while taking Runtime."""

    def __init__(self):
        mutex = Lock()
        self._compute = Condition(mutex)
        self._receive = Condition(mutex)
        self._waiting = {self._compute: 0, self._receive: 0}
        self._active = False
        self._burst = 0

    def _next(self):
        if self._waiting[self._compute] and (not self._waiting[self._receive] or self._burst < MAX_COMPUTE_BURST):
            return self._compute
        return self._receive

    def enter(self, compute):
        queue = self._compute if compute else self._receive
        with queue:
            self._waiting[queue] += 1
            try:
                while self._active or self._next() is not queue:
                    queue.wait()
                self._active = True
                self._burst = self._burst + 1 if compute and self._waiting[self._receive] else 0
            finally:
                self._waiting[queue] -= 1
                if not self._active:
                    self._next().notify()

    def leave(self):
        with self._compute:
            self._active = False
            self._next().notify()


class _ComputeWait:
    """Attribute only the part of each receive hold inside this wait."""

    def __init__(self):
        self.start = time.perf_counter_ns()
        self.longest_phase = "none"
        self.longest = self.overlap = 0

    def observe(self, phase, acquired, end):
        duration = max(0, end - max(acquired, self.start))
        self.overlap += duration
        if duration > self.longest:
            self.longest = duration
            self.longest_phase = phase


class _LockStats:
    """One bounded window per compute entry. All updates run under Runtime."""

    def __init__(self):
        self.count = self.wait = self.hold = self.max_wait = self.max_hold = 0
        self.gaps = self.gap = self.max_gap = 0
        self.peak_ns = 0
        self.peak = None

    def add(self, sample, acquired, end, previous_end):
        start = sample.start
        self.count += 1
        self.wait += acquired - start
        self.hold += end - acquired
        self.max_hold = max(self.max_hold, end - acquired)
        if previous_end and start >= previous_end:
            self.gaps += 1
            self.gap += start - previous_end
            self.max_gap = max(self.max_gap, start - previous_end)
        if self.peak is None or acquired - start > self.max_wait:
            self.max_wait = acquired - start
            self.peak_ns = time.time_ns() - (end - start)
            self.peak = sample


class DecodeAccess:
    """Keep reentrant SDK calls on the original RLock. Arbitrate outer callers only."""

    def __init__(self, runtime, *, spare_event, log_interval, worker, logger):
        self.runtime = runtime
        self.priority = _ComputePriority() if spare_event is not None else None
        self._spare = spare_event
        self._waiting_event = None
        self._fenced = False
        self._prepare_turn = Lock() if self.priority else None
        self.interval = log_interval
        self.worker = worker
        self.logger = logger
        if log_interval:
            self._stats = {"target": _LockStats(), "sample_mtp": _LockStats()}
            self._timing_lock = Lock()
            self._waiting = set()
            self._previous_phase = None
            self._previous_end = 0
            self._outside = self._fallback = self._reuse = 0

    def section(self, phase, *, compute=False):
        if not self.interval:
            return self._exclusive(compute)
        return self._observe_compute(phase) if compute else self._observe_receive(phase)

    @contextmanager
    def _exclusive(self, compute):
        if self.priority:
            self.priority.enter(compute)
        try:
            with self.runtime.lock:
                yield
        finally:
            if self.priority:
                self.priority.leave()

    @contextmanager
    def _observe_receive(self, phase):
        with self._exclusive(False):
            acquired = time.perf_counter_ns()
            try:
                yield
            finally:
                end = time.perf_counter_ns()
                with self._timing_lock:
                    for sample in self._waiting:
                        sample.observe(phase, acquired, end)

    @contextmanager
    def _observe_compute(self, phase):
        # Register before queueing, without holding the timing mutex across
        # admission. Receive holds are disjoint under the original Runtime lock.
        with self._timing_lock:
            sample = _ComputeWait()
            self._waiting.add(sample)
        report = None
        try:
            with self._exclusive(True):
                acquired = time.perf_counter_ns()
                with self._timing_lock:
                    self._waiting.remove(sample)
                try:
                    yield
                finally:
                    end = time.perf_counter_ns()
                    stats = self._stats[phase]
                    # Count only adjacent Target -> sampling and sampling ->
                    # Target calls. Idle time is included in the gap.
                    previous = self._previous_end if phase != self._previous_phase else 0
                    self._previous_phase, self._previous_end = phase, end
                    stats.add(sample, acquired, end, previous)
                    if stats.count == self.interval:
                        report = stats
                        fences = self._outside, self._fallback, self._reuse
                        self._stats[phase] = _LockStats()
        except BaseException:
            with self._timing_lock:
                self._waiting.discard(sample)
            raise
        if report is not None:
            self.logger.info(
                "KVAF_PD_DECODE_LOCK worker=%s phase=%s priority=%s calls=%d "
                "gaps=%d gap_avg_us=%.1f gap_max_us=%.1f "
                "wait_avg_us=%.1f wait_max_us=%.1f hold_avg_us=%.1f hold_max_us=%.1f "
                "peak_wait_start_ns=%d rx_overlap_us=%.1f longest_rx=%s longest_rx_us=%.1f "
                "cpu_fence_outside_total=%d cpu_fence_fallback_total=%d cpu_fence_reuse_total=%d",
                self.worker,
                phase,
                self.priority is not None,
                report.count,
                report.gaps,
                report.gap / max(report.gaps, 1) / 1000,
                report.max_gap / 1000,
                report.wait / report.count / 1000,
                report.max_wait / 1000,
                report.hold / report.count / 1000,
                report.max_hold / 1000,
                report.peak_ns,
                report.peak.overlap / 1000,
                report.peak.longest_phase,
                report.peak.longest / 1000,
                *fences,
            )

    def record_compute(self, join_prefetch):
        # Only the Worker records, under Runtime. Never re-record an event
        # currently being synchronized outside Runtime by a CPU Pull thread.
        self._fenced = False
        try:
            if join_prefetch is not None:
                join_prefetch()
            if self._waiting_event is self.runtime.compute_done:
                self.runtime.compute_done, self._spare = self._spare, self.runtime.compute_done
            self.runtime.compute_done.record()
        except Exception as exc:
            # No receiver may trust the previous record after a failed update.
            self.runtime.failure = self.runtime.failure or exc
            raise

    @contextmanager
    def cpu_prepare(self, job, rejection, wait):
        """Yield with Runtime held and the latest successful compute record fenced."""
        # Serialize only admission. The actual DMA, Wait and Commit retain
        # their independent per-layer lanes. Compute never takes this lock.
        with self._prepare_turn:
            with self.section("cpu_prepare"):
                if rejection(job) is not None:
                    yield
                    return
                if self._fenced:
                    if self.interval:
                        self._reuse += 1
                    yield
                    return
                event = self._waiting_event = self.runtime.compute_done
                if self.interval:
                    self._outside += 1
            try:
                wait(event.synchronize)
            except BaseException:
                with self.runtime.lock:
                    self._waiting_event = None
                raise
            with self.section("cpu_prepare"):
                self._waiting_event = None
                if rejection(job) is None:
                    # At most one event swap is possible during this wait.
                    # If a newer record won, use the original locked fence
                    # once to avoid starving K under continuous Decode.
                    if event is not self.runtime.compute_done:
                        if self.interval:
                            self._fallback += 1
                        wait(self.runtime.wait_compute)
                    self._fenced = True
                yield
