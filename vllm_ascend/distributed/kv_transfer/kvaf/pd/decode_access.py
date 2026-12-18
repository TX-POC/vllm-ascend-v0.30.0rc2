# SPDX-License-Identifier: Apache-2.0
"""Optional D worker arbitration at the outermost compute/receive boundaries."""

import time
from collections import defaultdict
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
        self.queue = self.fence = 0

    def observe(self, phase, acquired, end):
        duration = max(0, end - max(acquired, self.start))
        self.overlap += duration
        if duration > self.longest:
            self.longest = duration
            self.longest_phase = phase


class _PhaseTimes:
    def __init__(self):
        self.count = self.total = self.peak = 0

    def add(self, duration):
        self.count += 1
        self.total += duration
        self.peak = max(self.peak, duration)

    def summary(self, name):
        return (
            f"{name}_calls={self.count} {name}_avg_us={self.total / self.count / 1000:.1f} "
            f"{name}_max_us={self.peak / 1000:.1f}"
        )


class MTPLaunchStats:
    """Worker-local host timings for eager drafting. Report outside the Runtime lock."""

    def __init__(self, interval, dp, tp, logger):
        self.interval, self.dp, self.tp, self.logger = interval, dp, tp, logger
        self.target_end = None
        self._reset()

    def _reset(self):
        self.samples = 0
        self.replays = defaultdict(int)
        self.times = defaultdict(_PhaseTimes)

    def end_target(self):
        self.target_end = time.perf_counter_ns()

    def begin_sample(self, replay):
        self.replay_result = "not_called" if replay else None
        self.sample_start = time.perf_counter_ns()
        self.propose_start = self.forward_start = None

    def begin_proposal(self):
        self.propose_start = time.perf_counter_ns()

    def before_forward(self, num_input_tokens, num_tokens):
        self.forward_start = time.perf_counter_ns()

    def finish_sample(self):
        self.samples += 1
        if self.replay_result is not None:
            self.replays[self.replay_result] += 1
        if self.propose_start is not None:
            self.times["sample_to_propose"].add(self.propose_start - self.sample_start)
            if self.forward_start is not None:
                phase = "replay_prepare" if self.replay_result is not None else "prepare"
                self.times[phase].add(self.forward_start - self.propose_start)
                if self.target_end is not None:
                    self.times["target_to_mtp"].add(self.forward_start - self.target_end)
        self.target_end = None
        if self.samples == self.interval:
            self.logger.info(
                "KVAF_PD_MTP_LAUNCH dp=%d tp=%d samples=%d replay=%d batched=%d "
                "fallback_target=%d fallback_rows=%d fallback_shape=%d disabled=%d not_called=%d %s",
                self.dp,
                self.tp,
                self.samples,
                sum(self.replays.values()),
                self.replays["batched"],
                self.replays["target"],
                self.replays["rows"],
                self.replays["shape"],
                self.replays["disabled"],
                self.replays["not_called"],
                " ".join(times.summary(name) for name, times in self.times.items()),
            )
            self._reset()


class _LockStats:
    """One bounded window per compute entry. All updates run under Runtime."""

    def __init__(self):
        self.count = self.wait = self.hold = self.max_wait = self.max_hold = 0
        self.queue = 0
        self.gaps = self.gap = self.max_gap = 0
        self.peak_ns = 0
        self.peak = None

    def add(self, sample, acquired, end, previous_end):
        start = sample.start
        self.count += 1
        self.wait += acquired - start
        self.queue += sample.queue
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
        self._record = 0
        self._confirmed = -1
        self._prepare_turn = Lock() if self.priority else None
        self.interval = log_interval
        self.worker = worker
        self.logger = logger
        if log_interval:
            self._stats = {"target": _LockStats(), "sample_mtp": _LockStats()}
            self._timing_lock = Lock()
            self._waiting = set()
            self._rx = defaultdict(_PhaseTimes)
            self._previous_phase = None
            self._previous_end = 0
            self._outside = self._reuse = self._advanced = 0
            self._elided = self._fallback = 0

    def section(self, phase, *, compute=False):
        if not self.interval:
            return self._exclusive(compute)
        return self._observe_compute(phase) if compute else self._observe_receive(phase)

    @contextmanager
    def _exclusive(self, compute, sample=None):
        if self.priority:
            self.priority.enter(compute)
        try:
            if self.priority and sample is not None:
                sample.queue = time.perf_counter_ns() - sample.start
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
                    self._rx[phase].add(end - acquired)
                    for sample in self._waiting:
                        sample.observe(phase, acquired, end)

    def measure(self, phase, operation, *args):
        """Time a subphase without re-entering admission or double-counting a receive hold."""
        if not self.interval:
            return operation(*args)
        start = time.perf_counter_ns()
        try:
            return operation(*args)
        finally:
            end = time.perf_counter_ns()
            with self._timing_lock:
                self._rx[phase].add(end - start)
                if phase == "fence_locked":
                    for sample in self._waiting:
                        sample.fence += max(0, end - max(start, sample.start))

    @contextmanager
    def _observe_compute(self, phase):
        # Register before queueing, without holding the timing mutex across
        # admission. Receive holds are disjoint under the original Runtime lock.
        with self._timing_lock:
            sample = _ComputeWait()
            self._waiting.add(sample)
        report = rx = None
        try:
            with self._exclusive(True, sample):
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
                        fences = self._outside, self._reuse, self._advanced, self._elided, self._fallback
                        self._stats[phase] = _LockStats()
                        if phase == "target":
                            with self._timing_lock:
                                rx, self._rx = self._rx, defaultdict(_PhaseTimes)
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
                "queue_avg_us=%.1f runtime_avg_us=%.1f peak_queue_us=%.1f peak_runtime_us=%.1f peak_fence_us=%.1f "
                "cpu_fence_outside_total=%d cpu_fence_reuse_total=%d cpu_fence_advanced_total=%d "
                "cpu_fence_elided_total=%d cpu_fence_fallback_total=%d",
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
                report.queue / report.count / 1000,
                (report.wait - report.queue) / report.count / 1000,
                report.peak.queue / 1000,
                (report.max_wait - report.peak.queue) / 1000,
                report.peak.fence / 1000,
                *fences,
            )
            if rx:
                self.logger.info(
                    "KVAF_PD_RX_LOCK worker=%s target_calls=%d %s",
                    self.worker,
                    report.count,
                    " ".join(times.summary(name) for name, times in sorted(rx.items())),
                )

    def record_compute(self, join_prefetch):
        # Only the Worker records, under Runtime. Never re-record an event
        # currently being synchronized outside Runtime by a CPU Pull thread.
        try:
            if join_prefetch is not None:
                join_prefetch()
            if self._waiting_event is self.runtime.compute_done:
                self.runtime.compute_done, self._spare = self._spare, self.runtime.compute_done
            self.runtime.compute_done.record()
            self._record += 1
        except Exception as exc:
            # No receiver may trust the previous record after a failed update.
            self.runtime.failure = self.runtime.failure or exc
            raise

    def _pin_compute(self):
        # Both Runtime and _prepare_turn are held. The worker can still
        # record into the spare event while this receiver waits outside.
        if self.runtime.compute_done is None:
            raise RuntimeError("CPU Pull admission requires an initialized compute event")
        self._waiting_event = self.runtime.compute_done
        if self.interval:
            self._outside += 1
        return self._waiting_event, self._record

    @contextmanager
    def cpu_prepare(self, reserve, wait, *, pin_on_reserve=False, allow_elision=False):
        """Fence preceding Decode work unless the receiver proves exclusive, idle slots."""
        owns_turn = False
        try:
            with self.section("cpu_prepare"):
                reservation = reserve()
                if allow_elision:
                    if reservation.fence_safe:
                        # This proof covers only the reserved DDR keys. Never
                        # credit another caller with a completed compute event.
                        if self.interval:
                            self._elided += 1
                        yield reservation
                        return
                    if self.interval:
                        self._fallback += 1
                required = self._record
                if self._confirmed >= required:
                    if self.interval:
                        self._reuse += 1
                    yield reservation
                    return
                # Avoid a second Decode admission on the uncontended path.
                # Never wait here: the previous waiter must re-enter Runtime.
                if pin_on_reserve:
                    owns_turn = self._prepare_turn.acquire(blocking=False)
                    if owns_turn:
                        event, record = self._pin_compute()
            if not owns_turn:
                owns_turn = self.measure("cpu_fence_turn_wait", self._prepare_turn.acquire)
                with self.section("cpu_prepare"):
                    if self._confirmed >= required:
                        if self.interval:
                            self._reuse += 1
                        yield reservation
                        return
                    event, record = self._pin_compute()
            try:
                self.measure("fence_outside", wait, event.synchronize)
            except BaseException:
                with self.runtime.lock:
                    self._waiting_event = None
                raise
            with self.section("cpu_prepare"):
                self._waiting_event = None
                # Never credit work recorded during the wait. Its accesses
                # cannot include the reserved keys, which are neither free
                # nor published. Later reservations still need their own fence.
                self._confirmed = record
                if self.interval and record != self._record:
                    self._advanced += 1
                yield reservation
        finally:
            if owns_turn:
                self._prepare_turn.release()
