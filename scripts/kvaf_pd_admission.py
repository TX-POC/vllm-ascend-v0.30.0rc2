# SPDX-License-Identifier: Apache-2.0
"""Bounded host-only diagnostics for D-first remote prefill admission."""

import math
import time
from dataclasses import dataclass

from kvaf_pd_performance import _text


@dataclass(slots=True)
class _Admission:
    queued_ns: int
    queued_wall_ns: int
    frontend_to_queue_ms: float | None
    attempt_ns: int | None = None
    scheduler: str | None = None
    first_reason: str | None = None
    first: dict | None = None
    admitted: dict | None = None
    pd_rejections: int = 0
    block_alloc_failures: int = 0
    reason: str | None = None
    since_ns: int = 0
    pd_ns: int = 0
    block_ns: int = 0

    def transition(self, reason, now):
        # Charge a retry interval once, to the last observed decision. It
        # includes time until reconsideration, not time executing the check.
        if self.reason == "PD_LIMIT":
            self.pd_ns += now - self.since_ns
        elif self.reason == "ALLOCATE_SLOTS_NONE":
            self.block_ns += now - self.since_ns
        self.reason, self.since_ns = reason, now

    def bind(self, fields):
        now = time.perf_counter_ns()
        self.transition(None, now)
        # Native schedulers without the optional decision hook still have
        # enqueue/bind/dispatch evidence. Do not invent zero rejections.
        observed = self.admitted is not None
        return dict(
            kind="d_admission",
            generation=_text(fields["generation"]),
            tokens=fields["tokens"],
            scheduler=self.scheduler,
            queued_wall_ns=self.queued_wall_ns,
            queued_ns=self.queued_ns,
            bound_ns=now,
            frontend_to_queue_ms=self.frontend_to_queue_ms,
            queue_to_first_attempt_ms=(self.attempt_ns - self.queued_ns) / 1e6 if self.attempt_ns is not None else None,
            queue_to_bound_ms=(now - self.queued_ns) / 1e6,
            pd_admission_wait_ms=self.pd_ns / 1e6 if observed else None,
            block_alloc_wait_ms=self.block_ns / 1e6 if observed else None,
            pd_rejections=self.pd_rejections if observed else None,
            block_alloc_failures=self.block_alloc_failures if observed else None,
            first_reason=self.first_reason,
            first=self.first,
            admitted=self.admitted,
        )


class DecodeAdmission:
    """Scheduler owns queued states. Only scalar rows cross to the HTTP executor."""

    def __init__(self, capture):
        self.capture = capture
        self.limit = capture.capacity // 2
        self.waiting = {}
        self.bound = {}
        self.pending = {}
        self.cancelled = 0

    def snapshot(self):
        return dict(admission_pending=len(self.waiting) + len(self.pending), admission_cancelled=self.cancelled)

    def lifecycle(self, event, data):
        try:
            if event == "enqueue":
                self._enqueue(data)
            elif event == "request_bound":
                request_id = data["request_id"]
                state = self.waiting.pop(request_id, None)
                if state is not None:
                    row = state.bind(data)
                    self.bound[request_id] = row["generation"]
                    self.pending[row["generation"]] = row
            elif event == "request_released":
                request_id = data["request_id"]
                generation = self.bound.pop(request_id, None)
                if self.waiting.pop(request_id, None) is not None or self.pending.pop(generation, None) is not None:
                    self.cancelled += 1
            elif event == "dispatch":
                # Atomic pop gives exactly one owner across a retry, cancellation
                # or late callback. A reused request ID has a new generation.
                now = time.perf_counter_ns()
                row = self.pending.pop(data["kvaf_generation"], None)
                if row is not None:
                    row.update(
                        request=_text(data["request_id"]),
                        dispatch_ns=now,
                        metadata_dispatch_wait_ms=(now - row["bound_ns"]) / 1e6,
                    )
                    self.capture.emit(row)
        except Exception:
            self.capture.drop("admission_" + event)

    def _enqueue(self, request):
        params = request.kv_transfer_params
        if not params or not params.get("do_remote_prefill") or self.capture.stop.is_set():
            return
        if len(self.waiting) + len(self.bound) >= self.limit:
            self.capture.drop("admission_capacity")
            return
        queued = time.perf_counter_ns()
        wall = time.time_ns()
        arrival = request.arrival_time
        frontend_ms = None
        # vLLM arrival_time is wall time in seconds. Never mix that clock
        # with perf_counter_ns, including on a single host.
        if type(arrival) in (float, int) and math.isfinite(arrival) and arrival > 0:
            elapsed_ns = wall - round(arrival * 1e9)
            if elapsed_ns >= 0:
                frontend_ms = elapsed_ns / 1e6
        self.waiting[_text(request.request_id)] = _Admission(queued, wall, frontend_ms)

    def __call__(self, scheduler, event, skipped, request_id=None, reserved=None, blocks=None):
        if not self.waiting or self.capture.stop.is_set():
            return
        try:
            if request_id is None:
                # A global stop can be observed at the waiting queue head.
                # Never traverse the queue or re-run the scheduling policy.
                if not scheduler.waiting:
                    return
                request_id = scheduler.waiting.peek_request().request_id
            state = self.waiting.get(request_id)
            if state is None:
                return
            if event == "attempt":
                if state.attempt_ns is None:
                    state.attempt_ns = time.perf_counter_ns()
                    state.scheduler = type(scheduler).__name__
                return

            consumer = scheduler.connector.scheduler
            limit = consumer.vllm_config.scheduler_config.max_num_seqs
            reason = event
            if event == "connector_deferred":
                # Same scheduler thread, immediately after the connector's
                # None decision, before any admission or release can occur.
                if request_id not in consumer._pd_requests and len(consumer._pd_requests) >= limit:
                    reason = "PD_LIMIT"
                    state.pd_rejections += 1
                elif consumer._target_pool is not None and request_id not in consumer._target_bindings:
                    reason = "TARGET_HBM"
                else:
                    reason = "CONNECTOR_DEFERRED"
            elif event == "admitted":
                reason = None
            elif event == "ALLOCATE_SLOTS_NONE":
                state.block_alloc_failures += 1
            if reason == state.reason and reason is not None:
                return
            state.transition(reason, time.perf_counter_ns())
            if reason is not None and state.first_reason is not None:
                return
            snapshot = dict(
                running=len(scheduler.running),
                waiting=len(scheduler.waiting),
                skipped=len(scheduler.skipped_waiting) + len(skipped),
                pd_requests=len(consumer._pd_requests),
                max_num_seqs=limit,
                free_blocks=scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
                total_blocks=scheduler.kv_cache_config.num_blocks,
                reserved_blocks=reserved,
                watermark_blocks=scheduler.kv_cache_manager.watermark_blocks if scheduler.running else 0,
                full_sequence_must_fit=scheduler.scheduler_reserve_full_isl,
                paused_streams=scheduler.num_waiting_for_streaming_input,
                max_running=scheduler.max_num_running_reqs,
            )
            if reason is None:
                # Count the complete assigned tables, including remote tokens
                # already allocated before allocate_slots returns its delta.
                snapshot["allocated_blocks"] = sum(len(group) for group in blocks.blocks)
                state.admitted = snapshot
            else:
                state.first_reason, state.first = reason, snapshot
        except Exception:
            # Do not keep reporting retries or emit a partial decision history
            # as a successful observation when the scheduler contract changes.
            self.waiting.pop(request_id, None)
            self.capture.drop("admission_decision")
