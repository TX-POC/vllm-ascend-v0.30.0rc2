# SPDX-License-Identifier: Apache-2.0
"""Request-only passive host milestones. Holds no SDK/Ready/Tensor objects."""

from __future__ import annotations

import itertools
import threading
import time
import weakref
from collections import deque

from kvaf_pd_performance import TARGET_BATCH_OPERATIONS, BatchObserver, Capture, SenderObserver, _text


class RequestEvents:
    DETAIL_PHASES = frozenset(
        (
            "P.previous_chunk_wait",
            "P.source_group_wait",
            "P.cpu_deferred",
            "P.cpu_join_wait",
            "D.runtime_lock_wait",
            "D.compute_dependency_wait",
            "D.cpu_prepare_queue_wait",
            "D.cpu_lane_wait",
            "D.cpu_lane_hold",
            "D.cpu_publish_wait",
            "D.cpu_prepare",
            "D.cpu_submit",
            "D.cpu_wait",
            "D.cpu_commit",
            "D.cpu_publish",
            "D.npu_read",
            "D.npu_pull_admission_wait",
            "D.cpu_pull_admission_wait",
            "D.npu_recovery",
        )
    )

    def __init__(self, config, capture, external_id, role):
        self.config, self.capture, self.external_id, self.role = config, capture, external_id, role
        self.lock = threading.Lock()
        self.requests, self.jobs = {}, {}
        self.limit = capture.capacity // 2 if role == "P" else capture.capacity
        self._retirements = deque(maxlen=self.limit)
        self.pending = 0
        self.sequence = itertools.count()

    def snapshot(self):
        with self.lock:
            self._drain_retirements()
            return dict(
                observed_requests=len(self.requests),
                observed_control_jobs=len(self.jobs),
                pending_phase_records=self.pending,
            )

    def _drain_retirements(self):
        while self._retirements:
            job, charge = self._retirements.popleft()
            self.pending -= charge
            if job:
                self.jobs.pop(job, None)

    @staticmethod
    def _finished_job(token, success, result):
        if not success or not token.get("job") or (isinstance(result, dict) and result.get("error")):
            return None
        if token["name"] == "D.control.complete":
            return token["job"]
        if token["name"] == "D.control.status" and isinstance(result, dict) and result.get("done"):
            return token["job"]
        return None

    def _reserve(self, count):
        if len(self.requests) + len(self.jobs) + self.pending + count > self.limit:
            self.capture.drop()
            return False
        self.pending += count
        return True

    def _id(self):
        return f"{self.capture.identity}:{next(self.sequence)}"

    def _context(self, raw):
        if not raw:
            return None
        # Push allocates the job on P before D has seen its first plan.
        if "job" in raw and "request" not in raw:
            context = self.jobs.get(raw["job"])
            if context is None:
                return None
            context = dict(context)
        elif "request_id" in raw:
            alias = raw["request_id"]
            context = dict(self.requests.get(alias, {}))
            context.setdefault("request", self.external_id(alias))
        elif "request" in raw:
            context = dict(request=raw["request"])
        else:
            return None
        for key in ("generation", "layer", "first", "tokens", "final", "member", "ratio", "path", "batch"):
            if key in raw:
                context[key] = raw[key]
        if "peer" in raw and self.role == "P":
            context["peer"] = _text(raw["peer"])
            if "write_id" in raw:
                context.update(write_id=raw["write_id"], write_requests=raw["write_requests"])
        if not self.config.selects(_text(context["request"])) or not context.get("generation"):
            return None
        _text(context["generation"])
        if "layer" in context:
            _text(context["layer"])
        return context

    def _point(self, name, context, stamp):
        self.capture.emit(
            dict(
                context,
                kind="milestone",
                name=name,
                time_ns=stamp,
                success=True,
                observation=context.get("observation", "host_confirmed"),
            )
        )

    def _members(self, aliases, *, require_ready=False):
        return [
            dict(self.requests[alias])
            for alias in aliases
            if alias in self.requests and (not require_ready or self.requests[alias].get("gate_ready"))
        ]

    def _task_members(self, layer, requests):
        result = []
        for alias, request, generation in requests:
            context = self._context(
                dict(
                    request_id=alias,
                    generation=generation,
                    layer=layer,
                    first=request.local_transed_tokens // 128,
                    tokens=min(request.local_computed_tokens, request.prompt_len),
                    final=request.chunk_finish,
                )
            )
            if context:
                result.append(context)
        return result

    def record(self, event, **fields):
        if self.capture.stop.is_set():
            return None
        if event == "end" and fields.get("token") is None:
            return None
        if self.config.detail_level == "stage":
            if event in ("p_task", "p_eligible", "point"):
                return None
            if event == "begin" and (
                fields["name"] in ("P.production_wait", "connector.push_write", "D.seed_wait")
                or fields["name"].startswith("D.control.")
            ):
                return None
        if event == "begin" and fields["name"] == "D.control.status" and self.config.detail_level != "detail":
            return None
        if event == "begin" and fields["name"] in self.DETAIL_PHASES and self.config.detail_level != "detail":
            return None
        if not self.lock.acquire(blocking=False):
            self.capture.drop("context_lock")
            # A lost span must not pin a completed job or consume the
            # observer budget indefinitely. Defer bookkeeping only. Never
            # synthesize evidence or wait on the receiver's critical path.
            if event == "begin" and fields["name"] in ("D.control.complete", "D.control.status"):
                return dict(name=fields["name"], job=fields["context"]["job"], dropped=True)
            if event == "end":
                token = fields["token"]
                job = self._finished_job(token, fields["success"], fields.get("result"))
                self._retirements.append((job, token.get("charge", 0)))
            return None
        try:
            if self._retirements:
                self._drain_retirements()
            stamp = time.perf_counter_ns()
            if fields.get("at_ns") is not None:
                actual = fields["at_ns"]
                if type(actual) is not int or not 0 < actual <= stamp:
                    raise ValueError("invalid locally measured observation timestamp")
                stamp = actual
            return self._record(event, fields, stamp)
        finally:
            self.lock.release()

    def _record(self, event, fields, stamp):
        """Maintain the bounded request/job ledger under the observer lock.

        Batches store membership plus one interval, never copied tensors.
        Only the original successful completion produces a ready milestone.
        """
        if event == "request_released":
            old = self.requests.pop(fields["request_id"], None)
            if old:
                self.jobs = {
                    job: context
                    for job, context in self.jobs.items()
                    if (context["request"], context["generation"]) != (old["request"], old["generation"])
                }
            return None
        if event == "request_bound":
            alias = fields["request_id"]
            external = _text(fields.get("external_id") or self.external_id(alias))
            if not self.config.selects(external):
                return None
            if alias not in self.requests and len(self.requests) + len(self.jobs) + self.pending >= self.limit:
                self.capture.drop()
                return None
            context = dict(request=external, generation=_text(fields["generation"]), tokens=fields["tokens"])
            old = self.requests.get(alias)
            if old and old["generation"] == context["generation"]:
                context["gate_ready"] = old.get("gate_ready", False)
                context["decode_started"] = old.get("decode_started", False)
            self.requests[alias] = context
            self._point(fields["name"], context, stamp)
            return None
        if event == "gate_ready":
            context = self.requests.get(fields["request_id"])
            if context and context["generation"] == fields["generation"]:
                context["gate_ready"] = True
                self._point("RECEIVE_GATE_READY", context, stamp)
            return None
        if event == "p_task":
            for context in self._task_members(fields["layer"], fields["requests"]):
                self._point(fields["name"], context, stamp)
            return None
        if event == "p_eligible":
            request = fields["request"]
            context = self._context(
                dict(
                    request_id=fields["request_id"],
                    generation=fields["generation"],
                    layer=fields["layer"],
                    first=request.local_transed_tokens // 128,
                    tokens=min(request.local_computed_tokens, request.prompt_len),
                    final=request.chunk_finish,
                    member=fields["member"],
                    ratio=fields["ratio"],
                )
            )
            if context and self.config.detail_level != "stage":
                context["peer"] = _text(fields["peer"])
                self._point("TRANSFER_ELIGIBLE", context, stamp)
            return None
        if event == "point":
            context = self._context(fields["context"])
            if context:
                self._point(fields["name"], context, stamp)
            return None
        if event == "scheduled":
            return self._batch(
                "D_SCHEDULED", self._members(fields["request_ids"]), len(fields["request_ids"]), stamp, instant=True
            )
        if event == "begin":
            name, raw = fields["name"], fields.get("context") or {}
            if "request_ids" in raw:
                members = self._members(raw["request_ids"], require_ready=self.role == "D")
                if not members:
                    return None
                token = self._batch(name, members, len(raw["request_ids"]), stamp)
                if token and name == "P.production_wait":
                    token["prefill"] = members
                if name == "D.target_host_forward":
                    for alias in raw["request_ids"]:
                        member = self.requests.get(alias)
                        if member and member.get("gate_ready") and not member.get("decode_started"):
                            member["decode_started"] = True
                            self._point("D_DECODE_STARTED", dict(member, observation="host_model_forward_enter"), stamp)
                return token
            if "requests" in raw:
                members = self._task_members(raw["layer"], raw["requests"])
                token = self._batch(name, members, len(raw["requests"]), stamp)
                if token and name == "P.production_wait":
                    token["production"] = tuple(members)
                return token
            context = self._context(raw)
            if context and self._reserve(1):
                token = dict(
                    context=context, name=name, start_ns=stamp, span_id=self._id(), job=raw.get("job"), charge=1
                )
                self.capture.emit(
                    dict(
                        context,
                        kind="phase_begin",
                        name=name,
                        start_ns=stamp,
                        span_id=token["span_id"],
                        job=raw.get("job"),
                    )
                )
                return token
            return None
        if event == "end":
            token = fields.get("token")
            if token is None:
                return None
            self.pending -= token.get("charge", 0)
            success = fields["success"]
            result = fields.get("result")
            if self.role == "D":
                job = self._finished_job(token, success, result)
                if job:
                    self.jobs.pop(job, None)
                if token.get("dropped"):
                    return None
            if isinstance(result, dict) and result.get("error"):
                success = False
            if token.get("batch_id"):
                self.capture.emit(
                    dict(
                        kind="batch_span",
                        name=token["name"],
                        batch_id=token["batch_id"],
                        batch_size=token["batch_size"],
                        start_ns=token["start_ns"],
                        end_ns=stamp,
                        success=success,
                        **({"layer": token["layer"]} if "layer" in token else {}),
                    )
                )
                if success and token.get("production"):
                    for context in token["production"]:
                        self._point("P_SOURCE_READY_OBSERVED", context, stamp)
                if success and token.get("prefill"):
                    # Keep one observation per request. Expand shared
                    # readiness offline, outside the capture lock.
                    for context in token["prefill"]:
                        self._point("P_PREFILL_READY_OBSERVED", dict(context, first=0, final=True), stamp)
                return None
            context = token["context"]
            phase_job = (
                result.get("job")
                if token["name"] == "D.control.plan" and isinstance(result, dict)
                else token.get("job")
            )
            self.capture.emit(
                dict(
                    context,
                    kind="phase",
                    name=token["name"],
                    span_id=token["span_id"],
                    job=phase_job,
                    start_ns=token["start_ns"],
                    end_ns=stamp,
                    success=success,
                )
            )
            if token["name"] == "D.control.plan" and success and isinstance(result, dict):
                if len(self.requests) + len(self.jobs) + self.pending >= self.limit:
                    self.capture.drop()
                else:
                    self.jobs[_text(result["job"])] = dict(context)
            return None
        raise ValueError("unknown passive request observation")

    def _batch(self, name, members, size, stamp, *, instant=False):
        if not members:
            return None
        if not self._reserve(len(members)):
            return None
        identity = self._id()
        for member in members:
            self.capture.emit(dict(member, kind="membership", batch_id=identity))
        token = dict(name=name, batch_id=identity, batch_size=size, start_ns=stamp, charge=len(members))
        if members[0].get("layer") and all(member.get("layer") == members[0]["layer"] for member in members):
            token["layer"] = members[0]["layer"]
        if instant:
            self.capture.emit(dict(token, kind="batch_span", end_ns=stamp, instant=True, success=True))
            self.pending -= token["charge"]
            return None
        self.capture.emit(dict(token, kind="batch_begin"))
        return token


class _PrefillTrace:
    """Runner-thread timings, including the interval before Sender.bind.

    Never borrow the previous frame's request ledger for the incoming batch.
    Retain only sampled scalar identities, never a step, tensor or Future.
    """

    def __init__(self, events):
        self.events = events
        self.capture = events.capture
        self.members = ()
        self.step_id = 0
        self.reason = None
        self.idle_skips = 0

    def record(self, event, **fields):
        stamp = time.perf_counter_ns()
        if event == "entry":
            self.step_id += 1
            self.members = ()
            step = fields["step"]
            self.reason = "dummy" if step is None else None
            metadata = getattr(step, "kv_connector_metadata", None)
            if metadata is not None:
                # The optional P prefix store is the second MultiConnector child.
                if not hasattr(metadata, "generations"):
                    metadata = metadata.metadata[0]
                self.members = tuple(
                    dict(request=request, generation=_text(generation), step_id=self.step_id)
                    for alias, generation in metadata.generations.items()
                    if self.events.config.selects(request := _text(self.events.external_id(alias)))
                )
                for member in self.members:
                    self.events._point("P.execute_entry", member, stamp)
        elif event == "barrier":
            self.reason = fields["reason"]
        elif event == "idle_skip":
            # No per-poll records or artificial request on an idle DP rank.
            self.idle_skips += 1
        elif event == "begin":
            name = fields["name"]
            context = fields.get("context") or {}
            members = self.members
            info = {}
            if "reads" in context:
                reads = context["reads"]
                info = dict(
                    reason=context["reason"] or self.reason or "full",
                    pending_reads=context["pending"],
                    waited_reads=len(reads),
                )
                if not members and self.reason in ("dummy", "empty") and reads:
                    # There is no incoming request on an idle DP rank.
                    name = "P.idle_source_wait"
                    owners = dict.fromkeys(pair for read in reads for pair in read.requests)
                    members = [
                        dict(owner, step_id=self.step_id, association="source_owner")
                        for alias, generation in owners
                        if (owner := self.events.requests.get(alias)) and owner["generation"] == generation
                    ]
            if members:
                return dict(name=name, members=members, start_ns=stamp, info=info)
        elif event == "end" and (token := fields["token"]):
            for member in token["members"]:
                self.capture.emit(
                    dict(
                        member,
                        kind="phase",
                        name=token["name"],
                        start_ns=token["start_ns"],
                        end_ns=stamp,
                        success=fields["success"],
                        **token["info"],
                    )
                )
        return None


class ProducerObserver(SenderObserver):
    def __init__(self, sender, config, header):
        self.events = None
        self.prefill_trace = None
        self.layer_observer = None
        self.layer_eager = header.get("enforce_eager", False)
        self.sender = weakref.ref(sender)
        roles = {name: "target" if memory.offload_main else "mtp" for name, memory in sender.memories.items()}
        super().__init__(
            sender,
            config,
            dict(header, tp_rank=sender.tp_rank, dp_rank=sender.dp_rank, layer_roles=roles, eligible_observation=True),
        )
        self.job_limit = self.capture.capacity // 2
        self.events = RequestEvents(config, self.capture, sender.external_id, "P")
        if config.detail_level == "detail":
            if sender.config.npu_hbm_push:
                self.prefill_trace = _PrefillTrace(self.events)
            for pool in getattr(sender, "_control_pools", {}).values():
                pool.checkout_observer = self._checkout

    def _checkout(self, endpoint, message, start, end, acquired):
        """Measure lease wait and idle validation only, excluding dial and RPC."""
        if self.capture.stop.is_set():
            return
        if message["op"] in TARGET_BATCH_OPERATIONS or message["op"] == "ack_transfer":
            if not self.config.selects(message["request"]):
                return
            context = dict(
                request=_text(message["request"]),
                generation=_text(message["generation"]),
                batch_size=len(message["jobs"] if message["op"] == "ack_transfer" else message["items"]),
            )
        elif message["op"] == "plan":
            if not self.config.selects(message["request"]):
                return
            context = {key: message[key] for key in ("request", "generation", "layer", "first", "tokens")}
        elif self.lock.acquire(blocking=False):
            try:
                context = self.jobs.get(message.get("job"))
            finally:
                self.lock.release()
        else:
            self.capture.drop("job_lock")
            return
        if context:
            self.capture.emit(
                dict(
                    context,
                    kind="phase",
                    name="P.pool_wait." + message["op"],
                    peer=endpoint,
                    job=message.get("job"),
                    start_ns=start,
                    end_ns=end,
                    success=acquired,
                )
            )

    def record(self, event, **fields):
        token = self.events.record(event, **fields)
        if self.layer_observer is not None:
            self.layer_observer.scope(event, fields, token)
        return token

    def bind_model(self, model):
        if self.layer_observer is not None or not self.events.config.layer_compute or not self.layer_eager:
            return
        try:
            from kvaf_pd_layer_observer import LayerObserver

            self.layer_observer = LayerObserver(self.events, self.sender)
            self.layer_observer.bind(model)
        except Exception:
            self.events.capture.fail("layer observer setup failed; native model retained")

    def snapshot(self):
        return dict(
            super().snapshot(),
            **(self.events.snapshot() if self.events else {}),
            **(dict(idle_source_skips=self.prefill_trace.idle_skips) if self.prefill_trace else {}),
            layer_compute=dict(
                requested=bool(self.events and self.events.config.layer_compute),
                observation="host_call_only",
                hooked_layers=len(self.layer_observer.handles) // 2 if self.layer_observer else 0,
                enforce_eager=self.layer_eager,
            ),
        )


class WorkerObserver:
    def __init__(self, config, header, external_id, receiver=None):
        self.events = None
        self._receiver = weakref.ref(receiver) if receiver is not None else None
        self.capture = Capture(config, dict(header, role="D_worker"), self.snapshot)
        self.events = RequestEvents(config, self.capture, external_id, "D")

    def record(self, event, **fields):
        return self.events.record(event, **fields)

    def snapshot(self):
        state = self.events.snapshot() if self.events else {}
        receiver = self._receiver() if self._receiver is not None else None
        if receiver is not None:
            admission = receiver.runtime.npu_pull_admission
            if admission is not None:
                state["npu_pull_admission"] = admission.snapshot()
        return state


class PrefillSchedulerObserver:
    def __init__(self, config, header):
        from vllm.v1.engine import EngineCoreEventType

        from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import get_external_request_id

        # vLLM records scheduler events with monotonic(); worker capture uses
        # perf_counter_ns(). Only import events when both use the same clock.
        if time.get_clock_info("monotonic").implementation != time.get_clock_info("perf_counter").implementation:
            raise ValueError("P scheduler and KV source observations require the same monotonic clock")
        self.config = config
        self.event_type = EngineCoreEventType
        self.external_id = get_external_request_id
        self.capture = Capture(config, header, dict)

    def observe(self, output, send_requests):
        if self.capture.stop.is_set() or not output.scheduled_new_reqs:
            return
        try:
            self._observe(output.scheduled_new_reqs, send_requests)
        except Exception:
            self.capture.fail("prefill scheduling observation failed")

    def _observe(self, new_requests, send_requests):
        for new_request in new_requests:
            info = send_requests.get(new_request.req_id)
            if info is None:
                continue
            request = info.request
            if request.num_preemptions or not request.events:
                continue
            external = self.external_id(request.request_id)
            if not self.config.selects(external):
                continue
            queued = scheduled = None
            for event in request.events:
                if event.type == self.event_type.QUEUED and queued is None:
                    queued = event.timestamp
                elif event.type == self.event_type.SCHEDULED:
                    scheduled = event.timestamp
                    break
            if queued is None or scheduled is None or not 0 < queued <= scheduled:
                continue
            context = dict(
                kind="milestone",
                request=_text(external),
                generation=_text(request.kv_transfer_params["kvaf_generation"]),
                success=True,
                observation="native_scheduler_event",
            )
            for name, stamp in (("P_PREFILL_QUEUED", queued), ("P_PREFILL_FIRST_SCHEDULED", scheduled)):
                self.capture.emit(dict(context, name=name, time_ns=round(stamp * 1_000_000_000)))


class SchedulerObserver(BatchObserver):
    def __init__(self, config, header, external_id):
        self.events = None
        self.admission = None
        super().__init__(config, header)
        self.events = RequestEvents(config, self.capture, external_id, "D_scheduler")
        if config.decode_admission:
            from kvaf_pd_admission import DecodeAdmission

            # Share the existing in-flight state budget with the detail sampler.
            self.admission = DecodeAdmission(self.capture)
            self.events.limit -= self.admission.limit

    def record(self, event, **fields):
        if self.admission is not None and event in ("request_bound", "request_released"):
            self.admission.lifecycle(event, fields)
        return self.events.record(event, **fields)

    def snapshot(self):
        state = dict(super().snapshot(), **(self.events.snapshot() if self.events else {}))
        if self.admission is not None:
            state.update(self.admission.snapshot())
        return state

    def observe(self, output):
        super().observe(output)
        try:
            self.record("scheduled", request_ids=tuple(output.num_scheduled_tokens))
        except Exception:
            self.capture.fail("request scheduling observation failed")
