# SPDX-License-Identifier: Apache-2.0
"""Batched control metadata with independent single-layer WRITE submissions."""

from concurrent.futures import CancelledError, Future
from dataclasses import dataclass
from functools import partial
from threading import Lock
from uuid import uuid4

from .control import MAX_MESSAGE_BYTES, MAX_PLAN_BYTES, PLAN_FRAGMENTS_V1
from .layout import BLOCK_SIZE, MAX_SEGMENTS
from .observation import ObservedLock, notify
from .push import PUSH_BATCH_BYTES, SOURCE_PUSH_V1
from .push_dispatch import PendingPush, when_ready
from .push_plan import expand_push_pages


def fits_control_frame(tokens, width, *, allow_fragments=False):
    # Keep the same mode for a generation, even if its block table grows.
    # Budget two indexer segments per page (three 64-bit vectors), block
    # tables and serialization overhead, plus the main tail and job headers.
    pages = (tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
    # Also bounds the D reply before Plan installation. Even a draft layer
    # has at most three planes per page, each with three <= 64-bit integers.
    return width * (4096 + 128 * pages) <= (MAX_PLAN_BYTES if allow_fragments else MAX_MESSAGE_BYTES)


@dataclass
class RequestPlan:
    """One producer frame, TP contributor and peer. Only the first group writes entries."""

    ready: Future | None = None
    entries: dict | None = None


def _write_groups(jobs, max_bytes):
    """Pack whole, already granted jobs without splitting a job across WRITEs."""
    group = []
    independent = []
    size = segments = 0
    for job in jobs:
        _, reply, _, _ = job
        if (
            reply["count"]["npu"] != 1
            or "resident_pages" in reply
            or not reply.get("push_granted")
            or "verify" in reply
            or reply.get("trace")
        ):
            # A missing grant may require a blocking RPC. Do not include
            # its descriptors in another request's authorized WRITE.
            # A resident-only leader writes a different MR from its layer.
            independent.append(job)
            continue
        (batch,) = reply["push"]
        sources, destinations, lengths = batch
        count = len(lengths)
        if not count or len(sources) != count or len(destinations) != count or min(lengths) <= 0:
            raise ValueError("invalid Target WRITE descriptor list")
        nbytes = sum(lengths)
        if group and (segments + count > MAX_SEGMENTS or size + nbytes > max_bytes):
            yield group
            group = []
            size = segments = 0
        group.append(job)
        segments += count
        size += nbytes
    if group:
        yield group
    for job in independent:
        yield [job]


class TargetBatch:
    """Share only immutable metadata. Each lane keeps its own WRITE stream and CPU Ready."""

    _recorders = None

    def __init__(self, sender, endpoint, members, layers, acks):
        self.sender = sender
        self.endpoint = endpoint
        self.layers = layers
        if acks is not None and endpoint not in sender._batch_ack_peers:
            acks = None
        self.requests = tuple((item, plan, acks[item[0]] if acks is not None else None) for item, _, plan in members)
        self.planned = Future()
        self._plans = None
        self._submitted = False

    def submit(self, executor, identity, names, ready, events):
        # Only the first lane issues Plan. Its sibling is woken by the reply,
        # never by a worker waiting on another issuer or holding a source lock.
        leader = not self._submitted
        self._submitted = True
        # Drop the native events on the bound issuer, not the control
        # completion thread that may keep the plans alive longer.
        start = partial(self._issue, names, leader, events)
        (future,) = executor.submit_requests(
            self.endpoint,
            names[0],
            ready if leader else self.planned,
            [(identity, start)],
            slots=len(names) * len(self.requests),
        )
        if leader:
            planned = self.planned

            def propagate(done):
                # Includes failures before start(), e.g. a poisoned source or
                # a failed Event. Never strand the secondary queue on shutdown.
                if not planned.done():
                    error = CancelledError() if done.cancelled() else done.exception()
                    planned.set_exception(error or RuntimeError("Target issuer ended without a Plan"))

            future.add_done_callback(propagate)
        return future

    def _plan(self, item, plan, *, transfer=False, skipped=False):
        sender = self.sender
        req_id, request, generation = item
        endpoint, ratio, member, d_rank = sender._route(request)
        if sender.request_observer is not None:
            # Eligibility belongs to this group, even if its addresses
            # were planned before the corresponding Event was recorded.
            for layer in self.layers:
                for name in ("P_EXECUTOR_ENTER", "P_SEND_STARTED"):
                    notify(sender.request_observer, "p_task", name=name, layer=layer, requests=(item,))
                notify(
                    sender.request_observer,
                    "p_eligible",
                    layer=layer,
                    request_id=req_id,
                    request=request,
                    generation=generation,
                    member=member,
                    ratio=ratio,
                    peer=endpoint,
                )
        if plan is not None and plan.ready is not self.planned:
            # PushPipeline admitted this group only after the first reply.
            return plan.entries
        names = self.layers if plan is None else sender._target_names
        # _group_by_peer froze each table as a tuple. Pickle encodes the
        # same tuple once even across layers with different plane layouts.
        items = tuple((uuid4().hex, layer, sender.memories[layer].tables(request.local_block_ids)) for layer in names)
        shared = dict(
            request=sender.external_id(req_id),
            generation=generation,
            cohort=f"{sender.producer.rsplit(':', 1)[0]}:{d_rank}",
            first=request.local_transed_tokens // BLOCK_SIZE,
            tokens=min(request.local_computed_tokens, request.prompt_len),
            final=request.chunk_finish,
            member=member,
            ratio=ratio,
            draft_skipped=skipped,
        )
        op = "plan_transfer" if transfer else ("plan_batch" if plan is None else "plan_request")
        if transfer and not fits_control_frame(shared["tokens"], len(items)):
            # Sender validated the peer before admitting this frame. Small
            # requests keep their existing wire format on both sides.
            shared[PLAN_FRAGMENTS_V1] = True
        wire_items = items
        if transfer and sender.config.optimize_push_address:
            # K reads only member zero's full Target pages from P. The
            # complete source tables remain on P until the WRITE retires.
            shared[SOURCE_PUSH_V1] = True
            wire_items = tuple(
                (job, layer, {"main": tables["main"]} if member == 0 and sender.memories[layer].offload_main else {})
                for job, layer, tables in items
            )
        replies = sender._retry_push_metadata(endpoint, dict(shared, op=op, items=wire_items))
        entries = {
            layer: (dict(shared, op="plan", job=key, layer=layer, tables=tables), reply)
            for (key, layer, tables), reply in zip(items, replies, strict=True)
        }
        if sender._resident_writers is not None and member == 0:
            # Siblings can be in a different control batch or source lane.
            # Retain this frame's immutable tables locally, never in an RPC.
            for message, reply in entries.values():
                if "resident_pages" in reply:
                    message["resident_blocks"] = request.local_block_ids
        if plan is not None:
            plan.entries = entries
        return entries

    def _prepare(self):
        plans = []
        try:
            for item, plan, _ in self.requests:
                plans.append(self._plan(item, plan))
        except Exception as exc:
            # No lane has seen the gate yet. Retire only known, unissued
            # grants. A lost Plan reply must never be treated as a grant.
            for entries, (_, plan, acks) in zip(plans, self.requests):
                for layer, (message, reply) in entries.items():
                    if plan is not None and plan.ready is not self.planned and layer not in self.layers:
                        continue  # Another lane group owns this entry.
                    if not reply["count"]["npu"] and reply["count"]["cpu"]:
                        exc.add_note(f"Retaining CPU-only Plan {reply['job']} without a Ready")
                        continue
                    failed = dict(state="failed", error="Sibling Target Plan failed") if reply["count"]["npu"] else None
                    try:
                        self.sender._complete_job(
                            self.endpoint, reply["job"], message["generation"], push_result=failed, target_acks=acks
                        )
                    except Exception as secondary:
                        exc.add_note(f"Retiring unissued Plan {reply['job']} failed: {secondary!r}")
            raise
        return plans

    def _issue(self, names, leader, events):
        if leader:
            # The callback on a tracked read retains the gate. Do not store
            # the (potentially large) offset vectors in the gate itself.
            self._plans = self._prepare()
            self.planned.set_result(None)
        sender = self.sender
        pending = []
        # A request recorder collects each member's proof directly. Other
        # modes collect a list per lane and publish it during FIFO retirement.
        proofs = [[] for _ in self.requests] if self._recorders is None else ()
        try:
            for layer in names:
                registration = sender.registrations[self.endpoint, layer]
                operation = registration.owner.operation(sender.config.timeout)
                if sender.request_observer is not None:
                    context = self._plans[0][layer][0]
                    if len(self.requests) > 1:
                        context = dict(layer=layer, requests=tuple(item for item, _, _ in self.requests))
                    operation = ObservedLock(operation, sender.request_observer, context, name="P.source_group_wait")
                with operation:
                    self._issue_layer(layer, registration, events[layer][0], pending, self._recorders or proofs)
        except BaseException as exc:
            # A later failed WRITE cannot abandon an already issued DMA.
            try:
                self._finish(pending, proofs)
            except BaseException as secondary:
                exc.add_note(f"Draining issued Target layers also failed: {secondary!r}")
            raise
        # The CPU dispatcher is FIFO through Ready release for this physical
        # source. The last CPU future covers the entire lane, including errors.
        last = next((task.cpu for task in reversed(pending) if task.cpu is not None), None)
        return PendingPush(last, partial(self._finish, pending, proofs))

    def _issue_layer(self, layer, registration, event, pending, proofs):
        if len(self.requests) == 1:
            message, reply = self._plans[0][layer]
            pending.append(
                self.sender._pipeline_target(
                    self.endpoint, registration, message, reply, event, None, self.requests[0][2], proofs=proofs[0]
                )
            )
            return
        jobs = [
            (*plans[layer], acks, results) for plans, (_, _, acks), results in zip(self._plans, self.requests, proofs)
        ]
        if (
            self._recorders is None
            and self.sender.config.request_level_transfer
            and all(not job[1]["count"]["npu"] for job in jobs)
        ):
            cpus = self._submit_cpu_group(registration, event, jobs)
            self._defer_group(jobs, pending, cpus, None)
            return
        limit = self.sender._target_write_bytes if self.sender.memories[layer].offload_main else PUSH_BATCH_BYTES
        for group in _write_groups(jobs, limit):
            if len(group) > 1:
                self._issue_shared(registration, event, group, pending)
            else:
                message, reply, acks, results = group[0]
                pending.append(
                    self.sender._pipeline_target(
                        self.endpoint, registration, message, reply, event, None, acks, proofs=results
                    )
                )

    def _submit_cpu_group(self, registration, event, jobs):
        # One FIFO entry per layer. The SDK still requires a distinct Ready
        # and a confirmed release before this source can serve the next job.
        pulls = [(message, reply) for message, reply, _, _ in jobs if reply["count"]["cpu"]]
        if not pulls:
            return [None] * len(jobs)

        def pull():
            for message, reply in pulls:
                self.sender._send_push_cpu_pull(self.endpoint, registration, message, reply, event)

        cpu = self.sender._push_cpu_executor.submit(registration.owner.identity, pull)
        return [cpu if reply["count"]["cpu"] else None for _, reply, _, _ in jobs]

    def _issue_shared(self, registration, event, jobs, pending):
        sender = self.sender
        # A single registered layer, peer and stream. Concatenate offsets
        # only. The SDK validates destination ranges against this MR.
        vectors = ([], [], [])
        for _, reply, _, _ in jobs:
            for output, offsets in zip(vectors, reply["push"][0]):
                output.extend(offsets)
        cpus = []
        outcome = None
        try:
            if self._recorders is None and sender.config.request_level_transfer:
                cpus = self._submit_cpu_group(registration, event, jobs)
            else:
                # Individual release signals, still FIFO on the physical
                # source and still one combined WRITE for the whole group.
                for message, reply, _, _ in jobs:
                    cpus.append(sender._submit_target_cpu(self.endpoint, registration, message, reply, event))
            outcome = self._write_shared(registration, jobs, vectors)
            if outcome["state"] != "done":
                self._report_write(jobs, outcome)
                if outcome["state"] == "unresolved":
                    raise RuntimeError(outcome["error"])
                outcome = None  # D already has the proof, even if a CPU Pull fails.
        except BaseException as exc:
            if outcome is None:
                # Only a failed CPU submission proves WRITE was never called.
                state = "failed" if len(cpus) < len(jobs) else "unresolved"
                try:
                    self._report_write(jobs, dict(state=state, error=str(exc)))
                except Exception as secondary:
                    exc.add_note(f"Reporting Target WRITE failed: {secondary!r}")
            for cpu in cpus:
                if cpu is not None:
                    try:
                        cpu.result()
                    except Exception as secondary:
                        exc.add_note(f"Draining CPU Pull also failed: {secondary!r}")
            raise
        self._defer_group(jobs, pending, cpus, outcome)

    def _defer_group(self, jobs, pending, cpus, outcome):
        for (message, _, acks, results), cpu in zip(jobs, cpus):
            identity = dict(job=message["job"], generation=message["generation"])
            pending.append(
                self.sender._defer_target(self.endpoint, message, identity, cpu, outcome, None, acks, results)
            )

    def _report_write(self, jobs, outcome):
        # Do not let one missing ACK strand the other destination grants.
        failure = None
        for message, _, _, _ in jobs:
            identity = dict(job=message["job"], generation=message["generation"])
            try:
                self.sender._retry_push_metadata(self.endpoint, dict(identity, op="push_result", push_result=outcome))
            except Exception as exc:
                failure = failure or exc
        if failure is not None:
            raise failure

    def _write_shared(self, registration, jobs, vectors):
        sender = self.sender
        target, stream = sender._push_groups[registration.owner.identity]
        observer = sender.request_observer
        if observer is not None:
            tokens = [
                notify(
                    observer,
                    "begin",
                    name="connector.push_write",
                    context=dict(
                        message,
                        peer=self.endpoint,
                        path="npu",
                        batch=0,
                        write_id=jobs[0][0]["job"],
                        write_requests=len(jobs),
                    ),
                )
                for message, _, _, _ in jobs
            ]
        state = "unresolved"
        try:
            state, detail = sender._push_initiator.batch_write(
                target, registration.metadata.mr_id + 1, *vectors, stream=stream
            )
        finally:
            if observer is not None:
                for token in tokens:
                    notify(observer, "end", token=token, success=state == "done")
        if state == "done":
            return dict(state="done", digests=None)
        return dict(state="failed" if state == "failed" else "unresolved", error=detail)

    def _finish(self, pending, proofs):
        failure = None
        for task in pending:
            try:
                task.finish()
            except BaseException as exc:
                # Each failing CPU branch still owes D its own WRITE outcome.
                failure = failure or exc
        for (item, _, acks), results in zip(self.requests, proofs):
            if results:
                try:
                    self._confirm(item, acks, tuple(results))
                except BaseException as exc:
                    failure = failure or exc
        if failure is not None:
            raise failure

    def _confirm(self, item, acks, proofs):
        sender = self.sender
        req_id, _, generation = item
        message = dict(op="complete_batch", generation=generation, request=sender.external_id(req_id), items=proofs)
        try:
            sender._call(self.endpoint, message)
        except OSError:
            # D may have published only a prefix before losing the reply.
            # Recover by identity. Never resubmit the READ or WRITE.
            for key, outcome in proofs:
                identity = dict(job=key, generation=generation)
                status = sender._call(self.endpoint, dict(identity, op="status"))
                if status["done"]:
                    sender._ack_job(self.endpoint, identity, acks)
                else:
                    sender._complete_job(self.endpoint, key, generation, push_result=outcome, target_acks=acks)
            return
        for key, _ in proofs:
            sender._ack_job(self.endpoint, dict(job=key, generation=generation), acks)


class RequestBatch(TargetBatch):
    """Plan a final frame off the model thread and issue only single-MR tasks."""

    def __init__(self, sender, endpoint, requests):
        super().__init__(sender, endpoint, ((item, None, None) for item in requests), tuple(sender.memories), None)
        self._lock = Lock()
        self._proofs = {item[0]: [] for item in requests}

    def submit_transfer(self, planner, event, ready, skipped, *, production=None):
        # A failed dispatcher may reject a queued task before it ever runs.
        # Both planning and every data task must succeed before source reuse.
        issued = planner.submit(self.endpoint, self._start, event, ready, skipped, production)
        return when_ready((issued, self.planned))

    def _start(self, event, ready, skipped, production=None):
        # Early Plan only needs the immutable tables. In that case the
        # pipeline admits each source independently on its production gate.
        if production is None:
            ready.result()
        self._plans = []
        try:
            for item, _, _ in self.requests:
                entries = self._plan(item, None, transfer=True, skipped=skipped)
                self._plans.append(entries)
                if production is not None:
                    production.check_planning()
                if self.sender.config.optimize_push_address:
                    # A failed expansion still owns D's entire receipt and
                    # must take the same unissued cleanup path as a late grant.
                    expand_push_pages(self.sender, self.endpoint, entries)
                self._ensure_grants(item, entries)
            # Even an open production gate cannot have issued any task
            # from this batch before _enqueue_layers.
            if production is not None:
                production.check_planning()
        except Exception as exc:
            # Nothing has reached an issuer. Retire only acknowledged Plans,
            # including any CPU-only contributions that never created a Ready.
            self._abandon(exc)
            raise
        events = production.events if production is not None else dict.fromkeys(self.layers, (event, ready))
        try:
            tasks = self._enqueue_layers(events)
        except Exception as exc:
            # A failed first event can poison an issuer while this thread
            # is still enqueueing the rest of the same (unissued) Plan.
            if production is not None and production.failure is not None and not production.released:
                self._abandon(exc)
            raise
        finished = self.planned

        def retire(done):
            failure = CancelledError() if done.cancelled() else done.exception()
            if failure is None:
                finished.set_result(None)
            elif production is not None and production.failure is not None and not production.released:
                # All gates failed before the first source became eligible.
                # Never report unissued after even a single gate has opened.
                self.sender._target_completions.submit(self._abandon, failure, finished)
            else:
                finished.set_exception(failure)

        when_ready(tasks).add_done_callback(retire)

    def _enqueue_layers(self, events):
        req_id, _, generation = self.requests[0][0]
        tasks = []
        for layer in self.layers:
            executor = self.sender._executors[self.sender._layer_group[layer]]
            issue = partial(self._issue, (layer,), False, events)
            tasks.extend(
                executor.submit_requests(
                    self.endpoint, layer, events[layer][1], [((req_id, generation), issue)], slots=len(self.requests)
                )
            )
        return tasks

    def _abandon(self, failure, finished=None):
        for (item, _, _), entries in zip(self.requests, self._plans):
            try:
                empty = tuple((msg["job"], None) for msg, _ in entries.values())
                self._complete_transfer(item, empty, unissued=True)
            except Exception as secondary:
                failure.add_note(f"Retaining unconfirmed transfer for {item[0]}: {secondary!r}")
        if finished is not None:
            finished.set_exception(failure)

    def _ensure_grants(self, item, entries):
        # A late D seed fence is shared by the request. Resolve it once
        # before admitting any layer to a WRITE lane or a CPU Ready queue.
        pending = [reply for _, reply in entries.values() if reply["count"]["npu"] and not reply.get("push_granted")]
        if not pending:
            return
        req_id, _, generation = item
        grant = dict(
            op="push_grant",
            request=self.sender.external_id(req_id),
            generation=generation,
            job=pending[0]["job"],
            jobs=tuple(msg["job"] for msg, _ in entries.values()),
        )
        if self.sender._retry_push_metadata(self.endpoint, grant) is not True:
            raise RuntimeError("D rejected request WRITE authorization")
        for reply in pending:
            reply["push_granted"] = True

    def _confirm(self, item, acks, proofs):
        req_id = item[0]
        with self._lock:
            if self._proofs is None:
                return  # A failed batch may still have CPU callbacks in flight.
            results = self._proofs[req_id]
            results.extend(proofs)
            if len(results) < len(self.layers):
                return  # Free this lane immediately. Later layers may need its slot.
            del self._proofs[req_id]
        # Only the last retiree sends metadata. The ordered job IDs are
        # stable across retries, even when layers completed out of order.
        self._on_request_ready(item, tuple(results))

    def _on_request_ready(self, item, proofs):
        self._complete_transfer(item, proofs)

    def _complete_transfer(self, item, results, *, unissued=False):
        req_id, _, generation = item
        identity = dict(request=self.sender.external_id(req_id), generation=generation)
        message = dict(identity, op="complete_transfer", items=results)
        if unissued:
            message["unissued"] = True
        confirmed = self.sender._retry_push_metadata(self.endpoint, message)
        if self.sender.config.optimize_request_completion_queue and confirmed is not True:
            raise RuntimeError("D did not confirm request transfer completion")
        jobs = tuple(key for key, _ in results)
        self.sender._ack_cleanup(self.endpoint, dict(identity, op="ack_transfer", jobs=jobs, job=jobs[-1]))


class IndependentRequestBatch(RequestBatch):
    """Keep batched WRITEs and lane admission, detach only the release proofs."""

    def __init__(self, sender, endpoint, requests):
        super().__init__(sender, endpoint, requests)
        self._results = {item[0]: Future() for item in requests}
        if len(requests) > 1:
            self._recorders = [partial(self._issued, item) for item in requests]

    def submit_members(self, planner, event, ready, skipped, *, production=None):
        aggregate = self.submit_transfer(planner, event, ready, skipped, production=production)
        aggregate.add_done_callback(self._check_batch)
        return self._results

    def _check_batch(self, done):
        # Includes failures before the issuer starts, including the production
        # Event and the Plan. Never grant a source release on an error.
        error = CancelledError() if done.cancelled() else done.exception()
        if error is not None:
            with self._lock:
                failed = [self._results[key] for key in self._proofs]
                self._proofs = None
            for result in failed:
                result.set_exception(error)
        else:
            # All issue/retire tasks have drained. Break callback references
            # to the batch so large per-layer plan tables can be freed now.
            self._recorders = self.planned = self._plans = None

    def _issued(self, item, proof, cpu):
        # The WRITE has returned. A CPU release can arrive in either order.
        if cpu is None:
            self._record(item, proof, None)
        else:
            cpu.add_done_callback(partial(self._record, item, proof))

    def _record(self, item, proof, cpu):
        if cpu is not None and (cpu.cancelled() or cpu.exception() is not None):
            return  # The ordinary lane drain forwards the WRITE proof and raises.
        self._confirm(item, None, (proof,))

    def _on_request_ready(self, item, proofs):
        # A singleton needs no per-job callback. Its normal lane drain
        # reaches this same join and hands off the final RPC immediately.
        result = self._results[item[0]]
        try:
            self.sender._target_completions.submit(self._retire, item, proofs, result)
        except BaseException as exc:
            result.set_exception(exc)

    def _retire(self, item, proofs, result):
        try:
            self._complete_transfer(item, proofs)
        except BaseException as exc:
            result.set_exception(exc)
        else:
            result.set_result(None)
