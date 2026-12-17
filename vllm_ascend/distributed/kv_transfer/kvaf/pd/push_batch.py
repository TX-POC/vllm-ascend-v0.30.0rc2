# SPDX-License-Identifier: Apache-2.0
"""One Target Plan per request range, independent issue and retirement per source."""

from concurrent.futures import CancelledError, Future
from dataclasses import dataclass
from functools import partial
from uuid import uuid4

from .control import MAX_MESSAGE_BYTES
from .layout import BLOCK_SIZE
from .observation import ObservedLock, notify
from .push_dispatch import PendingPush


def fits_control_frame(tokens, width):
    # Keep the same mode for a generation, even if its block table grows.
    # Budget two indexer segments per page (three 64-bit vectors), block
    # tables and serialization overhead, plus the main tail and job headers.
    pages = (tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
    return width * (4096 + 128 * pages) <= MAX_MESSAGE_BYTES


@dataclass
class RequestPlan:
    """One producer frame, TP contributor and peer. Only the first group writes entries."""

    ready: Future | None = None
    entries: dict | None = None


class TargetBatch:
    """Share only immutable metadata. Each lane keeps its own WRITE stream and CPU Ready."""

    def __init__(self, sender, endpoint, item, layers, acks, request_plan=None):
        self.sender = sender
        self.endpoint = endpoint
        self.item = item
        self.layers = layers
        self.request_plan = request_plan
        self.acks = acks[item[0]] if acks is not None and endpoint in sender._batch_ack_peers else None
        self.planned = Future()
        self._plans = None
        self._submitted = False

    def submit(self, executor, identity, names, ready):
        # Only the first lane issues Plan. Its sibling is woken by the reply,
        # never by a worker waiting on another issuer or holding a source lock.
        leader = not self._submitted
        self._submitted = True
        start = partial(self._issue, names, leader)
        (future,) = executor.submit_requests(
            self.endpoint, names[0], ready if leader else self.planned, [(identity, start)], slots=len(names)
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

    def _plan(self):
        sender = self.sender
        req_id, request, generation = self.item
        endpoint, ratio, member, d_rank = sender._route(request)
        if sender.request_observer is not None:
            # Eligibility belongs to this group, even if its addresses
            # were planned before the corresponding Event was recorded.
            for layer in self.layers:
                for name in ("P_EXECUTOR_ENTER", "P_SEND_STARTED"):
                    notify(sender.request_observer, "p_task", name=name, layer=layer, requests=(self.item,))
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
        plan = self.request_plan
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
            draft_skipped=False,
        )
        op = "plan_batch" if plan is None else "plan_request"
        replies = sender._retry_push_metadata(endpoint, dict(shared, op=op, items=items))
        entries = {
            layer: (dict(shared, op="plan", job=key, layer=layer, tables=tables), reply)
            for (key, layer, tables), reply in zip(items, replies, strict=True)
        }
        if plan is not None:
            plan.entries = entries
        return entries

    def _issue(self, names, leader):
        if leader:
            # The callback on a tracked read retains the gate. Do not store
            # the (potentially large) offset vectors in the gate itself.
            self._plans = self._plan()
            self.planned.set_result(None)
        sender = self.sender
        pending, proofs = [], []
        try:
            for layer in names:
                message, reply = self._plans[layer]
                registration = sender.registrations[self.endpoint, layer]
                operation = registration.owner.operation(sender.config.timeout)
                if sender.request_observer is not None:
                    operation = ObservedLock(operation, sender.request_observer, message, name="P.source_group_wait")
                with operation:
                    pending.append(
                        sender._pipeline_target(
                            self.endpoint,
                            registration,
                            message,
                            reply,
                            self.layers[layer][0],
                            None,
                            self.acks,
                            proofs=proofs,
                        )
                    )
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

    def _finish(self, pending, proofs):
        failure = None
        for task in pending:
            try:
                task.finish()
            except BaseException as exc:
                # Each failing CPU branch still owes D its own WRITE outcome.
                failure = failure or exc
        if proofs:
            self._confirm(tuple(proofs))
        if failure is not None:
            raise failure

    def _confirm(self, proofs):
        sender = self.sender
        req_id, _, generation = self.item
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
                    sender._ack_job(self.endpoint, identity, self.acks)
                else:
                    sender._complete_job(self.endpoint, key, generation, push_result=outcome, target_acks=self.acks)
            return
        for key, _ in proofs:
            sender._ack_job(self.endpoint, dict(job=key, generation=generation), self.acks)
