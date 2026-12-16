# SPDX-License-Identifier: Apache-2.0
"""Bounded Push workers for one group of registered P sources."""

from collections import defaultdict, deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Condition, Lock


class PushDispatcher:
    """One FIFO per peer, round-robin between ready peers.

    Each peer owns a different Ready sequence and WRITE stream in this
    group. Only its head may run. Workers never wait on queued futures.
    """

    def __init__(self, group, workers):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"kvaf-pd-{group}")
        self._lock = Lock()
        self._ready = deque()
        self._queues = {}
        self._failed = {}
        self._closed = False

    def submit(self, peer, send, *args):
        future = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("Push dispatcher is closed")
            if peer in self._failed:
                raise RuntimeError(f"Push source for {peer} has an unresolved operation") from self._failed[peer]
            if peer not in self._queues:
                # One drain per busy peer. It may serve a different peer on
                # its next turn. No resubmission is needed during shutdown.
                self._pool.submit(self._drain)
                self._queues[peer] = deque()
                self._ready.append(peer)
            self._queues[peer].append((future, send, args))
        return future

    def _drain(self):
        while True:
            with self._lock:
                peer = self._ready.popleft()
                queue = self._queues[peer]
                future, send, args = queue.popleft()
            try:
                send(*args)
            except BaseException as exc:
                # A failed predecessor must never be bypassed, even if it
                # failed before entering the registration owner lock.
                with self._lock:
                    self._failed[peer] = exc
                    del self._queues[peer]
                future.set_exception(exc)
                for pending, _, _ in queue:
                    pending.set_exception(exc)
                return
            future.set_result(None)
            with self._lock:
                if not queue:
                    del self._queues[peer]
                    return
                self._ready.append(peer)

    def shutdown(self, *, wait):
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=wait)


@dataclass
class PendingPush:
    """The WRITE has returned. Complete still needs the original CPU result."""

    cpu: Future
    finish: Callable[[], None]


@dataclass
class _Layer:
    name: str
    start: Callable[[], PendingPush | None]
    result: Future | None = None
    pending: PendingPush | None = None


@dataclass
class _Lane:
    queued: deque[_Layer] = field(default_factory=deque)
    issued: deque[_Layer] = field(default_factory=deque)
    busy: bool = False
    failure: BaseException | None = None


class PushPipeline:
    """One WRITE stream per peer, with at most one layer of lookahead.

    Only a worker may advance a lane. CPU callbacks only wake the worker
    pool, so neither a blocked Pull nor a Complete RPC holds the other pool.
    Retire in submission order, including across frames and on failure.
    """

    def __init__(self, group, workers):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"kvaf-pd-{group}")
        self._condition = Condition()
        self._lanes = defaultdict(_Lane)
        self._closed = False

    def submit(self, peer, layer, starts):
        # The caller tracks the entire peer subset as one physical read.
        tasks = [_Layer(layer, start) for start in starts]
        result = Future()
        tasks[-1].result = result
        with self._condition:
            if self._closed:
                raise RuntimeError("Push pipeline is closed")
            lane = self._lanes[peer]
            if lane.failure is not None:
                raise RuntimeError(f"Push source for {peer} has an unresolved operation") from lane.failure
            lane.queued.extend(tasks)
            self._schedule(lane)
        return result

    def _schedule(self, lane):
        # Called under the condition. Never issue a second chunk of the
        # same layer before D has confirmed Complete for its predecessor.
        if lane.busy or lane.failure is not None:
            return
        if lane.issued:
            head = lane.issued[0]
            if head.pending is None or head.pending.cpu.done():
                lane.busy = True
                self._pool.submit(self._run, lane, head, True)
                return
            if len(lane.issued) == 2 or not lane.queued or lane.queued[0].name == head.name:
                return
        if lane.queued:
            lane.busy = True
            self._pool.submit(self._run, lane, lane.queued.popleft(), False)

    def _wake(self, lane):
        with self._condition:
            self._schedule(lane)

    def _run(self, lane, task, retire):
        # busy grants this worker exclusive access to issued. The submitter
        # only appends to queued, and callbacks cannot advance a busy lane.
        try:
            if retire:
                if task.pending is not None:
                    task.pending.finish()
                lane.issued.popleft()
            else:
                task.pending = task.start()
                if task.pending is not None and not lane.issued and task.pending.cpu.done():
                    # The Pull fit entirely inside this WRITE.
                    task.pending.finish()
                    task.pending = None
                elif task.pending is not None:
                    # add_done_callback can run inline. Register outside
                    # the lock and recheck readiness before yielding the lane.
                    task.pending.cpu.add_done_callback(lambda _: self._wake(lane))
                if task.pending is not None or lane.issued:
                    lane.issued.append(task)
                else:
                    retire = True
            if retire and task.result is not None:
                task.result.set_result(None)
        except BaseException as exc:
            self._fail(lane, task, exc)
            return

        with self._condition:
            lane.busy = False
            self._schedule(lane)
            if self._closed and not lane.busy and not lane.issued:
                self._condition.notify_all()

    def _fail(self, lane, task, exc):
        # A sibling WRITE may have already consumed its grant. Drain its
        # CPU branch and deliver its proof before surfacing the first error.
        with self._condition:
            lane.failure = exc
        for other in lane.issued:
            if other is not task and other.pending is not None:
                try:
                    other.pending.finish()
                except BaseException as secondary:
                    exc.add_note(f"Draining {other.name} also failed: {secondary!r}")
        for item in (*lane.issued, task, *lane.queued):
            if item.result is not None and not item.result.done():
                item.result.set_exception(exc)
        with self._condition:
            lane.issued.clear()
            lane.queued.clear()
            lane.busy = False
            self._condition.notify_all()

    def shutdown(self, *, wait):
        with self._condition:
            self._closed = True
            # Block new frames, but allow callbacks to schedule completion
            # until every accepted source read has a terminal result.
            self._condition.wait_for(lambda: all(not lane.busy and not lane.issued for lane in self._lanes.values()))
        self._pool.shutdown(wait=wait)
