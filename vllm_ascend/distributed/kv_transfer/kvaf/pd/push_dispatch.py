# SPDX-License-Identifier: Apache-2.0
"""Bounded Push workers for one group of registered P sources."""

from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import chain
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
    """The WRITE has returned. Retire after CPU Pull or its deferred Complete."""

    cpu: Future
    finish: Callable[[], None]


@dataclass
class _Layer:
    name: str
    start: Callable[[], PendingPush | None]
    result: Future | None = None
    pending: PendingPush | None = None


@dataclass
class _RequestLayer(_Layer):
    request: tuple[str, str] = field(kw_only=True)
    ready: Future = field(kw_only=True)


class _RequestQueue:
    """Round-robin between requests, FIFO within each request generation."""

    def __init__(self):
        self._requests: OrderedDict[tuple[str, str], deque[_RequestLayer]] = OrderedDict()

    def extend(self, tasks):
        for task in tasks:
            queue = self._requests.get(task.request)
            if queue is None:
                queue = self._requests[task.request] = deque()
            queue.append(task)

    def take(self, issued):
        for key, queue in self._requests.items():
            task = queue[0]
            if not task.ready.done():
                continue
            # The D cursor belongs to (generation, layer, TP member), not
            # the entire peer. Other requests can use the lookahead slot.
            if issued and issued[0].request == key and issued[0].name == task.name:
                continue
            break
        else:
            return None
        if len(queue) == 1:
            del self._requests[key]
        else:
            self._requests.move_to_end(key)
        return queue.popleft()

    def __bool__(self):
        return bool(self._requests)

    def __iter__(self):
        return chain.from_iterable(self._requests.values())

    def clear(self):
        self._requests.clear()


@dataclass
class _Lane:
    queued: deque[_Layer] | _RequestQueue = field(default_factory=deque)
    issued: deque[_Layer] = field(default_factory=deque)
    busy: bool = False
    failure: BaseException | None = None


class PushPipeline:
    """One WRITE stream per peer, with at most one layer of lookahead.

    Only a worker may advance a lane. CPU callbacks only wake the worker
    pool, so neither a blocked Pull nor a Complete RPC holds the other pool.
    Retire in issue order, including across frames and on failure.
    """

    def __init__(self, group, workers, *, schedule_requests=False):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"kvaf-pd-{group}")
        self._condition = Condition()
        self._lanes = defaultdict(lambda: _Lane(queued=_RequestQueue())) if schedule_requests else defaultdict(_Lane)
        self._overlap_complete = schedule_requests and workers > 1
        self._closed = False

    def submit(self, peer, layer, starts):
        # The caller tracks the entire peer subset as one physical read.
        tasks = [_Layer(layer, start) for start in starts]
        result = Future()
        tasks[-1].result = result
        self._enqueue(peer, tasks)
        return result

    def submit_requests(self, peer, layer, ready, starts):
        tasks = [_RequestLayer(layer, start, Future(), request=identity, ready=ready) for identity, start in starts]
        needs_wake = not ready.done()
        lane = self._enqueue(peer, tasks, schedule=not needs_wake)
        # A layer shares a single producer Event across all its requests.
        # A late callback can run inline, so register outside the condition.
        if needs_wake:
            ready.add_done_callback(lambda _: self._wake(lane))
        return [task.result for task in tasks]

    def _enqueue(self, peer, tasks, *, schedule=True):
        with self._condition:
            if self._closed:
                raise RuntimeError("Push pipeline is closed")
            lane = self._lanes[peer]
            if lane.failure is not None:
                raise RuntimeError(f"Push source for {peer} has an unresolved operation") from lane.failure
            lane.queued.extend(tasks)
            if schedule:
                self._schedule(lane)
            return lane

    def _schedule(self, lane):
        # Called under the condition. Do not advance a request's layer
        # cursor before D has confirmed Complete for its previous chunk.
        if lane.busy or lane.failure is not None:
            return
        if lane.issued:
            head = lane.issued[0]
            if head.pending is None or head.pending.cpu.done():
                if self._overlap_complete and self._try_complete_and_issue(lane, head):
                    return
                lane.busy = True
                self._pool.submit(self._run, lane, head, True)
                return
            if len(lane.issued) == 2:
                return
        if not lane.queued:
            return
        if isinstance(lane.queued, _RequestQueue):
            task = lane.queued.take(lane.issued)
            if task is None:
                return
        else:
            if lane.issued and lane.queued[0].name == lane.issued[0].name:
                return
            task = lane.queued.popleft()
        lane.busy = True
        self._pool.submit(self._run, lane, task, False)

    def _try_complete_and_issue(self, lane, head):
        if len(lane.issued) != 1 or head.pending is None or not lane.queued:
            return False
        cpu = head.pending.cpu
        if cpu.cancelled() or cpu.exception() is not None:
            return False
        sibling = lane.queued.take(lane.issued)
        if sibling is None:
            return False
        # The CPU Ready is released and WRITE has returned. Only the
        # control RPC may overlap another issue on this physical source.
        # Submit it first so even a failing sibling can drain it in _fail.
        lane.busy = True
        completion = self._pool.submit(head.pending.finish)
        head.pending = PendingPush(completion, completion.result)
        completion.add_done_callback(lambda _: self._wake(lane))
        self._pool.submit(self._run, lane, sibling, False)
        return True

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
                if isinstance(task, _RequestLayer):
                    task.ready.result()  # Already done. Propagate event errors before Plan.
                task.pending = task.start()
                if (
                    task.pending is not None
                    and not lane.issued
                    and task.pending.cpu.done()
                    and not self._overlap_complete
                ):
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
            self._condition.wait_for(
                lambda: all(not lane.busy and not lane.issued and not lane.queued for lane in self._lanes.values())
            )
        self._pool.shutdown(wait=wait)
