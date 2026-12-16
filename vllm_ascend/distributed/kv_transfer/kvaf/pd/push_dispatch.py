# SPDX-License-Identifier: Apache-2.0
"""Bounded Push workers for one group of registered P sources."""

from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import chain
from threading import Condition, Lock

_DEFAULT_WINDOW = 2
_WIDE_WINDOW = 4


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
    """WRITE has returned. Only contributions with DDR pages have a CPU dependency."""

    cpu: Future | None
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
            for item in issued:
                if item.request == key and item.name == task.name:
                    break
            else:
                if len(queue) == 1:
                    del self._requests[key]
                else:
                    self._requests.move_to_end(key)
                return queue.popleft()
        return None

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
    completing: bool = False
    stop_issuing: bool = False
    failure: BaseException | None = None


class PushPipeline:
    """One WRITE stream per peer, with bounded lookahead.

    One issuer per lane. With a separate completion pool, one worker may
    also retire its FIFO head while the issuer is in a later Plan or WRITE.
    Callbacks only wake workers. Neither pool waits for CPU Pull on success.
    """

    def __init__(self, group, workers, *, schedule_requests=False, completions=None, wide_window=False):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"kvaf-pd-{group}")
        self._condition = Condition()
        self._lanes = defaultdict(lambda: _Lane(queued=_RequestQueue())) if schedule_requests else defaultdict(_Lane)
        self._completions = completions if schedule_requests else None
        self._window = _WIDE_WINDOW if schedule_requests and wide_window else _DEFAULT_WINDOW
        self._overlap_complete = schedule_requests and workers > 1 and self._completions is None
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
        if lane.failure is not None or (lane.busy and self._completions is None):
            return
        if lane.issued and not lane.completing:
            head = lane.issued[0]
            cpu = head.pending.cpu if head.pending is not None else None
            if cpu is None or cpu.done():
                if self._completions is None:
                    if self._overlap_complete and self._try_complete_and_issue(lane, head):
                        return
                    lane.busy = True
                    self._pool.submit(self._run, lane, head, True)
                    return
                lane.completing = True
                self._completions.submit(self._run, lane, head, True)
        if lane.busy or lane.stop_issuing or len(lane.issued) >= self._window or not lane.queued:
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
        if len(lane.issued) != 1 or head.pending is None or lane.stop_issuing or not lane.queued:
            return False
        cpu = head.pending.cpu
        if cpu is None or cpu.cancelled() or cpu.exception() is not None:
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
        self._watch(lane, completion)
        self._pool.submit(self._run, lane, sibling, False)
        return True

    def _watch(self, lane, future):
        # Already completed futures can invoke callbacks inline.
        if self._completions is None and self._window == _DEFAULT_WINDOW:
            future.add_done_callback(lambda _: self._wake(lane))
        else:
            future.add_done_callback(lambda done: self._wake(lane, done))

    def _wake(self, lane, dependency=None):
        failed = dependency is not None and (dependency.cancelled() or dependency.exception() is not None)
        with self._condition:
            if failed:
                # Stop new Plans, but keep retiring in order. Even a failed
                # Pull behind another Complete can still owe D a WRITE proof.
                lane.stop_issuing = True
            self._schedule(lane)

    def _issue(self, lane, task):
        if isinstance(task, _RequestLayer):
            task.ready.result()  # Already done. Propagate event errors before Plan.
        if lane.failure is not None or lane.stop_issuing:
            # A sibling failed while this issuer was queued behind another
            # peer. Leave the result for the failure drain, without a Plan.
            return False
        task.pending = task.start()
        if task.pending is None:
            # Only this issuer can append. A completed send with no
            # predecessors needs neither a callback nor a retirement task.
            return not lane.issued
        cpu = task.pending.cpu
        if cpu is None:
            return False
        if self._completions is None and not lane.issued and not self._overlap_complete and cpu.done():
            task.pending.finish()
            return True
        self._watch(lane, cpu)
        return False

    def _run(self, lane, task, retire):
        error = None
        try:
            if retire:
                if task.pending is not None:
                    task.pending.finish()
                done = True
            else:
                done = self._issue(lane, task)
            if done and task.result is not None:
                task.result.set_result(None)
        except BaseException as exc:
            error = exc
            done = False

        with self._condition:
            if retire and self._completions is not None:
                lane.completing = False
            else:
                lane.busy = False
            if retire and done:
                lane.issued.popleft()
            elif not retire and not done:
                lane.issued.append(task)
            if error is not None:
                task.pending = None  # Never repeat a failed finish.
                if lane.failure is None:
                    lane.failure = error
                elif lane.failure is not error:
                    lane.failure.add_note(f"{task.name} also failed: {error!r}")
            if lane.failure is None:
                self._schedule(lane)
                if self._closed and not lane.busy and not lane.issued:
                    self._condition.notify_all()
                return
            # One worker can still own an in-flight WRITE or Complete.
            # Only the last worker can drain siblings without replaying it.
            if lane.busy or lane.completing:
                return
        self._fail(lane)

    def _fail(self, lane):
        # A sibling WRITE may have already consumed its grant. Drain its
        # CPU branch and deliver its proof before surfacing the first error.
        exc = lane.failure
        for other in lane.issued:
            if other.pending is not None:
                try:
                    other.pending.finish()
                except BaseException as secondary:
                    exc.add_note(f"Draining {other.name} also failed: {secondary!r}")
        for item in chain(lane.issued, lane.queued):
            if item.result is not None and not item.result.done():
                item.result.set_exception(exc)
        with self._condition:
            lane.issued.clear()
            lane.queued.clear()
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
