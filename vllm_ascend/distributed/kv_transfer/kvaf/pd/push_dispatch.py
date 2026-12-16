# SPDX-License-Identifier: Apache-2.0
"""Bounded Push workers for one group of registered P sources."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock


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
