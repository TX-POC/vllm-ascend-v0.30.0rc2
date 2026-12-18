# SPDX-License-Identifier: Apache-2.0
"""Scheduler-owned estimate of producer work left after native completion."""

from time import monotonic_ns

from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs


class _LoadSnapshot(KVConnectorStats):
    """A single scheduler gauge consumed by the local DP client before logging."""

    def is_empty(self):
        return not self.data


class PrefillTransferLoad:
    def __init__(self, kv_cache_config):
        # A fresh D generation needs the entire prompt even on an APC hit.
        # Estimate logical payload, once per engine, never once per TP worker.
        self._bytes_per_token = 0
        for group in kv_cache_config.kv_cache_groups:
            spec = group.kv_cache_spec
            layers = 1 if isinstance(spec, UniformTypeKVCacheSpecs) else len(group.layer_names)
            self._bytes_per_token += layers * spec.page_size_bytes // spec.block_size
        self._held = {}
        self._pending = self._rate = self._completed = self._start = 0
        self._dirty = True

    def retain(self, request):
        if request.request_id in self._held:
            return
        if not self._held:
            self._start = monotonic_ns()
        size = request.num_prompt_tokens * self._bytes_per_token
        if not size:
            return
        self._held[request.request_id] = size
        self._pending += size
        self._dirty = True

    def release(self, finished):
        if not finished or not self._held:
            return
        released = sum(self._held.pop(req_id, 0) for req_id in finished)
        if not released:
            return
        self._dirty = True
        self._pending -= released
        self._completed += released
        # Measure aggregate drain during busy time, including Ready/ACK waits.
        # Coalesce simultaneous completions and exclude gaps between bursts.
        now = monotonic_ns()
        elapsed = now - self._start
        if elapsed >= 100_000_000 or not self._held:
            if elapsed >= 1_000_000:
                rate = self._completed * 1_000_000_000 // elapsed
                self._rate = (3 * self._rate + rate) // 4 if self._rate else rate
            self._start, self._completed = now, 0

    def snapshot(self):
        if not self._dirty:
            return None
        self._dirty = False
        return _LoadSnapshot(data={"kvaf_prefill_load": [len(self._held), self._pending, self._rate, monotonic_ns()]})
