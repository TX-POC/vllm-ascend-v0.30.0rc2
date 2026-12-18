# SPDX-License-Identifier: Apache-2.0
"""Use outstanding P transfers only to break ties in vLLM's internal DP balancer.

v0.30.0rc2 has no client selection or tie-break hook. Remove this factory
adapter when upstream exposes one. The native picker still owns request IDs,
abort routing, burst counters and coordinator snapshot updates.
"""

from functools import wraps
from time import monotonic_ns
from typing import NamedTuple

from vllm.logger import logger
from vllm.tracing import instrument
from vllm.v1.engine.core_client import DPLBAsyncMPClient, EngineCoreClient

_ACTIVE_TTL_NS = 30_000_000_000
_native_factory = EngineCoreClient.make_async_mp_client


class _Load(NamedTuple):
    pending: int
    pending_bytes: int
    bytes_per_second: int
    sampled_ns: int


class _PrefillClient(DPLBAsyncMPClient):
    @instrument(span_name="Overall Loading")
    def __init__(self, vllm_config, executor_class, log_stats, client_addresses=None, client_count=1, *args, **kwargs):
        if not log_stats or client_count != 1:
            raise ValueError("optimize_prefill_transfer_balance requires one API server with stats enabled")
        self._transfers: dict[int, _Load] = {}
        super().__init__(vllm_config, executor_class, log_stats, client_addresses, client_count, *args, **kwargs)
        logger.info("KVAF Prefill DP transfer tie-breaking enabled for ranks %s", self.engine_ranks_managed)

    @staticmethod
    async def process_engine_outputs(self, outputs):
        # Native output handler runs on the same event loop as the picker.
        # Consume only our private snapshot before the metrics loggers run.
        stats = outputs.scheduler_stats
        if stats is not None and stats.kv_connector_stats:
            payload = stats.kv_connector_stats.pop("kvaf_prefill_load", None)
            if payload is not None:
                if not stats.kv_connector_stats:
                    stats.kv_connector_stats = None
                load = _Load(*payload)
                if load.pending:
                    self._transfers[outputs.engine_index] = load
                else:
                    self._transfers.pop(outputs.engine_index, None)
        await DPLBAsyncMPClient.process_engine_outputs(self, outputs)

    def _preferred_start(self):
        # Mirror only the v0.30.0rc2 candidate score. Even if that formula
        # changes upstream, the native scan always chooses a native minimum.
        minimum = float("inf")
        candidates = []
        size = len(self.core_engines)
        for offset in range(size):
            i = (self.eng_start_index + offset) % size
            waiting, running, usage = self.lb_engines[i]
            score = max(self.engine_inflight[self.core_engines[i]], waiting + running)
            if waiting:
                score += waiting * 6.0 * max(0.0, usage - 0.5)
            if score < minimum:
                candidates.clear()
                minimum = score
            if score == minimum:
                candidates.append(i)
        if len(candidates) < 2:
            return None

        # An idle rank may never have emitted a snapshot. Ignore this
        # decision if a tied active rank has stopped reporting transitions.
        now = monotonic_ns()
        loads = [self._transfers.get(self.engine_ranks_managed[i]) for i in candidates]
        if any(load and not 0 <= now - load.sampled_ns <= _ACTIVE_TTL_NS for load in loads):
            return None
        rates = [load.bytes_per_second for load in loads if load and load.bytes_per_second]
        # Use the same estimate on cold ranks. Before the first measured
        # completion, just compare outstanding volumes in bytes.
        fallback = sum(rates) / len(rates) if rates else 1
        delays = [load.pending_bytes / (load.bytes_per_second or fallback) if load else 0 for load in loads]
        best = delays.index(min(delays))
        return candidates[best] if best else None

    def get_core_engine_for_request(self, request):
        if not self._transfers or request.data_parallel_rank is not None or request.pooling_params is not None:
            return super().get_core_engine_for_request(request)
        preferred = self._preferred_start()
        if preferred is None:
            return super().get_core_engine_for_request(request)

        # Only rotate the start of this synchronous scan. Explicitly pinning
        # the request would bypass the native local waiting-count increment.
        start = self.eng_start_index
        self.eng_start_index = preferred
        try:
            chosen = super().get_core_engine_for_request(request)
        finally:
            self.eng_start_index = start
        self.eng_start_index = (start + 1) % len(self.core_engines)
        return chosen


@wraps(_native_factory)
def _make_client(vllm_config, *args, **kwargs):
    transfer = vllm_config.kv_transfer_config
    if (
        transfer is not None
        and transfer.kv_connector == "PDKVoffloadConnector"
        and transfer.is_kv_producer
        and transfer.kv_connector_extra_config.get("optimize_prefill_transfer_balance") is True
    ):
        return _PrefillClient(vllm_config, *args, **kwargs)
    return _native_factory(vllm_config, *args, **kwargs)


def install():
    EngineCoreClient.make_async_mp_client = staticmethod(_make_client)
