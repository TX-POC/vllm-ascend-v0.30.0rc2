# SPDX-License-Identifier: Apache-2.0
"""Use P or D outstanding KV work only to break ties in vLLM's internal DP balancer.

v0.30.0rc2 has no client selection or tie-break hook. Remove this factory
adapter when upstream exposes one. The native picker still owns request IDs,
abort routing, burst counters and coordinator snapshot updates.
"""

from dataclasses import dataclass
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


class _TransferClient(DPLBAsyncMPClient):
    def _minimum_candidates(self):
        # Mirror only the v0.30.0rc2 candidate score. Even if that formula
        # changes upstream, the native scan always chooses a native minimum.
        minimum = float("inf")
        candidates = []
        size = len(self.core_engines)
        for offset in range(size):
            i = (self.eng_start_index + offset) % size
            waiting, running, usage = self.lb_engines[i]
            score = max(self.client_count * self.engine_inflight[self.core_engines[i]], waiting + running)
            if waiting:
                score += waiting * 6.0 * max(0.0, usage - 0.5)
            if score < minimum:
                candidates.clear()
                minimum = score
            if score == minimum:
                candidates.append(i)
        return candidates

    def _pick(self, request, preferred):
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


class _PrefillClient(_TransferClient):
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
        candidates = self._minimum_candidates()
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
        return self._pick(request, self._preferred_start())


@dataclass(slots=True)
class _DecodeLoad:
    requests: int = 0
    tokens: int = 0
    offload_tokens: int = 0
    receiving: int = 0


@dataclass(slots=True)
class _DecodeRequest:
    load: _DecodeLoad
    tokens: int
    offload_tokens: int
    prompt: int

    def received(self):
        self.load.receiving -= self.prompt
        self.prompt = 0


class _DecodeClient(_TransferClient):
    """Estimate D work from this API process's own unfinished requests."""

    @instrument(span_name="Overall Loading")
    def __init__(self, vllm_config, executor_class, log_stats, client_addresses=None, client_count=1, *args, **kwargs):
        if client_count != 1:
            raise ValueError("optimize_decode_transfer_balance requires one API server")
        config = (vllm_config.additional_config or {}).get("kvaf_config", {})
        self._resident_threshold = config.get("resident_threshold", 0)
        self._max_model_len = vllm_config.model_config.max_model_len
        self._charges: dict[str, _DecodeRequest] = {}
        super().__init__(vllm_config, executor_class, log_stats, client_addresses, client_count, *args, **kwargs)
        self._loads = {engine: _DecodeLoad() for engine in self.core_engines}
        logger.info("KVAF Decode DP transfer tie-breaking enabled for ranks %s", self.engine_ranks_managed)

    def _preferred_start(self, offload):
        candidates = self._minimum_candidates()
        if len(candidates) < 2:
            return None
        # A long context also reserves DDR history. Keep short HBM requests
        # eligible on every rank. Until first output, charge the full prompt
        # once more for the outstanding PD receive, including P prefix hits.
        best = score = None
        for index in candidates:
            engine = self.core_engines[index]
            load = self._loads[engine]
            waiting, running, _ = self.lb_engines[index]
            if load.requests != self.engine_inflight[engine] or load.requests < waiting + running:
                return None  # An unpriced request or stale native snapshot.
            tokens = load.tokens + load.receiving
            cost = (load.offload_tokens + load.receiving, tokens) if offload else (tokens,)
            if score is None or cost < score:
                best, score = index, cost
        return best if best != candidates[0] else None

    def get_core_engine_for_request(self, request):
        prompt = request.prompt_token_ids
        output = getattr(request.sampling_params, "max_tokens", None)
        if (
            request.pooling_params is not None
            or getattr(request, "resumable", False)
            or getattr(request, "abort_immediately", False)
            or not prompt
            or type(output) is not int
            or output <= 0
            or request.request_id in self.reqs_in_flight
        ):
            return super().get_core_engine_for_request(request)
        # Match ConsumerScheduler._target_shape. Length is a logical demand
        # estimate, not the physical Target allocation or a hard admission cap.
        length = min(len(prompt) + output, self._max_model_len)
        offload = length > self._resident_threshold
        preferred = None
        if request.data_parallel_rank is None and self._charges:
            preferred = self._preferred_start(offload)
        engine = self._pick(request, preferred)
        load = self._loads[engine]
        charge = _DecodeRequest(load, length, length if offload else 0, len(prompt))
        self._charges[request.request_id] = charge
        load.requests += 1
        load.tokens += charge.tokens
        load.offload_tokens += charge.offload_tokens
        load.receiving += charge.prompt
        return engine

    def _release(self, request_id):
        charge = self._charges.pop(request_id, None)
        if charge is not None:
            charge.received()
            charge.load.requests -= 1
            charge.load.tokens -= charge.tokens
            charge.load.offload_tokens -= charge.offload_tokens

    async def add_request_async(self, request):
        try:
            await super().add_request_async(request)
        except BaseException:
            # Submission may have been cancelled after the native pick.
            # Leave native abort routing intact until the engine confirms it.
            self._release(request.request_id)
            raise

    @staticmethod
    async def process_engine_outputs(self, outputs):
        # Both hooks run on the API event loop. An abort may race a first
        # token, so retire the reservation only on native terminal IDs.
        if outputs.outputs and self._charges and self._loads[self.core_engines[outputs.engine_index]].receiving:
            for output in outputs.outputs:
                charge = self._charges.get(output.request_id)
                if charge is not None and charge.prompt and output.new_token_ids:
                    charge.received()
        if outputs.finished_requests:
            for request_id in outputs.finished_requests:
                self._release(request_id)
        await DPLBAsyncMPClient.process_engine_outputs(self, outputs)


@wraps(_native_factory)
def _make_client(vllm_config, *args, **kwargs):
    transfer = vllm_config.kv_transfer_config
    if transfer is not None and transfer.kv_connector == "PDKVoffloadConnector":
        extra = transfer.kv_connector_extra_config
        if transfer.is_kv_producer and extra.get("optimize_prefill_transfer_balance") is True:
            return _PrefillClient(vllm_config, *args, **kwargs)
        if extra.get("optimize_decode_transfer_balance") is True and transfer.is_kv_consumer:
            return _DecodeClient(vllm_config, *args, **kwargs)
    return _native_factory(vllm_config, *args, **kwargs)


def install():
    EngineCoreClient.make_async_mp_client = staticmethod(_make_client)
