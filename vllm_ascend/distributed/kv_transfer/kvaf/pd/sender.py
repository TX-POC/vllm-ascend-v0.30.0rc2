# SPDX-License-Identifier: Apache-2.0
"""P-side per-layer publication and physical-storage reuse gates."""

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from queue import Queue, SimpleQueue
from threading import Event, Lock, Thread, get_native_id
from types import SimpleNamespace
from uuid import uuid4

from .config import D_MTP_WIDTHS
from .control import CONTROL_REUSE_V2, CONTROL_REUSE_V3, PLAN_FRAGMENTS_V1, ControlConnectionPool, call
from .layout import BLOCK_SIZE
from .memory import layer_order
from .observation import ObservedLock, notify, observed_call
from .push import (
    HBM_PUSH_PROTOCOL,
    MAX_TARGET_ACKS,
    MIB,
    PUSH_BATCH_BYTES,
    REQUEST_TRANSFER_V1,
    RESIDENT_LAYER_PUSH_V1,
    RESIDENT_PUSH_V1,
    SOURCE_PUSH_V1,
    TARGET_ACK_BATCH_V1,
    TARGET_BATCH_V1,
    TARGET_REQUEST_PLAN_V1,
    PushWriteWatch,
    write_batches,
)
from .push_batch import IndependentRequestBatch, RequestBatch, RequestPlan, TargetBatch, fits_control_frame
from .push_dispatch import PendingPush, PushDispatcher, PushPipeline, start_push_pool, when_ready
from .push_plan import bind_push_layouts
from .registration import PeerRegistration, pull_api_version, pull_groups, validate_disjoint_layer_layouts

INITIALIZATION_CLEANUP_TIMEOUT = 5.0
TARGET_CHUNKS_IN_FLIGHT = 3
MTP_CHUNKS_IN_FLIGHT = 2
MTP_ACK_CAPACITY = 32
CLEANUP_ACK_TIMEOUT = 5.0
_POOLED_CONTROL_OPERATIONS = frozenset(
    (
        "plan",
        "plan_batch",
        "plan_request",
        "plan_transfer",
        "pull",
        "complete",
        "complete_batch",
        "complete_transfer",
        "status",
        "ack_complete",
        "ack_transfer",
        "push_grant",
        "push_result",
        "cancel",
    )
)


def _log_control_recovery(endpoint, message, via):
    logging.getLogger("vllm").info(
        "KVAF PD control recovered: endpoint=%s op=%s generation=%s job=%s via=%s",
        endpoint,
        message["op"],
        message.get("generation"),
        message.get("job"),
        via,
    )


class _TargetAcks:
    """Confirmed cleanup IDs for one request in one producer frame."""

    def __init__(self, layers):
        self._remaining = layers
        self._jobs = []
        self._lock = Lock()

    def confirm(self, job):
        # Independent Target lanes can finish in either order. No lane
        # waits for another lane or holds this lock across an RPC.
        with self._lock:
            self._remaining -= 1
            self._jobs.append(job)
            if self._remaining and len(self._jobs) < MAX_TARGET_ACKS:
                return None
            jobs = tuple(self._jobs)
            self._jobs.clear()
            return jobs


class _MtpCleanup:
    """Keep only confirmed terminal job identities on the cleanup worker."""

    def __init__(self, send, timeout, capacity=MTP_ACK_CAPACITY):
        self.send = send
        self.timeout = min(timeout, CLEANUP_ACK_TIMEOUT)
        self.capacity = capacity
        self.queue = Queue(maxsize=capacity)
        self.lock = Lock()
        self._pending = 0
        self.thread = Thread(target=self._run, name="kvaf-pd-mtp-ack", daemon=True)
        self.thread.start()

    def enqueue(self, endpoint, job, generation):
        with self.lock:
            if self._pending >= self.capacity:
                return False
            self.queue.put_nowait((endpoint, job, generation))
            self._pending += 1
        return True

    def _run(self):
        reported_failure = False
        while (item := self.queue.get()) is not None:
            endpoint, job, generation = item
            try:
                self.send(endpoint, dict(op="ack_complete", job=job, generation=generation), timeout=self.timeout)
            except (OSError, RuntimeError) as exc:
                # A cleanup failure leaves the D terminal record for detach.
                if not reported_failure:
                    logging.getLogger("vllm").warning(
                        "KVAF PD MTP cleanup unconfirmed: endpoint=%s job=%s generation=%s error=%s",
                        endpoint,
                        job,
                        generation,
                        exc,
                    )
                    reported_failure = True
            except Exception:
                logging.getLogger("vllm").exception(
                    "KVAF PD MTP cleanup failed: endpoint=%s job=%s generation=%s", endpoint, job, generation
                )
            finally:
                with self.lock:
                    self._pending -= 1

    def close(self):
        # Sender calls this after every sending thread has stopped enqueueing.
        if self.thread.is_alive():
            self.queue.put(None)
            self.thread.join()


@dataclass
class _DraftForward:
    """Per-proposal proof that the eager SFA writes precede a recorded event."""

    layer: str | None = None
    stream: object | None = None
    write_hooks: int = 0
    forward_returned: bool = False
    event: object | None = None


@dataclass(frozen=True)
class _SourceRead:
    frame: int
    layer: str
    requests: tuple[tuple[str, str], ...]
    blocks: dict[int, set[int]] | None
    future: Future

    def conflicts(self, written_blocks):
        return self.blocks is None or any(
            not blocks.isdisjoint(written_blocks.get(group, ())) for group, blocks in self.blocks.items()
        )


class _ProductionEvent:
    """One native wait for a freshly recorded layer or Prefill frame event.

    Only the owning task may wait while incomplete. The scheduler can
    share the completed event after its readiness future succeeds.
    """

    def __init__(self, event):
        self._event = event
        self.complete = False

    def synchronize(self):
        if not self.complete:
            self._event.synchronize()
            self.complete = True

    def query(self):
        return self.complete or self._event.query()


class _SharedProductionEvent(_ProductionEvent):
    """One immutable layer event, one native wait across independent peers."""

    def __init__(self, event):
        super().__init__(event)
        self._lock = Lock()
        self._failure = None

    def synchronize(self):
        if self.complete:
            return
        with self._lock:
            if self._failure is not None:
                raise RuntimeError("Push source event failed") from self._failure
            try:
                super().synchronize()
            except Exception as exc:
                self._failure = exc
                raise


class _GroupGate(Future):
    """A scheduler dependency shared by every peer reading the same group."""

    def synchronize(self):
        # LayerRegistration.ready also checks production. The issuer is
        # scheduled only after this future has resolved on the source worker.
        self.result()


def _production_groups(memories, dependencies, width):
    """Never split layers read together by a CPU MR or interleaved Resident WRITE."""
    names = sorted((name for name, memory in memories.items() if memory.offload_main), key=layer_order)
    positions = {name: index for index, name in enumerate(names)}
    ends = list(range(len(names)))
    for dependency in dependencies:
        indices = [positions[layer] for layer in dependency]
        first = min(indices)
        ends[first] = max(ends[first], max(indices))
    result = []
    start = end = 0
    for index, last in enumerate(ends):
        end = max(end, last)
        if index == end and index + 1 - start >= width:
            result.append(tuple(names[start : index + 1]))
            start = index + 1
    if start < len(names):
        result.append(tuple(names[start:]))
    return tuple(result)


class _PrefillProduction:
    """A single final Prefill frame. Only the runner records production events."""

    def __init__(self, sender):
        self.pending = {}
        self.results = {}
        self.released = False
        self.aborted = False
        self.failure = None
        self.stream = sender.stream_factory()
        self.final = _GroupGate()
        self.gates = {self.final}
        self.events = dict.fromkeys(sender.memories, (self.final, self.final))
        groups = sender._production_groups
        if sender._target_layers == len(sender.memories):
            groups = groups[:-1]  # Keep the request receipt behind the final fence even without MTP.
        for names in groups:
            gate = _GroupGate()
            self.gates.add(gate)
            remaining = set(names)
            for name in names:
                self.pending[name] = remaining
                self.events[name] = gate, gate

    def written(self, sender, name):
        remaining = self.pending.pop(name, None)
        if remaining is None or sender.stream_factory() != self.stream:
            return  # A missed hook or stream change leaves this group on the final fence.
        remaining.remove(name)
        if not remaining:
            gate = self.events[name][1]
            event = _ProductionEvent(sender.event_factory())
            sender._target_events.submit(self._signal, sender, event, name, sender._frame_requests, (gate,))
            self.gates.remove(gate)

    def finish(self, sender, event):
        # MTP can overwrite its cache repeatedly. A replay without Python
        # hooks also reaches this final event, without stranding any issuer.
        if not self.gates:
            return
        self.aborted = event is None
        sender._target_events.submit(self._signal, sender, event, None, sender._frame_requests, tuple(self.gates))
        self.gates.clear()

    def check_planning(self):
        if self.aborted or self.failure is not None:
            raise RuntimeError("Prefill aborted during request planning") from self.failure

    def _signal(self, sender, event, name, requests, gates):
        # This single FIFO source worker is the only writer of both fields.
        # Never let a later group bypass a failed device event.
        if self.failure is None:
            try:
                if self.aborted:
                    raise RuntimeError("grouped Prefill aborted before the final production event")
                sender._wait_production(event, name, requests, None)
            except BaseException as exc:
                self.failure = exc
        if self.failure is None:
            self.released = True
        for gate in gates:
            if self.failure is None:
                gate.set_result(None)
            else:
                gate.set_exception(self.failure)


class Sender:
    def __init__(
        self,
        sdk,
        memories,
        *,
        config,
        device_id,
        producer,
        host,
        activate,
        stream_factory,
        event_factory,
        external_id,
        tp_rank,
        tp_size,
        dp_rank,
        cpu_eid="",
        npu_eid="",
        draft_limit=None,
        max_model_len=None,
        num_spec_tokens=3,
        diagnostics=None,
        prefill_overlap=False,
        push_options=None,
        push_stream_factory=None,
    ):
        self.sdk, self.memories, self.config = sdk, memories, config
        self.producer, self.host, self.device_id = producer, host, device_id
        self.cpu_eid, self.npu_eid = cpu_eid, npu_eid
        self.draft_limit, self.num_spec_tokens = draft_limit, num_spec_tokens
        self.diagnostics = diagnostics
        self.request_observer = None
        self.prefill_trace = None
        self.activate, self.stream_factory, self.event_factory = activate, stream_factory, event_factory
        self.external_id, self.tp_rank, self.tp_size, self.dp_rank = external_id, tp_rank, tp_size, dp_rank
        self.active = not config.source_tp0_only or tp_rank == 0
        self._peer_dispatch = config.optimize_push_dispatch and self.active
        self._pipeline = self._peer_dispatch and config.optimize_push_pipeline
        self._target_write_bytes = config.push_target_write_mib * MIB
        if (
            self.active
            and (self._peer_dispatch or config.push_chunk_min_tokens or config.optimize_source_reuse)
            and not prefill_overlap
        ):
            raise ValueError("Push dispatch, chunk batching and source reuse require native GLM Prefill block tracking")
        self.registrations, self.peers, self.futures = {}, {}, {}
        self.source_groups = {}
        self._registration_layers = {}
        if self.active:
            validate_disjoint_layer_layouts(memory.describe(name) for name, memory in memories.items())
            self._registration_layers = pull_groups(
                memories, cross_layer_pull=config.cross_layer_pull, cpu_pull_batch_layers=config.cpu_pull_batch_layers
            )
        self._layer_group = {layer: group for group, layers in self._registration_layers.items() for layer in layers}
        if self._peer_dispatch:
            # Layers with the same table groups read identical physical
            # blocks for this frame. Share the host proof, never the DMA.
            self._block_groups = {
                layer: tuple(sorted(set(memory.groups.values()))) for layer, memory in memories.items()
            }
        self._executors = {}
        self.mtp_cleanup = None
        self.metadata = None
        self.dispatched, self.draft_written = set(), set()
        self.draft_skipped = self.draft_completed = False
        self._draft_forward: _DraftForward | None = None
        self.native_finished, self.final_submitted, self.active_requests = set(), set(), {}
        self.forward_pending = set()
        self.closed = False
        self.bootstrap = None
        self._initialization_attempted = False
        self._initialization_failed = False
        self._registered = set()
        self._cleanup_barriers = set()
        self._control_pools = {}
        self._max_model_len = max_model_len
        self._fragment_peers = set()
        self._batch_ack_peers = None
        policy = config.push_chunk_min_tokens
        self._batch_width = policy["layers"] if isinstance(policy, dict) else 1
        self._request_plan_peers = set() if config.optimize_push_request_plan and self.active else None
        batching = self._batch_width > 1 or config.optimize_push_request_plan or config.optimize_push_batch_write
        self._batch_peers = set() if self.active and batching and not config.request_level_transfer else None
        self._request_planner = None
        self._production = None
        self._dependencies = set() if config.request_transfer_group_layers and self.active else None
        self._completed = None
        if self.active and config.request_level_transfer:
            if config.optimize_request_completion_queue:
                self._completed = SimpleQueue()
                self._transferring = {}
                self._released = set()
            # One lease covers all layers reading the same physical block
            # groups. Target and draft have distinct reuse fences.
            representatives = {}
            self._read_layer = {
                name: representatives.setdefault((memory.offload_main, self._block_groups[name]), name)
                for name, memory in self.memories.items()
            }
            self._read_representatives = tuple(representatives.values())
        self._batch_requests = None
        self._target_buffer = None
        self._frame_acks = None
        self.push_options = push_options
        self.push_stream_factory = push_stream_factory
        self._push_initiator = None
        self._push_ticket = None
        self._push_groups = {}
        self._resident_writers = None
        self._resident_layers = None
        self._push_cpu_executor = None
        self._target_events = None
        self._target_completions = None
        self._push_write_watch = PushWriteWatch(activate) if config.npu_hbm_push else None
        self._source_reads: dict[str | tuple[str, ...], list[_SourceRead]] | None = None
        if prefill_overlap and self.active:
            self._source_reads = {} if self._peer_dispatch else {layer: [] for layer in self.memories}
        if self._source_reads is not None:
            self._frame = 0
            self._checked_frame = None
            self._checked_draft_frame = None

    def initialize(self):
        # The connector owns this object before any SDK/remote side effects.
        # A failed initialization can therefore retain unresolved sources for
        # shutdown, rather than losing their owner in a failed constructor.
        if self._initialization_attempted or self.closed:
            raise RuntimeError("PD sender initialization cannot repeat; resolve/close the original sources")
        self._initialization_attempted = True
        if not self.active:
            return  # Keep native per-rank completion bookkeeping, without SDK or communication resources.
        if not self.memories:
            raise ValueError("PD sender requires at least one source layer")
        peers = len(self.config.decode_endpoints)
        cpu_layers = sum(memory.offload_main for memory in self.memories.values())
        self._target_layers = cpu_layers
        if self._request_plan_peers is not None:
            self._target_names = tuple(name for name, memory in self.memories.items() if memory.offload_main)
        mtp_layers = len(self.memories) - cpu_layers
        try:
            if (
                self._pipeline
                and self.config.optimize_push_scheduler
                and (cpu_layers or self.config.push_after_prefill)
            ):
                # One wait per Target layer or per final Prefill frame,
                # outside both DMA and control workers.
                self._target_events = start_push_pool("source", 1, activate=self.activate)
                if self.config.request_level_transfer:
                    self._request_planner = PushDispatcher("plan", min(4, peers), activate=self.activate)
                if self.config.optimize_push_completion:
                    # A slow confirmation must not occupy the only worker
                    # when several requests share one D endpoint.
                    width = max(2, self.config.push_batch_size) if self._completed is not None else 1
                    self._target_completions = start_push_pool("complete", min(4, max(width, peers)))
            for group, layers in self._registration_layers.items():
                # Ready is exclusive per peer/source. Keep independent peers
                # eligible even when one peer occupies this group's source.
                limit = 4 if self.config.cross_layer_pull else 8
                if self._peer_dispatch:
                    target = next(iter(layers.values())).offload_main
                    if self._pipeline and (target or self.config.push_after_prefill):
                        self._executors[group] = PushPipeline(
                            group,
                            min(peers, limit),
                            schedule_requests=self._target_events is not None,
                            completions=self._target_completions,
                            wide_window=self.config.optimize_push_window and self._target_events is not None,
                            activate=self.activate,
                        )
                    else:
                        self._executors[group] = PushDispatcher(
                            group, min(peers, limit), activate=self.activate if self._pipeline else None
                        )
                    continue
                workers = min(len(layers), limit) if next(iter(layers.values())).offload_main else 1
                self._executors[group] = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"kvaf-pd-{group}")
            if self._request_planner is not None:
                self._request_width = min(self.config.push_batch_size, *(e.window for e in self._executors.values()))
            self.bootstrap = self.sdk.NpuRuntime(device_id=self.device_id)
            self.bootstrap.initialize()
            if self.push_options is not None:
                self._push_initiator = self.sdk.NpuHbmPushInitiator(device_id=self.device_id, **self.push_options)
                self._push_ticket = self._push_initiator.listen(
                    "0.0.0.0:0", advertise_address=f"{self.host}:0", local_eid=self.npu_eid
                )
                cpu_workers = sum(
                    next(iter(group.values())).offload_main for group in self._registration_layers.values()
                )
                if cpu_workers and self._pipeline:
                    # Same worker budget. Serialize Ready through release
                    # per physical CPU source, independently of its WRITE stream.
                    self._push_cpu_executor = PushDispatcher(
                        "cpu-pull", min(8, peers * cpu_workers), activate=self.activate
                    )
                elif cpu_workers:
                    self._push_cpu_executor = ThreadPoolExecutor(
                        max_workers=min(8, peers * cpu_workers), thread_name_prefix="kvaf-pd-cpu-pull"
                    )
            for endpoint in self.config.decode_endpoints:
                self._register_peer(endpoint)
            if self._dependencies is not None:
                width = self.config.cpu_pull_batch_layers
                if width > 1:
                    for layers in self._registration_layers.values():
                        names = tuple(name for name, memory in layers.items() if memory.offload_main)
                        self._dependencies.update(names[i : i + width] for i in range(0, len(names), width))
                self._production_groups = _production_groups(
                    self.memories, self._dependencies, self.config.request_transfer_group_layers
                )
            if self._resident_layers is not None:
                # The leader's source lease also protects every sibling's
                # main blocks after that layer has confirmed its own WRITE.
                for leader, names in self._resident_layers.groups.items():
                    if leader == names[0]:
                        groups = set(self.memories[leader].groups.values())
                        groups.update(self.memories[name].groups["main"] for name in names)
                        self._block_groups[leader] = tuple(sorted(groups))
            if mtp_layers and not self.config.request_level_transfer:
                self.mtp_cleanup = _MtpCleanup(
                    lambda endpoint, message, **kwargs: self._call(endpoint, message, **kwargs),
                    self.config.timeout,
                )
        except Exception as exc:
            self._initialization_failed = True
            logging.getLogger("vllm").error(
                "KVAF PD initialization failed: producer=%s device=%s completed=%s attempted=%s; "
                "rolling back confirmed registrations; error=%s",
                self.producer,
                self.device_id,
                len(self._registered),
                len(self.registrations),
                exc,
            )
            try:
                self._close_sources(timeout=min(self.config.timeout, INITIALIZATION_CLEANUP_TIMEOUT))
            except Exception:
                # Preserve the original registration error and this object's
                # remaining source/Tensor owners; never turn cleanup into a
                # retry of registration or an unconfirmed remote detach.
                logging.getLogger("vllm").exception(
                    "KVAF PD initialization cleanup incomplete: producer=%s retained_registrations=%s "
                    "retained_peers=%s; retain source memory and quiesce peers before recovery",
                    self.producer,
                    len(self.registrations),
                    len(self.peers),
                )
            else:
                logging.getLogger("vllm").warning(
                    "KVAF PD initialization cleanup complete: producer=%s; sender closed, registration not retried",
                    self.producer,
                )
            raise
        logging.getLogger("vllm").info(
            "KVAF PD source initialized: producer=%s device=%s source_tp0_only=%s D_peers=%s reused_peers=%s "
            "control_v3_peers=%s cpu_mrs=%s npu_mrs=%s cpu_source_groups=%s npu_source_groups=%s "
            "overlap=%s target_chunk_limit=%s mtp_chunk_limit=%s npu_hbm_push=%s target_ack_batch_peers=%d "
            "optimize_push_dispatch=%s push_chunk_min_tokens=%s optimize_source_reuse=%s "
            "optimize_idle_source_reuse=%s optimize_push_pipeline=%s optimize_push_scheduler=%s "
            "optimize_push_completion=%s optimize_push_window=%s target_batch_peers=%d push_target_write_mib=%d "
            "optimize_push_request_plan=%s request_plan_peers=%d optimize_push_batch_write=%s push_after_prefill=%s "
            "request_level_transfer=%s push_contiguous_slab=%s cpu_pull_batch_layers=%d "
            "push_batch_size=%d push_backend=%s plan_fragment_peers=%d optimize_push_address=%s "
            "request_transfer_group_layers=%d optimize_request_completion_queue=%s "
            "optimize_prefill_transfer_balance=%s resident_write_groups=%d",
            self.producer,
            self.device_id,
            self.config.source_tp0_only,
            peers,
            len(self._control_pools),
            sum(pool.v3 for pool in self._control_pools.values()),
            sum(
                len(group.cpu_tensors or group.layers) for group in self.source_groups.values() if group.cpu is not None
            ),
            peers * len(self.memories),
            sum(group.cpu is not None for group in self.source_groups.values()),
            len(self.source_groups),
            self._source_reads is not None,
            TARGET_CHUNKS_IN_FLIGHT if self._push_initiator is None else None,
            MTP_CHUNKS_IN_FLIGHT if self._push_initiator is None else None,
            self._push_initiator is not None,
            len(self._batch_ack_peers) if self._batch_ack_peers else 0,
            self._peer_dispatch,
            self.config.push_chunk_min_tokens,
            self.config.optimize_source_reuse,
            self.config.optimize_idle_source_reuse,
            self._pipeline,
            self._target_events is not None,
            self._target_completions is not None,
            self.config.optimize_push_window and self._target_events is not None,
            len(self._batch_peers) if self._batch_peers else 0,
            self.config.push_target_write_mib,
            self.config.optimize_push_request_plan,
            len(self._request_plan_peers) if self._request_plan_peers else 0,
            self.config.optimize_push_batch_write,
            self.config.push_after_prefill,
            self.config.request_level_transfer,
            self.config.push_contiguous_slab,
            self.config.cpu_pull_batch_layers,
            self._request_width if self._request_planner is not None else 0,
            self.config.push_backend if self._push_initiator is not None else "disabled",
            len(self._fragment_peers),
            self.config.optimize_push_address,
            self.config.request_transfer_group_layers,
            self.config.optimize_request_completion_queue,
            self.config.optimize_prefill_transfer_balance,
            len(self._resident_writers) if self._resident_writers else 0,
        )

    def _register_peer(self, endpoint):
        deadline = time.monotonic() + self.config.timeout
        while True:
            try:
                hello = call(endpoint, {"op": "hello"}, timeout=min(2, self.config.timeout))
                break
            except (OSError, TimeoutError):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"D worker is not ready at {endpoint}") from None
                Event().wait(0.1)
        if hello.get("draft_limit") != self.draft_limit:
            raise ValueError("P/D native drafter limits must match")
        d_width = hello.get("num_spec_tokens", 3)
        if (
            type(d_width) is not int
            or d_width not in D_MTP_WIDTHS
            or (self.num_spec_tokens != 1 and (self.num_spec_tokens, d_width) != (3, 3))
        ):
            raise ValueError(f"unsupported PD MTP widths P={self.num_spec_tokens}, D={d_width}; use P=1 or P=3/D=3")
        # With equal limits and P <= D, a native P length skip also implies
        # a native D length skip. Each side can keep its local draft guard.
        if hello.get("verify_kv", False) != bool(self.diagnostics and self.diagnostics.verify):
            raise ValueError("P/D verify_kv modes must match; restart both with the same diagnostic configuration")
        if hello.get("source_tp0_only", False) is not self.config.source_tp0_only:
            raise ValueError("P/D source_tp0_only modes must match before source registration")
        width = hello.get("cpu_pull_batch_layers", 1)
        if type(width) is not int or width != self.config.cpu_pull_batch_layers:
            raise ValueError(
                f"P/D cpu_pull_batch_layers must match at {endpoint}: P={self.config.cpu_pull_batch_layers}, D={width}"
            )
        if hello.get(HBM_PUSH_PROTOCOL, False) is not (self._push_initiator is not None):
            raise ValueError("P/D npu_hbm_push modes must match; enable compatible KVAF WRITE on both workers")
        if hello.get(RESIDENT_PUSH_V1) is True and not self.config.request_level_transfer:
            threshold = hello.get(RESIDENT_LAYER_PUSH_V1)
            if type(threshold) is not int or threshold <= 0 or hello.get(REQUEST_TRANSFER_V1):
                raise ValueError(f"{endpoint} requires request_level_transfer on P for resident HBM WRITE")
            if self.diagnostics is not None:
                raise ValueError("layered resident HBM WRITE requires diagnostics_requests=0 on P")
            if self._resident_layers is None:
                from .resident_write import ResidentLayerGroups

                self._resident_layers = ResidentLayerGroups()
                if not self._peer_dispatch:
                    self._block_groups = {}
        if self.config.request_level_transfer and not all(
            hello.get(key) is True for key in (REQUEST_TRANSFER_V1, CONTROL_REUSE_V2, CONTROL_REUSE_V3)
        ):
            raise ValueError(f"{endpoint} requires request_level_transfer and V3 control on D")
        if self.config.request_level_transfer:
            if self.config.optimize_push_address and hello.get(SOURCE_PUSH_V1) is not True:
                raise ValueError(f"{endpoint} requires an updated D worker for optimize_push_address")
            if hello.get(PLAN_FRAGMENTS_V1) is True:
                self._fragment_peers.add(endpoint)
            if self._max_model_len is not None:
                self._check_plan_capacity(endpoint, self._max_model_len)
        self.peers[endpoint] = hello["peer"]
        if hello.get("source_cleanup_v1", False) is True:
            self._cleanup_barriers.add(endpoint)
        expected_version = pull_api_version(self.config.cross_layer_pull)
        if hello.get("pull_api_version") != expected_version:
            raise ValueError(
                f"cross_layer_pull must match on P and D at {endpoint}: "
                f"P expects Pull protocol {expected_version}, D reports {hello.get('pull_api_version')}"
            )
        if hello.get("parallel_pull_v1") is not True:
            raise ValueError("P/D parallel Pull protocol mismatch; update and restart both P and D")
        for role, memories in self._registration_layers.items():
            self._register_source_group(endpoint, hello, role, memories)
        if hello.get(CONTROL_REUSE_V2) is True:
            self._control_pools[endpoint] = ControlConnectionPool(endpoint, v3=hello.get(CONTROL_REUSE_V3) is True)
            if (
                self._push_initiator is not None
                and self._control_pools[endpoint].v3
                and hello.get(TARGET_ACK_BATCH_V1) is True
                and not self.config.request_level_transfer
            ):
                if self._batch_ack_peers is None:
                    self._batch_ack_peers = set()
                self._batch_ack_peers.add(endpoint)
        if self._batch_peers is not None:
            pool = self._control_pools.get(endpoint)
            if hello.get(TARGET_BATCH_V1) is True and pool is not None and pool.v3:
                if self._request_plan_peers is not None and hello.get(TARGET_REQUEST_PLAN_V1) is True:
                    self._request_plan_peers.add(endpoint)
                    self._batch_peers.add(endpoint)
                else:
                    if self._request_plan_peers is not None:
                        logging.getLogger("vllm").warning(
                            "KVAF PD request Plan unavailable at %s. Using the configured Target layer policy.",
                            endpoint,
                        )
                    if self._batch_width > 1 or self.config.optimize_push_batch_write:
                        self._batch_peers.add(endpoint)
            else:
                logging.getLogger("vllm").warning(
                    "KVAF PD Target batching unavailable at %s. Using per-layer RPCs with the same token threshold.",
                    endpoint,
                )
        if self.diagnostics:
            self.diagnostics.emit(
                "REGISTERED",
                endpoint,
                peer=hello["peer"],
                endpoint=endpoint,
                producer=self.producer,
                layers=len(self.memories),
            )

    def _register_source_group(self, endpoint, hello, role, memories):
        group = PeerRegistration(
            self.sdk,
            hello["peer"],
            memories,
            hello["ticket"],
            device_id=self.device_id,
            cpu_eid=self.cpu_eid,
            npu_eid=self.npu_eid,
            enable_cpu=next(iter(memories.values())).offload_main,
            push=self._push_initiator is not None,
            cpu_pull_batch_layers=self.config.cpu_pull_batch_layers,
        )
        self.source_groups[endpoint, role] = group
        self.registrations.update(((endpoint, name), view) for name, view in group.layers.items())
        layer = "<group>"
        try:
            group.register(hello["receiver"], self.stream_factory())
            if self._push_initiator is not None:
                group.stage = "D_register_write_target"
                message = dict(
                    op="register_push_target",
                    group=group.identity,
                    layers=tuple(memories),
                    initiator=self._push_ticket,
                )
                if self.config.cpu_pull_batch_layers > 1:
                    message["cpu_pull_batch_layers"] = self.config.cpu_pull_batch_layers
                resident = hello.get(RESIDENT_PUSH_V1) is True
                if resident:
                    message[RESIDENT_PUSH_V1] = True
                    if not self.config.request_level_transfer:
                        message[RESIDENT_LAYER_PUSH_V1] = True
                if self.config.optimize_push_address:
                    message[SOURCE_PUSH_V1] = True
                reply = self._call(endpoint, message)
                if self.config.optimize_push_address:
                    reply, layouts = reply
                    bind_push_layouts(group, layouts)
                target, bindings = reply if resident else (reply, ())
                for registration in group.layers.values():
                    # The target's first MR is isolated startup probe scratch.
                    self._push_initiator.bind_source(target, registration.metadata.mr_id + 1, registration.tensor)
                stream = self.push_stream_factory()
                self._push_groups[group.identity] = target, stream
                if bindings:
                    from .resident_write import ResidentWriter

                    if self._dependencies is not None:
                        self._dependencies.update(tuple(names) for _, names, _ in bindings)
                    if self._resident_writers is None:
                        self._resident_writers = {}
                    self._resident_writers[group.identity] = ResidentWriter(
                        self._push_initiator, target, stream, self.memories, bindings, self._target_write_bytes
                    )
                    if not self.config.request_level_transfer:
                        self._resident_layers.register(bindings, hello[RESIDENT_LAYER_PUSH_V1])
            group.stage = "D_register"
            for layer, registration in group.layers.items():
                self._call(
                    endpoint,
                    {"op": "register", "metadata": registration.metadata, "offload": memories[layer].offload_main},
                )
                self._registered.add((endpoint, layer))
        except Exception:
            logging.getLogger("vllm").exception(
                "KVAF PD source registration failed: producer=%s device=%s endpoint=%s source_role=%s layer=%s "
                "stage=%s completed=%s attempted_mrs=%s source_groups=%s cpu_registered=%s npu_registered=%s",
                self.producer,
                self.device_id,
                endpoint,
                role,
                layer,
                group.stage,
                len(self._registered),
                len(self.registrations),
                len(self.source_groups),
                group.cpu_registered,
                group.registered,
            )
            raise

    def _call(self, endpoint, message, *, timeout=None):
        if self.config.source_tp0_only:
            message = dict(message, source_tp0_only=True, source_tp_rank=self.tp_rank)
        message = dict(message, peer=self.peers[endpoint], producer=self.producer)
        timeout = self.config.timeout if timeout is None else timeout
        op = message["op"]
        pool = self._control_pools.get(endpoint)
        if pool is None or op not in _POOLED_CONTROL_OPERATIONS:
            return call(endpoint, message, timeout=timeout)
        if op not in ("ack_complete", "ack_transfer", "status"):
            return pool.call(message, timeout=timeout)

        # Only duplicate-safe cleanup and status can be reissued here. The
        # failed lease is already retired. Never repeat a Pull or WRITE.
        if op in ("ack_complete", "ack_transfer"):
            timeout = min(timeout, CLEANUP_ACK_TIMEOUT)
        deadline = time.monotonic() + timeout
        try:
            return pool.call(message, timeout=timeout)
        except OSError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            result = pool.call(message, timeout=remaining)
            _log_control_recovery(endpoint, message, "retry")
            return result

    def bind(self, metadata):
        if self._production is not None:
            raise RuntimeError("cannot replace an unfinished grouped Prefill frame")
        if self._target_buffer:
            self._flush_targets()
        self.metadata = deepcopy(metadata)
        if self._resident_layers is not None:
            self._resident_layers.begin(self.metadata.requests.values(), self._contributors)
        if self._batch_ack_peers or self._peer_dispatch:
            # Each task retains this frame's snapshot, even if a later chunk
            # of the same request binds before this frame finishes.
            self._frame_requests = self._snapshot_requests()
        if self._peer_dispatch:
            self._frame_peers = self._group_by_peer()
        if self._batch_ack_peers:
            if not self._peer_dispatch:
                self._frame_identities = tuple((req_id, generation) for req_id, _, generation in self._frame_requests)
            self._frame_acks = {req_id: _TargetAcks(self._target_layers) for req_id in self.metadata.requests}
        self.dispatched, self.draft_written = set(), set()
        self.draft_skipped = self.draft_completed = False
        self._draft_forward = None
        if self._source_reads is not None:
            self._frame += 1
        self.forward_pending.update(metadata.requests)
        for req_id, request in metadata.requests.items():
            if self.diagnostics:
                self.diagnostics.select(self.external_id(req_id), metadata.generations[req_id], alias=req_id)
            self.active_requests[req_id] = (request, metadata.generations[req_id])
            if self.request_observer is not None:
                notify(
                    self.request_observer,
                    "request_bound",
                    request_id=req_id,
                    external_id=self.external_id(req_id),
                    generation=metadata.generations[req_id],
                    tokens=request.prompt_len,
                    name="P_REQUEST_BOUND",
                )
            if request.chunk_finish:
                self.final_submitted.add(req_id)
        if self._batch_peers:
            self._partition_targets()
        for req_id, params in getattr(metadata, "cancellations", {}).items():
            self.active_requests[req_id] = (SimpleNamespace(**params), params["kvaf_generation"])
        if self._dependencies is not None and self._frame_requests:
            # Only the last Prefill chunk has a complete source table. Keep
            # near-limit batches on the native, explicit draft-skip decision.
            if self.draft_limit is None or all(
                req.prompt_len + self.num_spec_tokens <= self.draft_limit for _, req, _ in self._frame_requests
            ):
                self._start_production()

    def _partition_targets(self):
        # Legacy endpoints and diagnostic requests keep issuing each layer
        # immediately, even when another request in this frame is batched.
        self._batch_requests, self._single_peers = [], []
        self._queued_targets = 0
        for peer in self._frame_peers:
            endpoint, subset, identities, blocks = peer
            if endpoint not in self._batch_peers:
                self._single_peers.append(peer)
                continue
            members = []
            for item, identity in zip(subset, identities):
                diagnostic = self.diagnostics is not None and self.diagnostics.active(item[0])
                request = item[1]
                plan = None
                if (
                    self._request_plan_peers
                    and endpoint in self._request_plan_peers
                    and not diagnostic
                    and request.chunk_finish
                    and request.local_transed_tokens == 0
                    and fits_control_frame(request.prompt_len, self._target_layers)
                ):
                    plan = RequestPlan()
                if plan is None and (
                    diagnostic
                    or (self._batch_width == 1 and not self.config.optimize_push_batch_write)
                    or not fits_control_frame(request.prompt_len, self._batch_width)
                ):
                    self._single_peers.append((endpoint, (item,), (identity,), blocks))
                else:
                    members.append((item, identity, plan))
            if len(members) == 1 and self._batch_width == 1 and members[0][2] is None:
                item, identity, _ = members[0]
                self._single_peers.append((endpoint, (item,), (identity,), blocks))
            elif members:
                self._batch_requests.append((endpoint, members, blocks))

    def wait_layer(self, layer):
        if self._resident_layers is not None:
            names = self._resident_layers.groups.get(layer)
            if names and names[0] != layer:
                # The leader also reads this layer when packing a resident page.
                self._wait_layer(names[0])
        self._wait_layer(layer)

    def _wait_layer(self, layer):
        if self._target_buffer and layer in self._target_buffer:
            self._flush_targets()
        if self._request_planner is not None:
            layer = self._read_layer.get(layer, layer)
        if (
            self._target_events is not None
            and layer in self.memories
            and (self.memories[layer].offload_main or self._request_planner is not None)
        ):
            # Independent requests on the same peer may finish out of order.
            # Only the last chunk of each request covers its own predecessors.
            pending = (future for key, future in self.futures.items() if key[0] == layer)
            if self._resident_layers is not None:
                # A sibling wait can span retirement of other, unrelated
                # reads. Keep the matching futures alive across result().
                pending = tuple(pending)
            for future in pending:
                future.result(timeout=self.config.timeout)
            return
        if self._peer_dispatch:
            # Fallback for an unproven write. Each peer FIFO covers all its
            # earlier chunks, even if it was absent from the latest frame.
            for endpoint in self.peers:
                future = self.futures.get((layer, endpoint))
                if future is not None:
                    future.result(timeout=self.config.timeout)
            return
        future = self.futures.get(layer)
        if future is not None:
            # Failed ACKs retain Ready and layer memory; propagating the failure
            # stops subsequent scatter rather than reusing uncertain storage.
            future.result(timeout=self.config.timeout)

    def wait_all(self, written_blocks=None):
        # Graph replay omits Python layer-entry hooks. Drain the previous
        # frame before any native cache zeroing or graph scatter can reuse it.
        if self._source_reads is not None:
            return self._wait_source_reads(written_blocks)
        if self.request_observer is not None and self.metadata is not None and self.futures:
            return observed_call(
                self.request_observer,
                "P.source_reuse_wait",
                self._wait_dispatched_layers,
                context=dict(request_ids=tuple(self.metadata.requests)),
            )
        return self._wait_dispatched_layers()

    def _pending_source_reads(self):
        if self._completed is not None:
            self._reap_requests()
            return [reads[0] for reads in self._source_reads.values()]
        if self._target_buffer:
            self._flush_targets()
        pending = []
        idle = [] if self._peer_dispatch else None
        for key, reads in self._source_reads.items():
            # Each key is FIFO, including the per-generation Target keys.
            while reads and reads[0].future.done():
                reads[0].future.result()
                del reads[0]
            pending.extend(reads)
            if idle is not None and not reads:
                idle.append(key)
        if idle:
            for key in idle:
                del self._source_reads[key]
                del self.futures[key]
        return pending

    def wait_cache_update(self, destinations):
        """Fence native zero/copy destinations across Target AND draft storage.

        An empty destination set only reaps finished reads (including failures).
        This check precedes bind and never authorizes a subsequent forward.
        """
        if self._source_reads is None:
            # Synchronous prefix restores also run without overlap tracking.
            return self.wait_all()
        self._checked_frame = self._checked_draft_frame = None
        if self._completed is not None and not destinations:
            self._reap_requests()
            if self._transferring and self.prefill_trace is not None:
                notify(self.prefill_trace, "idle_skip")
            return
        pending = self._pending_source_reads()
        if not pending:
            return
        if not destinations:
            if self.prefill_trace is not None:
                notify(self.prefill_trace, "idle_skip")
            return
        # Native updates apply the same physical page IDs to every cache
        # tensor. Copy sources and outstanding transport reads are read-only.
        conflicts = [
            read
            for read in pending
            if read.blocks is None or any(not blocks.isdisjoint(destinations) for blocks in read.blocks.values())
        ]
        self._fence_reads(pending, conflicts, "cache_update")

    def _wait_source_reads(self, written_blocks):
        self._checked_frame = None
        self._checked_draft_frame = None
        pending = self._pending_source_reads()
        if not pending:
            return
        if written_blocks is None:
            self._fence_reads(pending, pending, None)
            return
        # Target writes only its own arenas. Draft writes are checked at
        # the native proposal, including when draft slot mapping is unknown.
        target_reads = [read for read in pending if self.memories[read.layer].offload_main]
        if not self.config.optimize_source_reuse and any(read.blocks is None for read in target_reads):
            self._fence_reads(target_reads, target_reads, "unknown_target")
        else:
            # A read without a range always conflicts. That uncertainty
            # does not invalidate the known ranges of independent reads.
            conflicts = [read for read in target_reads if read.conflicts(written_blocks)]
            self._fence_reads(target_reads, conflicts, "target_blocks")
        self._checked_frame = self._frame

    def _fence_reads(self, pending, reads, reason):
        if self.prefill_trace is not None:
            # The current step may not yet be bound. Keep its wait separate
            # from P.source_reuse_wait, which belongs to previous source owners.
            return observed_call(
                self.prefill_trace,
                "P.source_fence",
                self._wait_tracked_reads,
                reads,
                context=dict(reads=reads, pending=len(pending), reason=reason),
            )
        self._wait_tracked_reads(reads)

    def _wait_tracked_reads(self, reads):
        if not reads:
            return
        if self.request_observer is not None:
            request_ids = tuple(dict.fromkeys(req_id for read in reads for req_id, _ in read.requests))
            observed_call(
                self.request_observer,
                "P.source_reuse_wait",
                self._drain_tracked_reads,
                reads,
                context=dict(request_ids=request_ids),
            )
        else:
            self._drain_tracked_reads(reads)

    def _drain_tracked_reads(self, reads):
        for read in reads:
            read.future.result(timeout=self.config.timeout)

    def wait_layer_before_write(self, layer):
        if self._source_reads is not None and layer in self.memories and layer not in self.dispatched:
            if self.memories[layer].offload_main:
                if self._checked_frame == self._frame:
                    return
            elif self._checked_draft_frame == self._frame and layer not in self.draft_written:
                return
        self.wait_layer(layer)

    def end_draft_writes(self):
        self._checked_draft_frame = None

    def wait_draft(self, written_blocks=None):
        if self._source_reads is None:
            return
        self.end_draft_writes()
        reads = [read for read in self._pending_source_reads() if not self.memories[read.layer].offload_main]
        if not reads:
            return
        # A draft proof applies only to this proposal and must cover the
        # physical storage groups of every potentially unread MTP plane.
        if written_blocks is None or any(
            read.frame >= self._frame
            or read.blocks is None
            or any(not written_blocks.get(group) for group in self.memories[read.layer].groups.values())
            for read in reads
        ):
            self._fence_reads(reads, reads, "unknown_draft")
            return
        conflicts = [read for read in reads if read.conflicts(written_blocks)]
        self._fence_reads(reads, conflicts, "draft_blocks")
        self._checked_draft_frame = self._frame

    def _wait_dispatched_layers(self):
        for layer in self.futures:
            self.wait_layer(layer)

    def begin_draft_forward(self) -> bool:
        # Only the runner's real native proposal arms the forward callback.
        if self.config.push_after_prefill:
            return False  # The final frame event covers all MTP writes.
        if self.active and self.metadata is not None and self.metadata.requests:
            self._draft_forward = _DraftForward()
            return True
        return False

    def record_draft_forward(self):
        draft = self._draft_forward
        if draft is None:
            return
        if draft.forward_returned:
            draft.event = None
            return
        draft.forward_returned = True
        if draft.write_hooks == 1 and draft.stream is not None and draft.stream == self.stream_factory():
            draft.event = self.event_factory()

    def abort_draft_forward(self):
        if self._draft_forward is not None:
            self._draft_forward = None
            self.draft_written.clear()

    def written(self, layer, *, write_hook=True):
        if self.metadata is None or not self.metadata.requests or layer not in self.memories:
            return
        if not self.memories[layer].offload_main:
            # Native MTP may write this cache more than once. Dispatch its
            # final prompt snapshot at deferred native connector finalization.
            if not self.draft_skipped:
                self.draft_written.add(layer)
                draft = self._draft_forward
                if draft is not None:
                    draft.event = None  # A later write must be covered by the finalization event.
                    if write_hook:
                        draft.write_hooks += 1
                        if draft.write_hooks == 1:
                            draft.layer, draft.stream = layer, self.stream_factory()
            return
        if not self.config.push_after_prefill:
            self._dispatch(layer)
        elif self._production is not None:
            self._production.written(self, layer)

    def skip_drafting(self, limit):
        if self.metadata is None or not self.metadata.requests:
            return
        if limit != self.draft_limit or any(
            request.prompt_len + self.num_spec_tokens <= limit for request in self.metadata.requests.values()
        ):
            raise RuntimeError("native draft skip cannot omit KV required by a future D draft")
        # Native DP alignment may execute dummy MTP forwards. Their hooks do
        # not describe request KV and must never trigger a real source Pull.
        self.draft_skipped = True
        self.draft_written.clear()
        self._draft_forward = None

    def complete_drafting(self):
        if self.draft_skipped:
            raise RuntimeError("one native frame cannot both skip and complete drafting")
        self.draft_completed = True

    def _snapshot_requests(self):
        return tuple(
            (req_id, request, self.metadata.generations[req_id]) for req_id, request in self.metadata.requests.items()
        )

    def _check_plan_capacity(self, endpoint, tokens):
        fragments = endpoint in self._fragment_peers
        if not fits_control_frame(tokens, len(self.memories), allow_fragments=fragments):
            raise ValueError(
                f"request_level_transfer exceeds the PD control frame budget at {endpoint}: "
                f"tokens={tokens} layers={len(self.memories)} plan_fragments={fragments}. "
                "Update both P and D or reduce max_model_len."
            )

    def _group_by_peer(self):
        groups = {}
        for item in self._frame_requests:
            req_id, request, generation = item
            # The frame owns a deep copy. Reuse immutable tables across
            # layer plans instead of copying long prefixes at each send.
            request.local_block_ids = tuple(map(tuple, request.local_block_ids))
            endpoint = self._route(request)[0]
            if self._request_planner is not None:
                self._check_plan_capacity(endpoint, request.prompt_len)
            previous = self.active_requests.get(req_id)
            if previous is not None and (previous[1] != generation or self._route(previous[0])[0] != endpoint):
                raise ValueError("Push request changed generation or endpoint before source release")
            groups.setdefault(endpoint, []).append(item)
        return tuple(
            (endpoint, tuple(items), tuple((req_id, generation) for req_id, _, generation in items), {})
            for endpoint, items in groups.items()
        )

    def _dispatch(self, layer, *, skipped=False):
        if layer in self.dispatched:
            return
        if self._source_reads is None:
            self.wait_layer(layer)
        self.dispatched.add(layer)
        if not self.active:
            return  # Native writes/graph/MTP still finish before local send-complete is reported.
        is_draft = not self.memories[layer].offload_main
        draft = self._draft_forward if is_draft else None
        early = (
            draft is not None
            and draft.event is not None
            and draft.layer == layer
            and self.draft_completed
            and not skipped
        )
        if draft is not None:
            self._draft_forward = None
        reuse_draft_event = early and draft.stream == self.stream_factory()
        event = draft.event if reuse_draft_event else self.event_factory()
        if self._resident_layers is not None and self._resident_layers.active:
            names = self._resident_layers.groups.get(layer)
            if names:
                shared = _SharedProductionEvent(event)
                fence = self._resident_layers.collect(names, layer, shared)
                # Only the leader reads sibling planes. Let each follower
                # issue its own indexer or long-request transfer immediately.
                if layer != names[0]:
                    self._enqueue_layer(layer, shared, False, False)
                if fence is not None:
                    # No issuer, source lock or pipeline slot is held waiting
                    # for a future hook, even when the group exceeds the window.
                    self._enqueue_layer(names[0], fence, False, False)
                return
        self._enqueue_layer(layer, event, skipped, reuse_draft_event)

    def _enqueue_layer(self, layer, event, skipped, reuse_draft_event):
        is_draft = not self.memories[layer].offload_main
        # Snapshot host metadata: the runner may bind the next scheduler step
        # while this layer is still being read remotely.
        requests = self._frame_requests if self._batch_ack_peers or self._peer_dispatch else self._snapshot_requests()
        acks = None if is_draft else self._frame_acks
        reads = None if self._peer_dispatch or self._source_reads is None else self._source_reads[layer]
        limit = MTP_CHUNKS_IN_FLIGHT if is_draft else TARGET_CHUNKS_IN_FLIGHT
        if self._push_initiator is None and reads is not None and len(reads) >= limit:
            # Keep the existing Pull queue limits. Push holds the native KV
            # blocks through its futures and only fences conflicting writes.
            self._wait_tracked_reads((reads[0],))
            del reads[0]
        if self.request_observer is not None:
            notify(self.request_observer, "p_task", name="P_SEND_QUEUED", layer=layer, requests=requests)
        executor = self._executors[self._layer_group[layer]]
        draft_event_origin = None
        if self._push_initiator is not None and is_draft and not skipped:
            draft_event_origin = "draft_forward" if reuse_draft_event else "dispatch"
        if self._peer_dispatch:
            pipeline = self._pipeline and not is_draft
            if pipeline and self._target_events is not None:
                event = _ProductionEvent(event)
                ready = self._target_events.submit(self._wait_production, event, layer, requests, None)
                self._dispatch_scheduled(executor, layer, event, ready, acks)
                return
            if len(self._frame_peers) > 1 or (pipeline and len(requests) > 1):
                event = _SharedProductionEvent(event)
            groups = self._block_groups[layer]
            for endpoint, subset, identities, frame_blocks in self._frame_peers:
                key = layer, endpoint
                if groups not in frame_blocks:
                    frame_blocks[groups] = self._source_blocks(layer, subset)
                if pipeline:
                    starts = (
                        partial(self._send_after, None, layer, (item,), event, skipped, None, acks) for item in subset
                    )
                    future = executor.submit(endpoint, layer, starts)
                else:
                    future = executor.submit(
                        endpoint, self._send_after, None, layer, subset, event, skipped, draft_event_origin, acks
                    )
                self.futures[key] = future
                read = _SourceRead(self._frame, layer, identities, frame_blocks[groups], future)
                self._source_reads.setdefault(key, []).append(read)
            return
        if reads is None:
            self.futures[layer] = executor.submit(
                self._send_layer, layer, requests, event, skipped, draft_event_origin, acks
            )
            return
        blocks = self._source_blocks(layer, requests)
        previous = self.futures.get(layer)
        # D accepts each layer's chunks in order. Queue on the executor
        # so compute does not wait for the previous chunk at dispatch.
        future = executor.submit(self._send_after, previous, layer, requests, event, skipped, draft_event_origin, acks)
        self.futures[layer] = future
        identities = (
            self._frame_identities
            if self._batch_ack_peers
            else tuple((req_id, generation) for req_id, _, generation in requests)
        )
        reads.append(_SourceRead(self._frame, layer, identities, blocks, future))

    def _dispatch_scheduled(self, executor, layer, event, ready, acks):
        # The tracker stays on the producer thread. The event worker only
        # observes the immutable frame and wakes the appropriate peer lanes.
        if not self._batch_requests:
            self._submit_target(executor, layer, event, ready, acks, self._frame_peers)
            return
        if self._single_peers:
            self._submit_target(executor, layer, event, ready, acks, self._single_peers)
        # A layer group must fit each physical source's lookahead window.
        # Native layer hooks need not alternate between sources.
        group = self._layer_group[layer]
        if self._target_buffer and sum(self._layer_group[k] == group for k in self._target_buffer) >= executor.window:
            self._flush_targets()
        if self._target_buffer is None:
            self._target_buffer = {}
        self._target_buffer[layer] = event, ready
        self._queued_targets += 1
        if len(self._target_buffer) == self._batch_width or self._queued_targets == self._target_layers:
            self._flush_targets()

    def _submit_target(self, executor, layer, event, ready, acks, peers):
        groups = self._block_groups[layer]
        for endpoint, subset, identities, frame_blocks in peers:
            starts = []
            for item, identity in zip(subset, identities):
                block_key = groups, identity
                if block_key not in frame_blocks:
                    frame_blocks[block_key] = self._source_blocks(layer, (item,))
                start = partial(self._send_after, None, layer, (item,), event, False, None, acks)
                starts.append((identity, start))
            if self.config.optimize_push_batch_write:
                # The previous chunk may have shared a task queued under a
                # different member. Preserve each cursor on the single path.
                futures = []
                for identity, start in starts:
                    prior = self.futures.get((layer, endpoint, *identity))
                    gate = ready if prior is None else when_ready((ready, prior))
                    futures.extend(executor.submit_requests(endpoint, layer, gate, [(identity, start)]))
            else:
                futures = executor.submit_requests(endpoint, layer, ready, starts)
            for identity, future in zip(identities, futures):
                key = layer, endpoint, *identity
                self.futures[key] = future
                read = _SourceRead(self._frame, layer, (identity,), frame_blocks[groups, identity], future)
                self._source_reads.setdefault(key, []).append(read)

    def _flush_targets(self):
        # Only the producer touches this buffer. Flush it before every fence,
        # frame change and shutdown so even a short tail owns a tracked read.
        layers, self._target_buffer = self._target_buffer, None
        lanes = {}
        for layer in layers:
            lanes.setdefault(self._layer_group[layer], []).append(layer)
        production = when_ready(ready for _, ready in layers.values())
        # Charge one slot per request AND layer. Never widen a physical
        # source's lookahead window or wait for another frame to fill it.
        width = 1
        if self.config.optimize_push_batch_write:
            width = min(self._executors[group].window // len(names) for group, names in lanes.items())
        for endpoint, members, blocks in self._batch_requests:
            group = []
            for entry in members:
                # Keep requests with outstanding chunk cursors independent.
                # They can wake later without stalling ready siblings.
                if width > 1 and any((layer, endpoint, *entry[1]) in self.futures for layer in layers):
                    self._submit_batch(endpoint, (entry,), blocks, layers, lanes, production)
                    continue
                group.append(entry)
                if len(group) == width:
                    self._submit_batch(endpoint, group, blocks, layers, lanes, production)
                    group = []
            if group:
                self._submit_batch(endpoint, group, blocks, layers, lanes, production)
        if self._request_plan_peers and self._queued_targets == self._target_layers:
            # Queued tasks now own their plans. Do not pin replies on idle P.
            self._batch_requests = None

    def _submit_batch(self, endpoint, members, frame_blocks, layers, lanes, production):
        batch = TargetBatch(self, endpoint, members, tuple(layers), self._frame_acks)
        deps = [production]
        for _, identity, plan in members:
            # Chunk boundaries may change after preemption or graph replay.
            for layer in layers:
                previous = self.futures.get((layer, endpoint, *identity))
                if previous is not None:
                    deps.append(previous)
            if plan is not None:
                if plan.ready is None:
                    plan.ready = batch.planned
                else:
                    deps.append(plan.ready)
        ready = when_ready(deps)
        for group, names in lanes.items():
            future = batch.submit(self._executors[group], members[0][1], tuple(names), ready, layers)
            for item, identity, _ in members:
                for layer in names:
                    key = layer, endpoint, *identity
                    block_key = self._block_groups[layer], identity
                    if block_key not in frame_blocks:
                        frame_blocks[block_key] = self._source_blocks(layer, (item,))
                    self.futures[key] = future
                    read = _SourceRead(self._frame, layer, (identity,), frame_blocks[block_key], future)
                    self._source_reads.setdefault(key, []).append(read)

    def _source_blocks(self, layer, requests):
        blocks = {}
        groups = self.memories[layer].groups.values()
        if self._resident_layers is not None:
            groups = self._block_groups.get(layer, groups)
        for _, request, _ in requests:
            tokens = min(request.local_computed_tokens, request.prompt_len)
            first = request.local_transed_tokens // BLOCK_SIZE
            full, tail = divmod(tokens, BLOCK_SIZE)
            stop = full + int(request.chunk_finish and tail != 0)
            if first < 0 or stop < first:
                return None
            # Cover every plane and TP contributor. The actual planner can
            # read a subset, depending on the path and rank.
            for group in groups:
                table = request.local_block_ids[group]
                if stop > len(table):
                    return None
                blocks.setdefault(group, set()).update(table[first:stop])
        return blocks

    def _send_after(self, previous, layer, requests, event, skipped, draft_event_origin=None, acks=None):
        if self.request_observer is not None:
            notify(self.request_observer, "p_task", name="P_EXECUTOR_ENTER", layer=layer, requests=requests)
        if previous is not None:
            if self.request_observer is None:
                previous.result(timeout=self.config.timeout)
            else:
                observed_call(
                    self.request_observer,
                    "P.previous_chunk_wait",
                    previous.result,
                    timeout=self.config.timeout,
                    context=dict(layer=layer, requests=requests),
                )
        return self._send_layer(layer, requests, event, skipped, draft_event_origin, acks)

    def _log_source_sync(self, name, layer, requests, origin, **fields):
        diag = self.diagnostics
        if diag is None:
            return
        for req_id, request, generation in requests:
            external_id = self.external_id(req_id)
            if diag.active(external_id):
                first = request.local_transed_tokens // BLOCK_SIZE
                tokens = min(request.local_computed_tokens, request.prompt_len)
                diag.emit(
                    name,
                    (req_id, generation, layer, first, tokens, request.chunk_finish),
                    request=external_id,
                    generation=generation,
                    layer=layer,
                    first=first,
                    tokens=tokens,
                    final=request.chunk_finish,
                    event_origin=origin,
                    native_tid=get_native_id(),
                    **fields,
                )

    def _wait_production(self, event, layer, requests, draft_event_origin):
        trace = self.diagnostics is not None and (
            layer is None or draft_event_origin is not None or (self._pipeline and self.memories[layer].offload_main)
        )
        if trace:
            started = time.monotonic()
            if layer is None:
                phase, origin = "PUSH_PREFILL_SOURCE_SYNC", "after_prefill"
            else:
                phase = "PUSH_MTP_SOURCE_SYNC" if draft_event_origin is not None else "PUSH_TARGET_SOURCE_SYNC"
                origin = draft_event_origin or "dispatch"
            self._log_source_sync(f"{phase}_BEGIN", layer, requests, origin)
        if self.request_observer is not None:
            if layer is None:
                context = dict(request_ids=tuple(item[0] for item in requests))
            else:
                context = dict(layer=layer, requests=requests)
            observed_call(self.request_observer, "P.production_wait", event.synchronize, context=context)
        else:
            event.synchronize()
        if trace:
            self._log_source_sync(
                f"{phase}_END",
                layer,
                requests,
                origin,
                elapsed_ms=round((time.monotonic() - started) * 1000, 3),
            )

    def _send_layer(self, layer, requests, event, skipped=False, draft_event_origin=None, acks=None):
        if self.request_observer is not None:
            if self._source_reads is None:
                notify(self.request_observer, "p_task", name="P_EXECUTOR_ENTER", layer=layer, requests=requests)
            notify(self.request_observer, "p_task", name="P_SEND_STARTED", layer=layer, requests=requests)
        # Pipeline workers bind their device once, before the first forward.
        if not self._pipeline:
            self.activate()
        memory = self.memories[layer]
        if self._target_events is None or (not memory.offload_main and not self.config.push_after_prefill):
            event = _ProductionEvent(event)
        if self._push_initiator is None or (draft_event_origin is not None and self.config.npu_hbm_push_mtp_host_sync):
            self._wait_production(event, layer, requests, draft_event_origin)
        for req_id, request, generation in requests:
            endpoint, ratio, member, d_rank = self._route(request)
            registration = self.registrations[endpoint, layer]
            if self.request_observer is not None:
                # The per-layer production event and routing metadata exist.
                notify(
                    self.request_observer,
                    "p_eligible",
                    layer=layer,
                    request_id=req_id,
                    request=request,
                    generation=generation,
                    member=member,
                    ratio=ratio,
                    peer=endpoint,
                )
            operation = registration.owner.operation(self.config.timeout)
            if self.request_observer is not None:
                operation = ObservedLock(
                    operation,
                    self.request_observer,
                    dict(request_id=req_id, generation=generation, layer=layer),
                    name="P.source_group_wait",
                )
            with operation:
                message = {
                    "op": "plan",
                    "request": self.external_id(req_id),
                    "generation": generation,
                    "cohort": f"{self.producer.rsplit(':', 1)[0]}:{d_rank}",
                    "layer": layer,
                    "first": request.local_transed_tokens // 128,
                    "tokens": min(request.local_computed_tokens, request.prompt_len),
                    "final": request.chunk_finish,
                    "member": member,
                    "ratio": ratio,
                    "tables": memory.tables(request.local_block_ids),
                    "draft_skipped": skipped,
                }
                if self._push_initiator is None:
                    planned = self._call(endpoint, message)
                else:
                    message["job"] = uuid4().hex
                    planned = self._retry_push_metadata(endpoint, message)
                    if "resident_pages" in planned and member == 0:
                        message["resident_blocks"] = request.local_block_ids
                if "verify" in planned:
                    expected = self.diagnostics.spans(
                        memory,
                        message["tables"],
                        message["tokens"],
                        message["first"],
                        message["final"],
                        member,
                        ratio,
                        skipped,
                    )
                    self.diagnostics.address_check(
                        expected,
                        planned["verify"],
                        planned["job"],
                        request=message["request"],
                        generation=generation,
                        layer=layer,
                        path="P_source",
                    )
                if self.diagnostics and planned.get("trace"):
                    self.diagnostics.emit(
                        "SEND_PLAN",
                        planned["job"],
                        request=message["request"],
                        generation=generation,
                        layer=layer,
                        member=member,
                        ratio=ratio,
                        first=message["first"],
                        tokens=message["tokens"],
                        final=message["final"],
                        draft_skipped=skipped,
                        count=planned["count"],
                        endpoint=endpoint,
                    )
                if self._push_initiator is not None and planned["count"]["npu"] and not event.complete:
                    # Planning can overlap the producing forward. Finish the
                    # event on this sender before submitting either DMA path.
                    try:
                        self._wait_production(event, layer, requests, draft_event_origin)
                    except Exception as exc:
                        # The plan holds destination pages, but no DMA used them.
                        self._complete_job(
                            endpoint,
                            planned["job"],
                            generation,
                            push_result=dict(state="failed", error=f"P source Event wait failed: {exc}"),
                        )
                        raise
                replicas = None
                if self.diagnostics and self.diagnostics.verify and planned.get("trace"):
                    event.synchronize()
                    layout = memory.describe(layer)
                    end = message["tokens"] // 128 + int(message["final"] and message["tokens"] % 128 > 0)
                    replicas = []
                    for block in () if skipped else range(message["first"], end):
                        size = min(128, message["tokens"] - block * 128) * 656
                        offset = layout.offset("main", message["tables"]["main"], block)
                        replicas.append((block, size, self.diagnostics.hashes(memory.tensor, (offset,), (size,))[0]))
                push_result = None
                target_acks = acks[req_id] if acks is not None and endpoint in self._batch_ack_peers else None
                if self._push_initiator is not None:
                    if (
                        self._pipeline
                        and memory.offload_main
                        and (planned["count"]["cpu"] or self._target_completions is not None)
                    ):
                        # Nonzero TP contributors also owe Complete, even for
                        # an empty range or an Indexer-only WRITE.
                        return self._pipeline_target(
                            endpoint, registration, message, planned, event, replicas, target_acks
                        )
                    push_result = self._send_push_job(endpoint, registration, message, planned, event)
                else:
                    if all(planned["count"].values()) and planned.get("parallel_pull_v1") is not True:
                        raise RuntimeError("P/D parallel Pull protocol mismatch; update and restart both P and D")
                    self._send_pull_batches(endpoint, registration, message, planned, event, ("npu", "cpu"))
                self._complete_job(
                    endpoint,
                    planned["job"],
                    generation,
                    replicas=replicas,
                    async_ack=not memory.offload_main,
                    push_result=push_result,
                    target_acks=target_acks,
                )

    def _send_pull_batches(self, endpoint, registration, message, planned, event, paths):
        job, generation = planned["job"], message["generation"]
        for batch in range(max(planned["count"][path] for path in paths)):
            operations = {}
            for path in paths:
                if batch >= planned["count"][path]:
                    continue
                digests = None
                if "verify" in planned:
                    sources, lengths = planned["verify"][path][batch]
                    digests = self.diagnostics.hashes(registration.tensor, sources, lengths)
                ready = registration.ready(path, event)
                operation = dict(op="pull", job=job, generation=generation, path=path, batch=batch, ready=ready)
                if digests is not None:
                    operation["digests"] = digests
                if self.diagnostics and planned.get("trace"):
                    self.diagnostics.emit(
                        "SOURCE_READY",
                        (job, path, batch),
                        request=message["request"],
                        layer=message["layer"],
                        path=path,
                        batch=batch,
                        sequence=ready.sequence,
                        source=ready.source.source_id,
                        source_bytes=registration.layout.nbytes,
                        mr_id=ready.mr_id,
                    )
                operations[path] = operation
            if self._pull_batches(endpoint, job, generation, registration, operations, message, planned):
                break

    def _retry_push_metadata(self, endpoint, message):
        # Job/lease identities make these metadata operations idempotent.
        # Completion acknowledgements may be retried without replaying DMA.
        deadline = time.monotonic() + self.config.timeout
        try:
            return self._call(endpoint, message, timeout=self.config.timeout)
        except OSError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            result = self._call(endpoint, message, timeout=remaining)
            _log_control_recovery(endpoint, message, "retry")
            return result

    def _submit_target_cpu(self, endpoint, registration, message, planned, event):
        if planned["count"]["cpu"]:
            return self._push_cpu_executor.submit(
                registration.owner.identity, self._send_push_cpu_pull, endpoint, registration, message, planned, event
            )
        return None

    def _pipeline_target(self, endpoint, registration, message, planned, event, replicas, target_acks, *, proofs=None):
        identity = dict(job=planned["job"], generation=message["generation"])
        cpu = self._submit_target_cpu(endpoint, registration, message, planned, event)
        outcome = None
        if planned["count"]["npu"]:
            try:
                outcome = self._issue_push_write(
                    endpoint, registration, message, planned, event, identity, has_cpu=cpu is not None
                )
            except BaseException:
                # Never detach or retire the read while this Ready can still run.
                if cpu is not None:
                    cpu.result()
                raise

        return self._defer_target(endpoint, message, identity, cpu, outcome, replicas, target_acks, proofs)

    def _defer_target(self, endpoint, message, identity, cpu, outcome, replicas, target_acks, proofs):
        observer = self.request_observer
        deferred = None
        if observer is not None and cpu is not None:
            deferred = notify(observer, "begin", name="P.cpu_deferred", context=message)
        trace = self.diagnostics is not None and self.diagnostics.active(message["request"])
        if trace:
            fields = dict(
                **identity,
                request=message["request"],
                layer=message["layer"],
                member=message["member"],
                endpoint=endpoint,
            )
            self.diagnostics.emit(
                "PUSH_PIPELINE_ISSUED",
                identity["job"],
                **fields,
                native_tid=get_native_id(),
                cpu_pending=cpu is not None and not cpu.done(),
            )

        # A combined WRITE still has one proof per member. Its CPU dependency
        # need not wait for the other members of the physical FIFO to drain.
        independent = callable(proofs)
        if independent:
            proofs((identity["job"], outcome), cpu)

        def finish():
            if deferred is not None:
                notify(observer, "end", token=deferred, success=True)
            if cpu is not None:
                self._join_push_cpu(cpu, endpoint, message, identity, outcome)
            if proofs is not None:
                if not independent:
                    proofs.append((identity["job"], outcome))
                return
            if trace:
                self.diagnostics.emit("PUSH_COMPLETE_BEGIN", identity["job"], **fields, native_tid=get_native_id())
            self._complete_job(
                endpoint,
                identity["job"],
                identity["generation"],
                replicas=replicas,
                push_result=outcome,
                target_acks=target_acks,
            )
            if trace:
                self.diagnostics.emit("PUSH_COMPLETE_END", identity["job"], **fields, native_tid=get_native_id())

        return PendingPush(cpu, finish)

    def _send_push_job(self, endpoint, registration, message, planned, event):
        if not planned["count"]["npu"]:
            self._send_pull_batches(endpoint, registration, message, planned, event, ("cpu",))
            return None
        cpu = None
        if planned["count"]["cpu"]:
            cpu = self._push_cpu_executor.submit(
                self._send_push_cpu_pull, endpoint, registration, message, planned, event
            )
        identity = dict(job=planned["job"], generation=message["generation"])
        outcome = None
        try:
            outcome = self._issue_push_write(
                endpoint, registration, message, planned, event, identity, has_cpu=cpu is not None
            )
            return outcome
        finally:
            if cpu is not None:
                if self.diagnostics and planned.get("trace") and not cpu.done():
                    self.diagnostics.emit(
                        "PUSH_WAIT_CPU_PULL",
                        identity["job"],
                        **identity,
                        request=message["request"],
                        layer=message["layer"],
                        member=message["member"],
                        endpoint=endpoint,
                    )
                self._join_push_cpu(cpu, endpoint, message, identity, outcome)

    def _issue_push_write(self, endpoint, registration, message, planned, event, identity, *, has_cpu):
        outcome = self._write_hbm(endpoint, registration, planned, event, identity, message)
        if self.diagnostics and planned.get("trace"):
            self.diagnostics.emit(
                "PUSH_WRITE_OUTCOME",
                identity["job"],
                **identity,
                request=message["request"],
                layer=message["layer"],
                member=message["member"],
                state=outcome["state"],
                error=outcome.get("error"),
            )
        if outcome["state"] == "unresolved" or (outcome["state"] == "failed" and has_cpu):
            # Report WRITE errors promptly while the CPU branch drains.
            self._retry_push_metadata(endpoint, dict(identity, op="push_result", push_result=outcome))
            if outcome["state"] == "unresolved":
                raise RuntimeError(outcome["error"])
            return None
        return outcome  # Piggyback on complete when both branches are ready.

    def _join_push_cpu(self, cpu, endpoint, message, identity, outcome):
        try:
            if self.request_observer is None:
                cpu.result()
            else:
                observed_call(self.request_observer, "P.cpu_join_wait", cpu.result, context=message)
        except Exception:
            if outcome is not None and outcome["state"] == "done":
                # No normal complete will follow a CPU error. Publish
                # the WRITE proof independently for receive recovery.
                self._retry_push_metadata(endpoint, dict(identity, op="push_result", push_result=outcome))
            raise

    def _send_push_cpu_pull(self, endpoint, registration, message, planned, event):
        if not self._pipeline:
            self.activate()
        self._send_pull_batches(endpoint, registration, message, planned, event, ("cpu",))

    def _write_hbm(self, endpoint, registration, planned, event, identity, message):
        diag = self.diagnostics if planned.get("trace") else None
        if diag:
            fields = dict(
                **identity,
                request=message["request"],
                layer=message["layer"],
                member=message["member"],
                endpoint=endpoint,
                source_group=registration.owner.identity,
            )
            diag.emit("PUSH_WAIT_GRANT", identity["job"], **fields)
        try:
            if not planned.get("push_granted") and not self._retry_push_metadata(
                endpoint, dict(identity, op="push_grant")
            ):
                return dict(state="failed", error="D rejected HBM WRITE destination authorization")
            target, stream = self._push_groups[registration.owner.identity]
            max_bytes = self._target_write_bytes if self.memories[message["layer"]].offload_main else PUSH_BATCH_BYTES
            batches = planned["push"]
            resident = "resident_pages" in planned
            if len(batches) + int(resident) != planned["count"]["npu"]:
                raise ValueError("D provided incomplete HBM WRITE addresses")
            if resident:
                if self._resident_writers is None or "resident_blocks" not in message or planned["count"]["cpu"]:
                    raise ValueError("unexpected resident HBM WRITE outside a member-zero direct transfer")
                writer = self._resident_writers[registration.owner.identity]
                first = message["first"]
                tokens = message["tokens"] - first * BLOCK_SIZE
                if not message["final"]:
                    tokens -= tokens % BLOCK_SIZE
            digests = (
                [self.diagnostics.hashes(registration.tensor, offsets, lengths) for offsets, _, lengths in batches]
                if "verify" in planned
                else None
            )
        except Exception as exc:
            return dict(state="failed", error=str(exc))
        token = None
        try:
            for batch_index, batch in enumerate(batches):
                # One host interval per planned batch, even when split into several SDK writes.
                if self.request_observer is not None:
                    token = notify(
                        self.request_observer,
                        "begin",
                        name="connector.push_write",
                        context=dict(message, peer=endpoint, path="npu", batch=batch_index, job=identity["job"]),
                    )
                writes = write_batches(*batch, max_bytes=max_bytes)
                for chunk_index, (sources, destinations, lengths) in enumerate(writes):
                    if diag:
                        key = (identity["job"], batch_index, chunk_index)
                        chunk = dict(
                            batch=batch_index,
                            chunk=chunk_index,
                            segments=len(lengths),
                            bytes=sum(lengths),
                            native_tid=get_native_id(),
                        )
                        diag.emit("PUSH_WRITE_BEGIN", key, **fields, **chunk)
                        self._push_write_watch.start(key, diag, dict(fields, **chunk), event)
                    try:
                        state, detail = self._push_initiator.batch_write(
                            target, registration.metadata.mr_id + 1, sources, destinations, lengths, stream=stream
                        )
                    finally:
                        if diag:
                            self._push_write_watch.finish(key)
                    if diag:
                        diag.emit("PUSH_WRITE_END", key, **fields, **chunk, state=state, detail=detail)
                    if state != "done":
                        if token is not None:
                            notify(self.request_observer, "end", token=token, success=False)
                        return dict(state=state, error=detail)
                if token is not None:
                    notify(self.request_observer, "end", token=token, success=True)
                    token = None
            if resident:
                # The leader's grant covers all main-KV lanes. Its proof
                # must follow both the ordinary WRITE and the resident WRITE.
                if self.request_observer is not None:
                    token = notify(
                        self.request_observer,
                        "begin",
                        name="connector.push_write",
                        context=dict(message, peer=endpoint, path="npu", batch=len(batches), job=identity["job"]),
                    )
                state, detail = writer.write(
                    message["layer"], planned["resident_pages"], message["resident_blocks"], tokens, first
                )
                if token is not None:
                    notify(self.request_observer, "end", token=token, success=state == "done")
                if state != "done":
                    return dict(state=state, error=detail)
        except Exception as exc:
            if token is not None:
                notify(self.request_observer, "end", token=token, success=False)
            return dict(state="unresolved", error=str(exc))
        return dict(state="done", digests=digests)

    def _pull_batches(self, endpoint, job, generation, registration, operations, context, planned):
        """One RPC pairs independent sources; a lost ACK never replays READ."""
        operation = next(iter(operations.values()))
        if len(operations) == 2:
            operation = dict(operation, paired_cpu=operations["cpu"])
        try:
            result = self._call(endpoint, operation)
            results = result["paths"] if len(operations) == 2 else {operation["path"]: result}
        except (ConnectionError, OSError, TimeoutError):
            status_request = dict(op="status", job=job, generation=generation)
            status = self._call(endpoint, status_request)
            if any(
                status["completed"].get((path, item["batch"])) != item["ready"].sequence
                for path, item in operations.items()
            ):
                raise RuntimeError("Pull ACK lost with unresolved original Ready; retain both sources") from None
            results = {}
            for path, item in operations.items():
                error = status["path_errors"].get((path, item["batch"])) if "path_errors" in status else status["error"]
                results[path] = {"error": error} if error else True
            _log_control_recovery(endpoint, operation, "status")
        failed = False
        for path, item in operations.items():
            ready = item["ready"]
            error = isinstance(results[path], dict) and "error" in results[path]
            failed |= error
            if error:
                try:
                    registration.release(path, ready)
                except Exception:
                    registration.cancel(path, ready)
                    registration.release(path, ready)
            else:
                if results[path] is not True:
                    raise RuntimeError("Pull reply did not confirm the original source")
                registration.release(path, ready)
            if self.diagnostics and planned.get("trace"):
                self.diagnostics.emit(
                    "SOURCE_RELEASED",
                    (job, path, item["batch"]),
                    request=context["request"],
                    layer=context["layer"],
                    path=path,
                    sequence=ready.sequence,
                )
        return failed

    def _route(self, request):
        if request.remote_tp_size is None or request.remote_tp_size < 1 or self.tp_size % request.remote_tp_size:
            raise ValueError("P TP must be a multiple of D TP")
        ratio, member, d_rank = self._contributors(request)
        endpoint = f"{request.remote_host}:{request.remote_port + d_rank}"
        if endpoint not in self.peers:
            raise ValueError(f"D worker {endpoint} is outside the configured full mesh")
        return endpoint, ratio, member, d_rank

    def _contributors(self, request):
        if self.config.source_tp0_only:
            if not self.active or request.remote_tp_size != 1:
                raise ValueError("TP0-only transport requires P TP0 and D TP=1")
            # This is the transfer cohort, never a replacement for model TP.
            return 1, 0, 0
        ratio = self.tp_size // request.remote_tp_size
        return ratio, self.tp_rank % ratio, self.tp_rank // ratio

    def _complete_job(
        self, endpoint, job_id, generation, *, replicas=None, async_ack=False, push_result=None, target_acks=None
    ):
        message = dict(job=job_id, generation=generation)
        if replicas is not None:
            message["replicas"] = replicas

        for attempt in range(2):
            try:
                complete = dict(message, op="complete")
                if push_result is not None:
                    complete["push_result"] = push_result
                self._call(endpoint, complete)
                if attempt:
                    _log_control_recovery(endpoint, complete, "retry")
                break
            except OSError:
                status = self._call(endpoint, dict(message, op="status"))
                if status["done"] is True:
                    _log_control_recovery(endpoint, complete, "status")
                    break
                if attempt:
                    raise RuntimeError("layer completion remains unconfirmed; retain source") from None
                # complete is idempotent metadata; never replay its Pulls.
        # Completion is already proven. A lost cleanup ACK must not prevent P
        # storage reuse; D retains only a small terminal record until detach.
        if async_ack and self.mtp_cleanup is not None and self.mtp_cleanup.enqueue(endpoint, job_id, generation):
            return
        self._ack_job(endpoint, message, target_acks)

    def _ack_job(self, endpoint, message, target_acks):
        job_id, generation = message["job"], message["generation"]
        if target_acks is not None:
            jobs = target_acks.confirm(job_id)
            if jobs is None:
                return
            # The last ID still identifies the RPC for existing diagnostics.
            # Replica evidence is consumed by complete, never by cleanup.
            message = dict(job=job_id, generation=generation, jobs=jobs)
        self._ack_cleanup(endpoint, dict(message, op="ack_complete"))

    def _ack_cleanup(self, endpoint, message):
        try:
            self._call(endpoint, message)
        except (OSError, RuntimeError) as exc:
            logging.getLogger("vllm").warning(
                "KVAF PD cleanup unconfirmed: endpoint=%s job=%s generation=%s error=%s",
                endpoint,
                message["job"],
                message["generation"],
                exc,
            )

    def finalize(self):
        if self.config.push_after_prefill:
            return  # Native wait_for_save can run before sample_tokens returns.
        if self.metadata is None or not self.metadata.requests:
            return
        if self._draft_forward is not None and not self.draft_completed:
            return
        for layer, memory in self.memories.items():
            if not memory.offload_main and (self.draft_skipped or self.draft_completed or layer in self.draft_written):
                self._dispatch(layer, skipped=self.draft_skipped)

    def _request_groups(self):
        width = self._request_width
        for endpoint, subset, identities, _ in self._frame_peers:
            for first in range(0, len(subset), width):
                yield endpoint, subset[first : first + width], identities[first : first + width]

    def _start_production(self):
        if any(not req.chunk_finish or req.local_transed_tokens for _, req, _ in self._frame_requests):
            raise RuntimeError("grouped Prefill requires a final frame covering the whole prompt")
        if self._completed is not None and self._transferring.keys() & self.metadata.requests.keys():
            raise RuntimeError("PD request resubmitted before its previous source release")
        production = self._production = _PrefillProduction(self)
        if self.request_observer is not None:
            self._observe_request_queue()
        # Submit Plan once per contributor. Do not install the new source
        # leases until complete_forward: native Target and draft reuse checks
        # must only see previous frames, or they could wait on themselves.
        for endpoint, requests, owners in self._request_groups():
            if self._completed is not None:
                submit = IndependentRequestBatch(self, endpoint, requests).submit_members
            else:
                submit = RequestBatch(self, endpoint, requests).submit_transfer
            production.results[owners[0]] = submit(self._request_planner, None, None, False, production=production)

    def _dispatch_prefill(self):
        if self.dispatched:
            return
        if any(not request.chunk_finish or request.local_transed_tokens for request in self.metadata.requests.values()):
            raise RuntimeError("Prefill Push requires a final frame covering the whole prompt")
        if not (self.draft_completed or self.draft_skipped) and any(
            not memory.offload_main for memory in self.memories.values()
        ):
            raise RuntimeError("Prefill Push requires a completed or explicitly skipped native MTP proposal")
        if not self.active:
            self.dispatched.update(self.memories)
            return

        # Record on the model stream after the last real draft write. Only
        # the source worker waits. Keep frame binding and source tracking on
        # the runner so the next step cannot replace a live block table.
        event = _ProductionEvent(self.event_factory())
        requests = self._frame_requests
        if self._production is not None:
            self._dispatch_requests(event, None)
            self._production.finish(self, event)
            self._production = None
            self.dispatched.update(self.memories)
            return
        ready = self._target_events.submit(self._wait_production, event, None, requests, None)
        if self._request_planner is not None:
            self._dispatch_requests(event, ready)
            self.dispatched.update(self.memories)
            return
        for layer, memory in self.memories.items():
            executor = self._executors[self._layer_group[layer]]
            if self.request_observer is not None:
                notify(self.request_observer, "p_task", name="P_SEND_QUEUED", layer=layer, requests=requests)
            if memory.offload_main:
                self._dispatch_scheduled(executor, layer, event, ready, self._frame_acks)
            else:
                # Keep one FIFO per MTP source and peer. Gate even an empty
                # (skipped) contribution before Plan, without blocking an issuer.
                groups = self._block_groups[layer]
                for endpoint, subset, identities, frame_blocks in self._frame_peers:
                    if groups not in frame_blocks:
                        frame_blocks[groups] = self._source_blocks(layer, subset)
                    start = partial(self._send_after, None, layer, subset, event, self.draft_skipped)
                    (future,) = executor.submit_requests(endpoint, layer, ready, [((self.producer, endpoint), start)])
                    key = layer, endpoint
                    self.futures[key] = future
                    read = _SourceRead(self._frame, layer, identities, frame_blocks[groups], future)
                    self._source_reads.setdefault(key, []).append(read)
            self.dispatched.add(layer)

    def _observe_request_queue(self):
        for layer in self.memories:
            notify(self.request_observer, "p_task", name="P_SEND_QUEUED", layer=layer, requests=self._frame_requests)

    def _dispatch_requests(self, event, ready):
        if self.request_observer is not None and self._production is None:
            self._observe_request_queue()
        for endpoint, requests, owners in self._request_groups():
            future = self._production.results[owners[0]] if self._production is not None else None
            if self._completed is not None:
                self._dispatch_members(endpoint, requests, event, ready, future)
                continue
            blocks = {layer: self._source_blocks(layer, requests) for layer in self._read_representatives}
            if future is None:
                batch = RequestBatch(self, endpoint, requests)
                future = batch.submit_transfer(self._request_planner, event, ready, self.draft_skipped)
            for layer, source_blocks in blocks.items():
                key = layer, endpoint, *owners[0]
                self.futures[key] = future
                read = _SourceRead(self._frame, layer, owners, source_blocks, future)
                self._source_reads.setdefault(key, []).append(read)

    def _dispatch_members(self, endpoint, requests, event, ready, results=None):
        # Snapshot each member's physical ranges before issue. Only the runner
        # mutates the leases, even when a completion callback fires inline.
        blocks = {}
        for item in requests:
            req_id = item[0]
            if req_id in self._transferring:
                raise RuntimeError("PD request resubmitted before its previous source release")
            blocks[req_id] = {layer: self._source_blocks(layer, (item,)) for layer in self._read_representatives}
        if results is None:
            batch = IndependentRequestBatch(self, endpoint, requests)
            results = batch.submit_members(self._request_planner, event, ready, self.draft_skipped)
        for req_id, _, generation in requests:
            future = results[req_id]
            self._transferring[req_id] = future
            for layer, source_blocks in blocks[req_id].items():
                key = layer, endpoint, req_id, generation
                self.futures[key] = future
                read = _SourceRead(self._frame, layer, ((req_id, generation),), source_blocks, future)
                self._source_reads[key] = [read]
            key = endpoint, req_id, generation
            future.add_done_callback(lambda _, key=key, queue=self._completed: queue.put(key))

    def _reap_requests(self):
        # Single consumer. A concurrent arrival can safely wait for the next
        # poll because its source lease is still present.
        while not self._completed.empty():
            endpoint, req_id, generation = self._completed.get_nowait()
            future = self._transferring[req_id]
            try:
                future.result()
            except BaseException:
                # Keep failed reads visible to every later reuse/finish check.
                self._completed.put((endpoint, req_id, generation))
                raise
            del self._transferring[req_id]
            self._released.add(req_id)
            for layer in self._read_representatives:
                key = layer, endpoint, req_id, generation
                del self._source_reads[key]
                del self.futures[key]

    def complete_forward(self):
        if self.metadata is None or not self.metadata.requests:
            return
        if self.config.push_after_prefill:
            self._dispatch_prefill()
        else:
            self.finalize()
            # Captured target graphs may omit Python write hooks.
            for layer, memory in self.memories.items():
                if memory.offload_main and layer not in self.dispatched:
                    self._dispatch(layer)
        if self._target_buffer:
            self._flush_targets()
        missing = self.memories.keys() - self.dispatched
        if missing:
            raise RuntimeError(f"native KV write hooks did not produce the required PD layers: {sorted(missing)}")
        self.forward_pending.difference_update(self.metadata.requests)

    def get_finished(self, finished_req_ids):
        if finished_req_ids:
            self.native_finished.update(finished_req_ids & self.active_requests.keys())
        if not self._peer_dispatch:
            for future in self.futures.values():
                if future.done():
                    future.result()  # Surface failures even when no further forward runs.
        # If native scheduling cancelled a partially-prefilled request, drain
        # its original layer work before letting D discard its allocated blocks.
        if self._completed is not None:
            self._reap_requests()
            if not self._released and not finished_req_ids:
                return set()
            # Either side of the native-finish / transfer-release join can
            # arrive first. Only revisit IDs whose state changed this tick.
            eligible = {
                req_id
                for req_id in self._released.union(finished_req_ids)
                if req_id in self.native_finished
                and req_id not in self.forward_pending
                and req_id not in self._transferring
            }
            self._released.clear()
        else:
            eligible = self.native_finished - self.forward_pending
            if self._source_reads is None:
                if any(not future.done() for future in self.futures.values()):
                    return set()
            else:
                pending = self._pending_source_reads()
                # Block any generation of the native ID until its old reads drain.
                eligible.difference_update(req_id for read in pending for req_id, _ in read.requests)
        cancelled = eligible - self.final_submitted
        for req_id in cancelled & self.active_requests.keys() if self.active else ():
            request, generation = self.active_requests[req_id]
            ratio, member, d_rank = self._contributors(request)
            endpoint = f"{request.remote_host}:{request.remote_port + d_rank}"
            self._call(
                endpoint,
                dict(
                    op="cancel",
                    request=self.external_id(req_id),
                    generation=generation,
                    member=member,
                    ratio=ratio,
                    cohort=f"{self.producer.rsplit(':', 1)[0]}:{d_rank}",
                ),
            )
        done = eligible & self.active_requests.keys()
        self.native_finished.difference_update(done)
        for req_id in done:
            if self.request_observer is not None:
                notify(self.request_observer, "request_released", request_id=req_id)
            self.active_requests.pop(req_id)
            self.final_submitted.discard(req_id)
        return done

    def close(self):
        if self.closed:
            return
        if not self.active:
            self.closed = True
            return
        self._close_sources()

    def _close_sources(self, *, timeout=None):
        if self._production is not None:
            # A failed forward can leave a partly issued request. Unblock
            # outstanding gates, drain workers and retain any uncertain MRs.
            self._production.finish(self, None)
        if self._target_buffer:
            self._flush_targets()
        if self._target_events is not None:
            self._target_events.shutdown(wait=True)
        if self._request_planner is not None:
            self._request_planner.shutdown(wait=True)
        for executor in self._executors.values():
            executor.shutdown(wait=True)
        # A CPU release callback can still submit a request confirmation
        # after its Future has woken the last source lane.
        pools = self._target_completions, self._push_cpu_executor
        if self._completed is not None:
            pools = pools[::-1]
        for pool in pools:
            if pool is not None:
                pool.shutdown(wait=True)
        if self.mtp_cleanup is not None:
            self.mtp_cleanup.close()
        for pool in self._control_pools.values():
            pool.close()
        self._control_pools.clear()
        if self._production is not None and self._production.released:
            raise RuntimeError("incomplete grouped Prefill transfer; retain registered sources")
        for future in self.futures.values():
            future.result()
        first_error = None
        for endpoint in tuple(self.peers):
            try:
                if self._initialization_failed and endpoint not in self._cleanup_barriers:
                    raise RuntimeError(
                        "D lacks source_cleanup_v1; initialization rollback cannot fence late register RPCs"
                    )
                # An ACK is required even after a register reply was lost.
                # D may still have imported a source or be finishing attach.
                self._call(endpoint, {"op": "detach"}, timeout=timeout)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
                logging.getLogger("vllm").exception(
                    "KVAF PD source detach unconfirmed: producer=%s endpoint=%s; retain this peer's sources",
                    self.producer,
                    endpoint,
                )
                continue
            groups = [key for key in self.source_groups if key[0] == endpoint]
            for key in groups:
                group = self.source_groups[key]
                try:
                    group.close()
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
                    logging.getLogger("vllm").exception(
                        "KVAF PD source shutdown unresolved: producer=%s endpoint=%s source_role=%s; "
                        "retain this group's MRs",
                        self.producer,
                        endpoint,
                        key[1],
                    )
                    continue
                del self.source_groups[key]
                self._push_groups.pop(group.identity, None)
                for layer in group.layers:
                    del self.registrations[endpoint, layer]
                    self._registered.discard((endpoint, layer))
            if any(key in self.source_groups for key in groups):
                continue
            del self.peers[endpoint]
            self._cleanup_barriers.discard(endpoint)
        if first_error is not None:
            raise RuntimeError(
                "PD source cleanup incomplete; unresolved sources and bootstrap retained"
            ) from first_error
        if self._push_initiator is not None:
            self._push_initiator.shutdown()
            # Keep registered packing buffers alive across an unresolved detach.
            self._resident_writers = None
        if self.bootstrap is not None:
            self.bootstrap.shutdown()
        self.closed = True
