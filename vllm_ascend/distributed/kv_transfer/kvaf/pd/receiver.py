# SPDX-License-Identifier: Apache-2.0
"""D-side address planning, dual Pull, directory publication and request gate."""

import logging
import time
from collections import deque
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field
from functools import partial
from itertools import chain
from threading import BoundedSemaphore, Condition, Event, Lock, RLock, local
from typing import NamedTuple
from uuid import uuid4

from ..state import RequestCacheState, RequestGroupState
from .admission import CpuPullAdmission, NpuPullAdmission
from .config import (
    DEFAULT_CONTROL_BACKLOG,
    DEFAULT_CPU_PUBLISH_BATCH_LAYERS,
    DEFAULT_CPU_PULL_BATCH_LAYERS,
    DEFAULT_CPU_PULL_PREPARE_DEPTH,
    DEFAULT_CPU_PULL_RESERVE_BATCH_LAYERS,
    MAX_PUSH_LAYERS,
    validate_control_backlog,
    validate_cpu_pull_batch_layers,
    validate_cpu_pull_overlap,
    validate_deferred_publish,
)
from .control import CONTROL_REUSE_V1, CONTROL_REUSE_V2, CONTROL_REUSE_V3, PLAN_FRAGMENTS_V1, ControlServer
from .layout import BLOCK_SIZE, MAX_SEGMENTS, Segments, plan_layer
from .observation import ObservedLock, job_context, notify, observed_call
from .push import (
    HBM_PUSH_PROTOCOL,
    MAX_TARGET_ACKS,
    REQUEST_TRANSFER_V1,
    RESIDENT_LAYER_PUSH_V1,
    RESIDENT_PUSH_V1,
    SOURCE_PUSH_V1,
    TARGET_ACK_BATCH_V1,
    TARGET_BATCH_V1,
    TARGET_REQUEST_PLAN_V1,
    PushReceive,
    PushTarget,
)
from .push_batch import fits_control_frame
from .push_plan import plan_receive_pages
from .registration import pull_api_version, pull_groups, validate_cpu_mr_group, validate_disjoint_layer_layouts
from .state import CompletionGate, Contribution
from .transfer import CpuPullTransfer, NpuPullTransfer


@dataclass
class _CpuReservation:
    """Exclusive writer slots, not yet visible to Decode or its background Put."""

    keys: list[int]
    attempted: bool = False
    put: object | None = None
    fence_safe: bool = False


@dataclass
class _CpuReserveBatch:
    """One immutable subset of a transfer receipt. No Ready or SDK handles."""

    jobs: tuple[str, ...]
    lock: Lock = field(default_factory=Lock)
    pending: dict[str, _CpuReservation] | None = None

    def claim(self, key, job):
        # Only the active Pull owns the SDK transaction and its failure recovery.
        if not self.pending or key not in self.pending:
            raise RuntimeError(f"CPU Pull reservation unavailable for layer {job.layer}")
        reservation = self.pending.pop(key)
        job.transfers.append(reservation)
        return reservation

    def recycle_unused(self, pool):
        # Under Runtime, either before the first claim or after all jobs drained.
        if self.pending:
            for reservation in self.pending.values():
                pool.recycle(pool.release(reservation.keys))
            self.pending.clear()


class _CpuPublication(NamedTuple):
    """Owned host lists only. The Pull lane can retire the SDK handle after Commit."""

    index: int
    keys: list[int]
    addresses: list[int]
    context: dict | None


class _TransferTerminal(NamedTuple):
    """Keep the legacy status prefix and only scalar proof data after release."""

    producer: str
    generation: str
    error: str | None
    request: str
    jobs: frozenset[str]
    outcome: str | None


@dataclass
class PullJob:
    request_id: str
    generation: str
    producer: str
    layer: str
    first: int
    tokens: int
    final: bool
    member: int
    ratio: int
    plan: object
    count: dict
    receive_request: dict = field(repr=False)
    completed: dict = field(default_factory=dict)
    transfers: list = field(default_factory=list)
    finished: bool = False
    error: str | None = None
    acknowledged: bool = False
    diagnostic: bool = False
    replicas_checked: bool = False
    path_errors: dict = field(default_factory=dict)
    # Active ownership is independent of whether a recovery waiter exists.
    pull_active: bool = False
    pull_done: Event | None = field(default=None, repr=False)
    fast_completion_ready: bool = False
    finished_without_runtime: bool = False
    push: PushReceive | None = field(default=None, repr=False)
    plan_reply: dict | None = field(default=None, repr=False)
    plan_inputs: tuple | None = field(default=None, repr=False)
    transfer_jobs: frozenset[str] | None = field(default=None, repr=False)
    unissued: bool = False
    # Shared only by the full-page Target jobs of a single transfer receipt.
    cpu_publications: deque[_CpuPublication] | None = field(default=None, repr=False)
    cpu_reserve_batch: _CpuReserveBatch | None = field(default=None, repr=False)
    # Per-layer plans stay relative to the NPU MR, even if several jobs
    # reference the same plan template. Only the CPU owner holds followers.
    cpu_mr_offset: int = 0
    cpu_followers: tuple["PullJob", ...] = field(default=(), repr=False)


class Receiver:
    def __init__(
        self,
        runtime,
        writer,
        pool,
        memories,
        *,
        host,
        port,
        local_eid="",
        timeout=120,
        control_backlog=DEFAULT_CONTROL_BACKLOG,
        final_contribution_fast_path=False,
        optimize_push_control=False,
        cross_layer_pull=False,
        decode_priority_pull=False,
        optimize_push_receive=False,
        optimize_push_retire=False,
        optimize_decode_retire=False,
        optimize_cpu_pull=False,
        optimize_cpu_pull_prepare=False,
        optimize_cpu_pull_publish=False,
        optimize_cpu_pull_deferred_publish=False,
        cpu_pull_publish_batch_layers=DEFAULT_CPU_PUBLISH_BATCH_LAYERS,
        optimize_cpu_pull_fence_elision=False,
        optimize_cpu_pull_lane=False,
        cpu_pull_prepare_depth=DEFAULT_CPU_PULL_PREPARE_DEPTH,
        cpu_pull_reserve_batch_layers=DEFAULT_CPU_PULL_RESERVE_BATCH_LAYERS,
        cpu_pull_batch_layers=DEFAULT_CPU_PULL_BATCH_LAYERS,
        cpu_pull_decode_budget_mib=0,
        decode_access=None,
        activate=lambda: None,
        stream_factory=lambda: None,
        raw_transfer=NpuPullTransfer,
        start_immediately=True,
        draft_limit=None,
        num_spec_tokens=3,
        diagnostics=None,
        source_tp0_only=False,
        push_target_factory=None,
        push_event_factory=None,
        request_level_transfer=False,
        optimize_resident_direct_push=False,
        optimize_replay_tail_push=False,
    ):
        validate_control_backlog(control_backlog)
        self.runtime, self.writer, self.pool, self.memories = runtime, writer, pool, memories
        self.identity = uuid4().hex
        self.timeout, self.local_eid = timeout, local_eid
        self.cross_layer_pull = cross_layer_pull
        self.decode_priority_pull = decode_priority_pull
        if optimize_push_receive and (not cross_layer_pull or push_target_factory is None):
            raise ValueError("optimize_push_receive requires cross-layer HBM WRITE")
        if optimize_push_retire and not (optimize_push_receive and final_contribution_fast_path):
            raise ValueError("optimize_push_retire requires optimize_push_receive and final_contribution_fast_path")
        if optimize_cpu_pull and not optimize_push_receive:
            raise ValueError("optimize_cpu_pull requires optimize_push_receive")
        if cpu_pull_decode_budget_mib and not optimize_cpu_pull:
            raise ValueError("cpu_pull_decode_budget_mib requires optimize_cpu_pull")
        self._cpu_pull_decode_budget_mib = cpu_pull_decode_budget_mib
        if optimize_cpu_pull_prepare and not (
            optimize_cpu_pull and decode_access is not None and decode_access.priority is not None
        ):
            raise ValueError("optimize_cpu_pull_prepare requires optimize_cpu_pull and decode_compute_priority")
        if optimize_cpu_pull_publish and not optimize_cpu_pull_prepare:
            raise ValueError("optimize_cpu_pull_publish requires optimize_cpu_pull_prepare")
        if request_level_transfer and not (optimize_push_receive and optimize_push_control and diagnostics is None):
            raise ValueError("request_level_transfer requires optimized Push receive/control without KV diagnostics")
        if optimize_replay_tail_push and push_target_factory is None:
            raise ValueError("optimize_replay_tail_push requires HBM WRITE")
        self.optimize_replay_tail_push = optimize_replay_tail_push
        self._resident = None
        if optimize_resident_direct_push:
            if not (push_target_factory and optimize_push_receive and optimize_push_control and diagnostics is None):
                raise ValueError("resident HBM WRITE requires optimized Push receive/control without KV diagnostics")
            from .resident_write import ResidentTargets

            self._resident = ResidentTargets(pool, memories)
        validate_cpu_pull_overlap(
            optimize_cpu_pull_fence_elision,
            optimize_cpu_pull_lane,
            cpu_pull_prepare_depth,
            reserve_layers=cpu_pull_reserve_batch_layers,
            request_level_transfer=request_level_transfer,
            optimize_cpu_pull_prepare=optimize_cpu_pull_prepare,
        )
        validate_cpu_pull_batch_layers(
            cpu_pull_batch_layers,
            request_level_transfer=request_level_transfer,
            optimize_cpu_pull_lane=optimize_cpu_pull_lane,
            optimize_cpu_pull_fence_elision=optimize_cpu_pull_fence_elision,
            optimize_cpu_pull_deferred_publish=optimize_cpu_pull_deferred_publish,
        )
        self._cpu_pull_batch_layers = cpu_pull_batch_layers
        self._elide_cpu_fence = optimize_cpu_pull_fence_elision
        self._exclusive_pool = None
        self._cpu_prepare_windows = {} if optimize_cpu_pull_lane else None
        self._cpu_prepare_depth = cpu_pull_prepare_depth
        self._cpu_reserve_batch_layers = cpu_pull_reserve_batch_layers
        validate_deferred_publish(
            optimize_cpu_pull_deferred_publish,
            cpu_pull_publish_batch_layers,
            request_level_transfer=request_level_transfer,
            optimize_cpu_pull_publish=optimize_cpu_pull_publish,
        )
        self._cpu_publish_batch_layers = (
            min(cpu_pull_publish_batch_layers, len(pool.indices)) if optimize_cpu_pull_deferred_publish else 0
        )
        self.request_level_transfer = request_level_transfer
        self.optimize_push_receive = optimize_push_receive
        self.optimize_push_retire = optimize_push_retire
        self.optimize_decode_retire = optimize_decode_retire
        if optimize_decode_retire:
            self.writer.enable_decode_retire(self.runtime)
        self.optimize_cpu_pull = optimize_cpu_pull
        self.optimize_cpu_pull_prepare = optimize_cpu_pull_prepare
        self.optimize_cpu_pull_publish = optimize_cpu_pull_publish
        self._decode_access = decode_access
        self.push_target_factory = push_target_factory
        self.push_event_factory = push_event_factory
        self._push_targets = {} if push_target_factory is not None else None
        self._lanes = {}
        self.control_backlog = control_backlog
        self.final_contribution_fast_path = final_contribution_fast_path
        self.optimize_push_control = optimize_push_control
        self._control_thread = local() if optimize_push_control else None
        self._push_layouts = None
        # Code that needs both locks takes Runtime first. The fast path only
        # takes the metadata lock, which never spans CANN/SDK work.
        self._completion_lock = Lock()
        self.draft_limit, self.num_spec_tokens = draft_limit, num_spec_tokens
        self.diagnostics = diagnostics
        self.request_observer = None
        self.source_tp0_only = source_tp0_only
        self.activate, self.stream_factory, self.raw_transfer = activate, stream_factory, raw_transfer
        self.condition = Condition(RLock())
        self.sources, self.requests, self.jobs = {}, {}, {}
        self.source_identities = {}
        self.hbm_receiver = None
        self.detached_producers = set()
        self.terminal_jobs = {}
        self.finished, self.errors = set(), set()
        self.native_finished = set()
        self._next_receive_check = None
        self.closed = False
        self._closing = False
        self._listen = host, port
        self.server = None
        if start_immediately:
            self.start()

    def start(self):
        with self.runtime.lock:
            if self.closed or self.server is not None:
                raise RuntimeError("PD control can start only once")
            self.runtime.wait_compute()
            if self._elide_cpu_fence:
                # Only trust the PD writer's pool after warmup and graph
                # capture have drained. Other writers retain the event wait.
                from .runtime import PDTransfer

                if isinstance(self.writer, PDTransfer) and self._decode_access.runtime is self.runtime:
                    self._exclusive_pool = self.writer.exclusive_receive_pool(self.runtime)
                if self._cpu_reserve_batch_layers > 1 and self._exclusive_pool is None:
                    raise RuntimeError("cpu_pull_reserve_batch_layers > 1 requires the exclusive PD receive pool")
                if self._cpu_pull_batch_layers > 1 and self._exclusive_pool is None:
                    raise RuntimeError("cpu_pull_batch_layers > 1 requires the exclusive PD receive pool")
            if self.optimize_push_control or self.optimize_push_receive:
                # Final native views stay registered until this receiver closes.
                # Keep dynamic block tables and tail slots scoped to their seed.
                self._push_layouts = {name: memory.describe(name) for name, memory in self.memories.items()}
                validate_disjoint_layer_layouts(self._push_layouts.values())
            elif self.cross_layer_pull or self._push_targets is not None:
                validate_disjoint_layer_layouts(memory.describe(layer) for layer, memory in self.memories.items())
            if self.cross_layer_pull:
                groups = pull_groups(
                    self.memories, cross_layer_pull=True, cpu_pull_batch_layers=self._cpu_pull_batch_layers
                )
                if self._cpu_pull_batch_layers > 1:
                    self._cpu_source_groups = {tuple(group) for group in groups.values()}
                cpu_lanes = sum(next(iter(group.values())).offload_main for group in groups.values())
                if cpu_lanes and self.runtime.initialize_parallel_cpu_pull() < cpu_lanes:
                    raise RuntimeError("KVAF cannot provide one CPU Pull transaction per Target group")
                for group in groups.values():
                    lane = Lock(), self.stream_factory()
                    if self._cpu_prepare_windows is not None and next(iter(group.values())).offload_main:
                        self._cpu_prepare_windows[lane[0]] = BoundedSemaphore(self._cpu_prepare_depth)
                    self._lanes.update((layer, lane) for layer in group)
                if self.decode_priority_pull and self._push_targets is None:
                    self.runtime.npu_pull_admission = NpuPullAdmission(len(groups))
                elif self._cpu_pull_decode_budget_mib:
                    # HBM WRITE and NPU READ are mutually exclusive. Reuse
                    # the runner's Target + sampling/MTP activity notifications.
                    self.runtime.npu_pull_admission = CpuPullAdmission(self._cpu_pull_decode_budget_mib)
            if self._push_targets is None:
                host, _ = self._listen
                self.hbm_receiver = self.runtime.listen_hbm(
                    "0.0.0.0:0", advertise_address=f"{host}:0", local_eid=self.local_eid
                )
            self.server = ControlServer(
                *self._listen,
                self.dispatch,
                timeout=self.timeout,
                backlog=self.control_backlog,
            )

    def seed(self, request_id, external_id, seed, *, push_fence=None):
        with self.runtime.lock, self.condition:
            if external_id in self.requests:
                if self.requests[external_id]["seed"] != seed:
                    raise ValueError("live request identity reused with another generation")
                return
            # Only the D scheduler can decide residency. Freeze the complete
            # lease locally and export just the pages occupied by the prompt.
            resident = self.pool.policy.resident_receive_pages(request_id, seed.tokens) if self._resident else ()
            tail_blocks = {}
            if not resident and seed.tokens % BLOCK_SIZE:
                tail_blocks = {
                    name: seed.blocks[memory.groups["main"]][seed.tokens // BLOCK_SIZE]
                    for name, memory in self.memories.items()
                    if memory.offload_main
                }
            slot = self.pool.policy.reserve_receive(request_id, tail_blocks)
            self.writer.protect_receive(request_id)
            self.writer.requests[request_id] = [
                RequestGroupState(RequestCacheState(group.layout.block_size)) for group in self.writer.groups
            ]
            self.requests[external_id] = {
                "id": request_id,
                "seed": seed,
                "cohort": None,
                "final": {},
                "paths": {},
                "published": False,
                "cancelled": False,
                "failed": False,
                "failure_reported": False,
                "cancel_votes": set(),
            }
            self._schedule_receive_check(self.requests[external_id])
            if self._push_targets is not None:
                if resident:
                    prompt_pages = (seed.tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
                    self.requests[external_id]["resident_pages"] = resident
                    self.requests[external_id]["resident_prompt"] = resident[:prompt_pages]
                    if not self.request_level_transfer:
                        self.requests[external_id]["resident_progress"] = {}
                # The scheduler retains this request's native block IDs until
                # receive completion. Fence work that used them before seed.
                self.requests[external_id]["push_fence"] = (
                    push_fence if push_fence is not None else self.push_event_factory()
                )
                if self.optimize_push_receive:
                    # reserve_receive bound every Target tail to the same slot.
                    # protect_receive pins it and the scheduler's immutable block
                    # tables until publication or the last cancelled job drains.
                    self.requests[external_id]["tail_slot"] = slot
                    self.requests[external_id]["jobs_by_owner"] = {}
            diagnostic = self.diagnostics and self.diagnostics.select(external_id, seed.generation, alias=request_id)
            if (
                self.optimize_replay_tail_push
                and not (self.diagnostics and self.diagnostics.verify and self.diagnostics.active(request_id))
                and self.pool.policy.can_receive_replay_tail(request_id, seed.tokens)
            ):
                # Pin the compact slot identity for both Plan paths. The
                # aligned final page itself remains owned by the DDR writer.
                self.requests[external_id]["tail_slot"] = slot
                self.requests[external_id]["replay_layers"] = set()
            if diagnostic:
                self.diagnostics.emit(
                    "RECEIVE_SEED",
                    (external_id, seed.generation),
                    request=request_id,
                    external=external_id,
                    generation=seed.generation,
                    tokens=seed.tokens,
                    full_blocks=seed.tokens // BLOCK_SIZE,
                    tail_tokens=seed.tokens % BLOCK_SIZE,
                    replay_tail_push="replay_layers" in self.requests[external_id],
                    groups=[dict(count=len(group), first=list(group[:4])) for group in seed.blocks],
                )
            if self.request_observer is not None:
                notify(
                    self.request_observer,
                    "request_bound",
                    request_id=request_id,
                    external_id=external_id,
                    generation=seed.generation,
                    tokens=seed.tokens,
                    name="D_RECEIVE_SEEDED",
                )
            self.condition.notify_all()

    def _request(self, external_id, generation):
        deadline = time.monotonic() + self.timeout
        with self.condition:
            while external_id not in self.requests and not self.closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("D scheduler allocation metadata has not arrived")
                self.condition.wait(remaining)
            if self.closed:
                raise RuntimeError("PD receiver is closing")
            request = self.requests[external_id]
            if request["seed"].generation != generation:
                raise ValueError("stale request generation")
            return request

    def dispatch(self, message):
        if self.closed or self._closing:
            raise RuntimeError("PD receiver is closed")
        # A control session has its own thread, bound to this worker only.
        # Reconnects get fresh thread-local state. Never cache a failed bind.
        if self._control_thread is None:
            self.activate()
        elif not getattr(self._control_thread, "bound", False):
            self.activate()
            self._control_thread.bound = True
        operation = message["op"]
        if operation == "hello":
            ticket = self.runtime.offload_region()
            if self.diagnostics:
                self.diagnostics.emit(
                    "DDR_REGION",
                    "startup",
                    peer=self.identity,
                    region_id=ticket["region_id"],
                    region_epoch=ticket["epoch"],
                    control_host=self._listen[0],
                    control_port=self._listen[1],
                )
            hello = {
                "peer": self.identity,
                "ticket": ticket,
                "draft_limit": self.draft_limit,
                "num_spec_tokens": self.num_spec_tokens,
                "verify_kv": bool(self.diagnostics and self.diagnostics.verify),
                "source_tp0_only": self.source_tp0_only,
                "source_cleanup_v1": True,
                "pull_api_version": pull_api_version(self.cross_layer_pull),
                "parallel_pull_v1": True,
                "cpu_pull_batch_layers": self._cpu_pull_batch_layers,
                CONTROL_REUSE_V1: True,
                CONTROL_REUSE_V2: True,
                CONTROL_REUSE_V3: True,
                TARGET_ACK_BATCH_V1: self.optimize_push_control,
                TARGET_BATCH_V1: self.optimize_push_receive and self.diagnostics is None,
                TARGET_REQUEST_PLAN_V1: self.optimize_push_receive and self.diagnostics is None,
                REQUEST_TRANSFER_V1: self.request_level_transfer,
                SOURCE_PUSH_V1: self.request_level_transfer,
                PLAN_FRAGMENTS_V1: self.request_level_transfer,
                "receiver": self.hbm_receiver,
                HBM_PUSH_PROTOCOL: self._push_targets is not None,
            }
            if self._resident is not None:
                hello[RESIDENT_PUSH_V1] = True
                if not self.request_level_transfer:
                    hello[RESIDENT_LAYER_PUSH_V1] = self.pool.policy.resident_threshold
            return hello
        if message.get("peer") != self.identity:
            raise ValueError("stale D worker/DDR region")
        if SOURCE_PUSH_V1 in message and (
            message[SOURCE_PUSH_V1] is not True
            or not self.request_level_transfer
            or operation not in ("register_push_target", "plan_transfer")
        ):
            raise ValueError("source Push planning requires request-level registration and Plan")
        if message.get("source_tp0_only", False) is not self.source_tp0_only:
            raise ValueError("P/D source_tp0_only modes must match")
        if operation in ("plan_transfer", "complete_transfer", "ack_transfer") and not self.request_level_transfer:
            raise ValueError("D has request_level_transfer disabled")
        if self._cpu_pull_batch_layers > 1 and operation in ("plan", "plan_batch", "plan_request"):
            raise ValueError("grouped CPU Pull requires plan_transfer")
        if self.source_tp0_only:
            if type(message.get("source_tp_rank")) is not int or message["source_tp_rank"] != 0:
                raise ValueError("TP0-only receiver accepts sources from P TP0 only")
            if operation in ("plan", "plan_batch", "plan_request", "plan_transfer", "cancel") and (
                message["member"],
                message["ratio"],
            ) != (0, 1):
                raise ValueError("TP0-only receiver requires one transfer contributor")
        if operation == "register_push_target":
            return self._register_push_target(message)
        if operation == "register":
            metadata = message["metadata"]
            memory = self.memories[metadata.layout.name]
            if message["offload"] != memory.offload_main:
                raise ValueError("P/D disagree about native Target versus MTP ownership")
            key = (message["producer"], metadata.layout.name)
            with self.runtime.lock:
                if self.closed:
                    raise RuntimeError("PD receiver is closed")
                if message["producer"] in self.detached_producers:
                    raise RuntimeError("source producer has been detached; late registration rejected")
                if key in self.sources:
                    raise ValueError("source already registered")
                ticket = self.runtime.offload_region()
                if (
                    metadata.peer != self.identity
                    or (metadata.region_id, metadata.region_epoch) != (ticket["region_id"], ticket["epoch"])
                    or not metadata.group
                    or type(metadata.mr_id) is not int
                    or not 1 <= metadata.mr_id <= 4096
                ):
                    raise ValueError("invalid source group/MR or DDR region")
                if any(
                    k[0] == message["producer"] and v.group == metadata.group and v.mr_id == metadata.mr_id
                    for k, v in self.sources.items()
                ):
                    raise ValueError("MR already mapped to another layer")
                if self._push_targets is not None:
                    target = self._push_targets.get((message["producer"], metadata.group))
                    if (
                        target is None
                        or target.ticket is None
                        or metadata.mr_id > len(target.layers)
                        or target.layers[metadata.mr_id - 1] != key[1]
                    ):
                        raise ValueError("source layer does not match an initialized HBM WRITE target MR")
                    if self._cpu_pull_batch_layers > 1 and memory.offload_main:
                        self._check_cpu_registration(message["producer"], target.layers, metadata)
                    elif metadata.cpu_mr_id or metadata.cpu_mr_offset or metadata.cpu_mr_length:
                        raise ValueError("unexpected grouped CPU Pull registration")
                # KVAF has already connected the multi-MR source via listen_hbm.
                # This RPC registers only the immutable business layer mapping.
                self.sources[key] = metadata
            return True
        if operation == "detach":
            with self.runtime.lock:
                producer = message["producer"]
                with self._completion_lock:
                    # Other producers can keep installing jobs while Runtime
                    # drains this producer. Only retain this producer's work.
                    retire = []
                    for job in self.jobs.values():
                        if job.producer == producer:
                            if not job.finished:
                                raise RuntimeError("drain original source jobs before detaching")
                            if job.fast_completion_ready:
                                retire.append(job)
                    # Fence register handlers queued behind Runtime. Closing a
                    # TCP connection does not cancel an already-delivered RPC.
                    self.detached_producers.add(producer)
                    self.source_identities = {k: v for k, v in self.source_identities.items() if k[0] != producer}
                self.runtime.wait_compute()
                for job in retire:
                    self._retire_job_transfers(job)
                for key in tuple(self.sources):
                    if key[0] == producer:
                        self.sources.pop(key)
                self.terminal_jobs = {key: value for key, value in self.terminal_jobs.items() if value[0] != producer}
            if self._push_targets is not None:
                self._retire_push_targets(producer)
            return True
        if operation == "plan":
            plan = self._plan if self._push_targets is None else self._plan_push
            if self.request_observer is not None:
                return observed_call(self.request_observer, "D.control.plan", plan, message, context=message)
            return plan(message)
        if operation in ("plan_batch", "plan_request", "plan_transfer"):
            return self._plan_target_batch(message)
        if operation in ("complete_batch", "complete_transfer"):
            return self._complete_target_batch(message)
        if operation == "ack_transfer":
            if "jobs" not in message:
                raise ValueError("request cleanup requires all jobs")
            return self._job_operation("ack_complete", message)
        if operation == "push_grant":
            if "jobs" in message:
                return self._grant_transfer(message)
            return self._grant_push(self._push_job(message), message["job"], wait=True)
        if operation == "push_result":
            return self._accept_push_result(message)
        if self.request_level_transfer and operation in ("complete", "ack_complete"):
            # Only a full receipt can finish or acknowledge a transfer. In
            # particular, validate this before consuming a piggybacked proof.
            with self._completion_lock:
                key = message["job"]
                job = self.jobs.get(key)
                if (job is not None and job.transfer_jobs is not None) or isinstance(
                    self.terminal_jobs.get(key), _TransferTerminal
                ):
                    raise ValueError("request transfer requires a full completion or acknowledgement")
        if operation == "complete" and "push_result" in message:
            self._accept_push_result(message)
        if operation in ("pull", "complete", "status", "ack_complete"):
            if self.request_observer is not None:
                return observed_call(
                    self.request_observer,
                    "D.control.pull_pair" if message.get("paired_cpu") else f"D.control.{operation}",
                    self._job_operation,
                    operation,
                    message,
                    context={key: value for key, value in message.items() if key != "path"}
                    if "paired_cpu" in message
                    else message,
                )
            return self._job_operation(operation, message)
        if operation == "cancel":
            request = self._request(message["request"], message["generation"])
            with self.runtime.lock:
                if request["published"] or request["failure_reported"]:
                    return True  # Late cancellation cannot revoke a published cache.
                member, ratio = message["member"], message["ratio"]
                if type(member) is not int or type(ratio) is not int or not 0 <= member < ratio:
                    raise ValueError("invalid cancellation contributor")
                cohort = (message["cohort"], ratio)
                with self._completion_lock:
                    if request["cohort"] not in (None, cohort):
                        raise ValueError("another producer group attempted to cancel this request")
                    request["cohort"] = cohort
                    request["cancel_votes"].add(member)
                    if len(request["cancel_votes"]) == ratio:
                        request["cancelled"] = True
                if request["cancelled"]:
                    self._fail_request(request)
            if request["cancelled"]:
                self._wake_pull_waiters()
            return True
        raise ValueError("unknown PD control operation")

    def _check_cpu_registration(self, producer, layers, metadata):
        # Registrations arrive in lane order. Validate each whole CPU MR
        # before accepting its last member, including a short final group.
        width = self._cpu_pull_batch_layers
        start = (metadata.mr_id - 1) // width * width
        names = layers[start : start + width]
        if metadata.mr_id == start + len(names):
            previous = [self.sources[producer, name] for name in names[:-1]]
            validate_cpu_mr_group([*previous, metadata], width)

    def _register_push_target(self, message):
        if self._push_targets is None:
            raise RuntimeError("D has npu_hbm_push disabled")
        if message.get(RESIDENT_PUSH_V1, False) is not (self._resident is not None):
            raise ValueError("P/D resident HBM WRITE protocol mismatch, update both workers")
        if message.get(RESIDENT_LAYER_PUSH_V1, False) is not (
            self._resident is not None and not self.request_level_transfer
        ):
            raise ValueError("P/D layered resident HBM WRITE protocol mismatch, update both workers")
        producer, group = message["producer"], message["group"]
        layers = tuple(message["layers"])
        width = message.get("cpu_pull_batch_layers", 1)
        if type(width) is not int or width != self._cpu_pull_batch_layers:
            raise ValueError("P/D cpu_pull_batch_layers must match before target registration")
        if (
            not group
            or not layers
            or len(layers) > 4095
            or len(set(layers)) != len(layers)
            or not set(layers).issubset(self.memories)
            or (width > 1 and layers not in self._cpu_source_groups)
        ):
            raise ValueError("invalid HBM WRITE target group")
        tensors = [self.memories[layer].tensor for layer in layers]
        if self._resident is not None:
            bindings = self._resident.append_bindings(layers, tensors)
            if len(tensors) > 4095:
                raise ValueError("resident HBM WRITE exceeds the target MR limit")
        with self.runtime.lock:
            if self.closed or self._closing or producer in self.detached_producers:
                raise RuntimeError("HBM WRITE target was detached before registration")
            if (producer, group) in self._push_targets:
                raise RuntimeError("HBM WRITE target registration already attempted or detached")
            target = PushTarget(self.push_target_factory(), layers)
            self._push_targets[producer, group] = target
        with target.lock:
            if self.closed or self._closing or producer in self.detached_producers:
                raise RuntimeError("HBM WRITE target was detached before registration")
            target.ticket = target.owner.register(
                tensors,
                initiator=message["initiator"],
                stream=self.stream_factory(),
            )
            reply = target.ticket if self._resident is None else (target.ticket, bindings)
            if message.get(SOURCE_PUSH_V1):
                return reply, tuple((name, self._push_layouts[name].relative_layout()) for name in layers)
            return reply

    def _retire_push_targets(self, producer):
        with self.runtime.lock:
            targets = tuple((key, target) for key, target in self._push_targets.items() if key[0] == producer)
        for key, target in targets:
            with target.lock:
                target.owner.shutdown()
                with self.runtime.lock:
                    self._push_targets.pop(key, None)

    def _push_job(self, message):
        if self._push_targets is None:
            raise RuntimeError("D has npu_hbm_push disabled")
        with self._completion_lock:
            job = self.jobs[message["job"]]
            if (job.producer, job.generation) != (message["producer"], message["generation"]) or job.push is None:
                raise ValueError("stale HBM WRITE job identity")
            return job

    def _plan_push(self, message):
        reply = self._plan(message)
        return self._grant_plan(message, reply)

    def _grant_plan(self, message, reply):
        if not reply["count"]["npu"]:
            return reply
        job = self._push_job(dict(message, job=reply["job"]))
        return dict(reply, push_granted=self._grant_push(job, reply["job"], wait=False))

    def _target_items(self, message, width):
        items = message.get("items")
        transfer = message["op"] in ("plan_transfer", "complete_transfer")
        limit = len(self.memories) if transfer else MAX_PUSH_LAYERS
        if message["op"] in ("plan_request", "plan_transfer"):
            if not transfer:
                limit = sum(memory.offload_main for memory in self.memories.values())
            skipped = message.get("draft_skipped", False)
            if (
                type(items) is not tuple
                or len(items) != limit
                or message.get("first") != 0
                or message.get("final") is not True
                or type(skipped) is not bool
                or (skipped and not transfer)
                or type(message.get("tokens")) is not int
                or not fits_control_frame(
                    message["tokens"], limit, allow_fragments=transfer and message.get(PLAN_FRAGMENTS_V1) is True
                )
            ):
                raise ValueError("request Plan requires all Target layers for one full prompt")
        if (
            not self.optimize_push_receive
            or self.diagnostics is not None
            or type(message.get("request")) is not str
            or type(items) is not tuple
            or not 1 <= len(items) <= limit
            or any(type(item) is not tuple or len(item) != width for item in items)
        ):
            raise ValueError("invalid or unsupported Target control batch")
        for item in items:
            self._validate_push_job_id(item[0])
        if len({item[0] for item in items}) != len(items):
            raise ValueError("duplicate job in Target control batch")
        return items

    def _plan_target_batch(self, message):
        items = self._target_items(message, 3)
        transfer = message["op"] == "plan_transfer"
        shared = dict(message, op="plan" if message["op"] == "plan_batch" else message["op"])
        del shared["items"]
        plans = []
        for key, layer, tables in items:
            if (
                type(layer) is not str
                or layer not in self.memories
                or (not transfer and not self.memories[layer].offload_main)
                or type(tables) is not dict
            ):
                raise ValueError("invalid Target layer or source table")
            plan = dict(shared, job=key, layer=layer, tables=tables)
            if transfer and self.memories[layer].offload_main:
                plan["draft_skipped"] = False
            plans.append(plan)
        if len({item["layer"] for item in plans}) != len(plans):
            raise ValueError("duplicate layer in Target Plan batch")
        if self.request_observer is None:
            return self._plan_targets(plans)
        # Keep the observer's per-job ledger. These intervals overlap by
        # design: every layer is admitted at the same commit boundary.
        spans = [notify(self.request_observer, "begin", name="D.control.plan", context=item) for item in plans]
        replies = None
        try:
            replies = self._plan_targets(plans)
            return replies
        finally:
            for i, token in enumerate(spans):
                notify(
                    self.request_observer,
                    "end",
                    token=token,
                    success=replies is not None,
                    result=replies[i] if replies is not None else None,
                )

    def _plan_targets(self, plans):
        request = self._plan_request(plans[0])
        transfer = plans[0]["op"] == "plan_transfer"
        full = transfer or plans[0]["op"] == "plan_request"
        receipt = frozenset(item["job"] for item in plans) if transfer else None
        if full:
            prepared = self._prepare_request_plans(request, plans)
        else:
            prepared = [self._prepare_seed_plan(request, item) for item in plans]
        # No side effects on the current chunk until all layers (including
        # concurrent retries) have passed validation under one metadata lock.
        with self._completion_lock:
            replies = [self._check_seed_plan(request, item, data) for item, data in zip(plans, prepared)]
            if full and any(reply is None for reply in replies) and not all(reply is None for reply in replies):
                raise ValueError("partial retry of a Target request Plan")
            if transfer and replies[0] is not None and self.jobs[plans[0]["job"]].transfer_jobs != receipt:
                raise ValueError("request transfer changed the job set on retry")
            request["cohort"] = plans[0]["cohort"], plans[0]["ratio"]
            request["batch_external_id"] = plans[0]["request"]
            publications = None
            for i, (item, data) in enumerate(zip(plans, prepared)):
                if replies[i] is None:
                    if transfer:
                        data[0].transfer_jobs = receipt
                        # A full prompt has exactly one owner for each Target directory.
                        # Multi-batch layers need the previous prefix for the next reservation.
                        if self._cpu_publish_batch_layers and data[0].count["cpu"] == 1:
                            if publications is None:
                                publications = deque()
                            data[0].cpu_publications = publications
                    replies[i] = self._install_plan(request, item, item["job"], data[0], data[1])
            if full:
                jobs = tuple(self.jobs[item["job"]] for item in plans)
        if full:
            return self._grant_request(request, jobs, replies, wait=not transfer)
        return tuple(self._grant_plan(item, reply) for item, reply in zip(plans, replies))

    def _grant_request(self, request, jobs, replies, *, wait):
        # One seed fence covers this destination. Resolve it on the control
        # thread outside both locks, avoiding a push_grant RPC per layer.
        # Each WRITE still needs its own live ownership check under push.lock.
        fence = request.get("push_fence")
        if fence is not None and any(job.push is not None for job in jobs):
            if not fence.query():
                if not wait:
                    # The P planner requests one grant for the entire receipt
                    # before handing any work to a bounded WRITE lane.
                    return tuple(replies)
                fence.synchronize()
            request["push_fence"] = None
        return tuple(
            dict(reply, push_granted=self._grant_push(job, reply["job"], wait=False)) if job.push is not None else reply
            for job, reply in zip(jobs, replies)
        )

    def _check_transfer_receipt(self, message, keys, *, cleanup=False):
        # All jobs installed atomically by one Plan share one immutable set.
        # Compare it once, even if a concurrent release moved a subset to
        # terminal_jobs. No address vectors or SDK handles are pinned here.
        expected = None
        identity = message["producer"], message["generation"]
        if len(keys) != len(self.memories):
            raise ValueError("request transfer requires every layer")
        for key in keys:
            job = self.jobs.get(key)
            if job is not None:
                if (
                    identity != (job.producer, job.generation)
                    or job.receive_request.get("batch_external_id") != message["request"]
                ):
                    raise ValueError("invalid request transfer identity")
                receipt = job.transfer_jobs
            else:
                terminal = self.terminal_jobs.get(key)
                if cleanup and terminal is None:
                    continue  # Already reclaimed by an earlier cleanup.
                if (
                    not isinstance(terminal, _TransferTerminal)
                    or terminal[:2] != identity
                    or terminal.request != message["request"]
                ):
                    raise ValueError("stale request transfer identity")
                receipt = terminal.jobs
            if receipt is None or (expected is not None and receipt is not expected):
                raise ValueError("mixed request transfer jobs")
            expected = receipt
        if expected is not None and frozenset(keys) != expected:
            raise ValueError("request transfer job set differs from Plan")

    def _mark_unissued(self, items):
        # The producer may abandon a known Plan only before scheduling any
        # lane. Hold the metadata lock throughout validation and invalidation.
        # A grant or result may already own push.lock and need that same
        # metadata lock. Fail closed without waiting on the other handler.
        guards = []
        jobs = []
        try:
            for key, outcome in items:
                if outcome is not None:
                    raise ValueError("unissued request transfer cannot contain WRITE proofs")
                job = self.jobs.get(key)
                if job is None:
                    terminal = self.terminal_jobs.get(key)
                    if terminal is None or terminal.outcome != "unissued":
                        raise ValueError("cannot abandon a completed request transfer")
                    continue
                if job.unissued:
                    continue  # A retry can race the original per-job retirement.
                if job.finished or job.pull_active or job.completed or job.transfers or job.path_errors:
                    raise RuntimeError("request transfer already issued")
                if job.push is not None:
                    if not job.push.lock.acquire(blocking=False):
                        raise RuntimeError("request transfer WRITE state is busy")
                    guards.append(job.push.lock)
                    if job.push.outcome is not None:
                        raise RuntimeError("request transfer already has a WRITE outcome")
                jobs.append(job)
            if jobs and len(jobs) != len(items):
                raise ValueError("partial unissued request transfer")
            for job in jobs:
                job.unissued = True
                job.error = job.error or "P abandoned an unissued request transfer"
                job.receive_request["failed"] = True
                if job.push is not None:
                    job.push.outcome = "unissued"
        finally:
            for guard in guards:
                guard.release()

    def _validate_target_completion(self, message, items):
        transfer = message["op"] == "complete_transfer"
        pending = None
        if "unissued" in message and (not transfer or type(message["unissued"]) is not bool):
            raise ValueError("invalid unissued request transfer flag")
        producer, generation, request = message["producer"], message["generation"], message["request"]
        # Reject mixed identities before accepting any proof. An unacknowledged
        # Complete can outlive the native request and be retried after release.
        with self._completion_lock:
            if transfer:
                self._check_transfer_receipt(message, tuple(key for key, _ in items))
                if message.get("unissued"):
                    return self._mark_unissued(items)
            for key, outcome in items:
                job = self.jobs.get(key)
                if job is None:
                    terminal = self.terminal_jobs.get(key)
                    if transfer:
                        # The immutable receipt already matched. Retain the
                        # original WRITE state so a late retry cannot change it.
                        if terminal is None or terminal.outcome == "unissued":
                            raise ValueError("stale request transfer identity")
                        if outcome is not None and (
                            type(outcome) is not dict
                            or terminal.outcome is None
                            or outcome.get("state") != terminal.outcome
                        ):
                            raise ValueError("request transfer WRITE proof changed after release")
                        continue
                    if (
                        terminal is None
                        or len(terminal) != 4
                        or terminal[:2] != (producer, generation)
                        or terminal[3] != request
                    ):
                        raise ValueError("stale terminal Target job")
                    continue
                if (
                    (job.producer, job.generation) != (producer, generation)
                    or job.receive_request.get("batch_external_id") != request
                    or (not transfer and (job.transfer_jobs is not None or not self.memories[job.layer].offload_main))
                    or job.diagnostic
                    or job.unissued
                ):
                    raise ValueError("invalid Target completion identity")
                if outcome is None:
                    if job.push is not None and job.push.outcome is None:
                        raise ValueError("missing Target WRITE proof")
                elif (
                    type(outcome) is not dict
                    or job.push is None
                    or outcome.get("state") not in ("done", "failed", "unresolved")
                    or job.push.outcome not in (None, outcome["state"])
                    or (outcome["state"] == "done" and not job.push.granted)
                ):
                    raise ValueError("unexpected Target WRITE proof")
                if transfer:
                    # Ordered Ready batches make the last CPU completion
                    # sufficient. Reject a premature Complete before accepting
                    # any WRITE proof in the set. Failed jobs still drain.
                    cpu = job.count["cpu"]
                    if job.pull_active or (
                        cpu
                        and job.error is None
                        and (outcome is None or outcome["state"] == "done")
                        and ("cpu", cpu - 1) not in job.completed
                    ):
                        raise RuntimeError("request transfer cannot complete before CPU Pull")
                    if job.cpu_publications:
                        pending = job
        return pending

    def _complete_target_batch(self, message):
        items = self._target_items(message, 2)
        pending = self._validate_target_completion(message, items)
        if pending is not None:
            # The entire receipt was checked before accepting a single WRITE proof.
            # Never wait for Runtime while holding the metadata lock or a Pull lane.
            self._flush_cpu_publications(pending)
        if message.get("unissued"):
            self._wake_pull_waiters()
        producer, generation = message["producer"], message["generation"]
        # Each contribution retains its own WRITE proof and Runtime admission.
        # The last contributor still goes through the ordinary publication gate.
        for key, outcome in items:
            item = dict(op="complete", producer=producer, generation=generation, job=key)
            if outcome is not None:
                item["push_result"] = outcome
                self._accept_push_result(item)
            if self.request_observer is None:
                self._job_operation("complete", item)
            else:
                observed_call(
                    self.request_observer, "D.control.complete", self._job_operation, "complete", item, context=item
                )
        return True

    def _log_push(self, event, job, job_id, **fields):
        self.diagnostics.emit(
            event,
            job_id,
            job=job_id,
            request=job.request_id,
            generation=job.generation,
            layer=job.layer,
            member=job.member,
            **fields,
        )

    def _grant_transfer(self, message):
        keys = message["jobs"]
        if not self.request_level_transfer or type(keys) is not tuple or message["job"] not in keys:
            raise ValueError("invalid request WRITE authorization")
        with self._completion_lock:
            self._check_transfer_receipt(message, keys)
            jobs = tuple((key, self.jobs[key]) for key in keys)
            if self.jobs[message["job"]].push is None or any(self._pull_rejection(job) for _, job in jobs):
                return False
        # The first grant covers the seed fence. Never wait for that fence
        # under Runtime or the metadata lock. Recheck every job's ownership.
        return all(self._grant_push(job, key, wait=True) for key, job in jobs if job.push is not None)

    def _grant_push(self, job, job_id, *, wait):
        push = job.push
        with push.lock:
            # Authorization binds this job to its existing destination pages.
            if push.outcome is not None or job.finished:
                return False
            if push.granted:
                return True
            if self._pull_rejection(job) is not None:
                return False
            request = job.receive_request
            if job.diagnostic and wait:
                self._log_push("PUSH_GRANT_WAIT", job, job_id)
            fence = request.get("push_fence")
            if fence is not None:
                if wait:
                    if job.diagnostic:
                        self._log_push("PUSH_GRANT_FENCE_BEGIN", job, job_id)
                    fence.synchronize()
                    if job.diagnostic:
                        self._log_push("PUSH_GRANT_FENCE_END", job, job_id)
                elif not fence.query():
                    return False
                request["push_fence"] = None
            if self._pull_rejection(job) is not None:
                return False
            # Native send queues regulate submission. The receive lifetime
            # protects these pages until the original job reports completion.
            push.granted = True
            if job.diagnostic:
                self._log_push("PUSH_GRANTED", job, job_id)
            return True

    def _accept_push_result(self, message):
        try:
            job = self._push_job(message)
        except KeyError:
            with self._completion_lock:
                terminal = self.terminal_jobs.get(message["job"])
                if terminal is not None and terminal[:2] == (message["producer"], message["generation"]):
                    if isinstance(terminal, _TransferTerminal) and terminal.outcome == "unissued":
                        raise ValueError("unissued request transfer cannot contain WRITE proofs")
                    return True
            raise
        result = message["push_result"]
        state = result["state"]
        if state not in ("done", "failed", "unresolved"):
            raise ValueError("invalid HBM WRITE completion")
        push = job.push
        with push.lock:
            if push.outcome is not None:
                if push.outcome != state:
                    raise ValueError("HBM WRITE completion changed on retry")
                return True
            if state == "done" and not push.granted:
                raise ValueError("HBM WRITE has no D destination authorization")
            error = result.get("error")
            if job.diagnostic:
                self._log_push("PUSH_RESULT_RECEIVED", job, message["job"], state=state, error=error)
            if state == "done" and job.diagnostic and self.diagnostics.verify:
                try:
                    tensor = self.memories[job.layer].tensor
                    batches = job.plan.hbm.batches()
                    expected = result["digests"]
                    if len(expected) != len(batches):
                        raise ValueError("incomplete HBM WRITE verification")
                    for index, (batch, digests) in enumerate(zip(batches, expected)):
                        actual = self.diagnostics.hashes(tensor, batch.destinations, batch.lengths)
                        self.diagnostics.compare(
                            digests,
                            actual,
                            (message["job"], "npu", index),
                            request=job.request_id,
                            generation=job.generation,
                            layer=job.layer,
                            member=job.member,
                            path="npu",
                            batch=index,
                        )
                except Exception as exc:
                    error = str(exc)
            with self._completion_lock:
                if state == "done" and error is None:
                    job.completed.update({("npu", index): True for index in range(job.count["npu"])})
                else:
                    job.error = job.error or error or "HBM WRITE failed"
                    job.receive_request["failed"] = True
                    if state == "unresolved":
                        self.runtime.failure = self.runtime.failure or RuntimeError(job.error)
                push.outcome = state
                self._update_completion_ready(job)
            if job.error is not None:
                self._wake_pull_waiters()
        return True

    def _receive_lock(self, phase):
        if self._decode_access is None:
            return self.runtime.lock
        return self._decode_access.section(phase)

    def _wait_locked(self):
        if self._decode_access is not None and self._decode_access.interval:
            self._decode_access.measure("fence_locked", self.runtime.wait_compute)
        else:
            self.runtime.wait_compute()

    def _ack_target_batch(self, message, *, under_runtime):
        # Only cleanup is batched. A valid complete/status reply for each
        # job precedes this RPC. Never finish, publish or retire a transfer here.
        jobs = message["jobs"]
        transfer = message.get("op") == "ack_transfer"
        limit = len(self.memories) if transfer else MAX_TARGET_ACKS
        if (
            not self.optimize_push_control
            or type(jobs) is not tuple
            or not 1 <= len(jobs) <= limit
            or jobs[-1] != message["job"]
            or any(type(key) is not str or len(key) != 32 for key in jobs)
        ):
            raise ValueError("invalid Target cleanup batch")
        identity = message["producer"], message["generation"]
        with self._completion_lock:
            # Only the Runtime owner can inspect terminal records or race
            # the last contribution's publication. Validate before mutations.
            for key in jobs:
                job = self.jobs.get(key)
                if not under_runtime and (job is None or not job.finished_without_runtime):
                    return False
                if job is None:
                    terminal = self.terminal_jobs.get(key)
                    if terminal is not None and (
                        identity != terminal[:2] or (not transfer and isinstance(terminal, _TransferTerminal))
                    ):
                        raise ValueError("stale source/job identity")
                    continue  # A duplicate may already have been reclaimed.
                if identity != (job.producer, job.generation) or (
                    not transfer and (job.transfer_jobs is not None or not self.memories[job.layer].offload_main)
                ):
                    raise ValueError("invalid Target cleanup identity")
                if not job.finished:
                    raise RuntimeError("layer completion must precede its acknowledgement")
            if transfer:
                self._check_transfer_receipt(message, jobs, cleanup=True)
            for key in jobs:
                job = self.jobs.get(key)
                if job is None:
                    self.terminal_jobs.pop(key, None)
                else:
                    job.acknowledged = True
        return True

    def _job_operation(self, operation, message):
        if operation == "pull" and self._push_targets is not None and message.get("path") != "cpu":
            raise ValueError("HBM WRITE jobs only admit the unchanged CPU Pull")
        admission_deadline = None
        if operation == "pull" and self.decode_priority_pull and message.get("path") == "npu":
            admission_deadline = NpuPullAdmission.deadline(self.timeout)
        batch_ack = operation == "ack_complete" and "jobs" in message
        if batch_ack:
            if self._ack_target_batch(message, under_runtime=False):
                return True
        elif operation in ("complete", "status", "ack_complete"):
            result = self._try_completion_fast_path(operation, message)
            if result is not None:
                return result
        elif self.optimize_cpu_pull and operation == "pull":
            result = self._try_push_cpu_pull(message)
            if result is not None:
                return result
        legacy_pull = operation == "pull" and not self.cross_layer_pull
        # Legacy Pull can retry this lock after a background Put. Keep the
        # reusable outer RLock and time only the individual nested phases.
        phase = "cpu_pull" if operation == "pull" and message.get("path") == "cpu" else operation
        lock = self.runtime.lock if legacy_pull else self._receive_lock(phase)
        if self.request_observer is not None:
            lock = ObservedLock(lock, self.request_observer, message)
        if legacy_pull and (message["path"] == "cpu" or "paired_cpu" in message):
            lock = self.runtime.legacy_cpu_pull(lock)
        with lock:
            if batch_ack:
                return self._ack_target_batch(message, under_runtime=True)
            key = message["job"]
            identity = message["producer"], message["generation"]
            job = self.jobs.get(key)
            if job is None:
                terminal = self.terminal_jobs.get(key)
                if terminal is None:
                    if operation == "ack_complete":
                        return True  # Duplicate cleanup carries no resource ownership.
                    raise KeyError(key)
                if identity != terminal[:2]:
                    raise ValueError("stale source/job identity")
                if operation == "ack_complete":
                    self.terminal_jobs.pop(key)
                    return True
                if operation == "complete":
                    return True
                if operation == "pull":
                    raise RuntimeError("Pull job is terminal")
                return {"done": True, "error": terminal[2], "completed": {}}
            if identity != (job.producer, job.generation):
                raise ValueError("stale source/job identity")
            if operation == "pull":
                with self._completion_lock:
                    if job.finished or job.pull_active:
                        raise RuntimeError("Pull job is terminal or already in progress")
                    if self.cross_layer_pull:
                        if not self.optimize_push_control:
                            job.pull_done = Event()
                        job.pull_active = True
                if not self.cross_layer_pull:
                    # Preserve the original Runtime-wide fence for the entire CPU/NPU Pull pair.
                    return self._run_pull(job, message, self.stream_factory())
            if operation == "complete":
                if job.pull_active:
                    raise RuntimeError("layer cannot complete while a Pull is active")
                if job.diagnostic and self.diagnostics.verify and not job.replicas_checked and job.error is None:
                    self._check_replicas(job, message.get("replicas"), key)
                return self._complete(job)
            if operation == "ack_complete":
                with self._completion_lock:
                    if not job.finished:
                        raise RuntimeError("layer completion must precede its acknowledgement")
                    job.acknowledged = True
                    return True
            if operation == "status":
                # Install the waiter atomically with the active check. Push
                # can now signal completion without re-entering Runtime.
                with self._completion_lock:
                    if not job.pull_active:
                        return self._job_status(job)
                    if job.pull_done is None:
                        job.pull_done = Event()
                    pull_done = job.pull_done
        if operation == "status":
            # A status RPC can race the original Pull after a lost reply. Wait
            # only for this job, keeping the other receive lanes available.
            if not pull_done.wait(self.timeout):
                raise TimeoutError("original Pull still running")
            with self._receive_lock("status"), self._completion_lock:
                return self._job_status(job)
        return self._pull_in_lane(job, message, admission_deadline=admission_deadline)

    def _try_push_cpu_pull(self, message):
        # Only CPU Ready is accepted for HBM WRITE. Claims and completion
        # share Plan's metadata lock. Diagnostic and terminal jobs retain
        # Runtime serialization with replica checks and cleanup.
        with self._completion_lock:
            job = self.jobs.get(message["job"])
            if job is None or job.diagnostic:
                return None
            if (message["producer"], message["generation"]) != (job.producer, job.generation):
                raise ValueError("stale source/job identity")
            if job.finished or job.pull_active:
                raise RuntimeError("Pull job is terminal or already in progress")
            if "paired_cpu" in message:
                raise ValueError("HBM WRITE does not admit paired Pull")
            self._validate_pull(job, message, locked=True)
            key = ("cpu", message["batch"])
            if key in job.completed:
                # A duplicate must not reopen an already drained batch.
                return {"error": str(job.path_errors[key])} if key in job.path_errors else True
            job.pull_active = True
        return self._pull_in_lane(job, message, validated=True)

    def _observe_lane(self, lane, message):
        if self.request_observer is None or message["path"] != "cpu":
            return lane
        return ObservedLock(lane, self.request_observer, message, name="D.cpu_lane_wait", hold_name="D.cpu_lane_hold")

    def _pull_in_lane(self, job, message, *, admission_deadline=None, validated=False):
        lane, stream = self._lanes[job.layer]
        if self._cpu_pull_decode_budget_mib:
            admission_deadline = CpuPullAdmission.deadline(self.timeout)
        if validated and self._cpu_prepare_windows is not None and job.transfer_jobs is not None:
            # The fast path already pinned this job with pull_active. Acquire
            # its SDK lane after reservation, retaining it through recovery.
            with ExitStack() as held:
                return self._run_pull(
                    job, message, stream, validated=True, delayed_lane=held, admission_deadline=admission_deadline
                )
        with self._observe_lane(lane, message):
            return self._run_pull(job, message, stream, admission_deadline=admission_deadline, validated=validated)

    def _run_pull(self, job, message, stream, *, admission_deadline=None, validated=False, delayed_lane=None):
        try:
            if "paired_cpu" in message:
                return self._pull_pair(job, message, stream, admission_deadline=admission_deadline)
            if not validated:
                self._validate_pull(job, message)
            return self._pull(job, message, stream, admission_deadline=admission_deadline, delayed_lane=delayed_lane)
        finally:
            done_lock = nullcontext() if validated else self._receive_lock("pull_done")
            with done_lock, self._completion_lock:
                done, job.pull_done = job.pull_done, None
                job.pull_active = False
                self._update_completion_ready(job)
                if done is not None:
                    done.set()

    def _update_completion_ready(self, job):
        if (
            (not job.final or self.final_contribution_fast_path)
            and not job.pull_active
            and not job.diagnostic
            and job.error is None
            and not job.receive_request["failed"]
            and self.runtime.failure is None
            and len(job.completed) == sum(job.count.values())
        ):
            job.fast_completion_ready = True

    @staticmethod
    def _job_status(job):
        return {
            "done": job.finished,
            "error": str(job.error) if job.error else None,
            "completed": dict(job.completed),
            "path_errors": {key: str(error) for key, error in job.path_errors.items()},
        }

    def _try_completion_fast_path(self, operation, message):
        with self._completion_lock:
            job = self.jobs.get(message["job"])
            if job is None or job.pull_active or not job.fast_completion_ready:
                return None
            if (message["producer"], message["generation"]) != (job.producer, job.generation):
                raise ValueError("stale source/job identity")
            request = job.receive_request
            if (
                self.closed
                or self.runtime.failure is not None
                or job.producer in self.detached_producers
                or request["cancel_votes"]
                or request["failed"]
                or request["published"]
            ):
                return None
            if job.final and not job.finished_without_runtime:
                # The last contribution must publish under Runtime. Its
                # finished bit can be set before publication finishes, so
                # status and retries must also take the original lock.
                if operation != "complete" or job.finished:
                    return None
                if len(request["final"]) + 1 >= len(self.memories) * job.ratio:
                    return None
            if operation == "status":
                return self._job_status(job)
            if operation == "ack_complete":
                if not job.finished:
                    raise RuntimeError("layer completion must precede its acknowledgement")
                job.acknowledged = True
                return True
            if job.finished:
                return True
            self._mark_job_finished(job, request)
            job.finished_without_runtime = True
            if self.optimize_push_retire and job.final and not job.transfers:
                # A finished Plan cannot be retried. Retire only host metadata
                # here, keeping status, WRITE outcome and ACK identity intact.
                self._retire_job_transfers(job)
        if self.request_observer is not None:
            name = "D_FINAL_CONTRIBUTION_COMPLETE_FAST" if job.final else "D_NONFINAL_COMPLETE_FAST"
            notify(self.request_observer, "point", name=name, context=message)
        return True

    def _request_job_ids(self, request):
        # Once cancelled or fully contributed, this request cannot admit new
        # jobs. Other requests may still install jobs without taking Runtime.
        if self.optimize_push_receive:
            return chain.from_iterable(request["jobs_by_owner"].values())
        return [key for key, job in self.jobs.items() if job.request_id == request["id"]]

    def _forget_request_jobs(self, request):
        for key in self._request_job_ids(request):
            with self._completion_lock:
                job = self.jobs.pop(key)
                if job.finished and not job.acknowledged:
                    # No tensors or SDK handles: recover a lost complete reply
                    # even when native Decode teardown already won the race.
                    terminal = job.producer, job.generation, str(job.error) if job.error else None
                    # Preserve the scalar record for legacy jobs. Batch retries
                    # must also match the original external request identity.
                    if job.transfer_jobs is not None:
                        outcome = job.push.outcome if job.push is not None else None
                        if job.unissued:
                            outcome = "unissued"
                        terminal = _TransferTerminal(
                            *terminal, request["batch_external_id"], job.transfer_jobs, outcome
                        )
                    elif "batch_external_id" in request and self.memories[job.layer].offload_main:
                        terminal += (request["batch_external_id"],)
                    self.terminal_jobs[key] = terminal
            # A cancelled non-final chunk may have no successor. Drop its SDK
            # references while Runtime is still held, outside the metadata lock.
            if job.transfers:
                self._retire_job_transfers(job)

    def _plan_request(self, message):
        if self.request_observer is None:
            request = self._request(message["request"], message["generation"])
        else:
            request = observed_call(
                self.request_observer,
                "D.seed_wait",
                self._request,
                message["request"],
                message["generation"],
                context=message,
            )
        member, ratio = message["member"], message["ratio"]
        if type(member) is not int or type(ratio) is not int or not 0 <= member < ratio:
            raise ValueError("invalid Pull contributor")
        tokens, first, final = message["tokens"], message["first"], message["final"]
        if type(tokens) is not int or type(first) is not int or first < 0 or type(final) is not bool:
            raise ValueError("invalid Pull progress")
        if (
            not 0 <= tokens <= request["seed"].tokens
            or first > tokens // BLOCK_SIZE
            or (final and tokens != request["seed"].tokens)
        ):
            raise ValueError("P/D disagree about prompt length")
        if "resident_pages" in request and self.request_level_transfer and message["op"] != "plan_transfer":
            raise ValueError("resident HBM WRITE requires one full request Plan")
        return request

    @staticmethod
    def _validate_push_job_id(job_id):
        if type(job_id) is not str or len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
            raise ValueError("invalid HBM WRITE plan identity")

    def _plan(self, message):
        request = self._plan_request(message)
        if self._push_targets is not None:
            job_id = message.get("job")
            self._validate_push_job_id(job_id)
        else:
            job_id = uuid4().hex

        # The diagnostic address audit reads tensor views under Runtime.
        diagnostic = self.diagnostics is not None and self.diagnostics.active(request["id"])
        if self.optimize_push_receive and not diagnostic:
            return self._plan_from_seed(request, message)
        member, ratio = message["member"], message["ratio"]
        tokens, first, final = message["tokens"], message["first"], message["final"]
        with self._plan_lock(message):
            retry = self._check_plan(request, message)
            if retry is not None:
                return retry
            producer, layer = message["producer"], message["layer"]
            source = self.sources[producer, layer].layout
            request["cohort"] = message["cohort"], ratio
            memory = self.memories[layer]
            slot = self.pool.policy.receive_slots[request["id"]] if memory.offload_main else None
            if memory.offload_main and request["seed"].tokens % BLOCK_SIZE:
                native_block = request["seed"].blocks[memory.groups["main"]][request["seed"].tokens // BLOCK_SIZE]
                slot = self.pool.policy.receive_slot_for(request["id"], layer, native_block)
            job, tables, hbm_batches = self._build_plan(request, message, source, slot)
            if self.optimize_push_receive:
                with self._completion_lock:
                    previous_id, _ = self._push_predecessor(request, message)
                predecessor = self.jobs[previous_id] if previous_id else None
            else:
                owner = (layer, member)
                previous = [
                    job
                    for job in self.jobs.values()
                    if job.request_id == request["id"] and (job.layer, job.member) == owner
                ]
                expected_first = max((job.tokens // BLOCK_SIZE for job in previous), default=0)
                with self._completion_lock:
                    if (
                        first != expected_first
                        or any(not job.finished for job in previous)
                        or owner in request["final"]
                    ):
                        raise ValueError("duplicate, missing or out-of-order layer chunk")
                if previous and any(job.producer != producer for job in previous):
                    raise ValueError("P contributor identity changed mid-request")
                predecessor = previous[-1] if previous else None
            if predecessor is not None and predecessor.fast_completion_ready:
                # The fast path has confirmed completion without touching SDK
                # handles. Retire them under Runtime before starting the next
                # chunk. Request release and detach cover the other exits.
                self._retire_job_transfers(predecessor)
            job.diagnostic = diagnostic
            with self._completion_lock:
                result = self._install_plan(request, message, job_id, job, hbm_batches)
            if diagnostic:
                skipped = message.get("draft_skipped", False)
                plan, count = job.plan, job.count
                result["trace"] = True
                self.diagnostics.emit(
                    "PULL_PLAN",
                    job_id,
                    request=request["id"],
                    generation=message["generation"],
                    layer=layer,
                    member=member,
                    ratio=ratio,
                    first=first,
                    tokens=tokens,
                    final=final,
                    draft_skipped=skipped,
                    count=count,
                    source_tables={k: dict(count=len(v), first=list(v[:4])) for k, v in message["tables"].items()},
                    destination_tables={k: dict(count=len(v), first=list(v[:4])) for k, v in tables.items()},
                )
                if self.diagnostics.verify and plan is not None and not request["failed"]:
                    expected_destinations = self.diagnostics.spans(memory, tables, tokens, first, final, member, ratio)[
                        "npu"
                    ]
                    destinations = tuple((b.destinations, b.lengths) for b in hbm_batches)
                    self.diagnostics.address_check(
                        expected_destinations,
                        destinations,
                        job_id,
                        request=request["id"],
                        generation=message["generation"],
                        layer=layer,
                        path="D_HBM_destination",
                    )
                    result["verify"] = {
                        "npu": tuple((b.sources, b.lengths) for b in hbm_batches),
                        "cpu": tuple(
                            (
                                plan.main_sources[i : i + MAX_SEGMENTS],
                                (BLOCK_SIZE * 656,) * len(plan.full_blocks[i : i + MAX_SEGMENTS]),
                            )
                            for i in range(0, len(plan.full_blocks), MAX_SEGMENTS)
                        ),
                    }
            return result

    def _plan_lock(self, message):
        lock = self._receive_lock("plan")
        if self.request_observer is not None:
            lock = ObservedLock(lock, self.request_observer, message)
        return lock

    @staticmethod
    def _plan_inputs(message):
        return (
            message["cohort"],
            message["tables"],
            message.get("draft_skipped", False),
            message.get("op") if message.get("op") in ("plan_request", "plan_transfer") else None,
            message.get(SOURCE_PUSH_V1, False),
        )

    def _check_plan(self, request, message):
        """Validate under Runtime or the completion lock. Only an identical live retry can reuse a reply."""
        if (
            self.requests.get(message["request"]) is not request
            or request["seed"].generation != message["generation"]
            or request["cancelled"]
            or request["published"]
            or request["failure_reported"]
        ):
            raise ValueError("request no longer accepts Pull plans")
        producer, layer = message["producer"], message["layer"]
        if self._closing or self.closed:
            raise RuntimeError("PD receiver is closing")
        if producer in self.detached_producers:
            raise RuntimeError("source producer has been detached")
        if self._push_targets is not None:
            if (prior := self.jobs.get(message["job"])) is not None:
                plan_inputs = self._plan_inputs(message)
                prior_identity = (
                    prior.producer,
                    prior.request_id,
                    prior.generation,
                    prior.layer,
                    prior.first,
                    prior.tokens,
                    prior.final,
                    prior.member,
                    prior.ratio,
                )
                identity = (
                    producer,
                    request["id"],
                    message["generation"],
                    layer,
                    message["first"],
                    message["tokens"],
                    message["final"],
                    message["member"],
                    message["ratio"],
                )
                if (
                    prior.receive_request is not request
                    or prior.plan_reply is None
                    or prior.finished
                    or prior.unissued
                    or prior_identity != identity
                    or prior.plan_inputs != plan_inputs
                ):
                    raise ValueError("HBM WRITE plan retry changed identity or selected a retired job")
                return prior.plan_reply
        if message["member"] in request["cancel_votes"]:
            raise ValueError("source participant already cancelled this generation")
        cohort = (message["cohort"], message["ratio"])
        if request["cohort"] not in (None, cohort):
            raise ValueError("request routed to multiple P contributor groups")
        return None

    def _build_plan(self, request, message, source, slot):
        layer = message["layer"]
        memory = self.memories[layer]
        member, ratio = message["member"], message["ratio"]
        tokens, first, final = message["tokens"], message["first"], message["final"]
        replay_tail = memory.offload_main and "replay_layers" in request and tokens == request["seed"].tokens
        if replay_tail and slot != request["tail_slot"]:
            raise RuntimeError("replay tail receive slot changed before HBM WRITE")
        skipped = message.get("draft_skipped", False)
        if type(skipped) is not bool:
            raise ValueError("draft skip must be an explicit boolean")
        if skipped and (
            memory.offload_main
            or self.draft_limit is None
            or request["seed"].tokens + self.num_spec_tokens <= self.draft_limit
        ):
            raise ValueError("draft skip would leave KV required by native Decode uninitialized")
        if message.get(SOURCE_PUSH_V1) and not skipped:
            plan, grants = plan_receive_pages(request, message, source, memory, slot, replay_tail)
            return self._new_plan_job(request, message, plan, grants), None, grants
        tables = memory.tables(request["seed"].blocks, tail_slot=slot, tokens=tokens)
        # A skipped MTP frame carries progress, never dummy-forward bytes.
        # At this prompt length the same native limit also skips every
        # later D draft, so no MTP source or destination is required.
        plan = (
            None
            if skipped
            else plan_layer(
                source,
                self._push_layouts[layer] if self._push_layouts is not None else memory.describe(layer),
                message["tables"],
                tables,
                tokens,
                first_block=first,
                final=final,
                member=member,
                ratio=ratio,
                offload_main=memory.offload_main,
                resident_main=memory.offload_main and "resident_pages" in request,
                replay_tail=replay_tail,
                bulk_offsets=message.get("op") in ("plan_request", "plan_transfer"),
            )
        )
        if skipped:
            hbm_batches = ()
        elif self.optimize_push_control and 0 < len(plan.hbm.sources) <= MAX_SEGMENTS:
            # The complete immutable segment list already passed validation.
            hbm_batches = (plan.hbm,)
        else:
            hbm_batches = plan.hbm.batches()
        return self._new_plan_job(request, message, plan, hbm_batches), tables, hbm_batches

    @staticmethod
    def _new_plan_job(request, message, plan, hbm_batches):
        count = (
            {"cpu": 0, "npu": 0}
            if plan is None
            else {"cpu": (len(plan.full_blocks) + MAX_SEGMENTS - 1) // MAX_SEGMENTS, "npu": len(hbm_batches)}
        )
        return PullJob(
            request["id"],
            message["generation"],
            message["producer"],
            message["layer"],
            message["first"],
            message["tokens"],
            message["final"],
            message["member"],
            message["ratio"],
            plan,
            count,
            receive_request=request,
        )

    def _install_plan(self, request, message, job_id, job, hbm_batches):
        # Publish the identity, reply and owner cursor together. No other
        # handler may see a Push job without its corresponding WRITE state.
        count = job.count
        if request["failed"]:
            # Continue draining participant notifications without issuing
            # new DMA for a receive that will enter native error handling.
            count.update(cpu=0, npu=0)
            job.error = "an earlier request contribution failed"
        result = {"job": job_id, "count": count, "parallel_pull_v1": True}
        if self._push_targets is not None:
            if self.optimize_push_receive and (job_id in self.jobs or job_id in self.terminal_jobs):
                raise ValueError("HBM WRITE plan identity already in use")
            job.plan_reply = result
            job.plan_inputs = self._plan_inputs(message)
            if message.get(SOURCE_PUSH_V1):
                result[SOURCE_PUSH_V1] = hbm_batches if count["npu"] else ()
            if (
                "resident_pages" in request
                and job.member == 0
                and job.layer in self._resident.groups
                and not request["failed"]
            ):
                # The leader's existing grant and proof cover all lanes in
                # this physical group, even if it has no indexer of its own.
                stop = job.tokens // BLOCK_SIZE + int(job.final and job.tokens % BLOCK_SIZE != 0)
                if stop > job.first:
                    count["npu"] += 1
                    result["resident_pages"] = request["resident_prompt"][job.first : stop]
            if count["npu"]:
                job.push = PushReceive()
                if SOURCE_PUSH_V1 not in result:
                    result["push"] = tuple((b.sources, b.destinations, b.lengths) for b in hbm_batches)
        self.jobs[job_id] = job
        if self.optimize_push_receive:
            request["jobs_by_owner"].setdefault((job.layer, job.member), []).append(job_id)
        if self.optimize_push_control and not count["cpu"] and not count["npu"]:
            # Empty contributions still require Complete and the publication gate.
            self._update_completion_ready(job)
        return result

    def _push_predecessor(self, request, message):
        # Called under the completion lock. The last committed job determines
        # the next full-page boundary, even across chunks with no new page.
        owner = message["layer"], message["member"]
        history = request["jobs_by_owner"].get(owner)
        previous = self.jobs[history[-1]] if history else None
        expected_first = previous.tokens // BLOCK_SIZE if previous else 0
        if message["first"] != expected_first or owner in request["final"] or (previous and not previous.finished):
            raise ValueError("duplicate, missing or out-of-order layer chunk")
        if previous is None:
            return None, False
        if previous.producer != message["producer"]:
            raise ValueError("P contributor identity changed mid-request")
        # Never pin the previous SDK handles in an unlocked planner.
        return history[-1], bool(previous.transfers)

    def _plan_from_seed(self, request, message):
        """Prepare immutable offsets without entering the Decode admission queue."""
        data = self._prepare_seed_plan(request, message)
        with self._completion_lock:
            retry = self._check_seed_plan(request, message, data)
            if retry is not None:
                return retry
            request["cohort"] = message["cohort"], message["ratio"]
            return self._install_plan(request, message, message["job"], data[0], data[1])

    def _prepare_request_plans(self, request, plans):
        # A full prompt starts at block zero and can have no predecessor.
        # Snapshot immutable registrations once. _check_seed_plan rechecks
        # every job, source and empty cursor at the atomic commit boundary.
        first = plans[0]
        producer = first["producer"]
        with self._completion_lock:
            if self._check_plan(request, first) is not None:
                # Only a retry of the entire live set can pass commit.
                return [None] * len(plans)
            sources = [self.sources[producer, item["layer"]] for item in plans]

        # No Runtime lock, tensor access or SDK calls. The cache is scoped
        # to this seed, tail slot and TP contributor for this RPC only.
        templates = {}
        prepared = []
        for message, source in zip(plans, sources):
            layer = message["layer"]
            output = self._push_layouts[layer]
            if source.layout.name != layer or output.name != layer:
                raise ValueError("request Plan layer identity mismatch")
            # P freezes each block table once and pickle preserves aliases.
            # All tables stay alive through commit. Identity avoids hashing
            # thousands of block IDs per layer, and distinct tables miss.
            key = (
                source.layout.relative_layout(),
                output.relative_layout(),
                self.memories[layer].offload_main,
                tuple(self.memories[layer].groups.items()),
                tuple((name, id(table)) for name, table in message["tables"].items()),
            )
            if key in templates:
                plan, batches = templates[key]
                job = self._new_plan_job(request, message, plan, batches)
            else:
                slot = request["tail_slot"] if self.memories[layer].offload_main else None
                job, _, batches = self._build_plan(request, message, source.layout, slot)
                templates[key] = job.plan, batches
            prepared.append((job, batches, source, None, False))
        if first["op"] == "plan_transfer":
            if self._cpu_pull_batch_layers > 1:
                self._group_cpu_pulls(prepared)
            if self._cpu_reserve_batch_layers > 1:
                self._group_cpu_reservations(plans, prepared)
        return prepared

    @staticmethod
    def _group_cpu_pulls(prepared):
        # A Ready covers exactly one source MR. The full request Plan already
        # fences all Target layers together. Keep the per-layer NPU grants and
        # proofs intact, but issue only one CPU RPC per group of complete pages.
        owners = {}
        for job, _, source, _, _ in prepared:
            if not job.count["cpu"]:
                continue
            job.cpu_mr_offset = source.cpu_mr_offset
            if job.count["cpu"] != 1:
                continue  # Multi-batch layers still advance their own DDR cursor.
            identity = source.group, source.cpu_mr_id
            owner, used = owners.get(identity, (None, 0))
            pages = len(job.plan.full_blocks)
            if owner is None or used + pages > MAX_SEGMENTS:
                owners[identity] = job, pages
            else:
                owner.cpu_followers += (job,)
                job.count["cpu"] = 0
                owners[identity] = owner, used + pages

    def _group_cpu_reservations(self, plans, prepared):
        # Measure the reservation window in logical layers. A single SDK
        # transaction is indivisible even when the window is smaller.
        members = []
        used = 0
        for item, data in zip(plans, prepared):
            job = data[0]
            if job.count["cpu"] != 1:
                continue
            size = 1 + len(job.cpu_followers)
            if members and used + size > self._cpu_reserve_batch_layers:
                self._set_cpu_reserve_batch(members)
                members = []
                used = 0
            members.append((item["job"], job))
            used += size
        if members:
            self._set_cpu_reserve_batch(members)

    @staticmethod
    def _set_cpu_reserve_batch(members):
        group = _CpuReserveBatch(tuple(key for key, _ in members))
        for _, owner in members:
            owner.cpu_reserve_batch = group

    def _prepare_seed_plan(self, request, message):
        producer, layer = message["producer"], message["layer"]
        with self._completion_lock:
            if self._check_plan(request, message) is not None:
                return None
            source = self.sources[producer, layer]
            previous_id, retire_handles = self._push_predecessor(request, message)

        # Planning reads only frozen registration/seed data. In particular it
        # cannot touch a slot or a tensor even if cancellation recycles the page.
        slot = request["tail_slot"] if self.memories[layer].offload_main else None
        job, _, batches = self._build_plan(request, message, source.layout, slot)
        if retire_handles:
            # A fast Complete may have left CPU Pull handles behind. Never
            # destroy them under the metadata lock or invert the lock order.
            with self._plan_lock(message):
                previous = self.jobs.get(previous_id)
                if previous is not None and previous.receive_request is request and previous.transfers:
                    self._retire_job_transfers(previous)
        return job, batches, source, previous_id, retire_handles

    def _check_seed_plan(self, request, message, data):
        # Under the completion lock: a competing retry, cancel, detach or
        # request reuse can win while descriptors are being built.
        retry = self._check_plan(request, message)
        if retry is not None:
            return retry
        if data is None or message["job"] in self.terminal_jobs:
            raise ValueError("HBM WRITE plan identity already in use")
        job, _, source, previous_id, retire_handles = data
        history = request["jobs_by_owner"].get((job.layer, job.member))
        if (
            self.sources.get((job.producer, job.layer)) is not source
            or (history[-1] if history else None) != previous_id
        ):
            raise ValueError("Push plan source or layer progress changed")
        if previous_id is not None and not retire_handles:
            # Only host metadata remains after CPU publication or a pure WRITE.
            previous = self.jobs[previous_id]
            if previous.finished_without_runtime:
                self._retire_job_transfers(previous)
        return None

    def _validate_pull(self, job, message, *, locked=False):
        path, batch = message["path"], message["batch"]
        ready = message["ready"]
        with nullcontext() if locked else self._receive_lock("validate"):
            if job.finished or job.unissued:
                raise RuntimeError("Pull job is terminal")
            if path not in job.count or not 0 <= batch < job.count[path]:
                raise ValueError("unexpected Pull batch")
            metadata = self.sources[job.producer, job.layer]
            identity = metadata.check_ready(path, ready)
            source_key = job.producer, metadata.group, path
            if self.source_identities.setdefault(source_key, identity) != identity:
                raise ValueError("Ready source identity changed within a registered group")
            key = (path, batch)
            if key in job.completed:
                if job.completed[key] != ready.sequence:
                    raise ValueError("another Ready reused a completed batch")
                return
            if batch and (path, batch - 1) not in job.completed:
                raise ValueError("Pull batches must remain ordered")

    def _pull_pair(self, job, message, stream, *, admission_deadline):
        """Submit CPU DMA, overlap it with NPU READ and confirm both paths."""
        cpu = message["paired_cpu"]
        if (
            message["path"] != "npu"
            or cpu.get("path") != "cpu"
            or any(cpu.get(key) != message.get(key) for key in ("job", "generation", "batch"))
        ):
            raise ValueError("paired Pull requires the same job/generation/batch and distinct paths")
        self._validate_pull(job, message)
        self._validate_pull(job, cpu)
        # Do not resume/reissue part of an uncertain pair through a new Pull.
        if any((path, message["batch"]) in job.completed for path in ("cpu", "npu")):
            raise RuntimeError("paired Pull already attempted; query original completion instead")
        submitted = None
        paths, failure = {}, None
        cpu_token = None
        if self.request_observer is not None:
            cpu_token = notify(self.request_observer, "begin", name="D.control.pull", context=cpu)
        try:
            submitted = self._pull(job, cpu, stream, submit_only=True)
        except Exception as exc:
            failure = exc

        order = ("npu", "cpu")
        npu_admitted = False
        if admission_deadline is not None and isinstance(submitted, CpuPullTransfer):
            npu_admitted = self._pull_rejection(job) is None and self.runtime.npu_pull_admission.try_acquire(
                admission_deadline
            )
            if not npu_admitted:
                # Resolve the original Put before an NPU credit can block this handler.
                order = ("cpu", "npu")
        for path in order:
            try:
                if path == "cpu":
                    if isinstance(submitted, CpuPullTransfer):
                        paths["cpu"] = self._pull(job, cpu, stream, transfer=submitted)
                    elif submitted is not None:
                        paths["cpu"] = submitted
                elif self.request_observer is None:
                    paths["npu"] = self._pull(
                        job, message, stream, admission_deadline=admission_deadline, npu_admitted=npu_admitted
                    )
                else:
                    paths["npu"] = observed_call(
                        self.request_observer,
                        "D.control.pull",
                        self._pull,
                        job,
                        message,
                        stream,
                        context=message,
                        admission_deadline=admission_deadline,
                        npu_admitted=npu_admitted,
                    )
            except Exception as exc:
                failure = failure or exc
            if path == "cpu" and self.request_observer is not None:
                result = paths.get("cpu")
                notify(self.request_observer, "end", token=cpu_token, success=result is True, result=result)
        if failure is not None:
            raise failure
        return {"paths": paths}

    def _pull_rejection(self, job):
        # Admission reads this state without holding Runtime. It is rechecked
        # under Runtime after a credit is granted and before the device fence.
        request = job.receive_request
        rejected = job.error or self.runtime.failure
        if request["failed"] or request["cancelled"] or self.closed or self._closing:
            return rejected or "another request contribution failed or was cancelled"
        return rejected

    def _wake_pull_waiters(self):
        admission = self.runtime.npu_pull_admission
        if admission is not None:
            admission.wake_waiters()

    def _wait_for_pull_credit(self, admission, deadline, job, message, cost=1):
        rejection = partial(self._pull_rejection, job)
        if self.request_observer is None:
            admission.acquire(deadline, rejection, cost)
        else:
            observed_call(
                self.request_observer,
                f"D.{message['path']}_pull_admission_wait",
                admission.acquire,
                deadline,
                rejection,
                cost,
                context=message,
            )

    def _wait_for_compute(self, sync, job, path, batch):
        if self.request_observer is None:
            sync()
        else:
            observed_call(
                self.request_observer,
                "D.compute_dependency_wait",
                sync,
                context=dict(job_context(job), path=path, batch=batch),
            )

    def _check_cpu_owner(self, job, message):
        # pull_active pins the job even before it acquires the SDK lane.
        # Recheck ownership after each wait before using unpublished slots.
        rejected = self._pull_rejection(job)
        if rejected is not None:
            raise RuntimeError(str(rejected))
        request = job.receive_request
        if (
            self.jobs.get(message["job"]) is not job
            or not job.pull_active
            or job.finished
            or job.generation != message["generation"]
            or request["seed"].generation != job.generation
            or request["published"]
            or request["failure_reported"]
            or job.request_id not in self.writer.receiving
        ):
            raise RuntimeError("CPU Pull lost its receive ownership during preparation")

    def _reserve_priority_cpu_pull(self, job, message, *, outside):
        access = self._decode_access
        batch = message["batch"]

        def reserve():
            self._check_cpu_owner(job, message)
            # Reuse this Decode admission. No per-layer Runtime reacquisition
            # after Commit, and no wait for a future layer to fill a batch.
            if job.cpu_publications and len(job.cpu_publications) >= self._cpu_publish_batch_layers:
                self._publish_cpu_batch(job)
            if job.cpu_reserve_batch is not None:
                group = job.cpu_reserve_batch
                access.measure("cpu_reserve_batch", self._reserve_cpu_batch, group, job)
                return group.claim(message["job"], job)
            return self._reserve_cpu_slots(job, batch)

        def wait(sync):
            self._wait_for_compute(sync, job, "cpu", batch)

        with access.cpu_prepare(
            reserve, wait, pin_on_reserve=self.optimize_cpu_pull, allow_elision=self._elide_cpu_fence
        ) as reservation:
            self._check_cpu_owner(job, message)
            if not outside:
                self._prepare_cpu_pull(job, batch, reservation)
            return reservation

    def _reserve_cpu_batch(self, group, owner):
        # The active owner pins this entire receipt until Complete. Validate
        # every member under Runtime before exposing any slots to the lanes.
        group.pending = {}
        try:
            for key in group.jobs:
                sibling = self.jobs[key]
                if (
                    sibling.transfer_jobs is not owner.transfer_jobs
                    or sibling.cpu_reserve_batch is not group
                    or sibling.finished
                    or sibling.unissued
                ):
                    raise RuntimeError("CPU Pull reservation lost its request transfer")
                reservation = self._allocate_cpu_slots(sibling, 0)
                group.pending[key] = reservation
                if not reservation.fence_safe:
                    raise RuntimeError("batched CPU Pull requires exclusive unpublished Target slots")
        except BaseException:
            group.recycle_unused(self._exclusive_pool)
            raise

    def _reserve_in_window(self, job, message):
        group = job.cpu_reserve_batch
        if group is None:
            return self._reserve_priority_cpu_pull(job, message, outside=True)
        # Different lanes may arrive in any order. Only the first needs
        # reservation admission. Never hold the batch lock waiting for a lane.
        with group.lock:
            if group.pending is None:
                return self._reserve_priority_cpu_pull(job, message, outside=True)
            if job.cpu_publications and len(job.cpu_publications) >= self._cpu_publish_batch_layers:
                # Preserve the independent publish threshold on a reservation hit.
                with self._receive_lock("cpu_publish"):
                    self._check_cpu_owner(job, message)
                    if len(job.cpu_publications) >= self._cpu_publish_batch_layers:
                        self._publish_cpu_batch(job)
            return group.claim(message["job"], job)

    def _priority_cpu_pull(self, job, message, delayed_lane):
        batch = message["batch"]
        outside = self.optimize_cpu_pull_prepare and not job.diagnostic
        if delayed_lane is None:
            reservation = self._reserve_priority_cpu_pull(job, message, outside=outside)
        else:
            lane, _ = self._lanes[job.layer]
            window = self._cpu_prepare_windows[lane]
            if self.request_observer is not None:
                window = ObservedLock(window, self.request_observer, message, name="D.cpu_prepare_queue_wait")
            with window:
                try:
                    reservation = self._reserve_in_window(job, message)
                finally:
                    # No Runtime, metadata lock or event turn while waiting.
                    # Even a failed reservation must cancel Ready in its lane.
                    delayed_lane.enter_context(self._observe_lane(lane, message))
            with self._completion_lock:
                self._check_cpu_owner(job, message)
        if outside:
            # Release both Decode admission and the event turn before waiting
            # on the SDK. The lane still owns the fenced, unpublished slots.
            self._prepare_cpu_pull(job, batch, reservation, outside=True)
        # No shared directory changes during descriptor construction. The
        # layer lane protects the original Put until publication or recovery.
        transfer = self._build_cpu_pull(job, batch, message["ready"], reservation)
        if outside:
            # Cancellation or a sibling failure may have won during Prepare.
            # Keep the original transfer on the job for Abort before recycling.
            with self._completion_lock:
                self._check_cpu_owner(job, message)
        return transfer

    def _pull(
        self,
        job,
        message,
        stream,
        *,
        submit_only=False,
        transfer=None,
        admission_deadline=None,
        npu_admitted=False,
        delayed_lane=None,
    ):
        path, batch, ready = message["path"], message["batch"], message["ready"]
        key = path, batch
        if key in job.completed:
            return {"error": str(job.path_errors[key])} if key in job.path_errors else True
        transfers_before = len(job.transfers)
        admission = self.runtime.npu_pull_admission if admission_deadline is not None else None
        admitted_bytes = 0
        try:
            if admission is not None and path == "npu" and not npu_admitted:
                self._wait_for_pull_credit(admission, admission_deadline, job, message)
                npu_admitted = True
            if transfer is None:
                # The scheduler owns these destination blocks until the
                # receive publishes. Fence earlier Decode work at admission.
                access = self._decode_access
                if path == "cpu" and access is not None and access.priority is not None:
                    transfer = self._priority_cpu_pull(job, message, delayed_lane)
                else:
                    with self._receive_lock("cpu_prepare" if path == "cpu" else "pull_prepare"):
                        rejected = self._pull_rejection(job)
                        if rejected is not None:
                            raise RuntimeError(str(rejected))
                        self._wait_for_compute(self._wait_locked, job, path, batch)
                        if path == "cpu":
                            reservation = self._reserve_cpu_slots(job, batch)
                            self._prepare_cpu_pull(job, batch, reservation)
                            transfer = self._build_cpu_pull(job, batch, ready, reservation)
                if path == "cpu":
                    if admission is not None:
                        # The lane pins the prepared Put. No Runtime, metadata
                        # or reservation lock spans this FIFO wait. Each
                        # segment is one checked, complete C8 main page,
                        # including followers and the last split batch.
                        lengths = transfer.segments.lengths
                        cost = len(lengths) * lengths[0]
                        self._wait_for_pull_credit(admission, admission_deadline, job, message, cost)
                        admitted_bytes = cost
                        with self._completion_lock:
                            self._check_cpu_owner(job, message)
                    try:
                        transfer.submit()
                    except Exception:
                        if not transfer.put.submitted or transfer.put.state.name == "FAILED":
                            raise
                    if submit_only:
                        return transfer
                else:
                    if admission is not None and time.monotonic() >= admission_deadline:
                        raise TimeoutError("D NPU Pull submission budget expired before READ launch")
                    transfer = self.raw_transfer(
                        self.runtime,
                        ready,
                        job.plan.hbm.batches()[batch],
                        self.memories[job.layer].tensor,
                        stream,
                        source_bytes=self.sources[job.producer, job.layer].layout.nbytes,
                    )
                    job.transfers.append(transfer)
                    if self.request_observer is not None:
                        transfer.request_observer = self.request_observer
                        transfer.observer_context = dict(job_context(job), path=path, batch=batch)
                    transfer.run()
                    if npu_admitted:
                        admission.release()
                        npu_admitted = False
            if path == "cpu":
                self._finish_cpu_pull(job, transfer)
                if admitted_bytes:
                    admission.release(admitted_bytes)
                    admitted_bytes = 0
            if job.diagnostic:
                with self._receive_lock("diagnostic"):
                    self._wait_locked()
                    self._diagnose_pull(job, path, batch, ready, transfer, message.get("digests"))
            job.completed[key] = ready.sequence
            return True
        except Exception as exc:
            with self.runtime.lock, self._completion_lock:
                # Stop further admissions. A sibling that already passed
                # admission must still finish or fence its original READ.
                job.error = job.error or str(exc)
                job.path_errors[key] = str(exc)
                job.receive_request["failed"] = True
            self._wake_pull_waiters()
            if job.diagnostic:
                self.diagnostics.emit(
                    "DIAGNOSTIC_OR_PULL_ERROR",
                    (job.request_id, job.layer, job.member, path, batch),
                    request=job.request_id,
                    generation=job.generation,
                    layer=job.layer,
                    member=job.member,
                    path=path,
                    batch=batch,
                    status="FAIL",
                    error=str(exc),
                )
            if transfer is None and len(job.transfers) > transfers_before:
                transfer = job.transfers[-1]
            diagnostic_pending = self.diagnostics and self.diagnostics.retained is not None
            if not diagnostic_pending and self._resolve_failure(transfer, job, ready, path):
                if npu_admitted:
                    admission.release()
                if admitted_bytes:
                    admission.release(admitted_bytes)
                job.completed[key] = ready.sequence
                return {"error": str(exc)}
            # Retain exact handles and storage until their DMA can be fenced.
            with self.runtime.lock, self._completion_lock:
                self.runtime.failure = self.runtime.failure or exc
            self._wake_pull_waiters()
            raise

    def _resolve_failure(self, transfer, job, ready, path):
        if path == "cpu":
            try:
                group_index = self.pool.indices[job.layer]
                group = self.writer.groups[group_index]
                keys = ()
                if isinstance(transfer, CpuPullTransfer):
                    keys = tuple(entry.key for entry in transfer.put.entries)
                    if transfer.committed:
                        with self.runtime.lock:
                            states = self.writer.requests[job.request_id]
                            attached = set(states[group_index].keys)
                            for member in job.cpu_followers:
                                attached.update(states[self.pool.indices[member.layer]].keys)
                            if job.cpu_publications:
                                # Other lanes may append while Runtime is held.
                                # A queued directory is owned by this receipt.
                                for directory in job.cpu_publications.copy():
                                    attached.update(directory.keys)
                            unattached = tuple(key for key in keys if key not in attached)
                            if unattached:
                                self.runtime.batch_free(unattached)
                                pool = self.writer.slots[group.geometry]
                                pool.recycle(pool.release(unattached))
                        return True
                    if transfer.decision == "commit":
                        return False  # Resolve the original Commit first.
                    if not transfer.put.submitted:
                        transfer.abort()
                elif isinstance(transfer, _CpuReservation):
                    if transfer.attempted:
                        if transfer.put is None:
                            return False  # Uncertain Prepare. Retain every slot for recovery.
                        if self.runtime.abort_put(transfer.put).name != "ABORTED":
                            return False  # Keep the reservation until Abort is confirmed.
                    keys = transfer.keys
                self.runtime.cancel_cpu_pull(ready)
                if keys:
                    with self.runtime.lock:
                        pool = self.writer.slots[group.geometry]
                        pool.recycle(pool.release(keys))
            except Exception:
                return False
            return True
        if transfer is not None and transfer.completion_uncertain:
            return False
        try:
            self.runtime.cancel_raw_addr(ready)
        except Exception:
            return False
        return True

    def _reserve_cpu_slots(self, job, batch):
        reservation = self._allocate_cpu_slots(job, batch)
        job.transfers.append(reservation)
        return reservation

    def _allocate_cpu_slots(self, job, batch):
        if not job.cpu_followers:
            return self._allocate_layer_slots(job, batch)
        if batch != 0 or job.cpu_publications is None:
            raise RuntimeError("grouped CPU Pull requires a single deferred transaction")
        # Each layer still owns its own DDR slot region. Until Prepare starts
        # the entire reservation can be returned on a partial allocation failure.
        keys = []
        try:
            for member in (job, *job.cpu_followers):
                if (
                    member.transfer_jobs is not job.transfer_jobs
                    or member.receive_request is not job.receive_request
                    or member.finished
                    or member.unissued
                ):
                    raise RuntimeError("grouped CPU Pull lost its request transfer")
                part = self._allocate_layer_slots(member, 0, grouped=True)
                keys.extend(part.keys)
                if not part.fence_safe:
                    raise RuntimeError("grouped CPU Pull requires exclusive unpublished Target slots")
            return _CpuReservation(keys, fence_safe=True)
        except BaseException:
            if keys:
                self._exclusive_pool.recycle(self._exclusive_pool.release(keys))
            raise

    def _allocate_layer_slots(self, job, batch, *, grouped=False):
        group_index = self.pool.indices[job.layer]
        group = self.writer.groups[group_index]
        state = self.writer.requests[job.request_id][group_index]
        begin = batch * MAX_SEGMENTS
        blocks = job.plan.full_blocks[begin : begin + MAX_SEGMENTS]
        if not blocks or blocks[0] != len(state.keys):
            raise ValueError("DDR main prefix has a gap or a duplicate")
        self.writer.configure_slot_regions()
        after = state.keys[-1] + 1 if state.keys else None
        pool = self.writer.slots[group.geometry]
        if (grouped or job.cpu_reserve_batch is not None) and pool is not self._exclusive_pool:
            raise RuntimeError("CPU Pull reservation lost the exclusive PD receive pool")
        take = pool.take
        if self._decode_access is not None and self._decode_access.interval:
            keys = self._decode_access.measure(
                "cpu_reserve", lambda: take(len(blocks), region=group_index, after=after)
            )
        else:
            keys = take(len(blocks), region=group_index, after=after)
        # take() removes these keys from the same pool used by Decode Put.
        # Keep them out of state.keys until Commit and directory publication.
        reservation = _CpuReservation(keys)
        if self._elide_cpu_fence:
            # Only a complete request receipt has one immutable Target owner
            # per layer. Never infer safety from a preallocated address alone.
            reservation.fence_safe = (
                pool is self._exclusive_pool
                and job.transfer_jobs is not None
                and job.final
                and job.first == 0
                and (grouped or job.count["cpu"] == 1)
                and not state.keys
                and not state.addresses
                and not state.reserved
            )
        return reservation

    def _prepare_cpu_pull(self, job, batch, reservation, *, outside=False):
        keys = reservation.keys
        if outside:
            prepare = self.runtime.prepare_reserved_cpu_pull
        else:
            prepare = self.runtime.prepare_parallel_cpu_pull if self.cross_layer_pull else self.runtime.prepare_put
        lengths = [BLOCK_SIZE * 656] * len(keys)
        measure = self._decode_access is not None and self._decode_access.interval
        phase = "cpu_sdk_prepare_outside" if outside else "cpu_sdk_prepare"
        reservation.attempted = True
        if self.request_observer is not None:
            if measure:
                prepare = partial(self._decode_access.measure, phase, prepare)
            reservation.put = observed_call(
                self.request_observer,
                "D.cpu_prepare",
                prepare,
                keys,
                lengths,
                context=dict(job_context(job), path="cpu", batch=batch),
            )
        elif measure:
            reservation.put = self._decode_access.measure(phase, prepare, keys, lengths)
        else:
            reservation.put = prepare(keys, lengths)

    def _build_cpu_pull(self, job, batch, ready, reservation):
        keys, put = reservation.keys, reservation.put
        if job.cpu_followers:
            members = (job, *job.cpu_followers)
            blocks = tuple(chain.from_iterable(member.plan.full_blocks for member in members))
            sources = tuple(offset + member.cpu_mr_offset for member in members for offset in member.plan.main_sources)
        else:
            begin = batch * MAX_SEGMENTS
            blocks = job.plan.full_blocks[begin : begin + len(keys)]
            sources = job.plan.main_sources[begin : begin + len(blocks)]
            if job.cpu_mr_offset:
                # The last layer can be alone after the 4096-segment split.
                sources = tuple(offset + job.cpu_mr_offset for offset in sources)
        partial = type(job.plan)(tuple(blocks), sources, Segments())
        if self.optimize_cpu_pull_publish and not job.diagnostic:
            transfer = CpuPullTransfer(self.runtime, ready, put, partial, page_keys=keys)
        else:
            transfer = CpuPullTransfer(self.runtime, ready, put, partial.ddr_segments(put.entries, keys))
        if self.request_observer is not None:
            transfer.request_observer = self.request_observer
            transfer.observer_context = dict(job_context(job), path="cpu", batch=batch)
        job.transfers[-1] = transfer
        return transfer

    def _flush_cpu_publications(self, job):
        while job.cpu_publications:
            lock = self._receive_lock("cpu_publish")
            if self.request_observer is not None:
                try:
                    context = job.cpu_publications[0].context
                except IndexError:
                    return  # A concurrent Complete retry drained the receipt.
                lock = ObservedLock(lock, self.request_observer, context, name="D.cpu_publish_wait")
            with lock:
                # Another Complete retry may already have drained and retired the receipt.
                if job.cpu_publications:
                    self._publish_cpu_batch(job)

    def _publish_cpu_batch(self, job):
        return self._decode_access.measure("cpu_publish_batch", self._attach_cpu_directories, job)

    def _attach_cpu_directories(self, job):
        """Attach up to one batch under Runtime, including keys needed by cancellation cleanup."""
        request = job.receive_request
        if (
            self.requests.get(request["batch_external_id"]) is not request
            or request["seed"].generation != job.generation
            or job.request_id not in self.writer.receiving
            or request["published"]
            or request["failure_reported"]
        ):
            raise RuntimeError("deferred CPU directory lost its receive owner")
        states = self.writer.requests[job.request_id]
        pending = job.cpu_publications
        # Only Runtime holders consume the FIFO. Concurrent lanes may append
        # one checked directory per layer, bounded by the immutable Plan.
        for _ in range(min(len(pending), self._cpu_publish_batch_layers)):
            directory = pending[0]
            state = states[directory.index]
            if state.keys or state.addresses:
                raise RuntimeError("deferred CPU directory requires an empty Target group")
            state.keys, state.addresses = directory.keys, directory.addresses
            pending.popleft()
            if self.request_observer is not None:
                notify(self.request_observer, "point", name="DDR_PUBLISHED", context=directory.context)

    def _finish_cpu_pull(self, job, transfer):
        try:
            transfer.finish(int(self.timeout * 1000))
        except Exception:
            # Resolve the original Wait/Commit only. A sticky Commit decision
            # is never replaced with an Abort or a newly prepared transaction.
            transfer.finish(int(self.timeout * 1000))
        if self.optimize_cpu_pull_publish and not job.diagnostic:
            # pull_active and the layer lane pin the owner's unpublished
            # slots until this call returns, including during cancellation.
            index = self.pool.indices[job.layer]
            group = self.writer.groups[index]
            if job.cpu_publications is not None:
                # Commit has fenced the READ. Keep the owned keys and checked
                # addresses alive independently of the Ready and Put handles.
                keys, addresses = transfer.read_directory(self.writer, group)
                if job.cpu_followers:
                    self._queue_cpu_directories(job, keys, addresses)
                else:
                    job.cpu_publications.append(_CpuPublication(index, keys, addresses, transfer.observer_context))
                if self.optimize_push_retire and job.transfers[-1] is transfer:
                    job.transfers.pop()
                return
            transfer.prepare_directory(self.writer, group)
        lock = self._receive_lock("cpu_publish")
        if self.request_observer is not None:
            lock = ObservedLock(lock, self.request_observer, transfer.observer_context, name="D.cpu_publish_wait")
        with lock:
            group_index = self.pool.indices[job.layer]
            transfer.publish(
                self.writer, self.writer.groups[group_index], self.writer.requests[job.request_id][group_index]
            )
            if (
                self.optimize_push_receive
                and (not job.final or self.optimize_push_retire)
                and not job.diagnostic
                and self._pull_rejection(job) is None
                and job.transfers[-1] is transfer
            ):
                # The committed directory now owns the keys. Drop this Put
                # under Runtime so the next Plan or the final Complete need
                # not retire a request's worth of SDK handles together.
                job.transfers.pop()

    def _queue_cpu_directories(self, job, keys, addresses):
        # Validate and split the entire Commit before exposing any directory
        # to a concurrent lane draining the shared publication queue.
        pending = []
        pos = 0
        for member in (job, *job.cpu_followers):
            end = pos + len(member.plan.full_blocks)
            context = dict(job_context(member), path="cpu", batch=0) if self.request_observer is not None else None
            pending.append(_CpuPublication(self.pool.indices[member.layer], keys[pos:end], addresses[pos:end], context))
            pos = end
        if pos != len(keys) or pos != len(addresses):
            raise RuntimeError("grouped CPU Pull directory does not cover every layer")
        job.cpu_publications.extend(pending)

    def _diagnose_pull(self, job, path, batch, ready, transfer, expected):
        diag = self.diagnostics
        fields = dict(
            request=job.request_id,
            generation=job.generation,
            layer=job.layer,
            member=job.member,
            path=path,
            batch=batch,
            sequence=ready.sequence,
        )
        key = (job.request_id, job.generation, job.layer, job.member, job.first, job.tokens, path, batch)
        diag.emit(
            "PULL_DONE",
            key,
            **fields,
            state="COMMITTED_PUBLISHED" if path == "cpu" else "DONE",
            api="submit_cpu_pull/wait_cpu_pull/commit_put" if path == "cpu" else "batch_get_raw_addr",
            bytes=sum(transfer.segments.lengths),
            segments=len(transfer.segments.lengths),
            source_offsets=list(transfer.segments.sources[:4]),
            destinations=list(transfer.segments.destinations[:4]),
        )
        if diag.verify:
            if path == "npu":
                actual = diag.hashes(transfer.output, transfer.segments.destinations, transfer.segments.lengths)
            else:
                actual = diag.ddr_hashes(self.runtime, transfer, self.memories[job.layer].tensor.device)
            diag.compare(expected, actual, key, **fields)

    def _check_replicas(self, job, evidence, job_id):
        request = next(value for value in self.requests.values() if value["id"] == job.request_id)
        end = job.tokens // BLOCK_SIZE + int(job.final and job.tokens % BLOCK_SIZE > 0)
        blocks = () if job.plan is None else tuple(range(job.first, end))
        reference = request.setdefault("diagnostic_replicas", {})
        mismatches = []
        if evidence is None or len(evidence) != len(blocks):
            mismatches.append("missing_evidence")
        else:
            for expected_block, item in zip(blocks, evidence):
                block, size, digest = item
                wanted = min(BLOCK_SIZE, job.tokens - expected_block * BLOCK_SIZE) * 656
                if block != expected_block or size != wanted or not isinstance(digest, str) or len(digest) != 64:
                    mismatches.append(expected_block)
                    continue
                key = (job.layer, block, size)
                if reference.setdefault(key, digest) != digest:
                    mismatches.append(block)
        job.replicas_checked = True
        self.diagnostics.emit(
            "MAIN_REPLICA_CHECK",
            job_id,
            job=job_id,
            first=job.first,
            tokens=job.tokens,
            final=job.final,
            request=job.request_id,
            generation=job.generation,
            layer=job.layer,
            member=job.member,
            ratio=job.ratio,
            blocks=len(blocks),
            status="FAIL" if mismatches else "PASS",
            mismatches=mismatches[:4],
        )
        if mismatches:
            job.error = "P TP main KV replicas differ or their evidence is incomplete"

    @staticmethod
    def _retire_job_transfers(job):
        job.transfers.clear()
        job.cpu_followers = ()
        job.plan = None
        job.plan_reply = None
        job.plan_inputs = None

    @staticmethod
    def _mark_job_finished(job, request):
        if job.cpu_publications:
            raise RuntimeError("request transfer cannot retire pending CPU directories")
        owner = (job.layer, job.member)
        if job.plan is not None and job.plan.replay_tail and not job.error:
            # Record the main prefix before Plan retirement. A generic NPU
            # completion can also be for an Indexer-only contribution.
            if job.push is None or job.push.outcome != "done" or job.layer in request["replay_layers"]:
                job.error = "missing or duplicate replay tail HBM WRITE"
            else:
                request["replay_layers"].add(job.layer)
        if "resident_progress" in request and job.plan_reply and "resident_pages" in job.plan_reply and not job.error:
            # Only a confirmed main WRITE advances this cursor. An indexer
            # WRITE or an empty final marker cannot prove page coverage.
            progress = request["resident_progress"]
            if job.push.outcome != "done" or progress.get(job.layer, 0) != job.first:
                job.error = "missing or out-of-order resident HBM WRITE"
            else:
                progress[job.layer] = job.first + len(job.plan_reply["resident_pages"])
        request["failed"] |= job.error is not None
        if not job.unissued:
            request["paths"].setdefault(owner, set()).update(path for path, count in job.count.items() if count)
            for follower in job.cpu_followers:
                request["paths"].setdefault((follower.layer, follower.member), set()).add("cpu")
        if job.final:
            request["final"][owner] = job
        job.finished = True

    def _complete(self, job):
        with self.runtime.lock:
            with self._completion_lock:
                if job.finished:
                    return True
                if (
                    job.pull_active
                    or self.runtime.failure is not None
                    or (job.push is not None and job.push.outcome is None)
                    or (job.error is None and len(job.completed) != sum(job.count.values()))
                ):
                    raise RuntimeError("layer cannot complete before all Pull batches")
                request = job.receive_request
                self._mark_job_finished(job, request)
            # SDK completion and P release are established. Keep small replay/
            # chunk records, without retaining per-batch NPU descriptor arrays
            # for the remainder of a long Decode request.
            self._retire_job_transfers(job)
            if self.final_contribution_fast_path and job.final:
                with self._completion_lock:
                    contributions = tuple(request["final"].values())
                for contribution in contributions:
                    if contribution.finished_without_runtime and contribution.plan is not None:
                        self._retire_job_transfers(contribution)
            try:
                self._maybe_publish(request)
            except Exception as exc:
                if self.runtime.failure is not None:
                    raise
                # All required reads have already drained at this boundary.
                # Catalog/tail handoff failure must reach native load-error
                # handling rather than silently leaving D waiting forever.
                with self._completion_lock:
                    request["failed"] = True
                    job.error = str(exc)
                self._wake_pull_waiters()
                self._fail_request(request)
            return True

    def _maybe_publish(self, request):
        if request["cancelled"]:
            self._fail_request(request)
            return
        ratio = request["cohort"][1]
        if len(request["final"]) != len(self.memories) * ratio or request["published"]:
            return
        if request["failed"]:
            self._fail_request(request)
            return
        if self._decode_access is not None and self._decode_access.interval:
            return self._decode_access.measure("publish", self._publish, request, ratio)
        self._publish(request, ratio)

    def _publish(self, request, ratio):
        seed, req_id = request["seed"], request["id"]
        needs = {
            Contribution(layer, str(member), 0): frozenset(
                "ddr" if path == "cpu" else "hbm" for path in request["paths"].get((layer, member), ())
            )
            for layer in self.memories
            for member in range(ratio)
        }
        gate = CompletionGate(req_id, int(seed.generation, 16), needs)
        for key, paths in needs.items():
            if "hbm" in paths:
                gate.record(req_id, gate.epoch, key, "hbm_done")
            if "ddr" in paths:
                gate.record(req_id, gate.epoch, key, "ddr_committed")
                gate.record(req_id, gate.epoch, key, "ddr_published")
            gate.record(req_id, gate.epoch, key, "ack")
        if not gate.decode_ready:
            raise RuntimeError("request completion gate is not satisfied")
        if "resident_pages" in request:
            if "resident_progress" in request and any(
                request["resident_progress"].get(leader) != len(request["resident_prompt"])
                for leader in self._resident.groups
            ):
                raise RuntimeError("incomplete layered resident Target HBM WRITE")
            if any("npu" not in request["paths"].get((leader, 0), ()) for leader in self._resident.groups):
                raise RuntimeError("incomplete resident Target HBM WRITE")
            self.pool.policy.bind_received_resident(req_id, seed.tokens, request["resident_pages"])
        else:
            replay = "replay_layers" in request
            if replay:
                if request["replay_layers"] != self.pool.indices.keys():
                    raise RuntimeError("incomplete replay tail HBM WRITE")
                if (
                    req_id not in self.writer.receiving
                    or self.pool.policy.receive_slots.get(req_id) != request["tail_slot"]
                    or not self.pool.policy.can_receive_replay_tail(req_id, seed.tokens)
                ):
                    raise RuntimeError("replay tail receive no longer owns its original HBM slot")
            slot = self.pool.policy.receive_slots[req_id] if seed.tokens % BLOCK_SIZE or replay else None
            for layer, index in self.pool.indices.items():
                state = self.writer.requests[req_id][index]
                if len(state.keys) != seed.tokens // BLOCK_SIZE or len(state.addresses) != len(state.keys):
                    raise RuntimeError("incomplete committed Target DDR directory")
                if slot is not None:
                    self.pool.policy.bind_received_tail(
                        req_id, layer, self.memories[layer].planes["main"][slot], seed.tokens, replay=replay
                    )
        with self._completion_lock:
            request["published"] = True
        if self.diagnostics and self.diagnostics.active(req_id):
            jobs = [self.jobs[key] for key in self._request_job_ids(request)]
            self.diagnostics.emit(
                "DECODE_READY",
                (req_id, seed.generation),
                request=req_id,
                generation=seed.generation,
                contributions=len(request["final"]),
                expected=len(self.memories) * ratio,
                tokens=seed.tokens,
                full_blocks=seed.tokens // BLOCK_SIZE,
                tail_tokens=seed.tokens % BLOCK_SIZE,
                verify_kv=self.diagnostics.verify,
                verified_batches=sum(len(job.completed) for job in jobs) if self.diagnostics.verify else 0,
                replica_checks=sum(job.replicas_checked for job in jobs),
                source_tp0_only=self.source_tp0_only,
            )
        self.writer.complete_receive(req_id)
        self.finished.add(req_id)
        if self.request_observer is not None:
            notify(self.request_observer, "gate_ready", request_id=req_id, generation=seed.generation)

    def _fail_request(self, request, *, native_abort=False):
        if request["failure_reported"]:
            return
        if any(not self.jobs[key].finished for key in self._request_job_ids(request)):
            return  # The last complete (after P released its Ready) retries cleanup.
        try:
            if self._cpu_reserve_batch_layers > 1:
                for key in self._request_job_ids(request):
                    group = self.jobs[key].cpu_reserve_batch
                    if group is not None and group.pending:
                        group.recycle_unused(self._exclusive_pool)
            self.writer.release_requests((request["id"],))
            self.writer.complete_receive(request["id"])
        except Exception as exc:
            # A partial directory release cannot be retried by decrementing
            # the same slot references again.
            with self._completion_lock:
                self.runtime.failure = exc
            self._wake_pull_waiters()
            raise
        if not native_abort:
            self.errors.update(block for group in request["seed"].blocks for block in group)
        request["failure_reported"] = True
        self.finished.add(request["id"])

    def _schedule_receive_check(self, request):
        deadline = time.monotonic() + self.timeout
        request["check_at"] = deadline
        if self._next_receive_check is None or deadline < self._next_receive_check:
            self._next_receive_check = deadline

    def _check_pending_receives(self, now):
        """Under Runtime. Warn once per wait, and once after a native abort."""
        self._next_receive_check = None
        for external_id, request in self.requests.items():
            deadline = request.get("check_at")
            if deadline is None or request["published"] or request["failure_reported"]:
                continue
            if deadline > now:
                if self._next_receive_check is None or deadline < self._next_receive_check:
                    self._next_receive_check = deadline
                continue
            request.pop("check_at")
            aborted = request["id"] in self.native_finished
            # A planner may be building offsets outside Runtime. Seal the
            # seed under the same lock used to commit a Plan. Never expire a
            # producer lease, even if its Complete has not arrived for hours.
            with self._completion_lock:
                unclaimed = request["cohort"] is None and not any(self._request_job_ids(request))
                if aborted and unclaimed:
                    request["cancelled"] = True
            logging.getLogger("vllm").warning(
                "KVAF PD receive pending endpoint=%s:%s request=%s external=%s generation=%s "
                "timeout_s=%s native_finished=%s unclaimed=%s action=%s",
                *self._listen,
                request["id"],
                external_id,
                request["seed"].generation,
                self.timeout,
                aborted,
                unclaimed,
                "release" if aborted and unclaimed else "retain",
            )
            if aborted and unclaimed:
                # The scheduler only needs its delayed block-free notification.
                # Reporting invalid blocks here could invalidate unrelated KV.
                self._fail_request(request, native_abort=True)

    def get_finished(self):
        with self.runtime.lock:
            if self.optimize_decode_retire:
                self.writer.drain_retired(wait=False)
            if self.runtime.failure is not None:
                raise RuntimeError(
                    "PD transfer unresolved; retain source and destination memory"
                ) from self.runtime.failure
            if self._next_receive_check is not None and (now := time.monotonic()) >= self._next_receive_check:
                self._check_pending_receives(now)
            result, self.finished = self.finished, set()
            return result

    def get_errors(self):
        with self.runtime.lock:
            result, self.errors = self.errors, set()
            return result

    def release(self, request_ids):
        with self.runtime.lock:
            if self.optimize_push_control and not request_ids and not self.native_finished:
                return
            batch = [] if self.optimize_decode_retire else None
            for external_id, request in tuple(self.requests.items()):
                if request["id"] in request_ids and request["id"] not in self.native_finished:
                    self.native_finished.add(request["id"])
                    if not (request["published"] or request["failure_reported"]):
                        # Allow delayed P dispatch after the client disconnects.
                        self._schedule_receive_check(request)
                if request["id"] in self.native_finished:
                    if not (request["published"] or request["failure_reported"]):
                        continue
                    if batch is not None:
                        batch.append((external_id, request))
                        continue
                    self.writer.release_requests((request["id"],))
                    self._forget_request(external_id, request)
            if batch:
                # handle_preemptions may already have released these in the
                # same frame. Do not fence or clear feedback a second time.
                self.writer.release_requests(req["id"] for _, req in batch if req["id"] in self.writer.requests)
                for external_id, request in batch:
                    self._forget_request(external_id, request)

    def _forget_request(self, external_id, request):
        self.native_finished.discard(request["id"])
        self.requests.pop(external_id)
        if self.request_observer is not None:
            notify(self.request_observer, "request_released", request_id=request["id"])
        self._forget_request_jobs(request)

    def close(self):
        producers = set()
        with self.runtime.lock:
            if self.closed:
                return
            with self._completion_lock:
                if any(not job.finished for job in self.jobs.values()):
                    raise RuntimeError("PD receiver retains unfinished transfers; resolve before shutdown")
                self._closing = True
                self.detached_producers.update(key[0] for key in self.sources)
                if self._push_targets is not None:
                    producers.update(key[0] for key in self._push_targets)
                    self.detached_producers.update(producers)
            self.runtime.wait_compute()
            if self.optimize_decode_retire:
                self.writer.drain_retired()
            for job in self.jobs.values():
                if job.fast_completion_ready:
                    self._retire_job_transfers(job)
            # Source.shutdown on P retires the SDK connection. D only removes
            # business mappings here; native Runtime.shutdown owns its listener.
            self.sources.clear()
            self.source_identities.clear()
        for producer in producers:
            self._retire_push_targets(producer)
        with self._completion_lock:
            self.closed = True
        with self.condition:
            self.condition.notify_all()
        if self.server is not None:
            self.server.close()
