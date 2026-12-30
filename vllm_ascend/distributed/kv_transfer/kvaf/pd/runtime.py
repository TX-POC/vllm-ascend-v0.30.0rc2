# SPDX-License-Identifier: Apache-2.0
"""Worker-only SDK setup and serialization shared with native Decode Get."""

import importlib
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Lock, RLock

from ..adapter import KVAFAdapter
from ..layout import grouped_layouts
from ..transfer import KVTransfer
from .ddr import slot_geometry
from .initialization import initialization_slot


class PDTransfer(KVTransfer):
    """Prevent native cancellation/preemption from freeing in-flight receives."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pd_runtime = self.runtimes[656, 128]
        self.receiving, self.deferred_release = set(), set()
        self._retire_pool = self._pending_retire = None

    def _put_runtime(self, key, *, background):
        if background:
            return self._pd_runtime.background_put()
        return super()._put_runtime(key, background=background)

    @property
    def lock(self):
        return self._pd_runtime.lock

    def exclusive_receive_pool(self, runtime):
        """Check the idle PD pool once under Runtime, after the startup fence.

        take() removes unpublished slots from the same extents used by Decode
        Put. Published slots return only after release_requests fences Decode
        and batch_free succeeds. A cancelled receive stays protected until
        its original transfers are resolved.
        """
        if (
            runtime is not self._pd_runtime
            or runtime.compute_done is None
            or not runtime.cross_layer_pull
            or len(self.slots) != 1
            or self.packed_members
            or self.pending_put is not None
        ):
            return None
        pool = self.slots.get((656, 128))
        return pool if pool is not None and not pool.references else None

    def protect_receive(self, req_id):
        with self.lock:
            self.receiving.add(req_id)

    def complete_receive(self, req_id):
        with self.lock:
            self.receiving.discard(req_id)
            if req_id in self.deferred_release:
                self.deferred_release.discard(req_id)
                self._release_ready((req_id,))

    def release_requests(self, req_ids):
        with self.lock:
            ids = set(req_ids)
            if not ids:
                return
            event = self._pd_runtime.compute_done if self._retire_pool is not None else None
            if event is None or not event.query():
                self._pd_runtime.wait_compute()
            self.deferred_release.update(ids & self.receiving)
            self._release_ready(ids - self.receiving)

    def enable_decode_retire(self, runtime):
        """Only D owns this one Runtime and its reference-counted C8 slots."""
        if runtime is not self._pd_runtime or len(self.slots) != 1 or self.packed_members:
            raise ValueError("optimize_decode_retire requires a single PD DDR slot pool")
        self._retire_pool = self.slots[656, 128]
        self._retire_pool.drain_retired = self.drain_retired

    def _release_ready(self, ids):
        if self._retire_pool is None:
            return super().release_requests(ids)
        if not ids:
            return
        try:
            self._pd_runtime._check_failure()
            keys = []
            # Compute is fenced and receive ownership has ended. Keep Put,
            # feedback, HBM and shared-key handling on the original path.
            self._release_requests(ids, retired_keys=keys)
            if keys:
                # Bound staging to one outstanding batch. No free key is
                # visible to CPU Pull or Decode Put until native success.
                self.drain_retired()
                # Legacy CPU Pull can allocate under the single Put handle.
                # Avoid waiting on a worker queued behind that same handle.
                if self.put_executor is None or not self._pd_runtime.cross_layer_pull:
                    self._pd_runtime.batch_free(keys)
                    self._retire_pool.recycle(keys)
                else:
                    self._pending_retire = self.put_executor.submit(self._free_retired, keys)
        except Exception as exc:
            # Reference counts may already have changed. Never retry.
            self._pd_runtime.failure = self._pd_runtime.failure or exc
            raise

    def _free_retired(self, keys):
        # Metadata-only BatchFree has its own SDK mutex. Never take Runtime
        # here: the allocating thread may be draining us under that lock.
        runtime = self._pd_runtime
        try:
            runtime._check_failure()
            # Sorted keys also avoid the native distinct-key hash table.
            keys.sort()
            runtime.native.batch_free(keys)
            return self._retire_pool.slot_runs(keys)
        except Exception as exc:
            runtime.failure = runtime.failure or exc
            raise

    def drain_retired(self, *, wait=True):
        """Only the Runtime lock holder may publish the completed free extents."""
        pending = self._pending_retire
        if pending is not None and (wait or pending.done()):
            self._retire_pool.recycle_runs(pending.result())
            self._pending_retire = None

    def close_put(self):
        try:
            super().close_put()
        finally:
            if self._pending_retire is not None:
                with self.lock:
                    self.drain_retired()

    def prepare_requests(self, requests, scheduled_tokens):
        with self.lock:
            super().prepare_requests(requests, scheduled_tokens)

    def submit_intermediate_prefill(self, policy, targets):
        """Share the single Put executor. The replay policy fences staging reuse."""
        import torch

        self.poll_put(wait=True)
        batches = self._prepare_put(policy, targets)
        if not batches:
            return
        produced = torch.npu.Event()
        produced.record(torch.npu.current_stream(self.put_stream.device))
        future = self.put_executor.submit(self._background_put, policy, batches, produced, phase="prefill")
        self.pending_put_phase = "prefill"
        self.pending_put = (future, targets)

    def put_requests(self, requests, scheduled_tokens, **options):
        with self.lock:
            super().put_requests(requests, scheduled_tokens, **options)


class SerializedRuntime:
    # These use an original Put handle or source connection. Keep Python's
    # Runtime lock available to Decode while a device or K completes the READ.
    _PULL_OPERATIONS = frozenset(
        (
            "submit_cpu_pull",
            "query_cpu_pull",
            "wait_cpu_pull",
            "commit_put",
            "abort_put",
            "cancel_cpu_pull",
            "batch_get_raw_addr",
            "resolve_raw_addr",
            "cancel_raw_addr",
        )
    )

    # Graph teardown releases existing leases even after a Pull has failed.
    _RECOVERY_OPERATIONS = (_PULL_OPERATIONS - {"submit_cpu_pull", "batch_get_raw_addr"}) | {"end_get_graph"}

    def __init__(self, native, *, cross_layer_pull=False):
        self.native = native
        self.cross_layer_pull = cross_layer_pull
        self.lock = RLock()
        self._legacy_put_lock = Lock()
        self.failure = None
        self.compute_done = None
        self.npu_pull_admission = None
        self.main_get = None
        self.lease = None

    def wait_compute(self):
        if self.compute_done is not None:
            self.compute_done.synchronize()

    def _check_failure(self):
        if self.failure is not None:
            raise RuntimeError("PD Runtime retains an unresolved transfer; restart after recovery") from self.failure

    @contextmanager
    def background_put(self):
        # Native BatchPut and its address table own separate SDK locks. They
        # must finish even when Decode waits for ABC reuse under self.lock.
        with nullcontext() if self.cross_layer_pull else self._legacy_put_lock:
            self._check_failure()
            try:
                yield self.native
            except Exception as exc:
                self.failure = self.failure or exc
                raise

    def prepare_reserved_cpu_pull(self, keys, lengths):
        # Only for fenced, unpublished keys owned by an active receive lane.
        # The SDK serializes its parallel Put handles internally. Waiting for
        # that mutex under self.lock would also stall unrelated Decode work.
        if not self.cross_layer_pull:
            raise RuntimeError("reserved CPU Pull requires parallel transactions")
        self._check_failure()
        return self.native.prepare_parallel_cpu_pull(keys, lengths)

    def read_committed_cpu_pull(self, writer, group, keys):
        # Same SDK address-table serialization as background_put. The
        # caller still owns this committed Put and has not attached its keys.
        if not self.cross_layer_pull:
            raise RuntimeError("committed CPU Pull requires parallel transactions")
        self._check_failure()
        return writer._read_addresses(group, keys, runtime=self.native)

    @contextmanager
    def legacy_cpu_pull(self, runtime_lock):
        # Legacy CPU Pull and BatchPut share the SDK's single Put handle.
        # Wait for the lane outside the Runtime lock so Decode can proceed.
        while True:
            with runtime_lock:
                if self._legacy_put_lock.acquire(blocking=False):
                    try:
                        yield
                    finally:
                        self._legacy_put_lock.release()
                    return
            with self._legacy_put_lock:
                pass

    def batch_get(self, *args, **kwargs):
        with self.lock:
            self._check_failure()
            # Six-argument reads own a temporary access table (e.g. a
            # receiver verification). Never cache it in the compute lease.
            if self.main_get is None or "execution" in kwargs or (self.lease is not None and len(args) == 6):
                return self.native.batch_get(*args, **kwargs)
            return self.main_get.batch_get(*args, **kwargs)

    def bind_v2_lease(self, library, output):
        import torch
        from kvip.adapters.kvaf import KvafGetLease, LeasedRuntime

        with self.lock:
            self._check_failure()
            if self.lease is None:
                if self.main_get is not None:
                    raise RuntimeError("LIFetchV2 cannot replace an active BatchGet backend")
                stream = torch.npu.current_stream(output.device)
                self.lease = KvafGetLease(torch, self.native, library, output, stream)
                self.main_get = LeasedRuntime(self.lease)
            return self.lease

    def bind_v2_gather_lease(self, library, output, capacity):
        import torch
        from kvip.adapters.kvaf import KvafGetLease

        with self.lock:
            # Even a Gather-only indexer may have ordinary Direct followers.
            # Only the Direct lease owns main_get and native session shutdown.
            direct = self.bind_v2_lease(library, output)
            return KvafGetLease(torch, self.native, library, output, direct.stream, gather_capacity=capacity)

    def shutdown(self):
        with self.lock:
            if self.lease is not None:
                # KVIP fences captured work before releasing output bindings
                # and shutting down the one shared native DDR session.
                self.main_get.shutdown()
            else:
                self.native.shutdown()

    def __getattr__(self, name):
        value = getattr(self.native, name)
        if not callable(value) or (self.cross_layer_pull and name in self._PULL_OPERATIONS):
            return value

        def invoke(*args, **kwargs):
            with self.lock:
                if name not in self._RECOVERY_OPERATIONS:
                    self._check_failure()
                return value(*args, **kwargs)

        return invoke


def load_sdk(build_dir, *, cross_layer_pull=False, npu_hbm_push=False):
    build_dir = Path(build_dir).expanduser().resolve()
    sdk = importlib.import_module("kvaf")
    if not Path(sdk.__file__).resolve().is_relative_to(build_dir / "python" / "kvaf"):
        raise RuntimeError(f"KVAF imported outside configured build directory {build_dir}")
    for name in (
        "NpuRuntime",
        "CpuPullHbmSource",
        "NpuPullHbmSource",
        "CpuPullOptions",
        "NpuPullOptions",
        "ExecutionResources",
        "PutExecutionConfig",
        "GetExecutionConfig",
    ):
        if not hasattr(sdk, name):
            raise RuntimeError(f"PD requires unified KVAF main binding {name}")
    for name in (
        "listen_hbm",
        "cancel_raw_addr",
        "cancel_cpu_pull",
        "submit_cpu_pull",
        "batch_get_raw_addr",
        "graph_resources",
        *(("initialize_parallel_cpu_pull", "prepare_parallel_cpu_pull") if cross_layer_pull else ()),
    ):
        if not hasattr(sdk.NpuRuntime, name):
            raise RuntimeError(f"KVAF main multi-MR Pull requires NpuRuntime.{name}; rebuild SDK and K together")
    if not hasattr(sdk.NpuPullOptions, "verify_completion"):
        raise RuntimeError("rebuild PD KVAF with scripts/install_kvaf_pd.sh for checked synchronous raw READ")
    for kind, field in (("ReadyToken", "mr_id"), ("CpuPullSourceDesc", "mr_length")):
        if not hasattr(sdk, kind) or not hasattr(getattr(sdk, kind), field):
            raise RuntimeError(f"KVAF main multi-MR Pull requires {kind}.{field}; rebuild SDK and K together")
    if npu_hbm_push and not all(hasattr(sdk, name) for name in ("NpuHbmPushInitiator", "NpuPushHbmTarget")):
        raise RuntimeError("npu_hbm_push requires KVAF HBM WRITE bindings; rebuild the SDK on P and D")
    return sdk


class PDAdapter(KVAFAdapter):
    def __init__(
        self,
        *args,
        cpu_eid="",
        initialization_coordinator="",
        initialization_timeout=120.0,
        receive_layers,
        cross_layer_pull=False,
        npu_hbm_push=False,
        optimize_pd_recovery_get=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.cpu_eid = cpu_eid
        self.receive_layers = receive_layers
        self.cross_layer_pull = cross_layer_pull
        self.npu_hbm_push = npu_hbm_push
        self.optimize_pd_recovery_get = optimize_pd_recovery_get
        self.initialization_coordinator = initialization_coordinator
        self.initialization_timeout = initialization_timeout

    def finalize_profile(self, layouts):
        receive_layers = sum(len(layout.layer_names) for layout in layouts if layout.cache_kind == "main")
        if self.receive_layers != receive_layers:
            raise ValueError("PD receive layer count changed after profiling")
        super().finalize_profile(layouts)

    def bind_caches(self, kv_caches):
        self._bind_caches(
            kv_caches,
            PDTransfer,
            lossless_feedback=not (self.config.resident_threshold or self.config.decode_prefetch_second_layer),
        )
        self.writer.decode_prefetch_runtime = self.decode_prefetch_runtime
        if self.optimize_pd_recovery_get:
            from ..packed_runtime import PackedGetRuntime

            # LIFetchV2 still sizes Direct workers from the original Get budget.
            key = (656, 128)
            self.writer.direct_get_runtimes = {
                key: PackedGetRuntime(self.runtimes[key], self._direct_execution, owns_native=False, source_stride=1)
            }

    def _create_runtime(self, sdk, kernels, token_bytes, block_size, **options):
        get_resources = ()
        if self.config.decode_prefetch_second_layer or self.optimize_pd_recovery_get:
            from ..autotune import execution_options

            execution, budget = execution_options(sdk, "aicpu_gather", self.config.build_dir)
            if "aicpu_gather" not in (self.main_get_backend, *self.graph_get_backends.values()):
                get_resources = ((execution, budget),)
        native = super()._create_runtime(
            sdk,
            kernels,
            token_bytes,
            block_size,
            cpu_pull_options=sdk.CpuPullOptions(timeout_ms=int(self.initialization_timeout * 1000)),
            npu_pull_options=sdk.NpuPullOptions(
                kernel_path=str(kernels["get_raw_addr"]),
                cores=self.config.npu_core_count,
                jettys=self.config.jettys_per_core,
                # Each connection can write into one stable arena per model layer.
                max_output_bindings=self.receive_layers,
                verify_completion=True,
            ),
            npu_eids=[self.cpu_eid] if self.cpu_eid else [],
            extra_get=get_resources,
            **options,
        )
        if self.optimize_pd_recovery_get:
            reader = self.prefill_runtimes[token_bytes, block_size]
            self._direct_execution = reader.execution
            reader.execution = execution
        elif self.config.decode_prefetch_second_layer:
            from ..packed_runtime import PackedGetRuntime
            from ..runtime import AICPURuntime

            # Give the follower stream its own graph leases while reusing the
            # same D-to-K session and the same per-layer DDR address tables.
            reader = PackedGetRuntime(native, execution, owns_native=False, source_stride=1)
            self.decode_prefetch_runtime = AICPURuntime(reader, f"npu:{self.device_id}", self.max_get_requests)
        return native

    def connect(self, *, autotune_batches=None, autotune_history=None):
        if self.runtimes:
            raise RuntimeError("PD Runtime already connected")
        self.target_layouts = grouped_layouts(self.layouts, self.groups)
        if not self.target_layouts or any(
            len(layout.layer_names) != 1 or layout.block_size != 128 or layout.planes[0].token_bytes != 656
            for layout in self.target_layouts
        ):
            raise ValueError("PD requires singleton C8 Target DDR groups")
        sdk = load_sdk(self.config.build_dir, cross_layer_pull=self.cross_layer_pull, npu_hbm_push=self.npu_hbm_push)
        build_dir = Path(self.config.build_dir).expanduser().resolve()
        kernels = {
            kind: build_dir / "bin" / f"kvaf_execute_batch_{kind}_kernels.o" for kind in ("get", "put", "get_raw_addr")
        }
        for path in kernels.values():
            if not path.is_file():
                raise FileNotFoundError(f"missing KVAF kernel {path}")
        slots, slot_size = slot_geometry(self.config.ddr_size_gb)
        if slots < len(self.target_layouts):
            raise ValueError("DDR budget cannot hold one page per Target layer")
        self.runtime_keys = {layout.layer_names: (656, 128) for layout in self.target_layouts}
        measurements = None
        if self.config.decode_backend == "batch_get" or self.config.main_transport is not None:
            measurements = self._select_get_backends(autotune_batches, autotune_history)
        try:
            self._initialize_with_get_backends(
                lambda: self._initialize_pd_session(sdk, kernels, slots, slot_size), measurements
            )
        except BaseException:
            self.close()
            raise
        self._report_get_backends(measurements)

    def _initialize_pd_session(self, sdk, kernels, slots, slot_size):
        from ..autotune import initialize_pd_ddr

        key = (656, 128)
        warmups = [] if self.config.profile_runtime else None
        native = self._create_runtime(sdk, kernels, *key, warmups=warmups)
        runtime = SerializedRuntime(native, cross_layer_pull=self.cross_layer_pull)
        self.runtimes[key] = runtime
        if self.config.decode_backend == "li_fetch":
            # Keep temporary recovery tables behind the receive lock and
            # outside the stream-bound V2 Get lease.
            reader = self.prefill_runtimes[key]
            reader.native = runtime
            if self.optimize_pd_recovery_get:
                from ..runtime import AICPURuntime

                # One Gather execution needs one stable stream for eager
                # recovery and follower prefetch, including graph replay.
                gather = AICPURuntime(reader, f"npu:{self.device_id}", self.max_get_requests)
                self.prefill_runtimes[key] = gather
                if self.config.decode_prefetch_second_layer:
                    self.decode_prefetch_runtime = gather
        self.slot_counts[key] = slots
        with (
            initialization_slot(self.initialization_coordinator, self.cpu_address, timeout=self.initialization_timeout),
            self._native_log("PD initialize DDR and dual Pull"),
        ):
            runtime.link_to(self.cpu_address)
            runtime.initialize()
            error = initialize_pd_ddr(
                runtime,
                slots * slot_size,
                slot_size,
                retire_mapping_failure=bool(self.initialization_coordinator)
                and "ubmem_direct" in self.graph_get_backends.values(),
            )
            if error is None:
                # Main allocates CPU Pull resources lazily at ticket export.
                runtime.offload_region()
                if warmups is not None:
                    self._warmup_runtime(native, warmups)
            else:
                del self.runtimes[key], self.slot_counts[key]
        if error is not None:
            # Report the retired mapping to the all-card fallback outside the gate.
            raise error

        aicpu_main = self._uses_aicpu_get(key)
        if self.config.decode_backend == "batch_get" and (aicpu_main or self.decode_prefetch_runtime is not None):
            from ..autotune import BACKENDS
            from ..packed_runtime import PackedGetRuntime
            from ..runtime import AICPURuntime

            # Explicit leases allow main and follower Get to use separate
            # streams, including when both choose the same execution.
            transport, executor, algorithm = BACKENDS[self.main_get_backend or "aiv_direct"]
            execution = sdk.GetExecutionConfig(transport, executor, algorithm)
            reader = PackedGetRuntime(native if aicpu_main else runtime, execution, owns_native=False, source_stride=1)
            if aicpu_main:
                reader = AICPURuntime(reader, f"npu:{self.device_id}", self.max_get_requests)
                runtime.main_get = reader
            self.graph_get_runtimes.setdefault(self.main_get_backend, {})[key] = reader
        # Only check AICPU graphs that were actually replayed on this rank.
        for reader in self._aicpu_get_runtimes():
            reader.pending_graph_replays = {}
