# SPDX-License-Identifier: Apache-2.0
"""Worker-only SDK setup and serialization shared with native Decode Get."""

import importlib
from pathlib import Path
from threading import RLock

from ..adapter import BYTES_PER_GIB, SLOT_ALIGNMENT, KVAFAdapter
from ..layout import grouped_layouts
from ..transfer import KVTransfer
from .initialization import initialization_slot


class PDTransfer(KVTransfer):
    """Prevent native cancellation/preemption from freeing in-flight receives."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.receiving, self.deferred_release = set(), set()

    def start_decode_put(self, device):
        # The receive path shares a Runtime and its lock with ordinary Get/Put.
        # A background Put cannot drain while the runner holds that lock.
        pass

    @property
    def lock(self):
        return self.runtimes[656, 128].lock

    def protect_receive(self, req_id):
        with self.lock:
            self.receiving.add(req_id)

    def complete_receive(self, req_id):
        with self.lock:
            self.receiving.discard(req_id)
            if req_id in self.deferred_release:
                self.deferred_release.discard(req_id)
                super().release_requests((req_id,))

    def release_requests(self, req_ids):
        with self.lock:
            ids = set(req_ids)
            if ids:
                self.runtimes[656, 128].wait_compute()
            self.deferred_release.update(ids & self.receiving)
            super().release_requests(ids - self.receiving)

    def prepare_requests(self, requests, scheduled_tokens):
        with self.lock:
            super().prepare_requests(requests, scheduled_tokens)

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
        self.failure = None
        self.compute_done = None
        self.npu_pull_admission = None

    def wait_compute(self):
        if self.compute_done is not None:
            self.compute_done.synchronize()

    def __getattr__(self, name):
        value = getattr(self.native, name)
        if not callable(value) or (self.cross_layer_pull and name in self._PULL_OPERATIONS):
            return value

        def invoke(*args, **kwargs):
            with self.lock:
                if self.failure is not None and name != "shutdown" and name not in self._RECOVERY_OPERATIONS:
                    raise RuntimeError(
                        "PD Runtime retains an unresolved transfer; restart after recovery"
                    ) from self.failure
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
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.cpu_eid = cpu_eid
        self.receive_layers = receive_layers
        self.cross_layer_pull = cross_layer_pull
        self.npu_hbm_push = npu_hbm_push
        self.initialization_coordinator = initialization_coordinator
        self.initialization_timeout = initialization_timeout

    def bind_caches(self, kv_caches):
        self._bind_caches(
            kv_caches, PDTransfer,
            lossless_feedback=not (self.config.resident_threshold or self.config.decode_prefetch_second_layer),
        )
        self.writer.decode_prefetch_runtime = self.decode_prefetch_runtime

    def _create_runtime(self, sdk, kernels, token_bytes, block_size, **options):
        get_resources = ()
        if self.config.decode_prefetch_second_layer:
            from ..autotune import execution_options

            execution, budget = execution_options(sdk, "gather_read", self.config.build_dir, self.max_get_requests)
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
        if get_resources:
            from ..packed_runtime import PackedGetRuntime
            from ..runtime import AICPURuntime

            # Give the follower stream its own graph leases while reusing the
            # same D-to-K session and the same per-layer DDR address tables.
            reader = PackedGetRuntime(native, execution, owns_native=False, source_stride=1)
            self.decode_prefetch_runtime = AICPURuntime(reader, f"npu:{self.device_id}", self.max_get_requests)
        return native

    def connect(self):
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
        payload = 128 * 656
        slot_size = (payload + SLOT_ALIGNMENT - 1) // SLOT_ALIGNMENT * SLOT_ALIGNMENT
        slots = int(self.config.ddr_size_gb * BYTES_PER_GIB) // slot_size
        if slots < len(self.target_layouts):
            raise ValueError("DDR budget cannot hold one page per Target layer")
        native = self._create_runtime(sdk, kernels, 656, 128)
        runtime = SerializedRuntime(native, cross_layer_pull=self.cross_layer_pull)
        self.runtimes[656, 128] = runtime
        self.slot_counts[656, 128] = slots
        self.runtime_keys = {layout.layer_names: (656, 128) for layout in self.target_layouts}
        try:
            with (
                initialization_slot(
                    self.initialization_coordinator, self.cpu_address, timeout=self.initialization_timeout
                ),
                self._native_log("PD initialize DDR and dual Pull"),
            ):
                runtime.link_to(self.cpu_address)
                runtime.initialize()
                runtime.initialize_ddr(slots * slot_size, slot_size)
                # Main allocates CPU Pull resources lazily at ticket export.
                runtime.offload_region()
            if self.decode_prefetch_runtime is not None:
                from ..packed_runtime import PackedGetRuntime

                # Use explicit leases on both streams of this native session.
                # Only graph preparation and capture need a separate main Get view.
                execution = sdk.GetExecutionConfig("urma", "aiv", "direct")
                self.graph_get_runtimes.setdefault(self.main_get_backend, {})[656, 128] = PackedGetRuntime(
                    runtime, execution, owns_native=False, source_stride=1
                )
        except BaseException:
            self.close()
            raise
