# SPDX-License-Identifier: Apache-2.0
"""Own native KVAF sessions and Target KV writes to DDR."""

import atexit
import importlib
import logging
import os
import time
import traceback
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from .config import KVAFConfig
from .layout import (
    BLOCK_SIZE,
    GROUP_WIDTH,
    MAX_QUERIES,
    NATIVE_SLOT_CAPACITY,
    NATIVE_SOURCE_CAPACITY,
    TOKEN_BYTES,
    TOPK,
    KVCacheLayout,
    RuntimeKey,
    bind_decode_index_groups,
    grouped_layouts,
    runtime_weights,
)
from .native_log import NativeLog
from .transfer import KVTransfer, verify_put_block

# vLLM installs its handler on this namespace; avoid a vLLM dependency in
# the small connection layer so its ownership checks also run on a host CPU.
logger = logging.getLogger("vllm")
SLOT_ALIGNMENT = 4096
BYTES_PER_GIB = 1 << 30


class KVAFAdapter:
    decode_prefetch_runtime = None

    @classmethod
    def for_device_cache(cls, config, device_id, layouts, *, cache_state, forward_context, **kwargs):
        """Bind optional follower routing before creating any native session."""
        aicpu_layers = frozenset()
        if config.dual_runtime:
            from vllm.model_executor.models.utils import extract_layer_index

            named_impls = [
                (name, forward_context[name].impl)
                for group in cache_state.groups
                for name in group
                if not forward_context[name].impl._is_mtp_layer
            ]
            bind_decode_index_groups(
                [(extract_layer_index(name), impl) for name, impl in named_impls], config.decode_index_share_group_size
            )
            aicpu_layers = frozenset(name for name, impl in named_impls if impl.kvaf_index_owner is not impl)
        return cls(
            config,
            device_id,
            layouts,
            groups=cache_state.groups,
            packed_groups=cache_state.hbm_groups if config.dual_runtime else (),
            aicpu_layers=aicpu_layers,
            max_get_requests=max(cache_state.policy.indices.numel(), cache_state.policy.context_indices.numel()),
            **kwargs,
        )

    def __init__(
        self,
        config: KVAFConfig,
        device_id: int,
        layouts: tuple[KVCacheLayout, ...],
        *,
        log_dir: str | Path,
        tp_rank: int,
        dp_rank: int,
        groups=None,
        packed_groups=(),
        aicpu_layers: frozenset[str] = frozenset(),
        max_get_requests: int = NATIVE_SLOT_CAPACITY,
    ):
        self.config = config
        self.main_get_backend = None
        self.prefill_runtimes = {}
        self.graph_get_backends = {}
        self.graph_get_runtimes = {}
        self.gather_leases = {}
        self.is_autotune_reporter = dp_rank == 0 and tp_rank == 0
        self.device_id = device_id  # Logical NPU ID; KVAF resolves the physical device itself.
        self.cpu_address = config.cpu_address
        if config.cpu_addresses:
            # Resolve after device binding, and only when per-card routing is requested.
            from vllm.platforms import current_platform

            physical_id = current_platform.visible_device_id_to_physical_device_id(device_id)
            self.cpu_address = config.cpu_addresses.get(str(physical_id), config.cpu_address)
            logger.debug(
                "KVAF CPU route: logical_device=%s physical_device=%s cpu=%s", device_id, physical_id, self.cpu_address
            )
        self.layouts = layouts
        self.groups = groups
        self.packed_groups = tuple(tuple(g) for g in packed_groups if len(g) == GROUP_WIDTH)
        self.aicpu_layers = aicpu_layers if config.dual_runtime else frozenset()
        self.max_get_requests = max_get_requests
        self.runtime_keys: dict[tuple[str, ...], RuntimeKey] = {}
        self.target_layouts = ()
        self.runtimes: dict[RuntimeKey, Any] = {}
        self.slot_counts: dict[RuntimeKey, int] = {}
        self.writer: KVTransfer | None = None
        self.graph_resources = []
        self.graph_capture_failed = False
        self.log_path = (
            Path(log_dir).expanduser().resolve()
            / "kvaf"
            / f"kvaf_DP{dp_rank}_TP{tp_rank}_device{device_id}_pid{os.getpid()}.log"
        )
        self._log_context = f"DP{dp_rank} TP{tp_rank} NPU{device_id} pid={os.getpid()}"

        self._native_logs = NativeLog(self.log_path)

    @contextmanager
    def _native_log(self, operation: str):
        """Annotate startup/shutdown; the persistent relay also captures Put."""
        self._native_logs.start()
        with self.log_path.open("a", encoding="utf-8", buffering=1) as output:
            output.write(f"\nDEBUG {time.strftime('%m-%d %H:%M:%S')} [{self._log_context}] {operation}\n")
            try:
                yield
            except BaseException:
                traceback.print_exc(file=output)
                raise

    def _create_runtime(
        self, sdk, kernels, token_bytes, block_size, *, aicpu=False, shared=False, extra_get=(), warmups=None, **options
    ):
        transport = "urma"
        layout = dict(
            batch_get_token_bytes=token_bytes,
            batch_get_tokens_per_block=block_size,
            device_id=self.device_id,
        )
        # Reject incompatible SDKs before entering PD initialization admission.
        if warmups is not None and not callable(getattr(sdk.NpuRuntime, "warmup", None)):
            raise RuntimeError("KVAF profile_runtime requires NpuRuntime.warmup from the pinned SDK")
        if self.config.decode_backend == "li_fetch" and not aicpu:
            binding = "get_graph_urma_resources"
            if not callable(getattr(sdk.NpuRuntime, binding, None)):
                raise RuntimeError(f"Unified KVAF LIFetch requires KVIP binding {binding}")
        executor = "aicpu" if aicpu else "aiv"
        put = sdk.PutExecutionConfig(transport, "aiv")
        get = sdk.GetExecutionConfig(transport, executor, "gather" if aicpu else "direct")
        get_resources = {}
        if not aicpu:
            get_resources["kernel_path"] = str(kernels["get"])
        runtime_transport = transport
        executions = {}
        get_budgets = []
        from .autotune import BACKENDS, execution_options

        if not aicpu and self.main_get_backend is not None:
            for backend in dict.fromkeys((self.main_get_backend, *self.graph_get_backends.values())):
                execution, budget = execution_options(sdk, backend, self.config.build_dir)
                executions[backend] = execution
                get_budgets.append((execution, budget))
                if BACKENDS[backend][0] != transport:
                    runtime_transport = "urma+ubmem"
            get = executions[self.main_get_backend]
        else:
            get_budgets.append((get, sdk.ExecutionResources(**get_resources)))
        if not aicpu and self.config.decode_backend == "li_fetch" and self.uses_gather:
            # Keep Direct as the default for prefill. Gather is leased explicitly by KVIP.
            get_budgets.append(
                execution_options(sdk, "aiv_gather", self.config.build_dir, decode=self.config.decode_backend)
            )
        prefill = executions.get("aiv_direct")
        if prefill is None:
            if not aicpu and self.main_get_backend is None:
                prefill = get
            else:
                prefill, budget = execution_options(sdk, "aiv_direct", self.config.build_dir)
                get_budgets.append((prefill, budget))
        if shared:
            gather = executions.get("aicpu_gather")
            if gather is None:
                gather, budget = execution_options(sdk, "aicpu_gather", self.config.build_dir)
                get_budgets.append((gather, budget))
            self.packed_executions = (get, gather)
        get_budgets.extend(extra_get)
        if warmups is not None:
            # One session can serve several consumers of the same execution.
            gets = {(e.transport, e.executor, e.algorithm): e for e, _ in get_budgets}
            warmups.append((put, 0))
            warmups.extend((execution, self.max_get_requests) for execution in gets.values())
        native = sdk.NpuRuntime(
            **layout,
            transport_mode=runtime_transport,
            default_put=put,
            default_get=get,
            put_resources=[(put, sdk.ExecutionResources(kernel_path=str(kernels["put"])))],
            get_resources=get_budgets,
            **options,
        )

        if aicpu or prefill != get or self.config.decode_backend == "li_fetch":
            from .packed_runtime import PackedGetRuntime

            key = (token_bytes, block_size, "gather_read") if aicpu else (token_bytes, block_size)
            self.prefill_runtimes[key] = PackedGetRuntime(
                native, prefill, owns_native=False, source_stride=GROUP_WIDTH if shared else 1
            )

        if len(executions) > 1:
            from .packed_runtime import PackedGetRuntime
            from .runtime import AICPURuntime

            key = (token_bytes, block_size)
            for backend, execution in executions.items():
                if backend == self.main_get_backend:
                    continue
                runtime = PackedGetRuntime(
                    native, execution, owns_native=False, source_stride=GROUP_WIDTH if shared else 1
                )
                if BACKENDS[backend][1] == "aicpu":
                    runtime = AICPURuntime(runtime, f"npu:{self.device_id}", self.max_get_requests)
                self.graph_get_runtimes.setdefault(backend, {})[key] = runtime
        return native

    @staticmethod
    def _warmup_runtime(native, warmups):
        """Allocate reusable communication resources without issuing KV reads or writes."""
        for execution, capacity in warmups:
            native.warmup(execution, request_capacity=capacity)

    @property
    def uses_gather(self):
        return "aiv_gather" in self.graph_get_backends.values() or self.config.main_transport == "aiv_gather"

    def _uses_aicpu_get(self, key):
        return len(key) == 3 or self.main_get_backend in ("aicpu_gather", "aicpu_scatter")

    def connect(self, *, autotune_batches=None, autotune_history=None) -> None:
        """Initialize one session per distinct (token bytes, tokens per block)."""
        if self.runtimes:
            raise RuntimeError("KVAF adapter is already connected")
        self.target_layouts = (
            grouped_layouts(self.layouts, self.groups)
            if self.groups
            else tuple(layout for layout in self.layouts if "target" in layout.roles and layout.cache_kind == "main")
        )
        # AIV and AICPU Gather have separate execution sessions on one DDR region.
        read_sizes = set()
        packed_layers = {i for group in self.packed_groups for i in group}
        for layer_index, layout in enumerate(self.target_layouts):
            if "target" not in layout.roles or layout.cache_kind != "main":
                continue
            if len(layout.planes) != 1 or not layout.planes[0].direct_token_read:
                raise ValueError(f"KVAF requires a single token-contiguous Target cache tensor: {layout.layer_names}")
            geometry = (layout.planes[0].token_bytes, layout.block_size)
            aicpu = any(name in self.aicpu_layers for name in layout.layer_names)
            if aicpu and (len(layout.layer_names) != 1 or geometry != (TOKEN_BYTES, BLOCK_SIZE)):
                raise ValueError("AICPU followers require independent block-128 C8 layers")
            if layer_index in packed_layers:
                geometry = (geometry[0], geometry[1] * GROUP_WIDTH)
            key = (*geometry, "gather_read") if aicpu else geometry
            self.runtime_keys[layout.layer_names] = key
            read_sizes.add(key)
        if not read_sizes:
            raise ValueError("KVAF found no Target cache")
        names = {name for layout in self.target_layouts for name in layout.layer_names}
        if self.aicpu_layers - names:
            raise ValueError("AICPU routing contains a non-Target layer")

        build_dir = Path(self.config.build_dir).expanduser().resolve()
        kernels = {kind: build_dir / "bin" / f"kvaf_execute_batch_{kind}_kernels.o" for kind in ("get", "put")}
        for path in kernels.values():
            if not path.is_file():
                raise FileNotFoundError(f"Missing KVAF kernel: {path}; run bash scripts/install_kvip.sh")
        # Worker-isolated imports: the ordinary vLLM startup needs no KVAF SDK.
        importlib.import_module("torch_npu")
        sdk = importlib.import_module("kvaf")
        if not hasattr(sdk, "ExecutionResources") or not hasattr(sdk, "NpuRuntime"):
            raise RuntimeError("KVAF unified NPU Runtime required; run scripts/install_kvip.sh")
        if self.config.dual_runtime and self.config.decode_prefetch_second_layer:
            logger.info(
                "KVAF +1 decode prefetch enabled: logical Get group=%d HBM group=%s index share=%d; "
                "main Get uses selected backend, followers use AICPU Gather",
                self.config.physical_group_size,
                self.config.hbm_group_size,
                self.config.decode_index_share_group_size,
            )
        if self.config.dual_runtime and not callable(getattr(sdk.NpuRuntime, "graph_resources", None)):
            raise RuntimeError(
                "dual_runtime requires the unified graph-capable SDK; run scripts/install_kvaf.sh --dual-runtime"
            )
        if not Path(sdk.__file__).resolve().is_relative_to(build_dir / "python" / "kvaf"):
            raise RuntimeError(f"Imported kvaf from {sdk.__file__}, outside {build_dir}; rerun scripts/install_kvaf.sh")

        measurements = self._select_get_backends(autotune_batches, autotune_history)
        weights = runtime_weights(self.target_layouts, SLOT_ALIGNMENT, self.runtime_keys)
        total_budget = int(self.config.ddr_size_gb * BYTES_PER_GIB)
        logger.debug(
            "KVAF connecting: device=%s cpu=%s; native log: %s",
            self.device_id,
            self.cpu_address,
            self.log_path,
        )
        try:
            self._initialize_with_get_backends(
                lambda: self._initialize_sessions(sdk, kernels, read_sizes, weights, total_budget),
                measurements,
            )
        except Exception as exc:
            self.close()
            logger.error(
                "KVAF initialization failed: device=%s: %s; native log: %s", self.device_id, exc, self.log_path
            )
            raise RuntimeError(
                f"KVAF initialization failed on logical NPU {self.device_id} to {self.cpu_address}: {exc}; "
                f"native log: {self.log_path}"
            ) from exc
        self._report_get_backends(measurements)
        atexit.register(self.close)
        (logger.info if self.is_autotune_reporter else logger.debug)(
            "KVAF connected: device=%s cpu=%s sessions=%s DDR budget=%.2f GiB; native log: %s",
            self.device_id,
            self.cpu_address,
            len(self.runtimes),
            self.config.ddr_size_gb,
            self.log_path,
        )

    def _select_get_backends(self, batches, history):
        measurements = None
        selected = self.config.main_transport
        if selected == "auto":
            from .autotune import choose, tune

            if not batches or history is None:
                raise ValueError("KVAF autotune requires batch and history limits")
            measurements = tune(self, batches, history)
            self.graph_get_backends = {batch: choose(rows) for batch, rows in measurements.items()}
            selected = self.graph_get_backends[max(self.graph_get_backends)]
        if self.config.decode_backend == "batch_get":
            self.main_get_backend = selected
        return measurements

    def _initialize_with_get_backends(self, initialize, measurements):
        if measurements is None or "ubmem_direct" not in self.graph_get_backends.values():
            initialize()
            return
        # Calibration uses a smaller region than production. UBMem must
        # reserve a virtual address for the full DDR allocation on every rank.
        from .autotune import choose, gather_cards

        error = None
        try:
            initialize()
        except Exception as exc:
            error = str(exc)
        errors = [message for message in gather_cards(error) if message is not None]
        if not errors:
            return
        fatal = next((msg for msg in errors if "reserve virtual address failed" not in msg), None)
        if fatal is not None:
            raise RuntimeError(fatal)
        self._shutdown_sessions()
        if any(gather_cards(bool(self.runtimes))):
            raise RuntimeError("KVAF could not retire the sessions after the UBMem mapping failure")
        self.graph_get_runtimes.clear()
        self.prefill_runtimes.clear()
        self.decode_prefetch_runtime = None
        self.graph_get_backends = {
            batch: choose({name: result for name, result in rows.items() if name != "ubmem_direct"})
            for batch, rows in measurements.items()
        }
        if self.config.decode_backend == "batch_get":
            self.main_get_backend = self.graph_get_backends[max(self.graph_get_backends)]
        if self.is_autotune_reporter:
            logger.warning("KVAF autotune disabled UBMem after production DDR mapping failed: %s", errors[0])
        initialize()

    def _report_get_backends(self, measurements):
        if not self.is_autotune_reporter:
            return
        if self.main_get_backend is not None:
            logger.info(
                "KVAF BatchGet default (outside per-BS capture)=%s; follower prefetch=%s",
                self.main_get_backend,
                "aicpu_gather" if self.config.dual_runtime or self.decode_prefetch_runtime is not None else "disabled",
            )
        elif self.config.decode_backend == "li_fetch":
            logger.info("KVAF LIFetchV2 main transport=%s", self.config.main_transport or "aiv_direct")
        from .runtime import AICPURuntime

        gather_prefill = any(isinstance(reader, AICPURuntime) for reader in self.prefill_runtimes.values())
        logger.info("KVAF Prefill Get backend=%s transport=urma", "aicpu_gather" if gather_prefill else "aiv_direct")
        if measurements is not None:
            from .autotune import publish

            root = self.log_path.parent / (self.log_path.stem + "-autotune")
            publish(root / "selection.json", self.graph_get_backends)
            for batch, backend in self.graph_get_backends.items():
                worst = max(measurements[batch][backend], key=lambda row: row["mean_us"])
                logger.info(
                    "KVAF autotune BS=%d selected=%s worst-card=%.3f ms / %.2f GB/s",
                    batch,
                    backend,
                    worst["mean_us"] / 1000,
                    worst["bytes"] / worst["mean_us"] / 1000,
                )

    def _initialize_sessions(self, sdk, kernels, read_sizes, weights, total_budget):
        for key in sorted(read_sizes):
            if key == (TOKEN_BYTES, BLOCK_SIZE * GROUP_WIDTH, "gather_read"):
                from .packed_runtime import PackedGetRuntime
                from .runtime import AICPURuntime

                owner = self.runtimes[key[:2]]
                if isinstance(owner, AICPURuntime):
                    owner = owner.native
                reader = PackedGetRuntime(owner.native, self.packed_executions[1], owns_native=False)
                self.runtimes[key] = AICPURuntime(reader, f"npu:{self.device_id}", self.max_get_requests)
                self.slot_counts[key] = self.slot_counts[key[:2]]
                self.prefill_runtimes[key] = self.prefill_runtimes.get(key[:2], owner)
                continue
            token_bytes, block_size = key[:2]
            aicpu = len(key) == 3
            # Slot allocation padding is not payload length. Later Put/Get
            # calls must use token_bytes * block_size, not slot_size.
            slot_size = ((token_bytes * block_size + SLOT_ALIGNMENT - 1) // SLOT_ALIGNMENT) * SLOT_ALIGNMENT
            shared = key == (TOKEN_BYTES, BLOCK_SIZE * GROUP_WIDTH)
            weight = weights[key] + (weights.get((*key, "gather_read"), 0) if shared else 0)
            budget = int(total_budget * weight / sum(weights.values()))
            ddr_bytes = budget // slot_size * slot_size
            if ddr_bytes < slot_size:
                raise ValueError("KVAF DDR budget is too small for one slot per Target layout")
            logger.debug(
                "KVAF layout: device=%s token_bytes=%s block_size=%s DDR_bytes=%s",
                self.device_id,
                token_bytes,
                block_size,
                ddr_bytes,
            )
            role = "follower-gather" if aicpu else (self.main_get_backend or "main-direct")
            context = f"device={self.device_id} cpu={self.cpu_address} role={role}"
            started = time.monotonic()
            warmups = [] if self.config.profile_runtime else None
            with self._native_log(f"create runtime {context} token_bytes={token_bytes} block_size={block_size}"):
                logger.debug("KVAF startup: %s create runtime", context)
                runtime = self._create_runtime(
                    sdk, kernels, token_bytes, block_size, aicpu=aicpu, shared=shared, warmups=warmups
                )
                self.runtimes[key] = runtime
            with self._native_log(f"link runtime {context}"):
                logger.debug("KVAF startup: %s link", context)
                runtime.link_to(self.cpu_address)
            with self._native_log(f"initialize DDR {context} bytes={ddr_bytes}"):
                logger.debug("KVAF startup: %s initialize DDR %.2f GiB", context, ddr_bytes / BYTES_PER_GIB)
                runtime.initialize(ddr_bytes, slot_size)
                if warmups is not None:
                    self._warmup_runtime(runtime, warmups)
                logger.debug("KVAF startup: %s ready in %.2fs", context, time.monotonic() - started)
                if shared:
                    from .packed_runtime import PackedGetRuntime

                    runtime = PackedGetRuntime(runtime, self.packed_executions[0], owns_native=True)
                    self.runtimes[key] = runtime
                if self._uses_aicpu_get(key):
                    from .runtime import AICPURuntime

                    self.runtimes[key] = AICPURuntime(runtime, f"npu:{self.device_id}", self.max_get_requests)
                self.slot_counts[key] = ddr_bytes // slot_size
                logger.debug(
                    "KVAF runtime: backend=%s layer_groups=%s DDR_bytes=%s",
                    "aicpu_gather" if aicpu else (self.main_get_backend or "aiv_direct"),
                    sum(value == key for value in self.runtime_keys.values()),
                    ddr_bytes,
                )

    def finalize_profile(self, layouts: tuple[KVCacheLayout, ...]) -> None:
        """Check the session geometry before installing the final cache views."""
        if not self.runtimes or self.writer is not None:
            raise RuntimeError("KVAF requires an unbound profiled session")
        targets = grouped_layouts(layouts, self.groups)
        for expected, actual in zip(self.target_layouts, targets, strict=True):
            if (
                expected.layer_names != actual.layer_names
                or expected.block_size != actual.block_size
                or expected.page_bytes != actual.page_bytes
                or expected.packed_c8 != actual.packed_c8
                or expected.planes[0].token_bytes != actual.planes[0].token_bytes
                or not actual.planes[0].direct_token_read
            ):
                raise ValueError(f"KVAF profiled Target layout changed for {expected.layer_names}")
        self.layouts = layouts
        self.target_layouts = targets

    def bind_caches(self, kv_caches: dict[str, Any]) -> None:
        self._bind_caches(kv_caches, KVTransfer)

    def _bind_caches(self, kv_caches, transfer_type, *, lossless_feedback=False):
        from .cache_policy import CacheFeedbackManager

        self.writer = transfer_type(
            self.runtimes,
            self.slot_counts,
            self.layouts,
            kv_caches,
            verify=verify_put_block if self.config.verify_put else None,
        )
        self.writer.gather_leases = self.gather_leases
        self.writer.fetch_backends = self.graph_get_backends
        self.writer.prefill_runtimes = self.runtimes | self.prefill_runtimes
        self.writer.main_aicpu_runtimes = tuple(
            runtime
            for runtime in self._aicpu_get_runtimes()
            if runtime is not self.writer.aicpu_runtime and runtime is not self.decode_prefetch_runtime
        )
        if self.groups:
            sources = {name: layer for layer in self.writer.groups for name in layer.layout.layer_names}
            self.writer.groups = [
                replace(
                    sources[layout.layer_names[0]],
                    layout=layout,
                    geometry=(layout.planes[0].token_bytes, layout.block_size),
                )
                for layout in self.target_layouts
            ]
        for layer in self.writer.groups:
            key = self.runtime_keys[layer.layout.layer_names]
            layer.runtime_id = key if key != layer.geometry else None
        self.writer.configure_packed_put(self.packed_groups)
        if self.packed_groups:
            logger.info(
                "KVAF packed Put enabled: four-layer groups=%d; direct interleaved HBM to shared DDR; "
                "single-layer Get, no per-layer Put packing",
                len(self.packed_groups),
            )
        self.writer.feedback = CacheFeedbackManager(
            self.writer,
            log_context=self._log_context,
            decode_index_share_group_size=self.config.decode_index_share_group_size,
            decode_prefetch_second_layer=self.config.decode_prefetch_second_layer,
            lossless_feedback=lossless_feedback,
        )
        logger.info(
            "KVAF BatchPut enabled: stable Target blocks only; independent hot/staging storage; verify_put=%s",
            self.config.verify_put,
        )
        logger.info("KVAF Target workspace and DDR prefix archive will bind before graph capture")

    def _aicpu_get_runtimes(self):
        from .runtime import AICPURuntime

        for runtimes in (self.runtimes, self.prefill_runtimes, *self.graph_get_runtimes.values()):
            # PD recovery may reuse the follower stream and its status owner.
            yield from (
                runtime
                for runtime in runtimes.values()
                if isinstance(runtime, AICPURuntime) and runtime is not self.decode_prefetch_runtime
            )
        if self.decode_prefetch_runtime is not None:
            yield self.decode_prefetch_runtime

    @contextmanager
    def capture_get_resources(self, stream, warmup, *, batch=None, extra_warmups=0):
        """Warm up and capture with the Get execution selected for this graph."""
        from .runtime import AICPURuntime

        backend = self.graph_get_backends[batch] if self.graph_get_backends else self.main_get_backend
        selected = self.runtimes | self.graph_get_runtimes.get(backend, {})
        resources = [
            (runtime, runtime.graph_resources(), runtime.stream if isinstance(runtime, AICPURuntime) else stream)
            for runtime in selected.values()
            if self.config.decode_backend != "li_fetch" or isinstance(runtime, AICPURuntime)
        ]
        prefetch = self.decode_prefetch_runtime
        if prefetch is not None:
            resources.append((prefetch, prefetch.graph_resources(), prefetch.stream))
        previous = self.writer.runtimes
        self.writer.runtimes = selected
        self.graph_resources.extend(owner for _, owner, _ in resources)
        try:
            for _ in range(extra_warmups):
                warmup()
            with ExitStack() as scopes:
                for _, owner, owner_stream in resources:
                    scopes.enter_context(owner.prepare(owner_stream))
                warmup()
            with ExitStack() as scopes:
                for _, owner, owner_stream in resources:
                    scopes.enter_context(owner.capture(owner_stream))
                callbacks = [
                    callback
                    for runtime, owner, _ in resources
                    if isinstance(runtime, AICPURuntime)
                    and (runtime is prefetch or runtime.pending_graph_replays is not None)
                    if (callback := runtime.graph_replay_callback(owner)) is not None
                ]

                def on_replay(batch_descriptor):
                    for callback in callbacks:
                        callback(batch_descriptor)

                yield on_replay if callbacks else None
        except BaseException:
            self.graph_capture_failed = True
            raise
        finally:
            self.writer.runtimes = previous

    def close_graph_resources(self):
        """Release leases after the runner has retired its graph entries."""
        if not self.graph_resources:
            return
        aicpu_runtimes = list(self._aicpu_get_runtimes())
        if not self.graph_capture_failed:
            # Check real completion errors before allowing unused batch graphs
            # to be discarded. The caller has already stopped/destroyed replay.
            for runtime in aicpu_runtimes:
                runtime.check_status()
        aicpu_owners = {id(owner) for runtime in aicpu_runtimes for owner in runtime.graph_owners}
        # Shared Get domains may require every node to enter discard before
        # any owner can finish. Visit all owners and retry survivors once.
        separate_streams = self.packed_groups or self.decode_prefetch_runtime is not None
        for _ in range(2 if separate_streams else 1):
            error = None
            for owner in tuple(reversed(self.graph_resources)):
                try:
                    owner.close(discard_result=self.graph_capture_failed or id(owner) in aicpu_owners)
                    self.graph_resources.remove(owner)
                except Exception as exc:
                    error = error or exc
            if error is None:
                break
        if error is not None:
            raise error

    def close(self) -> None:
        """Release every session on normal shutdown, including partial startup."""
        if self.writer is not None:
            try:
                self.writer.close_put()
            except Exception:
                logger.exception("KVAF background Put failed during shutdown")
        if self.writer is not None and self.writer.feedback is not None:
            try:
                self.writer.feedback.close()
            except Exception:
                logger.exception("KVAF LRU feedback failed during shutdown")
            finally:
                self.writer.feedback = None
        session_count = len(self.runtimes)
        self._shutdown_sessions()
        if not self.runtimes:
            self.graph_get_runtimes.clear()
            self.prefill_runtimes.clear()
            self.decode_prefetch_runtime = None
            self._native_logs.close()
            self.writer = None
            atexit.unregister(self.close)
            if session_count:
                logger.info(
                    "KVAF released: device=%s sessions=%s; native log: %s", self.device_id, session_count, self.log_path
                )

    def _shutdown_sessions(self):
        for geometry, runtime in reversed(list(self.runtimes.items())):
            try:
                if geometry in self.gather_leases:
                    self.gather_leases[geometry].close()
                    del self.gather_leases[geometry]
                with self._native_log(f"shutdown token_bytes={geometry[0]} block_size={geometry[1]}"):
                    runtime.shutdown()
            except Exception:
                logger.exception(
                    "KVAF shutdown failed for device=%s layout=%s; native log: %s",
                    self.device_id,
                    geometry,
                    self.log_path,
                )
            else:
                del self.runtimes[geometry]
                self.slot_counts.pop(geometry, None)


class NativeCacheAdapter:
    def __init__(self, pool, *, native=None, query_width=MAX_QUERIES, descriptor_slots=TOPK * MAX_QUERIES):
        import torch

        if pool.max_tokens > NATIVE_SOURCE_CAPACITY or pool.max_tokens < 2 * TOPK:
            raise ValueError(f"LIDU requires {2 * TOPK}..{NATIVE_SOURCE_CAPACITY} map entries including spare slots")
        if native is None:
            from kvip import lidu

            native = lidu
        self.prepare_op, self.pool = native, pool
        layers, batch = len(pool.names), pool.max_requests
        self.query_width = query_width
        self.descriptor_slots_per_request = descriptor_slots
        self.max_queries = batch * query_width
        self.qcap = (pool.max_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
        self.enabled = False
        self.batch = 0
        self.map_groups = list(range(layers))
        self.group_count = layers
        self.inputs = {}
        self.done = [None, None]
        self.turn = 0

        def tensor(shape, fill=0, dtype=torch.int32):
            import torch

            return torch.full(shape, fill, dtype=dtype, device=pool.device)

        self.cursors = tensor((layers, batch))
        self.profile = tensor((1,))
        for name, shape, fill in (
            ("entries", (batch,), batch),
            ("query_ends", (batch,), 0),
            ("budgets", (batch,), 0),
            ("lengths", (batch,), 0),
            ("logical", (batch,), 1),
            ("blocks", (layers, batch, self.qcap), 0),
            ("miss_counts", (layers, batch + 1), -1),
        ):
            self.inputs[name] = tensor(shape, fill)
        self.layer_budgets = (self.inputs["budgets"],) * layers
        self.destinations = tensor((layers, self.max_queries, 1, TOPK), -1)
        # Get subclasses consume these descriptors. Reuse scratch across
        # sequential layer calls; keep destinations/counts independently.
        self.indices = tensor((batch * descriptor_slots,))
        self.offsets = torch.empty_like(self.indices)
        self.output_indices = torch.empty_like(self.indices)
        self.resident_lengths = tensor((batch,))
        self.profiling = tensor((batch, 8, 32), dtype=torch.int64)

    def bind(self, manager):
        self.map_groups = [self.pool.indices[layer.layout.layer_names[0]] for layer in manager.writer.groups]
        self.group_count = len(self.map_groups)

    @property
    def nbytes(self):
        import torch

        tensors = [value for value in vars(self).values() if isinstance(value, torch.Tensor)]
        return sum(t.numel() * t.element_size() for t in (*tensors, *self.inputs.values()))

    def run(self, layer, topk, metadata, *, plan_row=None):
        """Called immediately after LI; all indexing below creates views only."""
        if metadata.num_prefills:
            return
        batch = metadata.cum_query_lens.shape[0]
        queries = topk.shape[0]
        if topk.dim() == 2:
            topk = topk.unsqueeze(1)
        if queries > self.max_queries or batch > self.pool.max_requests:
            raise ValueError("LIDU decode shape exceeds preallocated capacity")
        maps = self.pool.views[self.pool.names[self.map_groups[layer]]]
        descriptor_count = batch * self.descriptor_slots_per_request
        plan_row = layer if plan_row is None else plan_row
        self.prepare_op(
            topk,
            self.inputs["query_ends"][:batch],
            self.inputs["entries"][:batch],
            maps.token_to_slot,
            maps.slot_to_token,
            self.cursors[layer],
            self.layer_budgets[layer][:batch],
            self.inputs["lengths"][:batch],
            (self.spare_slots[plan_row] if self.spare_slots.dim() == 3 else self.spare_slots)[:batch],
            (self.spare_bitmap[plan_row] if self.spare_bitmap.dim() == 3 else self.spare_bitmap)[:batch],
            (self._pages_for(layer) if getattr(self, "resident_threshold", 0) else self.inputs["blocks"][layer])[
                :batch
            ],
            self.inputs["logical"][:batch],
            self.profile,
            self.destinations[layer, :queries],
            self.inputs["miss_counts"][layer, : batch + 1],
            self.indices[:descriptor_count],
            self.offsets[:descriptor_count],
            self.output_indices[:descriptor_count],
            self.resident_lengths[:batch],
            self.profiling[:batch],
            layer,
            self.group_count,
            self.pool.max_requests,
            self.qcap,
        )

    def finish(self, manager):
        if not self.enabled:
            return
        queries = int(manager.groups[0].query_offsets[-1])
        manager.submit_feedback(
            self.destinations[: self.group_count, :queries],
            generation=manager.generation,
            miss_counts=self.inputs["miss_counts"][: self.group_count, : self.batch + 1],
        )
