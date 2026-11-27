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
        fused_workers: int | None = None,
        aicpu_layers: frozenset[str] = frozenset(),
        max_get_requests: int = NATIVE_SLOT_CAPACITY,
    ):
        self.config = config
        self.main_get_backend = None
        self.is_autotune_reporter = dp_rank == 0 and tp_rank == 0
        if fused_workers is not None:
            if config.decode_backend != "li_fetch" or type(fused_workers) is not int or fused_workers < 1:
                raise ValueError("Fused worker allocation requires li_fetch and a positive worker count")
            if config.transport == "urma" and config.jettys_per_core != 2:
                raise ValueError("LIFetch requires two jettys per transport worker")
        self.transport_workers = config.npu_core_count if fused_workers is None else fused_workers
        self.device_id = device_id  # Logical NPU ID; KVAF resolves the physical device itself.
        self.cpu_address = config.cpu_address
        if config.cpu_addresses:
            # Resolve after device binding, and only when per-card routing is requested.
            from vllm.platforms import current_platform

            physical_id = current_platform.visible_device_id_to_physical_device_id(device_id)
            self.cpu_address = config.cpu_addresses.get(str(physical_id), config.cpu_address)
            logger.info(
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

    def _create_runtime(self, sdk, kernels, token_bytes, block_size, *, aicpu=False, shared=False):
        transport = self.config.transport
        layout = dict(
            batch_get_token_bytes=token_bytes,
            batch_get_tokens_per_block=block_size,
            device_id=self.device_id,
        )
        if self.config.decode_backend == "li_fetch":
            binding = "get_graph_mapped_base" if transport == "ubmem" else "get_graph_urma_resources"
            if not callable(getattr(sdk.NpuRuntime, binding, None)):
                raise RuntimeError(f"Unified KVAF LIFetch requires KVIP binding {binding}")
        executor = "aicpu" if aicpu else "aiv"
        put = sdk.PutExecutionConfig(transport, "aiv")
        get = sdk.GetExecutionConfig(transport, executor, "gather" if aicpu else "direct")
        put_resources = dict(cores=self.config.npu_core_count, kernel_path=str(kernels["put"]))
        get_resources = dict(cores=self.transport_workers)
        if aicpu:
            from .autotune import GET_WINDOW_CAPACITY

            get_resources["request_capacity"] = min(self.max_get_requests, GET_WINDOW_CAPACITY)
        else:
            get_resources["kernel_path"] = str(kernels["get"])
        if transport == "urma":
            put_resources["jettys"] = min(self.config.jettys_per_core, 2)
            if not aicpu:
                get_resources["jettys"] = self.config.jettys_per_core
        runtime_transport = transport
        if not aicpu and self.main_get_backend is not None:
            from .autotune import BACKENDS, execution_options

            get, get_budget = execution_options(
                sdk, self.main_get_backend, self.config.build_dir, self.max_get_requests
            )
            if BACKENDS[self.main_get_backend][0] != transport:
                runtime_transport = "urma+ubmem"
        else:
            get_budget = sdk.ExecutionResources(**get_resources)
        get_budgets = [(get, get_budget)]
        if shared:
            from .autotune import GET_WINDOW_CAPACITY

            gather = (
                get if self.main_get_backend == "gather_read" else sdk.GetExecutionConfig(transport, "aicpu", "gather")
            )
            if self.main_get_backend != "gather_read":
                get_budgets.append(
                    (
                        gather,
                        sdk.ExecutionResources(
                            cores=self.transport_workers,
                            request_capacity=min(self.max_get_requests, GET_WINDOW_CAPACITY),
                        ),
                    )
                )
            self.packed_executions = (get, gather)
        return sdk.NpuRuntime(
            **layout,
            transport_mode=runtime_transport,
            default_put=put,
            default_get=get,
            put_resources=[(put, sdk.ExecutionResources(**put_resources))],
            get_resources=get_budgets,
        )

    def _uses_aicpu_get(self, key):
        return len(key) == 3 or self.main_get_backend in ("gather_read", "cpu_push_scatter")

    def connect(self, *, autotune_batch=None, autotune_history=None) -> None:
        """Initialize one session per distinct (token bytes, tokens per block)."""
        if self.runtimes:
            raise RuntimeError("KVAF adapter is already connected")
        self.target_layouts = (
            grouped_layouts(self.layouts, self.groups)
            if self.groups
            else tuple(layout for layout in self.layouts if "target" in layout.roles and layout.cache_kind == "main")
        )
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

        if self.config.decode_backend == "batch_get":
            backend = self.config.batch_get_backend
            if backend == "auto":
                from .autotune import tune

                if autotune_batch is None or autotune_history is None:
                    raise ValueError("BatchGet autotune requires batch and history limits")
                backend = tune(self, autotune_batch, autotune_history)
            self.main_get_backend = backend
            if backend is not None:
                logger.info(
                    "KVAF main BatchGet backend=%s; follower prefetch=%s",
                    backend,
                    "gather_read" if self.config.dual_runtime else "disabled",
                )

        weights = runtime_weights(self.target_layouts, SLOT_ALIGNMENT, self.runtime_keys)
        total_budget = int(self.config.ddr_size_gb * BYTES_PER_GIB)
        logger.info(
            "KVAF connecting: device=%s cpu=%s; native log: %s",
            self.device_id,
            self.cpu_address,
            self.log_path,
        )
        try:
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
                with self._native_log(f"create runtime {context} token_bytes={token_bytes} block_size={block_size}"):
                    logger.info("KVAF startup: %s create runtime", context)
                    runtime = self._create_runtime(
                        sdk, kernels, token_bytes, block_size, aicpu=aicpu, **({"shared": True} if shared else {})
                    )
                    self.runtimes[key] = runtime
                with self._native_log(f"link runtime {context}"):
                    logger.info("KVAF startup: %s link", context)
                    runtime.link_to(self.cpu_address)
                with self._native_log(f"initialize DDR {context} bytes={ddr_bytes}"):
                    logger.info("KVAF startup: %s initialize DDR %.2f GiB", context, ddr_bytes / BYTES_PER_GIB)
                    runtime.initialize(ddr_bytes, slot_size)
                    logger.info("KVAF startup: %s ready in %.2fs", context, time.monotonic() - started)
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
                        "aicpu" if aicpu else "aiv",
                        sum(value == key for value in self.runtime_keys.values()),
                        ddr_bytes,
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
        atexit.register(self.close)
        logger.info(
            "KVAF connected: device=%s sessions=%s layouts=%s; Target uses transient prefill and hot decode storage; "
            "native startup/Put logs redirected: %s",
            self.device_id,
            len(self.runtimes),
            len(self.layouts),
            self.log_path,
        )

    def bind_caches(self, kv_caches: dict[str, Any]) -> None:
        from .cache_policy import CacheFeedbackManager

        self.writer = KVTransfer(
            self.runtimes,
            self.slot_counts,
            self.layouts,
            kv_caches,
            verify=verify_put_block if self.config.verify_put else None,
        )
        self.writer.main_aicpu_runtimes = tuple(
            runtime for key, runtime in self.runtimes.items() if len(key) == 2 and self._uses_aicpu_get(key)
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
        )
        logger.info(
            "KVAF BatchPut enabled: stable Target blocks only; independent hot/staging storage; verify_put=%s",
            self.config.verify_put,
        )
        logger.info("KVAF Target workspace and DDR prefix archive will bind before graph capture")

    @contextmanager
    def capture_get_resources(self, stream, warmup):
        """Prepare one set of Get leases for the next FULL graph."""
        resources = [
            (runtime.graph_resources(), runtime.stream if self._uses_aicpu_get(key) else stream)
            for key, runtime in self.runtimes.items()
        ]
        self.graph_resources.extend(owner for owner, _ in resources)
        try:
            with ExitStack() as scopes:
                for owner, owner_stream in resources:
                    scopes.enter_context(owner.prepare(owner_stream))
                warmup()
            with ExitStack() as scopes:
                for owner, owner_stream in resources:
                    scopes.enter_context(owner.capture(owner_stream))
                yield
        except BaseException:
            self.graph_capture_failed = True
            raise

    def close_graph_resources(self):
        """Release leases after the runner has retired its graph entries."""
        if not self.graph_resources:
            return
        aicpu_runtimes = [runtime for key, runtime in self.runtimes.items() if self._uses_aicpu_get(key)]
        if not self.graph_capture_failed:
            # Check real completion errors before allowing unused batch graphs
            # to be discarded. The caller has already stopped/destroyed replay.
            for runtime in aicpu_runtimes:
                runtime.check_status()
        aicpu_owners = {id(owner) for runtime in aicpu_runtimes for owner in runtime.graph_owners}
        # Shared Get domains may require every node to enter discard before
        # any owner can finish. Visit all owners and retry survivors once.
        for _ in range(2 if self.packed_groups else 1):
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
        for geometry, runtime in reversed(list(self.runtimes.items())):
            try:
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
        if not self.runtimes:
            self._native_logs.close()
            self.writer = None
            atexit.unregister(self.close)
            if session_count:
                logger.info(
                    "KVAF released: device=%s sessions=%s; native log: %s", self.device_id, session_count, self.log_path
                )


class NativeCacheAdapter:
    def __init__(self, pool, *, native=None):
        import torch

        if pool.max_tokens > NATIVE_SOURCE_CAPACITY or pool.max_tokens < 2 * TOPK:
            raise ValueError(f"LIDU requires {2 * TOPK}..{NATIVE_SOURCE_CAPACITY} map entries including spare slots")
        if native is None:
            from kvip import lidu

            native = lidu
        self.prepare_op, self.pool = native, pool
        layers, batch = len(pool.names), pool.max_requests
        self.max_queries = batch * MAX_QUERIES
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
        self.destinations = tensor((layers, self.max_queries, 1, TOPK), -1)
        # Get subclasses consume these descriptors. Reuse scratch across
        # sequential layer calls; keep destinations/counts independently.
        self.indices = tensor((batch * TOPK * MAX_QUERIES,))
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

    def run(self, layer, topk, metadata):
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
        descriptor_count = batch * TOPK * MAX_QUERIES
        self.prepare_op(
            topk,
            self.inputs["query_ends"][:batch],
            self.inputs["entries"][:batch],
            maps.token_to_slot,
            maps.slot_to_token,
            self.cursors[layer],
            self.inputs["budgets"][:batch],
            self.inputs["lengths"][:batch],
            (self.spare_slots[layer] if self.spare_slots.dim() == 3 else self.spare_slots)[:batch],
            (self.spare_bitmap[layer] if self.spare_bitmap.dim() == 3 else self.spare_bitmap)[:batch],
            self.inputs["blocks"][layer, :batch],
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
