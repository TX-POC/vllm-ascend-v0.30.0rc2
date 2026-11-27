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
        fused_workers: int | None = None,
        aicpu_layers: frozenset[str] = frozenset(),
        max_get_requests: int = NATIVE_SLOT_CAPACITY,
    ):
        self.config = config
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

    def _create_runtime(self, sdk, kernels, token_bytes, block_size, *, aicpu=False):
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
        put = sdk.PutExecutionConfig(transport, executor)
        get = sdk.GetExecutionConfig(transport, executor, "gather" if aicpu else "direct")
        put_resources = dict(cores=self.config.npu_core_count)
        get_resources = dict(cores=self.transport_workers)
        if not aicpu:
            put_resources["kernel_path"] = str(kernels["put"])
            get_resources["kernel_path"] = str(kernels["get"])
        if transport == "urma" and not aicpu:
            put_resources["jettys"] = min(self.config.jettys_per_core, 2)
            get_resources["jettys"] = self.config.jettys_per_core
        return sdk.NpuRuntime(
            **layout,
            transport_mode=transport,
            default_put=put,
            default_get=get,
            put_resources=[(put, sdk.ExecutionResources(**put_resources))],
            get_resources=[(get, sdk.ExecutionResources(**get_resources))],
        )

    def connect(self) -> None:
        """Initialize one session per distinct (token bytes, tokens per block)."""
        if self.runtimes:
            raise RuntimeError("KVAF adapter is already connected")
        self.target_layouts = (
            grouped_layouts(self.layouts, self.groups)
            if self.groups
            else tuple(layout for layout in self.layouts if "target" in layout.roles and layout.cache_kind == "main")
        )
        read_sizes = set()
        for layout in self.target_layouts:
            if "target" not in layout.roles or layout.cache_kind != "main":
                continue
            if len(layout.planes) != 1 or not layout.planes[0].direct_token_read:
                raise ValueError(f"KVAF requires a single token-contiguous Target cache tensor: {layout.layer_names}")
            geometry = (layout.planes[0].token_bytes, layout.block_size)
            aicpu = any(name in self.aicpu_layers for name in layout.layer_names)
            if aicpu and (len(layout.layer_names) != 1 or geometry != (TOKEN_BYTES, BLOCK_SIZE)):
                raise ValueError("AICPU followers require independent block-128 C8 layers")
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
        if self.config.dual_runtime and not callable(getattr(sdk.NpuRuntime, "graph_resources", None)):
            raise RuntimeError(
                "dual_runtime requires the unified graph-capable SDK; run scripts/install_kvaf.sh --dual-runtime"
            )
        if not Path(sdk.__file__).resolve().is_relative_to(build_dir / "python" / "kvaf"):
            raise RuntimeError(f"Imported kvaf from {sdk.__file__}, outside {build_dir}; rerun scripts/install_kvaf.sh")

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
                token_bytes, block_size = key[:2]
                aicpu = len(key) == 3
                # Slot allocation padding is not payload length. Later Put/Get
                # calls must use token_bytes * block_size, not slot_size.
                slot_size = ((token_bytes * block_size + SLOT_ALIGNMENT - 1) // SLOT_ALIGNMENT) * SLOT_ALIGNMENT
                budget = int(total_budget * weights[key] / sum(weights.values()))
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
                with self._native_log(
                    f"initialize token_bytes={token_bytes} block_size={block_size} DDR_bytes={ddr_bytes}"
                ):
                    runtime = self._create_runtime(sdk, kernels, token_bytes, block_size, aicpu=aicpu)
                    self.runtimes[key] = runtime
                    runtime.link_to(self.cpu_address)
                    runtime.initialize(ddr_bytes, slot_size)
                    if aicpu:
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
            layer.runtime_id = key if len(key) == 3 else None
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
            (runtime.graph_resources(), runtime.stream if len(key) == 3 else stream)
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
        aicpu_runtimes = [runtime for key, runtime in self.runtimes.items() if len(key) == 3]
        if not self.graph_capture_failed:
            # Check real completion errors before allowing unused batch graphs
            # to be discarded. The caller has already stopped/destroyed replay.
            for runtime in aicpu_runtimes:
                runtime.check_status()
        aicpu_owners = {id(owner) for runtime in aicpu_runtimes for owner in runtime.graph_owners}
        while self.graph_resources:
            owner = self.graph_resources[-1]
            owner.close(discard_result=self.graph_capture_failed or id(owner) in aicpu_owners)
            self.graph_resources.pop()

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
        for geometry, runtime in list(self.runtimes.items()):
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
