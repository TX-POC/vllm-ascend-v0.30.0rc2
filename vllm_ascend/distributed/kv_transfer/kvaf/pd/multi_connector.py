# SPDX-License-Identifier: Apache-2.0
"""Compose the existing KVAF producer with a P-local LMCache-Ascend store."""

from contextlib import contextmanager, nullcontext
from copy import copy

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector

from .layout import BLOCK_SIZE


def _prefix_config(tp_size: int):
    try:
        # Ascend installs the NPU factory, multi-group adapter and config
        # extensions before the upstream connector captures their references.
        import lmcache_ascend  # noqa: F401
        from lmcache.integration.vllm.utils import lmcache_get_or_create_config
    except ImportError as exc:
        raise ImportError("Build P with scripts/build_kvaf_pd.sh p --with-lmcache and source env-p.sh") from exc

    config = lmcache_get_or_create_config()
    if not config.local_cpu or config.max_local_cpu_size <= 0 or config.chunk_size != BLOCK_SIZE:
        raise ValueError(f"KVAF P prefix requires local_cpu, positive max_local_cpu_size and chunk_size={BLOCK_SIZE}")
    # LMCache 0.4.5 also initializes vLLM's process-wide empty prefix hash.
    # Do not let its default Python hash replace the native byte hash.
    if config.pre_caching_hash_algorithm != "sha256":
        raise ValueError("KVAF P prefix requires pre_caching_hash_algorithm: sha256")
    incompatible = [
        name
        for name in (
            "enable_pd",
            "enable_p2p",
            "enable_controller",
            "remote_url",
            "local_disk",
            "gds_path",
            "maru_path",
            "storage_plugins",
            "remote_storage_plugins",
            "external_lookup_client",
            "enable_scheduler_bypass_lookup",
            "enable_async_loading",
            "store_async",
            "save_unfull_chunk",
            "use_layerwise",
            "enable_blending",
            "use_gpu_connector_v3",
        )
        if getattr(config, name)
    ]
    shared = tp_size > 1
    if config.get_extra_config_value("save_only_first_rank") is not shared:
        raise ValueError(f"KVAF P TP={tp_size} requires extra_config.save_only_first_rank: {str(shared).lower()}")
    if shared:
        # v0.4.5 defaults to [0] for MLA. Every additional lookup worker
        # would allocate a storage manager, including on passive TP ranks.
        workers = config.lookup_server_worker_ids
        if workers is not None and (workers != [0] or type(workers[0]) is not int):
            raise ValueError("Shared LMCache prefix requires lookup_server_worker_ids: [0]")
        shard_size = config.get_extra_config_value("broadcast_shard_size")
        if shard_size is not None and (type(shard_size) is not int or shard_size < 1):
            raise ValueError("extra_config.broadcast_shard_size must be a positive number of chunks")
    if config.get_extra_config_value("enable_nixl_storage", False):
        incompatible.append("extra_config.enable_nixl_storage")
    if incompatible:
        raise ValueError(f"KVAF P prefix requires synchronous local DDR only. Disable {', '.join(incompatible)}")
    return config


@contextmanager
def _prefill_npu_factory(device, tp_size):
    # LMCache 0.4.5 imports the factory inside VllmServiceFactory. Its default
    # maps TP rank 0 to device 0 on *every* DP worker. Preserve vLLM placement
    # and limit the override to construction of this process's prefix engine.
    from lmcache.v1 import gpu_connector
    from lmcache.v1.gpu_connector.utils import need_gpu_interm_buffer

    from .lmcache_layout import PrefillNPUConnector, SharedPrefillNPUConnector

    connector = SharedPrefillNPUConnector if tp_size > 1 else PrefillNPUConnector

    def create(config, metadata, engine, layout_hints=None):
        # The upstream V2 base constructs its two streams via torch.cuda.
        stream = torch.cuda.Stream
        try:
            torch.cuda.Stream = torch.npu.Stream
            return connector.from_metadata(metadata, need_gpu_interm_buffer(config), device, layout_hints)
        finally:
            torch.cuda.Stream = stream

    previous = gpu_connector.CreateGPUConnector
    try:
        gpu_connector.CreateGPUConnector = create
        yield
    finally:
        gpu_connector.CreateGPUConnector = previous


def _multi_config(vllm_config):
    # The outer vLLM config must retain the PD role, endpoints and load
    # balancing settings. MultiConnector propagates the engine ID itself.
    config = copy(vllm_config)
    transfer = config.kv_transfer_config = copy(vllm_config.kv_transfer_config)
    extra = dict(transfer.kv_connector_extra_config)
    extra.pop("enable_prefill_lmcache")
    transfer.kv_connector_extra_config = {
        "connectors": [
            {
                "kv_connector": transfer.kv_connector,
                "kv_connector_module_path": transfer.kv_connector_module_path,
                "kv_role": transfer.kv_role,
                "kv_port": transfer.kv_port,
                "kv_connector_extra_config": extra,
            },
            {
                "kv_connector": "PrefillLMCacheConnector",
                "kv_connector_module_path": f"{__package__}.lmcache_adapter",
                "kv_role": "kv_both",
            },
        ]
    }
    return config


class PrefillMultiConnector(AscendMultiConnector):
    """KVAF retains admission, full-prompt delivery and ownership until ACK."""

    def __init__(self, vllm_config, role, kv_cache_config):
        device = torch.device("npu", torch.npu.current_device()) if role == KVConnectorRole.WORKER else None
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        config = _prefix_config(tp_size)
        self._shared_prefix = tp_size > 1
        with _prefill_npu_factory(device, tp_size) if device is not None else nullcontext():
            super().__init__(_multi_config(vllm_config), role, kv_cache_config)
        self.pd_connector, self._prefix = self.sub_connectors
        logger.info(
            "KVAF P local LMCache enabled: role=%s device=%s TP=%d save_only_first_rank=%s "
            "chunk_size=%d max_local_cpu_size=%s GiB/pool",
            role,
            device,
            tp_size,
            self._shared_prefix,
            config.chunk_size,
            config.max_local_cpu_size,
        )

    def start_pd_control(self):
        self.pd_connector.start_pd_control()

    def get_kv_connector_stats(self):
        # Prefill routing consumes the original flat KVAF load snapshot.
        return self.pd_connector.get_kv_connector_stats()

    def start_load_kv(self, forward_context, **kwargs):
        # Restore writes both Target and draft pages before the model's
        # forward write fences. A previous frame can still be sending them.
        destinations = self._prefix.load_destinations()
        if destinations:
            self.pd_connector.prepare_pd_cache_update(destinations)
            if self._shared_prefix:
                self._prefix.prepare_shared_load()
        super().start_load_kv(forward_context, **kwargs)
