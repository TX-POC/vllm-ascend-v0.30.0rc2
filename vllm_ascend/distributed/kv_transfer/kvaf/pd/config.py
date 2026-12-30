# SPDX-License-Identifier: Apache-2.0
"""Explicit native Connector selection is the PD feature switch."""

from dataclasses import dataclass, field

from ..config import KVAFConfig
from .initialization import validate_endpoint
from .layout import BLOCK_SIZE
from .push import DEFAULT_PUSH_WRITE_MIB

WORKER_CLASS = "vllm_ascend.distributed.kv_transfer.kvaf.pd.worker.PDKVWorker"
DEFAULT_CONTROL_BACKLOG = 128
DEFAULT_CPU_PULL_BATCH_LAYERS = 1
DEFAULT_CPU_PULL_PREPARE_DEPTH = 1
DEFAULT_CPU_PULL_RESERVE_BATCH_LAYERS = 1
DEFAULT_CPU_PUBLISH_BATCH_LAYERS = 8
MAX_CONTROL_BACKLOG = 4096
MAX_CPU_PULL_PREPARE_DEPTH = 4
MAX_PUSH_LAYERS = 8
MAX_PUSH_BATCH_SIZE = 4
MAX_TARGET_WRITE_MIB = 64
P_MTP_WIDTHS = (1, 3)
D_MTP_WIDTHS = (2, 3, 4, 5)
DECODE_PUSH_OPTIONS = (
    "optimize_push_receive",
    "optimize_push_control",
    "optimize_cpu_pull",
    "final_contribution_fast_path",
)


def validate_control_backlog(value):
    if type(value) is not int or not 1 <= value <= MAX_CONTROL_BACKLOG:
        raise ValueError(f"control_backlog must be an integer in 1..{MAX_CONTROL_BACKLOG}")


def validate_cpu_pull_batch_layers(
    layers,
    *,
    request_level_transfer,
    producer=False,
    push_contiguous_slab=False,
    optimize_cpu_pull_lane=False,
    optimize_cpu_pull_fence_elision=False,
    optimize_cpu_pull_deferred_publish=False,
):
    """A grouped READ shares one source MR and commits all its unpublished pages together."""
    if type(layers) is not int or layers not in (1, 2, 4):
        raise ValueError("cpu_pull_batch_layers must be an integer in (1, 2, 4)")
    if layers == 1:
        return
    if not request_level_transfer:
        raise ValueError("cpu_pull_batch_layers > 1 requires request_level_transfer on P and D")
    if producer:
        if not push_contiguous_slab:
            raise ValueError("cpu_pull_batch_layers > 1 requires push_contiguous_slab on P")
    elif not (optimize_cpu_pull_lane and optimize_cpu_pull_fence_elision and optimize_cpu_pull_deferred_publish):
        raise ValueError(
            "cpu_pull_batch_layers > 1 requires optimize_cpu_pull_lane, optimize_cpu_pull_fence_elision "
            "and optimize_cpu_pull_deferred_publish on D (enabled by optimize_cpu_pull_pipeline)"
        )


def validate_cpu_pull_overlap(
    fence_elision,
    lane,
    depth,
    *,
    request_level_transfer,
    optimize_cpu_pull_prepare,
    reserve_layers=DEFAULT_CPU_PULL_RESERVE_BATCH_LAYERS,
):
    for name, enabled in (("optimize_cpu_pull_fence_elision", fence_elision), ("optimize_cpu_pull_lane", lane)):
        if type(enabled) is not bool:
            raise ValueError(f"{name} must be a boolean")
        if enabled and not (request_level_transfer and optimize_cpu_pull_prepare):
            raise ValueError(f"{name} requires request_level_transfer and optimize_cpu_pull_prepare")
    if type(depth) is not int or not 1 <= depth <= MAX_CPU_PULL_PREPARE_DEPTH:
        raise ValueError(f"cpu_pull_prepare_depth must be an integer in 1..{MAX_CPU_PULL_PREPARE_DEPTH}")
    if not lane and depth != DEFAULT_CPU_PULL_PREPARE_DEPTH:
        raise ValueError("non-default cpu_pull_prepare_depth requires optimize_cpu_pull_lane")
    if type(reserve_layers) is not int or reserve_layers < 1:
        raise ValueError("cpu_pull_reserve_batch_layers must be a positive integer")
    if reserve_layers > 1 and not (lane and fence_elision):
        raise ValueError(
            "cpu_pull_reserve_batch_layers > 1 requires optimize_cpu_pull_lane and optimize_cpu_pull_fence_elision"
        )


def validate_deferred_publish(enabled, batch_layers, *, request_level_transfer, optimize_cpu_pull_publish):
    if type(enabled) is not bool:
        raise ValueError("optimize_cpu_pull_deferred_publish must be a boolean")
    if type(batch_layers) is not int or batch_layers < 1:
        raise ValueError("cpu_pull_publish_batch_layers must be a positive integer")
    if enabled and not (request_level_transfer and optimize_cpu_pull_publish):
        raise ValueError(
            "optimize_cpu_pull_deferred_publish requires request_level_transfer and optimize_cpu_pull_publish"
        )


def validate_transfer_balance(pc, option):
    if (
        pc.data_parallel_size < 2
        or pc.data_parallel_size_local != pc.data_parallel_size
        or pc.data_parallel_backend != "mp"
        or pc.data_parallel_external_lb
        or pc.data_parallel_hybrid_lb
        or pc.enable_elastic_ep
        or pc._api_process_count != 1
    ):
        raise ValueError(f"{option} requires local internal DP > 1, mp and one API server")


def _validate_push_chunk(value, *, scheduled):
    if isinstance(value, dict):
        if value.keys() != {"tokens", "layers"}:
            raise ValueError("push_chunk_min_tokens requires exactly tokens and layers")
        tokens, layers = value["tokens"], value["layers"]
        if tokens != "full" and (type(tokens) is not int or tokens <= 0 or tokens % BLOCK_SIZE):
            raise ValueError(f"push_chunk_min_tokens.tokens must be 'full' or a positive multiple of {BLOCK_SIZE}")
        if type(layers) is not int or not 1 <= layers <= MAX_PUSH_LAYERS:
            raise ValueError(f"push_chunk_min_tokens.layers must be an integer in 1..{MAX_PUSH_LAYERS}")
        if layers > 1 and not scheduled:
            raise ValueError("push_chunk_min_tokens.layers > 1 requires optimize_push_scheduler")
    elif type(value) is not int or value < 0 or value % BLOCK_SIZE:
        raise ValueError(f"push_chunk_min_tokens must be zero or a positive multiple of {BLOCK_SIZE}")


def _configure_decode_groups(values, producer, backend):
    """Expand D-only shorthand on the private config copy before validating the individual options."""
    if not producer and values.get("optimize_decode_incremental"):
        values.setdefault("optimize_decode_metadata", True)
    if not producer and values.get("optimize_mtp_multistep_graph"):
        values.setdefault("optimize_mtp_step", True)
        values.setdefault("optimize_mtp_launch", True)
    for key in ("optimize_cpu_pull_pipeline", "optimize_first_token_replay"):
        if key in values:
            if producer:
                raise ValueError(f"{key} belongs on D consumers only")
            if type(values[key]) is not bool:
                raise ValueError(f"{key} must be a boolean")
    pull = values.pop("optimize_cpu_pull_pipeline", False)
    replay = values.pop("optimize_first_token_replay", False)
    if not (pull or replay):
        return  # Keep the independent meanings of all legacy switches.

    if pull:
        # A local preset cannot negotiate a different transport with P.
        request_level = values.get("request_level_transfer", False)
        if not request_level and not (values.get("npu_hbm_push") and values.get("cross_layer_pull")):
            raise ValueError("layered optimize_cpu_pull_pipeline requires npu_hbm_push and cross_layer_pull on P and D")
        for key in DECODE_PUSH_OPTIONS:
            values.setdefault(key, True)
        values.setdefault("optimize_push_retire", True)
        values.setdefault("decode_priority_pull", True)
        values.setdefault("decode_compute_priority", True)
        values.setdefault("optimize_cpu_pull_prepare", True)
        if values["optimize_cpu_pull_prepare"]:
            values.setdefault("optimize_cpu_pull_publish", True)
            if request_level:
                values.setdefault("optimize_cpu_pull_fence_elision", True)
                values.setdefault("optimize_cpu_pull_lane", True)
                if values["optimize_cpu_pull_publish"]:
                    values.setdefault("optimize_cpu_pull_deferred_publish", True)
        if backend.resident_threshold:
            values.setdefault("optimize_resident_direct_push", True)

    if replay:
        values.setdefault("first_token_sparse_get", True)
        values.setdefault("optimize_decode_replay", True)
        if values["first_token_sparse_get"]:
            values.setdefault("optimize_replay_directory", True)
            if values["optimize_decode_replay"]:
                values.setdefault("optimize_replay_graph", True)
        if backend.resident_threshold and values.get("optimize_replay_graph"):
            values.setdefault("optimize_resident_replay_graph", True)
            if (
                values["optimize_resident_replay_graph"]
                and values.get("optimize_resident_direct_push")
                and backend.decode_backend == "li_fetch"
            ):
                values.setdefault("optimize_short_resident_replay", True)

    # In compact configurations, expand only the explicitly selected compute groups.
    if values.get("optimize_decode_metadata") and backend.resident_threshold:
        values.setdefault("optimize_decode_metadata_delta", True)
    if values.get("optimize_pd_decode_pipeline"):
        values.setdefault("optimize_decode_buffers", True)
    if values.get("optimize_mtp_pipeline"):
        values.setdefault("optimize_mtp_launch", True)
        values.setdefault("optimize_mtp_step", True)
        values.setdefault("optimize_mtp_continuity", True)
        if values.get("optimize_replay_graph"):
            values.setdefault("optimize_mtp_replay_launch", True)
    if "put_stagger_groups" in values:
        values.setdefault("optimize_put_stagger", True)


def _configure_request_transfer(values, producer):
    """Resolve the request protocol before the normal role and dependency checks."""
    for key in ("request_level_transfer", "push_contiguous_slab", "optimize_resident_direct_push"):
        if key in values and type(values[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if "optimize_resident_direct_push" in values and producer:
        raise ValueError("optimize_resident_direct_push belongs on D consumers only")
    if not producer and ("push_contiguous_slab" in values or "push_batch_size" in values):
        raise ValueError("push_contiguous_slab and push_batch_size belong on P producers only")
    if not values.get("request_level_transfer"):
        if values.get("optimize_resident_direct_push"):
            if values.get("diagnostics_requests") or values.get("verify_kv"):
                raise ValueError("optimize_resident_direct_push requires diagnostics_requests=0 and verify_kv=false")
            for key in ("npu_hbm_push", "cross_layer_pull", "optimize_push_receive", "optimize_push_control"):
                if values.setdefault(key, True) is not True:
                    raise ValueError(f"optimize_resident_direct_push requires {key}=true")
        if "push_batch_size" in values:
            raise ValueError("push_batch_size requires request_level_transfer")
        return
    if values.get("diagnostics_requests") or values.get("verify_kv"):
        raise ValueError("request_level_transfer requires diagnostics_requests=0 and verify_kv=false")
    required = ["npu_hbm_push", "cross_layer_pull"]
    if producer:
        width = values.get("push_batch_size", MAX_PUSH_BATCH_SIZE)
        if type(width) is not int or not 1 <= width <= MAX_PUSH_BATCH_SIZE:
            raise ValueError(f"push_batch_size must be an integer in 1..{MAX_PUSH_BATCH_SIZE}")
        values.setdefault("push_contiguous_slab", True)
        full = {"tokens": "full", "layers": 1}
        if values.setdefault("push_chunk_min_tokens", full) != full or values.get("optimize_push_request_plan"):
            raise ValueError("request_level_transfer requires full, layers=1 and optimize_push_request_plan=false")
        required.extend(
            (
                "optimize_push_dispatch",
                "optimize_push_pipeline",
                "optimize_push_scheduler",
                "optimize_push_completion",
                "push_after_prefill",
                "optimize_push_batch_write",
            )
        )
        values.setdefault("optimize_push_window", width > 2)
    else:
        required.extend(DECODE_PUSH_OPTIONS)
    for key in required:
        if values.setdefault(key, True) is not True:
            raise ValueError(f"request_level_transfer requires {key}=true")


@dataclass(frozen=True)
class PDConfig:
    decode_endpoints: tuple[str, ...] = ()
    cpu_eids: dict[str, str] = field(default_factory=dict)
    npu_eids: dict[str, str] = field(default_factory=dict)
    timeout: float = 120.0
    initialization_coordinator: str = ""  # Empty disables cross-host initialization admission.
    source_tp0_only: bool = False  # Temporary single-source transport; model TP remains unchanged.
    diagnostics_requests: int = 0
    verify_kv: bool = False
    control_backlog: int = DEFAULT_CONTROL_BACKLOG  # D listener queue, not an RPC concurrency limit.
    final_contribution_fast_path: bool = False
    cross_layer_pull: bool = False
    decode_priority_pull: bool = False
    first_token_sparse_get: bool = False
    npu_hbm_push: bool = False
    npu_hbm_push_mtp_host_sync: bool = False
    optimize_decode_replay: bool = False
    optimize_replay_graph: bool = False
    optimize_resident_replay_graph: bool = False
    optimize_replay_directory: bool = False
    optimize_push_receive: bool = False
    optimize_push_retire: bool = False
    optimize_mtp_step: bool = False
    decode_compute_priority: bool = False
    decode_lock_log_interval: int = 0
    optimize_push_control: bool = False
    optimize_mtp_launch: bool = False
    optimize_cpu_pull: bool = False
    optimize_cpu_pull_prepare: bool = False
    optimize_push_dispatch: bool = False
    push_chunk_min_tokens: int | dict[str, int | str] = 0
    optimize_source_reuse: bool = False
    optimize_idle_source_reuse: bool = False
    optimize_push_pipeline: bool = False
    optimize_push_scheduler: bool = False
    optimize_push_completion: bool = False
    optimize_push_window: bool = False
    push_target_write_mib: int = DEFAULT_PUSH_WRITE_MIB
    optimize_decode_metadata: bool = False
    optimize_pd_decode_pipeline: bool = False
    optimize_push_request_plan: bool = False
    optimize_cpu_pull_publish: bool = False
    optimize_mtp_replay_launch: bool = False
    optimize_mtp_continuity: bool = False
    optimize_decode_buffers: bool = False
    optimize_push_batch_write: bool = False
    push_after_prefill: bool = False
    request_level_transfer: bool = False
    enable_prefill_lmcache: bool = False
    optimize_request_completion_queue: bool = False
    optimize_prefill_transfer_balance: bool = False
    push_contiguous_slab: bool = False
    push_batch_size: int = MAX_PUSH_BATCH_SIZE
    push_backend: str = "aiv"
    optimize_cpu_pull_deferred_publish: bool = False
    cpu_pull_publish_batch_layers: int = DEFAULT_CPU_PUBLISH_BATCH_LAYERS
    optimize_cpu_pull_fence_elision: bool = False
    optimize_cpu_pull_lane: bool = False
    cpu_pull_prepare_depth: int = DEFAULT_CPU_PULL_PREPARE_DEPTH
    cpu_pull_reserve_batch_layers: int = DEFAULT_CPU_PULL_RESERVE_BATCH_LAYERS
    optimize_resident_direct_push: bool = False
    optimize_pd_recovery_get: bool = False
    optimize_replay_tail_push: bool = False
    optimize_decode_metadata_delta: bool = False
    optimize_short_resident_replay: bool = False
    optimize_put_stagger: bool = False
    put_stagger_groups: int = 4
    optimize_decode_transfer_balance: bool = False
    optimize_mtp_pipeline: bool = False
    cpu_pull_batch_layers: int = DEFAULT_CPU_PULL_BATCH_LAYERS
    optimize_push_address: bool = False
    request_transfer_group_layers: int = 0
    optimize_mtp_multistep_graph: bool = False
    optimize_decode_incremental: bool = False
    optimize_decode_retire: bool = False
    cpu_pull_decode_budget_mib: int = 0

    def eids(self, physical_device_id):
        key = str(physical_device_id)
        return self.cpu_eids.get(key, ""), self.npu_eids.get(key, "")

    @classmethod
    def from_vllm(cls, config):
        transfer = config.kv_transfer_config
        if transfer is None or transfer.kv_connector != "PDKVoffloadConnector":
            raise ValueError("select PDKVoffloadConnector explicitly before loading its Worker")
        values = dict(transfer.kv_connector_extra_config)
        backend = KVAFConfig.from_vllm_config(config)
        _configure_decode_groups(values, transfer.is_kv_producer, backend)
        unknown = values.keys() - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValueError(f"unknown PDKVoffloadConnector settings: {sorted(unknown)}")
        _configure_request_transfer(values, transfer.is_kv_producer)
        if "decode_endpoints" in values:
            values["decode_endpoints"] = tuple(values["decode_endpoints"])
        result = cls(**values)
        if type(result.enable_prefill_lmcache) is not bool:
            raise ValueError("enable_prefill_lmcache must be a boolean")
        if result.enable_prefill_lmcache:
            if transfer.kv_role != "kv_producer" or not config.cache_config.enable_prefix_caching:
                raise ValueError("enable_prefill_lmcache requires a P producer with --enable-prefix-caching")
            if (
                config.cache_config.block_size != BLOCK_SIZE
                or config.cache_config.cache_dtype != "fp8"
                or config.attention_config.indexer_kv_dtype != "fp8"
            ):
                raise ValueError(f"enable_prefill_lmcache requires block_size={BLOCK_SIZE} and fp8 main and indexer KV")
        validate_control_backlog(result.control_backlog)
        if "control_backlog" in values and transfer.is_kv_producer:
            raise ValueError("control_backlog belongs on D consumers only")
        if type(result.final_contribution_fast_path) is not bool:
            raise ValueError("final_contribution_fast_path must be a boolean")
        if "final_contribution_fast_path" in values and transfer.is_kv_producer:
            raise ValueError("final_contribution_fast_path belongs on D consumers only")
        if type(result.cross_layer_pull) is not bool:
            raise ValueError("cross_layer_pull must be a boolean")
        if type(result.npu_hbm_push) is not bool:
            raise ValueError("npu_hbm_push must be a boolean on both P and D")
        if "push_backend" in values:
            if not (transfer.is_kv_producer and result.npu_hbm_push):
                raise ValueError("push_backend requires npu_hbm_push on the P producer")
            if result.push_backend not in ("aiv", "aicpu"):
                raise ValueError("push_backend must be aiv or aicpu")
        if "push_target_write_mib" in values:
            if not (transfer.is_kv_producer and result.npu_hbm_push):
                raise ValueError("push_target_write_mib requires npu_hbm_push on the P producer")
            limit = result.push_target_write_mib
            if type(limit) is not int or not 1 <= limit <= MAX_TARGET_WRITE_MIB:
                raise ValueError(f"push_target_write_mib must be an integer in 1..{MAX_TARGET_WRITE_MIB}")
        if type(result.npu_hbm_push_mtp_host_sync) is not bool:
            raise ValueError("npu_hbm_push_mtp_host_sync must be a boolean")
        if result.npu_hbm_push_mtp_host_sync and not (transfer.is_kv_producer and result.npu_hbm_push):
            raise ValueError("npu_hbm_push_mtp_host_sync requires npu_hbm_push on the P producer")
        if type(result.decode_priority_pull) is not bool:
            raise ValueError("decode_priority_pull must be a boolean")
        if "decode_priority_pull" in values and transfer.is_kv_producer:
            raise ValueError("decode_priority_pull belongs on D consumers only")
        if result.decode_priority_pull and not (result.cross_layer_pull or result.npu_hbm_push):
            raise ValueError("decode_priority_pull requires cross_layer_pull or npu_hbm_push")
        if type(result.optimize_mtp_step) is not bool:
            raise ValueError("optimize_mtp_step must be a boolean")
        if "optimize_mtp_step" in values and transfer.is_kv_producer:
            raise ValueError("optimize_mtp_step belongs on D consumers only")
        if type(result.optimize_mtp_launch) is not bool:
            raise ValueError("optimize_mtp_launch must be a boolean")
        if "optimize_mtp_launch" in values and transfer.is_kv_producer:
            raise ValueError("optimize_mtp_launch belongs on D consumers only")
        if type(result.first_token_sparse_get) is not bool:
            raise ValueError("first_token_sparse_get must be a boolean")
        if "first_token_sparse_get" in values and transfer.is_kv_producer:
            raise ValueError("first_token_sparse_get belongs on D consumers only")
        if type(result.optimize_decode_replay) is not bool:
            raise ValueError("optimize_decode_replay must be a boolean")
        if "optimize_decode_replay" in values and transfer.is_kv_producer:
            raise ValueError("optimize_decode_replay belongs on D consumers only")
        if type(result.optimize_replay_graph) is not bool:
            raise ValueError("optimize_replay_graph must be a boolean")
        if "optimize_replay_graph" in values and transfer.is_kv_producer:
            raise ValueError("optimize_replay_graph belongs on D consumers only")
        if result.optimize_replay_graph and not (result.first_token_sparse_get and result.optimize_decode_replay):
            raise ValueError("optimize_replay_graph requires first_token_sparse_get and optimize_decode_replay")
        if type(result.optimize_push_receive) is not bool:
            raise ValueError("optimize_push_receive must be a boolean")
        if "optimize_push_receive" in values and transfer.is_kv_producer:
            raise ValueError("optimize_push_receive belongs on D consumers only")
        if result.optimize_push_receive and not (result.npu_hbm_push and result.cross_layer_pull):
            raise ValueError("optimize_push_receive requires npu_hbm_push and cross_layer_pull")
        for option in (
            "optimize_resident_replay_graph",
            "optimize_replay_directory",
            "optimize_pd_recovery_get",
            "optimize_replay_tail_push",
            "optimize_push_retire",
            "optimize_decode_retire",
            "optimize_decode_incremental",
            "optimize_mtp_multistep_graph",
            "optimize_decode_metadata",
            "optimize_decode_metadata_delta",
            "optimize_short_resident_replay",
            "optimize_put_stagger",
            "optimize_decode_transfer_balance",
            "optimize_mtp_pipeline",
            "optimize_pd_decode_pipeline",
            "optimize_cpu_pull_publish",
            "optimize_mtp_replay_launch",
            "optimize_mtp_continuity",
            "optimize_decode_buffers",
        ):
            if type(getattr(result, option)) is not bool:
                raise ValueError(f"{option} must be a boolean")
            if option in values and transfer.is_kv_producer:
                raise ValueError(f"{option} belongs on D consumers only")
        if result.optimize_mtp_pipeline and not result.optimize_mtp_launch:
            raise ValueError("optimize_mtp_pipeline requires optimize_mtp_launch")
        if result.optimize_mtp_multistep_graph and not (result.optimize_mtp_step and result.optimize_mtp_launch):
            raise ValueError("optimize_mtp_multistep_graph requires optimize_mtp_step and optimize_mtp_launch")
        if result.optimize_decode_incremental and not result.optimize_decode_metadata:
            raise ValueError("optimize_decode_incremental requires optimize_decode_metadata")
        if "put_stagger_groups" in values and transfer.is_kv_producer:
            raise ValueError("put_stagger_groups belongs on D consumers only")
        if type(result.put_stagger_groups) is not int or result.put_stagger_groups < 1:
            raise ValueError("put_stagger_groups must be a positive integer")
        if result.optimize_mtp_replay_launch and not (result.optimize_mtp_launch and result.optimize_replay_graph):
            raise ValueError("optimize_mtp_replay_launch requires optimize_mtp_launch and optimize_replay_graph")
        if result.optimize_replay_directory and not result.first_token_sparse_get:
            raise ValueError("optimize_replay_directory requires first_token_sparse_get")
        if result.optimize_replay_tail_push and not result.npu_hbm_push:
            raise ValueError("optimize_replay_tail_push requires npu_hbm_push")
        if result.optimize_push_retire and not (result.optimize_push_receive and result.final_contribution_fast_path):
            raise ValueError("optimize_push_retire requires optimize_push_receive and final_contribution_fast_path")
        if type(result.optimize_cpu_pull) is not bool:
            raise ValueError("optimize_cpu_pull must be a boolean")
        if "optimize_cpu_pull" in values and transfer.is_kv_producer:
            raise ValueError("optimize_cpu_pull belongs on D consumers only")
        if result.optimize_cpu_pull and not result.optimize_push_receive:
            raise ValueError("optimize_cpu_pull requires optimize_push_receive")
        if "cpu_pull_decode_budget_mib" in values and transfer.is_kv_producer:
            raise ValueError("cpu_pull_decode_budget_mib belongs on D consumers only")
        if type(result.cpu_pull_decode_budget_mib) is not int or result.cpu_pull_decode_budget_mib < 0:
            raise ValueError("cpu_pull_decode_budget_mib must be a non-negative integer")
        if result.cpu_pull_decode_budget_mib and not result.optimize_cpu_pull:
            raise ValueError("cpu_pull_decode_budget_mib requires optimize_cpu_pull")
        if type(result.optimize_push_dispatch) is not bool:
            raise ValueError("optimize_push_dispatch must be a boolean")
        if type(result.optimize_source_reuse) is not bool:
            raise ValueError("optimize_source_reuse must be a boolean")
        if "optimize_source_reuse" in values and not transfer.is_kv_producer:
            raise ValueError("optimize_source_reuse belongs on P producers only")
        if result.optimize_source_reuse and not (result.npu_hbm_push and result.cross_layer_pull):
            raise ValueError("optimize_source_reuse requires npu_hbm_push and cross_layer_pull")
        for option, prerequisite in (
            ("optimize_idle_source_reuse", "optimize_source_reuse"),
            ("optimize_push_pipeline", "optimize_push_dispatch"),
            ("optimize_push_scheduler", "optimize_push_pipeline"),
            ("optimize_push_completion", "optimize_push_scheduler"),
            ("optimize_push_window", "optimize_push_scheduler"),
            ("optimize_push_request_plan", "optimize_push_scheduler"),
            ("optimize_push_batch_write", "optimize_push_scheduler"),
            ("push_after_prefill", "optimize_push_scheduler"),
            ("optimize_request_completion_queue", "request_level_transfer"),
            ("optimize_push_address", "request_level_transfer"),
            ("optimize_prefill_transfer_balance", "request_level_transfer"),
        ):
            if option in values and not transfer.is_kv_producer:
                raise ValueError(f"{option} belongs on P producers only")
            if type(getattr(result, option)) is not bool:
                raise ValueError(f"{option} must be a boolean")
            if getattr(result, option) and not getattr(result, prerequisite):
                raise ValueError(f"{option} requires {prerequisite}")
        if "request_transfer_group_layers" in values and not transfer.is_kv_producer:
            raise ValueError("request_transfer_group_layers belongs on P producers only")
        width = result.request_transfer_group_layers
        if type(width) is not int or width < 0:
            raise ValueError("request_transfer_group_layers must be a non-negative integer")
        if width and not result.request_level_transfer:
            raise ValueError("request_transfer_group_layers requires request_level_transfer")
        minimum = result.push_chunk_min_tokens
        _validate_push_chunk(minimum, scheduled=result.optimize_push_scheduler)
        if not isinstance(minimum, dict) or minimum["tokens"] != "full":
            for option in ("optimize_push_request_plan", "push_after_prefill"):
                if getattr(result, option):
                    raise ValueError(f"{option} requires push_chunk_min_tokens.tokens='full'")
        if not transfer.is_kv_producer and ("optimize_push_dispatch" in values or "push_chunk_min_tokens" in values):
            raise ValueError("optimize_push_dispatch and push_chunk_min_tokens belong on P producers only")
        if (result.optimize_push_dispatch or minimum) and not (result.npu_hbm_push and result.cross_layer_pull):
            raise ValueError(
                "optimize_push_dispatch and push_chunk_min_tokens require npu_hbm_push and cross_layer_pull"
            )
        if type(result.decode_compute_priority) is not bool:
            raise ValueError("decode_compute_priority must be a boolean")
        if type(result.decode_lock_log_interval) is not int or result.decode_lock_log_interval < 0:
            raise ValueError("decode_lock_log_interval must be a non-negative integer")
        if transfer.is_kv_producer and ("decode_compute_priority" in values or "decode_lock_log_interval" in values):
            raise ValueError("decode_compute_priority and decode_lock_log_interval belong on D consumers only")
        if result.decode_compute_priority and not (result.npu_hbm_push and result.cross_layer_pull):
            raise ValueError("decode_compute_priority requires npu_hbm_push and cross_layer_pull")
        if type(result.optimize_cpu_pull_prepare) is not bool:
            raise ValueError("optimize_cpu_pull_prepare must be a boolean")
        if "optimize_cpu_pull_prepare" in values and transfer.is_kv_producer:
            raise ValueError("optimize_cpu_pull_prepare belongs on D consumers only")
        if result.optimize_cpu_pull_prepare and not (result.optimize_cpu_pull and result.decode_compute_priority):
            raise ValueError("optimize_cpu_pull_prepare requires optimize_cpu_pull and decode_compute_priority")
        if transfer.is_kv_producer:
            for option in (
                "optimize_cpu_pull_fence_elision",
                "optimize_cpu_pull_lane",
                "cpu_pull_prepare_depth",
                "cpu_pull_reserve_batch_layers",
            ):
                if option in values:
                    raise ValueError(f"{option} belongs on D consumers only")
        validate_cpu_pull_overlap(
            result.optimize_cpu_pull_fence_elision,
            result.optimize_cpu_pull_lane,
            result.cpu_pull_prepare_depth,
            reserve_layers=result.cpu_pull_reserve_batch_layers,
            request_level_transfer=result.request_level_transfer,
            optimize_cpu_pull_prepare=result.optimize_cpu_pull_prepare,
        )
        if result.optimize_cpu_pull_publish and not result.optimize_cpu_pull_prepare:
            raise ValueError("optimize_cpu_pull_publish requires optimize_cpu_pull_prepare")
        if transfer.is_kv_producer and (
            "optimize_cpu_pull_deferred_publish" in values or "cpu_pull_publish_batch_layers" in values
        ):
            raise ValueError(
                "optimize_cpu_pull_deferred_publish and cpu_pull_publish_batch_layers belong on D consumers only"
            )
        validate_deferred_publish(
            result.optimize_cpu_pull_deferred_publish,
            result.cpu_pull_publish_batch_layers,
            request_level_transfer=result.request_level_transfer,
            optimize_cpu_pull_publish=result.optimize_cpu_pull_publish,
        )
        validate_cpu_pull_batch_layers(
            result.cpu_pull_batch_layers,
            request_level_transfer=result.request_level_transfer,
            producer=transfer.is_kv_producer,
            push_contiguous_slab=result.push_contiguous_slab,
            optimize_cpu_pull_lane=result.optimize_cpu_pull_lane,
            optimize_cpu_pull_fence_elision=result.optimize_cpu_pull_fence_elision,
            optimize_cpu_pull_deferred_publish=result.optimize_cpu_pull_deferred_publish,
        )
        if type(result.optimize_push_control) is not bool:
            raise ValueError("optimize_push_control must be a boolean")
        if "optimize_push_control" in values and transfer.is_kv_producer:
            raise ValueError("optimize_push_control belongs on D consumers only")
        if result.optimize_push_control and not (result.npu_hbm_push and result.cross_layer_pull):
            raise ValueError("optimize_push_control requires npu_hbm_push and cross_layer_pull")
        if type(result.source_tp0_only) is not bool:
            raise ValueError("source_tp0_only must be a boolean")
        if not isinstance(result.initialization_coordinator, str):
            raise ValueError("initialization_coordinator must be an empty string or host:port")
        if result.initialization_coordinator:
            validate_endpoint(result.initialization_coordinator)
            if transfer.is_kv_producer:
                raise ValueError("initialization_coordinator belongs on D consumers only")
        if type(result.diagnostics_requests) is not int or not 0 <= result.diagnostics_requests <= 16:
            raise ValueError("diagnostics_requests must be an integer in 0..16 (0 disables diagnostics)")
        if type(result.verify_kv) is not bool or result.verify_kv and not result.diagnostics_requests:
            raise ValueError("verify_kv requires diagnostics_requests > 0 and a boolean value")
        for routes in (result.cpu_eids, result.npu_eids):
            if not isinstance(routes, dict) or any(
                not isinstance(key, str)
                or not key.isdecimal()
                or str(int(key)) != key
                or not isinstance(value, str)
                or len(value) != 32
                or any(char not in "0123456789abcdefABCDEF" for char in value)
                for key, value in routes.items()
            ):
                raise ValueError("CPU/NPU EID maps require physical NPU ID keys and 32 hex digits per EID")
        if type(result.timeout) not in (int, float) or not 1 <= result.timeout <= 3600:
            raise ValueError("PD timeout must be in 1..3600 seconds")
        if len(set(result.decode_endpoints)) != len(result.decode_endpoints):
            raise ValueError("duplicate D control endpoints")
        for address in result.decode_endpoints:
            host, separator, port = address.rpartition(":")
            if not separator or not host or not port.isdecimal() or not 0 < int(port) < 65536:
                raise ValueError("D endpoints must be reachable host:port strings")
        if transfer.is_kv_producer and not result.decode_endpoints:
            raise ValueError("P must configure all D worker control endpoints for full-mesh registration")
        pc = config.parallel_config
        if result.optimize_prefill_transfer_balance:
            validate_transfer_balance(pc, "optimize_prefill_transfer_balance")
        if result.optimize_decode_transfer_balance:
            validate_transfer_balance(pc, "optimize_decode_transfer_balance")
        if pc.worker_cls != WORKER_CLASS:
            raise ValueError(f"PD KVAF requires --worker-cls {WORKER_CLASS}")
        if not backend.build_dir.strip() or backend.enabled == transfer.is_kv_producer:
            raise ValueError("configure kvaf_config.build_dir on P/D, enabled=false on P and enabled=true on D")
        if backend.decode_backend == "li_fetch" and transfer.is_kv_producer:
            raise ValueError("LIFetchV2 belongs on D consumers only")
        if result.optimize_pd_recovery_get and backend.decode_backend != "li_fetch":
            raise ValueError("optimize_pd_recovery_get requires kvaf_config.decode_backend=li_fetch")
        if result.optimize_decode_metadata_delta and not (
            result.optimize_decode_metadata and backend.resident_threshold
        ):
            raise ValueError(
                "optimize_decode_metadata_delta requires optimize_decode_metadata and positive resident_threshold"
            )
        if result.optimize_put_stagger:
            if result.put_stagger_groups > backend.put_interval_steps:
                raise ValueError("put_stagger_groups cannot exceed kvaf_config.put_interval_steps")
            if backend.verify_put:
                raise ValueError("optimize_put_stagger requires kvaf_config.verify_put=false")
        if transfer.is_kv_producer and (
            backend.main_transport not in (None, "aiv_direct") or backend.autotune_backends is not None
        ):
            raise ValueError("BatchGet backend selection belongs on D consumers only")
        if backend.dual_runtime or backend.physical_group_size != 1:
            raise ValueError("PD KVAF requires per-layer DDR (physical_group_size=1, dual_runtime=false)")
        if backend.hbm_group_size == 4 and transfer.is_kv_producer:
            raise ValueError("hbm_group_size=4 belongs on D consumers only")
        if (backend.resident_threshold or backend.decode_index_share_group_size > 1) and transfer.is_kv_producer:
            raise ValueError("KVAF residency and Decode layer prefetch belong on D consumers only")
        if backend.resident_threshold and not backend.logical_history_to_target_ratio:
            raise ValueError("PD residency requires a positive logical_history_to_target_ratio")
        if result.optimize_resident_direct_push and not backend.resident_threshold:
            raise ValueError("optimize_resident_direct_push requires a positive kvaf_config.resident_threshold")
        if result.optimize_resident_replay_graph and not (result.optimize_replay_graph and backend.resident_threshold):
            raise ValueError(
                "optimize_resident_replay_graph requires optimize_replay_graph and positive resident_threshold"
            )
        if result.optimize_short_resident_replay and not (
            result.optimize_resident_replay_graph
            and result.optimize_resident_direct_push
            and backend.decode_backend == "li_fetch"
        ):
            raise ValueError(
                "optimize_short_resident_replay requires optimize_resident_replay_graph, "
                "optimize_resident_direct_push and kvaf_config.decode_backend=li_fetch"
            )
        if backend.npu_core_count * backend.jettys_per_core > 4:
            raise ValueError("PD NPU raw Pull supports at most four Jettys per source connection")
        if any(
            getattr(pc, name) != 1
            for name in ("pipeline_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size")
        ):
            raise ValueError("PD KVAF requires PP=PCP=DCP=1")
        if result.source_tp0_only:
            additional = config.additional_config or {}
            if config.model_config.hf_config.model_type != "glm_moe_dsa":
                raise ValueError("source_tp0_only currently requires the GLM DSA model")
            if not transfer.is_kv_producer and pc.tensor_parallel_size != 1:
                raise ValueError("source_tp0_only currently requires D TP=1")
            if additional.get("enable_dsa_cp", False) or additional.get("c8_enable_reshape_optim", True) is not False:
                raise ValueError("source_tp0_only requires enable_dsa_cp=false and c8_enable_reshape_optim=false")
            if config.cache_config.cache_dtype != "fp8" or config.attention_config.indexer_kv_dtype != "fp8":
                raise ValueError("source_tp0_only currently requires fp8 main KV and indexer KV")
        speculative = config.speculative_config
        mtp_widths = P_MTP_WIDTHS if transfer.is_kv_producer else D_MTP_WIDTHS
        if (
            speculative is None
            or type(speculative.num_speculative_tokens) is not int
            or speculative.num_speculative_tokens not in mtp_widths
            or speculative.method not in ("mtp", "deepseek_mtp")
        ):
            role = "P" if transfer.is_kv_producer else "D"
            raise ValueError(f"PD KVAF requires native MTP on {role} with num_speculative_tokens in {mtp_widths}")
        if result.optimize_replay_graph and (
            config.model_config.hf_config.model_type != "glm_moe_dsa"
            or config.model_config.is_hybrid
            or (config.additional_config or {}).get("enable_dsa_cp", False)
        ):
            raise ValueError("optimize_replay_graph requires non-hybrid GLM DSA without DSA CP")
        if result.optimize_mtp_launch and (
            config.model_config.hf_config.model_type != "glm_moe_dsa"
            or not config.scheduler_config.async_scheduling
            or speculative.disable_padded_drafter_batch
            or (config.additional_config or {}).get("enable_dsa_cp", False)
        ):
            raise ValueError("optimize_mtp_launch requires GLM DSA, async scheduling, padded MTP and no DSA CP")
        if backend.decode_backend == "li_fetch":
            if speculative.num_speculative_tokens > 3:
                raise ValueError("LIFetchV2 supports at most four queries per request (D MTP2 or MTP3)")
            if config.scheduler_config.max_num_seqs > 32 or backend.max_hot_tokens > 65536:
                raise ValueError("LIFetchV2 requires max_num_seqs <= 32 and hot_tokens <= 65536")
            if config.cache_config.cache_dtype != "fp8" or config.attention_config.indexer_kv_dtype != "fp8":
                raise ValueError("LIFetchV2 requires fp8 main KV and indexer KV")
            if getattr(config.model_config.hf_text_config, "index_n_heads", None) != 32:
                raise ValueError("LIFetchV2 requires 32 index heads")
        if config.cache_config.enable_prefix_caching or result.optimize_source_reuse:
            if not transfer.is_kv_producer:
                raise ValueError("disable native D prefix caching for PD KVAF")
            additional = config.additional_config or {}
            if (
                config.model_config.hf_config.model_type != "glm_moe_dsa"
                or config.model_config.is_hybrid
                or speculative.num_speculative_tokens != 1
                or speculative.enforce_eager is not True
                or additional.get("enable_dsa_cp", False)
                or additional.get("c8_enable_reshape_optim", True) is not False
            ):
                raise ValueError(
                    "PD P prefix caching or optimize_source_reuse requires GLM DSA with eager MTP1, "
                    "enable_dsa_cp=false and c8_enable_reshape_optim=false"
                )
        if result.enable_prefill_lmcache and pc.tensor_parallel_size > 1:
            # LMCache-Ascend uses the worker ID both as TP rank and local NPU index.
            if pc.data_parallel_size != 1 or pc.nnodes != 1:
                raise ValueError("Shared LMCache prefix requires a single-node P with DP=1")
            if not config.model_config.use_mla:
                raise ValueError("Shared LMCache prefix requires replicated MLA KV")
            if speculative.draft_tensor_parallel_size != pc.tensor_parallel_size:
                raise ValueError("Shared LMCache prefix requires the same TP size for Target and MTP")
        if transfer.kv_role not in ("kv_producer", "kv_consumer"):
            raise ValueError("PD KVAF requires a distinct producer or consumer role")
        return result
