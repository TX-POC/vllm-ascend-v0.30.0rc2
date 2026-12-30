#!/usr/bin/env bash
# Run inside the container after install_vllm_in_container.sh.
# Usage: bash scripts/start_vllm_server.sh [--kvip-root KVIP_CHECKOUT] [--mla-prolog-v3-opt | --no-mla-prolog-v3-opt]

# ---- Editable configuration (GLM-5.3 TP1 / DP8 with KVAF) ----
model_path="/home/models/GLM-5.3-w4a4c8-mxfp4"
served_model_name="glm"
host="0.0.0.0"
port=8080
nic_name="enp34s0f1"
local_ip="141.62.38.12"
device_ids="0,1,2,3,4,5,6,7"
tensor_parallel_size=1
routed_experts=0 # 0: full model; positive: retain the first N routed experts per MoE layer (GLM only).
data_parallel_size=8
data_parallel_size_local=8
data_parallel_address="$local_ip"
data_parallel_rpc_port=13389
max_num_seqs=24
max_model_len=131072
max_num_batched_tokens=4096
gpu_memory_utilization=0.95
hccl_buffsize=400
# ---- DeepGEMM MegaMoE (optional, default off) ----
enable_dg_megamoe=false # true: route MegaMoE to DeepGEMM (w4a4 quant weights only); also sets enable_fused_mc2=2
dg_megamoe_low_latency=1 # 1=低时延 kernel(默认, ≤4096 token/rank); 0=高吞吐 kernel; adaptive=按本步 token 数自动切; auto=PD分离规则(单机恒高吞吐)
dg_megamoe_mma_type=fp4xfp4 # fp4xfp4=W4A4(默认, FP4激活xFP4权重, 需 W4A4 版 DeepGEMM: 设 VLLM_ASCEND_DG_MEGAMOE_DIR); fp8xfp4=W4A8
enable_dsa_cp=false # true or false: DSA context parallelism.
enable_mla_prolog_v3_opt=false # Opt in with --mla-prolog-v3-opt for one launch.
kvaf_enabled=true # Target hot decode + transient prefill + DDR prefix cache.
kvaf_cpu_address="127.0.0.1:28999"
kvaf_cpu_addresses='{
  "0":"127.0.0.1:28880",
  "1":"127.0.0.1:28881",
  "2":"127.0.0.1:28882",
  "3":"127.0.0.1:28883",
  "4":"127.0.0.1:28884",
  "5":"127.0.0.1:28885",
  "6":"127.0.0.1:28886",
  "7":"127.0.0.1:28887"
}' # JSON: physical NPU ID -> host:port; unlisted cards use kvaf_cpu_address.
kvip_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/third_party/KVIP"
kvaf_build_dir=""
kvaf_ddr_size_gb=160 # GiB per NPU worker.
kvaf_decode_backend=batch_get # batch_get (native LI/LIDU/Get) or li_fetch (LIFetchV2).
# batch_get: auto, aiv_direct, ubmem_direct, aicpu_gather, aicpu_scatter,
#            aiv_gather, aiv_scatter, aiv_gather_scatter.
# li_fetch: auto, aiv_direct, aiv_gather (2 Fetch AIVs). +1 followers use aicpu_gather.
kvaf_transport_backend=auto
# Empty selects all backends for the decode path. Example subset: "aiv_direct,aiv_gather".
kvaf_autotune_backends=""
kvaf_startup_reserve_mib=4096 # Extra graph startup headroom per NPU, in MiB.
kvaf_profile_runtime=false # Requires a fixed transport backend, e.g. aiv_direct.
kvaf_logical_history_to_target_ratio=5 # Logical history tokens per Target HBM token slot.
kvaf_resident_threshold=32768 # Mixed resident/offload Decode threshold in tokens.
# Scalar or one value per Index owner in model order, excluding ABC.
kvaf_hot_tokens=16384
# Suggested GLM-5.3 profile with the same Target budget as 11264 per layer:
# kvaf_hot_tokens='[11264,11264,8192,11264,11264,8192,8192,16384,11264,11264,11264,11264,11264,8192,11264,11264,11264,16384,11264,8192,16384]'
kvaf_put_interval_steps=32 # One shared decode Put window across requests.
kvaf_put_overlap_steps=8 # Extra ABC space for forward/Put overlap; wait only before reuse.
kvaf_decode_prefetch_next_layer=true # +1 decode prefetch on follower layers.
kvaf_verify_put=false # Validation: read back the first prefill/decode block per worker and compare bytes.
profiler_enabled=true # Configure on-demand /start_profile and /stop_profile; does not start capture.
profiler_dir="$PWD/profiling/$(date +%Y%m%d_%H%M%S)"
# ---- End configuration ----

if [[ "${1:-}" == --print-kvaf-cpu-plan ]]; then
    exec python3 - "$kvaf_enabled" "$device_ids" "$tensor_parallel_size" "$data_parallel_size_local" \
        "$kvaf_cpu_address" "$kvaf_cpu_addresses" "$kvaf_ddr_size_gb" "$kvaf_decode_prefetch_next_layer" \
        "$kvaf_transport_backend" "$kvaf_decode_backend" "$local_ip" "$max_num_seqs" <<'PY_PLAN'
import json
import sys

enabled, devices, tp, dp, default, overrides, ddr, plus_one, backend, decode, local_ip, batch = sys.argv[1:]
devices = [str(int(device)) for device in devices.split(",")]
if enabled != "true" or len(devices) != int(tp) * int(dp) or len(set(devices)) != len(devices):
    sys.exit("CPU planning requires KVAF enabled and one visible device per local worker")
routes = json.loads(overrides)
for device in devices:
    host, _, port = routes.get(device, default).rpartition(":")
    if host not in {"localhost", "127.0.0.1", "::1", "[::1]", local_ip}:
        sys.exit(f"NPU {device}: CPU route {host}:{port} is outside this host's service plan")
    if not port.isdecimal() or not 28880 <= int(port) <= 28887:
        sys.exit(f"NPU {device}: CPU port {port} is outside the managed range 28880–28887")
    print(port, ddr, plus_one, backend, decode, batch)
PY_PLAN
fi

# Use the container shell's CANN/ATB environment, as in the verified launch.
set -euo pipefail
while (( $# )); do
    if [[ "$1" == --mla-prolog-v3-opt ]]; then
        enable_mla_prolog_v3_opt=true
        shift
    elif [[ "$1" == --no-mla-prolog-v3-opt ]]; then
        enable_mla_prolog_v3_opt=false
        shift
    elif [[ "$1" == --kvip-root && $# -ge 2 && -f "$2/scripts/env.sh" ]]; then
        kvip_root="$(cd "$2" && pwd)"
        shift 2
    else
        echo "Usage: bash scripts/start_vllm_server.sh [--kvip-root KVIP_CHECKOUT] [--mla-prolog-v3-opt | --no-mla-prolog-v3-opt]" >&2
        exit 2
    fi
done
if [[ "$kvaf_enabled" == true ]]; then
    source "$kvip_root/scripts/env.sh"
    kvaf_build_dir="$(dirname "$(dirname "$KVAF_BATCH_GET_KERNEL")")"
fi

# Only this service process drops proxies; container installs can still use them.
unset http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ftp_proxy FTP_PROXY all_proxy ALL_PROXY

if [[ ! -d "$model_path" ]]; then
    printf 'Model directory not found: %s\nCheck model_path and the container volume mounts.\n' "$model_path" >&2
    exit 1
fi

export ASCEND_PROCESS_LOG_PATH="$PWD/$(date +%Y%m%d_%H%M%S)/plog"
export ASCEND_GLOBAL_LOG_LEVEL=3
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
mkdir -p "$ASCEND_PROCESS_LOG_PATH" "$PROMETHEUS_MULTIPROC_DIR"

export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
export ASCEND_RT_VISIBLE_DEVICES="$device_ids"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_IF_IP="$local_ip"
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=100
export HCCL_BUFFSIZE="$hccl_buffsize"
export HCCL_OP_EXPANSION_MODE="AIV"
export VLLM_ASCEND_ENABLE_FLASHCOMM1=0
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1
export VLLM_ASCEND_ENABLE_GLM53_HYBRID="${VLLM_ASCEND_ENABLE_GLM53_HYBRID:-0}"
export VLLM_ASCEND_GLM53_ALLOW_MTP="${VLLM_ASCEND_GLM53_ALLOW_MTP:-0}"
# DeepGEMM MegaMoE switch (adapter lives in vllm_ascend/ops/fused_moe/dg_mega_moe.py)
if [[ "$enable_dg_megamoe" == true ]]; then
    export VLLM_ASCEND_ENABLE_DG_MEGAMOE=1
    export VLLM_ASCEND_DG_MEGAMOE_LOW_LATENCY="$dg_megamoe_low_latency"
    export VLLM_ASCEND_DG_MEGAMOE_MMA_TYPE="$dg_megamoe_mma_type"
fi
# Optional DeepGEMM checkout to import ahead of the editable install (e.g. the
# W4A4 build when VLLM_ASCEND_DG_MEGAMOE_MMA_TYPE=fp4xfp4).
if [[ -n "${VLLM_ASCEND_DG_MEGAMOE_DIR:-}" ]]; then
    export PYTHONPATH="$VLLM_ASCEND_DG_MEGAMOE_DIR:$PYTHONPATH"
fi
export HCCL_INTRA_PCIE_ENABLE=1
export HCCL_INTRA_ROCE_ENABLE=0
# Set ASCEND_LAUNCH_BLOCKING=1 when launching to locate asynchronous operator errors.
export ASCEND_LAUNCH_BLOCKING="${ASCEND_LAUNCH_BLOCKING:-0}"
export HCCL_ASYNC_ERROR_HANDLING=0

printf 'Starting %s on %s:%s\nModel: %s\nAscend logs: %s\n' \
    "$served_model_name" "$host" "$port" "$model_path" "$ASCEND_PROCESS_LOG_PATH"

# Opt in only after validation. A disabled or failed launch keeps the original worker configuration.
mla_prolog_v3_ready=false
if [[ "$enable_mla_prolog_v3_opt" == true && "$tensor_parallel_size" == 1 && "$enable_dsa_cp" == false ]]; then
    repo_root="$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    if PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" timeout 900 python3 "$repo_root/scripts/mla950/preflight.py"; then
        mla_prolog_v3_ready=true
    elif [[ $? -ne 3 ]]; then
        echo "MLA950 preparation failed. Continuing with stock MlaPrologV3." >&2
    fi
fi

additional_config="$(python3 - "$enable_dsa_cp" "$kvaf_enabled" "$kvaf_cpu_address" "$kvaf_build_dir" "$kvaf_ddr_size_gb" "$kvaf_cpu_addresses" "$kvaf_verify_put" "$kvaf_hot_tokens" "$kvaf_decode_backend" "$kvaf_put_interval_steps" "$kvaf_put_overlap_steps" \
    "$kvaf_decode_prefetch_next_layer" "$kvaf_transport_backend" "$kvaf_autotune_backends" "$kvaf_resident_threshold" "$kvaf_logical_history_to_target_ratio" "$mla_prolog_v3_ready" \
    "$kvaf_startup_reserve_mib" "$kvaf_profile_runtime" <<'PY'
import json
import os
import sys

(
    dsa_cp, enabled, address, build_dir, ddr_gb, addresses, verify, hot_tokens, backend, put_interval,
    put_overlap, next_layer, get_backend, candidates, resident_threshold, logical_history_to_target_ratio,
    mla_ready, *memory_options,
) = sys.argv[1:]
startup_reserve_mib, profile_runtime = memory_options or ("4096", "false")
if any(value not in ("true", "false") for value in (dsa_cp, enabled, verify, next_layer, profile_runtime)):
    raise SystemExit("DSA, KVAF and verification/prefetch/runtime switches must be true or false")
config = {"enable_dsa_cp": dsa_cp == "true", "enable_cpu_binding": True,
          "multistream_overlap_shared_expert": True}
if mla_ready == "true":
    config["enable_mla_prolog_v3_opt"] = True
if enabled == "true":
    config["kvaf_config"] = {
        "enabled": True, "cpu_address": address, "cpu_addresses": json.loads(addresses),
        "build_dir": build_dir, "ddr_size_gb": float(ddr_gb), "verify_put": verify == "true",
        "hot_tokens": json.loads(hot_tokens), "decode_backend": backend,
        "put_interval_steps": int(put_interval), "put_overlap_steps": int(put_overlap),
        "transport_backend": get_backend,
        "startup_reserve_mib": int(startup_reserve_mib),
        "profile_runtime": profile_runtime == "true",
        "resident_threshold": int(resident_threshold),
        "logical_history_to_target_ratio": int(logical_history_to_target_ratio),
        "decode_prefetch_next_layer": next_layer == "true",
    }
    if get_backend == "auto" and candidates.strip():
        config["kvaf_config"]["autotune_backends"] = [name.strip() for name in candidates.split(",")]
# MegaMoe capability: on v0.30.0rc2 enable_fused_mc2=2 turns MegaMoe on (internal value 1),
# which is where the DeepGEMM MegaMoE hook is reached when VLLM_ASCEND_ENABLE_DG_MEGAMOE=1.
if os.environ.get("VLLM_ASCEND_ENABLE_DG_MEGAMOE") == "1":
    config["enable_fused_mc2"] = 2
print(json.dumps(config))
PY
)"

hf_overrides="{}"
if [[ "$routed_experts" != "0" ]]; then
    hf_overrides="$(python3 - "$model_path/config.json" "$routed_experts" <<'PY'
import json
import sys

with open(sys.argv[1]) as source:
    config = json.load(source)
if config["model_type"] != "glm_moe_dsa":
    raise SystemExit("Expert pruning currently supports glm_moe_dsa only")
print(json.dumps({"n_routed_experts": int(sys.argv[2]), "original_n_routed_experts": config["n_routed_experts"]}))
PY
)"
fi

profiler_args=()
if [[ "$profiler_enabled" == true ]]; then
    export VLLM_CUSTOM_SCOPES_FOR_PROFILING=1
    mkdir -p "$profiler_dir"
    profiler_dir="$(cd "$profiler_dir" && pwd)"
    profiler_config="$(python3 - "$profiler_dir" <<'PYCONFIG'
import json
import sys
print(json.dumps({"profiler": "torch", "torch_profiler_dir": sys.argv[1],
                  "torch_profiler_with_stack": False, "torch_profiler_with_memory": False}))
PYCONFIG
)"
    profiler_args=(--profiler-config "$profiler_config")
    printf 'On-demand CPU/NPU profiler ready; traces: %s\n' "$profiler_dir"
fi

# Fixed defaults; keep frequently changed settings in the configuration above.
exec vllm serve "$model_path" \
    ${profiler_args[@]+"${profiler_args[@]}"} \
    --hf-overrides "$hf_overrides" \
    --host "$host" \
    --port "$port" \
    --distributed-executor-backend mp \
    --data-parallel-size "$data_parallel_size" \
    --data-parallel-size-local "$data_parallel_size_local" \
    --data-parallel-address "$data_parallel_address" \
    --data-parallel-rpc-port "$data_parallel_rpc_port" \
    --tensor-parallel-size "$tensor_parallel_size" \
    --seed 1024 \
    --served-model-name "$served_model_name" \
    --enable-expert-parallel \
    --max-num-seqs "$max_num_seqs" \
    --max-model-len "$max_model_len" \
    --max-num-batched-tokens "$max_num_batched_tokens" \
    --trust-remote-code \
    --enable-prefix-caching \
    --enable-prompt-tokens-details \
    --gpu-memory-utilization "$gpu_memory_utilization" \
    --quantization ascend \
    --async-scheduling \
    --enable-auto-tool-choice \
    --tool-call-parser glm47 \
    --reasoning-parser glm45 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --kv-cache-dtype fp8 \
    --attention_config.indexer_kv_dtype fp8 \
    --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
    --additional-config "$additional_config"
