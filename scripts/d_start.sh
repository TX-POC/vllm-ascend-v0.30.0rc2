#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

tensor_parallel_size=1
enable_dsa_cp=false
enable_mla_prolog_v3_opt=false
case "$#:${1:-}" in
    0:) ;;
    1:--mla-prolog-v3-opt) enable_mla_prolog_v3_opt=true ;;
    1:--no-mla-prolog-v3-opt) enable_mla_prolog_v3_opt=false ;;
    *) echo "Usage: $0 [--mla-prolog-v3-opt | --no-mla-prolog-v3-opt]" >&2; exit 2 ;;
esac

root=/home/c00612283/kvaf_vllm_ascend/vllm-ascend-v0.30.0rc2
cd -- "$root"

source /home/c00612283/kvaf_vllm_ascend/kvaf-pd-6fdc05b01/env-d.sh

export PYTHONPATH="$root/scripts${PYTHONPATH:+:$PYTHONPATH}"

python_bin=${KVAF_PD_PYTHON:-/usr/local/python3.12.13/bin/python3}
kvaf_source=${KVAF_PD_SDK_ROOT:-/home/c00612283/kvaf_vllm_ascend/KVAF}
kvaf_build=${KVAF_PD_BUILD_DIR:-$kvaf_source/build-npu}
kvip_root=${KVAF_PD_KVIP_ROOT:-/home/c00612283/kvaf_vllm_ascend/KVIP}
model=${KVAF_PD_MODEL:-/home/models/GLM-5.3-w4a4c8-mxfp4}
test -d "$kvaf_build/python/kvaf"
test -d "$model"
build_json=$("$python_bin" -c 'import json, sys; print(json.dumps(sys.argv[1]))' "$kvaf_build")
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY
unset http_proxy HTTP_PROXY all_proxy ALL_PROXY
source "$kvip_root/scripts/env.sh"
export PYTHONPATH="$kvaf_build/python${PYTHONPATH:+:$PYTHONPATH}"

# DeepGEMM MegaMoE
export VLLM_ASCEND_ENABLE_DG_MEGAMOE=1
export VLLM_ASCEND_DG_MEGAMOE_LOW_LATENCY=1
export VLLM_ASCEND_DG_MEGAMOE_MMA_TYPE=fp4xfp4
export VLLM_ASCEND_DG_MEGAMOE_DIR="$root/third_party/DeepGEMM-Ascend"
export PYTHONPATH="$VLLM_ASCEND_DG_MEGAMOE_DIR:$PYTHONPATH"

# GLM53 Hybrid SFA
export VLLM_ASCEND_ENABLE_GLM53_HYBRID=1
export VLLM_ASCEND_GLM53_ALLOW_MTP=1

# SFA output projection weight prefetch, independent of KVAF layer prefetch.
export VLLM_ASCEND_ENABLE_OPROJ_PREFETCH="${VLLM_ASCEND_ENABLE_OPROJ_PREFETCH-0}"
export VLLM_ASCEND_OPROJ_PREFETCH_MIB="${VLLM_ASCEND_OPROJ_PREFETCH_MIB-30}"

local_ip=141.62.38.24
nic_name=enp34s0f1
export VLLM_HOST_IP="$local_ip"
export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"
export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800
export HCCL_BUFFSIZE=400
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_INTRA_PCIE_ENABLE=1
export HCCL_INTRA_ROCE_ENABLE=0
export TORCH_HCCL_ASYNC_ERROR_HANDLING=0
export VLLM_ASCEND_ENABLE_FLASHCOMM1=0
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_ASCEND_LOG_RUNNING_INTERVAL="${VLLM_ASCEND_LOG_RUNNING_INTERVAL:-5}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export ASCEND_GLOBAL_LOG_LEVEL=3
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

export VLLM_CUSTOM_SCOPES_FOR_PROFILING=1

dir="$PWD/pd-logs/d/$(date +%Y%m%d_%H%M%S)_$$"
export ASCEND_PROCESS_LOG_PATH="$dir/plog"
export PROMETHEUS_MULTIPROC_DIR="/dev/shm/vllm_metrics_d_$$"
mkdir -p "$ASCEND_PROCESS_LOG_PATH" "$PROMETHEUS_MULTIPROC_DIR"
printf 'D server log: %s/server.log\n' "$dir"
exec > >(tee "$dir/server.log") 2>&1

# Validate on logical device 0 once, before the DP workers start.
mla_prolog_v3_ready=false
if [[ "$enable_mla_prolog_v3_opt" == true && "$tensor_parallel_size" == 1 && "$enable_dsa_cp" == false ]]; then
    if PYTHONPATH="$root:$PYTHONPATH" timeout 900 "$python_bin" "$root/scripts/mla950/preflight.py"; then
        mla_prolog_v3_ready=true
    elif [[ $? -ne 3 ]]; then
        echo "MLA950 preparation failed. Continuing with stock MlaPrologV3." >&2
    fi
fi

exec "$python_bin" \
  -m vllm.entrypoints.cli.main serve \
  "$model" \
  --host 0.0.0.0 \
  --port 8200 \
  --api-server-count 1 \
  --renderer-num-workers 8 \
  --tensor-parallel-size "$tensor_parallel_size" \
  --data-parallel-size 8 \
  --data-parallel-size-local 8 \
  --data-parallel-address "$local_ip" \
  --data-parallel-rpc-port 13489 \
  --pipeline-parallel-size 1 \
  --distributed-executor-backend mp \
  --enable-expert-parallel \
  --served-model-name glm \
  --seed 1024 \
  --max-model-len 133120 \
  --max-num-batched-tokens 384 \
  --max-num-seqs 12 \
  --gpu-memory-utilization 0.95 \
  --trust-remote-code \
  --quantization ascend \
  --no-enable-prefix-caching \
  --middleware vllm_ascend.distributed.kv_transfer.kvaf.pd.decode_batch.DecoderCapacityMiddleware \
  --worker-cls vllm_ascend.distributed.kv_transfer.kvaf.pd.worker.PDKVWorker \
  --block-size 128 \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --async-scheduling \
  --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/home/c00612283/d_decode_profile", "torch_profiler_with_stack": false, "torch_profiler_record_shapes": false}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{
    "num_speculative_tokens": 3,
    "method": "deepseek_mtp",
    "enforce_eager": true
  }' \
  --kv-transfer-config '{
    "kv_connector": "PDKVoffloadConnector",
    "kv_connector_module_path": "kvaf_pd_transfer_stats_connector",
    "kv_role": "kv_consumer",
    "kv_port": 31000,
    "kv_connector_extra_config": {
      "request_level_transfer": true,

      "optimize_cpu_pull_pipeline": true,
      "cpu_pull_decode_budget_mib": 0,
      "optimize_decode_retire": false,
      "cpu_pull_batch_layers": 1,
      "cpu_pull_prepare_depth": 2,
      "cpu_pull_reserve_batch_layers": 8,
      "cpu_pull_publish_batch_layers": 16,

      "optimize_first_token_replay": true,
      "optimize_replay_tail_push": true,
      "optimize_pd_recovery_get": true,

      "optimize_decode_metadata": true,
      "optimize_decode_incremental": false,
      "optimize_pd_decode_pipeline": true,
      "optimize_mtp_pipeline": true,
      "optimize_mtp_multistep_graph": false,

      "optimize_decode_transfer_balance": true,
      "put_stagger_groups": 1,
      "timeout": 600
    }
  }' \
  --additional-config '{
  "enable_prefill_mc2": true,
  "enable_fused_mc2": 2,
  "ascend_compilation_config": {
    "enable_npugraph_ex": true,
    "enable_static_kernel": false,
    "enable_super_kernel": false
  },
  "scheduler_config": {
    "recompute_scheduler_enable": true
  },
  "finegrained_tp_config": {
    "lmhead_tensor_parallel_size": 8
  },
  "enable_mlapo": true,
  "enable_mla_prolog_v3_opt": '"$mla_prolog_v3_ready"',
  "enable_cpu_binding": true,
  "enable_dsa_cp": '"$enable_dsa_cp"',
  "multistream_overlap_shared_expert": true,
  "c8_enable_reshape_optim": false,
  "kvaf_config": {
    "enabled": true,
    "startup_reserve_mib": 4096,
    "profile_runtime": false,
    "enable_miss_stats": false,
    "hot_tokens": 16384,
    "decode_backend": "li_fetch",
    "resident_threshold": 32768,
    "logical_history_to_target_ratio": 5,
    "hbm_group_size": 4,
    "decode_prefetch_next_layer": true,
    "put_interval_steps": 32,
    "put_overlap_steps": 8,
    "transport_backend": "aiv_direct",
    "build_dir": '"$build_json"',
    "ddr_size_gb": 256,
    "cpu_addresses": {
      "0": "141.62.38.73:38995",
      "1": "141.62.38.73:38999",
      "2": "141.62.38.73:38996",
      "3": "141.62.38.73:38997",
      "4": "141.62.38.71:38996",
      "5": "141.62.38.71:38997",
      "6": "141.62.38.71:38995",
      "7": "141.62.38.71:38999"
    }
  }
}'
