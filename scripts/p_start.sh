#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 0 ]] || { echo "Usage: $0" >&2; exit 2; }

# 既可留在仓库 scripts/ 下，也可放在框架仓库的上级目录。
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root="$here/.."
if [[ -d "$here/vllm-ascend-v0.30.0rc2/scripts" ]]; then
    root="$here/vllm-ascend-v0.30.0rc2"
fi
cd -- "${KVAF_PD_FRAMEWORK_ROOT:-$root}"
root=$PWD
base=${KVAF_PD_BASE:-$(dirname "$root")}

# 优先沿用显式构建路径。否则加载 build_kvaf_pd.sh 生成的本角色环境。
python_bin=${KVAF_PD_PYTHON:-}
if [[ -z ${KVAF_PD_SDK_ROOT:-}${KVAF_PD_BUILD_DIR:-}${KVAF_PD_KVIP_ROOT:-} ]]; then
    env_file="${KVAF_PD_OUT:-$base/kvaf-pd-54781b19a}/env-p.sh"
    if [[ -n ${KVAF_PD_OUT:-} || -f "$env_file" ]]; then
        source "$env_file"
    fi
fi
python_bin=${python_bin:-${KVAF_PD_PYTHON:-/usr/local/python3.12.13/bin/python3}}
kvaf_source=${KVAF_PD_SDK_ROOT:-$base/KVAF}
kvaf_build=${KVAF_PD_BUILD_DIR:-$kvaf_source/build-npu}
kvip_root=${KVAF_PD_KVIP_ROOT:-$base/KVIP}
model=${KVAF_PD_MODEL:-/home/models/GLM-5.3-w4a4c8-mxfp4}
test -d "$kvaf_build/python/kvaf"
test -d "$model"
build_json=$("$python_bin" -c 'import json, sys; print(json.dumps(sys.argv[1]))' "$kvaf_build")

# 沿用容器已有 CANN / ATB 环境。
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY
unset http_proxy HTTP_PROXY all_proxy ALL_PROXY

source "$kvip_root/scripts/env.sh"

export PYTHONPATH="$root/scripts:$kvaf_build/python${PYTHONPATH:+:$PYTHONPATH}"

# DeepGEMM MegaMoE
export VLLM_ASCEND_ENABLE_DG_MEGAMOE=1
export VLLM_ASCEND_DG_MEGAMOE_LOW_LATENCY=0
export VLLM_ASCEND_DG_MEGAMOE_MMA_TYPE=fp4xfp4
export VLLM_ASCEND_DG_MEGAMOE_DIR="${VLLM_ASCEND_DG_MEGAMOE_DIR:-$root/third_party/DeepGEMM-Ascend}"
export PYTHONPATH="$VLLM_ASCEND_DG_MEGAMOE_DIR:$PYTHONPATH"

# GLM53 Hybrid SFA
export VLLM_ASCEND_ENABLE_GLM53_HYBRID=1
export VLLM_ASCEND_GLM53_ALLOW_MTP=1

local_ip=141.62.38.12
nic_name=enp34s0f1
export VLLM_HOST_IP="$local_ip"
export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"

export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_INTRA_PCIE_ENABLE=1
export HCCL_INTRA_ROCE_ENABLE=0
export TORCH_HCCL_ASYNC_ERROR_HANDLING=0

export VLLM_ASCEND_ENABLE_FLASHCOMM1=0
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export ASCEND_GLOBAL_LOG_LEVEL=3
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

dir="$PWD/pd-logs/p/$(date +%Y%m%d_%H%M%S)_$$"
export ASCEND_PROCESS_LOG_PATH="$dir/plog"
export PROMETHEUS_MULTIPROC_DIR="/dev/shm/vllm_metrics_p_$$"
mkdir -p "$ASCEND_PROCESS_LOG_PATH" "$PROMETHEUS_MULTIPROC_DIR"
printf 'P server log: %s/server.log\n' "$dir"
exec > >(tee "$dir/server.log") 2>&1

exec "$python_bin" \
  -m vllm.entrypoints.cli.main serve \
  "$model" \
  --host 0.0.0.0 \
  --port 8100 \
  --api-server-count 1 \
  --renderer-num-workers 2 \
  --tensor-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 8 \
  --data-parallel-address "$local_ip" \
  --data-parallel-rpc-port 13389 \
  --pipeline-parallel-size 1 \
  --distributed-executor-backend mp \
  --enable-expert-parallel \
  --async-scheduling \
  --served-model-name glm \
  --seed 1024 \
  --max-model-len 133120 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.95 \
  --trust-remote-code \
  --profiler-config '{"profiler": "torch", "torch_profiler_dir": "./vllm_profile", "torch_profiler_with_stack": false}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --quantization ascend \
  --enable-prefix-caching \
  --worker-cls vllm_ascend.distributed.kv_transfer.kvaf.pd.worker.PDKVWorker \
  --block-size 128 \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --speculative-config '{
    "num_speculative_tokens": 1,
    "method": "deepseek_mtp",
    "enforce_eager": true
  }' \
  --kv-transfer-config '{
    "kv_connector": "PDKVoffloadConnector",
    "kv_connector_module_path": "kvaf_pd_transfer_stats_connector",
    "kv_role": "kv_producer",
    "kv_port": 31000,
    "kv_connector_extra_config": {
      "decode_endpoints": [
        "141.62.38.24:31000",
        "141.62.38.24:31001",
        "141.62.38.24:31002",
        "141.62.38.24:31003",
        "141.62.38.24:31004",
        "141.62.38.24:31005",
        "141.62.38.24:31006",
        "141.62.38.24:31007"
      ],
      "npu_hbm_push": true,
      "push_backend": "aiv",
      "cross_layer_pull": true,
      "optimize_push_dispatch": true,
      "optimize_source_reuse": true,
      "optimize_idle_source_reuse": true,
      "optimize_push_scheduler": true,
      "optimize_push_completion": true,
      "optimize_push_window": true,
      "optimize_push_pipeline": true,
      "optimize_push_batch_write": true,
      "optimize_push_request_plan": false,
      "push_after_prefill": true,
      "request_level_transfer": true,
      "optimize_request_completion_queue": true,
      "optimize_prefill_transfer_balance": true,
      "push_contiguous_slab": true,
      "push_batch_size": 4,
      "push_chunk_min_tokens": {
        "tokens": "full",
        "layers": 1
      },
      "push_target_write_mib": 40,
      "source_tp0_only": false,
      "timeout": 600,
      "diagnostics_requests": 0,
      "verify_kv": false
    }
  }' \
  --additional-config '{
    "enable_fused_mc2": 2,
    "enable_cpu_binding": true,
    "enable_dsa_cp": false,
    "multistream_overlap_shared_expert": true,
    "c8_enable_reshape_optim": false,
    "kvaf_config": {
      "enabled": false,
      "build_dir": '"$build_json"'
    }
  }'
