#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 0 ]] || { echo "Usage: $0" >&2; exit 2; }

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
base=$(dirname "$root")
python_bin=${KVAF_PD_PYTHON:-/usr/local/python3.12.13/bin/python3}
kvaf_source=${KVAF_PD_SDK_ROOT:-$base/KVAF}
kvaf_build=${KVAF_PD_BUILD_DIR:-$kvaf_source/build-npu}
kvip_root=${KVAF_PD_KVIP_ROOT:-$base/KVIP}
model=${KVAF_PD_MODEL:-/home/models/GLM-5.3-w4a4c8-mxfp4}
kvaf_put_interval_steps=32
kvaf_put_overlap_steps=8
kvaf_resident_threshold=0 # Fixed slots. For mixed residency set 32768 (history/Target ratio defaults to 5).
kvaf_hbm_group_size=1 # D Target Hot/ABC only. Set 4 to interleave native four-layer groups.
kvaf_decode_backend=batch_get # Set li_fetch for KVIP LIFetchV2 on D.
kvaf_enable_miss_stats=false # Report LIFetchV2 history misses via the asynchronous LRU worker.
if [[ "$kvaf_decode_backend" == li_fetch ]]; then
    kvaf_transport_backend=aiv_direct # auto selects between AIV Direct and AIV Gather.
    kvaf_autotune_backends=""
else
    kvaf_transport_backend=auto
    kvaf_autotune_backends="aiv_direct,aicpu_gather"
fi
test -d "$kvaf_build/python/kvaf"
test -d "$model"
build_json=$("$python_bin" -c 'import json, sys; print(json.dumps(sys.argv[1]))' "$kvaf_build")
decode_json=$("$python_bin" -c 'import json, sys; print(json.dumps(sys.argv[1]))' "$kvaf_decode_backend")
backend_json=$("$python_bin" -c 'import json, sys; print(json.dumps(sys.argv[1]))' "$kvaf_transport_backend")
candidates_json=$("$python_bin" -c '
import json
import sys

value = sys.argv[1].strip()
print(json.dumps([name.strip() for name in value.split(",")] if value else None))
' "$kvaf_autotune_backends")
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY
unset http_proxy HTTP_PROXY all_proxy ALL_PROXY
source "$kvip_root/scripts/env.sh"
export PYTHONPATH="$kvaf_build/python${PYTHONPATH:+:$PYTHONPATH}"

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
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export ASCEND_GLOBAL_LOG_LEVEL=3
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

dir="$PWD/pd-logs/d/$(date +%Y%m%d_%H%M%S)_$$"
export ASCEND_PROCESS_LOG_PATH="$dir/plog"
export PROMETHEUS_MULTIPROC_DIR="/dev/shm/vllm_metrics_d_$$"
mkdir -p "$ASCEND_PROCESS_LOG_PATH" "$PROMETHEUS_MULTIPROC_DIR"
printf 'D server log: %s/server.log\n' "$dir"
exec > >(tee "$dir/server.log") 2>&1

# Match request_level_transfer and source_tp0_only with P. For the compact
# LIFetchV2 configuration see docs/kvaf_pd_2Anodes_2Knodes_configuration.md.
exec "$python_bin" \
  -m vllm.entrypoints.cli.main serve \
  "$model" \
  --host 0.0.0.0 \
  --port 8200 \
  --middleware vllm_ascend.distributed.kv_transfer.kvaf.pd.decode_batch.DecoderCapacityMiddleware \
  --tensor-parallel-size 1 \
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
  --max-num-batched-tokens 4096 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 \
  --trust-remote-code \
  --quantization ascend \
  --no-enable-prefix-caching \
  --worker-cls vllm_ascend.distributed.kv_transfer.kvaf.pd.worker.PDKVWorker \
  --block-size 128 \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --async-scheduling \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{
    "num_speculative_tokens": 3,
    "method": "deepseek_mtp",
    "enforce_eager": true
  }' \
  --kv-transfer-config '{
    "kv_connector": "PDKVoffloadConnector",
    "kv_connector_module_path": "vllm_ascend.distributed.kv_transfer.kvaf.pd.connector",
    "kv_role": "kv_consumer",
    "kv_port": 31000,
    "kv_connector_extra_config": {
      "request_level_transfer": false,
      "optimize_cpu_pull_pipeline": false,
      "optimize_first_token_replay": false,
      "optimize_pd_decode_pipeline": false,
      "timeout": 600,
      "initialization_coordinator": "",
      "source_tp0_only": true,
      "diagnostics_requests": 0,
      "verify_kv": false
    }
  }' \
  --additional-config '{
  "ascend_compilation_config": {
    "enable_npugraph_ex": true,
    "enable_static_kernel": false,
    "enable_super_kernel": false
  },
  "recompute_scheduler_enable": "True",
  "finegrained_tp_config": {
    "lmhead_tensor_parallel_size": 8
  },
  "enable_mlapo": true,
  "enable_cpu_binding": true,
  "enable_dsa_cp": false,
  "multistream_overlap_shared_expert": true,
  "c8_enable_reshape_optim": false,
  "kvaf_config": {
    "npu_core_count": 2,
    "jettys_per_core": 2,
    "enabled": true,
    "resident_threshold": '"$kvaf_resident_threshold"',
    "put_interval_steps": '"$kvaf_put_interval_steps"',
    "put_overlap_steps": '"$kvaf_put_overlap_steps"',
    "hbm_group_size": '"$kvaf_hbm_group_size"',
    "decode_backend": '"$decode_json"',
    "enable_miss_stats": '"$kvaf_enable_miss_stats"',
    "transport_backend": '"$backend_json"',
    "autotune_backends": '"$candidates_json"',
    "build_dir": '"$build_json"',
    "ddr_size_gb": 128,
    "cpu_addresses": {
      "0": "141.62.38.71:28997",
      "1": "141.62.38.71:28999",
      "2": "141.62.38.71:28995",
      "3": "141.62.38.71:28996",
      "4": "141.62.38.73:28997",
      "5": "141.62.38.73:28999",
      "6": "141.62.38.73:28995",
      "7": "141.62.38.73:28996"
    }
  }
}'
