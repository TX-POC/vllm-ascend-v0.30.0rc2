# GLM53 Hybrid Sparse MLA

GLM53 Hybrid Sparse MLA 是面向 GLM53 模型的 Ascend 950 自定义稀疏 MLA attention 算子。  
该算子接收 C8 打包 KV、逻辑 top-k indices 和 paged block table，在 kernel 内完成 logical token id 到 physical KV slot 的映射。

生产 kernel SHA256：

```text
7f7047eba760682e22e87b567d909728025f7ec39162a446b2982e0b5fa0b026
```

---

## 1. 算子接口

Torch op：

```cpp
npu_glm53_hybrid_sparse_mla(
    Tensor query,
    Tensor key,
    Tensor sparse_indices,
    Tensor block_table,
    float scale_value,
    *,
    Tensor? topk_length=None,
    Tensor? seqused_kv=None,
    Tensor? actual_seq_lengths_query=None,
    int page_block_size=128,
    int s_kv_max=0,
    int num_topk_blocks_max=0,
    bool return_softmax_lse=False
) -> (Tensor attention_out, Tensor attn_sink,
      Tensor softmax_max, Tensor softmax_sum)
```

Python 侧调用入口：

```python
torch.ops._C_ascend.npu_glm53_hybrid_sparse_mla(...)
```

返回：

```text
attention_out:    [T, H_Q, D_VO] bf16
attn_sink:        [H_Q] float，当前路径为占位/零 sink
softmax_max:      [1, T, H_Q] float；return_softmax_lse=False 时为空
softmax_sum:      [1, T, H_Q] float；return_softmax_lse=False 时为空
```

---

## 2. 启用说明

### 2.1 构建与安装 OPP

`glm53_hybrid_sparse_mla` 必须加入 `csrc/build_aclnn.sh` 的 ascend950 OPS 列表。

构建示例：

```bash
cd /path/to/vLLM-DSA-v0.30.0rc2
source /usr/local/Ascend/cann-9.2.1/bin/setenv.bash

cd csrc
rm -rf build build_cache

OPS="chunk_gated_delta_rule_fwd_h_vllm,scatter_nd_update_sk,add_rms_norm_bias,moe_gating_top_k_hash,inplace_partial_rotary_mul,kv_compress_epilog,kv_compress_epilog_v2,compressor,compressor_metadata,quant_lightning_indexer_v2,quant_lightning_indexer_v2_metadata,kv_quant_sparse_attn_sharedkv,kv_quant_sparse_flash_attention_vllm,kv_quant_sparse_attn_sharedkv_metadata,hc_post,hc_pre,swiglu_group_quant,situ_mx_quant,grouped_matmul_situ_quant,indexer_compress_epilog_v2,attn_res_fwd,chunk_fwd_o_vllm,kda_gate_cumsum_vllm,kda_layout_swap12,store_kv_block,store_kv_block_metadata,k2q_csr,sparse_attention_score,msa_index_score,glm53_hybrid_sparse_mla"

bash build.sh --pkg \
  --ops="$OPS" \
  --soc=ascend950 \
  -j8 -O3
```

安装到运行仓：

```bash
cd /path/to/vLLM-DSA-v0.30.0rc2

INSTALLER=$(ls -t csrc/build/cann-ops-transformer*.run | head -n1)

mv vllm_ascend/_cann_ops_custom \
  vllm_ascend/_cann_ops_custom.bak.$(date +%s)

mkdir -p vllm_ascend/_cann_ops_custom

"$INSTALLER" --install-path="$PWD/vllm_ascend/_cann_ops_custom" --force

source vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash
```

Python-only 修改（如只更新 `device_op.py` / `sfa_v1.py` / `utils.py`）不需要重新构建 OPP。

---

### 2.2 框架侧 gate

框架侧通过：

```python
vllm_ascend.utils.enable_glm53_hybrid_sfa(vllm_config)
```

决定是否走 GLM53 Hybrid 分支。

主要条件：

```text
1. 环境变量 VLLM_ASCEND_ENABLE_GLM53_HYBRID=1
2. model_type 包含 glm
3. model_uses_sfa_sparse(model_config) 为 True
4. 非 kpool indexer
5. qk_rope_head_dim == 64
6. kv_lora_rank == 512
7. mla_use_nope == False
8. cache_dtype 属于 fp8/int8/float8_e4m3fn/float8_e5m2
```

普通 decode / prefill 场景：

```bash
export VLLM_ASCEND_ENABLE_GLM53_HYBRID=1
```

MTP / speculative decoding 场景默认关闭 GLM53。  
只有显式允许后才启用：

```bash
export VLLM_ASCEND_ENABLE_GLM53_HYBRID=1
export VLLM_ASCEND_GLM53_ALLOW_MTP=1
```

原因：GLM53 kernel 不根据 `s1Idx` 自动重建 causal 位置，必须依赖上游 indexer 为每一行 MTP query 生成正确的 top-k indices。

---

## 3. 上游传参要求

### 3.1 query

```text
shape:    [T, H_Q, D_QK]
dtype:    bfloat16
layout:   TND
H_Q:      64
D_QK:     576 = 512 NoPE + 64 RoPE
```

Python 侧通常由：

```python
query = torch.cat([ql_nope, q_pe], dim=-1).contiguous()
```

得到。

其中：

```text
ql_nope: [T, H_Q, 512]
q_pe:    [T, H_Q, 64]
```

---

### 3.2 key / packed KV

```text
shape: [num_blocks, page_block_size, H_KV=1, 656]
dtype: uint8 视图 / FP8 packed bytes
```

每个 KV token 656 bytes：

```text
512 bytes NoPE latent
128 bytes RoPE BF16
 16 bytes scale = 4 x FP32
```

`page_block_size` 通常为 128。

---

### 3.3 sparse_indices

```text
shape: [T, topk]
dtype: int32
语义: logical token id
无效值: -1
```

要求：

```text
1. 每一行对应一个 query row
2. 有效 token id 必须满足 0 <= id < seqused_kv[batch]
3. 超出 KV 长度或未来 token 必须由上游标为 -1
4. topk 通常为 2048
5. 允许奇数 topk_length；v3 kernel 已支持 single-valid pair
6. 不建议出现重复 token id；重复 same-token pair 仍走 legacy 路径
```

GLM53 kernel 不执行 rightDownCausal / s1Idx 推导。  
MTP 多行 query 的 causal 正确性由上游 indexer 保证。

---

### 3.4 topk_length

```text
shape: [T]
dtype: int32
含义: 每行 sparse_indices 中 >= 0 的 token 数
```

Python 侧计算：

```python
topk_length = (indices >= 0).sum(dim=-1, dtype=torch.int32)
```

必须传 `[T]`，不能传 `[B]`。

---

### 3.5 block_table

```text
shape: [B, max_blocks_per_batch]
dtype: int32
语义: 每个 batch 的 KV page block id
```

`block_table` 按 batch 索引，kernel 通过 `actual_seq_lengths_query` 将 query row 映射到 batch。

---

### 3.6 seqused_kv

```text
shape: [B]
dtype: int32
语义: 每个 batch 已写入的 KV token 数
```

用于：

```text
1. logical token id 上界检查
2. causal / tail mask 辅助
3. block_table 可访问范围
```

---

### 3.7 actual_seq_lengths_query

```text
shape: [B]
dtype: int32
语义: query row 的累计结束位置
```

必须是 cumulative query ends，不是每请求长度。

示例：

```text
B=2，每个请求 4 个 query row:
actual_seq_lengths_query = [4, 8]

错误示例:
actual_seq_lengths_query = [4, 4]
```

错误值会导致 batch 映射错位，进而使：

```text
block_table 选错
seqused_kv 选错
indices 解释错
输出静默错误
```

---

### 3.8 其他参数

```text
scale_value:           attention scale，通常为 1/sqrt(D_QK)
page_block_size:       KV page size，通常 128
s_kv_max:              block_table 行数 * page_block_size
num_topk_blocks_max:   ceil(topk / 64)
return_softmax_lse:    是否返回 softmax max/sum，DCP LSE merge 场景需要
```

---

## 4. MTP=3 传参契约

MTP=3 常见形态：

```text
每个请求展开为 4 行 query:
  1 个主 token + 3 个 MTP token
```

例如：

```text
B=2
ROWS_PER_REQ=4
T=8

query:                   [8, 64, 576]
sparse_indices:          [8, 2048]
topk_length:             [8]
block_table:             [2, max_blocks]
seqused_kv:              [2]
actual_seq_lengths_query:[4, 8]
```

要求：

```text
1. actual_seq_lengths_query 必须是累计值
2. 每个 query row 必须有自己的 sparse_indices
3. 每个 query row 必须有自己的 topk_length
4. MTP row 的未来 token 必须由上游 indexer 标成 -1
5. GLM53 kernel 不根据 s1Idx 自动修正 causal mask
```

---

## 5. 测试指导

### 5.1 提交前静态检查

```bash
python3 -m py_compile \
  vllm_ascend/utils.py \
  vllm_ascend/attention/sfa_v1.py \
  vllm_ascend/device/device_op.py

sha256sum csrc/attention/glm53_hybrid_sparse_mla/op_kernel/glm53_hybrid_sparse_mla_kernel.h
```

期望 kernel SHA256：

```text
7f7047eba760682e22e87b567d909728025f7ec39162a446b2982e0b5fa0b026
```

检查关键符号：

```bash
grep -n "npu_glm53_hybrid_sparse_mla" csrc/torch_binding.cpp
grep -n "npu_glm53_hybrid_sparse_mla_meta" csrc/torch_binding_meta.cpp
grep -n '"glm53_hybrid_sparse_mla"' csrc/build_aclnn.sh
grep -n "enable_glm53_hybrid_sfa" vllm_ascend/utils.py
grep -n "_execute_glm53_hybrid_sparse_mla" vllm_ascend/device/device_op.py
```

检查 debug 残留，应无输出：

```bash
grep -RInE "QSFA_COMPARE|VALUE_DEBUG|EVEN_PAD|DUMP_INPUTS|E2E_DEBUG|INDEX_OFFSET|GLM53\]\[CHECK" \
  vllm_ascend csrc/attention/glm53_hybrid_sparse_mla || true
```

---

### 5.2 性能基准

```bash
python3 /home/d00524928/bench_glm53_seq_batch.py \
  --warmup 5 \
  --iters 30 \
  2>&1 | tee /tmp/glm53_seq_batch.log
```

---

## 6. 已知限制

```text
1. GLM53 kernel 不处理 MTP row 的 causal position，必须由上游 indexer 保证。
2. actual_seq_lengths_query 必须是累计 query ends，传错会静默算错。
3. topk_length 必须是 [T]，不是 [B]。
```

---

## 7. 版本记录

```text
v3 当前生产版本:
  SHA256 7f7047eba760682e22e87b567d909728025f7ec39162a446b2982e0b5fa0b026
  支持奇数 topk_length / single-valid pair
  移除 v2 中额外的 softmax invalid select

框架 Python:
  utils.py                 eb1935e4a8ac71fdaf8a95592b36d661e15dd4dc7a0e46dd062982b413dccc6a
  sfa_v1.py                f4e422d16bc68749260bfbafc9ede8401d241f6e06406f513df5b728ff86d3ed
  device_op.py             a37fcc1dac70e237f64fbab92866daeb3bb7b81c9ae31c52b8997dd6c1f0c089
```
