/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: CANN-2.0
 *
 * \file glm53_hybrid_sparse_mla.cpp
 * \brief __global__ entry. Reassembles HybridParams from GM_ADDR + scalar
 *        tiling, then calls the mixed AIC/AIV device function.
 */

// Device-only build: exclude the host <<<>>> launcher in the kernel header.
#define GLM53_HYBRID_NO_LAUNCHER
#include "glm53_hybrid_sparse_mla_kernel.h"
#include "glm53_hybrid_sparse_mla_tiling_data.h"

using namespace glm53::hybrid::sparse_fwd;

__global__ __aicore__ void glm53_hybrid_sparse_mla(
    __gm__ uint8_t *query,          // [T, H_Q, D_QK] bf16, TND
    __gm__ uint8_t *key,            // paged C8 packed KV, row = 656 B
    // GLM53 logical indices + block_table.
    __gm__ uint8_t *sparseIndices,  // [T, topk] int32 logical token ids
    __gm__ uint8_t *blockTable,     // [T, max_blocks] int32
    __gm__ uint8_t *topkLength,     // optional [b] int32
    __gm__ uint8_t *sequsedKv,      // optional [b] int32
    // GLM53 phase3 batch mapping: optional [B] int32 cum_query_lens
    __gm__ uint8_t *actualSeqLensQuery,
    __gm__ uint8_t *attentionOut,   // [T, H_Q, D_VO] bf16, TND
    __gm__ uint8_t *attnSink,       // optional [H_Q] float
    // GLM53 phase4 output contract: [1, T, H_Q] float
    __gm__ uint8_t *softmaxMax,
    __gm__ uint8_t *softmaxSum,
    __gm__ uint8_t *workspace,
    __gm__ uint8_t *tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    // Plain POD tiling, filled on host via GetTilingData<Glm53HybridSparseMlaTilingData>().
    // Read it directly instead of GET_TILING_DATA_WITH_STRUCT, which requires a
    // BEGIN_TILING_DATA_DEF/REGISTER_TILING_DEFAULT registered tiling class.
    const __gm__ Glm53HybridSparseMlaTilingData &td =
        *reinterpret_cast<const __gm__ Glm53HybridSparseMlaTilingData *>(tiling);

    HybridParams p;
    p.q = reinterpret_cast<__gm__ bfloat16_t *>(query);
    p.stride_q_s_q = td.stride_q_s_q;
    p.stride_q_h_q = td.stride_q_h_q;

    p.kv = reinterpret_cast<__gm__ uint8_t *>(key);
    p.stride_kv_block = td.stride_kv_block;
    p.page_block_size = td.page_block_size;
    p.s_kv_max = td.s_kv_max;

    p.indices = reinterpret_cast<__gm__ int32_t *>(sparseIndices);
    p.stride_indices_s_q = td.stride_indices_s_q;
    p.topk = td.topk;
    // GLM53 logical indices + block_table.
    // GLM53 precompute physical indices.
    p.block_table = reinterpret_cast<__gm__ int32_t *>(blockTable);
    p.phys_indices = reinterpret_cast<__gm__ int32_t *>(
        workspace + GLM53_PRECOMPUTE_WS_SYS_SIZE);

    p.topk_length = td.has_topk_length
        ? reinterpret_cast<__gm__ int32_t *>(topkLength)
        : nullptr;
    p.seqused_kv = td.has_seqused_kv
        ? reinterpret_cast<__gm__ int32_t *>(sequsedKv)
        : nullptr;
    // GLM53 phase3 batch mapping: null means legacy v18 row-as-batch behavior.
    p.q_cu_lens = reinterpret_cast<__gm__ int32_t *>(actualSeqLensQuery);
    p.out = reinterpret_cast<__gm__ bfloat16_t *>(attentionOut);
    p.attn_sink = td.has_attn_sink
        ? reinterpret_cast<__gm__ float *>(attnSink)
        : nullptr;
    // GLM53 phase4b lse switch.
    p.has_softmax_lse = td.has_softmax_lse;
    p.softmax_max = p.has_softmax_lse
        ? reinterpret_cast<__gm__ float *>(softmaxMax) : nullptr;
    p.softmax_sum = p.has_softmax_lse
        ? reinterpret_cast<__gm__ float *>(softmaxSum) : nullptr;

    p.sm_scale = td.sm_scale;
    p.rescale_threshold_div_sm_scale = td.rescale_threshold_div_sm_scale;
    p.total_q = td.total_q;
    p.batch = td.batch;
    p.num_topk_blocks_max = td.num_topk_blocks_max;
    p.stream_id = 0;   // not used on device

    AuxParams aux;
    aux.page_block_size_multiplier = td.page_block_size_multiplier;
    aux.page_block_size_shift = td.page_block_size_shift;

    hybrid_kernel_devfunc(p, aux);
}
