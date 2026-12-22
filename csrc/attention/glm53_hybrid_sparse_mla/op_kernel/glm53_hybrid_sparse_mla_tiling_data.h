/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: CANN-2.0
 *
 * \file glm53_hybrid_sparse_mla_tiling_data.h
 * \brief Tiling data (SCALARS ONLY). GM pointers are passed as separate
 *        __global__ parameters and reassembled into HybridParams on device.
 */
#ifndef __GLM53_HYBRID_SPARSE_MLA_TILING_DATA_H__
#define __GLM53_HYBRID_SPARSE_MLA_TILING_DATA_H__

#include <cstdint>

// NOTE: cannot use BEGIN_TILING_DATA_DEF / TILING_DATA_FIELD_DEF here only if
// the project's kernel_tiling.h is unavailable; for CANN custom ops the plain
// POD struct below is sufficient and matches GET_TILING_DATA_WITH_STRUCT when
// the host does SetTilingData<Glm53HybridSparseMlaTilingData>.
struct Glm53HybridSparseMlaTilingData {
    // Q: [total_q, H_Q, D_QK] TND
    int32_t stride_q_s_q;          // H_Q * D_QK = 64 * 576 = 36864
    int32_t stride_q_h_q;          // D_QK = 576

    // paged KV: [num_blocks, block_size, H_KV=1, PACKED_BYTES=656]
    int32_t stride_kv_block;       // block_size * 656
    uint32_t page_block_size;
    uint32_t s_kv_max;

    // topk indices: [total_q, topk]
    int32_t stride_indices_s_q;    // topk
    int32_t topk;

    float sm_scale;
    float rescale_threshold_div_sm_scale;  // RESCALE_THRESHOLD / sm_scale

    uint32_t total_q;              // T
    uint32_t batch;                // b
    uint32_t num_topk_blocks_max;

    // AuxParams (fast div-mod by page_block_size)
    uint32_t page_block_size_shift;

    // Optional-input presence flags (1 = tensor present, 0 = nullptr)
    uint32_t has_topk_length;
    uint32_t has_seqused_kv;
    uint32_t has_attn_sink;
    // GLM53 phase4b lse switch.
    uint32_t has_softmax_lse;

    // Physical KV buffer size in bytes (num_blocks * block_size * PACKED_BYTES).
    // The gather range guard must use this physical bound, not the logical
    // s_kv_max capacity, when indices are remapped to physical slots (KVAF).
    uint64_t kv_size_bytes;
};

#endif // __GLM53_HYBRID_SPARSE_MLA_TILING_DATA_H__
