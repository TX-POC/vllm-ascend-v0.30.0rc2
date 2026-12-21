/**
 * Registered tiling data for Glm53HybridSparseMla (host side only).
 * Field order and types must exactly match Glm53HybridSparseMlaTilingData
 * in op_kernel/glm53_hybrid_sparse_mla_tiling_data.h.
 */
#ifndef GLM53_HYBRID_SPARSE_MLA_TILING_H
#define GLM53_HYBRID_SPARSE_MLA_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(Glm53HybridSparseMlaTilingDataReg)
    TILING_DATA_FIELD_DEF(int32_t, stride_q_s_q);
    TILING_DATA_FIELD_DEF(int32_t, stride_q_h_q);
    TILING_DATA_FIELD_DEF(int32_t, stride_kv_block);
    TILING_DATA_FIELD_DEF(uint32_t, page_block_size);
    TILING_DATA_FIELD_DEF(uint32_t, s_kv_max);
    TILING_DATA_FIELD_DEF(int32_t, stride_indices_s_q);
    TILING_DATA_FIELD_DEF(int32_t, topk);
    TILING_DATA_FIELD_DEF(float, sm_scale);
    TILING_DATA_FIELD_DEF(float, rescale_threshold_div_sm_scale);
    TILING_DATA_FIELD_DEF(uint32_t, total_q);
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, num_topk_blocks_max);
    TILING_DATA_FIELD_DEF(uint32_t, page_block_size_shift);
    TILING_DATA_FIELD_DEF(uint32_t, has_topk_length);
    TILING_DATA_FIELD_DEF(uint32_t, has_seqused_kv);
    TILING_DATA_FIELD_DEF(uint32_t, has_attn_sink);
    // GLM53 phase4b lse switch.
    TILING_DATA_FIELD_DEF(uint32_t, has_softmax_lse);
    // Physical KV buffer size in bytes.
    TILING_DATA_FIELD_DEF(uint64_t, kv_size_bytes);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Glm53HybridSparseMla, Glm53HybridSparseMlaTilingDataReg)

}  // namespace optiling

#endif  // GLM53_HYBRID_SPARSE_MLA_TILING_H
