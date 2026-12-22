/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: CANN-2.0
 *
 * \file glm53_hybrid_sparse_mla_tiling.cpp
 * \brief Host tiling: fills the scalar-only Glm53HybridSparseMlaTilingData.
 */
#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/glm53_hybrid_sparse_mla_tiling_data.h"
#include "../op_kernel/glm53_hybrid_sparse_mla_tiling_key.h"
#include "glm53_hybrid_sparse_mla_tiling.h"

namespace optiling {

using namespace Ops::Transformer::OpTiling;

// Constants must match glm53_hybrid_sparse_mla_kernel.h
static constexpr int32_t H_Q = 64;
static constexpr int32_t D_QK = 576;   // 512 NoPE + 64 RoPE
static constexpr int32_t PACKED_BYTES = 656;
static constexpr uint32_t GRID_SHAPE = 32;
static constexpr uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;
static constexpr float RESCALE_THRESHOLD = 6.0f;

// input indices
static constexpr uint32_t IDX_QUERY = 0;
static constexpr uint32_t IDX_KEY = 1;
static constexpr uint32_t IDX_INDICES = 2;
// GLM53 logical indices + block_table.
static constexpr uint32_t IDX_BLOCK_TABLE = 3;
static constexpr uint32_t IDX_TOPK_LEN = 4;   // optional
static constexpr uint32_t IDX_SEQUSED_KV = 5; // optional
// GLM53 phase3 batch mapping: actual_seq_lengths_query / cum_query_lens.
static constexpr uint32_t IDX_Q_CU_LENS = 6; // optional

// attr indices (order matches def.cpp)
static constexpr uint32_t ATTR_SCALE = 0;
static constexpr uint32_t ATTR_PAGE_BLOCK_SIZE = 1;
static constexpr uint32_t ATTR_S_KV_MAX = 2;
static constexpr uint32_t ATTR_NUM_TOPK_BLOCKS_MAX = 3;
// GLM53 phase4b lse switch.
static constexpr uint32_t ATTR_RETURN_SOFTMAX_LSE = 4;

struct Glm53HybridSparseMlaCompileInfo {};

// GLM53 precompute physical indices: reserve row-major int32 storage after
// the existing system workspace.
static ge::graphStatus GetWorkspaceSize(gert::TilingContext *context)
{
    size_t *ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);

    const gert::StorageShape *qShape = context->GetInputShape(IDX_QUERY);
    const gert::StorageShape *idxShape = context->GetInputShape(IDX_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context, qShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, idxShape);

    int64_t totalQ = qShape->GetOriginShape().GetDim(0);
    int64_t topk = idxShape->GetOriginShape().GetDim(1);
    OP_CHECK_IF(totalQ <= 0 || topk <= 0,
        OP_LOGE(context, "invalid query/indices shape for precompute workspace"),
        return ge::GRAPH_FAILED);

    size_t physBytes = (size_t)totalQ * (size_t)topk * sizeof(int32_t);
    physBytes = (physBytes + 511u) & ~(size_t)511u;
    ws[0] = WS_SYS_SIZE + physBytes;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Glm53HybridSparseMlaTilingFunc(gert::TilingContext *context)
{
    OP_LOGD(context->GetNodeName(), "Begin Glm53HybridSparseMlaTilingFunc");

    // ---- shapes ----
    // In CANN 9.2.1 TilingContext::GetInputShape() returns const StorageShape*.
    const gert::StorageShape *qShape = context->GetInputShape(IDX_QUERY);
    OP_CHECK_NULL_WITH_CONTEXT(context, qShape);
    OP_CHECK_IF(qShape->GetOriginShape().GetDimNum() != 3,
        OP_LOGE(context, "query must be [T,H_Q,D_QK]"), return ge::GRAPH_FAILED);
    int64_t totalQ = qShape->GetOriginShape().GetDim(0);

    const gert::StorageShape *kShape = context->GetInputShape(IDX_KEY);
    OP_CHECK_NULL_WITH_CONTEXT(context, kShape);
    OP_CHECK_IF(kShape->GetOriginShape().GetDimNum() < 2,
        OP_LOGE(context, "key must be [num_blocks, block_size, ...]"), return ge::GRAPH_FAILED);
    int64_t pageBlockSize = kShape->GetOriginShape().GetDim(1);
    int64_t numKvBlocks = kShape->GetOriginShape().GetDim(0);
    OP_CHECK_IF(numKvBlocks <= 0,
        OP_LOGE(context, "key num_blocks must be > 0"), return ge::GRAPH_FAILED);

    const gert::StorageShape *idxShape = context->GetInputShape(IDX_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context, idxShape);
    OP_CHECK_IF(idxShape->GetOriginShape().GetDimNum() != 2,
        OP_LOGE(context, "sparse_indices must be [T,topk]"), return ge::GRAPH_FAILED);
    int64_t topk = idxShape->GetOriginShape().GetDim(1);

    // GLM53 logical indices + block_table.
    const gert::StorageShape *btShape = context->GetInputShape(IDX_BLOCK_TABLE);
    OP_CHECK_NULL_WITH_CONTEXT(context, btShape);
    OP_CHECK_IF(btShape->GetOriginShape().GetDimNum() != 2,
        OP_LOGE(context, "block_table must be [T, max_blocks_per_batch]"), return ge::GRAPH_FAILED);
    int64_t blockTableRows = btShape->GetOriginShape().GetDim(0);
    int64_t maxBlockNumPerBatch = btShape->GetOriginShape().GetDim(1);

    // GLM53 phase3 batch mapping: when qcu is present, block_table is [B,...].
    // Without qcu, keep the v18 legacy [T,...] contract.
    int64_t numRequests = totalQ;
    const gert::StorageShape *qcuShape = context->GetInputShape(IDX_Q_CU_LENS);
    if (qcuShape != nullptr) {
        OP_CHECK_IF(qcuShape->GetOriginShape().GetDimNum() != 1,
            OP_LOGE(context, "actual_seq_lengths_query must be [B]"), return ge::GRAPH_FAILED);
        numRequests = qcuShape->GetOriginShape().GetDim(0);
        OP_CHECK_IF(numRequests <= 0 || numRequests > totalQ,
            OP_LOGE(context, "invalid actual_seq_lengths_query length"), return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(blockTableRows < numRequests,
        OP_LOGE(context, "block_table rows must be >= request count"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(maxBlockNumPerBatch <= 0,
        OP_LOGE(context, "block_table max_blocks must be > 0"), return ge::GRAPH_FAILED);

    // ---- attrs ----
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float *scalePtr = attrs->GetAttrPointer<float>(ATTR_SCALE);
    OP_CHECK_NULL_WITH_CONTEXT(context, scalePtr);
    const int64_t *pbPtr = attrs->GetAttrPointer<int64_t>(ATTR_PAGE_BLOCK_SIZE);
    OP_CHECK_NULL_WITH_CONTEXT(context, pbPtr);
    const int64_t *sKvMaxPtr = attrs->GetAttrPointer<int64_t>(ATTR_S_KV_MAX);
    OP_CHECK_NULL_WITH_CONTEXT(context, sKvMaxPtr);
    const bool *returnLsePtr = attrs->GetAttrPointer<bool>(ATTR_RETURN_SOFTMAX_LSE);
    uint32_t hasSoftmaxLse = (returnLsePtr != nullptr && *returnLsePtr) ? 1u : 0u;

    float smScale = *scalePtr;
    uint32_t pageBlockSizeAttr = (uint32_t)(*pbPtr > 0 ? *pbPtr : pageBlockSize);
    if (pageBlockSizeAttr == 0) pageBlockSizeAttr = (uint32_t)pageBlockSize;
    OP_CHECK_IF(pageBlockSizeAttr == 0,
        OP_LOGE(context, "page_block_size is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF((pageBlockSizeAttr & (pageBlockSizeAttr - 1)) != 0,
        OP_LOGE(context, "page_block_size must be power of 2"), return ge::GRAPH_FAILED);

    // ---- optional-input presence ----
    uint32_t hasTopkLen = context->GetInputShape(IDX_TOPK_LEN) != nullptr ? 1u : 0u;
    uint32_t hasSequsedKv = context->GetInputShape(IDX_SEQUSED_KV) != nullptr ? 1u : 0u;
    // attn_sink is the 2nd output, index 1
    uint32_t hasSink = context->GetOutputShape(1) != nullptr ? 1u : 0u;

    // ---- fill tiling data ----
    Glm53HybridSparseMlaTilingDataReg td;

    td.set_stride_q_s_q(H_Q * D_QK);
    td.set_stride_q_h_q(D_QK);
    td.set_stride_kv_block((int32_t)(pageBlockSizeAttr * PACKED_BYTES));
    td.set_page_block_size(pageBlockSizeAttr);
    td.set_s_kv_max((uint32_t)(*sKvMaxPtr > 0 ? *sKvMaxPtr : pageBlockSizeAttr));
    td.set_stride_indices_s_q((int32_t)topk);
    td.set_topk((int32_t)topk);
    td.set_sm_scale(smScale);
    td.set_rescale_threshold_div_sm_scale(smScale > 0.0f ? (RESCALE_THRESHOLD / smScale) : RESCALE_THRESHOLD);
    td.set_total_q((uint32_t)totalQ);
    td.set_batch((uint32_t)numRequests);  // GLM53 phase3 batch mapping: B when qcu present
    uint32_t numBlocksMax = (uint32_t)((topk + 63) / 64);
    td.set_num_topk_blocks_max(numBlocksMax);

    // fast div-mod by page_block_size (power of two)
    uint32_t shift = 0;
    while ((1u << shift) < pageBlockSizeAttr) shift++;
    td.set_page_block_size_shift(shift);

    td.set_has_topk_length(hasTopkLen);
    td.set_has_seqused_kv(hasSequsedKv);
    td.set_has_attn_sink(hasSink);
    td.set_has_softmax_lse(hasSoftmaxLse);
    // Physical KV byte bound for the gather range guard.
    td.set_kv_size_bytes((uint64_t)numKvBlocks * (uint64_t)pageBlockSizeAttr *
                         (uint64_t)PACKED_BYTES);

    // ---- launch config ----
    uint32_t blockDim = (uint32_t)totalQ < GRID_SHAPE ? (uint32_t)totalQ : GRID_SHAPE;
    if (blockDim == 0) blockDim = 1;
    context->SetBlockDim(blockDim);
    context->SetTilingKey(GLM53_HYBRID_SPARSE_MLA_MODE_DEFAULT);
    OP_CHECK_IF(context->GetRawTilingData() == nullptr,
        OP_LOGE(context, "GetRawTilingData is null"), return ge::GRAPH_FAILED);
    td.SaveToBuffer(context->GetRawTilingData()->GetData(),
                    context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(td.GetDataSize());

    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize failed"), return ge::GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(), "End Glm53HybridSparseMlaTilingFunc");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGlm53HybridSparseMla(
    [[maybe_unused]] gert::TilingParseContext *context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Glm53HybridSparseMla)
    .Tiling(Glm53HybridSparseMlaTilingFunc)
    .TilingParse<Glm53HybridSparseMlaCompileInfo>(TilingParseForGlm53HybridSparseMla);

} // namespace optiling
