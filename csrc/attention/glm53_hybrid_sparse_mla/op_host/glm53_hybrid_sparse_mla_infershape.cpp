/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: CANN-2.0
 *
 * \file glm53_hybrid_sparse_mla_infershape.cpp
 * \brief Output attention_out : [T, H_Q, D_VO] with D_VO = 512.
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_Q = 0;
static constexpr int64_t IDX_OUT = 0;
static constexpr int64_t H_Q = 64;
static constexpr int64_t D_VO = 512;
static constexpr size_t Q_DIM_NUM = 3;

static graphStatus InferShapeGlm53HybridSparseMla(gert::InferShapeContext *context)
{
    OP_LOGD(context->GetNodeName(), "Begin InferShapeGlm53HybridSparseMla");

    const gert::Shape *qShape = context->GetInputShape(IDX_Q);
    OP_CHECK_NULL_WITH_CONTEXT(context, qShape);
    OP_CHECK_IF(qShape->GetDimNum() != Q_DIM_NUM,
        OP_LOGE(context, "query must be 3-D [T,H_Q,D_QK]"), return GRAPH_FAILED);

    gert::Shape *outShape = context->GetOutputShape(IDX_OUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    outShape->SetDimNum(Q_DIM_NUM);
    outShape->SetDim(0, qShape->GetDim(0));   // T
    outShape->SetDim(1, H_Q);
    outShape->SetDim(2, D_VO);

    // Optional attn_sink output [H_Q]
    gert::Shape *sinkShape = context->GetOutputShape(1);
    if (sinkShape != nullptr) {
        sinkShape->SetDimNum(1);
        sinkShape->SetDim(0, H_Q);
    }

    OP_LOGD(context->GetNodeName(), "End InferShapeGlm53HybridSparseMla");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Glm53HybridSparseMla).InferShape(InferShapeGlm53HybridSparseMla);
} // namespace ops
