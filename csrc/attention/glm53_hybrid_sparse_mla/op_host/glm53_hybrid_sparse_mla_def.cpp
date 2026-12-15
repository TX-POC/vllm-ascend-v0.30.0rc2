/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: CANN-2.0
 *
 * \file glm53_hybrid_sparse_mla_def.cpp
 * \brief Operator definition for the GLM-5.3 hybrid sparse MLA kernel.
 */
#include "register/op_def_registry.h"

namespace ops {

class Glm53HybridSparseMla : public OpDef {
public:
    explicit Glm53HybridSparseMla(const char *name) : OpDef(name)
    {
        // Q: [T, H_Q, D_QK] TND, BF16
        this->Input("query")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        // paged C8 packed KV: row = 656B mixed byte buffer
        //   [0..511]   FP8-E4M3FN quantized NoPE
        //   [512..639] BF16 RoPE
        //   [640..655] 4 x FP32 scale
        // dtype is declared FP8 to match the Python-side tensor; the device
        // kernel consumes the whole buffer as raw uint8_t bytes.
        this->Input("key")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        // GLM53 logical indices + block_table.
        this->Input("sparse_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("block_table")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("topk_length")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("seqused_kv")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        // GLM53 phase3 batch mapping: cumulative query lengths [B].
        this->Input("actual_seq_lengths_query")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("attention_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND});
        this->Output("attn_sink")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND});
        // GLM53 phase4 output contract: [1, T, H_Q] FP32 LSE stats.
        this->Output("softmax_max")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND});
        this->Output("softmax_sum")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND});

        // Attributes consumed by host tiling to build HybridParams scalars.
        this->Attr("scale_value").AttrType(REQUIRED).Float(0.0);
        this->Attr("page_block_size").AttrType(REQUIRED).Int(128);
        this->Attr("s_kv_max").AttrType(REQUIRED).Int(0);
        this->Attr("num_topk_blocks_max").AttrType(OPTIONAL).Int(0);
        // GLM53 phase4b lse switch.
        this->Attr("return_softmax_lse").AttrType(OPTIONAL).Bool(false);

        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true);
        this->AICore().AddConfig("ascend950", aicore_config);
    }
};

OP_ADD(Glm53HybridSparseMla);
} // namespace ops
