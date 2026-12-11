/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */
#ifndef GLM53_HYBRID_SPARSE_MLA_TORCH_ADPT_H
#define GLM53_HYBRID_SPARSE_MLA_TORCH_ADPT_H

namespace vllm_ascend {

namespace {

// GLM53 phase4d cached zero sink.
// The sink is output-only and is never written by the kernel, so a single
// zero tensor can be reused for all calls on the same device.
static at::Tensor get_cached_zero_sink(const at::Tensor &query)
{
    constexpr int64_t H_Q = 64;
    static at::Tensor cached;
    if (!cached.defined() || cached.device() != query.device() ||
        cached.dtype() != at::kFloat || cached.numel() != H_Q) {
        cached = at::zeros({H_Q}, query.options().dtype(at::kFloat));
    }
    return cached;
}

// GLM53 phase4d cached zero sink + phase4b lse switch:
//   attention_out [T, H_Q, D_VO] BF16
//   attn_sink     [H_Q] FLOAT, cached deterministic zeros
//   softmax_max/sum [1, T, H_Q] FLOAT when return_softmax_lse=True,
//                   empty tensors otherwise.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
construct_glm53_hybrid_sparse_mla_output_tensor(
    const at::Tensor &query, bool return_softmax_lse)
{
    constexpr int64_t DIM_0 = 0;
    constexpr int64_t DIM_1 = 1;
    constexpr int64_t D_VO = 512;
    constexpr int64_t H_Q = 64;

    TORCH_CHECK(query.dim() == 3,
                "glm53_hybrid_sparse_mla: query must be [T,H_Q,D_QK], got dim ",
                query.dim());

    at::Tensor attention_out = at::empty(
        {query.size(DIM_0), query.size(DIM_1), D_VO},
        query.options().dtype(at::kBFloat16));
    // GLM53 phase4d cached zero sink: no per-call fill, no kernel sink write.
    at::Tensor attn_sink = get_cached_zero_sink(query);
    // GLM53 phase4b lse switch: empty outputs on the default fast path.
    at::Tensor softmax_max;
    at::Tensor softmax_sum;
    if (return_softmax_lse) {
        softmax_max = at::empty(
            {1, query.size(DIM_0), query.size(DIM_1)},
            query.options().dtype(at::kFloat));
        softmax_sum = at::empty(
            {1, query.size(DIM_0), query.size(DIM_1)},
            query.options().dtype(at::kFloat));
    } else {
        softmax_max = at::empty({0}, query.options().dtype(at::kFloat));
        softmax_sum = at::empty({0}, query.options().dtype(at::kFloat));
    }
    return std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>(
        attention_out, attn_sink, softmax_max, softmax_sum);
}

}  // namespace

// GLM53 logical indices + block_table.
// Schema (see torch_binding.cpp):
//   npu_glm53_hybrid_sparse_mla(Tensor query, Tensor key, Tensor sparse_indices,
//       Tensor block_table, float scale_value, *, Tensor? topk_length=None, Tensor? seqused_kv=None,
//       Tensor? actual_seq_lengths_query=None,
//       int page_block_size=128, int s_kv_max=0, int num_topk_blocks_max=0,
//       bool return_softmax_lse=False)
//       -> (Tensor attention_out, Tensor attn_sink, Tensor softmax_max, Tensor softmax_sum)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
npu_glm53_hybrid_sparse_mla(
    const at::Tensor &query,
    const at::Tensor &key,
    const at::Tensor &sparse_indices,
    const at::Tensor &block_table,
    double scale_value,
    const c10::optional<at::Tensor> &topk_length,
    const c10::optional<at::Tensor> &seqused_kv,
    const c10::optional<at::Tensor> &actual_seq_lengths_query,
    int64_t page_block_size,
    int64_t s_kv_max,
    int64_t num_topk_blocks_max,
    bool return_softmax_lse)
{
    TORCH_CHECK(query.numel() > 0, "glm53_hybrid_sparse_mla: query is empty.");
    TORCH_CHECK(key.numel() > 0, "glm53_hybrid_sparse_mla: key is empty.");
    TORCH_CHECK(sparse_indices.numel() > 0,
                "glm53_hybrid_sparse_mla: sparse_indices is empty.");
    TORCH_CHECK(block_table.numel() > 0,
                "glm53_hybrid_sparse_mla: block_table is empty.");

    auto output = construct_glm53_hybrid_sparse_mla_output_tensor(
        query, return_softmax_lse);
    at::Tensor attention_out = std::get<0>(output);
    at::Tensor attn_sink = std::get<1>(output);
    at::Tensor softmax_max = std::get<2>(output);
    at::Tensor softmax_sum = std::get<3>(output);

    // Generated aclnn API name = "aclnn" + OpDef class name.
    // EXEC_NPU_CMD resolves symbols dynamically; arg order is
    // inputs, attrs, outputs (workspace/executor appended by the macro).
    EXEC_NPU_CMD(
        aclnnGlm53HybridSparseMla,
        query,
        key,
        sparse_indices,
        block_table,
        topk_length,
        seqused_kv,
        actual_seq_lengths_query,
        scale_value,
        page_block_size,
        s_kv_max,
        num_topk_blocks_max,
        return_softmax_lse,
        attention_out,
        attn_sink,
        softmax_max,
        softmax_sum);

    return std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>(
        attention_out, attn_sink, softmax_max, softmax_sum);
}

}  // namespace vllm_ascend

#endif  // GLM53_HYBRID_SPARSE_MLA_TORCH_ADPT_H
