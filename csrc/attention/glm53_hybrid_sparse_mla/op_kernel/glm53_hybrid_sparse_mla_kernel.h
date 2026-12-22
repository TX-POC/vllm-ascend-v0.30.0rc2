#pragma once

// ============================================================================
// GLM-5.3 (non-Flash) Sparse MLA Hybrid Kernel
// ----------------------------------------------------------------------------
// Design: keep GLM's input/output skeleton (TND Q, paged C8 packed KV, topk
// indices, TND output), but internally adopt FlashMLA's scheduling / memory
// plan / skip-scale pipeline.
//
// Key differences vs FMLA V41:
//   * QK = 512 NoPE + 64 RoPE = 576  (FMLA: D_QK = D_VO = 512)
//   * C8 packed KV row = 656 B, UB pitch = 672 B
//       [0..511]   512 B quantized NoPE (INT8 / FP8-E4M3)
//       [512..639] 128 B BF16 RoPE (64 elems)
//       [640..655] 16 B scale (4 x FP32, granularity 128)
//   * QK GEMM split into 5 tiles: 4 x 128 (NoPE) + 1 x 64 (RoPE, L0B[0] reuse)
//   * Dequant uses GLM C8 path (per-128 FP32 scale + RoPE concat), not V41 ue8m0
//
// NOTE: This file follows the FMLA Ascend C / C-API coding style (arch35,
// 1 AIC + 2 AIV per CTA). It is a self-contained kernel skeleton with the
// critical data paths spelled out. Hardware-specific intrinsics and the
// host-side launcher wrapper follow the exact patterns in FlashMLA's
// prefill/sparse/{config.h,kernel_body.h}. See glm53_hybrid_kernel_design.md.
// ============================================================================

#include <cstdint>
#include <type_traits>
#include <limits>
#include <algorithm>

#include "acl/acl.h"
#include "kernel_operator.h"
#include "c_api/asc_simd.h"

using namespace AscendC;

namespace glm53 {
namespace hybrid {
namespace sparse_fwd {

// MicroAPI cast traits for the QSFA FP32-precision dequant path.
// fp8/int8 -> fp32 (unknown rounding; values are exact in fp32)
static constexpr MicroAPI::CastTrait CT_FP8_TO_F32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr MicroAPI::CastTrait CT_I8_TO_F16 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr MicroAPI::CastTrait CT_F16_TO_F32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
// fp32 -> bf16 with round-to-nearest-even (CAST_RINT), no saturation
static constexpr MicroAPI::CastTrait CT_F32_TO_BF16 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// ----------------------------------------------------------------------------
// 0. Baseline vector-width helpers (mirrors FMLA config.h)
// ----------------------------------------------------------------------------
static constexpr uint32_t NUM_BF16_IN_VEC  = 256 / sizeof(bfloat16_t);   // 128
static constexpr uint32_t NUM_FLOAT_IN_VEC = 256 / sizeof(float);  // 64
static constexpr uint32_t NUM_UINT32_IN_VEC = 256 / sizeof(uint32_t); // 64
static constexpr uint32_t NUM_UINT64_IN_VEC = 256 / sizeof(uint64_t); // 32

__aicore__ static constexpr uint32_t constexpr_max(uint32_t a, uint32_t b) {
    return a > b ? a : b;
}

// ----------------------------------------------------------------------------
// 1. Model / tile constants
// ----------------------------------------------------------------------------
static constexpr uint32_t H_Q              = 64;
static constexpr uint32_t MMA_M            = H_Q;              // 64, ceil(64,32)
static constexpr uint32_t NUM_VEC_PER_AI   = 2;                // 1 AIC + 2 AIV
static constexpr uint32_t MMA_M_PER_V      = MMA_M / NUM_VEC_PER_AI;  // 32

static constexpr uint32_t D_NOPE           = 512;
static constexpr uint32_t D_ROPE           = 64;
static constexpr uint32_t D_QK             = D_NOPE + D_ROPE;  // 576
static constexpr uint32_t D_VO             = 512;              // V / output

static constexpr uint32_t SCALE_GRAN       = 128;
static constexpr uint32_t NUM_SCALES       = D_NOPE / SCALE_GRAN;   // 4

// C8 packed row geometry
static constexpr uint32_t PACKED_BYTES     = 656;   // 512 + 128 + 16
static constexpr uint32_t UB_TOKEN_BYTES   = 672;   // ceil(656,32)
static constexpr uint32_t ROPE_BYTE_OFFSET = 512;
static constexpr uint32_t SCALE_BYTE_OFFSET = 640;

static constexpr uint32_t B_TOPK           = 64;
static constexpr uint32_t B_TOPK_PER_V     = B_TOPK / NUM_VEC_PER_AI;   // 32
static constexpr uint32_t INDEX_BLOCK_SIZE = 640;
// Runtime passes a workspace base whose usable region starts at offset 0.
// The previous +16MB offset fell outside the mapped workspace and caused MTE
// error 95 (invalid GM address).
static constexpr uint32_t GLM53_PRECOMPUTE_WS_SYS_SIZE = 0U;
static constexpr uint32_t NUM_INDEX_BUFS   = 4;

static constexpr uint32_t L12L0_TILE       = 128;
static constexpr uint32_t QK_NOPE_TILES    = D_NOPE / L12L0_TILE;       // 4
static constexpr uint32_t QK_ROPE_TILE_DIM = D_ROPE;                    // 64
static constexpr uint32_t QK_NUM_MMA       = QK_NOPE_TILES + 1;         // 5

static constexpr uint32_t FRACTAL_H        = 16;
static constexpr uint32_t FRACTAL_W        = 16;

static constexpr uint32_t OUTPUT_FRAG_D    = 128;
static constexpr uint32_t NUM_OUTPUT_FRAG  = D_VO / OUTPUT_FRAG_D;      // 4
static constexpr uint32_t NUM_OUTPUT_FRAG_BUFS = 2;

static constexpr uint32_t NUM_L0A_BUFS     = 4;
static constexpr uint32_t NUM_L1_Q_BUFS    = 2;
static constexpr uint32_t NUM_L1_KV_BUFS   = 4;
static constexpr uint32_t NUM_UB_KV_BUFS   = 3;

static constexpr uint32_t GRID_SHAPE       = 32;
static constexpr uint32_t SYSTOLIC_DEPTH   = 6;
// GLM53 phase5a S/P 2-buffer.
static constexpr uint32_t P_BUF_NUM        = 2;
static constexpr uint32_t S_BUF_NUM        = 2;
static constexpr uint32_t RESCALE_THRESHOLD = 6;
static constexpr float    RESCALE_THRESHOLD_F = 6.0f;

static constexpr uint32_t NZ_KV_ROWS       = B_TOPK_PER_V + 1;   // 33
static constexpr bool     HAVE_ATTN_SINK   = false;  // GLM-5.3 hybrid: no sink by default

// ----------------------------------------------------------------------------
// 2. Buffer plans
// ----------------------------------------------------------------------------
struct UnifiedBufferPlan {
    // raw gathered packed C8 KV rows (3-stage pipeline), pitch = UB_TOKEN_BYTES
    uint8_t  gathered_kv[NUM_UB_KV_BUFS][B_TOPK_PER_V][UB_TOKEN_BYTES];

    // dequantized + ND2NZ KV: [0..511]=NoPE(V), [512..575]=RoPE ; +1 row pad
    bfloat16_t kv_in_nz[NZ_KV_ROWS][D_QK];

    // output accumulation (O fragments in float)
    float    output_accum[MMA_M_PER_V][D_VO];
    float    cur_o_frag[NUM_OUTPUT_FRAG_BUFS][MMA_M_PER_V][OUTPUT_FRAG_D];

    // GLM53 phase5a S/P 2-buffer: P float NZ [2][32*64].
    float    p[P_BUF_NUM][MMA_M_PER_V * B_TOPK];
    float    attn_sink[MMA_M_PER_V];

    // online-softmax stats (NOT scaled by sm_scale unless noted)
    float    row_max[2][constexpr_max(MMA_M_PER_V * 2, NUM_FLOAT_IN_VEC)];
    float    row_max_for_o[2][constexpr_max(MMA_M_PER_V * 2, NUM_FLOAT_IN_VEC)];
    float    row_sum[2][constexpr_max(MMA_M_PER_V * 2, NUM_FLOAT_IN_VEC)];
    float    row_denorm[2][constexpr_max(MMA_M_PER_V, NUM_FLOAT_IN_VEC)];
    float    row_scales[2][2][NUM_FLOAT_IN_VEC];
    // GLM53 phase4 output contract: true QSFA stats staging.
    float    lse_max_stage[2][constexpr_max(MMA_M_PER_V, NUM_FLOAT_IN_VEC)];
    float    lse_sum_stage[2][constexpr_max(MMA_M_PER_V, NUM_FLOAT_IN_VEC)];
    float    row_max_max_delta[2][2];

    // raw topk indices
    alignas(32) int32_t  indices[INDEX_BLOCK_SIZE];
    // GLM53 precompute physical indices: staging row for block_table lookup.
    alignas(256) int32_t block_table_ub[INDEX_BLOCK_SIZE];

    // pair-gather2 descriptors (VF precomputed)
    alignas(32) int64_t  global_kv_ptr_offset[INDEX_BLOCK_SIZE / 2];
    alignas(32) int64_t  src_stride_in_gather2[INDEX_BLOCK_SIZE / 2];
    // PERF_singleValidPair_v2: per-pair burst count (0/1/2) precomputed by
    // process_kv_index_vf. A (valid, invalid) pair gathers only the valid
    // lane (n_burst=1) instead of dropping the whole pair (n_burst=0).
    alignas(32) uint32_t gather_nburst[INDEX_BLOCK_SIZE / 2];
    alignas(32) uint32_t smaller_indices[NUM_INDEX_BUFS][INDEX_BLOCK_SIZE / 2];
    alignas(32) uint32_t larger_indices[NUM_INDEX_BUFS][INDEX_BLOCK_SIZE / 2];
    // FP32 scales are read in-place from the packed row (byte 640) by the
    // MicroAPI dequant VF; no separate staging buffer is needed.
};
static_assert(sizeof(UnifiedBufferPlan) <= 256 * 1024,
              "Hybrid UB plan exceeds 256KB");

// SSBUF: cross-core skip-scale vote. Independent hardware, not in UB budget.
struct SSBufferPlan {
    uint32_t is_rescale_triggered[8][8][NUM_VEC_PER_AI];
};

struct CrossCoreFlags {
    // GLM53 phase5a S/P 2-buffer: flag bases are per-slot.
    // C -> V
    static constexpr uint32_t UBUF_P_FULL       = 0;                       // [P_BUF_NUM]
    static constexpr uint32_t L1_S_EMPTY        = UBUF_P_FULL + P_BUF_NUM;  // [S_BUF_NUM]
    static constexpr uint32_t SS_BUFFER_C2V     = L1_S_EMPTY + S_BUF_NUM;
    static constexpr uint32_t UBUF_O_FRAG_FULL  = SS_BUFFER_C2V + 1;        // [2]
    static constexpr uint32_t L1_KV_BUF_EMPTY   = UBUF_O_FRAG_FULL + NUM_OUTPUT_FRAG_BUFS; // [4]
    // V -> C
    static constexpr uint32_t UBUF_P_EMPTY      = 0;                       // [P_BUF_NUM]
    static constexpr uint32_t L1_S_FULL         = UBUF_P_EMPTY + P_BUF_NUM; // [S_BUF_NUM]
    static constexpr uint32_t SS_BUFFER_V2C     = L1_S_FULL + S_BUF_NUM;
    // Tagged O-fragment handshake (instead of one fungible EMPTY credit):
    //   FREE[b]           : frag_buf b is completely consumed and may be reused
    //                       by the next copy-out (set after i = b + N).
    //   HEAD_CONSUMED[b]  : the head fragment (i = b) of *this* copy-out has
    //                       been consumed; the tail fragment (i = b + N) may now
    //                       overwrite the same physical buffer.
    // With a single EMPTY flag the two roles were fungible, so the cube could
    // consume the previous copy-out's credits and clobber buf b before the AIV
    // read the head fragment. Separate per-role credits tag each copy-out.
    static constexpr uint32_t UBUF_O_FRAG_FREE  = SS_BUFFER_V2C + 1;        // [NUM_OUTPUT_FRAG_BUFS]
    static constexpr uint32_t UBUF_O_FRAG_HEAD_CONSUMED = UBUF_O_FRAG_FREE + NUM_OUTPUT_FRAG_BUFS;
    static constexpr uint32_t L1_KV_BUF_FULL    = UBUF_O_FRAG_HEAD_CONSUMED + NUM_OUTPUT_FRAG_BUFS; // [4]
};

struct VectorCoreFlags {
    static constexpr uint32_t S_FULL              = 0;  // V -> MTE3
    static constexpr uint32_t ATTN_SINK_FULL      = 2;
    static constexpr uint32_t ROW_MAX_DELTA_FULL  = 0;  // MTE2/V -> S
};

struct CubeCoreFlags {
    static constexpr uint32_t L1_Q_FULL  = 0;   // [2] MTE2 -> MTE1
    static constexpr uint32_t L1_Q_EMPTY = 0;   // [2] MTE1 -> MTE2
    static constexpr uint32_t L0C_O_FULL = 0;   // M -> FIX
    static constexpr uint32_t L0C_O_EMPTY = 0;  // FIX -> M
};

struct VectorBufID {
    static constexpr uint32_t RAW_INDICES        = 0;
    static constexpr uint32_t PROCESSED_INDICES  = 1;
    static constexpr uint32_t FINAL_LSE          = 2;  // [2]
    static constexpr uint32_t O_ACCUM            = 4;  // [NUM_OUTPUT_FRAG]
    static constexpr uint32_t GATHERED_KV        = 8;  // [NUM_UB_KV_BUFS]
    static constexpr uint32_t KV_IN_NZ           = GATHERED_KV + NUM_UB_KV_BUFS;
};

struct CubeBufID {
    static constexpr uint32_t L0A_BUF = 0;
    static constexpr uint32_t L0B_BUF = L0A_BUF + NUM_L0A_BUFS;
};

// L1 address plan, shared by AIV (ub2l1 push) and AIC (l12l0 reads).
// Per-token = D_QK * sizeof(bfloat16_t) = 1152 B; per buffer = B_TOPK_PER_V*1152 = 36KB.
// lo/hi split balances the two 256KB L1 bank groups.
struct L1Layout {
    static constexpr uint32_t Q_LO_BASE   = 0;
    static constexpr uint32_t KV_LO_BASE  = 72 * 1024;                       // 2 Q bufs
    // GLM53 phase5a S/P 2-buffer:
    //   S_BUF_STRIDE is in bf16 elements: 64*64 = 4096 elems = 8KB.
    //   S0 = 248KB..256KB (lo bank), S1 = 256KB..264KB (hi bank).
    static constexpr uint32_t S_BUF_STRIDE = MMA_M * B_TOPK;
    static constexpr uint32_t S_BASE      = 256 * 1024 - MMA_M * B_TOPK * sizeof(bfloat16_t);
    static constexpr uint32_t KV_HI_BASE  = 288 * 1024;
    static constexpr uint32_t Q_HI_BASE   = (512 - 72) * 1024;
    static constexpr uint32_t Q_BUF_STRIDE  = MMA_M_PER_V * D_QK;   // elements
    static constexpr uint32_t KV_BUF_STRIDE = B_TOPK_PER_V * D_QK;  // elements
};

// ----------------------------------------------------------------------------
// 3. Kernel params (GLM input/output skeleton, TND Q + paged C8 KV)
// ----------------------------------------------------------------------------
struct HybridParams {
    // Q: [total_q, H_Q, D_QK] TND
    __gm__ bfloat16_t* __restrict__ q;
    int32_t stride_q_s_q;   // = H_Q * D_QK for contiguous TND
    int32_t stride_q_h_q;   // = D_QK

    // paged KV: [num_blocks, block_size, H_KV=1, PACKED_BYTES]
    __gm__ uint8_t* __restrict__ kv;
    int32_t stride_kv_block;      // = block_size * PACKED_BYTES
    uint32_t page_block_size;
    uint32_t s_kv_max;            // seqused_kv upper bound for safety
    uint64_t kv_size_bytes;       // physical KV buffer bytes (0 => legacy)

    // GLM53 logical indices + block_table.
    // topk indices: [total_q, topk] logical token ids, invalid = -1
    __gm__ int32_t* __restrict__ indices;
    int32_t stride_indices_s_q;   // = topk
    int32_t topk;

    // GLM53 logical indices + block_table: [total_q, max_blocks_per_batch].
    __gm__ int32_t* __restrict__ block_table;

    // GLM53 precompute physical indices: [total_q, topk] in workspace GM.
    __gm__ int32_t* __restrict__ phys_indices;

    // per-request valid topk length (may be nullptr)
    __gm__ int32_t* __restrict__ topk_length;

    // per-request seqused_kv (for tail mask idx < seqused_kv[b])
    __gm__ int32_t* __restrict__ seqused_kv;

    // GLM53 phase3 batch mapping: cumulative query lengths [B].
    __gm__ int32_t* __restrict__ q_cu_lens;

    // output: [total_q, H_Q, D_VO] TND
    __gm__ bfloat16_t* __restrict__ out;

    // optional sink [H_Q]
    __gm__ float* __restrict__ attn_sink;

    // GLM53 phase4 output contract: [1, T, H_Q] LSE stats.
    __gm__ float* __restrict__ softmax_max;
    __gm__ float* __restrict__ softmax_sum;
    // GLM53 phase4b lse switch.
    uint32_t has_softmax_lse;

    float sm_scale;
    float rescale_threshold_div_sm_scale;  // RESCALE_THRESHOLD / sm_scale

    uint32_t total_q;      // T
    uint32_t batch;        // b
    uint32_t num_topk_blocks_max;
    uint32_t stream_id;
};

struct AuxParams {
    uint32_t page_block_size_shift;
};

// ----------------------------------------------------------------------------
// 4. Low-level helpers (mirrors FMLA kernel_body.h lines 15-83)
// ----------------------------------------------------------------------------
[[maybe_unused]] __simd_callee__ inline void asc_mul_i32_to_i64(
    vector_int64_t& dst0, vector_int64_t& dst1,
    vector_int32_t src0, vector_int32_t src1, vector_bool mask) {
    vector_int32_t lo, hi;
    asc_mull(lo, hi, src0, src1, mask);
    asc_intlv(*(vector_int32_t*)&dst0, *(vector_int32_t*)&dst1, lo, hi);
}

[[maybe_unused]] __simd_callee__ inline void asc_mul_add_i64_wo_intlv(
    vector_uint32_t& dst_lo, vector_uint32_t& dst_hi,
    vector_uint32_t src0, vector_uint32_t src1,
    vector_uint32_t bias_lo, vector_uint32_t bias_hi, vector_bool mask) {
    asc_mull(dst_lo, dst_hi, src0, src1, mask);
    vector_bool carry;
    asc_add(carry, dst_lo, dst_lo, bias_lo, mask);
    asc_addc(carry, dst_hi, dst_hi, bias_hi, carry, mask);
}

template<uint32_t MOD>
__aicore__ inline void plus_one_and_mod(uint32_t& t) {
    t += 1;
    t = (t >= MOD ? t - MOD : t);
}

template<pipe_t PIPE>
__aicore__ inline void cross_core_set_2aiv(uint32_t flag_id) {
    if ASC_IS_AIC {
        AscendC::CrossCoreSetFlag<4, PIPE>(flag_id);
        AscendC::CrossCoreSetFlag<4, PIPE>(flag_id + 16);
    }
}
template<pipe_t PIPE>
__aicore__ inline void cross_core_wait_2aiv(uint32_t flag_id) {
    if ASC_IS_AIC {
        AscendC::CrossCoreWaitFlag<4, PIPE>(flag_id);
        AscendC::CrossCoreWaitFlag<4, PIPE>(flag_id + 16);
    }
}

// Forward declaration (used by process_kv_index_vf, defined below).
[[maybe_unused]] __simd_callee__ inline void asc_storealign_postupdate_i64x2(
    __ubuf__ int64_t*& dst, const vector_int64_t& s0, const vector_int64_t& s1,
    vector_bool full);

// ----------------------------------------------------------------------------
// GLM53 physical-index sanitize. Callers already pass KV-cache physical slots
// (KVAF LIDU output / lightning-indexer PA addressing); the kernel must NOT
// apply block_table again. Convert only invalid entries (negative, outside the
// physical slot capacity, or past the valid topk length) to the -1 sentinel.
__simd_vf__ void sanitize_physical_indices_vf(
    __ubuf__ int32_t* indices,
    int32_t valid_len,
    uint32_t s_kv) {
    vector_bool full = asc_create_mask_b32(PAT_ALL);

    vector_int32_t lane;
    asc_arange(lane, 0);
    vector_bool lane_bad;
    asc_ge_scalar(lane_bad, lane, valid_len, full);

    vector_int32_t v_invalid;
    asc_duplicate_scalar(v_invalid, -1);

    __ubuf__ int32_t* rd = indices;
    __ubuf__ int32_t* wr = indices;
    #pragma unroll 1
    for (uint32_t i = 0; i < INDEX_BLOCK_SIZE / NUM_UINT32_IN_VEC; ++i) {
        vector_int32_t slot;
        asc_loadalign_postupdate(slot, rd, NUM_UINT32_IN_VEC);
        vector_uint32_t slot_u = (vector_uint32_t&)slot;

        vector_bool neg;
        asc_lt_scalar(neg, slot, 0, full);
        vector_bool over;
        asc_ge_scalar(over, slot_u, s_kv, full);

        asc_select(slot, v_invalid, slot, neg);
        asc_select(slot, v_invalid, slot, over);
        asc_select(slot, v_invalid, slot, lane_bad);

        asc_storealign_postupdate(wr, slot, NUM_UINT32_IN_VEC, full);
    }
}

// 5. GLM53 physical slots in UB -> pair descriptors
//    Adapted from FMLA; tail lanes past the valid topk length are -1.
// ----------------------------------------------------------------------------
template<uint32_t IB_SIZE = INDEX_BLOCK_SIZE>
__simd_vf__ void process_kv_index_vf(
    __ubuf__ UnifiedBufferPlan& ub,
    uint32_t index_buf_idx,
    uint32_t s_kv,                 // = seqused_kv[b]
    uint32_t stride_kv_block,
    int32_t valid_len,
    uint32_t page_block_size,
    uint32_t pb_shift) {

    vector_bool full = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t v_stride_block, v_zeros, v_ones, v_one, v_packed;
    asc_duplicate_scalar(v_stride_block, stride_kv_block);
    asc_duplicate_scalar(v_zeros, 0);
    asc_duplicate_scalar(v_ones, 0xffffffffu);   // invalid addr hi/lo = all ones
    asc_duplicate_scalar(v_one, 1u);
    asc_duplicate_scalar(v_packed, PACKED_BYTES);

    // even/odd lanes = one physical pair per lane
    vector_int32_t rel_even, rel_odd;
    asc_arange(rel_even, 0);
    asc_arange(rel_odd, NUM_UINT32_IN_VEC);
    asc_deintlv(rel_even, rel_odd, rel_even, rel_odd);

    const uint32_t num_i32 = IB_SIZE / NUM_UINT32_IN_VEC;
    __ubuf__ int32_t* cur_idx = ub.indices;
    __ubuf__ int64_t* out_base = ub.global_kv_ptr_offset;
    __ubuf__ int64_t* out_stride = ub.src_stride_in_gather2;
    __ubuf__ uint32_t* out_nburst = ub.gather_nburst;
    __ubuf__ uint32_t* out_small = ub.smaller_indices[index_buf_idx];
    __ubuf__ uint32_t* out_large = ub.larger_indices[index_buf_idx];

    int32_t remain = valid_len;
    #pragma unroll 1
    for (uint32_t i = 0; i < num_i32; i += 2) {
        vector_int32_t lo, hi;
        asc_loadalign_postupdate(lo, cur_idx, NUM_UINT32_IN_VEC);
        asc_loadalign_postupdate(hi, cur_idx, NUM_UINT32_IN_VEC);
        vector_int32_t even_idx, odd_idx;
        asc_deintlv(even_idx, odd_idx, *(vector_int32_t*)&lo, *(vector_int32_t*)&hi);

        // tail / invalid: position >= valid_len -> s_kv (uint wrap handles -1)
        if (remain < (int32_t)NUM_UINT32_IN_VEC * 2) {
            vector_bool inv_e, inv_o;
            asc_ge_scalar(inv_e, rel_even, remain, full);
            asc_ge_scalar(inv_o, rel_odd, remain, full);
            vdup(even_idx, s_kv, inv_e, MODE_MERGING);
            vdup(odd_idx, s_kv, inv_o, MODE_MERGING);
        }
        remain -= (int32_t)NUM_UINT32_IN_VEC * 2;

        // sort pair by physical address so stride >= 0
        vector_uint32_t small, large;
        asc_min(small, *(vector_uint32_t*)&even_idx, *(vector_uint32_t*)&odd_idx, full);
        asc_max(large, *(vector_uint32_t*)&even_idx, *(vector_uint32_t*)&odd_idx, full);

        vector_bool valid_small, valid_large;
        asc_lt_scalar(valid_small, small, s_kv, full);   // idx < seqused_kv[b]
        asc_lt_scalar(valid_large, large, s_kv, full);

        // Packed KV pages are contiguous, so the byte address of a physical
        // slot is exactly slot * PACKED_BYTES. Build it directly instead of a
        // (block, offset) pair: the old stride used
        //   (block_l - block_s) * stride_kv_block + (off_l - off_s) * 656
        // where off_l - off_s wraps as an unsigned 32-bit value whenever the
        // larger slot sits at a smaller in-page offset of a later page, which
        // corrupted every cross-page pair.
        vector_uint32_t lo32, hi32;
        asc_mul_add_i64_wo_intlv(lo32, hi32, small, v_packed,
                                 v_zeros, v_zeros, full);
        // invalid smaller -> 0xFFFF... (safe addr, n_burst=0 at gather)
        asc_select(lo32, lo32, v_ones, valid_small);
        asc_select(hi32, hi32, v_ones, valid_small);
        vector_int64_t base_lo, base_hi;
        asc_intlv(*(vector_uint32_t*)&base_lo, *(vector_uint32_t*)&base_hi, lo32, hi32);
        asc_storealign_postupdate_i64x2(out_base, base_lo, base_hi, full);

        // stride = (large - small) * PACKED_BYTES, 0 if larger invalid.
        vector_uint32_t d_slot, s_lo, s_hi;
        // Explicitly zero the delta: asc_sub with valid_large mask leaves
        // invalid lanes holding undefined values, which would become garbage
        // src_stride in gather2.
        asc_duplicate_scalar(d_slot, 0, full);
        asc_sub(d_slot, large, small, valid_large);
        asc_mul_add_i64_wo_intlv(s_lo, s_hi, d_slot, v_packed,
                                 v_zeros, v_zeros, full);
        vector_int64_t str_lo, str_hi;
        asc_intlv(*(vector_uint32_t*)&str_lo, *(vector_uint32_t*)&str_hi, s_lo, s_hi);
        asc_storealign_postupdate_i64x2(out_stride, str_lo, str_hi, full);

        // PERF_singleValidPair_v2: n_burst = valid_small + valid_large.
        // (valid, invalid) -> 1: gather keeps the valid lane instead of
        // dropping the whole pair. Duplicate same-token pairs still read as 2
        // here and keep the legacy stride>0 guard at gather time.
        vector_uint32_t nb_small, nb_large, v_nb;
        asc_select(nb_small, v_one, v_zeros, valid_small);
        asc_select(nb_large, v_one, v_zeros, valid_large);
        asc_add(v_nb, nb_small, nb_large, full);
        asc_storealign_postupdate(out_nburst, v_nb, NUM_UINT32_IN_VEC, full);

        // Keep indices for softmax col masks. A duplicate same-token pair
        // (small == large) is dropped by the gather stride>0 guard, so mask
        // both of its columns here; otherwise softmax would consume stale KV.
        vector_uint32_t dup_diff, small_mask, large_mask;
        vector_bool dup;
        asc_sub(dup_diff, small, large, full);
        asc_eq_scalar(dup, dup_diff, 0u, full);
        asc_select(small_mask, v_ones, small, dup);
        asc_select(large_mask, v_ones, large, dup);
        asc_storealign_postupdate(out_small, small_mask, NUM_UINT32_IN_VEC, full);
        asc_storealign_postupdate(out_large, large_mask, NUM_UINT32_IN_VEC, full);
    }
}

// int64x2 postupdate store helper
[[maybe_unused]] __simd_callee__ inline void asc_storealign_postupdate_i64x2(
    __ubuf__ int64_t*& dst, const vector_int64_t& s0, const vector_int64_t& s1,
    vector_bool full) {
    asc_storealign_postupdate((__ubuf__ int32_t*&)dst, *(vector_int32_t*)&s0,
                              NUM_UINT64_IN_VEC * 2, full);
    asc_storealign_postupdate((__ubuf__ int32_t*&)dst, *(vector_int32_t*)&s1,
                              NUM_UINT64_IN_VEC * 2, full);
}

// ----------------------------------------------------------------------------
// 6. C8 dequant + ND->NZ VF
//    For each of B_TOPK_PER_V rows:
//      - 4 chunks x 128 NoPE elements, each scaled by one FP32 scale @[640+4i]
//      - 64 BF16 RoPE copied from byte 512 to NZ columns [512..575]
// ----------------------------------------------------------------------------
template<typename KV_T = fp8_e4m3fn_t>
__simd_vf__ void c8_dequant_nd2nz_vf(
    __ubuf__ UnifiedBufferPlan& ub, uint32_t kv_buf_idx) {
    // QSFA FP32-precision path: Cast<KV_T->float> -> Mul<float>(FP32 scale)
    // -> Cast<float->bf16, RINT>. All arithmetic in FP32; the per-128 FP32
    // scale is used verbatim (never truncated to bf16).
    static constexpr bool isInt8 = std::is_same<KV_T, int8_t>::value;

    MicroAPI::MaskReg mKv  = MicroAPI::CreateMask<KV_T, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg mF32 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg mBf16 = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::ALL>();
    // RoPE is only D_ROPE=64 bf16 wide.  Using the full 128-lane bf16 mask
    // made the ND2NZ store emit two extra 32-lane blocks (columns 576..639),
    // overrunning kv_in_nz into the adjacent output_accum and corrupting the
    // previous job's final fragment when both ran in the same systolic step.
    MicroAPI::MaskReg mRope = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::VL64>();

    // NZ store: +1 row padding to avoid bank conflict (matches FMLA vsstb
    // block_stride = B_TOPK_PER_V+1). Validate against the cube L1 copy on HW.
    static constexpr uint32_t NZ_BLOCK_STRIDE = NZ_KV_ROWS;  // 33
    static constexpr uint32_t NZ_REPEAT_STRIDE = 1;

    // ---- NoPE: 4 chunks x 128 elements, one FP32 scale per chunk ----
    #pragma unroll
    for (uint16_t c = 0; c < QK_NOPE_TILES; ++c) {
        __ubuf__ KV_T* src = (__ubuf__ KV_T*)ub.gathered_kv[kv_buf_idx][0] + c * 128;
        __ubuf__ float* scale_src =
            (__ubuf__ float*)(ub.gathered_kv[kv_buf_idx][0] + SCALE_BYTE_OFFSET) + c;
        __ubuf__ bfloat16_t* dst = ub.kv_in_nz[0] + c * 128 * NZ_BLOCK_STRIDE;

        #pragma unroll 1
        for (uint16_t row = 0; row < B_TOPK_PER_V; ++row) {
            MicroAPI::RegTensor<KV_T> vKv0, vKv1;
            MicroAPI::RegTensor<float> vF0, vF1, vScale, vM0, vM1;
            MicroAPI::RegTensor<bfloat16_t> vB0, vB1, vPack0, vPack1;

            // load 128 quantized values (two 64-lane halves) + 1 broadcast scale
            MicroAPI::LoadAlign<KV_T, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                MicroAPI::LoadDist::DIST_UNPACK4_B8>(vKv0, src, 64);
            MicroAPI::LoadAlign<KV_T, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                MicroAPI::LoadDist::DIST_UNPACK4_B8>(vKv1, src,
                                                     UB_TOKEN_BYTES - 64);
            MicroAPI::LoadAlign<float, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                MicroAPI::LoadDist::DIST_BRC_B32>(vScale, scale_src,
                                                  UB_TOKEN_BYTES / sizeof(float));

            if constexpr (isInt8) {
                // int8 -> half -> float
                MicroAPI::RegTensor<half> vH0, vH1;
                MicroAPI::Cast<half, KV_T, CT_I8_TO_F16>(vH0, vKv0, mKv);
                MicroAPI::Cast<half, KV_T, CT_I8_TO_F16>(vH1, vKv1, mKv);
                MicroAPI::Cast<float, half, CT_F16_TO_F32>(vF0, vH0, mF32);
                MicroAPI::Cast<float, half, CT_F16_TO_F32>(vF1, vH1, mF32);
            } else {
                // fp8 e4m3 -> float (exact)
                MicroAPI::Cast<float, KV_T, CT_FP8_TO_F32>(vF0, vKv0, mF32);
                MicroAPI::Cast<float, KV_T, CT_FP8_TO_F32>(vF1, vKv1, mF32);
            }

            // FP32 multiply by the original FP32 scale
            MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(vM0, vF0, vScale, mF32);
            MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(vM1, vF1, vScale, mF32);

            // FP32 -> bf16 with round-to-nearest-even
            MicroAPI::Cast<bfloat16_t, float, CT_F32_TO_BF16>(vB0, vM0, mF32);
            MicroAPI::Cast<bfloat16_t, float, CT_F32_TO_BF16>(vB1, vM1, mF32);
            MicroAPI::DeInterleave(vPack0, vPack1, vB0, vB1);

            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                dst, vPack0, NZ_BLOCK_STRIDE, NZ_REPEAT_STRIDE, mBf16);
        }
    }

    // ---- RoPE: 64 BF16 from byte 512 -> NZ columns [512..575] (no dequant) ----
    // RoPE is already BF16, so copy it directly with the same NZ store geometry
    // as the dequantized NoPE (one 32-lane half; D_ROPE = 64 = 2 x 32 bytes-worth
    // of bf16 lanes). Pointer post-update advances a whole packed row (336 bf16).
    {
        __ubuf__ bfloat16_t* src = (__ubuf__ bfloat16_t*)ub.gathered_kv[kv_buf_idx][0]
                           + ROPE_BYTE_OFFSET / sizeof(bfloat16_t);
        __ubuf__ bfloat16_t* dst = ub.kv_in_nz[0] + D_NOPE * NZ_BLOCK_STRIDE;
        constexpr uint32_t ROW_BF16 = UB_TOKEN_BYTES / sizeof(bfloat16_t);  // 336
        #pragma unroll 1
        for (uint16_t row = 0; row < B_TOPK_PER_V; ++row) {
            MicroAPI::RegTensor<bfloat16_t> vRope;
            MicroAPI::LoadAlign<bfloat16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                vRope, src, D_ROPE);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                dst, vRope, NZ_BLOCK_STRIDE, NZ_REPEAT_STRIDE, mRope);
            // GLM53 rope fix: advance src to the next row WITHOUT clobbering
            // vRope. The previous second LoadAlign overwrote vRope with the
            // scale/pad tail region, so the K RoPE columns in kv_in_nz were
            // garbage (NaN-prone) instead of the real RoPE values.
            src += (ROW_BF16 - D_ROPE);
        }
    }
}

// ----------------------------------------------------------------------------
// 7. clear_kv_buf_vf: zero a gathered KV buffer (skipped pairs must leave 0)
// ----------------------------------------------------------------------------
__simd_vf__ void clear_kv_buf_vf(__ubuf__ UnifiedBufferPlan& ub, uint32_t kv_buf_idx) {
    vector_bool full = asc_create_mask_b32(PAT_ALL);
    vector_int32_t z;
    asc_duplicate_scalar(z, 0);
    const uint32_t total_words = B_TOPK_PER_V * UB_TOKEN_BYTES / sizeof(int32_t);
    __ubuf__ int32_t* p = (__ubuf__ int32_t*)ub.gathered_kv[kv_buf_idx];
    #pragma unroll 1
    for (uint32_t i = 0; i < total_words; i += NUM_UINT32_IN_VEC)
        asc_storealign_postupdate(p, z, NUM_UINT32_IN_VEC, full);
}

// ----------------------------------------------------------------------------
// 8. softmax_vf -- faithful port of FlashMLA sparse kernel_body.h:466-680
// ----------------------------------------------------------------------------
template<bool IS_BLOCK0>
__simd_vf__ void softmax_vf(
    __ubuf__ UnifiedBufferPlan& ub,
    __ubuf__ float* p_ptr,
    float sm_scale, float threshold_div_sm_scale,
    uint32_t job_idx, uint32_t kv_block_idx,
    uint32_t index_buf_idx, uint32_t ub_idx_offset,
    uint32_t s_kv, uint32_t subblock_idx) {
    // p and s are laid out in NZ. S is written back as bf16 into ub.p.
    auto full_mask = asc_create_mask_b16(PAT_ALL);
    auto vl8_mask = asc_create_mask_b32(PAT_VL8);

    vector_float old_rows_max_scaled, old_rows_sum, old_row_max_for_o;
    if constexpr (!IS_BLOCK0) {
        asc_loadalign(old_rows_max_scaled, ub.row_max[job_idx & 1]);
        asc_mem_bar(VLD_VST);
        asc_loadalign(old_rows_sum, ub.row_sum[job_idx & 1]);
        asc_mul_scalar(old_rows_max_scaled, old_rows_max_scaled, sm_scale, full_mask);
    }

    // col_valid_masks: B_TOPK / 16 groups, 16 columns each.
    vector_bool col_valid_masks[B_TOPK / 16];
    __ubuf__ uint32_t* cur_smaller_indices_ptr =
        ub.smaller_indices[index_buf_idx] + ub_idx_offset;
    __ubuf__ uint32_t* cur_larger_indices_ptr =
        ub.larger_indices[index_buf_idx] + ub_idx_offset;
    #pragma unroll
    for (uint32_t col_group = 0; col_group < B_TOPK / 16; ++col_group) {
        vector_uint32_t smaller_indices, larger_indices;
        asc_loadalign_brc_datablock_postupdate(smaller_indices, cur_smaller_indices_ptr, 8);
        asc_loadalign_brc_datablock_postupdate(larger_indices, cur_larger_indices_ptr, 8);
        vector_uint32_t interleaved_indices, t;
        asc_intlv(interleaved_indices, t, smaller_indices, larger_indices);
        asc_lt_scalar(col_valid_masks[col_group], interleaved_indices, 0xffffffffu, full_mask);
    }

    // H_Q == 64: every AIV owns 32 heads, occupying all 32*2 lanes.
    vector_bool valid_rows_mask_for_row_max = full_mask;

    // New per-row max. Stored as [row0,row0,row1,row1,...] in row_max.
    __ubuf__ float* cur_row_max_ptr = ub.row_max[job_idx & 1];
    static_assert(MMA_M_PER_V % 4 == 0);
    #pragma unroll 1
    for (uint16_t start_row = 0; start_row < MMA_M_PER_V / 4; ++start_row) {
        vector_float cur_rows_max;
        if constexpr (IS_BLOCK0) {
            asc_duplicate_scalar(cur_rows_max, std::numeric_limits<float>::lowest());
        } else {
            vlds(cur_rows_max, ub.row_max[job_idx & 1], start_row * 8, E2B_B32);
        }

        __ubuf__ float* cur_p_ptr = p_ptr + start_row * 4 * FRACTAL_W;
        #pragma unroll
        for (uint16_t col = 0; col < B_TOPK / 16; ++col) {
            vector_float p;
            asc_loadalign_postupdate(p, cur_p_ptr, MMA_M_PER_V * FRACTAL_W);
            vmax(cur_rows_max, cur_rows_max, p, col_valid_masks[col], MODE_MERGING);
        }

        asc_reduce_max_datablock(cur_rows_max, cur_rows_max, full_mask);
        vector_float datablockwise_max_lo8, datablockwise_max_hi8;
        asc_deintlv(datablockwise_max_lo8, datablockwise_max_hi8, cur_rows_max, cur_rows_max);
        asc_max(cur_rows_max, datablockwise_max_lo8, datablockwise_max_hi8, full_mask);
        // dst0 and dst1 of asc_intlv must not be the same register.
        vector_float intlv_lo, intlv_hi;
        asc_intlv(intlv_lo, intlv_hi, cur_rows_max, cur_rows_max);
        asc_storealign_postupdate(cur_row_max_ptr, intlv_lo, 4 * 2, vl8_mask);
    }

    asc_mem_bar(VST_VLD);

    vector_float cur_scales;
    if constexpr (!IS_BLOCK0) {
        vector_float new_rows_max;
        asc_loadalign(new_rows_max, ub.row_max[job_idx & 1]);
        asc_loadalign(old_row_max_for_o, ub.row_max_for_o[job_idx & 1]);
        vector_float row_max_max_delta;
        asc_sub(row_max_max_delta, new_rows_max, old_row_max_for_o, full_mask);
        asc_reduce_max(row_max_max_delta, row_max_max_delta, valid_rows_mask_for_row_max);
        asc_duplicate(row_max_max_delta, row_max_max_delta, full_mask);
        vector_bool should_rescale;
        asc_gt_scalar(should_rescale, row_max_max_delta, threshold_div_sm_scale, full_mask);
        vector_float new_row_max_for_o;
        asc_select(new_row_max_for_o, new_rows_max, old_row_max_for_o, should_rescale);
        asc_storealign(ub.row_max_for_o[job_idx & 1], new_row_max_for_o, full_mask);

        asc_mem_bar(VST_VLD);
        vector_float new_row_max_for_o_scaled, old_row_max_for_o_scaled;
        asc_mul_scalar(new_row_max_for_o_scaled, new_row_max_for_o, sm_scale, full_mask);
        asc_mul_scalar(old_row_max_for_o_scaled, old_row_max_for_o, sm_scale, full_mask);
        asc_exp_sub(cur_scales, old_row_max_for_o_scaled, new_row_max_for_o_scaled, full_mask);
        asc_storealign(ub.row_scales[job_idx & 1][kv_block_idx & 1], cur_scales, full_mask);
        asc_storealign_1st(&(ub.row_max_max_delta[job_idx & 1][kv_block_idx & 1]), row_max_max_delta);
    } else {
        vector_float row_max;
        asc_loadalign(row_max, ub.row_max[job_idx & 1]);
        asc_storealign(ub.row_max_for_o[job_idx & 1], row_max, full_mask);
        asc_mem_bar(VST_VLD);
    }

    // exp(P - max), accumulate per-row sum, and write S back as bf16.
    __ubuf__ float* cur_p_ptr = p_ptr;
    __ubuf__ float* cur_row_sum_ptr = ub.row_sum[job_idx & 1];
    static_assert(MMA_M_PER_V % 8 == 0);
    #pragma unroll 1
    for (uint32_t start_row = 0; start_row < MMA_M_PER_V; start_row += 8) {
        vector_float cur_rows_max_for_o[2], cur_rows_sum[2];
        #pragma unroll
        for (uint32_t i = 0; i < 2; ++i) {
            vlds(cur_rows_max_for_o[i], ub.row_max_for_o[job_idx & 1],
                 (start_row + i * 4) * 2, E2B_B32);
            asc_mul_scalar(cur_rows_max_for_o[i], cur_rows_max_for_o[i], sm_scale, full_mask);
        }

        __ubuf__ bfloat16_t* cur_s_ptr = (__ubuf__ bfloat16_t*)p_ptr + start_row * FRACTAL_W;
        #pragma unroll
        for (uint32_t start_col = 0; start_col < B_TOPK / 16; start_col += 2) {
            vector_float p[2][2];
            vector_bf16 s[2][2];
            #pragma unroll
            for (uint32_t local_col = 0; local_col < 2; ++local_col) {
                #pragma unroll
                for (uint32_t local_row = 0; local_row < 2; ++local_row) {
                    asc_loadalign_postupdate(
                        p[local_row][local_col],
                        cur_p_ptr,
                        local_row == 0
                            ? 4 * FRACTAL_W
                            : MMA_M_PER_V * FRACTAL_W - 4 * FRACTAL_W
                                + (start_col + 2 == B_TOPK / 16 && local_col + 1 == 2
                                    ? 8 * FRACTAL_W - (B_TOPK / 16) * (MMA_M_PER_V * FRACTAL_W)
                                    : 0)
                    );
                    asc_mul_scalar(p[local_row][local_col], p[local_row][local_col], sm_scale, full_mask);
                    asc_exp_sub(p[local_row][local_col], p[local_row][local_col],
                                cur_rows_max_for_o[local_row],
                                col_valid_masks[start_col + local_col]);
                    if (start_col == 0 && local_col == 0) {
                        cur_rows_sum[local_row] = p[local_row][local_col];
                    } else {
                        asc_add(cur_rows_sum[local_row], cur_rows_sum[local_row],
                                p[local_row][local_col], full_mask);
                    }

                    if (local_col == 0) {
                        asc_float2bfloat16_rn(s[local_row][local_col],
                                              p[local_row][local_col], full_mask);
                    } else {
                        asc_float2bfloat16_rn_v2(s[local_row][local_col],
                                                 p[local_row][local_col], full_mask);
                    }
                }
            }
            asc_add(s[0][0], s[0][0], s[0][1], full_mask);
            asc_add(s[1][0], s[1][0], s[1][1], full_mask);
            asc_deintlv(s[0][0], s[1][0], s[0][0], s[1][0]);
            asc_storealign_postupdate(cur_s_ptr, s[0][0], 2 * MMA_M_PER_V * FRACTAL_W, full_mask);
            asc_storealign_postupdate(cur_s_ptr, s[1][0], 2 * MMA_M_PER_V * FRACTAL_W, full_mask);
        }

        #pragma unroll
        for (uint32_t i = 0; i < 2; ++i) {
            asc_reduce_sum_datablock(cur_rows_sum[i], cur_rows_sum[i], full_mask);
            asc_pair_reduce_sum(cur_rows_sum[i], cur_rows_sum[i], full_mask);
            vector_float intlv_lo, intlv_hi;
            asc_intlv(intlv_lo, intlv_hi, cur_rows_sum[i], cur_rows_sum[i]);
            asc_storealign_postupdate(cur_row_sum_ptr, intlv_lo, 4 * 2, vl8_mask);
        }
    }

    if constexpr (!IS_BLOCK0) {
        asc_mem_bar(VST_VLD);
        vector_float new_rows_sum;
        asc_loadalign(new_rows_sum, ub.row_sum[job_idx & 1]);
        asc_madd(old_rows_sum, cur_scales, new_rows_sum, full_mask);
        asc_storealign(ub.row_sum[job_idx & 1], old_rows_sum, full_mask);
    }
}

// ----------------------------------------------------------------------------
// 8b. O-rescale VF functions (route A: O resident in L0C).
//     Mirrors FMLA kernel_body.h add_and_scale_o_vf / get_final_lse_and_denorm_vf
//     / get_final_output_vf (lines 683-846).
// ----------------------------------------------------------------------------

// output_accum := (cur_output_frag [+ output_accum]) [* row_scales]
// Called by AIV run_scale_o when SSBUF vote triggers an O copy-out.
template<bool PERFORM_SCALE, bool PERFORM_ADD>
__simd_vf__ void add_and_scale_o_vf(
    __ubuf__ UnifiedBufferPlan& ub, uint32_t frag_idx, uint32_t cur_frag_buf_idx,
    uint32_t job_idx, uint32_t kv_block_idx) {
    vector_bool full = asc_create_mask_b32(PAT_ALL);
    __ubuf__ float* accum_ptr = ub.output_accum[0] + frag_idx * OUTPUT_FRAG_D;
    __ubuf__ float* cur_ptr = ub.cur_o_frag[cur_frag_buf_idx][0];

    #pragma unroll 1
    for (uint16_t row = 0; row < MMA_M_PER_V; ++row) {
        vector_float cur_scale;
        if constexpr (PERFORM_SCALE)
            asc_loadalign_brc(cur_scale, ub.row_scales[job_idx & 1][kv_block_idx & 1], 2 * row);

        #pragma unroll
        for (uint16_t col = 0; col < OUTPUT_FRAG_D / NUM_FLOAT_IN_VEC; ++col) {
            vector_float new_o;
            asc_loadalign_postupdate(new_o, cur_ptr, NUM_FLOAT_IN_VEC);
            if constexpr (PERFORM_ADD) {
                vector_float old_o;
                asc_loadalign(old_o, accum_ptr);
                asc_add(new_o, old_o, new_o, full);
            }
            if constexpr (PERFORM_SCALE)
                asc_mul(new_o, new_o, cur_scale, full);
            asc_storealign_postupdate(
                accum_ptr, new_o,
                NUM_FLOAT_IN_VEC + (col + 1 == OUTPUT_FRAG_D / NUM_FLOAT_IN_VEC
                                    ? D_VO - OUTPUT_FRAG_D : 0),
                full);
        }
    }
}

// Compute final LSE and the denorm factor from row_max / row_max_for_o / row_sum.
// GLM53 phase5b residual cleanup: compile-time LSE-off specialization.
template<bool EXPORT_SOFTMAX_LSE>
__simd_vf__ void get_final_lse_and_denorm_vf(
    __ubuf__ UnifiedBufferPlan& ub, uint32_t job_idx, float sm_scale) {
    vector_bool full = asc_create_mask_b32(PAT_ALL);
    vector_float row_max, row_max_o, row_sum, tmp;

    asc_loadalign(row_max, ub.row_max[job_idx & 1]);
    asc_loadalign(row_max_o, ub.row_max_for_o[job_idx & 1]);
    asc_loadalign(row_sum, ub.row_sum[job_idx & 1]);

    // de-interleave pairs (row0 row0 row1 row1 ...) -> one per row
    asc_deintlv(row_max, tmp, row_max, row_max);
    asc_deintlv(row_max_o, tmp, row_max_o, row_max_o);
    asc_deintlv(row_sum, tmp, row_sum, row_sum);

    vector_bool all_masked;
    asc_eq_scalar(all_masked, row_max, std::numeric_limits<float>::lowest(), full);

    asc_mul_scalar(row_max, row_max, sm_scale, full);
    asc_mul_scalar(row_max_o, row_max_o, sm_scale, full);
    vdup(row_max, -std::numeric_limits<float>::infinity(), all_masked, MODE_MERGING);
    asc_storealign(ub.row_max[job_idx & 1], row_max, full);

    // GLM53 phase4 output contract: export true QSFA-compatible stats.
    // Empty rows match QSFA: max=0, sum=0, lse=-inf.
    vdup(row_max_o, 0.0f, all_masked, MODE_MERGING);
    vdup(row_sum, 0.0f, all_masked, MODE_MERGING);
    if constexpr (EXPORT_SOFTMAX_LSE) {
        asc_storealign(ub.lse_max_stage[job_idx & 1], row_max_o, full);
        asc_storealign(ub.lse_sum_stage[job_idx & 1], row_sum, full);
    }

    vector_float lse;
    asc_ln(lse, row_sum, full);
    asc_add(lse, lse, row_max_o, full);
    vdup(lse, -std::numeric_limits<float>::infinity(), all_masked, MODE_MERGING);
    asc_storealign(ub.row_sum[job_idx & 1], lse, full);   // row_sum slot reused for LSE

    vector_float sum_denorm = row_sum;
    if constexpr (HAVE_ATTN_SINK) {
        vector_float sink;
        asc_loadalign(sink, ub.attn_sink);
        asc_exp_sub(sink, sink, row_max_o, full);
        asc_add(sum_denorm, sum_denorm, sink, full);
    }
    vector_float denorm;
    asc_duplicate_scalar(denorm, 1.0f);
    // Guard: if row_sum underflows to 0, 1/0=inf and 0*inf=NaN in the final
    // cast. Clamp the divisor to a tiny positive value.
    vector_float safe_denorm;
    asc_duplicate_scalar(safe_denorm, 1.0e-6f);
    vmax(safe_denorm, safe_denorm, sum_denorm, full, MODE_MERGING);
    asc_div(denorm, denorm, safe_denorm, full);
    vdup(denorm, 0, all_masked, MODE_MERGING);
    asc_storealign(ub.row_denorm[job_idx & 1], denorm, full);
}

// output = bf16((cur_output_frag [+ output_accum]) * denorm)
// GLM53 phase5b residual cleanup: write compact [MMA_M_PER_V][D_VO] bf16 into
// the first half of output_accum so all fragments can be copied out in one MTE3.
template<bool ADD_OUTPUT_ACCUM>
__simd_vf__ void get_final_output_vf(
    __ubuf__ UnifiedBufferPlan& ub, uint32_t frag_idx, uint32_t cur_frag_buf_idx,
    uint32_t job_idx, uint32_t kv_block_idx) {
    vector_bool full = asc_create_mask_b16(PAT_ALL);
    __ubuf__ float* accum_ptr = ub.output_accum[0] + frag_idx * OUTPUT_FRAG_D;
    __ubuf__ float* cur_ptr = ub.cur_o_frag[cur_frag_buf_idx][0];
    __ubuf__ bfloat16_t* final_ptr = (__ubuf__ bfloat16_t*)ub.output_accum[0] + frag_idx * (OUTPUT_FRAG_D * 2);

    static_assert(OUTPUT_FRAG_D / NUM_FLOAT_IN_VEC == 2);
    #pragma unroll 1
    for (uint16_t row = 0; row < MMA_M_PER_V / 2; ++row) {
        vector_float denorm[2];
        #pragma unroll
        for (uint32_t i = 0; i < 2; ++i)
            asc_loadalign_brc(denorm[i], ub.row_denorm[job_idx & 1], row * 2 + i);

        vector_bf16 out_bf16[2][2];
        #pragma unroll
        for (uint32_t i = 0; i < 2; ++i) {
            vector_float old_o[2];
            if constexpr (ADD_OUTPUT_ACCUM) {
                asc_loadalign_postupdate(old_o[0], accum_ptr, NUM_FLOAT_IN_VEC);
                asc_loadalign_postupdate(old_o[1], accum_ptr,
                                         NUM_FLOAT_IN_VEC + D_VO - OUTPUT_FRAG_D);
            }
            #pragma unroll
            for (uint32_t j = 0; j < 2; ++j) {
                vector_float o_f32;
                asc_loadalign_postupdate(o_f32, cur_ptr, NUM_FLOAT_IN_VEC);
                if constexpr (ADD_OUTPUT_ACCUM)
                    asc_add(o_f32, o_f32, old_o[j], full);
                asc_mul(o_f32, o_f32, denorm[i], full);
                if (i == 0) {
                    asc_float2bfloat16_rn(out_bf16[i][j], o_f32, full);
                } else {
                    asc_float2bfloat16_rn(out_bf16[i][j], o_f32, full);
                }
            }
        }
        // Each row must be de-interleaved independently. Do NOT add row0 and row1.
        asc_deintlv(out_bf16[0][0], out_bf16[0][1], out_bf16[0][0], out_bf16[0][1]);
        asc_deintlv(out_bf16[1][0], out_bf16[1][1], out_bf16[1][0], out_bf16[1][1]);
        asc_storealign_postupdate(final_ptr, out_bf16[0][0], 2 * D_VO, full);
        asc_storealign_postupdate(final_ptr, out_bf16[1][0], 2 * D_VO, full);
    }
}

// ----------------------------------------------------------------------------
// 9. Main device function (1 AIC + 2 AIV)
// ----------------------------------------------------------------------------
struct OuterLoopArgs {
    uint32_t job_idx;
    uint32_t batch_or_s_q_idx;   // token/query row id
    uint32_t batch_idx;          // GLM53 phase3 batch mapping
    uint32_t topk_length;
    uint32_t num_topk_blocks;
    uint32_t sum_prev_blocks;
    __aicore__ bool is_valid() const { return batch_or_s_q_idx != 0xffffffffu; }
};

// GLM53 phase3 batch mapping: map TND row id to request batch id.
static __aicore__ uint32_t get_batch_id(const HybridParams& p, uint32_t sq_idx) {
    if (sq_idx == 0xffffffffu) return 0xffffffffu;
    if (p.q_cu_lens == nullptr) return sq_idx;  // legacy v18: row id is batch id
    if (p.batch <= 1) return 0u;

    uint32_t lo = 0u;
    uint32_t hi = p.batch;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        uint32_t end = (uint32_t)p.q_cu_lens[mid];
        if (sq_idx < end) hi = mid;
        else lo = mid + 1u;
    }
    return lo < p.batch ? lo : (p.batch - 1u);
}

static __aicore__ OuterLoopArgs get_outer_args(
    const HybridParams& p, uint32_t job_idx, uint32_t sq_idx, uint32_t prev_blocks) {
    OuterLoopArgs a{};
    a.job_idx = job_idx;
    a.batch_or_s_q_idx = sq_idx;
    a.batch_idx = get_batch_id(p, sq_idx);
    a.topk_length = (p.topk_length && sq_idx != 0xffffffffu)
        ? p.topk_length[sq_idx] : (uint32_t)p.topk;
    a.num_topk_blocks = constexpr_max((a.topk_length + B_TOPK - 1) / B_TOPK, 1u);
    a.sum_prev_blocks = prev_blocks;
    return a;
}

__aicore__ inline void hybrid_kernel_devfunc(const HybridParams params, const AuxParams aux) {
    __ubuf__ UnifiedBufferPlan* ubp = (__ubuf__ UnifiedBufferPlan*)0;
    __ubuf__ UnifiedBufferPlan& ub = *ubp;
    volatile __ssbuf__ SSBufferPlan& ss =
        *(volatile __ssbuf__ SSBufferPlan*)AscendC::GetSsbufBaseAddr();

    if ASC_IS_AIV {
        // =================== AIV side ===================
        uint32_t sub = (uint32_t)get_subblockid();
        asc_set_gm2ub_loop_size(1, 1);
        asc_set_ub2gm_loop_size(1, 1);

        // GLM53 phase4d cached zero sink: sink is cached zeroed in the
        // adapter and intentionally not written by the kernel.
        #pragma unroll
        for (uint32_t i = 0; i < P_BUF_NUM; ++i)
            AscendC::CrossCoreSetFlag<4, PIPE_S>(CrossCoreFlags::UBUF_P_EMPTY + i);
        #pragma unroll
        for (uint32_t i = 0; i < NUM_OUTPUT_FRAG_BUFS; ++i)
            AscendC::CrossCoreSetFlag<4, PIPE_S>(CrossCoreFlags::UBUF_O_FRAG_FREE + i);

        auto clear_all_kv = [&]() __aicore__ {
            #pragma unroll 1
            for (uint32_t i = 0; i < NUM_UB_KV_BUFS; ++i) {
                get_buf(PIPE_V, VectorBufID::GATHERED_KV + i, false);
                clear_kv_buf_vf(ub, i);
                rls_buf(PIPE_V, VectorBufID::GATHERED_KV + i, false);
            }
        };
        clear_all_kv();

        // Per-job counter of O blocks already copied out (reset at blk==0).
        uint32_t o_block_idx = 0;

        // AIV side of route A: consume SSBUF vote; on rescale, scale+accumulate
        // the L0C copy-out fragments into output_accum; on last block compute
        // LSE/denorm, finalize to bf16 and write TND output.
        auto run_scale_o = [&](const OuterLoopArgs& j, uint32_t blk) __aicore__ {
            if (blk == 0) o_block_idx = 0;
            bool is_last_block = (blk + 1 == j.num_topk_blocks);
            bool is_rescale = false;
            if (blk > 0) {
                AscendC::CrossCoreWaitFlag<4, PIPE_S>(CrossCoreFlags::SS_BUFFER_C2V);
                uint64_t t = *(volatile __ssbuf__ uint64_t*)
                    ss.is_rescale_triggered[j.job_idx % 8][blk % 8];
                is_rescale = t > 0;
            }
            if (is_rescale) {
                #pragma unroll 1
                for (uint32_t i = 0; i < NUM_OUTPUT_FRAG; ++i) {
                    uint32_t frag_buf = i % NUM_OUTPUT_FRAG_BUFS;
                    get_buf(PIPE_V, VectorBufID::O_ACCUM + i, false);
                    AscendC::CrossCoreWaitFlag<4, PIPE_V>(
                        CrossCoreFlags::UBUF_O_FRAG_FULL + frag_buf);
                    if (o_block_idx == 0)
                        add_and_scale_o_vf<true, false>(ub, i, frag_buf, j.job_idx, blk);
                    else
                        add_and_scale_o_vf<true, true>(ub, i, frag_buf, j.job_idx, blk);
                    if (i < NUM_OUTPUT_FRAG_BUFS) {
                        AscendC::CrossCoreSetFlag<4, PIPE_V>(
                            CrossCoreFlags::UBUF_O_FRAG_HEAD_CONSUMED + frag_buf);
                    } else {
                        AscendC::CrossCoreSetFlag<4, PIPE_V>(
                            CrossCoreFlags::UBUF_O_FRAG_FREE + frag_buf);
                    }
                    rls_buf(PIPE_V, VectorBufID::O_ACCUM + i, false);
                }
                o_block_idx += 1;
            }
            if (is_last_block) {
                // GLM53 phase5b residual cleanup: compile-time LSE-off path.
                if (params.has_softmax_lse != 0u) {
                    get_final_lse_and_denorm_vf<true>(ub, j.job_idx, params.sm_scale);
                } else {
                    get_final_lse_and_denorm_vf<false>(ub, j.job_idx, params.sm_scale);
                }
                if (params.has_softmax_lse != 0u) {
                    get_buf(PIPE_MTE3, VectorBufID::FINAL_LSE + (j.job_idx & 1), false);
                    set_flag(PIPE_V, PIPE_MTE3, event_t(7));
                    wait_flag(PIPE_V, PIPE_MTE3, event_t(7));
                    asc_copy_ub2gm_align(
                        reinterpret_cast<__gm__ uint8_t *>(
                            params.softmax_max
                            + (uint64_t)j.batch_or_s_q_idx * H_Q
                            + (uint64_t)sub * MMA_M_PER_V),
                        reinterpret_cast<__ubuf__ uint8_t *>(ub.lse_max_stage[j.job_idx & 1]),
                        MMA_M_PER_V * sizeof(float));
                    asc_copy_ub2gm_align(
                        reinterpret_cast<__gm__ uint8_t *>(
                            params.softmax_sum
                            + (uint64_t)j.batch_or_s_q_idx * H_Q
                            + (uint64_t)sub * MMA_M_PER_V),
                        reinterpret_cast<__ubuf__ uint8_t *>(ub.lse_sum_stage[j.job_idx & 1]),
                        MMA_M_PER_V * sizeof(float));
                    rls_buf(PIPE_MTE3, VectorBufID::FINAL_LSE + (j.job_idx & 1), false);
                }
                #pragma unroll
                for (uint32_t i = 0; i < NUM_OUTPUT_FRAG; ++i) {
                    uint32_t frag_buf = i % NUM_OUTPUT_FRAG_BUFS;
                    get_buf(PIPE_V, VectorBufID::O_ACCUM + i, false);
                    AscendC::CrossCoreWaitFlag<4, PIPE_V>(
                        CrossCoreFlags::UBUF_O_FRAG_FULL + frag_buf);
                    if (o_block_idx == 0)
                        get_final_output_vf<false>(ub, i, frag_buf, j.job_idx, blk);
                    else
                        get_final_output_vf<true>(ub, i, frag_buf, j.job_idx, blk);
                    if (i < NUM_OUTPUT_FRAG_BUFS) {
                        AscendC::CrossCoreSetFlag<4, PIPE_V>(
                            CrossCoreFlags::UBUF_O_FRAG_HEAD_CONSUMED + frag_buf);
                    } else {
                        AscendC::CrossCoreSetFlag<4, PIPE_V>(
                            CrossCoreFlags::UBUF_O_FRAG_FREE + frag_buf);
                    }
                    rls_buf(PIPE_V, VectorBufID::O_ACCUM + i, false);

                    // GLM53 phase5b: write this fragment out immediately. It is
                    // finalized in place over its own float accumulator slot, so
                    // later fragments' accumulators stay intact (the old compact
                    // single-MTE3 layout aliased frag i onto frag i+2).
                    get_buf(PIPE_MTE3, VectorBufID::O_ACCUM + i, false);
                    set_flag(PIPE_V, PIPE_MTE3, event_t(7));
                    wait_flag(PIPE_V, PIPE_MTE3, event_t(7));
                    __gm__ bfloat16_t *dst = params.out
                        + (uint64_t)j.batch_or_s_q_idx * (H_Q * D_VO)
                        + (uint64_t)sub * (MMA_M_PER_V * D_VO)
                        + (uint64_t)i * OUTPUT_FRAG_D;
                    asc_copy_ub2gm_align(
                        dst,
                        (__ubuf__ bfloat16_t*)ub.output_accum
                            + (uint64_t)i * (OUTPUT_FRAG_D * 2),
                        MMA_M_PER_V,
                        OUTPUT_FRAG_D * sizeof(bfloat16_t),
                        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        D_VO * sizeof(bfloat16_t),
                        (D_VO * 2) * sizeof(bfloat16_t));
                    // The packed float accumulator is finalized in place, so the
                    // next job's V-side add_and_scale_o_vf can otherwise rewrite
                    // these bytes while this MTE3 store is still draining. Order
                    // MTE3 -> V before the buffer is released to the pool.
                    set_flag(PIPE_MTE3, PIPE_V, event_t(7));
                    wait_flag(PIPE_MTE3, PIPE_V, event_t(7));
                    rls_buf(PIPE_MTE3, VectorBufID::O_ACCUM + i, false);
                }
            }
        };

        // GLM53 phase5b residual cleanup: compile-time LSE specialization
        // + single contiguous output MTE3 writeback.
        // ---- 6-deep systolic scheduler (ported from FlashMLA reference) ----
        // One item = (job, kv_block). Stage offsets mirror the reference exactly:
        //   offset 5 (newest): issue index fetch / process index / issue KV gather
        //   offset 3         : dequant + ND2NZ, push KV to L1
        //   offset 1         : softmax + push S to L1, SSBUF vote
        //   offset 0 (oldest): O consume
        // All data buffers are shared; get_buf/rls_buf + cross-core flags keep
        // stages from racing. UB footprint is unchanged.
        static constexpr uint32_t INVALID_ITEM_KV_BLOCK_IDX = 0xffffffffu;
        struct SystolicArrayItem {
            uint32_t kv_block_idx;
            OuterLoopArgs args;
        };
        SystolicArrayItem systolic_arr_items[SYSTOLIC_DEPTH];
        uint32_t systolic_array_head = 0u;

        auto get_first_job = [&]() __aicore__ {
            uint32_t sq = (uint32_t)get_block_idx();
            if (sq >= params.total_q)
                return get_outer_args(params, 0, 0xffffffffu, 0);
            return get_outer_args(params, 0, sq, 0);
        };
        auto get_next_job = [&](const OuterLoopArgs& job) __aicore__ {
            uint32_t nxt = job.batch_or_s_q_idx + GRID_SHAPE;
            uint32_t nb = job.num_topk_blocks + job.sum_prev_blocks;
            if (nxt >= params.total_q)
                return get_outer_args(params, job.job_idx + 1, 0xffffffffu, nb);
            return get_outer_args(params, job.job_idx + 1, nxt, nb);
        };
        auto s_kv_of = [&](const OuterLoopArgs& j) __aicore__ {
            // GLM53 phase3 batch mapping: seqused_kv is per request.
            return params.seqused_kv ? params.seqused_kv[j.batch_idx] : params.s_kv_max;
        };

        // Self-incrementing buffer cursors. Two independent KV cursors stay in
        // sync because gather and nd2nz each run once per block, 2 cycles apart.
        uint32_t cur_run_issue_kv_gather_kv_buf_idx = 0u;
        uint32_t run_kv_nd2nz_push_kv_buf_idx = 0u;
        uint32_t cur_index_buf_for_process = 0u;
        uint32_t cur_index_buf_for_softmax = NUM_INDEX_BUFS - 1;

        auto run_issue_index_fetch = [&](const OuterLoopArgs& j, uint32_t blk) __aicore__ {
            if (blk % (INDEX_BLOCK_SIZE / B_TOPK) != 0) return;

            get_buf(PIPE_MTE2, VectorBufID::RAW_INDICES, false);

            if (blk == 0) {
                // Indices are already physical KV slots: sanitize only.
                __gm__ int32_t* phys_in =
                    params.indices + j.batch_or_s_q_idx * params.stride_indices_s_q;
                __gm__ int32_t* job_phys =
                    params.phys_indices + j.batch_or_s_q_idx * params.stride_indices_s_q;
                uint32_t s_kv = params.seqused_kv ? params.seqused_kv[j.batch_idx]
                                                  : params.s_kv_max;
                // Never let the sanitize bound exceed the real packed buffer.
                if (params.kv_size_bytes != 0ull) {
                    uint32_t cap = (uint32_t)(params.kv_size_bytes / PACKED_BYTES);
                    if (s_kv > cap) s_kv = cap;
                }
                uint32_t total = j.topk_length;

                for (uint32_t off = 0; off < total; off += INDEX_BLOCK_SIZE) {
                    uint32_t len = min(INDEX_BLOCK_SIZE, total - off);

                    asc_copy_gm2ub(ub.indices, phys_in + off, len * sizeof(int32_t));
                    set_flag(PIPE_MTE2, PIPE_V, event_t(4));
                    wait_flag(PIPE_MTE2, PIPE_V, event_t(4));

                    get_buf(PIPE_V, VectorBufID::PROCESSED_INDICES, false);
                    sanitize_physical_indices_vf(ub.indices, (int32_t)len, s_kv);
                    set_flag(PIPE_V, PIPE_MTE3, event_t(5));
                    wait_flag(PIPE_V, PIPE_MTE3, event_t(5));
                    asc_copy_ub2gm_align(job_phys + off, ub.indices, 1,
                                         len * sizeof(int32_t),
                                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                         0, 0);
                    set_flag(PIPE_MTE3, PIPE_MTE2, event_t(6));
                    wait_flag(PIPE_MTE3, PIPE_MTE2, event_t(6));
                    rls_buf(PIPE_V, VectorBufID::PROCESSED_INDICES, false);
                }
            }

            __gm__ int32_t* job_indices =
                params.phys_indices + j.batch_or_s_q_idx * params.stride_indices_s_q;
            uint32_t copy_len = min(INDEX_BLOCK_SIZE, j.topk_length - blk * B_TOPK);
            asc_copy_gm2ub(ub.indices, job_indices + blk * B_TOPK, copy_len * sizeof(int32_t));
            rls_buf(PIPE_MTE2, VectorBufID::RAW_INDICES, false);
        };

        auto run_process_index = [&](const OuterLoopArgs& j, uint32_t blk) __aicore__ {
            if (blk % (INDEX_BLOCK_SIZE / B_TOPK) != 0) return;
            get_buf(PIPE_V, VectorBufID::RAW_INDICES, false);
            get_buf(PIPE_V, VectorBufID::PROCESSED_INDICES, false);
            // GLM53 physical slots: only -1 is invalid now.
            process_kv_index_vf(ub, cur_index_buf_for_process, 0xffffffffu,
                                params.stride_kv_block,
                                (int32_t)(j.topk_length - blk * B_TOPK),
                                params.page_block_size,
                                aux.page_block_size_shift);
            rls_buf(PIPE_V, VectorBufID::PROCESSED_INDICES, false);
            rls_buf(PIPE_V, VectorBufID::RAW_INDICES, false);
            plus_one_and_mod<NUM_INDEX_BUFS>(cur_index_buf_for_process);
        };

        auto run_issue_kv_gather = [&](const OuterLoopArgs& j, uint32_t blk) __aicore__ {
            uint32_t kv_buf_idx = cur_run_issue_kv_gather_kv_buf_idx;
            plus_one_and_mod<NUM_UB_KV_BUFS>(cur_run_issue_kv_gather_kv_buf_idx);
            get_buf(PIPE_MTE2, VectorBufID::GATHERED_KV + kv_buf_idx, false);
            uint32_t group_pos = blk % (INDEX_BLOCK_SIZE / B_TOPK);
            uint32_t pair_base = (group_pos * B_TOPK + sub * B_TOPK_PER_V) / 2;
            // Wait for process_kv_index_vf (PIPE_V) to finish writing the
            // shared global_kv_ptr_offset / src_stride_in_gather2 descriptors.
            get_buf(PIPE_S, VectorBufID::PROCESSED_INDICES, false);
            __ubuf__ int64_t* bases = ub.global_kv_ptr_offset + pair_base;
            __ubuf__ int64_t* strides = ub.src_stride_in_gather2 + pair_base;
            __ubuf__ uint32_t* nbursts = ub.gather_nburst + pair_base;
            __ubuf__ uint8_t* dst = ub.gathered_kv[kv_buf_idx][0];
            #pragma unroll 1
            for (uint32_t i = 0; i < B_TOPK_PER_V / 2; ++i) {
                // PERF_singleValidPair_v2: n_burst was precomputed as the
                // number of valid tokens in the pair (0/1/2). A single-valid
                // pair gathers only the valid lane; the invalid lane keeps the
                // cleared/stale value and stays masked by softmax col masks.
                uint64_t off = bases[i];
                int64_t stride = strides[i];
                // Use the physical KV buffer size when provided. s_kv_max is a
                // logical token capacity and under index remapping (KVAF) the
                // physical byte offsets can legitimately exceed it.
                uint64_t kv_limit = params.kv_size_bytes != 0ull
                    ? params.kv_size_bytes
                    : (uint64_t)params.s_kv_max * (uint64_t)PACKED_BYTES;
                uint32_t n_burst = nbursts[i];
                if (n_burst != 0u) {
                    // Range guard: never let an index-marked-valid pair read
                    // outside the physical KV region.
                    if (off == 0xfffffffffffffffful ||
                        off + (uint64_t)PACKED_BYTES > kv_limit) {
                        n_burst = 0;
                    } else if (n_burst == 2u &&
                               (stride <= 0 ||
                                off + (uint64_t)stride +
                                    (uint64_t)PACKED_BYTES > kv_limit)) {
                        // stride<=0 covers duplicate same-token pairs: keep
                        // the legacy n_burst=0 behavior for them.
                        n_burst = 0;
                    }
                }
                __gm__ uint8_t* kv_src = n_burst ? (params.kv + off) : params.kv;
                int64_t src_stride = (n_burst == 2u) ? stride : 0;
                asc_copy_gm2ub_align(dst, kv_src, n_burst,
                    PACKED_BYTES, 0, 0, false,
                    asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                    src_stride, UB_TOKEN_BYTES);
                dst += 2 * UB_TOKEN_BYTES;
            }
            rls_buf(PIPE_S, VectorBufID::PROCESSED_INDICES, false);
            rls_buf(PIPE_MTE2, VectorBufID::GATHERED_KV + kv_buf_idx, false);
        };

        auto run_kv_nd2nz_and_push = [&](const OuterLoopArgs& j, uint32_t blk) __aicore__ {
            uint32_t kv_buf_idx = run_kv_nd2nz_push_kv_buf_idx;
            plus_one_and_mod<NUM_UB_KV_BUFS>(run_kv_nd2nz_push_kv_buf_idx);
            get_buf(PIPE_V, VectorBufID::GATHERED_KV + kv_buf_idx, false);
            get_buf(PIPE_V, VectorBufID::KV_IN_NZ, false);
            c8_dequant_nd2nz_vf(ub, kv_buf_idx);
            rls_buf(PIPE_V, VectorBufID::KV_IN_NZ, false);
            rls_buf(PIPE_V, VectorBufID::GATHERED_KV + kv_buf_idx, false);

            uint32_t l1_kv_idx = (j.sum_prev_blocks + blk) % NUM_L1_KV_BUFS;
            get_buf(PIPE_MTE3, VectorBufID::KV_IN_NZ, false);
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(CrossCoreFlags::L1_KV_BUF_EMPTY + l1_kv_idx);
            __cbuf__ bfloat16_t* kv_dst = sub
                ? (__cbuf__ bfloat16_t*)(L1Layout::KV_HI_BASE + l1_kv_idx * L1Layout::KV_BUF_STRIDE * sizeof(bfloat16_t))
                : (__cbuf__ bfloat16_t*)(L1Layout::KV_LO_BASE + l1_kv_idx * L1Layout::KV_BUF_STRIDE * sizeof(bfloat16_t));
            asc_copy_ub2l1(kv_dst, ub.kv_in_nz, D_QK / FRACTAL_W,
                B_TOPK_PER_V * FRACTAL_W * sizeof(bfloat16_t) / 32, 1, 0);
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::L1_KV_BUF_FULL + l1_kv_idx);
            rls_buf(PIPE_MTE3, VectorBufID::KV_IN_NZ, false);
        };

        auto run_softmax = [&](const OuterLoopArgs& j, uint32_t blk) __aicore__ {
            uint32_t group_pos = blk % (INDEX_BLOCK_SIZE / B_TOPK);
            uint32_t p_slot = blk % P_BUF_NUM;
            uint32_t s_slot = blk % S_BUF_NUM;
            if (group_pos == 0) plus_one_and_mod<NUM_INDEX_BUFS>(cur_index_buf_for_softmax);
            AscendC::CrossCoreWaitFlag<4, PIPE_V>(CrossCoreFlags::UBUF_P_FULL + p_slot);
            get_buf(PIPE_V, VectorBufID::FINAL_LSE + (j.job_idx & 1), false);
            if (blk == 0)
                softmax_vf<true>(ub, ub.p[p_slot], params.sm_scale,
                                 params.rescale_threshold_div_sm_scale,
                                 j.job_idx, blk, cur_index_buf_for_softmax,
                                 group_pos * (B_TOPK / 2), s_kv_of(j), sub);
            else
                softmax_vf<false>(ub, ub.p[p_slot], params.sm_scale,
                                  params.rescale_threshold_div_sm_scale,
                                  j.job_idx, blk, cur_index_buf_for_softmax,
                                  group_pos * (B_TOPK / 2), s_kv_of(j), sub);
            rls_buf(PIPE_V, VectorBufID::FINAL_LSE + (j.job_idx & 1), false);
            set_flag(PIPE_V, PIPE_MTE3, event_t(VectorCoreFlags::S_FULL));
            if (blk != 0) set_flag(PIPE_V, PIPE_S, event_t(VectorCoreFlags::ROW_MAX_DELTA_FULL));
            wait_flag(PIPE_V, PIPE_MTE3, event_t(VectorCoreFlags::S_FULL));
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(CrossCoreFlags::L1_S_EMPTY + s_slot);
            __cbuf__ bfloat16_t* s_dst = (__cbuf__ bfloat16_t*)L1Layout::S_BASE
                + s_slot * L1Layout::S_BUF_STRIDE
                + sub * MMA_M_PER_V * FRACTAL_W;
            asc_copy_ub2l1(s_dst, (__ubuf__ bfloat16_t*)ub.p[p_slot], B_TOPK / FRACTAL_W,
                MMA_M_PER_V * FRACTAL_W * sizeof(bfloat16_t) / 32,
                MMA_M_PER_V * FRACTAL_W * sizeof(bfloat16_t) / 32,
                (MMA_M - MMA_M_PER_V) * FRACTAL_W * sizeof(bfloat16_t) / 32);
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::L1_S_FULL + s_slot);
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::UBUF_P_EMPTY + p_slot);
        };

        auto run_set_is_rescale_triggered_flag = [&](const OuterLoopArgs& j, uint32_t blk) __aicore__ {
            if (blk > 0) {
                wait_flag(PIPE_V, PIPE_S, event_t(VectorCoreFlags::ROW_MAX_DELTA_FULL));
                ss.is_rescale_triggered[j.job_idx % 8][blk % 8][sub] =
                    ub.row_max_max_delta[j.job_idx & 1][blk & 1] > params.rescale_threshold_div_sm_scale;
                AscendC::CrossCoreSetFlag<4, PIPE_S>(CrossCoreFlags::SS_BUFFER_V2C);
            }
        };

        // Systolic array init: all slots invalid.
        #pragma unroll
        for (uint32_t i = 0; i < SYSTOLIC_DEPTH; ++i)
            systolic_arr_items[i].kv_block_idx = INVALID_ITEM_KV_BLOCK_IDX;

        #define GET_ITEM(off) (systolic_arr_items[((off) + systolic_array_head) % SYSTOLIC_DEPTH])
        #define ACTIVATE(off, func) \
            if (GET_ITEM(off).kv_block_idx != INVALID_ITEM_KV_BLOCK_IDX) { \
                func(GET_ITEM(off).args, GET_ITEM(off).kv_block_idx); \
            }

        OuterLoopArgs cur_job = get_first_job();
        bool is_draining = false;
        // Main loop and draining loop are fused to reduce code size / icache miss.
        while (true) {
            #pragma unroll 1
            for (uint32_t k = 0; k < (is_draining ? SYSTOLIC_DEPTH : cur_job.num_topk_blocks); ++k) {
                systolic_arr_items[systolic_array_head] = SystolicArrayItem{
                    is_draining ? INVALID_ITEM_KV_BLOCK_IDX : k, cur_job};
                systolic_array_head += 1;
                if (systolic_array_head == SYSTOLIC_DEPTH) systolic_array_head = 0u;

                // AIV activation order aligned with FlashMLA.
                ACTIVATE(5, run_issue_index_fetch);
                ACTIVATE(3, run_kv_nd2nz_and_push);
                ACTIVATE(1, run_softmax);
                ACTIVATE(5, run_process_index);
                // Issue KV gather after process_index when they collide on offset 5,
                // so the scalar core does not stall the cube core.
                bool gather_later = GET_ITEM(5).kv_block_idx != INVALID_ITEM_KV_BLOCK_IDX &&
                                    GET_ITEM(5).kv_block_idx % (INDEX_BLOCK_SIZE / B_TOPK) == 0;
                if (gather_later) ACTIVATE(1, run_set_is_rescale_triggered_flag);
                ACTIVATE(5, run_issue_kv_gather);
                if (!gather_later) ACTIVATE(1, run_set_is_rescale_triggered_flag);
                ACTIVATE(0, run_scale_o);
            }
            if (is_draining) break;
            cur_job = get_next_job(cur_job);
            if (!cur_job.is_valid()) is_draining = true;
        }
        #undef ACTIVATE
        #undef GET_ITEM

    } else {
        // =================== AIC (Cube) side ===================
        __ca__ bfloat16_t* l0a = (__ca__ bfloat16_t*)0;
        __cb__ bfloat16_t* l0b = (__cb__ bfloat16_t*)0;
        __cc__ float* l0c_o = (__cc__ float*)0;
        __cc__ float* l0c_p = l0c_o + MMA_M * D_VO;

        // L1 address plan (shared L1Layout, lo/hi bank balance)
        __cbuf__ bfloat16_t* l1_q_lo   = (__cbuf__ bfloat16_t*)(L1Layout::Q_LO_BASE);
        __cbuf__ bfloat16_t* l1_kv_lo  = (__cbuf__ bfloat16_t*)(L1Layout::KV_LO_BASE);
        __cbuf__ bfloat16_t* l1_s      = (__cbuf__ bfloat16_t*)(L1Layout::S_BASE);
        __cbuf__ bfloat16_t* l1_kv_hi  = (__cbuf__ bfloat16_t*)(L1Layout::KV_HI_BASE);
        __cbuf__ bfloat16_t* l1_q_hi   = (__cbuf__ bfloat16_t*)(L1Layout::Q_HI_BASE);

        asc_set_l0c2gm_nz2nd(1u, 0u, 0u);
        uint64_t q_nz_params = uint64_t(1) | (uint64_t(1) << 16) | (uint64_t(MMA_M_PER_V) << 32);
        asc_set_gm2l1_nz_para(q_nz_params);
        // FlashMLA alignment: configure L0B repeat for L1->L0B copy.
        asc_set_l3d_rpt_b(1u << 16);

        // initial credit flags (mirrors FMLA kernel_body.h L1359-1365)
        #pragma unroll
        for (uint32_t i = 0; i < S_BUF_NUM; ++i)
            cross_core_set_2aiv<PIPE_S>(CrossCoreFlags::L1_S_EMPTY + i);
        #pragma unroll
        for (uint32_t i = 0; i < NUM_L1_KV_BUFS; ++i)
            cross_core_set_2aiv<PIPE_S>(CrossCoreFlags::L1_KV_BUF_EMPTY + i);
        #pragma unroll
        for (uint32_t i = 0; i < NUM_L1_Q_BUFS; ++i)
            set_flag(PIPE_MTE1, PIPE_MTE2, event_t(CubeCoreFlags::L1_Q_EMPTY + i));

        OuterLoopArgs job = ((uint32_t)get_block_idx() >= params.total_q)
            ? get_outer_args(params, 0, 0xffffffffu, 0)
            : get_outer_args(params, 0, (uint32_t)get_block_idx(), 0);
        uint32_t l0a_cur = 0;

        auto load_q = [&](const OuterLoopArgs& a) __aicore__ {
            uint32_t qb = a.job_idx % NUM_L1_Q_BUFS;
            wait_flag(PIPE_MTE1, PIPE_MTE2, event_t(CubeCoreFlags::L1_Q_EMPTY + qb));
            __gm__ bfloat16_t* qbase = params.q + a.batch_or_s_q_idx * params.stride_q_s_q;
            // FMLA L1379-1398: load full D_QK for both 32-head halves.
            // lo bank = heads 0..31, hi bank = heads 32..63.
            asc_copy_gm2l1_nd2nz(l1_q_lo + qb * (MMA_M_PER_V * D_QK), qbase,
                params.stride_q_h_q * sizeof(bfloat16_t),
                (uint32_t)LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV,
                MMA_M_PER_V, D_QK, 0u, false);
            asc_copy_gm2l1_nd2nz(l1_q_hi + qb * (MMA_M_PER_V * D_QK),
                qbase + MMA_M_PER_V * params.stride_q_h_q,
                params.stride_q_h_q * sizeof(bfloat16_t),
                (uint32_t)LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV,
                MMA_M_PER_V, D_QK, 0u, false);
            set_flag(PIPE_MTE2, PIPE_MTE1, event_t(CubeCoreFlags::L1_Q_FULL + qb));
        };

        auto qk_gemm = [&](const OuterLoopArgs& a, uint32_t blk) __aicore__ {
            uint32_t kv_idx = (a.sum_prev_blocks + blk) % NUM_L1_KV_BUFS;
            uint32_t p_slot = blk % P_BUF_NUM;
            uint32_t q_l1 = a.job_idx % NUM_L1_Q_BUFS;
            asc_set_mmad_direction_m();
            // --- 4 NoPE tiles (128 each), l0b tile_idx 0..3 ---
            #pragma unroll
            for (uint32_t t = 0; t < QK_NOPE_TILES; ++t) {
                // (A) FMLA L1413-1415: wait Q-full on first tile of first block.
                if (t == 0 && blk == 0)
                    wait_flag(PIPE_MTE2, PIPE_MTE1, event_t(CubeCoreFlags::L1_Q_FULL + q_l1));
                // load Q tile -> L0A[t], K tile -> L0B[t] (lo+hi banks)
                uint32_t qa = l0a_cur; plus_one_and_mod<NUM_L0A_BUFS>(l0a_cur);
                get_buf(PIPE_MTE1, CubeBufID::L0A_BUF + qa, false);
                asc_copy_l12l0a(l0a + qa * (MMA_M * L12L0_TILE),
                    l1_q_lo + q_l1 * (MMA_M_PER_V * D_QK), 0,
                    t * (L12L0_TILE / FRACTAL_W),
                    MMA_M_PER_V / FRACTAL_H, L12L0_TILE / FRACTAL_W,
                    MMA_M_PER_V / FRACTAL_H, MMA_M / FRACTAL_H);
                asc_copy_l12l0a(l0a + qa * (MMA_M * L12L0_TILE) + MMA_M_PER_V * FRACTAL_W,
                    l1_q_hi + q_l1 * (MMA_M_PER_V * D_QK), 0,
                    t * (L12L0_TILE / FRACTAL_W),
                    MMA_M_PER_V / FRACTAL_H, L12L0_TILE / FRACTAL_W,
                    MMA_M_PER_V / FRACTAL_H, MMA_M / FRACTAL_H);
                rls_buf(PIPE_MTE1, CubeBufID::L0A_BUF + qa, false);

                // (C) FMLA L1439-1441: wait KV-full before reading K from L1.
                if (t == 0)
                    cross_core_wait_2aiv<PIPE_MTE1>(CrossCoreFlags::L1_KV_BUF_FULL + kv_idx);
                get_buf(PIPE_MTE1, CubeBufID::L0B_BUF + t, false);
                asc_copy_l12l0b(l0b + t * (B_TOPK * L12L0_TILE),
                    l1_kv_lo + kv_idx * (B_TOPK_PER_V * D_QK), 0,
                    t * (L12L0_TILE / FRACTAL_W),
                    B_TOPK_PER_V / FRACTAL_H, L12L0_TILE / FRACTAL_W,
                    B_TOPK_PER_V / FRACTAL_H, B_TOPK / FRACTAL_H);
                asc_copy_l12l0b(l0b + t * (B_TOPK * L12L0_TILE) + B_TOPK_PER_V * FRACTAL_H,
                    l1_kv_hi + kv_idx * (B_TOPK_PER_V * D_QK), 0,
                    t * (L12L0_TILE / FRACTAL_W),
                    B_TOPK_PER_V / FRACTAL_H, L12L0_TILE / FRACTAL_W,
                    B_TOPK_PER_V / FRACTAL_H, B_TOPK / FRACTAL_H);
                rls_buf(PIPE_MTE1, CubeBufID::L0B_BUF + t, false);

                get_buf(PIPE_M, CubeBufID::L0A_BUF + qa, false);
                get_buf(PIPE_M, CubeBufID::L0B_BUF + t, false);
                asc_mmad(l0c_p, l0a + qa * (MMA_M * L12L0_TILE),
                    l0b + t * (B_TOPK * L12L0_TILE),
                    MMA_M, L12L0_TILE, B_TOPK, 2, true, false, t == 0);
                rls_buf(PIPE_M, CubeBufID::L0A_BUF + qa, true);
                rls_buf(PIPE_M, CubeBufID::L0B_BUF + t, true);
            }
            // --- RoPE tile (64), reuse L0B[0], accumulate as last tile ---
            {
                uint32_t qa = l0a_cur; plus_one_and_mod<NUM_L0A_BUFS>(l0a_cur);
                get_buf(PIPE_MTE1, CubeBufID::L0A_BUF + qa, false);
                asc_copy_l12l0a(l0a + qa * (MMA_M * L12L0_TILE),
                    l1_q_lo + q_l1 * (MMA_M_PER_V * D_QK),
                    0, D_NOPE / FRACTAL_W, MMA_M_PER_V / FRACTAL_H, D_ROPE / FRACTAL_W,
                    MMA_M_PER_V / FRACTAL_H, MMA_M / FRACTAL_H);
                asc_copy_l12l0a(l0a + qa * (MMA_M * L12L0_TILE) + MMA_M_PER_V * FRACTAL_W,
                    l1_q_hi + q_l1 * (MMA_M_PER_V * D_QK),
                    0, D_NOPE / FRACTAL_W, MMA_M_PER_V / FRACTAL_H, D_ROPE / FRACTAL_W,
                    MMA_M_PER_V / FRACTAL_H, MMA_M / FRACTAL_H);
                rls_buf(PIPE_MTE1, CubeBufID::L0A_BUF + qa, false);
                // (B) FMLA L1433-1435: return Q credit after last Q tile of
                // the last block, so the next job's load_q can proceed.
                if (blk + 1 == a.num_topk_blocks)
                    set_flag(PIPE_MTE1, PIPE_MTE2, event_t(CubeCoreFlags::L1_Q_EMPTY + q_l1));

                get_buf(PIPE_MTE1, CubeBufID::L0B_BUF + 0, false); // reuse buf0
                asc_copy_l12l0b(l0b + 0,
                    l1_kv_lo + kv_idx * (B_TOPK_PER_V * D_QK),
                    0, D_NOPE / FRACTAL_W, B_TOPK_PER_V / FRACTAL_H, D_ROPE / FRACTAL_W,
                    B_TOPK_PER_V / FRACTAL_H, B_TOPK / FRACTAL_H);
                asc_copy_l12l0b(l0b + 0 + B_TOPK_PER_V * FRACTAL_H,
                    l1_kv_hi + kv_idx * (B_TOPK_PER_V * D_QK),
                    0, D_NOPE / FRACTAL_W, B_TOPK_PER_V / FRACTAL_H, D_ROPE / FRACTAL_W,
                    B_TOPK_PER_V / FRACTAL_H, B_TOPK / FRACTAL_H);
                rls_buf(PIPE_MTE1, CubeBufID::L0B_BUF + 0, false);

                get_buf(PIPE_M, CubeBufID::L0A_BUF + qa, false);
                get_buf(PIPE_M, CubeBufID::L0B_BUF + 0, false);
                asc_mmad(l0c_p, l0a + qa * (MMA_M * L12L0_TILE), l0b,
                    MMA_M, D_ROPE, B_TOPK, 3 /*last*/, true, false, false /*accum*/);
                rls_buf(PIPE_M, CubeBufID::L0A_BUF + qa, true);
                rls_buf(PIPE_M, CubeBufID::L0B_BUF + 0, true);
            }
            // L0C P -> UB (FixPipe), then AIV softmax reads it and pushes P to L1_S.
            cross_core_wait_2aiv<PIPE_FIX>(CrossCoreFlags::UBUF_P_EMPTY + p_slot);
            // FMLA 22-arg legacy -> CANN 9.2.1 15-arg enum form.
            // legacy: n=B_TOPK, m=MMA_M, dst_stride=MMA_M_PER_V*16, src_stride=MMA_M,
            //         dual_dst_ctl=1(SPLIT_M), sub_blockid=0, unit_flag_ctl=3(ENABLE_UPDATE),
            //         NZ2ND_en=false; quant/relu/post all off.
            asc_copy_l0c2ub(
                ub.p[p_slot], l0c_p,
                B_TOPK, MMA_M, MMA_M_PER_V * FRACTAL_W, MMA_M,
                /*sub_blockid=*/0,
                /*dual_dst_ctrl=*/asc_dual_dst_mode::DUAL_DST_SPLIT_M,
                /*unit_flag_mode=*/asc_unit_flag_mode::ENABLE_UPDATE,
                /*quant_pre_mode=*/asc_quant_mode::NoQuant,
                /*relu_pre_mode=*/asc_relu_pre_mode::NONE,
                /*enable_channel_split=*/false,
                /*enable_nz2nd=*/false,
                /*enable_nz2dn=*/false,
                /*enable_clip_relu_pre=*/false);
            cross_core_set_2aiv<PIPE_FIX>(CrossCoreFlags::UBUF_P_FULL + p_slot);
        };

        // Number of O fragments already copied out for the current job.
        uint32_t o_block_idx = 0;

        // L0C -> UB FixPipe of the accumulated O, split into D_VO/128 fragments.
        // IS_LAST_BLOCK uses unit_flag=3 to chain "last SV -> out copy-out ->
        // first SV of next job"; other blocks synchronize via L0C_O_FULL/EMPTY.
        auto trigger_o_copy_out = [&]<bool IS_LAST_BLOCK>() __aicore__ {
            // legacy unit_flag_ctl 3(ENABLE_UPDATE)/0(DISABLE) -> enum
            asc_unit_flag_mode unit_flag_mode = IS_LAST_BLOCK
                ? asc_unit_flag_mode::ENABLE_UPDATE
                : asc_unit_flag_mode::DISABLE;
            if constexpr (!IS_LAST_BLOCK) {
                set_flag(PIPE_M, PIPE_FIX, event_t(CubeCoreFlags::L0C_O_FULL));
                wait_flag(PIPE_M, PIPE_FIX, event_t(CubeCoreFlags::L0C_O_FULL));
            }
            #pragma unroll
            for (uint32_t i = 0; i < NUM_OUTPUT_FRAG; ++i) {
                uint32_t frag_buf = i % NUM_OUTPUT_FRAG_BUFS;
                if (i < NUM_OUTPUT_FRAG_BUFS) {
                    cross_core_wait_2aiv<PIPE_FIX>(CrossCoreFlags::UBUF_O_FRAG_FREE + frag_buf);
                } else {
                    cross_core_wait_2aiv<PIPE_FIX>(
                        CrossCoreFlags::UBUF_O_FRAG_HEAD_CONSUMED + frag_buf);
                }
                // FMLA legacy 22-arg -> CANN 9.2.1 15-arg enum form.
                // NZ2ND_en=true: loop_dst_stride = output ND row width (OUTPUT_FRAG_D).
                asc_copy_l0c2ub(
                    ub.cur_o_frag[frag_buf][0],   // UB dst
                    l0c_o + i * (MMA_M * L12L0_TILE),  // L0C src (128-wide tile)
                    /*n_size=*/OUTPUT_FRAG_D,
                    /*m_size=*/MMA_M,
                    /*dst_stride=*/OUTPUT_FRAG_D,
                    /*src_stride=*/MMA_M,
                    /*sub_blockid=*/0,
                    /*dual_dst_ctrl=*/asc_dual_dst_mode::DUAL_DST_SPLIT_M,
                    /*unit_flag_mode=*/unit_flag_mode,
                    /*quant_pre_mode=*/asc_quant_mode::NoQuant,
                    /*relu_pre_mode=*/asc_relu_pre_mode::NONE,
                    /*enable_channel_split=*/false,
                    /*enable_nz2nd=*/true,
                    /*enable_nz2dn=*/false,
                    /*enable_clip_relu_pre=*/false);
                cross_core_set_2aiv<PIPE_FIX>(CrossCoreFlags::UBUF_O_FRAG_FULL + frag_buf);
            }
            if constexpr (!IS_LAST_BLOCK) {
                set_flag(PIPE_FIX, PIPE_M, event_t(CubeCoreFlags::L0C_O_EMPTY));
                wait_flag(PIPE_FIX, PIPE_M, event_t(CubeCoreFlags::L0C_O_EMPTY));
            }
        };

        auto sv_gemm = [&](const OuterLoopArgs& a, uint32_t blk) __aicore__ {
            // V = KV first 512 cols; 4 tiles, transpose; S from L0A.
            // L0C O accumulates across blocks; route A reads SSBUF vote to
            // decide trigger_o_copy_out *before* the SV MMA, then clears L0C.
            uint32_t kv_idx = (a.sum_prev_blocks + blk) % NUM_L1_KV_BUFS;
            uint32_t s_slot = blk % S_BUF_NUM;
            bool is_last_block = (blk + 1 == a.num_topk_blocks);
            if (blk == 0) o_block_idx = 0;

            bool should_copy_out = false;
            if (blk > 0) {
                auto* ptr = ss.is_rescale_triggered[a.job_idx % 8][blk % 8];
                cross_core_wait_2aiv<PIPE_S>(CrossCoreFlags::SS_BUFFER_V2C);
                cross_core_set_2aiv<PIPE_S>(CrossCoreFlags::SS_BUFFER_C2V);
                uint64_t vote = *(volatile __ssbuf__ uint64_t*)ptr;
                should_copy_out = vote > 0;
                if (should_copy_out) {
                    trigger_o_copy_out.template operator()<false>();
                    o_block_idx += 1;
                }
            }

            asc_set_mmad_direction_n();
            // Load S -> L0A once (block0 MMA and copied-out blocks drop the
            // previous value). V is loaded tile-by-tile into L0B (transposed).
            uint32_t s_l0a = l0a_cur;
            plus_one_and_mod<NUM_L0A_BUFS>(l0a_cur);
            __ca__ bfloat16_t* s_ptr = l0a + s_l0a * (MMA_M * L12L0_TILE);

            #pragma unroll
            for (uint32_t t = 0; t < QK_NOPE_TILES; ++t) {
                get_buf(PIPE_MTE1, CubeBufID::L0B_BUF + t, false);
                asc_copy_l12l0b_transpose(l0b + t * (B_TOPK * L12L0_TILE),
                    l1_kv_lo + kv_idx * (B_TOPK_PER_V * D_QK), 0,
                    t * (L12L0_TILE / FRACTAL_W),
                    B_TOPK_PER_V / FRACTAL_H, L12L0_TILE / FRACTAL_W,
                    B_TOPK_PER_V / FRACTAL_H, L12L0_TILE / FRACTAL_H);
                asc_copy_l12l0b_transpose(l0b + t * (B_TOPK * L12L0_TILE) + B_TOPK_PER_V * L12L0_TILE,
                    l1_kv_hi + kv_idx * (B_TOPK_PER_V * D_QK), 0,
                    t * (L12L0_TILE / FRACTAL_W),
                    B_TOPK_PER_V / FRACTAL_H, L12L0_TILE / FRACTAL_W,
                    B_TOPK_PER_V / FRACTAL_H, L12L0_TILE / FRACTAL_H);
                rls_buf(PIPE_MTE1, CubeBufID::L0B_BUF + t, false);
                // (D) FMLA L1562-1564: return KV credit after V is consumed.
                if (t + 1 == QK_NOPE_TILES)
                    cross_core_set_2aiv<PIPE_MTE1>(CrossCoreFlags::L1_KV_BUF_EMPTY + kv_idx);

                if (t == 0) {
                    // (E) already present: wait S-full (FMLA L1568).
                    cross_core_wait_2aiv<PIPE_MTE1>(CrossCoreFlags::L1_S_FULL + s_slot);
                    get_buf(PIPE_MTE1, CubeBufID::L0A_BUF + s_l0a, false);
                    asc_copy_l12l0a(s_ptr, l1_s + s_slot * L1Layout::S_BUF_STRIDE, 0, 0,
                        MMA_M / FRACTAL_H, B_TOPK / FRACTAL_W,
                        MMA_M / FRACTAL_H, MMA_M / FRACTAL_H);
                    rls_buf(PIPE_MTE1, CubeBufID::L0A_BUF + s_l0a, false);
                    // (F) FMLA L1579: return S credit right after L1->L0A read.
                    cross_core_set_2aiv<PIPE_MTE1>(CrossCoreFlags::L1_S_EMPTY + s_slot);
                    // P1 S L0A lifetime: acquire M ownership once at tile0 and
                    // keep it through the whole SV tile loop, as in FlashMLA.
                    get_buf(PIPE_M, CubeBufID::L0A_BUF + s_l0a, false);
                }

                uint32_t unit_flag = is_last_block ? 3 : (blk == 0 ? 2 : 0);
                get_buf(PIPE_M, CubeBufID::L0B_BUF + t, false);
                asc_mmad(l0c_o + t * (MMA_M * L12L0_TILE),
                    s_ptr, l0b + t * (B_TOPK * L12L0_TILE),
                    MMA_M, B_TOPK, L12L0_TILE, unit_flag, true, false,
                    /*drop_prev=*/(blk == 0 || should_copy_out));
                rls_buf(PIPE_M, CubeBufID::L0B_BUF + t, true);
            }
            // P1 S L0A lifetime: release once after all SV tiles consumed S.
            rls_buf(PIPE_M, CubeBufID::L0A_BUF + s_l0a, false);

            if (is_last_block) {
                // Final O: FixPipe copy-out + AIV will run get_final_output_vf.
                trigger_o_copy_out.template operator()<true>();
            }
        };

        if (job.is_valid()) {
            load_q(job);
            qk_gemm(job, 0);
        }
        do {
            uint32_t nxt_sq = job.batch_or_s_q_idx + GRID_SHAPE;
            uint32_t nb = job.sum_prev_blocks + job.num_topk_blocks;
            // Mirror AIV get_next_job(): mark the job invalid once we run past
            // total_q. Otherwise is_valid() stays true (batch != 0xffffffff)
            // and the AIC spins on phantom jobs, blocking forever on
            // L1_KV_BUF_FULL that the drained AIV will never set.
            OuterLoopArgs nxt = (nxt_sq >= params.total_q)
                ? get_outer_args(params, job.job_idx + 1, 0xffffffffu, nb)
                : get_outer_args(params, job.job_idx + 1, nxt_sq, nb);
            if (nxt.is_valid()) load_q(nxt);
            // FlashMLA-style cross-job AIC bridge after AIV order fix.
            // QK(cur,0) is issued in prologue; here QK(nxt,0) precedes SV(cur,last).
            if (job.num_topk_blocks > 0) {
                for (uint32_t blk = 0; blk + 1 < job.num_topk_blocks; ++blk) {
                    qk_gemm(job, blk + 1);
                    sv_gemm(job, blk);
                }
                if (nxt.is_valid()) {
                    qk_gemm(nxt, 0);
                }
                sv_gemm(job, job.num_topk_blocks - 1);
            }
            job = nxt;
        } while (job.is_valid());
    }
}

// ----------------------------------------------------------------------------
// 10. Launcher (host-side; excluded from device-only op_kernel builds by
//     defining GLM53_HYBRID_NO_LAUNCHER before including this header)
// ----------------------------------------------------------------------------
#ifndef GLM53_HYBRID_NO_LAUNCHER
template<typename Kernel>
__global__ __mix__(1, 2) void hybrid_kernel(const HybridParams p, const AuxParams a) {
    hybrid_kernel_devfunc(p, a);
}

inline void run_hybrid_kernel(const HybridParams& params) {
    AuxParams aux{};
    // page_block_size must be a power of two for the shift fast-div-mod
    aux.page_block_size_shift = 0;
    uint32_t pb = params.page_block_size;
    while ((1u << aux.page_block_size_shift) < pb) aux.page_block_size_shift++;

    uint32_t num_ctas = min(params.total_q, (uint32_t)GRID_SHAPE);
    hybrid_kernel<void><<<num_ctas, 0, params.stream_id>>>(params, aux);
}
#endif // GLM53_HYBRID_NO_LAUNCHER

} // namespace sparse_fwd
} // namespace hybrid
} // namespace glm53
