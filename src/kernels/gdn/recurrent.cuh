// Modified for qwengine from cinference:src/ops/linear_attention/gated_delta_net/recurrent.cuh @ 383e5db. See NOTICE.
//
// qwengine changes: single sequence, 16/32 head geometry sharded by TP in {1, 2}, strided q/k/v
// views into the conv output, device-resident slot/commit control, and one staged kernel shared by
// the T=1 decode, the verify record and the fold so that their arithmetic is identical by
// construction. Every multiply-add in the recurrence is an explicit fmaf, so no path depends on
// compiler contraction.

#pragma once

#include "kernels/common/pdl.cuh"
#include "kernels/gdn/common.cuh"
#include "kernels/gdn/gdn.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace qwengine::kernels::gdn {

inline constexpr int kDvPerWarp  = 4;
inline constexpr int kNumWarps   = 4;
inline constexpr int kBlockDv    = kNumWarps * kDvPerWarp;
inline constexpr int kQkPerLane  = kStateDim / kWarpSize;
inline constexpr int kStateTiles = kStateDim / kBlockDv;
inline constexpr int kGroup      = kValueHeadCount / kQkHeadCount;
inline constexpr int kMaxWidth   = gdn_dims::kMaxRecordWidth;

inline constexpr float kQkL2NormEps = 1.0e-6f;
inline constexpr float kOutputScale = 0.08838834764831845f; // 1/sqrt(128)

static_assert(kStateDim % kWarpSize == 0);
static_assert(kQkPerLane == 4);
static_assert(kStateTiles == 8);
static_assert(kGroup == 2);

using gdn_dims::kLayers;

struct RawQkLane {
    Bf16x4Pack bits;
    float value[kQkPerLane];
};

__device__ __forceinline__ RawQkLane load_raw_qk_lane(const __nv_bfloat16* base,
                                                      std::uint32_t dqk_base) {
    RawQkLane out;
    out.bits        = load_vec<Bf16x4Pack>(base + dqk_base);
    const float2 lo = bf16x2_to_float2(out.bits.pair[0]);
    const float2 hi = bf16x2_to_float2(out.bits.pair[1]);
    out.value[0]    = lo.x;
    out.value[1]    = lo.y;
    out.value[2]    = hi.x;
    out.value[3]    = hi.y;
    return out;
}

// Lane partial of a 128-wide head's sum of squares.
__device__ __forceinline__ float lane_sumsq(const float (&value)[kQkPerLane]) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kQkPerLane; ++i) { sum = fmaf(value[i], value[i], sum); }
    return sum;
}

// Normalization scale of one head, formed on lane 0 and broadcast (all paths use this form).
__device__ __forceinline__ float head_l2_scale(float lane_partial, int lane) {
    const float sum = warp_reduce_sum(lane_partial);
    float inv       = lane == 0 ? rsqrtf(sum + kQkL2NormEps) : 0.0f;
    return __shfl_sync(kFullWarpMask, inv, 0);
}

__device__ __forceinline__ void row_partials(const float (&state)[kDvPerWarp][kQkPerLane],
                                             const float (&vec)[kQkPerLane],
                                             float (&partial)[kDvPerWarp]) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        partial[r] = 0.0f;
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { partial[r] = fmaf(state[r][c], vec[c], partial[r]); }
    }
}

// Sums the lane partials of a warp's four state rows with the pairwise tree of four warp_sum
// butterflies (offsets 16, 8, 4, 2, 1), exchanging only the rows a lane keeps: two rows at offset
// 16, one at offset 8, then one row to the end. Floating-point addition is commutative, so each
// row sum equals its warp_sum result bit for bit, with six shuffles instead of twenty. Returns the
// sum of row (lane >> 3) & 3, which lanes 8r..8r+7 hold for row r.
__device__ __forceinline__ float gdn_row_sums(const float (&partial)[kDvPerWarp], int lane) {
    static_assert(kDvPerWarp == 4 && kWarpSize == 32);
    const bool upper16 = (lane & 16) != 0;
    const float pair0  = (upper16 ? partial[2] : partial[0]) +
                         __shfl_xor_sync(kFullWarpMask, upper16 ? partial[0] : partial[2], 16);
    const float pair1  = (upper16 ? partial[3] : partial[1]) +
                         __shfl_xor_sync(kFullWarpMask, upper16 ? partial[1] : partial[3], 16);
    const bool upper8  = (lane & 8) != 0;
    float sum =
        (upper8 ? pair1 : pair0) + __shfl_xor_sync(kFullWarpMask, upper8 ? pair0 : pair1, 8);
    sum += __shfl_xor_sync(kFullWarpMask, sum, 4);
    sum += __shfl_xor_sync(kFullWarpMask, sum, 2);
    sum += __shfl_xor_sync(kFullWarpMask, sum, 1);
    return sum;
}

__device__ __forceinline__ float gdn_delta(float beta, float value, float alpha, float projection) {
    return beta * fmaf(-alpha, projection, value);
}

__device__ __forceinline__ float gdn_update(float alpha, float state, float delta, float key) {
    return fmaf(delta, key, alpha * state);
}

__device__ __forceinline__ void load_state_tile(float (&state)[kDvPerWarp][kQkPerLane],
                                                const float* head_base, std::uint32_t dv_base,
                                                std::uint32_t dqk_base) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        store_vec(state[r], load_vec<float4>(head_base +
                                             static_cast<std::int64_t>(dv_base + r) * kStateDim +
                                             dqk_base));
    }
}

__device__ __forceinline__ void load_state_tile_cg(float (&state)[kDvPerWarp][kQkPerLane],
                                                   const float* head_base, std::uint32_t dv_base,
                                                   std::uint32_t dqk_base) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        const float* ptr = head_base + static_cast<std::int64_t>(dv_base + r) * kStateDim + dqk_base;
        asm volatile("ld.global.cg.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                     : "=f"(state[r][0]), "=f"(state[r][1]), "=f"(state[r][2]), "=f"(state[r][3])
                     : "l"(ptr));
    }
}

__device__ __forceinline__ void store_state_tile(const float (&state)[kDvPerWarp][kQkPerLane],
                                                 float* head_base, std::uint32_t dv_base,
                                                 std::uint32_t dqk_base) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        store_vec(head_base + static_cast<std::int64_t>(dv_base + r) * kStateDim + dqk_base,
                  load_vec<float4>(state[r]));
    }
}

template <int TP>
__device__ __forceinline__ std::int64_t state_layer_offset(std::int32_t slot, std::int32_t layer,
                                                           std::int32_t num_layers) {
    using D = gdn_dims::Sharded<TP>;
    return (static_cast<std::int64_t>(slot) * num_layers + layer) *
           static_cast<std::int64_t>(D::kRecurrentLayerElems);
}

template <int TP>
__device__ __forceinline__ std::int64_t conv_layer_offset(std::int32_t slot, std::int32_t layer,
                                                          std::int32_t num_layers) {
    using D = gdn_dims::Sharded<TP>;
    return (static_cast<std::int64_t>(slot) * num_layers + layer) *
           static_cast<std::int64_t>(D::kConvLayerElems);
}

// Record column of (layer, token) in every record plane.
__device__ __forceinline__ std::int64_t record_column(std::int32_t layer, std::int32_t token) {
    return static_cast<std::int64_t>(layer) * kMaxWidth + token;
}

// ---------------------------------------------------------------------------------------------
// Staged form (decode T=1, verify record T<=16, fold). One CTA owns one value head and a 16-row
// state tile (4 warps x 4 rows, each lane 4 key columns).

enum class StagedMode { Decode, BatchedDecode, Record, RecordTree, Fold };

struct StagedParams {
    // Decode/Record sources: q/k/v views with a shared row stride, g/beta [T][32/TP].
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    std::int64_t qkv_ld;
    const float* g;
    const float* beta;
    // Records (written by Record, read by Fold).
    __nv_bfloat16* key_record;
    __nv_bfloat16* value_record;
    uint2* gate_record;
    const __nv_bfloat16* conv_record;
    // State pool.
    float* recurrent;
    __nv_bfloat16* conv_state;
    const GdnStepControl* control;
    const std::int32_t* slot_ids;
    __nv_bfloat16* out;
    std::int32_t layer;       // Decode/Record
    std::int32_t num_layers;  // virtual GDN layer count (>= 30), slot stride
    std::int32_t fold_layers; // Fold: layers to fold (<= num_layers, 0 => num_layers)
    std::int32_t width;
    const TreeSpecDev* tree;         // RecordTree: device tree topology
    const std::int8_t* winning_path; // Fold: optional [commit] column indices (nullptr => 0..commit-1)
};

// Fold: conv history of the committed prefix, tail3(source history || record[0:commit]).
template <int TP>
__device__ __forceinline__ void fold_conv_history(const StagedParams& p, std::int32_t layer,
                                                  std::int32_t tile_block, int tid,
                                                  const GdnStepControl& control,
                                                  std::int32_t commit) {
    using D = gdn_dims::Sharded<TP>;
    constexpr std::int32_t kConvC = D::kConvChannels;
    if (tile_block >= kConvC / 128) { return; }
    const std::int32_t channel = tile_block * 128 + tid;
    const __nv_bfloat16* source =
        p.conv_state + conv_layer_offset<TP>(control.source_slot, layer, p.num_layers) + channel;
    __nv_bfloat16* destination =
        p.conv_state + conv_layer_offset<TP>(control.destination_slot, layer, p.num_layers) +
        channel;
    const __nv_bfloat16* record = p.conv_record + record_column(layer, 0) * kConvC + channel;
    const auto tap              = [&](std::int32_t step_i) {
        const std::int32_t col = p.winning_path ? static_cast<std::int32_t>(p.winning_path[step_i])
                                                : step_i;
        return record[static_cast<std::int64_t>(col) * kConvC];
    };
    __nv_bfloat16 h0;
    __nv_bfloat16 h1;
    __nv_bfloat16 h2;
    if (commit == 0) {
        h0 = source[0];
        h1 = source[kConvC];
        h2 = source[2 * kConvC];
    } else if (commit == 1) {
        h0 = source[kConvC];
        h1 = source[2 * kConvC];
        h2 = tap(0);
    } else if (commit == 2) {
        h0 = source[2 * kConvC];
        h1 = tap(0);
        h2 = tap(1);
    } else {
        h0 = tap(commit - 3);
        h1 = tap(commit - 2);
        h2 = tap(commit - 1);
    }
    destination[0]          = h0;
    destination[kConvC]     = h1;
    destination[2 * kConvC] = h2;
}

// Zero-smem, zero-barrier T=1 decode path: prefetches the recurrent state tile BEFORE pdl_wait()
// (overlapping gdn_conv + gdn_gating), then runs bit-exact FP32 recurrence in registers.
template <int TP>
__device__ __forceinline__ void staged_decode_fast(const StagedParams& p, int tile) {
    using D = gdn_dims::Sharded<TP>;
    constexpr int kVHeads          = D::kValueHeads;
    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const std::uint32_t value_head = static_cast<std::uint32_t>(tile % kVHeads);
    const std::int32_t state_tile  = tile / kVHeads;
    const std::uint32_t qk_head    = value_head / kGroup;
    const std::uint32_t tile_dv    = static_cast<std::uint32_t>(state_tile * kBlockDv);
    const std::uint32_t dv_base    = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset =
        static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;

    pdl_trigger();
    const std::int32_t src_slot = pdl_load_settled(&p.control->source_slot);
    float* const state_ptr =
        p.recurrent + state_layer_offset<TP>(src_slot, p.layer, p.num_layers) + head_offset;
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile_cg(state, state_ptr, dv_base, dqk_base);
    pdl_wait();

    const __nv_bfloat16* const k_ptr = pdl_coherent(p.k) + static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const q_ptr = pdl_coherent(p.q) + static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const v_ptr = pdl_coherent(p.v) + static_cast<std::int64_t>(value_head) * kStateDim;
    const RawQkLane key_lane         = load_raw_qk_lane(k_ptr, dqk_base);
    const float key_factor           = head_l2_scale(lane_sumsq(key_lane.value), lane);
    const RawQkLane query_lane       = load_raw_qk_lane(q_ptr, dqk_base);
    const float query_factor         = head_l2_scale(lane_sumsq(query_lane.value), lane);
    const float alpha                = expf(pdl_coherent(p.g)[value_head]);
    const float beta                 = pdl_coherent(p.beta)[value_head];

    float key[kQkPerLane];
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) { key[c] = key_lane.value[c] * key_factor; }

    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);
    float partial[kDvPerWarp];
    row_partials(state, key, partial);
    const float projection  = gdn_row_sums(partial, lane);
    const float v_r         = __bfloat162float(v_ptr[dv_base + owned_row]);
    const float owned_delta = gdn_delta(beta, v_r, alpha, projection);
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) {
            state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
        }
    }

    float query[kQkPerLane];
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) { query[c] = query_lane.value[c] * query_factor; }
    row_partials(state, query, partial);
    const float attn_val = gdn_row_sums(partial, lane);
    if ((lane & 7) == 0) {
        p.out[static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
            __float2bfloat16(attn_val * kOutputScale);
    }
    store_state_tile(state, state_ptr, dv_base, dqk_base);
}

// Batched decode (B independent slots, 1 token per slot): grid = (kValueHeads, B, kStateTiles).
// Arithmetic is identical to staged_decode_fast.
template <int TP>
__device__ __forceinline__ void staged_batched_decode_fast(const StagedParams& p, int tile,
                                                           int token) {
    using D = gdn_dims::Sharded<TP>;
    constexpr int kVHeads          = D::kValueHeads;
    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const std::uint32_t value_head = static_cast<std::uint32_t>(tile % kVHeads);
    const std::int32_t state_tile  = tile / kVHeads;
    const std::uint32_t qk_head    = value_head / kGroup;
    const std::uint32_t tile_dv    = static_cast<std::uint32_t>(state_tile * kBlockDv);
    const std::uint32_t dv_base    = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset =
        static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;

    pdl_trigger();
    const std::int32_t src_slot = pdl_load_settled(&p.slot_ids[token]);
    float* const state_ptr =
        p.recurrent + state_layer_offset<TP>(src_slot, p.layer, p.num_layers) + head_offset;
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile_cg(state, state_ptr, dv_base, dqk_base);
    pdl_wait();

    const std::int64_t qkv_off = static_cast<std::int64_t>(token) * p.qkv_ld;
    const __nv_bfloat16* const k_ptr =
        pdl_coherent(p.k) + qkv_off + static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const q_ptr =
        pdl_coherent(p.q) + qkv_off + static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const v_ptr =
        pdl_coherent(p.v) + qkv_off + static_cast<std::int64_t>(value_head) * kStateDim;
    const RawQkLane key_lane   = load_raw_qk_lane(k_ptr, dqk_base);
    const float key_factor     = head_l2_scale(lane_sumsq(key_lane.value), lane);
    const RawQkLane query_lane = load_raw_qk_lane(q_ptr, dqk_base);
    const float query_factor   = head_l2_scale(lane_sumsq(query_lane.value), lane);
    const std::int64_t g_off   = static_cast<std::int64_t>(token) * kVHeads + value_head;
    const float alpha          = expf(pdl_coherent(p.g)[g_off]);
    const float beta           = pdl_coherent(p.beta)[g_off];

    float key[kQkPerLane];
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) { key[c] = key_lane.value[c] * key_factor; }

    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);
    float partial[kDvPerWarp];
    row_partials(state, key, partial);
    const float projection  = gdn_row_sums(partial, lane);
    const float v_r         = __bfloat162float(v_ptr[dv_base + owned_row]);
    const float owned_delta = gdn_delta(beta, v_r, alpha, projection);
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) {
            state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
        }
    }

    float query[kQkPerLane];
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) { query[c] = query_lane.value[c] * query_factor; }
    row_partials(state, query, partial);
    const float attn_val = gdn_row_sums(partial, lane);
    if ((lane & 7) == 0) {
        p.out[static_cast<std::int64_t>(token) * D::kValueDim +
              static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
            __float2bfloat16(attn_val * kOutputScale);
    }
    store_state_tile(state, state_ptr, dv_base, dqk_base);
}

// Verify record path: prefetches the recurrent state tile BEFORE pdl_wait() (overlapping
// gdn_conv_record + gdn_gating), stages all tokens via cp_async into smem (avoiding L1 thrash on
// coherent strided views), and uses #pragma unroll 1 to keep register pressure low for PDL overlap.
template <int TP>
__device__ __forceinline__ void staged_record_fast(const StagedParams& p, int tile) {
    using D = gdn_dims::Sharded<TP>;
    constexpr int kVHeads         = D::kValueHeads;
    constexpr int kThreads        = kWarpSize * kNumWarps;
    constexpr int kPacksPerColumn = kStateDim / 8;

    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const int thread               = warp * kWarpSize + lane;
    const std::uint32_t value_head = static_cast<std::uint32_t>(tile % kVHeads);
    const std::int32_t state_tile  = tile / kVHeads;
    const std::uint32_t qk_head    = value_head / kGroup;
    const std::uint32_t tile_dv    = static_cast<std::uint32_t>(state_tile * kBlockDv);
    const std::uint32_t dv_base    = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset =
        static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;

    __shared__ __align__(16) __nv_bfloat16 key_raw[kMaxWidth][kStateDim];
    __shared__ __align__(16) __nv_bfloat16 query_raw[kMaxWidth][kStateDim];
    __shared__ __align__(16) __nv_bfloat16 value_raw[kMaxWidth][kBlockDv];
    __shared__ float key_scale[kMaxWidth];
    __shared__ float query_scale[kMaxWidth];
    __shared__ float decay[kMaxWidth];
    __shared__ __align__(8) uint2 gate_raw[kMaxWidth];

    pdl_trigger();
    const std::int32_t src_slot = pdl_load_settled(&p.control->source_slot);
    const float* const state_read =
        p.recurrent + state_layer_offset<TP>(src_slot, p.layer, p.num_layers) + head_offset;
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile_cg(state, state_read, dv_base, dqk_base);
    pdl_wait();

    const __nv_bfloat16* const key_base =
        pdl_coherent(p.k) + static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const query_base =
        pdl_coherent(p.q) + static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const value_base =
        pdl_coherent(p.v) + static_cast<std::int64_t>(value_head) * kStateDim;
    const float* const g_ptr    = pdl_coherent(p.g);
    const float* const beta_ptr = pdl_coherent(p.beta);
    const std::int32_t valid    = p.width;

    for (int task = thread; task < valid * kPacksPerColumn; task += kThreads) {
        const int token = task / kPacksPerColumn;
        const int pack  = task - token * kPacksPerColumn;
        cp_async<16>(&key_raw[token][pack * 8], key_base + token * p.qkv_ld + pack * 8);
        cp_async<16>(&query_raw[token][pack * 8], query_base + token * p.qkv_ld + pack * 8);
    }
    for (int task = thread; task < valid * (kBlockDv / 8); task += kThreads) {
        const int token = task / (kBlockDv / 8);
        const int pack  = task - token * (kBlockDv / 8);
        cp_async<16>(&value_raw[token][pack * 8],
                     value_base + token * p.qkv_ld + tile_dv + pack * 8);
    }
    for (int token = thread; token < valid; token += kThreads) {
        const std::int64_t offset = static_cast<std::int64_t>(token) * kVHeads + value_head;
        cp_async<4>(&gate_raw[token].x, g_ptr + offset);
        cp_async<4>(&gate_raw[token].y, beta_ptr + offset);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    for (int token = warp; token < valid; token += kNumWarps) {
        const RawQkLane key   = load_raw_qk_lane(key_raw[token], dqk_base);
        const float ks        = head_l2_scale(lane_sumsq(key.value), lane);
        const RawQkLane query = load_raw_qk_lane(query_raw[token], dqk_base);
        const float qs        = head_l2_scale(lane_sumsq(query.value), lane);
        if (lane == 0) {
            key_scale[token]   = ks;
            query_scale[token] = qs;
            decay[token]       = expf(__uint_as_float(gate_raw[token].x));
        }
    }

    if (state_tile == 0 && (value_head & 1u) == 0u) {
        for (int task = thread; task < valid * kPacksPerColumn; task += kThreads) {
            const int token = task / kPacksPerColumn;
            const int pack  = task - token * kPacksPerColumn;
            __nv_bfloat16* destination =
                p.key_record + record_column(p.layer, token) * D::kKeyDim +
                static_cast<std::int64_t>(qk_head) * kStateDim;
            store_vec(destination + pack * 8, load_vec<uint4>(&key_raw[token][pack * 8]));
        }
    }
    for (int task = thread; task < valid * (kBlockDv / 8); task += kThreads) {
        const int token = task / (kBlockDv / 8);
        const int pack  = task - token * (kBlockDv / 8);
        __nv_bfloat16* destination =
            p.value_record + record_column(p.layer, token) * D::kValueDim +
            static_cast<std::int64_t>(value_head) * kStateDim;
        store_vec(destination + tile_dv + pack * 8, load_vec<uint4>(&value_raw[token][pack * 8]));
    }
    if (state_tile == 0) {
        for (int token = thread; token < valid; token += kThreads) {
            p.gate_record[record_column(p.layer, token) * kVHeads + value_head] =
                gate_raw[token];
        }
    }
    __syncthreads();

    const int local_dv  = warp * kDvPerWarp;
    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);
#pragma unroll 1
    for (std::int32_t token = 0; token < valid; ++token) {
        const RawQkLane key_lane = load_raw_qk_lane(key_raw[token], dqk_base);
        const float key_factor   = key_scale[token];
        float key[kQkPerLane];
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { key[c] = key_lane.value[c] * key_factor; }
        const float alpha = decay[token];
        const float beta  = __uint_as_float(gate_raw[token].y);

        float partial[kDvPerWarp];
        row_partials(state, key, partial);
        const float projection  = gdn_row_sums(partial, lane);
        const float v_r         = __bfloat162float(value_raw[token][local_dv + owned_row]);
        const float owned_delta = gdn_delta(beta, v_r, alpha, projection);
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
            }
        }

        const RawQkLane query_lane = load_raw_qk_lane(query_raw[token], dqk_base);
        const float query_factor   = query_scale[token];
        float query[kQkPerLane];
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { query[c] = query_lane.value[c] * query_factor; }
        row_partials(state, query, partial);
        const float attn_val = gdn_row_sums(partial, lane);
        if ((lane & 7) == 0) {
            p.out[static_cast<std::int64_t>(token) * D::kValueDim +
                  static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
                __float2bfloat16(attn_val * kOutputScale);
        }
    }
}

// TreeWY verify record path (arXiv:2608.20961v2): reads S_init ONCE into registers, computes the
// masked T x T Gram matrices kk[t][i] = 1[i < t] exp(G_t - G_i) (k_i . k_t) and
// kq[t][i] = 1[i <= t] exp(G_t - G_i) (k_i . q_t) in smem, solves the strictly lower-triangular
// system for delta_row[0..T-1] in registers per dv row, and emits exact o_t = (exp(G_t) S_init q_t
// + sum_{i <= t} kq[t][i] delta_row[i]) / sqrt(128). Zero state snapshots; bit-exact fold later.
template <int TP>
__device__ __forceinline__ void staged_record_tree(const StagedParams& p, int tile) {
    using D = gdn_dims::Sharded<TP>;
    constexpr int kVHeads         = D::kValueHeads;
    constexpr int kThreads        = kWarpSize * kNumWarps;
    constexpr int kPacksPerColumn = kStateDim / 8;

    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const int thread               = warp * kWarpSize + lane;
    const std::uint32_t value_head = static_cast<std::uint32_t>(tile % kVHeads);
    const std::int32_t state_tile  = tile / kVHeads;
    const std::uint32_t qk_head    = value_head / kGroup;
    const std::uint32_t tile_dv    = static_cast<std::uint32_t>(state_tile * kBlockDv);
    const std::uint32_t dv_base    = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset =
        static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;

    __shared__ __align__(16) __nv_bfloat16 key_raw[kMaxWidth][kStateDim];
    __shared__ __align__(16) __nv_bfloat16 query_raw[kMaxWidth][kStateDim];
    __shared__ __align__(16) __nv_bfloat16 value_raw[kMaxWidth][kBlockDv];
    __shared__ float key_scale[kMaxWidth];
    __shared__ float query_scale[kMaxWidth];
    __shared__ float cum_g[kMaxWidth];
    __shared__ float exp_cum_g[kMaxWidth];
    __shared__ __align__(8) uint2 gate_raw[kMaxWidth];
    __shared__ std::int8_t s_parent[kMaxWidth];
    __shared__ std::uint32_t s_mask[kMaxWidth];
    __shared__ float kk[kMaxWidth][kMaxWidth];
    __shared__ float kq[kMaxWidth][kMaxWidth];

    pdl_trigger();
    const std::int32_t src_slot = pdl_load_settled(&p.control->source_slot);
    const float* const state_read =
        p.recurrent + state_layer_offset<TP>(src_slot, p.layer, p.num_layers) + head_offset;
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile_cg(state, state_read, dv_base, dqk_base);
    if (thread < kMaxWidth) {
        s_parent[thread] = p.tree->parent[thread];
        s_mask[thread]   = p.tree->ancestor_mask[thread];
    }
    pdl_wait();

    const __nv_bfloat16* const key_base =
        pdl_coherent(p.k) + static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const query_base =
        pdl_coherent(p.q) + static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const value_base =
        pdl_coherent(p.v) + static_cast<std::int64_t>(value_head) * kStateDim;
    const float* const g_ptr    = pdl_coherent(p.g);
    const float* const beta_ptr = pdl_coherent(p.beta);
    const std::int32_t valid    = p.width;

    for (int task = thread; task < valid * kPacksPerColumn; task += kThreads) {
        const int token = task / kPacksPerColumn;
        const int pack  = task - token * kPacksPerColumn;
        cp_async<16>(&key_raw[token][pack * 8], key_base + token * p.qkv_ld + pack * 8);
        cp_async<16>(&query_raw[token][pack * 8], query_base + token * p.qkv_ld + pack * 8);
    }
    for (int task = thread; task < valid * (kBlockDv / 8); task += kThreads) {
        const int token = task / (kBlockDv / 8);
        const int pack  = task - token * (kBlockDv / 8);
        cp_async<16>(&value_raw[token][pack * 8],
                     value_base + token * p.qkv_ld + tile_dv + pack * 8);
    }
    for (int token = thread; token < valid; token += kThreads) {
        const std::int64_t offset = static_cast<std::int64_t>(token) * kVHeads + value_head;
        cp_async<4>(&gate_raw[token].x, g_ptr + offset);
        cp_async<4>(&gate_raw[token].y, beta_ptr + offset);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    for (int token = warp; token < valid; token += kNumWarps) {
        const RawQkLane key   = load_raw_qk_lane(key_raw[token], dqk_base);
        const float ks        = head_l2_scale(lane_sumsq(key.value), lane);
        const RawQkLane query = load_raw_qk_lane(query_raw[token], dqk_base);
        const float qs        = head_l2_scale(lane_sumsq(query.value), lane);
        if (lane == 0) {
            key_scale[token]   = ks;
            query_scale[token] = qs;
        }
    }

    if (thread == 0) {
        for (int t = 0; t < valid; ++t) {
            const float gt = __uint_as_float(gate_raw[t].x);
            const int par  = static_cast<int>(s_parent[t]);
            const float cg = (par >= 0) ? (cum_g[par] + gt) : gt;
            cum_g[t]       = cg;
            exp_cum_g[t]   = expf(cg);
        }
    }

    // Write verify records (same layout as linear staged_record_fast).
    if (state_tile == 0 && (value_head & 1u) == 0u) {
        for (int task = thread; task < valid * kPacksPerColumn; task += kThreads) {
            const int token = task / kPacksPerColumn;
            const int pack  = task - token * kPacksPerColumn;
            __nv_bfloat16* destination =
                p.key_record + record_column(p.layer, token) * D::kKeyDim +
                static_cast<std::int64_t>(qk_head) * kStateDim;
            store_vec(destination + pack * 8, load_vec<uint4>(&key_raw[token][pack * 8]));
        }
    }
    for (int task = thread; task < valid * (kBlockDv / 8); task += kThreads) {
        const int token = task / (kBlockDv / 8);
        const int pack  = task - token * (kBlockDv / 8);
        __nv_bfloat16* destination =
            p.value_record + record_column(p.layer, token) * D::kValueDim +
            static_cast<std::int64_t>(value_head) * kStateDim;
        store_vec(destination + tile_dv + pack * 8, load_vec<uint4>(&value_raw[token][pack * 8]));
    }
    if (state_tile == 0) {
        for (int token = thread; token < valid; token += kThreads) {
            p.gate_record[record_column(p.layer, token) * kVHeads + value_head] = gate_raw[token];
        }
    }
    __syncthreads();

    // Compute masked T x T Gram matrices kk[t][i] and kq[t][i] across the 4 warps.
    for (int t = warp; t < valid; t += kNumWarps) {
        const RawQkLane kt_lane = load_raw_qk_lane(key_raw[t], dqk_base);
        const RawQkLane qt_lane = load_raw_qk_lane(query_raw[t], dqk_base);
        const float kst         = key_scale[t];
        const float qst         = query_scale[t];
        float kt[kQkPerLane];
        float qt[kQkPerLane];
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) {
            kt[c] = kt_lane.value[c] * kst;
            qt[c] = qt_lane.value[c] * qst;
        }
        const std::uint16_t mask = s_mask[t];
        const float gt_cum       = cum_g[t];
        for (int i = 0; i <= t; ++i) {
            if (((mask >> i) & 1u) == 0u) {
                if (lane == 0) {
                    kk[t][i] = 0.0f;
                    kq[t][i] = 0.0f;
                }
                continue;
            }
            const RawQkLane ki_lane = load_raw_qk_lane(key_raw[i], dqk_base);
            const float ksi         = key_scale[i];
            float dot_kk            = 0.0f;
            float dot_kq            = 0.0f;
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                const float ki = ki_lane.value[c] * ksi;
                dot_kk         = fmaf(ki, kt[c], dot_kk);
                dot_kq         = fmaf(ki, qt[c], dot_kq);
            }
            const float sum_kk = warp_reduce_sum(dot_kk);
            const float sum_kq = warp_reduce_sum(dot_kq);
            if (lane == 0) {
                const float dec = (i == t) ? 1.0f : expf(gt_cum - cum_g[i]);
                kk[t][i]        = (i < t) ? (dec * sum_kk) : 0.0f;
                kq[t][i]        = dec * sum_kq;
            }
        }
    }
    __syncthreads();

    // Solve strictly lower-triangular TreeWY system in registers for each warp's 4 dv rows.
    const int local_dv  = warp * kDvPerWarp;
    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);
    float delta_row[kMaxWidth];
#pragma unroll 1
    for (std::int32_t t = 0; t < valid; ++t) {
        const RawQkLane kt_lane = load_raw_qk_lane(key_raw[t], dqk_base);
        const float kst         = key_scale[t];
        float kt[kQkPerLane];
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { kt[c] = kt_lane.value[c] * kst; }
        float partial[kDvPerWarp];
        row_partials(state, kt, partial);
        const float proj_init = gdn_row_sums(partial, lane);
        const float eg        = exp_cum_g[t];
        float sk              = eg * proj_init;
        const std::uint16_t mask = s_mask[t];
        for (int i = 0; i < t; ++i) {
            if ((mask >> i) & 1u) { sk = fmaf(kk[t][i], delta_row[i], sk); }
        }
        const float v_r   = __bfloat162float(value_raw[t][local_dv + owned_row]);
        const float beta  = __uint_as_float(gate_raw[t].y);
        delta_row[t]      = beta * (v_r - sk);

        const RawQkLane qt_lane = load_raw_qk_lane(query_raw[t], dqk_base);
        const float qst         = query_scale[t];
        float qt[kQkPerLane];
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { qt[c] = qt_lane.value[c] * qst; }
        row_partials(state, qt, partial);
        const float q_init = gdn_row_sums(partial, lane);
        float out_val      = eg * q_init;
        for (int i = 0; i <= t; ++i) {
            if ((mask >> i) & 1u) { out_val = fmaf(kq[t][i], delta_row[i], out_val); }
        }
        if ((lane & 7) == 0) {
            p.out[static_cast<std::int64_t>(t) * D::kValueDim +
                  static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
                __float2bfloat16(out_val * kOutputScale);
        }
    }
}
// Zero-smem, zero-barrier background fold tile: minimal SM footprint so bg_stream interferes less
// with concurrent MTP drafting.
template <int TP>
__device__ __forceinline__ void staged_fold_fast(const StagedParams& p,
                                                 const GdnStepControl& control, std::int32_t valid,
                                                 int tile) {
    using D = gdn_dims::Sharded<TP>;
    constexpr int kVHeads          = D::kValueHeads;
    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const int thread               = warp * kWarpSize + lane;
    const std::uint32_t value_head = static_cast<std::uint32_t>(tile % kVHeads);
    const std::int32_t z           = tile / kVHeads;
    const std::uint32_t qk_head    = value_head / kGroup;
    const std::int32_t layer       = z / kStateTiles;
    const std::int32_t state_tile  = z % kStateTiles;
    const std::uint32_t tile_dv    = static_cast<std::uint32_t>(state_tile * kBlockDv);
    const std::uint32_t dv_base    = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset =
        static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;

    if (valid <= 0 && control.source_slot == control.destination_slot) return;

    const float* const state_read =
        p.recurrent + state_layer_offset<TP>(control.source_slot, layer, p.num_layers) + head_offset;
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile_cg(state, state_read, dv_base, dqk_base);

    const __nv_bfloat16* const key_base =
        p.key_record + record_column(layer, 0) * D::kKeyDim +
        static_cast<std::int64_t>(qk_head) * kStateDim;
    const __nv_bfloat16* const value_base =
        p.value_record + record_column(layer, 0) * D::kValueDim +
        static_cast<std::int64_t>(value_head) * kStateDim;
    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);

#pragma unroll 1
    for (std::int32_t step_i = 0; step_i < valid; ++step_i) {
        const std::int32_t token =
            p.winning_path ? static_cast<std::int32_t>(p.winning_path[step_i]) : step_i;
        const RawQkLane key_lane =
            load_raw_qk_lane(key_base + static_cast<std::int64_t>(token) * D::kKeyDim, dqk_base);
        const float key_factor = head_l2_scale(lane_sumsq(key_lane.value), lane);
        const uint2 gate =
            p.gate_record[record_column(layer, token) * kVHeads + value_head];
        const float alpha = expf(__uint_as_float(gate.x));
        const float beta  = __uint_as_float(gate.y);
        const float v_r   = __bfloat162float(
            value_base[static_cast<std::int64_t>(token) * D::kValueDim + dv_base + owned_row]);

        float key[kQkPerLane];
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { key[c] = key_lane.value[c] * key_factor; }
        float partial[kDvPerWarp];
        row_partials(state, key, partial);
        const float projection  = gdn_row_sums(partial, lane);
        const float owned_delta = gdn_delta(beta, v_r, alpha, projection);
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
            }
        }
    }

    store_state_tile(state,
                     p.recurrent + state_layer_offset<TP>(control.destination_slot, layer, p.num_layers) +
                         head_offset,
                     dv_base, dqk_base);
    fold_conv_history<TP>(p, layer, static_cast<std::int32_t>(value_head) * kStateTiles + state_tile,
                          thread, control, valid);
}

// Decode and record launch one CTA per tile (grid kValueHeads x 1 x kStateTiles); a fold grid
// (kValueHeads x 1 x kLayers * kStateTiles, or any smaller one, e.g. for a background launch
// that leaves SMs to concurrent work) sweeps the tiles in turn. Every tile's arithmetic is
// independent of the grid.
template <StagedMode Mode, int TP>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 4)
    gdn_staged_kernel(const __grid_constant__ StagedParams p) {
    using D = gdn_dims::Sharded<TP>;
    if constexpr (Mode == StagedMode::Decode) {
        const int tile = static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
        staged_decode_fast<TP>(p, tile);
        return;
    }
    if constexpr (Mode == StagedMode::BatchedDecode) {
        const int tile = static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
        staged_batched_decode_fast<TP>(p, tile, static_cast<int>(blockIdx.y));
        return;
    }
    if constexpr (Mode == StagedMode::Record) {
        const int tile = static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
        staged_record_fast<TP>(p, tile);
        return;
    }
    if constexpr (Mode == StagedMode::RecordTree) {
        const int tile = static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
        staged_record_tree<TP>(p, tile);
        return;
    }
    const int kTiles = D::kValueHeads * (p.fold_layers > 0 ? p.fold_layers : p.num_layers) * kStateTiles;
    pdl_trigger();
    pdl_wait();
    const GdnStepControl control = *p.control;
    const std::int32_t valid     = min(max(control.commit, 0), p.width);
    const int ctas               = static_cast<int>(gridDim.x * gridDim.z);
    for (int tile = static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x); tile < kTiles;
         tile += ctas) {
        staged_fold_fast<TP>(p, control, valid, tile);
    }
}

} // namespace qwengine::kernels::gdn
