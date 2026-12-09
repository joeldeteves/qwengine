// Modified for qwengine from cinference:src/ops/qk_rmsnorm_rope/qk_rmsnorm_rope.cu @ 383e5db. See NOTICE.
// qwengine: 16/TP query and 2/TP key heads read in place from the fused qkv projection (query
// interleaved with the output gate per head), FP32 effective multipliers, HF float32 RoPE table.
#include "kernels/qsa/qsa.h"

#include "core/device.h"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/qsa/qsa_common.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kHeadPairs   = qsa::kHeadDim / 2;
constexpr int kRotaryPairs = 16;  // lanes 0..15 hold dims 0..31, lanes 16..31 dims 32..63
constexpr int kRowsPerCta  = 4;

template <int TP>
__global__ __launch_bounds__(kRowsPerCta * 32) void qsa_qk_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ q_weight,
    const float* __restrict__ k_weight, const std::int32_t* __restrict__ positions,
    __nv_bfloat162* __restrict__ q_out, __nv_bfloat162* __restrict__ k_out, std::int32_t tokens,
    QsaRopeView rope) {
    using G                     = qsa::KvGeometry<TP>;
    constexpr int kRowsPerToken = G::Heads + G::KVHeads;
    pdl_trigger();
    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int row =
        static_cast<int>(blockIdx.x) * kRowsPerCta + static_cast<int>(threadIdx.x) / kWarpSize;
    const int token = row / kRowsPerToken;
    const int head  = row - token * kRowsPerToken;
    if (token >= tokens) return;
    const bool query = head < G::Heads;
    const std::int64_t in_offset =
        static_cast<std::int64_t>(token) * G::QkvLd +
        (query ? head * 2 * qsa::kHeadDim : G::KeyCol + (head - G::Heads) * qsa::kHeadDim);
    const auto* weight = reinterpret_cast<const float2*>(query ? q_weight : k_weight);

    float2 values[4];
    float2 weights[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) weights[step] = weight[lane + step * kWarpSize];
    pdl_wait();
    const auto* x = reinterpret_cast<const __nv_bfloat162*>(pdl_coherent(qkv) + in_offset);
    float sum     = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int pair = lane + step * kWarpSize;
        values[step]   = __bfloat1622float2(x[pair]);
        sum = __fadd_rn(sum, __fmaf_rn(values[step].x, values[step].x,
                                       __fmul_rn(values[step].y, values[step].y)));
    }
    sum             = warp_sum(sum);
    const float inv = rsqrtf(sum / static_cast<float>(qsa::kHeadDim) + qsa::kEps);

    __nv_bfloat162 out[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        out[step] = __floats2bfloat162_rn(values[step].x * inv * weights[step].x,
                                          values[step].y * inv * weights[step].y);
    }

    const int frequency = 2 * (lane & (kRotaryPairs - 1));
    float s0, c0, s1, c1;
    if (rope.mrope_positions != nullptr) {
        const int3 pos3d = rope.mrope_positions[token];
        qsa_mrope_sincos(pos3d, frequency, &s0, &c0);
        qsa_mrope_sincos(pos3d, frequency + 1, &s1, &c1);
    } else {
        const std::int32_t delta = rope.rope_deltas ? rope.rope_deltas[token]
                                 : (rope.rope_delta ? *rope.rope_delta : 0);
        const std::int32_t base_p =
            (rope.tree != nullptr && rope.tree->active)
                ? (positions[0] + rope.tree->base_pos_offset +
                   static_cast<std::int32_t>(rope.tree->depth[token]))
                : positions[token];
        const std::int32_t rpos  = base_p + delta;
        qsa_rope_sincos(rpos, frequency, &s0, &c0);
        qsa_rope_sincos(rpos, frequency + 1, &s1, &c1);
    }
    const float2 own     = __bfloat1622float2(out[0]);
    const float2 partner = make_float2(__shfl_xor_sync(kFullWarpMask, own.x, kRotaryPairs),
                                       __shfl_xor_sync(kFullWarpMask, own.y, kRotaryPairs));
    const bool first_half = lane < kRotaryPairs;
    const float2 rotated_x =
        rope_rotate_pair(first_half ? own.x : partner.x, first_half ? partner.x : own.x, c0, s0);
    const float2 rotated_y =
        rope_rotate_pair(first_half ? own.y : partner.y, first_half ? partner.y : own.y, c1, s1);
    out[0] = first_half ? __floats2bfloat162_rn(rotated_x.x, rotated_y.x)
                        : __floats2bfloat162_rn(rotated_x.y, rotated_y.y);

    __nv_bfloat162* destination =
        query ? q_out + (static_cast<std::int64_t>(token) * G::Heads + head) * kHeadPairs
              : k_out + (static_cast<std::int64_t>(token) * G::KVHeads + head - G::Heads) *
                            kHeadPairs;
#pragma unroll
    for (int step = 0; step < 4; ++step) destination[lane + step * kWarpSize] = out[step];
}

template <int TP>
void launch_qk_norm_rope(const __nv_bfloat16* qkv, const float* q_norm, const float* k_norm,
                         const int32_t* positions, int32_t tokens, __nv_bfloat16* q_out,
                         __nv_bfloat16* k_out, cudaStream_t stream, QsaRopeView rope) {
    using G         = qsa::KvGeometry<TP>;
    const int rows  = tokens * (G::Heads + G::KVHeads);
    CUDA_CHECK(pdl_launch(qsa_qk_norm_rope_kernel<TP>, dim3((rows + kRowsPerCta - 1) / kRowsPerCta),
                          dim3(kRowsPerCta * 32), 0, stream, qkv, q_norm, k_norm, positions,
                          reinterpret_cast<__nv_bfloat162*>(q_out),
                          reinterpret_cast<__nv_bfloat162*>(k_out), tokens, rope));
}

}  // namespace

void qsa_qk_norm_rope(const __nv_bfloat16* qkv, const float* q_norm, const float* k_norm,
                      const int32_t* positions, int32_t tokens, __nv_bfloat16* q_out,
                      __nv_bfloat16* k_out, cudaStream_t stream, int32_t tp, QsaRopeView rope) {
    if (tp != 1 && tp != 2) throw std::invalid_argument("qsa_qk_norm_rope: tp must be 1 or 2");
    if (tokens <= 0) return;
    if (tp == 1) {
        launch_qk_norm_rope<1>(qkv, q_norm, k_norm, positions, tokens, q_out, k_out, stream, rope);
    } else {
        launch_qk_norm_rope<2>(qkv, q_norm, k_norm, positions, tokens, q_out, k_out, stream, rope);
    }
}

}  // namespace qwengine::kernels
