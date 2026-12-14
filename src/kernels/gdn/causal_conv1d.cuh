// Modified for qwengine from cinference:src/ops/kernel/causal_conv1d.cuh @ 383e5db. See NOTICE.
//
// Depthwise causal width-4 convolution with fused SiLU over the 8192/TP GDN conv channels.
// qwengine layouts: input x = qkvz columns 0..(8192/TP-1) (row stride 12288/TP), F32 weight
// [8192/TP][4] channel-major (tap 3 multiplies x[t]), BF16 history [3][8192/TP] oldest first,
// output BF16 [T][8192/TP]. Every form evaluates conv4_silu, so decode, record and prefill outputs
// agree bit for bit for equal inputs. SiLU is x / (1 + exp(-x)) in FP32.

#pragma once

#include "kernels/common/math.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/gdn/gdn.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace qwengine::kernels::gdn {

inline constexpr int kConvChannelTile = 32;

__device__ __forceinline__ float conv4_silu(float4 w, __nv_bfloat16 x0, __nv_bfloat16 x1,
                                            __nv_bfloat16 x2, __nv_bfloat16 x3) {
    float acc = w.x * __bfloat162float(x0);
    acc       = fmaf(w.y, __bfloat162float(x1), acc);
    acc       = fmaf(w.z, __bfloat162float(x2), acc);
    acc       = fmaf(w.w, __bfloat162float(x3), acc);
    return silu(acc);
}

__device__ __forceinline__ float4 conv_weight(const float* weight, std::int64_t c) {
    return load_vec<float4>(weight + c * 4);
}

template <int TP>
__device__ __forceinline__ std::int64_t conv_history_offset(std::int32_t slot, std::int32_t layer,
                                                            std::int32_t num_layers) {
    using D = gdn_dims::Sharded<TP>;
    return (static_cast<std::int64_t>(slot) * num_layers + layer) *
           static_cast<std::int64_t>(D::kConvLayerElems);
}

__device__ __forceinline__ __nv_bfloat16 ld_bf16_cg(const __nv_bfloat16* p) {
    unsigned short v;
    asm volatile("ld.global.cg.u16 %0, [%1];\n" : "=h"(v) : "l"(p));
    return __ushort_as_bfloat16(v);
}

// T = 1 decode, in place on the selected slot's history. Programmatic dependent (pdl.cuh): weights
// and conv history (untouched by gdn.qkvz) load before pdl_wait(); qkvz loads after it.
template <int TP>
__global__ void conv_decode_kernel(const __nv_bfloat16* __restrict__ x,
                                   const float* __restrict__ weight,
                                   __nv_bfloat16* __restrict__ conv_states, std::int32_t layer,
                                   std::int32_t num_layers,
                                   const GdnStepControl* __restrict__ control,
                                   __nv_bfloat16* __restrict__ out) {
    using D = gdn_dims::Sharded<TP>;
    constexpr std::int64_t kConvC = D::kConvChannels;
    pdl_trigger();
    const std::int64_t c = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (c >= kConvC) { return; }
    const float4 w = conv_weight(weight, c);
    __nv_bfloat16* history =
        conv_states +
        conv_history_offset<TP>(pdl_load_settled(&control->source_slot), layer, num_layers);
    const __nv_bfloat16 s0  = ld_bf16_cg(history + c);
    const __nv_bfloat16 s1  = ld_bf16_cg(history + kConvC + c);
    const __nv_bfloat16 s2  = ld_bf16_cg(history + 2 * kConvC + c);
    pdl_wait();
    const __nv_bfloat16 x0  = pdl_coherent(x)[c];
    out[c]                  = __float2bfloat16_rn(conv4_silu(w, s0, s1, s2, x0));
    history[c]              = s1;
    history[kConvC + c]     = s2;
    history[2 * kConvC + c] = x0;
}

// Batched decode (B independent slots, 1 token per slot): grid = (kConvChannels/64, B).
template <int TP>
__global__ void conv_decode_batched_kernel(const __nv_bfloat16* __restrict__ x,
                                           const float* __restrict__ weight,
                                           __nv_bfloat16* __restrict__ conv_states,
                                           std::int32_t layer, std::int32_t num_layers,
                                           const std::int32_t* __restrict__ slot_ids,
                                           __nv_bfloat16* __restrict__ out) {
    using D = gdn_dims::Sharded<TP>;
    constexpr std::int64_t kConvC = D::kConvChannels;
    constexpr std::int64_t kXLd   = D::kQkvzLd;
    pdl_trigger();
    const std::int64_t c = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (c >= kConvC) { return; }
    const int token        = static_cast<int>(blockIdx.y);
    const float4 w         = conv_weight(weight, c);
    const std::int32_t sl  = pdl_load_settled(&slot_ids[token]);
    __nv_bfloat16* history = conv_states + conv_history_offset<TP>(sl, layer, num_layers);
    const __nv_bfloat16 s0 = ld_bf16_cg(history + c);
    const __nv_bfloat16 s1 = ld_bf16_cg(history + kConvC + c);
    const __nv_bfloat16 s2 = ld_bf16_cg(history + 2 * kConvC + c);
    pdl_wait();
    const __nv_bfloat16 x0 = pdl_coherent(x)[static_cast<std::int64_t>(token) * kXLd + c];
    out[static_cast<std::int64_t>(token) * kConvC + c] =
        __float2bfloat16_rn(conv4_silu(w, s0, s1, s2, x0));
    history[c]              = s1;
    history[kConvC + c]     = s2;
    history[2 * kConvC + c] = x0;
}

// T <= 16 verify columns from the selected slot's history; no state write. Zero-smem, zero-barrier
// 1-thread-per-channel form: loads conv weight and 3 history taps once before pdl_wait(), then
// streams T tokens through registers (4x less weight traffic, 2.5x fewer x loads vs 2D CTA).
template <int TP, int ExactT = 0>
__global__ void conv_record_kernel(const __nv_bfloat16* __restrict__ x,
                                   const float* __restrict__ weight,
                                   const __nv_bfloat16* __restrict__ conv_states,
                                   std::int32_t layer, std::int32_t num_layers,
                                   const GdnStepControl* __restrict__ control,
                                   __nv_bfloat16* __restrict__ conv_record,
                                   __nv_bfloat16* __restrict__ out, std::int32_t tokens) {
    using D = gdn_dims::Sharded<TP>;
    constexpr std::int64_t kConvC = D::kConvChannels;
    constexpr std::int64_t kXLd   = D::kQkvzLd;
    pdl_trigger();
    const std::int64_t c = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (c >= kConvC) { return; }
    const float4 w = conv_weight(weight, c);
    const __nv_bfloat16* init =
        conv_states +
        conv_history_offset<TP>(pdl_load_settled(&control->source_slot), layer, num_layers);
    __nv_bfloat16 s0 = ld_bf16_cg(init + c);
    __nv_bfloat16 s1 = ld_bf16_cg(init + kConvC + c);
    __nv_bfloat16 s2 = ld_bf16_cg(init + 2 * kConvC + c);
    pdl_wait();
    const __nv_bfloat16* xs = pdl_coherent(x);
    __nv_bfloat16* rec_base =
        conv_record + static_cast<std::int64_t>(layer) * D::kMaxRecordWidth * kConvC + c;
    if constexpr (ExactT > 0) {
        __nv_bfloat16 xv[ExactT];
#pragma unroll
        for (int t = 0; t < ExactT; ++t) { xv[t] = xs[static_cast<std::int64_t>(t) * kXLd + c]; }
#pragma unroll
        for (int t = 0; t < ExactT; ++t) {
            const __nv_bfloat16 x3 = xv[t];
            out[static_cast<std::int64_t>(t) * kConvC + c] =
                __float2bfloat16_rn(conv4_silu(w, s0, s1, s2, x3));
            rec_base[static_cast<std::int64_t>(t) * kConvC] = x3;
            s0                                              = s1;
            s1                                              = s2;
            s2                                              = x3;
        }
    } else {
        for (std::int32_t t = 0; t < tokens; ++t) {
            const __nv_bfloat16 x3 = xs[static_cast<std::int64_t>(t) * kXLd + c];
            out[static_cast<std::int64_t>(t) * kConvC + c] =
                __float2bfloat16_rn(conv4_silu(w, s0, s1, s2, x3));
            rec_base[static_cast<std::int64_t>(t) * kConvC] = x3;
            s0                                              = s1;
            s1                                              = s2;
            s2                                              = x3;
        }
    }
}

// T <= 16 tree-verify columns from the selected slot's history; no state write.
// Each node t reads its 3 ancestor taps via tree->parent[t], falling back to (s2, s1, s0).
template <int TP>
__global__ void conv_record_tree_kernel(const __nv_bfloat16* __restrict__ x,
                                        const float* __restrict__ weight,
                                        const __nv_bfloat16* __restrict__ conv_states,
                                        std::int32_t layer, std::int32_t num_layers,
                                        const GdnStepControl* __restrict__ control,
                                        const TreeSpecDev* __restrict__ tree,
                                        __nv_bfloat16* __restrict__ conv_record,
                                        __nv_bfloat16* __restrict__ out, std::int32_t tokens) {
    using D = gdn_dims::Sharded<TP>;
    constexpr std::int64_t kConvC = D::kConvChannels;
    constexpr std::int64_t kXLd   = D::kQkvzLd;
    pdl_trigger();
    const std::int64_t c = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (c >= kConvC) { return; }
    const float4 w = conv_weight(weight, c);
    const __nv_bfloat16* init =
        conv_states +
        conv_history_offset<TP>(pdl_load_settled(&control->source_slot), layer, num_layers);
    const __nv_bfloat16 s0 = ld_bf16_cg(init + c);
    const __nv_bfloat16 s1 = ld_bf16_cg(init + kConvC + c);
    const __nv_bfloat16 s2 = ld_bf16_cg(init + 2 * kConvC + c);
    std::int8_t par[gdn_dims::kMaxRecordWidth];
#pragma unroll
    for (int t = 0; t < gdn_dims::kMaxRecordWidth; ++t) {
        par[t] = (t < tokens) ? tree->parent[t] : static_cast<std::int8_t>(-1);
    }
    pdl_wait();
    const __nv_bfloat16* xs = pdl_coherent(x);
    __nv_bfloat16* rec_base =
        conv_record + static_cast<std::int64_t>(layer) * D::kMaxRecordWidth * kConvC + c;
    __nv_bfloat16 xv[gdn_dims::kMaxRecordWidth];
    for (std::int32_t t = 0; t < tokens; ++t) {
        xv[t]                                           = xs[static_cast<std::int64_t>(t) * kXLd + c];
        rec_base[static_cast<std::int64_t>(t) * kConvC] = xv[t];
    }
    for (std::int32_t t = 0; t < tokens; ++t) {
        const int p1 = static_cast<int>(par[t]);
        const int p2 = (p1 >= 0) ? static_cast<int>(par[p1]) : -1;
        const int p3 = (p2 >= 0) ? static_cast<int>(par[p2]) : -1;
        const __nv_bfloat16 x3 = xv[t];
        const __nv_bfloat16 x2 = (p1 >= 0) ? xv[p1] : s2;
        const __nv_bfloat16 x1 = (p2 >= 0) ? xv[p2] : ((p1 >= 0) ? s2 : s1);
        const __nv_bfloat16 x0 = (p3 >= 0) ? xv[p3] : ((p2 >= 0) ? s2 : ((p1 >= 0) ? s1 : s0));
        out[static_cast<std::int64_t>(t) * kConvC + c] =
            __float2bfloat16_rn(conv4_silu(w, x0, x1, x2, x3));
    }
}
// Prefill (T >= 32): 2D-tiled vectorized depthwise conv1d (BT=32 tokens x 4 channels/thread).
// Keeps all 4 conv weight vectors and the 3-tap history shift register in registers across the
// 32-token tile (~10-12x less global traffic than 1-CTA-per-token) while evaluating conv4_silu
// identically in FP32 so decode, record, and prefill remain bit-for-bit equal.
template <int TP>
__global__ void conv_prefill_tiled_kernel(const __nv_bfloat16* __restrict__ x,
                                          const float* __restrict__ weight,
                                          const __nv_bfloat16* __restrict__ state_in,
                                          __nv_bfloat16* __restrict__ out, std::int32_t T) {
    using D = gdn_dims::Sharded<TP>;
    constexpr std::int64_t kConvC = D::kConvChannels;
    constexpr std::int64_t kXLd   = D::kQkvzLd;
    constexpr std::int32_t kBT    = 32;

    const std::int64_t c0 =
        (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (c0 + 3 >= kConvC) { return; }

    const std::int32_t t0   = static_cast<std::int32_t>(blockIdx.y) * kBT;
    const std::int32_t t_end = min(t0 + kBT, T);
    if (t0 >= t_end) { return; }

    const float4 w0 = conv_weight(weight, c0 + 0);
    const float4 w1 = conv_weight(weight, c0 + 1);
    const float4 w2 = conv_weight(weight, c0 + 2);
    const float4 w3 = conv_weight(weight, c0 + 3);

    auto load_pair4 = [&](std::int32_t pos, __nv_bfloat162& lo, __nv_bfloat162& hi) {
        if (pos < 0) {
            const __nv_bfloat16* p = state_in + static_cast<std::int64_t>(pos + 3) * kConvC + c0;
            lo = load_vec<__nv_bfloat162>(p);
            hi = load_vec<__nv_bfloat162>(p + 2);
        } else {
            const __nv_bfloat16* p = x + static_cast<std::int64_t>(pos) * kXLd + c0;
            lo = load_vec<__nv_bfloat162>(p);
            hi = load_vec<__nv_bfloat162>(p + 2);
        }
    };

    __nv_bfloat162 s0_lo, s0_hi, s1_lo, s1_hi, s2_lo, s2_hi;
    load_pair4(t0 - 3, s0_lo, s0_hi);
    load_pair4(t0 - 2, s1_lo, s1_hi);
    load_pair4(t0 - 1, s2_lo, s2_hi);

    for (std::int32_t t = t0; t < t_end; ++t) {
        const __nv_bfloat16* xp = x + static_cast<std::int64_t>(t) * kXLd + c0;
        const __nv_bfloat162 x3_lo = load_vec<__nv_bfloat162>(xp);
        const __nv_bfloat162 x3_hi = load_vec<__nv_bfloat162>(xp + 2);

        const float y0 = conv4_silu(w0, __low2bfloat16(s0_lo), __low2bfloat16(s1_lo),
                                    __low2bfloat16(s2_lo), __low2bfloat16(x3_lo));
        const float y1 = conv4_silu(w1, __high2bfloat16(s0_lo), __high2bfloat16(s1_lo),
                                    __high2bfloat16(s2_lo), __high2bfloat16(x3_lo));
        const float y2 = conv4_silu(w2, __low2bfloat16(s0_hi), __low2bfloat16(s1_hi),
                                    __low2bfloat16(s2_hi), __low2bfloat16(x3_hi));
        const float y3 = conv4_silu(w3, __high2bfloat16(s0_hi), __high2bfloat16(s1_hi),
                                    __high2bfloat16(s2_hi), __high2bfloat16(x3_hi));

        __nv_bfloat16* op = out + static_cast<std::int64_t>(t) * kConvC + c0;
        store_vec(op, __floats2bfloat162_rn(y0, y1));
        store_vec(op + 2, __floats2bfloat162_rn(y2, y3));

        s0_lo = s1_lo;
        s0_hi = s1_hi;
        s1_lo = s2_lo;
        s1_hi = s2_hi;
        s2_lo = x3_lo;
        s2_hi = x3_hi;
    }
}

// Prefill (short T < 32): one thread per (token, channel pair).
template <int TP>
__global__ void conv_prefill_kernel(const __nv_bfloat16* __restrict__ x,
                                    const float* __restrict__ weight,
                                    const __nv_bfloat16* __restrict__ state_in,
                                    __nv_bfloat16* __restrict__ out, std::int32_t T) {
    using D = gdn_dims::Sharded<TP>;
    constexpr std::int64_t kConvC = D::kConvChannels;
    constexpr std::int64_t kXLd   = D::kQkvzLd;
    constexpr std::int64_t kPairs = kConvC / 2;
    const std::int64_t pair_blocks = div_up(kPairs, static_cast<std::int64_t>(blockDim.x));
    const std::int64_t block       = blockIdx.x;
    const std::int32_t t           = static_cast<std::int32_t>(block / pair_blocks);
    const std::int64_t p =
        (block - static_cast<std::int64_t>(t) * pair_blocks) * blockDim.x + threadIdx.x;
    if (t >= T || p >= kPairs) { return; }

    const auto tap = [&](std::int32_t pos) {
        return pos < 0 ? load_vec<__nv_bfloat162>(state_in + (pos + 3) * kConvC + 2 * p)
                       : load_vec<__nv_bfloat162>(x + static_cast<std::int64_t>(pos) * kXLd + 2 * p);
    };
    const __nv_bfloat162 x0 = tap(t - 3);
    const __nv_bfloat162 x1 = tap(t - 2);
    const __nv_bfloat162 x2 = tap(t - 1);
    const __nv_bfloat162 x3 = tap(t);
    const float lo = conv4_silu(conv_weight(weight, 2 * p), __low2bfloat16(x0), __low2bfloat16(x1),
                                __low2bfloat16(x2), __low2bfloat16(x3));
    const float hi =
        conv4_silu(conv_weight(weight, 2 * p + 1), __high2bfloat16(x0), __high2bfloat16(x1),
                   __high2bfloat16(x2), __high2bfloat16(x3));
    store_vec(out + static_cast<std::int64_t>(t) * kConvC + 2 * p, __floats2bfloat162_rn(lo, hi));
}

// Trailing history after T prefill tokens. Runs after conv_prefill_kernel (stream order), and the
// initial values are loaded before any store, so state_out may alias state_in.
template <int TP>
__global__ void conv_prefill_state_kernel(const __nv_bfloat16* x, const __nv_bfloat16* state_in,
                                          __nv_bfloat16* state_out, std::int32_t T) {
    using D = gdn_dims::Sharded<TP>;
    constexpr std::int64_t kConvC = D::kConvChannels;
    constexpr std::int64_t kXLd   = D::kQkvzLd;
    const std::int64_t c = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (c >= kConvC) { return; }
    const __nv_bfloat16 old[3] = {state_in[c], state_in[kConvC + c], state_in[2 * kConvC + c]};
    for (std::int32_t s = 0; s < 3; ++s) {
        const std::int32_t pos = T - 3 + s;
        state_out[s * kConvC + c] =
            pos < 0 ? old[pos + 3] : x[static_cast<std::int64_t>(pos) * kXLd + c];
    }
}

} // namespace qwengine::kernels::gdn
