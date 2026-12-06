#pragma once

// Zero-smem K-permuted register BF16 Tensor Core FP8 linear kernel for Ampere (sm_80/86).
//
// Exploits dot-product invariance under matched K-permutations of A (FP8 weights widened to BF16)
// and B (BF16 activations): each 4-lane group loads contiguous 16-byte weight chunks and 32-byte
// activation chunks directly into registers, feeding 4 mma.sync.aligned.m16n8k16.row.col BF16
// Tensor Core instructions per step with zero K-loop shared memory, zero cp.async, zero ldmatrix,
// and zero K-loop __syncthreads().
//
// Eliminates the sm_86 SIMT C4->C8 register-pressure cliff and beats smem-staged K-split MMA on
// sm_86 across decode/speculative widths T = 2..16.

#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/linear/fp8/fp8_a16_codec.cuh"
#include "kernels/linear/fp8/fp8_config.h"
#include "kernels/linear/linear_output.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace qwengine::kernels::detail {

template <Fp8CodeCache CodeCache>
__device__ __forceinline__ uint4 fp8_reg_mma_load_codes(const std::uint8_t* ptr) {
    if constexpr (CodeCache == Fp8CodeCache::Default) {
        return load_vec<uint4>(ptr);
    } else {
        uint4 v;
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(ptr));
        return v;
    }
}

template <class Geometry, int TileTokens, int Warps, int MinBlocksPerSm, Fp8CodeCache CodeCache,
          class Output, bool PairRows>
__global__ void __launch_bounds__(Warps * 32, MinBlocksPerSm)
fp8_a16_reg_mma_kernel(const __nv_bfloat16* __restrict__ x,
                       const std::uint8_t* __restrict__ weight_codes,
                       const __nv_bfloat16* __restrict__ row_scales, Output output, int tokens) {
    static_assert(TileTokens == 8 || TileTokens == 16);
    static_assert(Warps == 4 || Warps == 8);
    constexpr int kHidden        = Geometry::kInputRows;
    constexpr int kOutputRows    = Geometry::kOutputRows;
    constexpr int kHalfRows      = kOutputRows / 2;
    constexpr int kThreads       = Warps * 32;
    constexpr int kTokenChunks   = TileTokens / 8;
    constexpr int kKPerWarpStep  = 64;
    constexpr int kKStep         = Warps * kKPerWarpStep;
    // Stride 20 eliminates bank conflicts on all 4 register->smem writes (2 * 20 = 40 = 8 mod 32).
    constexpr int kSmemRowStride = 20;
    static_assert((kOutputRows % 16) == 0);
    static_assert((kHidden % kKStep) == 0);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int l    = lane & 3;   // 0..3

    const int row0  = static_cast<int>(blockIdx.x) * 16;
    const int srow0 = static_cast<int>(blockIdx.x) * 8;

    const std::uint8_t* w_lo;
    const std::uint8_t* w_hi;
    if constexpr (PairRows) {
        w_lo = weight_codes + static_cast<std::int64_t>(srow0 + g) * kHidden;
        w_hi = weight_codes + static_cast<std::int64_t>(kHalfRows + srow0 + g) * kHidden;
    } else {
        w_lo = weight_codes + static_cast<std::int64_t>(row0 + g) * kHidden;
        w_hi = weight_codes + static_cast<std::int64_t>(row0 + g + 8) * kHidden;
    }

    pdl_trigger();
    pdl_wait();

    const __nv_bfloat16* const xs = pdl_coherent(x);
    const __nv_bfloat16* x_tok[kTokenChunks];
#pragma unroll
    for (int c = 0; c < kTokenChunks; ++c) {
        const int tok = c * 8 + g;
        x_tok[c]      = (tok < tokens) ? (xs + static_cast<std::int64_t>(tok) * kHidden) : nullptr;
    }

    float d0[kTokenChunks], d1[kTokenChunks], d2[kTokenChunks], d3[kTokenChunks];
#pragma unroll
    for (int c = 0; c < kTokenChunks; ++c) {
        d0[c] = 0.f;
        d1[c] = 0.f;
        d2[c] = 0.f;
        d3[c] = 0.f;
    }

    const int k_start = warp * kKPerWarpStep + l * 16;
#pragma unroll 2
    for (int k = k_start; k < kHidden; k += kKStep) {
        const uint4 wl = fp8_reg_mma_load_codes<CodeCache>(w_lo + k);
        const uint4 wh = fp8_reg_mma_load_codes<CodeCache>(w_hi + k);

        std::uint32_t bx[kTokenChunks][8];
#pragma unroll
        for (int c = 0; c < kTokenChunks; ++c) {
            const uint4 x0 = x_tok[c] ? load_vec<uint4>(x_tok[c] + k) : make_uint4(0, 0, 0, 0);
            const uint4 x1 = x_tok[c] ? load_vec<uint4>(x_tok[c] + k + 8) : make_uint4(0, 0, 0, 0);
            bx[c][0] = x0.x;
            bx[c][1] = x0.y;
            bx[c][2] = x0.z;
            bx[c][3] = x0.w;
            bx[c][4] = x1.x;
            bx[c][5] = x1.y;
            bx[c][6] = x1.z;
            bx[c][7] = x1.w;
        }

        const std::uint32_t wl_arr[4] = {wl.x, wl.y, wl.z, wl.w};
        const std::uint32_t wh_arr[4] = {wh.x, wh.y, wh.z, wh.w};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const unsigned a0 = fp8_e4m3x2_to_bf16x2_bits(wl_arr[s] & 0xffffu);
            const unsigned a1 = fp8_e4m3x2_to_bf16x2_bits(wh_arr[s] & 0xffffu);
            const unsigned a2 = fp8_e4m3x2_to_bf16x2_bits(wl_arr[s] >> 16);
            const unsigned a3 = fp8_e4m3x2_to_bf16x2_bits(wh_arr[s] >> 16);
#pragma unroll
            for (int c = 0; c < kTokenChunks; ++c) {
                mma_bf16(d0[c], d1[c], d2[c], d3[c], a0, a1, a2, a3, bx[c][2 * s],
                         bx[c][2 * s + 1]);
            }
        }
    }

    __shared__ float s_out[Warps][TileTokens][kSmemRowStride];
#pragma unroll
    for (int c = 0; c < kTokenChunks; ++c) {
        const int t0                = c * 8 + 2 * l;
        s_out[warp][t0][g]          = d0[c];
        s_out[warp][t0 + 1][g]      = d1[c];
        s_out[warp][t0][g + 8]      = d2[c];
        s_out[warp][t0 + 1][g + 8]  = d3[c];
    }
    __syncthreads();

    if constexpr (PairRows) {
        const int n_out = 8 * tokens;
        for (int i = tid; i < n_out; i += kThreads) {
            const int rr = i & 7;
            const int tt = i >> 3;
            float gate = 0.f;
            float up   = 0.f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                gate += s_out[w][tt][rr];
                up   += s_out[w][tt][rr + 8];
            }
            const float sg = __bfloat162float(row_scales[srow0 + rr]);
            const float su = __bfloat162float(row_scales[kHalfRows + srow0 + rr]);
            output.store_pair(srow0 + rr, tt, gate * sg, up * su);
        }
    } else if constexpr (output_row_group<Output>() == 4) {
        const int n_out = 4 * tokens;
        for (int i = tid; i < n_out; i += kThreads) {
            const int gg    = i & 3;
            const int tt    = i >> 2;
            const int rbase = gg * 4;
            float v[4]      = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] += s_out[w][tt][rbase + j];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] *= __bfloat162float(row_scales[row0 + rbase + j]);
            }
            output.store_group4(row0 + rbase, tt, make_float4(v[0], v[1], v[2], v[3]));
        }
    } else {
        const int n_out = 16 * tokens;
        for (int i = tid; i < n_out; i += kThreads) {
            const int rr = i & 15;
            const int tt = i >> 4;
            float sum    = 0.f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) sum += s_out[w][tt][rr];
            const float s = __bfloat162float(row_scales[row0 + rr]);
            output.store(row0 + rr, tt, sum * s);
        }
    }
}

} // namespace qwengine::kernels::detail
