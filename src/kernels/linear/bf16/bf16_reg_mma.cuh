#pragma once

// Zero-smem K-permuted register BF16 Tensor Core linear kernel for Ampere (sm_80/86).
//
// Exploits dot-product invariance under matched K-permutations of A (BF16 weights) and B (BF16
// activations): each 4-lane group loads contiguous 16-byte (8 BF16) weight and activation packs
// directly into registers and issues two mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
// instructions per K-step (32 K elements/warp/step) with zero K-loop shared memory, zero
// BF16->FP32 conversion instructions, and zero K-loop __syncthreads().

#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/linear/linear_output.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace qwengine::kernels::detail {

__device__ __forceinline__ uint4 load_bf16_weight_cs(const __nv_bfloat16* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

template <int TileTokens, int Warps, class Output, bool PairRows,
          int MinBlocksPerSm = (Warps == 4 && TileTokens == 8 ? 4 : 2)>
__global__ void __launch_bounds__(Warps * 32, MinBlocksPerSm)
bf16_reg_mma_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                    std::int32_t n, std::int32_t k, std::int32_t tokens, Output output) {
    static_assert(TileTokens == 8 || TileTokens == 16);
    static_assert(Warps == 4 || Warps == 8);
    constexpr int kThreads       = Warps * 32;
    constexpr int kTokenChunks   = TileTokens / 8;
    constexpr int kKPerWarpStep  = 32;
    constexpr int kKStep         = Warps * kKPerWarpStep;
    constexpr int kSmemRowStride = 20;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int l    = lane & 3;   // 0..3

    const int row0  = static_cast<int>(blockIdx.x) * 16;
    const int srow0 = static_cast<int>(blockIdx.x) * 8;
    const int half  = n / 2;

    int row_lo;
    int row_hi;
    if constexpr (PairRows) {
        row_lo = srow0 + g;
        row_hi = half + srow0 + g;
    } else {
        row_lo = row0 + g;
        row_hi = row0 + g + 8;
    }
    const bool valid_lo = PairRows || (row_lo < n);
    const bool valid_hi = PairRows || (row_hi < n);
    const __nv_bfloat16* const w_lo =
        valid_lo ? (weight + static_cast<std::int64_t>(row_lo) * k) : nullptr;
    const __nv_bfloat16* const w_hi =
        valid_hi ? (weight + static_cast<std::int64_t>(row_hi) * k) : nullptr;

    pdl_trigger();
    pdl_wait();

    const __nv_bfloat16* const xs = pdl_coherent(x);
    const __nv_bfloat16* x_tok[kTokenChunks];
#pragma unroll
    for (int c = 0; c < kTokenChunks; ++c) {
        const int tok = c * 8 + g;
        x_tok[c]      = (tok < tokens) ? (xs + static_cast<std::int64_t>(tok) * k) : nullptr;
    }

    float d0[kTokenChunks], d1[kTokenChunks], d2[kTokenChunks], d3[kTokenChunks];
#pragma unroll
    for (int c = 0; c < kTokenChunks; ++c) {
        d0[c] = 0.f;
        d1[c] = 0.f;
        d2[c] = 0.f;
        d3[c] = 0.f;
    }

    const int k_start = warp * kKPerWarpStep + l * 8;
#pragma unroll 2
    for (int kk = k_start; kk < k; kk += kKStep) {
        const uint4 wl = valid_lo ? load_bf16_weight_cs(w_lo + kk) : make_uint4(0, 0, 0, 0);
        const uint4 wh = valid_hi ? load_bf16_weight_cs(w_hi + kk) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int c = 0; c < kTokenChunks; ++c) {
            const uint4 xv = x_tok[c] ? load_vec<uint4>(x_tok[c] + kk) : make_uint4(0, 0, 0, 0);
            mma_bf16(d0[c], d1[c], d2[c], d3[c], wl.x, wh.x, wl.y, wh.y, xv.x, xv.y);
            mma_bf16(d0[c], d1[c], d2[c], d3[c], wl.z, wh.z, wl.w, wh.w, xv.z, xv.w);
        }
    }

    __shared__ float s_out[Warps][TileTokens][kSmemRowStride];
#pragma unroll
    for (int c = 0; c < kTokenChunks; ++c) {
        const int t0               = c * 8 + 2 * l;
        s_out[warp][t0][g]         = d0[c];
        s_out[warp][t0 + 1][g]     = d1[c];
        s_out[warp][t0][g + 8]     = d2[c];
        s_out[warp][t0 + 1][g + 8] = d3[c];
    }
    __syncthreads();

    if constexpr (PairRows) {
        const int n_out = 8 * tokens;
        for (int i = tid; i < n_out; i += kThreads) {
            const int rr = i & 7;
            const int tt = i >> 3;
            float gate   = 0.f;
            float up     = 0.f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                gate += s_out[w][tt][rr];
                up   += s_out[w][tt][rr + 8];
            }
            output.store_pair(srow0 + rr, tt, gate, up);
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
            output.store_group4(row0 + rbase, tt, make_float4(v[0], v[1], v[2], v[3]));
        }
    } else {
        const int n_out = 16 * tokens;
        for (int i = tid; i < n_out; i += kThreads) {
            const int rr = i & 15;
            const int tt = i >> 4;
            if (row0 + rr >= n) continue;
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) sum += s_out[w][tt][rr];
            output.store(row0 + rr, tt, sum);
        }
    }
}

} // namespace qwengine::kernels::detail
