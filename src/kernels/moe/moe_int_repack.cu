// On-GPU startup repacking for compressed-tensors pack-quantized INT4/INT5 MoE experts:
//   - Unpacks bit-packed I32 weights (packed along K, no padding bits) into split 4+1 planes:
//       dst_lo4: [batch, dst_n, dst_k / 2]  in Marlin nibble order [e0,e2,e4,e6, e1,e3,e5,e7]
//       dst_hi1: [batch, dst_n, dst_k / 32] high 5th bit (INT5 only; low16=even, high16=odd)
//   - Unpacks bit-packed I32 zero-points (packed along N in [batch, N_packed, G]) into u8 [batch, dst_n, dst_g].
//   - Interleaves gate/up rows (2*i = gate, 2*i+1 = up) and slices intermediate dim for TP=2.

#include "kernels/moe/moe.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

__device__ __forceinline__ std::uint32_t read_packed_k(const std::uint32_t* __restrict__ words,
                                                       std::int32_t k_idx, std::int32_t num_bits) {
    const std::uint32_t bit_pos = static_cast<std::uint32_t>(k_idx) * static_cast<std::uint32_t>(num_bits);
    const std::uint32_t w_idx   = bit_pos >> 5;
    const std::uint32_t bit_off = bit_pos & 31u;
    const std::uint32_t mask    = (1u << num_bits) - 1u;
    std::uint32_t val           = words[w_idx] >> bit_off;
    if (bit_off + static_cast<std::uint32_t>(num_bits) > 32u) {
        val |= words[w_idx + 1] << (32u - bit_off);
    }
    return val & mask;
}

__device__ __forceinline__ std::uint8_t read_packed_zp_n(const std::uint32_t* __restrict__ zp_exp,
                                                         std::int32_t src_row, std::int32_t src_g,
                                                         std::int32_t full_groups,
                                                         std::int32_t num_bits) {
    const std::uint32_t bit_pos = static_cast<std::uint32_t>(src_row) * static_cast<std::uint32_t>(num_bits);
    const std::uint32_t w_idx   = bit_pos >> 5;
    const std::uint32_t bit_off = bit_pos & 31u;
    const std::uint32_t mask    = (1u << num_bits) - 1u;
    std::uint32_t val = zp_exp[static_cast<std::size_t>(w_idx) * full_groups + src_g] >> bit_off;
    if (bit_off + static_cast<std::uint32_t>(num_bits) > 32u) {
        val |= zp_exp[static_cast<std::size_t>(w_idx + 1) * full_groups + src_g] << (32u - bit_off);
    }
    return static_cast<std::uint8_t>(val & mask);
}

// One thread per 32-element chunk along K for weights; threads with chunk_idx < dst_groups also
// copy scales and unpack zero-points for that row.
template <int Bits>
__global__ void repack_ct_int_experts_kernel(
    const std::uint32_t* __restrict__ src_packed, const __nv_bfloat16* __restrict__ src_scale,
    const std::uint32_t* __restrict__ src_zp, std::int32_t batch_experts, std::int32_t n_out,
    std::int32_t k_in, std::int32_t group_size, bool is_gate_up, std::int32_t tp_size,
    std::int32_t tp_rank, std::uint8_t* __restrict__ dst_lo4, std::uint32_t* __restrict__ dst_hi1,
    __nv_bfloat16* __restrict__ dst_scale, std::uint8_t* __restrict__ dst_zp) {
    const std::int32_t dst_n = is_gate_up ? (n_out / tp_size) : n_out;
    const std::int32_t dst_k = is_gate_up ? k_in : (k_in / tp_size);
    const std::int32_t chunks_per_row = dst_k >> 5;  // dst_k / 32

    const std::int64_t total_chunks =
        static_cast<std::int64_t>(batch_experts) * dst_n * chunks_per_row;
    const std::int64_t tid =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_chunks) return;

    const std::int32_t c       = static_cast<std::int32_t>(tid % chunks_per_row);
    const std::int64_t row_glb = tid / chunks_per_row;
    const std::int32_t dst_row = static_cast<std::int32_t>(row_glb % dst_n);
    const std::int32_t e       = static_cast<std::int32_t>(row_glb / dst_n);

    // Map (dst_row, dst_k_base) back to source (src_row, src_k_base).
    std::int32_t src_row = dst_row;
    std::int32_t src_k0  = c * 32;
    if (is_gate_up) {
        const std::int32_t half_full = n_out >> 1;
        const std::int32_t half_loc  = dst_n >> 1;
        const std::int32_t idx_in_h  = dst_row >> 1;
        src_row = ((dst_row & 1) ? half_full : 0) + tp_rank * half_loc + idx_in_h;
    } else {
        src_k0 += tp_rank * dst_k;
    }

    const std::int32_t k_packed_full = (k_in * Bits) / 32;
    const std::uint32_t* w_src =
        src_packed + (static_cast<std::size_t>(e) * n_out + src_row) * k_packed_full;

    std::uint32_t lo4_words[4];
    std::uint32_t hi1_word = 0u;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        std::uint32_t u[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            u[i] = read_packed_k(w_src, src_k0 + 8 * w + i, Bits);
        }
        const std::uint32_t lo16 = (u[0] & 0xFu) | ((u[2] & 0xFu) << 4) | ((u[4] & 0xFu) << 8) |
                                   ((u[6] & 0xFu) << 12);
        const std::uint32_t hi16 = ((u[1] & 0xFu) << 16) | ((u[3] & 0xFu) << 20) |
                                   ((u[5] & 0xFu) << 24) | ((u[7] & 0xFu) << 28);
        lo4_words[w] = lo16 | hi16;

        if constexpr (Bits == 5) {
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int p = 4 * w + pair;
                const std::uint32_t b_even = (u[2 * pair] >> 4) & 1u;
                const std::uint32_t b_odd  = (u[2 * pair + 1] >> 4) & 1u;
                hi1_word |= (b_even << p) | (b_odd << (16 + p));
            }
        }
    }

    const std::size_t dst_row_flat = static_cast<std::size_t>(e) * dst_n + dst_row;
    *reinterpret_cast<uint4*>(dst_lo4 + dst_row_flat * static_cast<std::size_t>(dst_k / 2) +
                              static_cast<std::size_t>(c) * 16u) =
        make_uint4(lo4_words[0], lo4_words[1], lo4_words[2], lo4_words[3]);

    if constexpr (Bits == 5) {
        dst_hi1[dst_row_flat * static_cast<std::size_t>(chunks_per_row) + c] = hi1_word;
    }

    // Scales & zero-points: group_size is 64 or 128, so dst_groups <= chunks_per_row.
    const std::int32_t dst_groups = dst_k / group_size;
    if (c < dst_groups) {
        const std::int32_t full_groups = k_in / group_size;
        const std::int32_t src_g       = is_gate_up ? c : (tp_rank * dst_groups + c);
        const std::size_t dst_g_idx =
            dst_row_flat * static_cast<std::size_t>(dst_groups) + static_cast<std::size_t>(c);
        dst_scale[dst_g_idx] =
            src_scale[(static_cast<std::size_t>(e) * n_out + src_row) * full_groups + src_g];

        if (src_zp == nullptr) {
            dst_zp[dst_g_idx] = static_cast<std::uint8_t>(1u << (Bits - 1));
        } else {
            const std::int32_t n_zp_packed = (n_out * Bits) / 32;
            const std::uint32_t* zp_exp =
                src_zp + static_cast<std::size_t>(e) * n_zp_packed * full_groups;
            dst_zp[dst_g_idx] = read_packed_zp_n(zp_exp, src_row, src_g, full_groups, Bits);
        }
    }
}

}  // namespace

void repack_ct_int_experts(const std::uint32_t* src_packed, const __nv_bfloat16* src_scale,
                           const std::uint32_t* src_zp, std::int32_t batch_experts,
                           std::int32_t n_out, std::int32_t k_in, std::int32_t num_bits,
                           std::int32_t group_size, bool is_gate_up, std::int32_t tp_size,
                           std::int32_t tp_rank, std::uint8_t* dst_lo4, std::uint32_t* dst_hi1,
                           __nv_bfloat16* dst_scale, std::uint8_t* dst_zp, cudaStream_t stream) {
    if (batch_experts <= 0) return;
    if (num_bits != 4 && num_bits != 5) {
        throw std::invalid_argument("repack_ct_int_experts: num_bits must be 4 or 5");
    }
    if (group_size != 64 && group_size != 128) {
        throw std::invalid_argument("repack_ct_int_experts: group_size must be 64 or 128");
    }
    if (tp_size != 1 && tp_size != 2) {
        throw std::invalid_argument("repack_ct_int_experts: tp_size must be 1 or 2");
    }
    if (tp_rank < 0 || tp_rank >= tp_size) {
        throw std::invalid_argument("repack_ct_int_experts: invalid tp_rank");
    }
    if (num_bits == 5 && dst_hi1 == nullptr) {
        throw std::invalid_argument("repack_ct_int_experts: dst_hi1 required for 5-bit");
    }
    const std::int32_t dst_n = is_gate_up ? (n_out / tp_size) : n_out;
    const std::int32_t dst_k = is_gate_up ? k_in : (k_in / tp_size);
    if ((dst_k & 31) != 0 || (dst_k % group_size) != 0) {
        throw std::invalid_argument("repack_ct_int_experts: dst_k not divisible by 32 / group_size");
    }
    if (((k_in * num_bits) & 31) != 0 || (src_zp != nullptr && ((n_out * num_bits) & 31) != 0)) {
        throw std::invalid_argument("repack_ct_int_experts: packed dim not divisible by 32");
    }

    const std::int64_t total_chunks =
        static_cast<std::int64_t>(batch_experts) * dst_n * (dst_k >> 5);
    constexpr int kThreads = 256;
    const int blocks       = static_cast<int>((total_chunks + kThreads - 1) / kThreads);

    if (num_bits == 4) {
        repack_ct_int_experts_kernel<4><<<blocks, kThreads, 0, stream>>>(
            src_packed, src_scale, src_zp, batch_experts, n_out, k_in, group_size, is_gate_up,
            tp_size, tp_rank, dst_lo4, dst_hi1, dst_scale, dst_zp);
    } else {
        repack_ct_int_experts_kernel<5><<<blocks, kThreads, 0, stream>>>(
            src_packed, src_scale, src_zp, batch_experts, n_out, k_in, group_size, is_gate_up,
            tp_size, tp_rank, dst_lo4, dst_hi1, dst_scale, dst_zp);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
