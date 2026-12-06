#include "kernels/vision/vision.h"

#include "core/device.h"
#include "kernels/common/warp.cuh"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

void cublas_check(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("vision cuBLAS ") + what + " failed: status " +
                                 std::to_string(static_cast<int>(s)));
    }
}

// LayerNorm: one CTA (256 threads) per row.
__global__ void layernorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ weight,
                                      const __nv_bfloat16* __restrict__ bias,
                                      __nv_bfloat16* __restrict__ out, std::int32_t N,
                                      std::int32_t D, float eps) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= N) return;
    const __nv_bfloat16* xr = x + static_cast<std::int64_t>(row) * D;
    __nv_bfloat16* orow     = out + static_cast<std::int64_t>(row) * D;

    float sum   = 0.0f;
    float sumsq = 0.0f;
    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < D; d += blockDim.x) {
        const float v = __bfloat162float(xr[d]);
        sum += v;
        sumsq += v * v;
    }

    __shared__ float s_sum[8];
    __shared__ float s_sumsq[8];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    sum            = warp_sum(sum);
    sumsq          = warp_sum(sumsq);
    if (lane == 0) {
        s_sum[warp]   = sum;
        s_sumsq[warp] = sumsq;
    }
    __syncthreads();

    if (warp == 0) {
        const int nwarps = static_cast<int>(blockDim.x) >> 5;
        float ws   = (lane < nwarps) ? s_sum[lane] : 0.0f;
        float wsq  = (lane < nwarps) ? s_sumsq[lane] : 0.0f;
        ws         = warp_sum(ws);
        wsq        = warp_sum(wsq);
        if (lane == 0) {
            const float mean = ws / static_cast<float>(D);
            const float var  = fmaxf(0.0f, wsq / static_cast<float>(D) - mean * mean);
            s_sum[0]         = mean;
            s_sumsq[0]       = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    const float mean    = s_sum[0];
    const float inv_std = s_sumsq[0];

    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < D; d += blockDim.x) {
        const float v = (__bfloat162float(xr[d]) - mean) * inv_std;
        const float y = v * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
        orow[d]       = __float2bfloat16_rn(y);
    }
}

__global__ void add_bias_pos_embed_kernel(__nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ patch_bias,
                                          const __nv_bfloat16* __restrict__ pos_embed,
                                          const std::int32_t* __restrict__ interp_idx,
                                          const float* __restrict__ interp_w, std::int32_t N,
                                          std::int32_t D) {
    const std::int32_t n = static_cast<std::int32_t>(blockIdx.x);
    if (n >= N) return;
    const std::int32_t i0 = interp_idx[n * 4 + 0];
    const std::int32_t i1 = interp_idx[n * 4 + 1];
    const std::int32_t i2 = interp_idx[n * 4 + 2];
    const std::int32_t i3 = interp_idx[n * 4 + 3];
    const float w0        = interp_w[n * 4 + 0];
    const float w1        = interp_w[n * 4 + 1];
    const float w2        = interp_w[n * 4 + 2];
    const float w3        = interp_w[n * 4 + 3];

    __nv_bfloat16* xr = x + static_cast<std::int64_t>(n) * D;
    const __nv_bfloat16* p0 = pos_embed + static_cast<std::int64_t>(i0) * D;
    const __nv_bfloat16* p1 = pos_embed + static_cast<std::int64_t>(i1) * D;
    const __nv_bfloat16* p2 = pos_embed + static_cast<std::int64_t>(i2) * D;
    const __nv_bfloat16* p3 = pos_embed + static_cast<std::int64_t>(i3) * D;

    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < D; d += blockDim.x) {
        const float pe = w0 * __bfloat162float(p0[d]) + w1 * __bfloat162float(p1[d]) +
                         w2 * __bfloat162float(p2[d]) + w3 * __bfloat162float(p3[d]);
        // Match HF: hidden_states = patch_embed(x) + pos_embeds.to(bf16)
        const float pe_bf16 = __bfloat162float(__float2bfloat16_rn(pe));
        const float base    = __bfloat162float(__float2bfloat16_rn(__bfloat162float(xr[d]) +
                                                                   __bfloat162float(patch_bias[d])));
        xr[d] = __float2bfloat16_rn(base + pe_bf16);
    }
}

// QKV bias add + axial 2D RoPE on Q (qkv_idx=0) and K (qkv_idx=1); V (qkv_idx=2) gets bias only.
// One CTA per patch n, threads handle (head, pair) where pair in [0, head_dim/2).
__global__ void qkv_bias_rope_2d_kernel(__nv_bfloat16* __restrict__ qkv,
                                        const __nv_bfloat16* __restrict__ qkv_bias,
                                        const std::int32_t* __restrict__ pos_hw, std::int32_t N,
                                        std::int32_t num_heads, std::int32_t head_dim,
                                        float rope_theta) {
    const std::int32_t n = static_cast<std::int32_t>(blockIdx.x);
    if (n >= N) return;
    const std::int32_t half_dim = head_dim / 2;   // 36
    const std::int32_t qtr_dim  = half_dim / 2;   // 18 (h freqs: 0..17, w freqs: 18..35)
    const float h_pos           = static_cast<float>(pos_hw[n * 2 + 0]);
    const float w_pos           = static_cast<float>(pos_hw[n * 2 + 1]);
    const std::int64_t row_off  = static_cast<std::int64_t>(n) * 3 * num_heads * head_dim;

    // Precompute cos/sin for this patch's 36 pairs in shared memory.
    __shared__ float s_cos[64];
    __shared__ float s_sin[64];
    for (int p = static_cast<int>(threadIdx.x); p < half_dim; p += blockDim.x) {
        const bool is_w   = p >= qtr_dim;
        const int freq_id = is_w ? (p - qtr_dim) : p;
        const float inv_f = 1.0f / powf(rope_theta, static_cast<float>(2 * freq_id) /
                                                        static_cast<float>(half_dim));
        const float angle = (is_w ? w_pos : h_pos) * inv_f;
        float sv, cv;
        sincosf(angle, &sv, &cv);
        s_cos[p] = cv;
        s_sin[p] = sv;
    }
    __syncthreads();

    const std::int32_t total_pairs = num_heads * half_dim;
    for (std::int32_t idx = static_cast<std::int32_t>(threadIdx.x); idx < total_pairs;
         idx += blockDim.x) {
        const std::int32_t head = idx / half_dim;
        const std::int32_t p    = idx % half_dim;
        const float cv          = s_cos[p];
        const float sv          = s_sin[p];

        // Q (qkv_idx = 0) and K (qkv_idx = 1): bias + NeoX rotate_half on (p, p + half_dim).
        for (int qk = 0; qk < 2; ++qk) {
            const std::int32_t col0 = (qk * num_heads + head) * head_dim + p;
            const std::int32_t col1 = col0 + half_dim;
            const float x0 = __bfloat162float(
                __float2bfloat16_rn(__bfloat162float(qkv[row_off + col0]) +
                                    __bfloat162float(qkv_bias[col0])));
            const float x1 = __bfloat162float(
                __float2bfloat16_rn(__bfloat162float(qkv[row_off + col1]) +
                                    __bfloat162float(qkv_bias[col1])));
            const float y0 = x0 * cv - x1 * sv;
            const float y1 = x1 * cv + x0 * sv;
            qkv[row_off + col0] = __float2bfloat16_rn(y0);
            qkv[row_off + col1] = __float2bfloat16_rn(y1);
        }

        // V (qkv_idx = 2): bias only.
        {
            const std::int32_t col0 = (2 * num_heads + head) * head_dim + p;
            const std::int32_t col1 = col0 + half_dim;
            qkv[row_off + col0] = __float2bfloat16_rn(__bfloat162float(qkv[row_off + col0]) +
                                                      __bfloat162float(qkv_bias[col0]));
            qkv[row_off + col1] = __float2bfloat16_rn(__bfloat162float(qkv[row_off + col1]) +
                                                      __bfloat162float(qkv_bias[col1]));
        }
    }
}

// Tiled bidirectional FlashAttention-style kernel specialized for head_dim <= 96 (Qwen4: 72).
// Grid: (ceil(max_seg_len / kWarps), num_heads, num_segs), Block: kWarps * 32 = 256 threads.
// Each warp computes 1 query token over the entire segment in Bc = 32 key/value tiles.
constexpr int kAttnWarps = 8;
constexpr int kAttnBc    = 32;
constexpr int kMaxHd     = 96;  // 3 elements per lane (3 * 32 = 96 >= 72)

__global__ __launch_bounds__(kAttnWarps * 32) void vision_attention_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv, const std::int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ out, std::int32_t num_heads, std::int32_t head_dim) {
    const int seg    = static_cast<int>(blockIdx.z);
    const int head   = static_cast<int>(blockIdx.y);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int tid    = static_cast<int>(threadIdx.x);

    const std::int32_t seg_start = cu_seqlens[seg];
    const std::int32_t seg_end   = cu_seqlens[seg + 1];
    const std::int32_t seg_len   = seg_end - seg_start;

    const std::int32_t q_local = static_cast<std::int32_t>(blockIdx.x) * kAttnWarps + warp;
    const bool q_valid         = q_local < seg_len;
    const std::int32_t q_idx   = seg_start + q_local;
    const std::int64_t qkv_ld  = static_cast<std::int64_t>(3) * num_heads * head_dim;
    const std::int64_t q_base  = static_cast<std::int64_t>(head) * head_dim;
    const std::int64_t k_base  = static_cast<std::int64_t>(num_heads + head) * head_dim;
    const std::int64_t v_base  = static_cast<std::int64_t>(2 * num_heads + head) * head_dim;
    const float scale          = rsqrtf(static_cast<float>(head_dim));

    float q_reg[3]   = {0.0f, 0.0f, 0.0f};
    float acc_reg[3] = {0.0f, 0.0f, 0.0f};
    if (q_valid) {
        const __nv_bfloat16* qp = qkv + static_cast<std::int64_t>(q_idx) * qkv_ld + q_base;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int d = lane + r * 32;
            if (d < head_dim) q_reg[r] = __bfloat162float(qp[d]) * scale;
        }
    }

    __shared__ __nv_bfloat16 sK[kAttnBc][kMaxHd];
    __shared__ __nv_bfloat16 sV[kAttnBc][kMaxHd];

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (std::int32_t k0 = 0; k0 < seg_len; k0 += kAttnBc) {
        const int tile_len = min(kAttnBc, seg_len - k0);
        for (int e = tid; e < tile_len * head_dim; e += kAttnWarps * 32) {
            const int j        = e / head_dim;
            const int d        = e - j * head_dim;
            const std::int64_t row = static_cast<std::int64_t>(seg_start + k0 + j) * qkv_ld;
            sK[j][d] = qkv[row + k_base + d];
            sV[j][d] = qkv[row + v_base + d];
        }
        __syncthreads();

        if (q_valid) {
            float scores[kAttnBc];
            float tile_max = -1e30f;
            for (int j = 0; j < tile_len; ++j) {
                float dot = 0.0f;
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const int d = lane + r * 32;
                    if (d < head_dim) dot += q_reg[r] * __bfloat162float(sK[j][d]);
                }
                dot       = warp_sum(dot);
                scores[j] = dot;
                tile_max  = fmaxf(tile_max, dot);
            }

            const float m_new = fmaxf(m_i, tile_max);
            const float alpha = expf(m_i - m_new);
            l_i *= alpha;
#pragma unroll
            for (int r = 0; r < 3; ++r) acc_reg[r] *= alpha;

            for (int j = 0; j < tile_len; ++j) {
                const float p = expf(scores[j] - m_new);
                l_i += p;
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const int d = lane + r * 32;
                    if (d < head_dim) acc_reg[r] += p * __bfloat162float(sV[j][d]);
                }
            }
            m_i = m_new;
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l   = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __nv_bfloat16* op   = out + (static_cast<std::int64_t>(q_idx) * num_heads + head) * head_dim;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int d = lane + r * 32;
            if (d < head_dim) op[d] = __float2bfloat16_rn(acc_reg[r] * inv_l);
        }
    }
}

template <bool TanhApprox>
__global__ void bias_gelu_bf16_kernel(__nv_bfloat16* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ bias, std::int32_t N,
                                      std::int32_t D) {
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = static_cast<std::int64_t>(N) * D;
    if (idx >= total) return;
    const std::int32_t d = static_cast<std::int32_t>(idx % D);
    const float v        = __bfloat162float(
        __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(bias[d])));
    float y;
    if constexpr (TanhApprox) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff       = 0.044715f;
        y = 0.5f * v * (1.0f + tanhf(kSqrt2OverPi * (v + kCoeff * v * v * v)));
    } else {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        y = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    }
    x[idx] = __float2bfloat16_rn(y);
}

__global__ void bias_residual_bf16_kernel(const __nv_bfloat16* __restrict__ delta,
                                          const __nv_bfloat16* __restrict__ bias,
                                          __nv_bfloat16* __restrict__ residual, std::int32_t N,
                                          std::int32_t D) {
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = static_cast<std::int64_t>(N) * D;
    if (idx >= total) return;
    const std::int32_t d = static_cast<std::int32_t>(idx % D);
    const float d_bias   = __bfloat162float(
        __float2bfloat16_rn(__bfloat162float(delta[idx]) + __bfloat162float(bias[d])));
    residual[idx] = __float2bfloat16_rn(__bfloat162float(residual[idx]) + d_bias);
}

__global__ void add_bias_bf16_kernel(__nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ bias, std::int32_t N,
                                     std::int32_t D) {
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = static_cast<std::int64_t>(N) * D;
    if (idx >= total) return;
    const std::int32_t d = static_cast<std::int32_t>(idx % D);
    x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(bias[d]));
}

}  // namespace

void vision_gemm_bf16(cublasHandle_t cublas, const __nv_bfloat16* x, const __nv_bfloat16* w,
                      __nv_bfloat16* out, std::int32_t M, std::int32_t N, std::int32_t K,
                      cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    cublas_check(cublasSetStream(cublas, stream), "setStream");
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    // Row-major: out[M, N] = x[M, K] @ w[N, K]^T
    // Col-major: out^T[N, M] = w[N, K] @ x^T[K, M] -> A = w (transa=T, K x N col-major), B = x (transb=N, K x M col-major)
    cublas_check(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, w, CUDA_R_16BF, K,
                              x, CUDA_R_16BF, K, &beta, out, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT),
                 "GemmEx BF16");
}

void vision_layernorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                           const __nv_bfloat16* bias, __nv_bfloat16* out, std::int32_t N,
                           std::int32_t D, float eps, cudaStream_t stream) {
    if (N <= 0) return;
    layernorm_bf16_kernel<<<dim3(static_cast<unsigned>(N)), dim3(256), 0, stream>>>(
        x, weight, bias, out, N, D, eps);
    CUDA_CHECK(cudaGetLastError());
}

void vision_add_bias_pos_embed(__nv_bfloat16* x, const __nv_bfloat16* patch_bias,
                               const __nv_bfloat16* pos_embed, const std::int32_t* interp_idx,
                               const float* interp_w, std::int32_t N, std::int32_t D,
                               cudaStream_t stream) {
    if (N <= 0) return;
    add_bias_pos_embed_kernel<<<dim3(static_cast<unsigned>(N)), dim3(256), 0, stream>>>(
        x, patch_bias, pos_embed, interp_idx, interp_w, N, D);
    CUDA_CHECK(cudaGetLastError());
}

void vision_qkv_bias_rope_2d_bf16(__nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
                                  const std::int32_t* pos_hw, std::int32_t N,
                                  std::int32_t num_heads, std::int32_t head_dim, float rope_theta,
                                  cudaStream_t stream) {
    if (N <= 0) return;
    if (head_dim > 128 || (head_dim % 4) != 0) {
        throw std::invalid_argument("vision_qkv_bias_rope_2d_bf16: invalid head_dim");
    }
    qkv_bias_rope_2d_kernel<<<dim3(static_cast<unsigned>(N)), dim3(256), 0, stream>>>(
        qkv, qkv_bias, pos_hw, N, num_heads, head_dim, rope_theta);
    CUDA_CHECK(cudaGetLastError());
}

void vision_attention_bf16(const __nv_bfloat16* qkv, const std::int32_t* cu_seqlens,
                           std::int32_t num_segs, std::int32_t max_seg_len, __nv_bfloat16* out,
                           std::int32_t N, std::int32_t num_heads, std::int32_t head_dim,
                           cudaStream_t stream) {
    if (N <= 0 || num_segs <= 0 || max_seg_len <= 0) return;
    if (head_dim > kMaxHd) {
        throw std::invalid_argument("vision_attention_bf16: head_dim exceeds 96");
    }
    const unsigned q_tiles = static_cast<unsigned>((max_seg_len + kAttnWarps - 1) / kAttnWarps);
    const dim3 grid(q_tiles, static_cast<unsigned>(num_heads), static_cast<unsigned>(num_segs));
    vision_attention_bf16_kernel<<<grid, dim3(kAttnWarps * 32), 0, stream>>>(
        qkv, cu_seqlens, out, num_heads, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

void vision_bias_gelu_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias, std::int32_t N,
                           std::int32_t D, bool tanh_approx, cudaStream_t stream) {
    if (N <= 0 || D <= 0) return;
    const std::int64_t total = static_cast<std::int64_t>(N) * D;
    const unsigned blocks    = static_cast<unsigned>((total + 255) / 256);
    if (tanh_approx) {
        bias_gelu_bf16_kernel<true><<<blocks, 256, 0, stream>>>(x, bias, N, D);
    } else {
        bias_gelu_bf16_kernel<false><<<blocks, 256, 0, stream>>>(x, bias, N, D);
    }
    CUDA_CHECK(cudaGetLastError());
}

void vision_bias_residual_bf16(const __nv_bfloat16* delta, const __nv_bfloat16* bias,
                               __nv_bfloat16* residual, std::int32_t N, std::int32_t D,
                               cudaStream_t stream) {
    if (N <= 0 || D <= 0) return;
    const std::int64_t total = static_cast<std::int64_t>(N) * D;
    const unsigned blocks    = static_cast<unsigned>((total + 255) / 256);
    bias_residual_bf16_kernel<<<blocks, 256, 0, stream>>>(delta, bias, residual, N, D);
    CUDA_CHECK(cudaGetLastError());
}

void vision_add_bias_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias, std::int32_t N,
                          std::int32_t D, cudaStream_t stream) {
    if (N <= 0 || D <= 0) return;
    const std::int64_t total = static_cast<std::int64_t>(N) * D;
    const unsigned blocks    = static_cast<unsigned>((total + 255) / 256);
    add_bias_bf16_kernel<<<blocks, 256, 0, stream>>>(x, bias, N, D);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
