#pragma once

// Portable BF16/FP32 CUDA kernels for the Qwen4-35B-A3B (Qwen3-VL) Vision Transformer:
//   - LayerNorm (eps = 1e-6, FP32 stats, BF16 affine)
//   - Patch-embed bias + 4-tap bilinear interpolated 2D pos_embed add
//   - Axial 2D RoPE on packed QKV ([N, 3, H, D], head_dim = 72, spatial_dim = 36, theta = 10000)
//   - Tiled bidirectional self-attention over cu_seqlens segments (FP32 online softmax, O(N) memory)
//   - Bias + GELU (gelu_pytorch_tanh for ViT blocks, exact erf GELU for merger)
//   - Bias + residual add & in-place bias add
//   - General BF16 GEMM (cuBLAS, FP32 accumulate): out[M, N] = x[M, K] @ w[N, K]^T
//
// Works identically across sm_80, sm_86, sm_89, sm_90a, sm_100a, and sm_120a.

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwengine::kernels {

// out[M, N] = x[M, K] @ w[N, K]^T (row-major BF16, FP32 accumulation).
void vision_gemm_bf16(cublasHandle_t cublas, const __nv_bfloat16* x, const __nv_bfloat16* w,
                      __nv_bfloat16* out, std::int32_t M, std::int32_t N, std::int32_t K,
                      cudaStream_t stream);

// Standard LayerNorm over last dim D (eps = 1e-6), affine weight * norm(x) + bias.
void vision_layernorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                           const __nv_bfloat16* bias, __nv_bfloat16* out, std::int32_t N,
                           std::int32_t D, float eps, cudaStream_t stream);

// In-place: x[n, d] = bf16(float(x[n, d]) + float(patch_bias[d]) + sum_{k=0..3} w[n,k] * pos_embed[idx[n,k], d]).
// interp_idx: int32 [N, 4]; interp_w: float [N, 4].
void vision_add_bias_pos_embed(__nv_bfloat16* x, const __nv_bfloat16* patch_bias,
                               const __nv_bfloat16* pos_embed, const std::int32_t* interp_idx,
                               const float* interp_w, std::int32_t N, std::int32_t D,
                               cudaStream_t stream);

// In-place: qkv[n, col] += bias[col] (cols = D) followed by axial 2D RoPE on Q and K.
// qkv layout: [N, 3, num_heads, head_dim] (col = (qkv_idx * num_heads + head) * head_dim + d).
// pos_hw: int32 [N, 2] = (h, w) per patch.
void vision_qkv_bias_rope_2d_bf16(__nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
                                  const std::int32_t* pos_hw, std::int32_t N,
                                  std::int32_t num_heads, std::int32_t head_dim, float rope_theta,
                                  cudaStream_t stream);

// Bidirectional (non-causal) self-attention over packed segments cu_seqlens[0..num_segs].
// qkv: BF16 [N, 3, num_heads, head_dim]; out: BF16 [N, num_heads * head_dim].
// cu_seqlens: device int32 [num_segs + 1].
void vision_attention_bf16(const __nv_bfloat16* qkv, const std::int32_t* cu_seqlens,
                           std::int32_t num_segs, std::int32_t max_seg_len, __nv_bfloat16* out,
                           std::int32_t N, std::int32_t num_heads, std::int32_t head_dim,
                           cudaStream_t stream);

// In-place: x[n, d] = gelu(float(x[n, d]) + float(bias[d])).
// tanh_approx = true -> gelu_pytorch_tanh (ViT MLP); false -> exact erf GELU (merger).
void vision_bias_gelu_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias, std::int32_t N,
                           std::int32_t D, bool tanh_approx, cudaStream_t stream);

// In-place: residual[n, d] = bf16(float(residual[n, d]) + float(delta[n, d]) + float(bias[d])).
void vision_bias_residual_bf16(const __nv_bfloat16* delta, const __nv_bfloat16* bias,
                               __nv_bfloat16* residual, std::int32_t N, std::int32_t D,
                               cudaStream_t stream);

// In-place: x[n, d] = bf16(float(x[n, d]) + float(bias[d])).
void vision_add_bias_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias, std::int32_t N,
                          std::int32_t D, cudaStream_t stream);

}  // namespace qwengine::kernels
