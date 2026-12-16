#pragma once

// Fused CUDA kernels for Adaptive HC-Cascade v4.0 on Qwen4-35B-A3B:
//   - FourStreamHCRouterRefine (L12..39): bounded SiLU-bottleneck logit delta from 4-stream Xn
//   - StatelessTwoHopMoECascade (L12..27):
//       1) hccascade_hop2_prep:   per-stream unweighted RMSNorm + u_t gate + active count + q_hop2
//       2) hccascade_hop2_route_decode / hccascade_hop2_router_delta_add:
//            fused base router + bounded router_delta + softmax/top-8 (with u_t sparse early-exit)
//       3) hccascade_hop2_inject: unweighted RMSNorm(hc_y) + SiLU bottleneck + u_t * g_eff -> lanes 2,3
//
// All kernels are deterministic and CUDA-graph capturable. When `u_thresh > 0`, tokens with
// `u_t < u_thresh` are skipped on GPU without host synchronization; when all T tokens are skipped
// (`*active_count == 0`), downstream Hop-2 MoE, P2P AllReduce, and injection kernels early-exit.

#include "core/model_dims.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwengine::kernels {

// Maximum token count handled in a single chunk of Hop-2 unit/q_base/mid scratch.
// Keeping this bounded (64) caps Hop-2 scratch VRAM at ~2.5 MiB regardless of max_prefill_tokens.
inline constexpr std::int32_t kHcCascadePrepChunk = 64;

// Stage A (L12..39):
//   router_logits[t][0..255] += max_delta * tanh((up_proj @ silu(down_proj @ float(Xn[t]))) / max_delta)
// `up_proj` is [256][rank] FP32 (already pre-multiplied by coda_scale for l >= 28 at load time).
// `down_proj` is [rank][8192] FP32. `Xn` is [T][8192] BF16. `router_logits` is [T][router_ld] FP32.
void hccascade_router_refine(const __nv_bfloat16* Xn, const float* down_proj, const float* up_proj,
                             std::int32_t T, std::int32_t rank, float max_logit_delta,
                             float* router_logits, std::int32_t router_ld, cudaStream_t stream);

// Stage B1 (L12..27):
//   Computes per-stream unweighted RMSNorm(X[t], eps=1e-6), u_t = sigmoid(dot(u_gate_w, h_unit) + u_gate_b),
//   sets `*active_count` to the count of tokens with (u_thresh <= 0 || u_t >= u_thresh), and for active
//   tokens computes q_hop2[t] = bf16(mean_s(h_unit[t][s]) + query_up @ silu(query_down @ h_unit[t])).
//
// Scratch buffers (sized for min(T, kHcCascadePrepChunk)):
//   scratch_unit:   [chunk][8192] FP32
//   scratch_q_base: [chunk][2048] FP32
//   scratch_mid:    [chunk][query_rank] FP32
// Weight layout:
//   query_down: [query_rank][8192] FP32
//   query_up_t: [query_rank][2048] FP32 (transposed from [2048][query_rank] at load time)
void hccascade_hop2_prep(const float* X, const float* u_gate_w, float u_gate_b,
                         const float* query_down, const float* query_up_t, std::int32_t T,
                         std::int32_t query_rank, float u_thresh, float* hc_u,
                         std::int32_t* active_count, float* scratch_unit, float* scratch_q_base,
                         float* scratch_mid, __nv_bfloat16* hc_q, cudaStream_t stream);

// Stage B2 (decode, 1 <= T <= 16):
//   Fused Hop-2 routing:
//     - Early-exits if `active_count != nullptr && *active_count == 0`.
//     - For inactive tokens (u_thresh > 0 && hc_u[t] < u_thresh): writes idx = -1, wts = 0.0f.
//     - For active tokens: computes logits[e] = dot(base_router_bf16[e], hc_q[t])
//         + max_delta * tanh(dot(delta_up[e], silu(delta_down @ float(hc_q[t]))) / max_delta),
//       then runs deterministic softmax + top-8 + renormalize (ties -> lower expert id).
//   `base_router_bf16` is [257][2048] BF16 (only rows 0..255 are read).
//   `delta_down` is [rank][2048] FP32, `delta_up` is [256][rank] FP32.
void hccascade_hop2_route_decode(const __nv_bfloat16* hc_q, const __nv_bfloat16* base_router_bf16,
                                 const float* delta_down, const float* delta_up, const float* hc_u,
                                 const std::int32_t* active_count, std::int32_t T,
                                 std::int32_t rank, float max_logit_delta, float u_thresh,
                                 std::int32_t* idx, float* wts, cudaStream_t stream);

// Stage B2 (prefill, T > 16):
//   Adds bounded Hop-2 router delta from `hc_q` ([T][2048] BF16) into `router_logits` ([T][router_ld] FP32),
//   where `router_logits` already holds `base_router @ hc_q`.
void hccascade_hop2_router_delta_add(const __nv_bfloat16* hc_q, const float* delta_down,
                                     const float* delta_up, std::int32_t T, std::int32_t rank,
                                     float max_logit_delta, float* router_logits,
                                     std::int32_t router_ld, cudaStream_t stream);

// Stage B4 (L12..27):
//   Early-exits if `active_count != nullptr && *active_count == 0`.
//   For active tokens (u_thresh <= 0 || hc_u[t] >= u_thresh):
//     exp_unit = unweighted_rmsnorm(hc_y[t], 1e-6)
//     p        = silu(out_down @ exp_unit)
//     for i in {0, 1}:
//       X[t][lanes[i]][d] += hc_u[t] * g_hop2_eff[i][d] * dot(out_up_t[i][*][d], p)
//   Weight layout:
//     out_down:   [out_rank][2048] FP32
//     out_up_t:   [2][out_rank][2048] FP32 (transposed from [2*2048][out_rank] at load time)
//     g_hop2_eff: [2][2048] FP32 (pre-folded as hop2_scale * tanh(g_hop2) at load time)
void hccascade_hop2_inject(const float* hc_y, const float* hc_u, const std::int32_t* active_count,
                           const float* out_down, const float* out_up_t, const float* g_hop2_eff,
                           std::int32_t lane0, std::int32_t lane1, std::int32_t T,
                           std::int32_t out_rank, float u_thresh, float* X, cudaStream_t stream);

}  // namespace qwengine::kernels
