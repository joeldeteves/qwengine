#include "kernels/hccascade/hccascade.h"

#include "core/device.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kH            = dims::kHidden;        // 2048
constexpr int kS            = dims::kStreams;       // 4
constexpr int kSH           = dims::kStreamHidden;  // 8192
constexpr int kE            = dims::kExperts;    // 256
constexpr int kTopK         = dims::kTopK;          // 8
constexpr float kRmsEps     = 1e-6f;
constexpr int kMaxRouterR   = 64;
constexpr int kMaxQueryR    = 256;
constexpr int kMaxOutR      = 128;

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float dot4_bf16_f32(uint2 xb, float4 wf) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&xb);
    const float2 f0          = __bfloat1622float2(b2[0]);
    const float2 f1          = __bfloat1622float2(b2[1]);
    float s                  = fmaf(f0.x, wf.x, 0.0f);
    s                        = fmaf(f0.y, wf.y, s);
    s                        = fmaf(f1.x, wf.z, s);
    s                        = fmaf(f1.y, wf.w, s);
    return s;
}

__device__ __forceinline__ float dot4_bf16_bf16(uint2 xb, uint2 wb) {
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xb);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wb);
    const float2 xf0         = __bfloat1622float2(x2[0]);
    const float2 xf1         = __bfloat1622float2(x2[1]);
    const float2 wf0         = __bfloat1622float2(w2[0]);
    const float2 wf1         = __bfloat1622float2(w2[1]);
    float s                  = fmaf(xf0.x, wf0.x, 0.0f);
    s                        = fmaf(xf0.y, wf0.y, s);
    s                        = fmaf(xf1.x, wf1.x, s);
    s                        = fmaf(xf1.y, wf1.y, s);
    return s;
}

// ----------------------------------------------------------------------------- Stage A: RouterRefine
// 1 CTA per token, 256 threads (8 warps).
// Phase 1: warps compute h[r] = silu(down_proj[r] . float(Xn[t])) for r in [0..rank).
// Phase 2: 256 threads each compute expert e = threadIdx.x:
//          router_logits[t][e] += max_delta * tanh((up_proj[e] . h) / max_delta).
template <int kInDim>
__global__ void router_refine_kernel(const __nv_bfloat16* __restrict__ Xn,
                                     const float* __restrict__ down_proj,
                                     const float* __restrict__ up_proj,
                                     std::int32_t rank,
                                     float max_logit_delta,
                                     float* __restrict__ router_logits,
                                     std::int32_t router_ld) {
    __shared__ float smem_h[kMaxRouterR];

    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint2* x_v = reinterpret_cast<const uint2*>(Xn + static_cast<std::size_t>(t) * kInDim);
    constexpr int kIn4 = kInDim / 4;

    for (int r = warp; r < rank; r += 8) {
        const float4* w_v =
            reinterpret_cast<const float4*>(down_proj + static_cast<std::size_t>(r) * kInDim);
        float acc = 0.0f;
        for (int i = lane; i < kIn4; i += 32) {
            acc += dot4_bf16_f32(x_v[i], w_v[i]);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            smem_h[r] = silu_f(acc);
        }
    }
    __syncthreads();

    const int e          = tid;  // 0..255
    const float* up_row  = up_proj + static_cast<std::size_t>(e) * rank;
    float pre            = 0.0f;
    for (int r = 0; r < rank; ++r) {
        pre = fmaf(up_row[r], smem_h[r], pre);
    }
    const float delta =
        (max_logit_delta > 0.0f) ? (max_logit_delta * tanhf(pre / max_logit_delta)) : pre;
    router_logits[static_cast<std::size_t>(t) * router_ld + e] += delta;
}

// ----------------------------------------------------------------------------- Stage B1: Hop2 Prep
// 1 CTA per token in the chunk, 256 threads (8 warps, 2 warps per stream).
// Computes per-stream unweighted RMSNorm(X[t][s], eps), writes hc_unit[lt][s][d],
// hc_q_base[lt][d] = 0.25 * sum_s hc_unit[lt][s][d], and hc_u[t] = sigmoid(u_gate_w . hc_unit + u_gate_b).
__global__ void hop2_norm_gate_kernel(const float* __restrict__ X,
                                      const float* __restrict__ u_gate_w,
                                      float u_gate_b,
                                      std::int32_t base_t,
                                      float* __restrict__ hc_u,
                                      float* __restrict__ scratch_unit,
                                      float* __restrict__ scratch_q_base) {
    __shared__ float smem_ss[kS][2];
    __shared__ float smem_inv_rms[kS];
    __shared__ float smem_udot[8];

    const int lt     = blockIdx.x;
    const int t      = base_t + lt;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int s      = warp >> 1;      // 0..3
    const int w_in_s = warp & 1;       // 0..1
    const int lane_s = w_in_s * 32 + lane;  // 0..63

    const float4* xs_v = reinterpret_cast<const float4*>(
        X + (static_cast<std::size_t>(t) * kS + s) * kH);
    constexpr int kH4 = kH / 4;  // 512

    float ss = 0.0f;
#pragma unroll
    for (int i = lane_s; i < kH4; i += 64) {
        const float4 v = xs_v[i];
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) {
        smem_ss[s][w_in_s] = ss;
    }
    __syncthreads();

    if (tid < kS) {
        const float mean_sq = (smem_ss[tid][0] + smem_ss[tid][1]) * (1.0f / static_cast<float>(kH));
        smem_inv_rms[tid]   = rsqrtf(mean_sq + kRmsEps);
    }
    __syncthreads();

    const float inv_rms = smem_inv_rms[s];
    float4* unit_v      = reinterpret_cast<float4*>(
        scratch_unit + (static_cast<std::size_t>(lt) * kS + s) * kH);
    const float4* ug_v  = reinterpret_cast<const float4*>(u_gate_w + static_cast<std::size_t>(s) * kH);

    float udot = 0.0f;
#pragma unroll
    for (int i = lane_s; i < kH4; i += 64) {
        const float4 v = xs_v[i];
        const float4 u = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
        unit_v[i]      = u;
        const float4 w = ug_v[i];
        udot           = fmaf(u.x, w.x, udot);
        udot           = fmaf(u.y, w.y, udot);
        udot           = fmaf(u.z, w.z, udot);
        udot           = fmaf(u.w, w.w, udot);
    }
    udot = warp_sum(udot);
    if (lane == 0) {
        smem_udot[warp] = udot;
    }
    __syncthreads();

    if (tid == 0) {
        float total = u_gate_b;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += smem_udot[w];
        hc_u[t] = sigmoid_f(total);
    }

    // Compute q_base[lt][d] = 0.25 * sum_{s=0..3} unit[lt][s][d].
    const float4* u0 = reinterpret_cast<const float4*>(scratch_unit + (static_cast<std::size_t>(lt) * kS + 0) * kH);
    const float4* u1 = reinterpret_cast<const float4*>(scratch_unit + (static_cast<std::size_t>(lt) * kS + 1) * kH);
    const float4* u2 = reinterpret_cast<const float4*>(scratch_unit + (static_cast<std::size_t>(lt) * kS + 2) * kH);
    const float4* u3 = reinterpret_cast<const float4*>(scratch_unit + (static_cast<std::size_t>(lt) * kS + 3) * kH);
    float4* qb       = reinterpret_cast<float4*>(scratch_q_base + static_cast<std::size_t>(lt) * kH);
#pragma unroll
    for (int i = tid; i < kH4; i += 256) {
        const float4 a = u0[i];
        const float4 b = u1[i];
        const float4 c = u2[i];
        const float4 d = u3[i];
        qb[i] = make_float4(0.25f * (a.x + b.x + c.x + d.x),
                            0.25f * (a.y + b.y + c.y + d.y),
                            0.25f * (a.z + b.z + c.z + d.z),
                            0.25f * (a.w + b.w + c.w + d.w));
    }
}

// Counts active tokens across all T tokens when T > kHcCascadePrepChunk.
__global__ void hop2_count_active_kernel(const float* __restrict__ hc_u,
                                         std::int32_t T,
                                         float u_thresh,
                                         std::int32_t* __restrict__ active_count) {
    __shared__ std::int32_t smem_cnt[8];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    std::int32_t cnt = 0;
    for (int t = tid; t < T; t += 256) {
        if (u_thresh <= 0.0f || hc_u[t] >= u_thresh) {
            ++cnt;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        cnt += __shfl_down_sync(0xffffffffu, cnt, off);
    }
    if (lane == 0) smem_cnt[warp] = cnt;
    __syncthreads();
    if (tid == 0) {
        std::int32_t total = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += smem_cnt[w];
        *active_count = total;
    }
}

// Computes mid[lt][r] = silu(query_down[r] . scratch_unit[lt]) for active tokens.
// Grid: (ceil(query_rank / 8), chunk_T), block: 256 (1 warp per row).
// When `write_active_count` is true (T <= kHcCascadePrepChunk), CTA (0, 0) also writes *active_count.
__global__ void hop2_qdown_kernel(const float* __restrict__ scratch_unit,
                                  const float* __restrict__ query_down,
                                  const float* __restrict__ hc_u,
                                  std::int32_t base_t,
                                  std::int32_t total_T,
                                  std::int32_t query_rank,
                                  float u_thresh,
                                  bool write_active_count,
                                  std::int32_t* __restrict__ active_count,
                                  float* __restrict__ scratch_mid) {
    const int lt   = blockIdx.y;
    const int t    = base_t + lt;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (write_active_count && blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
        std::int32_t cnt = 0;
        for (int i = 0; i < total_T; ++i) {
            if (u_thresh <= 0.0f || hc_u[i] >= u_thresh) ++cnt;
        }
        *active_count = cnt;
    }

    if (u_thresh > 0.0f && hc_u[t] < u_thresh) return;

    const int r = blockIdx.x * 8 + warp;
    if (r >= query_rank) return;

    const float4* u_v =
        reinterpret_cast<const float4*>(scratch_unit + static_cast<std::size_t>(lt) * kSH);
    const float4* w_v =
        reinterpret_cast<const float4*>(query_down + static_cast<std::size_t>(r) * kSH);
    constexpr int kSH4 = kSH / 4;  // 2048

    float acc = 0.0f;
    for (int i = lane; i < kSH4; i += 32) {
        const float4 u = u_v[i];
        const float4 w = w_v[i];
        acc = fmaf(u.x, w.x, acc);
        acc = fmaf(u.y, w.y, acc);
        acc = fmaf(u.z, w.z, acc);
        acc = fmaf(u.w, w.w, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        scratch_mid[static_cast<std::size_t>(lt) * query_rank + r] = silu_f(acc);
    }
}

// Computes hc_q[t][d] = bf16(scratch_q_base[lt][d] + sum_r query_up_t[r][d] * scratch_mid[lt][r]).
// Grid: (8, chunk_T), block: 256 (8 * 256 = 2048).
__global__ void hop2_qup_kernel(const float* __restrict__ scratch_q_base,
                                const float* __restrict__ scratch_mid,
                                const float* __restrict__ query_up_t,
                                const float* __restrict__ hc_u,
                                std::int32_t base_t,
                                std::int32_t query_rank,
                                float u_thresh,
                                __nv_bfloat16* __restrict__ hc_q) {
    __shared__ float smem_mid[kMaxQueryR];

    const int lt  = blockIdx.y;
    const int t   = base_t + lt;
    const int tid = threadIdx.x;

    if (u_thresh > 0.0f && hc_u[t] < u_thresh) return;

    const float* mid_row = scratch_mid + static_cast<std::size_t>(lt) * query_rank;
    for (int r = tid; r < query_rank; r += 256) {
        smem_mid[r] = mid_row[r];
    }
    __syncthreads();

    const int d = blockIdx.x * 256 + tid;
    float acc   = scratch_q_base[static_cast<std::size_t>(lt) * kH + d];
    for (int r = 0; r < query_rank; ++r) {
        acc = fmaf(query_up_t[static_cast<std::size_t>(r) * kH + d], smem_mid[r], acc);
    }
    hc_q[static_cast<std::size_t>(t) * kH + d] = __float2bfloat16_rn(acc);
}

// ----------------------------------------------------------------------------- Stage B2: Hop2 Route
// Fused base_router_bf16 @ hc_q + bounded router_delta + deterministic softmax/top-8/renorm.
// 1 CTA per token, 256 threads (8 warps).
__global__ void hop2_route_decode_kernel(const __nv_bfloat16* __restrict__ hc_q,
                                         const __nv_bfloat16* __restrict__ base_router_bf16,
                                         const float* __restrict__ delta_down,
                                         const float* __restrict__ delta_up,
                                         const float* __restrict__ hc_u,
                                         const std::int32_t* __restrict__ active_count,
                                         std::int32_t rank,
                                         float max_logit_delta,
                                         float u_thresh,
                                         std::int32_t* __restrict__ idx,
                                         float* __restrict__ wts) {
    if (active_count != nullptr && *active_count == 0) return;

    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (u_thresh > 0.0f && hc_u[t] < u_thresh) {
        if (tid < kTopK) {
            idx[static_cast<std::size_t>(t) * kTopK + tid] = -1;
            wts[static_cast<std::size_t>(t) * kTopK + tid] = 0.0f;
        }
        return;
    }

    __shared__ float smem_hr[kMaxRouterR];
    __shared__ float smem_logits[kE];

    const uint2* q_v = reinterpret_cast<const uint2*>(hc_q + static_cast<std::size_t>(t) * kH);
    constexpr int kH4 = kH / 4;  // 512

    // Phase 1: h_r[r] = silu(delta_down[r] . float(hc_q[t])).
    for (int r = warp; r < rank; r += 8) {
        const float4* w_v =
            reinterpret_cast<const float4*>(delta_down + static_cast<std::size_t>(r) * kH);
        float acc = 0.0f;
        for (int i = lane; i < kH4; i += 32) {
            acc += dot4_bf16_f32(q_v[i], w_v[i]);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            smem_hr[r] = silu_f(acc);
        }
    }
    __syncthreads();

    // Phase 2: base_router_bf16[e] . hc_q[t] + bounded delta_up[e] . smem_hr.
    // 8 warps cover 256 experts (32 experts per warp, 1 warp per expert dot product).
    for (int e = warp; e < kE; e += 8) {
        const uint2* br_v =
            reinterpret_cast<const uint2*>(base_router_bf16 + static_cast<std::size_t>(e) * kH);
        float base_acc = 0.0f;
        for (int i = lane; i < kH4; i += 32) {
            base_acc += dot4_bf16_bf16(q_v[i], br_v[i]);
        }
        base_acc = warp_sum(base_acc);
        if (lane == 0) {
            const float* du = delta_up + static_cast<std::size_t>(e) * rank;
            float pre       = 0.0f;
            for (int r = 0; r < rank; ++r) {
                pre = fmaf(du[r], smem_hr[r], pre);
            }
            const float delta =
                (max_logit_delta > 0.0f) ? (max_logit_delta * tanhf(pre / max_logit_delta)) : pre;
            smem_logits[e] = base_acc + delta;
        }
    }
    __syncthreads();

    // Phase 3: deterministic softmax + top-8 + renormalize (exact match to moe_route_decode).
    if (warp == 0) {
        float v[8];
        float tmax = -1e30f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = smem_logits[j * 32 + lane];
            tmax = fmaxf(tmax, v[j]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
        }
        float tsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = expf(v[j] - tmax);
            tsum += v[j];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tsum += __shfl_xor_sync(0xffffffffu, tsum, off);
        }
        const float inv = 1.0f / tsum;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] *= inv;
        }

        int top_idx[kTopK];
        float top_val[kTopK];
        float wsum = 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float bv = -1.0f;
            int bi   = kE;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int e = j * 32 + lane;
                if (v[j] > bv || (v[j] == bv && e < bi)) {
                    bv = v[j];
                    bi = e;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi   = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            top_idx[k] = bi;
            top_val[k] = bv;
            wsum += bv;
            if ((bi & 31) == lane) {
                v[bi >> 5] = -2.0f;
            }
        }

        if (lane < kTopK) {
            const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
            idx[static_cast<std::size_t>(t) * kTopK + lane] = top_idx[lane];
            wts[static_cast<std::size_t>(t) * kTopK + lane] = top_val[lane] * inv_w;
        }
    }
}

// ----------------------------------------------------------------------------- Stage B4: Hop2 Inject
// 1 CTA per token, 256 threads (8 warps).
__global__ void hop2_inject_kernel(const float* __restrict__ hc_y,
                                   const float* __restrict__ hc_u,
                                   const std::int32_t* __restrict__ active_count,
                                   const float* __restrict__ out_down,
                                   const float* __restrict__ out_up_t,
                                   const float* __restrict__ g_hop2_eff,
                                   std::int32_t lane0,
                                   std::int32_t lane1,
                                   std::int32_t out_rank,
                                   float u_thresh,
                                   float* __restrict__ X) {
    if (active_count != nullptr && *active_count == 0) return;

    const int t   = blockIdx.x;
    const float u = hc_u[t];
    if (u_thresh > 0.0f && u < u_thresh) return;

    __shared__ float smem_ss[8];
    __shared__ float smem_inv_rms;
    __shared__ alignas(16) float smem_unit[kH];
    __shared__ float smem_p[kMaxOutR];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float4* y_v = reinterpret_cast<const float4*>(hc_y + static_cast<std::size_t>(t) * kH);
    constexpr int kH4 = kH / 4;  // 512

    float ss = 0.0f;
#pragma unroll
    for (int i = tid; i < kH4; i += 256) {
        const float4 v = y_v[i];
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) smem_ss[warp] = ss;
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += smem_ss[w];
        smem_inv_rms = rsqrtf(total * (1.0f / static_cast<float>(kH)) + kRmsEps);
    }
    __syncthreads();

    const float inv_rms = smem_inv_rms;
    float4* unit_v      = reinterpret_cast<float4*>(smem_unit);
#pragma unroll
    for (int i = tid; i < kH4; i += 256) {
        const float4 v = y_v[i];
        unit_v[i]      = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
    }
    __syncthreads();

    // p[r] = silu(out_down[r] . smem_unit)
    for (int r = warp; r < out_rank; r += 8) {
        const float4* w_v =
            reinterpret_cast<const float4*>(out_down + static_cast<std::size_t>(r) * kH);
        float acc = 0.0f;
        for (int i = lane; i < kH4; i += 32) {
            const float4 uv = unit_v[i];
            const float4 wv = w_v[i];
            acc = fmaf(uv.x, wv.x, acc);
            acc = fmaf(uv.y, wv.y, acc);
            acc = fmaf(uv.z, wv.z, acc);
            acc = fmaf(uv.w, wv.w, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            smem_p[r] = silu_f(acc);
        }
    }
    __syncthreads();

    // Write X[t][lanes[i]][d] += u * g_hop2_eff[i][d] * (out_up_t[i] . smem_p)
    const int lanes[2] = {lane0, lane1};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float* x_lane      = X + (static_cast<std::size_t>(t) * kS + lanes[i]) * kH;
        const float* g_row = g_hop2_eff + static_cast<std::size_t>(i) * kH;
        const float* up_i  = out_up_t + static_cast<std::size_t>(i) * out_rank * kH;
        for (int d = tid; d < kH; d += 256) {
            float delta = 0.0f;
            for (int r = 0; r < out_rank; ++r) {
                delta = fmaf(up_i[static_cast<std::size_t>(r) * kH + d], smem_p[r], delta);
            }
            x_lane[d] = fmaf(u * g_row[d], delta, x_lane[d]);
        }
    }
}

}  // namespace

void hccascade_router_refine(const __nv_bfloat16* Xn, const float* down_proj, const float* up_proj,
                             std::int32_t T, std::int32_t rank, float max_logit_delta,
                             float* router_logits, std::int32_t router_ld, cudaStream_t stream) {
    if (T <= 0) return;
    if (rank <= 0 || rank > kMaxRouterR) {
        throw std::invalid_argument("hccascade_router_refine: invalid rank");
    }
    router_refine_kernel<kSH><<<T, 256, 0, stream>>>(Xn, down_proj, up_proj, rank, max_logit_delta,
                                                     router_logits, router_ld);
    CUDA_CHECK(cudaGetLastError());
}

void hccascade_hop2_prep(const float* X, const float* u_gate_w, float u_gate_b,
                         const float* query_down, const float* query_up_t, std::int32_t T,
                         std::int32_t query_rank, float u_thresh, float* hc_u,
                         std::int32_t* active_count, float* scratch_unit, float* scratch_q_base,
                         float* scratch_mid, __nv_bfloat16* hc_q, cudaStream_t stream) {
    if (T <= 0) return;
    if (query_rank <= 0 || query_rank > kMaxQueryR) {
        throw std::invalid_argument("hccascade_hop2_prep: invalid query_rank");
    }
    const bool single_chunk = (T <= kHcCascadePrepChunk);
    const int qdown_blocks  = (query_rank + 7) / 8;

    for (std::int32_t base_t = 0; base_t < T; base_t += kHcCascadePrepChunk) {
        const std::int32_t chunk = (T - base_t < kHcCascadePrepChunk) ? (T - base_t)
                                                                      : kHcCascadePrepChunk;
        hop2_norm_gate_kernel<<<chunk, 256, 0, stream>>>(
            X, u_gate_w, u_gate_b, base_t, hc_u, scratch_unit, scratch_q_base);
        CUDA_CHECK(cudaGetLastError());

        hop2_qdown_kernel<<<dim3(qdown_blocks, chunk), 256, 0, stream>>>(
            scratch_unit, query_down, hc_u, base_t, T, query_rank, u_thresh,
            /*write_active_count=*/single_chunk && (active_count != nullptr), active_count,
            scratch_mid);
        CUDA_CHECK(cudaGetLastError());

        hop2_qup_kernel<<<dim3(8, chunk), 256, 0, stream>>>(
            scratch_q_base, scratch_mid, query_up_t, hc_u, base_t, query_rank, u_thresh, hc_q);
        CUDA_CHECK(cudaGetLastError());
    }

    if (!single_chunk && active_count != nullptr) {
        hop2_count_active_kernel<<<1, 256, 0, stream>>>(hc_u, T, u_thresh, active_count);
        CUDA_CHECK(cudaGetLastError());
    }
}

void hccascade_hop2_route_decode(const __nv_bfloat16* hc_q, const __nv_bfloat16* base_router_bf16,
                                 const float* delta_down, const float* delta_up, const float* hc_u,
                                 const std::int32_t* active_count, std::int32_t T,
                                 std::int32_t rank, float max_logit_delta, float u_thresh,
                                 std::int32_t* idx, float* wts, cudaStream_t stream) {
    if (T <= 0) return;
    if (rank <= 0 || rank > kMaxRouterR) {
        throw std::invalid_argument("hccascade_hop2_route_decode: invalid rank");
    }
    hop2_route_decode_kernel<<<T, 256, 0, stream>>>(hc_q, base_router_bf16, delta_down, delta_up,
                                                    hc_u, active_count, rank, max_logit_delta,
                                                    u_thresh, idx, wts);
    CUDA_CHECK(cudaGetLastError());
}

void hccascade_hop2_router_delta_add(const __nv_bfloat16* hc_q, const float* delta_down,
                                     const float* delta_up, std::int32_t T, std::int32_t rank,
                                     float max_logit_delta, float* router_logits,
                                     std::int32_t router_ld, cudaStream_t stream) {
    if (T <= 0) return;
    if (rank <= 0 || rank > kMaxRouterR) {
        throw std::invalid_argument("hccascade_hop2_router_delta_add: invalid rank");
    }
    router_refine_kernel<kH><<<T, 256, 0, stream>>>(hc_q, delta_down, delta_up, rank,
                                                    max_logit_delta, router_logits, router_ld);
    CUDA_CHECK(cudaGetLastError());
}

void hccascade_hop2_inject(const float* hc_y, const float* hc_u, const std::int32_t* active_count,
                           const float* out_down, const float* out_up_t, const float* g_hop2_eff,
                           std::int32_t lane0, std::int32_t lane1, std::int32_t T,
                           std::int32_t out_rank, float u_thresh, float* X, cudaStream_t stream) {
    if (T <= 0) return;
    if (out_rank <= 0 || out_rank > kMaxOutR) {
        throw std::invalid_argument("hccascade_hop2_inject: invalid out_rank");
    }
    hop2_inject_kernel<<<T, 256, 0, stream>>>(hc_y, hc_u, active_count, out_down, out_up_t,
                                              g_hop2_eff, lane0, lane1, out_rank, u_thresh, X);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
