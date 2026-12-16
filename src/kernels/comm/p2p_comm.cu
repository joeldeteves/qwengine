#include "kernels/comm/p2p_comm.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

constexpr int kArThreads         = 128;
constexpr int kArLargeThreads    = 256;
constexpr std::int32_t kPushMaxT = 64;

// Both n4 = T * 512 (FP32 float4s) and n8 = T * 256 (BF16 uint4s) are exact multiples of 8 and 16.
// Single-flag atomic arrive allows choosing 8 CTAs at T=1 (lower fence overhead) and 16 CTAs at T>=2
// (more SMs for both PCIe posted-write burst and local 4-stream GR residual RMW) while sharing a
// single monotonic sequence counter and double-buffered recv parity `seq & 1`.
// For T > kPushMaxT (prefill chunks where partial exceeds L2 cache), we use a 1-pass pull kernel
// with the same single-flag barrier to avoid L2 thrashing and save 63 MiB/GPU of recv VRAM.
int choose_push_ctas(std::int32_t T) { return (T <= 1) ? 8 : 16; }

__device__ __forceinline__ void st_release_sys(std::uint32_t* p, std::uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ std::uint32_t ld_acquire_sys(const std::uint32_t* p) {
    std::uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float4 ld_cg_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_cg_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// Per-CTA P2P barrier (used by P2pComm::barrier).
__device__ __forceinline__ void p2p_cta_barrier(std::uint32_t* local_flags,
                                                std::uint32_t* peer_flags,
                                                std::uint32_t* seq_counters) {
    const int cta = blockIdx.x;
    if (threadIdx.x == 0) {
        const std::uint32_t seq = seq_counters[cta] + 1u;
        seq_counters[cta]       = seq;
        __threadfence_system();
        st_release_sys(peer_flags + cta, seq);
        while (ld_acquire_sys(local_flags + cta) < seq) {
        }
    }
    __syncthreads();
}

// Single-flag multi-CTA P2P handoff after every CTA has written its slice to peer VRAM:
// 1. Each CTA flushes its own posted P2P writes to system visibility via __threadfence_system().
// 2. Local L2 atomicAdd counts arriving CTAs; the last CTA resets arrive, advances ar_seq, and
//    emits ONE st.release.sys flag TLP to the peer GPU.
// 3. Every CTA waits for peer's single local flag >= seq via ld.acquire.sys.
__device__ __forceinline__ void p2p_push_1flag_sync(std::uint32_t seq,
                                                    std::uint32_t* local_flag,
                                                    std::uint32_t* peer_flag,
                                                    std::uint32_t* seq_scalar,
                                                    std::uint32_t* arrive_counter) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const std::uint32_t done = atomicAdd(arrive_counter, 1u) + 1u;
        if (done == static_cast<std::uint32_t>(gridDim.x)) {
            *arrive_counter = 0u;
            *seq_scalar     = seq;
            st_release_sys(peer_flag, seq);
        }
        while (ld_acquire_sys(local_flag) < seq) {
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void gr_write_f4(float* __restrict__ X, int t, int d,
                                            const float4& inj4, const float4& y) {
    const std::size_t base = static_cast<std::size_t>(t) * 4 * dims::kHidden + d;
    const float w[4]       = {inj4.x, inj4.y, inj4.z, inj4.w};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float4* dst =
            reinterpret_cast<float4*>(X + base + static_cast<std::size_t>(s) * dims::kHidden);
        float4 cur = *dst;
        cur.x += w[s] * y.x;
        cur.y += w[s] * y.y;
        cur.z += w[s] * y.z;
        cur.w += w[s] * y.w;
        *dst = cur;
    }
}

// Posted-write (push) FP32 AllReduce + fused 4-stream GR residual write with single-flag sync.
// Bit-exact vs pull FP32 AllReduce: fixed partial[0] + partial[1] order on both ranks.
__global__ void p2p_ar_gr_write_push_f32_kernel(const float* __restrict__ local_partial,
                                                float* __restrict__ peer_recv0,
                                                float* __restrict__ peer_recv1,
                                                const float* __restrict__ local_recv0,
                                                const float* __restrict__ local_recv1,
                                                const float* __restrict__ inj,
                                                float* __restrict__ X,
                                                std::uint32_t* __restrict__ local_flag,
                                                std::uint32_t* __restrict__ peer_flag,
                                                std::uint32_t* __restrict__ seq_scalar,
                                                std::uint32_t* __restrict__ arrive_counter,
                                                std::int32_t T,
                                                int rank) {
    __shared__ std::uint32_t s_seq;
    if (threadIdx.x == 0) {
        s_seq = *seq_scalar + 1u;
    }
    __syncthreads();
    const std::uint32_t seq = s_seq;
    const int parity        = static_cast<int>(seq & 1u);

    const float4* __restrict__ loc_v = reinterpret_cast<const float4*>(local_partial);
    float4* __restrict__ dst_peer_v  = reinterpret_cast<float4*>(parity ? peer_recv1 : peer_recv0);
    const float4* __restrict__ src_loc_recv_v =
        reinterpret_cast<const float4*>(parity ? local_recv1 : local_recv0);
    const float4* __restrict__ inj_v = reinterpret_cast<const float4*>(inj);

    const int n4    = T * (dims::kHidden / 4);
    const int slice = n4 / static_cast<int>(gridDim.x);
    const int start = static_cast<int>(blockIdx.x) * slice;
    const int end   = start + slice;

    // Fast register-cached paths for decode/verify T <= 16:
    // At T=1 (8 CTAs, 128 thr): slice=64 -> <= 1 float4/thread.
    // At T=2..8 (16 CTAs, 128 thr): slice=64..256 -> <= 2 float4s/thread.
    // At T=9..16 (16 CTAs, 128 thr): slice=288..512 -> <= 4 float4s/thread.
    if (T <= 8) {
        float4 cached[2];
        int count = 0;
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = start + iter * kArThreads + threadIdx.x;
            if (idx < end) {
                const float4 v  = loc_v[idx];
                cached[iter]    = v;
                dst_peer_v[idx] = v;
                ++count;
            }
        }
        p2p_push_1flag_sync(seq, local_flag, peer_flag, seq_scalar, arrive_counter);
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            if (iter < count) {
                const int idx    = start + iter * kArThreads + threadIdx.x;
                const float4 pr  = ld_cg_f4(src_loc_recv_v + idx);
                const float4 loc = cached[iter];
                const float4 a   = (rank == 0) ? loc : pr;
                const float4 b   = (rank == 0) ? pr : loc;
                const float4 y   = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
                const int t      = idx >> 9;
                const int d      = (idx & 511) << 2;
                gr_write_f4(X, t, d, inj_v[t], y);
            }
        }
    } else if (T <= 16) {
        float4 cached[4];
        int count = 0;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = start + iter * kArThreads + threadIdx.x;
            if (idx < end) {
                const float4 v  = loc_v[idx];
                cached[iter]    = v;
                dst_peer_v[idx] = v;
                ++count;
            }
        }
        p2p_push_1flag_sync(seq, local_flag, peer_flag, seq_scalar, arrive_counter);
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            if (iter < count) {
                const int idx    = start + iter * kArThreads + threadIdx.x;
                const float4 pr  = ld_cg_f4(src_loc_recv_v + idx);
                const float4 loc = cached[iter];
                const float4 a   = (rank == 0) ? loc : pr;
                const float4 b   = (rank == 0) ? pr : loc;
                const float4 y   = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
                const int t      = idx >> 9;
                const int d      = (idx & 511) << 2;
                gr_write_f4(X, t, d, inj_v[t], y);
            }
        }
    } else {
        for (int idx = start + threadIdx.x; idx < end; idx += kArThreads) {
            dst_peer_v[idx] = loc_v[idx];
        }
        p2p_push_1flag_sync(seq, local_flag, peer_flag, seq_scalar, arrive_counter);
        for (int idx = start + threadIdx.x; idx < end; idx += kArThreads) {
            const float4 loc = loc_v[idx];
            const float4 pr  = ld_cg_f4(src_loc_recv_v + idx);
            const float4 a   = (rank == 0) ? loc : pr;
            const float4 b   = (rank == 0) ? pr : loc;
            const float4 y   = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            const int t      = idx >> 9;
            const int d      = (idx & 511) << 2;
            gr_write_f4(X, t, d, inj_v[t], y);
        }
    }
}

__global__ void p2p_ar_gr_write_push_bf16_kernel(const __nv_bfloat16* __restrict__ local_partial,
                                                 __nv_bfloat16* __restrict__ peer_recv0,
                                                 __nv_bfloat16* __restrict__ peer_recv1,
                                                 const __nv_bfloat16* __restrict__ local_recv0,
                                                 const __nv_bfloat16* __restrict__ local_recv1,
                                                 const float* __restrict__ inj,
                                                 float* __restrict__ X,
                                                 std::uint32_t* __restrict__ local_flag,
                                                 std::uint32_t* __restrict__ peer_flag,
                                                 std::uint32_t* __restrict__ seq_scalar,
                                                 std::uint32_t* __restrict__ arrive_counter,
                                                 std::int32_t T,
                                                 int rank) {
    __shared__ std::uint32_t s_seq;
    if (threadIdx.x == 0) {
        s_seq = *seq_scalar + 1u;
    }
    __syncthreads();
    const std::uint32_t seq = s_seq;
    const int parity        = static_cast<int>(seq & 1u);

    const uint4* __restrict__ loc_v = reinterpret_cast<const uint4*>(local_partial);
    uint4* __restrict__ dst_peer_v  = reinterpret_cast<uint4*>(parity ? peer_recv1 : peer_recv0);
    const uint4* __restrict__ src_loc_recv_v =
        reinterpret_cast<const uint4*>(parity ? local_recv1 : local_recv0);
    const float4* __restrict__ inj_v = reinterpret_cast<const float4*>(inj);

    const int n8    = T * (dims::kHidden / 8);
    const int slice = n8 / static_cast<int>(gridDim.x);
    const int start = static_cast<int>(blockIdx.x) * slice;
    const int end   = start + slice;

    for (int idx = start + threadIdx.x; idx < end; idx += kArThreads) {
        dst_peer_v[idx] = loc_v[idx];
    }
    p2p_push_1flag_sync(seq, local_flag, peer_flag, seq_scalar, arrive_counter);

    for (int idx = start + threadIdx.x; idx < end; idx += kArThreads) {
        const uint4 loc          = loc_v[idx];
        const uint4 pr           = ld_cg_u4(src_loc_recv_v + idx);
        const uint4 ua           = (rank == 0) ? loc : pr;
        const uint4 ub           = (rank == 0) ? pr : loc;
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&ua);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ub);
        float yv[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 fa = __bfloat1622float2(a2[k]);
            const float2 fb = __bfloat1622float2(b2[k]);
            yv[2 * k]       = fa.x + fb.x;
            yv[2 * k + 1]   = fa.y + fb.y;
        }
        const int t     = idx >> 8;
        const int d     = (idx & 255) << 3;
        const float4 it = inj_v[t];
        gr_write_f4(X, t, d, it, make_float4(yv[0], yv[1], yv[2], yv[3]));
        gr_write_f4(X, t, d + 4, it, make_float4(yv[4], yv[5], yv[6], yv[7]));
    }
}

__global__ void p2p_ar_sum_push_f32_kernel(const float* __restrict__ local_partial,
                                           float* __restrict__ peer_recv0,
                                           float* __restrict__ peer_recv1,
                                           const float* __restrict__ local_recv0,
                                           const float* __restrict__ local_recv1,
                                           float* __restrict__ out,
                                           std::uint32_t* __restrict__ local_flag,
                                           std::uint32_t* __restrict__ peer_flag,
                                           std::uint32_t* __restrict__ seq_scalar,
                                           std::uint32_t* __restrict__ arrive_counter,
                                           std::int32_t T,
                                           int rank,
                                           const std::int32_t* __restrict__ active_count) {
    if (active_count != nullptr && *active_count == 0) return;
    __shared__ std::uint32_t s_seq;
    if (threadIdx.x == 0) {
        s_seq = *seq_scalar + 1u;
    }
    __syncthreads();
    const std::uint32_t seq = s_seq;
    const int parity        = static_cast<int>(seq & 1u);

    const float4* __restrict__ loc_v = reinterpret_cast<const float4*>(local_partial);
    float4* __restrict__ dst_peer_v  = reinterpret_cast<float4*>(parity ? peer_recv1 : peer_recv0);
    const float4* __restrict__ src_loc_recv_v =
        reinterpret_cast<const float4*>(parity ? local_recv1 : local_recv0);
    float4* __restrict__ ov = reinterpret_cast<float4*>(out);

    const int n4    = T * (dims::kHidden / 4);
    const int slice = n4 / static_cast<int>(gridDim.x);
    const int start = static_cast<int>(blockIdx.x) * slice;
    const int end   = start + slice;

    for (int idx = start + threadIdx.x; idx < end; idx += kArThreads) {
        dst_peer_v[idx] = loc_v[idx];
    }
    p2p_push_1flag_sync(seq, local_flag, peer_flag, seq_scalar, arrive_counter);

    for (int idx = start + threadIdx.x; idx < end; idx += kArThreads) {
        const float4 loc = loc_v[idx];
        const float4 pr  = ld_cg_f4(src_loc_recv_v + idx);
        const float4 a   = (rank == 0) ? loc : pr;
        const float4 b   = (rank == 0) ? pr : loc;
        ov[idx]          = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

// Large-T (prefill, T > kPushMaxT) 1-pass pull kernels using the same single-flag barrier.
template <typename TPartial>
__global__ void p2p_ar_gr_write_pull_large_kernel(const TPartial* __restrict__ p0,
                                                  const TPartial* __restrict__ p1,
                                                  const float* __restrict__ inj,
                                                  float* __restrict__ X,
                                                  std::uint32_t* __restrict__ local_flag,
                                                  std::uint32_t* __restrict__ peer_flag,
                                                  std::uint32_t* __restrict__ seq_scalar,
                                                  std::uint32_t* __restrict__ arrive_counter,
                                                  std::int32_t T) {
    __shared__ std::uint32_t s_seq;
    if (threadIdx.x == 0) {
        s_seq = *seq_scalar + 1u;
    }
    __syncthreads();
    p2p_push_1flag_sync(s_seq, local_flag, peer_flag, seq_scalar, arrive_counter);

    const float4* __restrict__ inj_v = reinterpret_cast<const float4*>(inj);
    const int stride                 = gridDim.x * blockDim.x;
    const int tid_glb                = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (std::is_same_v<TPartial, float>) {
        const int n4      = T * (dims::kHidden / 4);
        const float4* p0v = reinterpret_cast<const float4*>(p0);
        const float4* p1v = reinterpret_cast<const float4*>(p1);
        for (int idx = tid_glb; idx < n4; idx += stride) {
            const float4 a = p0v[idx];
            const float4 b = p1v[idx];
            const float4 y = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            const int t    = idx >> 9;
            const int d    = (idx & 511) << 2;
            gr_write_f4(X, t, d, inj_v[t], y);
        }
    } else {
        const int n8     = T * (dims::kHidden / 8);
        const uint4* p0v = reinterpret_cast<const uint4*>(p0);
        const uint4* p1v = reinterpret_cast<const uint4*>(p1);
        for (int idx = tid_glb; idx < n8; idx += stride) {
            const uint4 ua           = p0v[idx];
            const uint4 ub           = p1v[idx];
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&ua);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ub);
            float yv[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fa = __bfloat1622float2(a2[k]);
                const float2 fb = __bfloat1622float2(b2[k]);
                yv[2 * k]       = fa.x + fb.x;
                yv[2 * k + 1]   = fa.y + fb.y;
            }
            const int t     = idx >> 8;
            const int d     = (idx & 255) << 3;
            const float4 it = inj_v[t];
            gr_write_f4(X, t, d, it, make_float4(yv[0], yv[1], yv[2], yv[3]));
            gr_write_f4(X, t, d + 4, it, make_float4(yv[4], yv[5], yv[6], yv[7]));
        }
    }
}

__global__ void p2p_ar_sum_pull_large_f32_kernel(const float* __restrict__ p0,
                                                 const float* __restrict__ p1,
                                                 float* __restrict__ out,
                                                 std::uint32_t* __restrict__ local_flag,
                                                 std::uint32_t* __restrict__ peer_flag,
                                                 std::uint32_t* __restrict__ seq_scalar,
                                                 std::uint32_t* __restrict__ arrive_counter,
                                                 std::int32_t T,
                                                 const std::int32_t* __restrict__ active_count) {
    if (active_count != nullptr && *active_count == 0) return;
    __shared__ std::uint32_t s_seq;
    if (threadIdx.x == 0) {
        s_seq = *seq_scalar + 1u;
    }
    __syncthreads();
    p2p_push_1flag_sync(s_seq, local_flag, peer_flag, seq_scalar, arrive_counter);

    const int n4      = T * (dims::kHidden / 4);
    const int stride  = gridDim.x * blockDim.x;
    const int tid_glb = blockIdx.x * blockDim.x + threadIdx.x;
    const float4* p0v = reinterpret_cast<const float4*>(p0);
    const float4* p1v = reinterpret_cast<const float4*>(p1);
    float4* ov        = reinterpret_cast<float4*>(out);
    for (int idx = tid_glb; idx < n4; idx += stride) {
        const float4 a = p0v[idx];
        const float4 b = p1v[idx];
        ov[idx]        = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

__global__ void p2p_ar_sum_push_bf16_kernel(const __nv_bfloat16* __restrict__ local_partial,
                                            __nv_bfloat16* __restrict__ peer_recv0,
                                            __nv_bfloat16* __restrict__ peer_recv1,
                                            const __nv_bfloat16* __restrict__ local_recv0,
                                            const __nv_bfloat16* __restrict__ local_recv1,
                                            __nv_bfloat16* __restrict__ out,
                                            std::uint32_t* __restrict__ local_flag,
                                            std::uint32_t* __restrict__ peer_flag,
                                            std::uint32_t* __restrict__ seq_scalar,
                                            std::uint32_t* __restrict__ arrive_counter,
                                            std::int32_t T,
                                            int rank) {
    __shared__ std::uint32_t s_seq;
    if (threadIdx.x == 0) {
        s_seq = *seq_scalar + 1u;
    }
    __syncthreads();
    const std::uint32_t seq = s_seq;
    const int parity        = static_cast<int>(seq & 1u);

    const uint4* __restrict__ loc_v = reinterpret_cast<const uint4*>(local_partial);
    uint4* __restrict__ dst_peer_v  = reinterpret_cast<uint4*>(parity ? peer_recv1 : peer_recv0);
    const uint4* __restrict__ src_loc_recv_v =
        reinterpret_cast<const uint4*>(parity ? local_recv1 : local_recv0);
    uint4* __restrict__ out_v = reinterpret_cast<uint4*>(out);

    const int n8    = T * (dims::kHidden / 8);
    const int slice = n8 / static_cast<int>(gridDim.x);
    const int start = static_cast<int>(blockIdx.x) * slice;
    const int end   = start + slice;

    auto add_u4 = [rank](const uint4& loc, const uint4& pr) -> uint4 {
        const uint4 ua           = (rank == 0) ? loc : pr;
        const uint4 ub           = (rank == 0) ? pr : loc;
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&ua);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ub);
        uint4 ov;
        auto* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 fa = __bfloat1622float2(a2[k]);
            const float2 fb = __bfloat1622float2(b2[k]);
            o2[k]           = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
        }
        return ov;
    };

    if (slice <= 2 * kArThreads) {
        uint4 cached[2];
        int count = 0;
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = start + iter * kArThreads + static_cast<int>(threadIdx.x);
            if (idx < end) {
                const uint4 v   = loc_v[idx];
                cached[iter]    = v;
                dst_peer_v[idx] = v;
                ++count;
            }
        }
        p2p_push_1flag_sync(seq, local_flag, peer_flag, seq_scalar, arrive_counter);
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            if (iter < count) {
                const int idx = start + iter * kArThreads + static_cast<int>(threadIdx.x);
                out_v[idx]    = add_u4(cached[iter], ld_cg_u4(src_loc_recv_v + idx));
            }
        }
    } else {
        for (int idx = start + static_cast<int>(threadIdx.x); idx < end; idx += kArThreads) {
            dst_peer_v[idx] = loc_v[idx];
        }
        p2p_push_1flag_sync(seq, local_flag, peer_flag, seq_scalar, arrive_counter);
        for (int idx = start + static_cast<int>(threadIdx.x); idx < end; idx += kArThreads) {
            out_v[idx] = add_u4(loc_v[idx], ld_cg_u4(src_loc_recv_v + idx));
        }
    }
}

__global__ void p2p_ar_sum_pull_large_bf16_kernel(const __nv_bfloat16* __restrict__ p0,
                                                  const __nv_bfloat16* __restrict__ p1,
                                                  __nv_bfloat16* __restrict__ out,
                                                  std::uint32_t* __restrict__ local_flag,
                                                  std::uint32_t* __restrict__ peer_flag,
                                                  std::uint32_t* __restrict__ seq_scalar,
                                                  std::uint32_t* __restrict__ arrive_counter,
                                                  std::int32_t T) {
    __shared__ std::uint32_t s_seq;
    if (threadIdx.x == 0) {
        s_seq = *seq_scalar + 1u;
    }
    __syncthreads();
    p2p_push_1flag_sync(s_seq, local_flag, peer_flag, seq_scalar, arrive_counter);

    const int n8      = T * (dims::kHidden / 8);
    const int stride  = static_cast<int>(gridDim.x * blockDim.x);
    const int tid_glb = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const uint4* p0v  = reinterpret_cast<const uint4*>(p0);
    const uint4* p1v  = reinterpret_cast<const uint4*>(p1);
    uint4* ov         = reinterpret_cast<uint4*>(out);
    for (int idx = tid_glb; idx < n8; idx += stride) {
        const uint4 ua           = p0v[idx];
        const uint4 ub           = p1v[idx];
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&ua);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ub);
        uint4 res;
        auto* o2 = reinterpret_cast<__nv_bfloat162*>(&res);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 fa = __bfloat1622float2(a2[k]);
            const float2 fb = __bfloat1622float2(b2[k]);
            o2[k]           = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
        }
        ov[idx] = res;
    }
}

__global__ void p2p_barrier_kernel(std::uint32_t* __restrict__ local_flags,
                                   std::uint32_t* __restrict__ peer_flags,
                                   std::uint32_t* __restrict__ seq_counters) {
    p2p_cta_barrier(local_flags, peer_flags, seq_counters);
}

// Rank 1 copies its [rows][hi_vocab] logits into rank 0's [rows][full_vocab] at col offset lo_vocab,
// then signals rank 0's logit_flag.
__global__ void p2p_scatter_logits_hi_kernel(const float* __restrict__ src_hi,
                                             float* __restrict__ dst_full,
                                             std::int32_t rows, std::int32_t lo_vocab,
                                             std::int32_t hi_vocab, std::int32_t full_vocab,
                                             std::uint32_t* __restrict__ rank0_flag,
                                             std::uint32_t* __restrict__ rank1_seq) {
    const int hi4     = hi_vocab / 4;
    const int total4  = rows * hi4;
    const int stride  = gridDim.x * blockDim.x;
    const int tid_glb = blockIdx.x * blockDim.x + threadIdx.x;

    for (int idx = tid_glb; idx < total4; idx += stride) {
        const int r   = idx / hi4;
        const int c4  = idx - r * hi4;
        const float4* s = reinterpret_cast<const float4*>(
            src_hi + static_cast<std::size_t>(r) * hi_vocab + c4 * 4);
        float4* d = reinterpret_cast<float4*>(
            dst_full + static_cast<std::size_t>(r) * full_vocab + lo_vocab + c4 * 4);
        *d = *s;
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        const int cta           = blockIdx.x;
        const std::uint32_t seq = rank1_seq[cta] + 1u;
        rank1_seq[cta]          = seq;
        __threadfence_system();
        st_release_sys(rank0_flag + cta, seq);
    }
}

__global__ void p2p_wait_and_scatter_lo_kernel(const float* __restrict__ src_lo,
                                               float* __restrict__ dst_full,
                                               std::int32_t rows, std::int32_t lo_vocab,
                                               std::int32_t full_vocab,
                                               std::uint32_t* __restrict__ rank0_flag,
                                               std::uint32_t* __restrict__ rank0_seq) {
    if (src_lo != nullptr && dst_full != nullptr && src_lo != dst_full) {
        const int lo4     = lo_vocab / 4;
        const int total4  = rows * lo4;
        const int stride  = gridDim.x * blockDim.x;
        const int tid_glb = blockIdx.x * blockDim.x + threadIdx.x;
        for (int idx = tid_glb; idx < total4; idx += stride) {
            const int r   = idx / lo4;
            const int c4  = idx - r * lo4;
            const float4* s = reinterpret_cast<const float4*>(
                src_lo + static_cast<std::size_t>(r) * lo_vocab + c4 * 4);
            float4* d = reinterpret_cast<float4*>(
                dst_full + static_cast<std::size_t>(r) * full_vocab + c4 * 4);
            *d = *s;
        }
    }
    if (threadIdx.x == 0) {
        const int cta           = blockIdx.x;
        const std::uint32_t seq = rank0_seq[cta] + 1u;
        rank0_seq[cta]          = seq;
        while (ld_acquire_sys(rank0_flag + cta) < seq) {
        }
    }
}

__global__ void p2p_send_bytes_rank0_kernel(const std::uint32_t* __restrict__ src,
                                            std::uint32_t* __restrict__ dst,
                                            std::uint32_t words,
                                            std::uint32_t* __restrict__ rank1_flag,
                                            std::uint32_t* __restrict__ rank0_seq) {
    for (std::uint32_t i = threadIdx.x; i < words; i += blockDim.x) {
        dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const std::uint32_t seq = rank0_seq[0] + 1u;
        rank0_seq[0]            = seq;
        __threadfence_system();
        st_release_sys(rank1_flag, seq);
    }
}

__global__ void p2p_wait_bytes_rank1_kernel(std::uint32_t* __restrict__ rank1_flag,
                                            std::uint32_t* __restrict__ rank1_seq) {
    if (threadIdx.x == 0) {
        const std::uint32_t seq = rank1_seq[0] + 1u;
        rank1_seq[0]            = seq;
        while (ld_acquire_sys(rank1_flag) < seq) {
        }
    }
}

// Hardware Copy-Engine DMA P2P AllReduce helpers (T > kPushMaxT):
// 1. copy_stream runs cudaMemcpyPeerAsync (posted writes at full PCIe+UPI DMA BW, 0 SMs used)
//    followed by p2p_dma_signal_kernel releasing peer_flag.
// 2. compute_stream runs 1-thread p2p_dma_wait_kernel (0 SM contention), then
//    p2p_ar_gr_write_local_bf16_kernel reduces purely from local GDDR6 in fixed rank0+rank1 order.
__global__ void p2p_dma_signal_kernel(std::uint32_t* __restrict__ peer_flag,
                                      std::uint32_t* __restrict__ local_seq) {
    const std::uint32_t seq = local_seq[0] + 1u;
    local_seq[0]            = seq;
    __threadfence_system();
    st_release_sys(peer_flag, seq);
}

__global__ void p2p_dma_wait_kernel(const std::uint32_t* __restrict__ local_flag,
                                    std::uint32_t* __restrict__ wait_seq) {
    const std::uint32_t seq = wait_seq[0] + 1u;
    wait_seq[0]             = seq;
    while (ld_acquire_sys(local_flag) < seq) {
    }
}

__global__ void p2p_ar_gr_write_local_bf16_kernel(const __nv_bfloat16* __restrict__ local_partial,
                                                  const __nv_bfloat16* __restrict__ local_dma_recv,
                                                  const float* __restrict__ inj,
                                                  float* __restrict__ X,
                                                  std::int32_t T,
                                                  int rank) {
    const float4* __restrict__ inj_v = reinterpret_cast<const float4*>(inj);
    const uint4* __restrict__ loc_v  = reinterpret_cast<const uint4*>(local_partial);
    const uint4* __restrict__ rec_v  = reinterpret_cast<const uint4*>(local_dma_recv);
    const int n8                     = T * (dims::kHidden / 8);
    const int stride                 = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    const int tid_glb =
        static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    for (int idx = tid_glb; idx < n8; idx += stride) {
        const uint4 loc          = loc_v[idx];
        const uint4 pr           = ld_cg_u4(rec_v + idx);
        const uint4 ua           = (rank == 0) ? loc : pr;
        const uint4 ub           = (rank == 0) ? pr : loc;
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&ua);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ub);
        float yv[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 fa = __bfloat1622float2(a2[k]);
            const float2 fb = __bfloat1622float2(b2[k]);
            yv[2 * k]       = fa.x + fb.x;
            yv[2 * k + 1]   = fa.y + fb.y;
        }
        const int t     = idx >> 8;
        const int d     = (idx & 255) << 3;
        const float4 it = inj_v[t];
        gr_write_f4(X, t, d, it, make_float4(yv[0], yv[1], yv[2], yv[3]));
        gr_write_f4(X, t, d + 4, it, make_float4(yv[4], yv[5], yv[6], yv[7]));
    }
}

}  // namespace

std::size_t P2pComm::estimate_per_gpu_bytes(std::int32_t max_tokens) noexcept {
    const std::size_t partial_bytes =
        align_up(static_cast<std::size_t>(max_tokens) * dims::kHidden * sizeof(float));
    const std::size_t recv_bytes =
        align_up(static_cast<std::size_t>(std::min<std::int32_t>(max_tokens, kPushMaxT)) *
                 dims::kHidden * sizeof(float));
    const std::size_t dma_recv_bytes =
        align_up(static_cast<std::size_t>(max_tokens) * dims::kHidden * sizeof(__nv_bfloat16));
    const std::size_t ctrl_bytes = align_up(sizeof(std::uint32_t) * kMaxCtas);
    const std::size_t topk_bytes =
        align_up(sizeof(unsigned long long) * kLogitMaxCols * kLogitTopK);
    // 2 partial slots + 2 push recv slots (<= kPushMaxT) + 2 BF16 DMA recv slots + 6 DMA ctrl arrays
    // + ar_flags/ar_seq/ar_arrive + 2 barrier flag/seq arrays + logit/ctrl/topk flags/seqs + topk_recv
    return kSlots * partial_bytes + kSlots * recv_bytes + kSlots * dma_recv_bytes +
           (5 * kSlots + 9) * ctrl_bytes + topk_bytes;
}

P2pComm::P2pComm(std::array<int, 2> devices, std::int32_t max_tokens)
    : devices_(devices), max_tokens_(std::max<std::int32_t>(max_tokens, 16)) {
    if (devices_[0] == devices_[1]) {
        throw std::invalid_argument("P2pComm: TP2 requires two distinct CUDA devices");
    }
    int prev_dev = 0;
    CUDA_CHECK(cudaGetDevice(&prev_dev));

    int can01 = 0, can10 = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can01, devices_[0], devices_[1]));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can10, devices_[1], devices_[0]));
    if (!can01 || !can10) {
        throw std::runtime_error("P2pComm: CUDA P2P access not supported between devices " +
                                 std::to_string(devices_[0]) + " and " +
                                 std::to_string(devices_[1]));
    }

    auto enable_peer = [](int src, int dst) {
        CUDA_CHECK(cudaSetDevice(src));
        const cudaError_t e = cudaDeviceEnablePeerAccess(dst, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            throw std::runtime_error(std::string("P2pComm: cudaDeviceEnablePeerAccess failed: ") +
                                     cudaGetErrorString(e));
        }
        if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
    };
    enable_peer(devices_[0], devices_[1]);
    enable_peer(devices_[1], devices_[0]);

    const std::size_t partial_bytes =
        align_up(static_cast<std::size_t>(max_tokens_) * dims::kHidden * sizeof(float));
    const std::size_t recv_bytes =
        align_up(static_cast<std::size_t>(std::min<std::int32_t>(max_tokens_, kPushMaxT)) *
                 dims::kHidden * sizeof(float));
    const std::size_t dma_recv_bytes =
        align_up(static_cast<std::size_t>(max_tokens_) * dims::kHidden * sizeof(__nv_bfloat16));
    const std::size_t ctrl_bytes = align_up(sizeof(std::uint32_t) * kMaxCtas);
    per_gpu_bytes_               = estimate_per_gpu_bytes(max_tokens_);

    for (int r = 0; r < 2; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[r]));
        CUDA_CHECK(cudaMalloc(&base_[r], per_gpu_bytes_));
        CUDA_CHECK(cudaMemset(base_[r], 0, per_gpu_bytes_));
        auto* p = static_cast<unsigned char*>(base_[r]);
        for (int s = 0; s < kSlots; ++s) {
            partial_[r][s] = reinterpret_cast<float*>(p);
            p += partial_bytes;
        }
        for (int s = 0; s < kSlots; ++s) {
            recv_[r][s] = reinterpret_cast<float*>(p);
            p += recv_bytes;
        }
        for (int s = 0; s < kSlots; ++s) {
            dma_recv_[r][s] = reinterpret_cast<__nv_bfloat16*>(p);
            p += dma_recv_bytes;
        }
        for (int s = 0; s < kSlots; ++s) {
            dma_flag_[r][s] = reinterpret_cast<std::uint32_t*>(p);
            p += ctrl_bytes;
        }
        for (int s = 0; s < kSlots; ++s) {
            dma_sig_seq_[r][s] = reinterpret_cast<std::uint32_t*>(p);
            p += ctrl_bytes;
        }
        for (int s = 0; s < kSlots; ++s) {
            dma_wait_seq_[r][s] = reinterpret_cast<std::uint32_t*>(p);
            p += ctrl_bytes;
        }
        ar_flags_[r] = reinterpret_cast<std::uint32_t*>(p);
        p += ctrl_bytes;
        ar_seq_[r] = reinterpret_cast<std::uint32_t*>(p);
        p += ctrl_bytes;
        ar_arrive_[r] = reinterpret_cast<std::uint32_t*>(p);
        p += ctrl_bytes;
        for (int s = 0; s < kSlots; ++s) {
            flags_[r][s] = reinterpret_cast<std::uint32_t*>(p);
            p += ctrl_bytes;
        }
        for (int s = 0; s < kSlots; ++s) {
            seq_[r][s] = reinterpret_cast<std::uint32_t*>(p);
            p += ctrl_bytes;
        }
        logit_flag_[r] = reinterpret_cast<std::uint32_t*>(p);
        p += ctrl_bytes;
        logit_seq_[r] = reinterpret_cast<std::uint32_t*>(p);
        p += ctrl_bytes;
        ctrl_flag_[r] = reinterpret_cast<std::uint32_t*>(p);
        p += ctrl_bytes;
        ctrl_seq_[r] = reinterpret_cast<std::uint32_t*>(p);
        p += ctrl_bytes;
        topk_recv_[r] = reinterpret_cast<unsigned long long*>(p);
        p += align_up(sizeof(unsigned long long) * kLogitMaxCols * kLogitTopK);
        topk_flag_[r] = reinterpret_cast<std::uint32_t*>(p);
        p += ctrl_bytes;
        topk_seq_[r] = reinterpret_cast<std::uint32_t*>(p);
        p += ctrl_bytes;
        CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_[r], cudaStreamNonBlocking));
        for (int e = 0; e < 2; ++e) {
            CUDA_CHECK(cudaEventCreateWithFlags(&dma_ready_ev_[r][e], cudaEventDisableTiming));
        }
    }

    CUDA_CHECK(cudaSetDevice(prev_dev));
}

P2pComm::~P2pComm() {
    int prev_dev = 0;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(devices_[r]);
        for (int e = 0; e < 2; ++e) {
            if (dma_ready_ev_[r][e]) {
                cudaEventDestroy(dma_ready_ev_[r][e]);
                dma_ready_ev_[r][e] = nullptr;
            }
        }
        if (copy_stream_[r]) {
            cudaStreamDestroy(copy_stream_[r]);
            copy_stream_[r] = nullptr;
        }
        if (base_[r]) {
            cudaFree(base_[r]);
            base_[r] = nullptr;
        }
    }
    if (has_prev) cudaSetDevice(prev_dev);
}

void P2pComm::enqueue_dma_slice_bf16(int rank, int slot, std::int32_t row_offset,
                                     std::int32_t rows, cudaStream_t stream,
                                     bool is_last) const {
    const int peer    = 1 - rank;
    const int parity  = static_cast<int>(dma_parity_[rank] & 1u);
    const int ev_idx  = static_cast<int>(dma_ev_toggle_[rank] & 1u);
    dma_ev_toggle_[rank] ^= 1u;
    const std::size_t elem_off = static_cast<std::size_t>(row_offset) * dims::kHidden;
    const std::size_t nbytes =
        static_cast<std::size_t>(rows) * dims::kHidden * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaEventRecord(dma_ready_ev_[rank][ev_idx], stream));
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream_[rank], dma_ready_ev_[rank][ev_idx], 0));
    if (nbytes > 0) {
        CUDA_CHECK(cudaMemcpyPeerAsync(dma_recv_[peer][parity] + elem_off, devices_[peer],
                                       partial_bf16(rank, slot) + elem_off, devices_[rank],
                                       nbytes, copy_stream_[rank]));
    }
    if (is_last) {
        p2p_dma_signal_kernel<<<1, 1, 0, copy_stream_[rank]>>>(dma_flag_[peer][parity],
                                                               dma_sig_seq_[rank][parity]);
        CUDA_CHECK(cudaGetLastError());
    }
}

void P2pComm::finish_allreduce_gr_write_bf16(int rank, int slot, std::int32_t T, const float* inj,
                                             float* X, cudaStream_t stream) const {
    const int parity = static_cast<int>(dma_parity_[rank] & 1u);
    dma_parity_[rank] ^= 1u;
    p2p_dma_wait_kernel<<<1, 1, 0, stream>>>(dma_flag_[rank][parity],
                                             dma_wait_seq_[rank][parity]);
    const int ctas = std::min<int>(84, std::max<int>(16, (T + 15) / 16));
    p2p_ar_gr_write_local_bf16_kernel<<<ctas, kArLargeThreads, 0, stream>>>(
        partial_bf16(rank, slot), dma_recv_[rank][parity], inj, X, T, rank);
    CUDA_CHECK(cudaGetLastError());
}

void P2pComm::allreduce_gr_write_bf16(int rank, int slot, std::int32_t T, const float* inj,
                                      float* X, cudaStream_t stream) const {
    const int peer = 1 - rank;
    if (T <= kPushMaxT) {
        const int ctas = choose_push_ctas(T);
        p2p_ar_gr_write_push_bf16_kernel<<<ctas, kArThreads, 0, stream>>>(
            partial_bf16(rank, slot),
            reinterpret_cast<__nv_bfloat16*>(recv_[peer][0]),
            reinterpret_cast<__nv_bfloat16*>(recv_[peer][1]),
            reinterpret_cast<const __nv_bfloat16*>(recv_[rank][0]),
            reinterpret_cast<const __nv_bfloat16*>(recv_[rank][1]),
            inj, X, ar_flags_[rank], ar_flags_[peer], ar_seq_[rank], ar_arrive_[rank], T, rank);
        CUDA_CHECK(cudaGetLastError());
    } else {
        enqueue_dma_slice_bf16(rank, slot, 0, T, stream, /*is_last=*/true);
        finish_allreduce_gr_write_bf16(rank, slot, T, inj, X, stream);
    }
}

void P2pComm::allreduce_gr_write_f32(int rank, int slot, std::int32_t T, const float* inj,
                                     float* X, cudaStream_t stream) const {
    const int peer = 1 - rank;
    if (T <= kPushMaxT) {
        const int ctas = choose_push_ctas(T);
        p2p_ar_gr_write_push_f32_kernel<<<ctas, kArThreads, 0, stream>>>(
            partial_f32(rank, slot),
            recv_[peer][0], recv_[peer][1],
            recv_[rank][0], recv_[rank][1],
            inj, X, ar_flags_[rank], ar_flags_[peer], ar_seq_[rank], ar_arrive_[rank], T, rank);
    } else {
        p2p_ar_gr_write_pull_large_kernel<float><<<kMaxCtas, kArLargeThreads, 0, stream>>>(
            partial_f32(0, slot), partial_f32(1, slot), inj, X,
            ar_flags_[rank], ar_flags_[peer], ar_seq_[rank], ar_arrive_[rank], T);
    }
    CUDA_CHECK(cudaGetLastError());
}

void P2pComm::allreduce_sum_f32(int rank, int slot, std::int32_t T, float* out,
                                cudaStream_t stream,
                                const std::int32_t* active_count) const {
    const int peer = 1 - rank;
    if (T <= kPushMaxT) {
        const int ctas = choose_push_ctas(T);
        p2p_ar_sum_push_f32_kernel<<<ctas, kArThreads, 0, stream>>>(
            partial_f32(rank, slot),
            recv_[peer][0], recv_[peer][1],
            recv_[rank][0], recv_[rank][1],
            out, ar_flags_[rank], ar_flags_[peer], ar_seq_[rank], ar_arrive_[rank], T, rank,
            active_count);
    } else {
        p2p_ar_sum_pull_large_f32_kernel<<<kMaxCtas, kArLargeThreads, 0, stream>>>(
            partial_f32(0, slot), partial_f32(1, slot), out,
            ar_flags_[rank], ar_flags_[peer], ar_seq_[rank], ar_arrive_[rank], T, active_count);
    }
    CUDA_CHECK(cudaGetLastError());
}

void P2pComm::allreduce_sum_bf16(int rank, int slot, std::int32_t T, __nv_bfloat16* out,
                                 cudaStream_t stream) const {
    const int peer = 1 - rank;
    if (T <= kPushMaxT) {
        const int ctas = (T <= 8) ? 8 : 16;
        p2p_ar_sum_push_bf16_kernel<<<ctas, kArThreads, 0, stream>>>(
            partial_bf16(rank, slot),
            reinterpret_cast<__nv_bfloat16*>(recv_[peer][0]),
            reinterpret_cast<__nv_bfloat16*>(recv_[peer][1]),
            reinterpret_cast<const __nv_bfloat16*>(recv_[rank][0]),
            reinterpret_cast<const __nv_bfloat16*>(recv_[rank][1]),
            out, ar_flags_[rank], ar_flags_[peer], ar_seq_[rank], ar_arrive_[rank], T, rank);
    } else {
        p2p_ar_sum_pull_large_bf16_kernel<<<kMaxCtas, kArLargeThreads, 0, stream>>>(
            partial_bf16(0, slot), partial_bf16(1, slot), out,
            ar_flags_[rank], ar_flags_[peer], ar_seq_[rank], ar_arrive_[rank], T);
    }
    CUDA_CHECK(cudaGetLastError());
}

void P2pComm::gather_logits_hi_f32(int rank, std::int32_t rows, std::int32_t lo_vocab,
                                   std::int32_t hi_vocab, std::int32_t full_vocab,
                                   const float* local_src, float* rank0_full,
                                   cudaStream_t stream) const {
    constexpr int kCopyCtas = 8;
    if (rank == 1) {
        p2p_scatter_logits_hi_kernel<<<kCopyCtas, 256, 0, stream>>>(
            local_src, rank0_full, rows, lo_vocab, hi_vocab, full_vocab,
            logit_flag_[0], logit_seq_[1]);
    } else {
        p2p_wait_and_scatter_lo_kernel<<<kCopyCtas, 256, 0, stream>>>(
            local_src, rank0_full, rows, lo_vocab, full_vocab,
            logit_flag_[0], logit_seq_[0]);
    }
    CUDA_CHECK(cudaGetLastError());
}

void P2pComm::send_bytes_from_rank0(int rank, const void* src_rank0, void* dst_rank1,
                                    std::size_t bytes, cudaStream_t stream) const {
    if (bytes % 4 != 0) {
        throw std::invalid_argument("P2pComm::send_bytes_from_rank0: bytes must be a multiple of 4");
    }
    if (rank == 0) {
        p2p_send_bytes_rank0_kernel<<<1, 64, 0, stream>>>(
            static_cast<const std::uint32_t*>(src_rank0), static_cast<std::uint32_t*>(dst_rank1),
            static_cast<std::uint32_t>(bytes / 4), ctrl_flag_[1], ctrl_seq_[0]);
    } else {
        p2p_wait_bytes_rank1_kernel<<<1, 32, 0, stream>>>(ctrl_flag_[1], ctrl_seq_[1]);
    }
    CUDA_CHECK(cudaGetLastError());
}

void P2pComm::barrier(int rank, int slot, cudaStream_t stream) const {
    const int peer = 1 - rank;
    p2p_barrier_kernel<<<1, 32, 0, stream>>>(flags_[rank][slot], flags_[peer][slot],
                                             seq_[rank][slot]);
    CUDA_CHECK(cudaGetLastError());
}

void P2pComm::wait_logit_topk_rank0(cudaStream_t stream) const {
    p2p_wait_bytes_rank1_kernel<<<1, 32, 0, stream>>>(topk_flag_[0], topk_seq_[0]);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
