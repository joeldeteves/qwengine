#include "kernels/comm/p2p_comm.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

__device__ __forceinline__ void st_release_sys(std::uint32_t* p, std::uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ std::uint32_t ld_acquire_sys(const std::uint32_t* p) {
    std::uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// Per-CTA P2P barrier: each CTA signals its matching peer CTA flag after __threadfence_system()
// and spins until the peer signals its local flag for the same monotonic sequence number.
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

template <typename TPartial>
__global__ void p2p_ar_gr_write_kernel(const TPartial* __restrict__ p0,
                                       const TPartial* __restrict__ p1,
                                       const float* __restrict__ inj,
                                       float* __restrict__ X,
                                       std::uint32_t* __restrict__ local_flags,
                                       std::uint32_t* __restrict__ peer_flags,
                                       std::uint32_t* __restrict__ seq_counters,
                                       std::int32_t T) {
    p2p_cta_barrier(local_flags, peer_flags, seq_counters);

    constexpr int H   = dims::kHidden;  // 2048
    const int n       = T * H;
    const int stride  = gridDim.x * blockDim.x;
    const int tid_glb = blockIdx.x * blockDim.x + threadIdx.x;

    if constexpr (std::is_same_v<TPartial, float>) {
        const int n4        = n / 4;
        const float4* p0v   = reinterpret_cast<const float4*>(p0);
        const float4* p1v   = reinterpret_cast<const float4*>(p1);
        for (int idx = tid_glb; idx < n4; idx += stride) {
            const int elem = idx * 4;
            const int t    = elem / H;
            const int d    = elem - t * H;
            const float4 a = p0v[idx];
            const float4 b = p1v[idx];
            const float4 y = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            const float* it = inj + t * 4;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float w = it[s];
                float4* dst =
                    reinterpret_cast<float4*>(X + (static_cast<std::size_t>(t) * 4 + s) * H + d);
                float4 cur = *dst;
                cur.x += w * y.x;
                cur.y += w * y.y;
                cur.z += w * y.z;
                cur.w += w * y.w;
                *dst = cur;
            }
        }
    } else {
        const int n8      = n / 8;
        const uint4* p0v  = reinterpret_cast<const uint4*>(p0);
        const uint4* p1v  = reinterpret_cast<const uint4*>(p1);
        for (int idx = tid_glb; idx < n8; idx += stride) {
            const int elem = idx * 8;
            const int t    = elem / H;
            const int d    = elem - t * H;
            const uint4 ua = p0v[idx];
            const uint4 ub = p1v[idx];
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
            const float* it = inj + t * 4;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float w = it[s];
                float4* dst0 =
                    reinterpret_cast<float4*>(X + (static_cast<std::size_t>(t) * 4 + s) * H + d);
                float4* dst1 = dst0 + 1;
                float4 c0    = *dst0;
                float4 c1    = *dst1;
                c0.x += w * yv[0]; c0.y += w * yv[1]; c0.z += w * yv[2]; c0.w += w * yv[3];
                c1.x += w * yv[4]; c1.y += w * yv[5]; c1.z += w * yv[6]; c1.w += w * yv[7];
                *dst0 = c0;
                *dst1 = c1;
            }
        }
    }
}

__global__ void p2p_ar_sum_f32_kernel(const float* __restrict__ p0,
                                      const float* __restrict__ p1,
                                      float* __restrict__ out,
                                      std::uint32_t* __restrict__ local_flags,
                                      std::uint32_t* __restrict__ peer_flags,
                                      std::uint32_t* __restrict__ seq_counters,
                                      std::int32_t T) {
    p2p_cta_barrier(local_flags, peer_flags, seq_counters);

    const int n4      = (T * dims::kHidden) / 4;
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

    // Signal rank 0 once all CTAs have finished writing.
    // Because we use 1 CTA per barrier slot (gridDim.x CTAs), each CTA signals rank0_flag[blockIdx.x].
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

int choose_ar_ctas(std::int32_t T) {
    if (T <= 1) return 1;
    if (T <= 8) return 4;
    return P2pComm::kMaxCtas;
}

}  // namespace

std::size_t P2pComm::estimate_per_gpu_bytes(std::int32_t max_tokens) noexcept {
    const std::size_t partial_bytes =
        align_up(static_cast<std::size_t>(max_tokens) * dims::kHidden * sizeof(float));
    const std::size_t ctrl_bytes = align_up(sizeof(std::uint32_t) * kMaxCtas);
    const std::size_t topk_bytes =
        align_up(sizeof(unsigned long long) * kLogitMaxCols * kLogitTopK);
    // 2 partial slots + 2 flag arrays + 2 seq arrays + logit_flag/seq + ctrl_flag/seq
    // + topk_recv + topk_flag/seq
    return kSlots * partial_bytes + (2 * kSlots + 6) * ctrl_bytes + topk_bytes;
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
    }

    CUDA_CHECK(cudaSetDevice(prev_dev));
}

P2pComm::~P2pComm() {
    int prev_dev = 0;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    for (int r = 0; r < 2; ++r) {
        if (base_[r]) {
            cudaSetDevice(devices_[r]);
            cudaFree(base_[r]);
            base_[r] = nullptr;
        }
    }
    if (has_prev) cudaSetDevice(prev_dev);
}

void P2pComm::allreduce_gr_write_bf16(int rank, int slot, std::int32_t T, const float* inj,
                                      float* X, cudaStream_t stream) const {
    const int ctas = choose_ar_ctas(T);
    const int peer = 1 - rank;
    p2p_ar_gr_write_kernel<__nv_bfloat16><<<ctas, 256, 0, stream>>>(
        partial_bf16(0, slot), partial_bf16(1, slot), inj, X,
        flags_[rank][slot], flags_[peer][slot], seq_[rank][slot], T);
    CUDA_CHECK(cudaGetLastError());
}

void P2pComm::allreduce_gr_write_f32(int rank, int slot, std::int32_t T, const float* inj,
                                     float* X, cudaStream_t stream) const {
    const int ctas = choose_ar_ctas(T);
    const int peer = 1 - rank;
    p2p_ar_gr_write_kernel<float><<<ctas, 256, 0, stream>>>(
        partial_f32(0, slot), partial_f32(1, slot), inj, X,
        flags_[rank][slot], flags_[peer][slot], seq_[rank][slot], T);
    CUDA_CHECK(cudaGetLastError());
}

void P2pComm::allreduce_sum_f32(int rank, int slot, std::int32_t T, float* out,
                                cudaStream_t stream) const {
    const int ctas = choose_ar_ctas(T);
    const int peer = 1 - rank;
    p2p_ar_sum_f32_kernel<<<ctas, 256, 0, stream>>>(
        partial_f32(0, slot), partial_f32(1, slot), out,
        flags_[rank][slot], flags_[peer][slot], seq_[rank][slot], T);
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
