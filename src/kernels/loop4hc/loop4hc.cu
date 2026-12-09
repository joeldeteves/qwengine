#include "kernels/loop4hc/loop4hc.h"

#include "core/device.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

constexpr int kH        = kLoop4HCStreams;        // 4
constexpr int kD        = kLoop4HCHidden;        // 2048
constexpr int kSD       = kLoop4HCStreamHidden;  // 8192
constexpr int kMaxCands = kLoop4HCMaxPasses;     // 4
constexpr int kThreads  = 256;
constexpr int kWarps    = kThreads / 32;

void cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("loop4hc cublas ") + what + " failed: " +
                                 std::to_string(static_cast<int>(st)));
    }
}

struct CandPtrs {
    const float* p[kMaxCands];
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v              = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        out = (lane < kWarps) ? smem[lane] : 0.0f;
        out = warp_reduce_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

// Fast compute-stream float4 copy for saving Loop4-HC anchor/tap stream buffers inside CUDA Graphs
// without stalling behind copy-engine traffic.
// Grid: (T * 4), Block: 256 (each thread copies 2 float4s = 8 floats -> 2048 floats/CTA).
__global__ void copy_stream_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                   int num_stream_rows) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_stream_rows) return;
    const float4* s4 = reinterpret_cast<const float4*>(src + static_cast<std::int64_t>(row) * kD);
    float4* d4       = reinterpret_cast<float4*>(dst + static_cast<std::int64_t>(row) * kD);
    const int i0     = threadIdx.x;
    const int i1     = threadIdx.x + kThreads;
    d4[i0]           = s4[i0];
    d4[i1]           = s4[i1];
}

// Stage 1a: For each (token t, stream h), compute RMS-matched candidates `cand[k, t, h, d]` and
// unweighted RMSNorm `c_unit[h, k, t, d]` (stream-outermost so all `num_cands * T` rows of stream h
// are contiguous for a single batched K projection).
// Grid: (T, 4), Block: 256.
__global__ void prepare_candidates_kernel(CandPtrs srcs, int num_cands, int T, float eps,
                                          float* __restrict__ cand_out,
                                          float* __restrict__ c_unit_out) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (t >= T || h >= kH) return;

    __shared__ float smem[kWarps];
    const std::int64_t row_off = static_cast<std::int64_t>(t) * kSD + static_cast<std::int64_t>(h) * kD;
    const float* ref           = srcs.p[0] + row_off;

    // Candidate 0 (anchor / x_in): compute ref_rms and unit vector.
    float sum_sq0 = 0.0f;
    for (int d = threadIdx.x; d < kD; d += kThreads) {
        const float v = ref[d];
        sum_sq0       = fmaf(v, v, sum_sq0);
    }
    const float mean_sq0 = block_reduce_sum(sum_sq0, smem) * (1.0f / static_cast<float>(kD));
    const float ref_rms  = sqrtf(mean_sq0 + eps);
    const float inv_rms0 = rsqrtf(mean_sq0 + eps);

    const std::int64_t cand_stride = static_cast<std::int64_t>(T) * kSD;
    // c_unit layout: [h, k, t, d] -> row index within stream h is (k * T + t).
    const std::int64_t unit_h_base = static_cast<std::int64_t>(h) * num_cands * T * kD;

    float* c0 = cand_out + row_off;
    float* u0 = c_unit_out + unit_h_base + static_cast<std::int64_t>(t) * kD;
    for (int d = threadIdx.x; d < kD; d += kThreads) {
        const float v = ref[d];
        c0[d]         = v;
        u0[d]         = v * inv_rms0;
    }

    // Candidates k = 1..num_cands-1: RMS-match to ref, then unweighted RMSNorm of the matched vector.
    for (int k = 1; k < num_cands; ++k) {
        const float* src = srcs.p[k] + row_off;
        float sum_sq     = 0.0f;
        for (int d = threadIdx.x; d < kD; d += kThreads) {
            const float v = src[d];
            sum_sq        = fmaf(v, v, sum_sq);
        }
        const float mean_sq = block_reduce_sum(sum_sq, smem) * (1.0f / static_cast<float>(kD));
        const float match_s = ref_rms / sqrtf(mean_sq + eps);

        float* ck      = cand_out + static_cast<std::int64_t>(k) * cand_stride + row_off;
        float sum_sq_m = 0.0f;
        for (int d = threadIdx.x; d < kD; d += kThreads) {
            const float mv = src[d] * match_s;
            ck[d]          = mv;
            sum_sq_m       = fmaf(mv, mv, sum_sq_m);
        }
        const float mean_sq_m = block_reduce_sum(sum_sq_m, smem) * (1.0f / static_cast<float>(kD));
        const float inv_rms_m = rsqrtf(mean_sq_m + eps);

        float* uk = c_unit_out + unit_h_base +
                    (static_cast<std::int64_t>(k) * T + t) * static_cast<std::int64_t>(kD);
        for (int d = threadIdx.x; d < kD; d += kThreads) {
            uk[d] = ck[d] * inv_rms_m;
        }
    }
}

// Coalesced multi-token FP32 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (all row-major, K % 4 == 0).
// Reads W[n, :] ONCE across all M <= MaxM tokens via vectorized float4 loads.
// Grid: (N), Block: 256.
template <int MaxM>
__global__ void fp32_batched_gemm_nt_kernel(const float* __restrict__ X,
                                            const float* __restrict__ W, float* __restrict__ Y,
                                            int M, int N, int K) {
    const int n = static_cast<int>(blockIdx.x);
    if (n >= N) return;

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int k4     = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(W + static_cast<std::int64_t>(n) * K);
    const float4* x4 = reinterpret_cast<const float4*>(X);

    float acc[MaxM];
#pragma unroll
    for (int m = 0; m < MaxM; ++m) acc[m] = 0.0f;

    for (int i = threadIdx.x; i < k4; i += kThreads) {
        const float4 wv = w4[i];
#pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            if (m < M) {
                const float4 xv = x4[static_cast<std::int64_t>(m) * k4 + i];
                acc[m]          = fmaf(xv.x, wv.x, acc[m]);
                acc[m]          = fmaf(xv.y, wv.y, acc[m]);
                acc[m]          = fmaf(xv.z, wv.z, acc[m]);
                acc[m]          = fmaf(xv.w, wv.w, acc[m]);
            }
        }
    }

    __shared__ float smem[kWarps][MaxM];
#pragma unroll
    for (int m = 0; m < MaxM; ++m) {
        if (m < M) {
            const float v = warp_reduce_sum(acc[m]);
            if (lane == 0) smem[warp][m] = v;
        }
    }
    __syncthreads();

    if (threadIdx.x < M) {
        const int m = threadIdx.x;
        float sum   = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) sum += smem[w][m];
        Y[static_cast<std::int64_t>(m) * N + n] = sum;
    }
}

// Coalesced multi-token FP32 GEMM for transposed wide-N weights:
//   Y[M, N] = X[M, K] @ Wt[K, N]  (all row-major; K = 128, N = 8192).
// Each CTA loads X[0..M-1, 0..K-1] into shared memory and streams Wt[k, n] ONCE with 100%
// coalesced 128-byte warp reads across all M <= MaxM tokens.
// Grid: ((N + 127) / 128), Block: 128.
template <int MaxM>
__global__ void fp32_batched_gemm_nn_kernel(const float* __restrict__ X,
                                            const float* __restrict__ Wt, float* __restrict__ Y,
                                            int M, int N, int K) {
    constexpr int kBlock = 128;
    const int n          = static_cast<int>(blockIdx.x) * kBlock + threadIdx.x;

    extern __shared__ float sx[];  // [M][K]
    const int total_x = M * K;
    for (int idx = threadIdx.x; idx < total_x; idx += kBlock) {
        sx[idx] = X[idx];
    }
    __syncthreads();
    if (n >= N) return;

    float acc[MaxM];
#pragma unroll
    for (int m = 0; m < MaxM; ++m) acc[m] = 0.0f;

    const float* wt_col = Wt + n;
    int k               = 0;
    for (; k + 3 < K; k += 4) {
        const float w0 = wt_col[static_cast<std::int64_t>(k + 0) * N];
        const float w1 = wt_col[static_cast<std::int64_t>(k + 1) * N];
        const float w2 = wt_col[static_cast<std::int64_t>(k + 2) * N];
        const float w3 = wt_col[static_cast<std::int64_t>(k + 3) * N];
#pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            if (m < M) {
                const float* xr = sx + m * K + k;
                acc[m]          = fmaf(xr[0], w0, acc[m]);
                acc[m]          = fmaf(xr[1], w1, acc[m]);
                acc[m]          = fmaf(xr[2], w2, acc[m]);
                acc[m]          = fmaf(xr[3], w3, acc[m]);
            }
        }
    }
    for (; k < K; ++k) {
        const float w = wt_col[static_cast<std::int64_t>(k) * N];
#pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            if (m < M) acc[m] = fmaf(sx[m * K + k], w, acc[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < MaxM; ++m) {
        if (m < M) Y[static_cast<std::int64_t>(m) * N + n] = acc[m];
    }
}

// Coalesced batched stream Q/K projection across all M rows of stream h in ONE weight read:
//   out[h, m, qd] = dot(in[h * in_h_stride_rows + m, :], proj[h, qd, :])
// Reads proj[h, qd, :] ONCE via float4 for all M <= MaxM rows (for K, M = num_cands * T!).
// Grid: (Q, 4), Block: 128 (4 warps -> 4 float4s per thread for K=2048).
template <int MaxM>
__global__ void stream_qk_batched_kernel(const float* __restrict__ in_base, int in_h_stride_rows,
                                         const float* __restrict__ proj_hqd,
                                         float* __restrict__ out_hmq, int M, int Q) {
    constexpr int kQkThreads = 128;
    constexpr int kQkWarps   = kQkThreads / 32;
    const int qd             = static_cast<int>(blockIdx.x);
    const int h              = static_cast<int>(blockIdx.y);
    if (qd >= Q || h >= kH) return;

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    constexpr int k4 = kD >> 2;  // 512

    const float4* w4 =
        reinterpret_cast<const float4*>(proj_hqd + (static_cast<std::int64_t>(h) * Q + qd) * kD);
    const float4* x4 = reinterpret_cast<const float4*>(
        in_base + static_cast<std::int64_t>(h) * in_h_stride_rows * kD);

    float acc[MaxM];
#pragma unroll
    for (int m = 0; m < MaxM; ++m) acc[m] = 0.0f;

    for (int i = threadIdx.x; i < k4; i += kQkThreads) {
        const float4 wv = w4[i];
#pragma unroll
        for (int m = 0; m < MaxM; ++m) {
            if (m < M) {
                const float4 xv = x4[static_cast<std::int64_t>(m) * k4 + i];
                acc[m]          = fmaf(xv.x, wv.x, acc[m]);
                acc[m]          = fmaf(xv.y, wv.y, acc[m]);
                acc[m]          = fmaf(xv.z, wv.z, acc[m]);
                acc[m]          = fmaf(xv.w, wv.w, acc[m]);
            }
        }
    }

    __shared__ float smem[kQkWarps][MaxM];
#pragma unroll
    for (int m = 0; m < MaxM; ++m) {
        if (m < M) {
            const float v = warp_reduce_sum(acc[m]);
            if (lane == 0) smem[warp][m] = v;
        }
    }
    __syncthreads();

    if (threadIdx.x < M) {
        const int m = threadIdx.x;
        float sum   = smem[0][m] + smem[1][m] + smem[2][m] + smem[3][m];
        out_hmq[(static_cast<std::int64_t>(h) * M + m) * Q + qd] = sum;
    }
}

void run_fp32_matmul_nt(cublasHandle_t cublas, const float* X, const float* W, float* Y, int M,
                        int N, int K, cudaStream_t stream) {
    if (M <= 1) {
        fp32_batched_gemm_nt_kernel<1><<<dim3(static_cast<unsigned>(N)), kThreads, 0, stream>>>(
            X, W, Y, M, N, K);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (M <= 4) {
        fp32_batched_gemm_nt_kernel<4><<<dim3(static_cast<unsigned>(N)), kThreads, 0, stream>>>(
            X, W, Y, M, N, K);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (M <= 8) {
        fp32_batched_gemm_nt_kernel<8><<<dim3(static_cast<unsigned>(N)), kThreads, 0, stream>>>(
            X, W, Y, M, N, K);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (M <= 16) {
        fp32_batched_gemm_nt_kernel<16><<<dim3(static_cast<unsigned>(N)), kThreads, 0, stream>>>(
            X, W, Y, M, N, K);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (cublas != nullptr) {
        cublas_check(cublasSetStream(cublas, stream), "setStream");
        const float alpha = 1.0f;
        const float beta  = 0.0f;
        cublas_check(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, K, X, K,
                                 &beta, Y, N),
                     "sgemm_nt");
        return;
    }
    throw std::invalid_argument("loop4hc: M > 16 requires a valid cublasHandle_t");
}

void run_fp32_matmul_nn(cublasHandle_t cublas, const float* X, const float* Wt, float* Y, int M,
                        int N, int K, cudaStream_t stream) {
    const unsigned grid_x  = static_cast<unsigned>((N + 127) / 128);
    const std::size_t smem = static_cast<std::size_t>(M) * K * sizeof(float);
    if (M <= 1) {
        fp32_batched_gemm_nn_kernel<1><<<grid_x, 128, smem, stream>>>(X, Wt, Y, M, N, K);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (M <= 4) {
        fp32_batched_gemm_nn_kernel<4><<<grid_x, 128, smem, stream>>>(X, Wt, Y, M, N, K);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (M <= 8) {
        fp32_batched_gemm_nn_kernel<8><<<grid_x, 128, smem, stream>>>(X, Wt, Y, M, N, K);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (M <= 16) {
        fp32_batched_gemm_nn_kernel<16><<<grid_x, 128, smem, stream>>>(X, Wt, Y, M, N, K);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (cublas != nullptr) {
        cublas_check(cublasSetStream(cublas, stream), "setStream");
        const float alpha = 1.0f;
        const float beta  = 0.0f;
        // Row-major Y[M, N] = X[M, K] * Wt[K, N]  <=>  col-major Y^T[N, M] = Wt^T[N, K] * X^T[K, M]
        cublas_check(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, Wt, N, X, K,
                                 &beta, Y, N),
                     "sgemm_nn");
        return;
    }
    throw std::invalid_argument("loop4hc: M > 16 requires a valid cublasHandle_t");
}

void run_stream_qk_proj(cublasHandle_t cublas, const float* in_base, int in_h_stride_rows,
                        const float* proj_hqd, float* out_hmq, int M, int Q, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(Q), kH);
    if (M <= 1) {
        stream_qk_batched_kernel<1><<<grid, 128, 0, stream>>>(in_base, in_h_stride_rows, proj_hqd,
                                                              out_hmq, M, Q);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (M <= 4) {
        stream_qk_batched_kernel<4><<<grid, 128, 0, stream>>>(in_base, in_h_stride_rows, proj_hqd,
                                                              out_hmq, M, Q);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (M <= 8) {
        stream_qk_batched_kernel<8><<<grid, 128, 0, stream>>>(in_base, in_h_stride_rows, proj_hqd,
                                                              out_hmq, M, Q);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (M <= 16) {
        stream_qk_batched_kernel<16><<<grid, 128, 0, stream>>>(in_base, in_h_stride_rows, proj_hqd,
                                                               out_hmq, M, Q);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (M <= 24) {
        stream_qk_batched_kernel<24><<<grid, 128, 0, stream>>>(in_base, in_h_stride_rows, proj_hqd,
                                                               out_hmq, M, Q);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (M <= 32) {
        stream_qk_batched_kernel<32><<<grid, 128, 0, stream>>>(in_base, in_h_stride_rows, proj_hqd,
                                                               out_hmq, M, Q);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (cublas != nullptr) {
        cublas_check(cublasSetStream(cublas, stream), "setStream");
        const float alpha        = 1.0f;
        const float beta         = 0.0f;
        const long long stride_a = static_cast<long long>(Q) * kD;
        const long long stride_b = static_cast<long long>(in_h_stride_rows) * kD;
        const long long stride_c = static_cast<long long>(M) * Q;
        cublas_check(cublasSgemmStridedBatched(cublas, CUBLAS_OP_T, CUBLAS_OP_N, Q, M, kD, &alpha,
                                               proj_hqd, kD, stride_a, in_base, kD, stride_b, &beta,
                                               out_hmq, Q, stride_c, kH),
                     "sgemmStridedBatched");
        return;
    }
    throw std::invalid_argument("loop4hc: stream_qk_proj M > 32 requires a valid cublasHandle_t");
}

// Stage 1b: Depth softmax over K candidates -> s_tilde[t, h, d] and normalized feature(s) for
// low-rank projection.
// `q_htq` has layout [4, T, Q]; `k_hktq` has layout [4, num_cands, T, Q];
// `c_unit_hktd` has layout [4, num_cands, T, 2048].
// Grid: (T, 4), Block: 256.
__global__ void depth_attn_mix_and_norm_kernel(
    const float* __restrict__ q_htq, const float* __restrict__ k_hktq,
    const float* __restrict__ q_horizon_emb, const float* __restrict__ slot_biases,
    const float* __restrict__ cand_ktsd, const float* __restrict__ c_unit_hktd,
    const float* __restrict__ norm_s_w1, const float* __restrict__ norm_a_w1, int num_cands, int T,
    int Q, float eps, float* __restrict__ s_tilde_out, float* __restrict__ feat_out) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (t >= T || h >= kH) return;

    __shared__ float smem[kWarps];
    __shared__ float alpha_s[kMaxCands];

    const std::int64_t htq_off = (static_cast<std::int64_t>(h) * T + t) * Q;
    const float* q_ptr         = q_htq + htq_off;
    const float* hor_ptr       = q_horizon_emb + static_cast<std::int64_t>(h) * Q;
    const float inv_sqrt_q     = rsqrtf(static_cast<float>(Q));
    const std::int64_t k_hbase = static_cast<std::int64_t>(h) * num_cands * T * Q;

    // Compute logits[k] for k = 0..num_cands-1 across warp 0 (Q = 64 => 2 elements/lane).
    float logits[kMaxCands];
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        for (int k = 0; k < num_cands; ++k) {
            const float* k_ptr =
                k_hktq + k_hbase + (static_cast<std::int64_t>(k) * T + t) * Q;
            float dot = 0.0f;
            for (int qd = lane; qd < Q; qd += 32) {
                dot = fmaf(q_ptr[qd] + hor_ptr[qd], k_ptr[qd], dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                logits[k] = dot * inv_sqrt_q + slot_biases[k * kH + h];
            }
        }
        if (lane == 0) {
            float m = logits[0];
            for (int k = 1; k < num_cands; ++k) m = fmaxf(m, logits[k]);
            float denom = 0.0f;
            for (int k = 0; k < num_cands; ++k) {
                alpha_s[k] = expf(logits[k] - m);
                denom += alpha_s[k];
            }
            const float inv_d = 1.0f / denom;
            for (int k = 0; k < num_cands; ++k) alpha_s[k] *= inv_d;
        }
    }
    __syncthreads();

    const std::int64_t row_off     = static_cast<std::int64_t>(t) * kSD + static_cast<std::int64_t>(h) * kD;
    const std::int64_t cand_stride = static_cast<std::int64_t>(T) * kSD;
    float* st_ptr                  = s_tilde_out + row_off;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < kD; d += kThreads) {
        float acc = 0.0f;
        for (int k = 0; k < num_cands; ++k) {
            acc = fmaf(alpha_s[k], cand_ktsd[static_cast<std::int64_t>(k) * cand_stride + row_off + d],
                       acc);
        }
        st_ptr[d] = acc;
        sum_sq    = fmaf(acc, acc, sum_sq);
    }
    const float mean_sq = block_reduce_sum(sum_sq, smem) * (1.0f / static_cast<float>(kD));
    const float inv_rms = rsqrtf(mean_sq + eps);

    const float* w_s = norm_s_w1 + static_cast<std::int64_t>(h) * kD;
    if (norm_a_w1 != nullptr) {
        // WorkspaceEntry: feat_out has stride 2 * kSD = 16384.
        const float* w_a = norm_a_w1 + static_cast<std::int64_t>(h) * kD;
        const float* a_u = c_unit_hktd + (static_cast<std::int64_t>(h) * num_cands * T + t) * kD;
        float* ns_dst    = feat_out + static_cast<std::int64_t>(t) * (2 * kSD) +
                           static_cast<std::int64_t>(h) * kD;
        float* na_dst    = ns_dst + kSD;
        for (int d = threadIdx.x; d < kD; d += kThreads) {
            ns_dst[d] = st_ptr[d] * inv_rms * w_s[d];
            na_dst[d] = a_u[d] * w_a[d];
        }
    } else {
        // CrossPassMixer: feat_out has stride kSD = 8192.
        float* u_dst = feat_out + row_off;
        for (int d = threadIdx.x; d < kD; d += kThreads) {
            u_dst[d] = st_ptr[d] * inv_rms * w_s[d];
        }
    }
}

// Stage 3: RMS-match `delta` per stream to `ref` (anchor / x_in) and combine:
//   out = ref + g_open * (s_tilde - ref) + g_mix * rms_match(delta, ref)
// Grid: (T, 4), Block: 256.
__global__ void bridge_epilogue_kernel(const float* __restrict__ ref_in,
                                       const float* __restrict__ s_tilde,
                                       const float* __restrict__ delta,
                                       const float* __restrict__ g_open,
                                       const float* __restrict__ g_mix, int T, float eps,
                                       float* __restrict__ out) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (t >= T || h >= kH) return;

    __shared__ float smem[kWarps];
    const std::int64_t row_off = static_cast<std::int64_t>(t) * kSD + static_cast<std::int64_t>(h) * kD;
    const float* ref_p         = ref_in + row_off;
    const float* st_p          = s_tilde + row_off;
    const float* del_p         = delta + row_off;
    const float* go_p          = g_open + static_cast<std::int64_t>(h) * kD;
    const float* gm_p          = g_mix + static_cast<std::int64_t>(h) * kD;
    float* out_p               = out + row_off;

    float sum_ref = 0.0f;
    float sum_del = 0.0f;
    for (int d = threadIdx.x; d < kD; d += kThreads) {
        const float rv = ref_p[d];
        const float dv = del_p[d];
        sum_ref        = fmaf(rv, rv, sum_ref);
        sum_del        = fmaf(dv, dv, sum_del);
    }
    const float ref_rms = sqrtf(block_reduce_sum(sum_ref, smem) * (1.0f / static_cast<float>(kD)) + eps);
    const float del_rms = sqrtf(block_reduce_sum(sum_del, smem) * (1.0f / static_cast<float>(kD)) + eps);
    const float match_s = ref_rms / del_rms;

    for (int d = threadIdx.x; d < kD; d += kThreads) {
        const float rv = ref_p[d];
        const float go = go_p[d];
        const float gm = gm_p[d];
        if (go == 0.0f && gm == 0.0f) {
            out_p[d] = rv;
        } else {
            out_p[d] = rv + go * (st_p[d] - rv) + gm * (del_p[d] * match_s);
        }
    }
}

// Per-stream RMS-matched LoopCD-Hidden extrapolation.
// Grid: (T, 4), Block: 256.
__global__ void loop_cd_hidden_kernel(const float* __restrict__ final_x,
                                      const float* __restrict__ ref_x, float omega, float eps,
                                      int T, float* __restrict__ out) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (t >= T || h >= kH) return;

    __shared__ float smem[kWarps];
    const std::int64_t row_off = static_cast<std::int64_t>(t) * kSD + static_cast<std::int64_t>(h) * kD;
    const float* mf            = final_x + row_off;
    const float* rf            = ref_x + row_off;
    float* dst                 = out + row_off;

    float sum_m = 0.0f;
    float sum_e = 0.0f;
    for (int d = threadIdx.x; d < kD; d += kThreads) {
        const float mv = mf[d];
        const float ev = mv + omega * (mv - rf[d]);
        sum_m          = fmaf(mv, mv, sum_m);
        sum_e          = fmaf(ev, ev, sum_e);
    }
    const float m_rms   = sqrtf(block_reduce_sum(sum_m, smem) * (1.0f / static_cast<float>(kD)) + eps);
    const float e_rms   = sqrtf(block_reduce_sum(sum_e, smem) * (1.0f / static_cast<float>(kD)) + eps);
    const float match_s = m_rms / e_rms;

    for (int d = threadIdx.x; d < kD; d += kThreads) {
        const float mv = mf[d];
        const float ev = mv + omega * (mv - rf[d]);
        dst[d]         = ev * match_s;
    }
}

struct ScratchLayout {
    std::size_t cand = 0, c_unit = 0, q_buf = 0, k_buf = 0, s_tilde = 0, cat_flat = 0, h_rank = 0,
                delta = 0, total = 0;
};

ScratchLayout plan_scratch(std::int32_t max_tokens, std::int32_t max_passes, std::int32_t rank,
                           std::int32_t query_dim) {
    if (max_tokens <= 0 || max_passes < 2 || max_passes > kLoop4HCMaxPasses) {
        throw std::invalid_argument("loop4hc_scratch: invalid max_tokens or max_passes");
    }
    const std::size_t T = static_cast<std::size_t>(max_tokens);
    const std::size_t C = static_cast<std::size_t>(max_passes);
    const std::size_t Q = static_cast<std::size_t>(query_dim);
    const std::size_t R = static_cast<std::size_t>(rank);
    ScratchLayout l{};
    std::size_t off = 0;
    l.cand          = off; off = align_up(off + C * T * kSD * sizeof(float));
    l.c_unit        = off; off = align_up(off + kH * C * T * kD * sizeof(float));
    l.q_buf         = off; off = align_up(off + kH * T * Q * sizeof(float));
    l.k_buf         = off; off = align_up(off + kH * C * T * Q * sizeof(float));
    l.s_tilde       = off; off = align_up(off + T * kSD * sizeof(float));
    l.cat_flat      = off; off = align_up(off + T * (2 * kSD) * sizeof(float));
    l.h_rank        = off; off = align_up(off + T * R * sizeof(float));
    l.delta         = off; off = align_up(off + T * kSD * sizeof(float));
    l.total         = off;
    return l;
}

}  // namespace

std::size_t loop4hc_scratch_bytes(std::int32_t max_tokens, std::int32_t max_passes,
                                  std::int32_t rank, std::int32_t query_dim) {
    return plan_scratch(max_tokens, max_passes, rank, query_dim).total;
}

Loop4HCScratch loop4hc_scratch_bind(void* backing, std::size_t backing_bytes,
                                    std::int32_t max_tokens, std::int32_t max_passes,
                                    std::int32_t rank, std::int32_t query_dim) {
    const ScratchLayout l = plan_scratch(max_tokens, max_passes, rank, query_dim);
    if (!backing || backing_bytes < l.total) {
        throw std::invalid_argument("loop4hc_scratch_bind: insufficient backing buffer");
    }
    auto* b = static_cast<unsigned char*>(backing);
    Loop4HCScratch s{};
    s.cand     = reinterpret_cast<float*>(b + l.cand);
    s.c_unit   = reinterpret_cast<float*>(b + l.c_unit);
    s.q_buf    = reinterpret_cast<float*>(b + l.q_buf);
    s.k_buf    = reinterpret_cast<float*>(b + l.k_buf);
    s.s_tilde  = reinterpret_cast<float*>(b + l.s_tilde);
    s.cat_flat = reinterpret_cast<float*>(b + l.cat_flat);
    s.h_rank   = reinterpret_cast<float*>(b + l.h_rank);
    s.delta    = reinterpret_cast<float*>(b + l.delta);
    return s;
}

void loop4hc_copy_stream(const float* src, float* dst, std::int32_t tokens, cudaStream_t stream) {
    if (tokens <= 0 || src == dst) return;
    const int num_rows = tokens * kH;
    copy_stream_kernel<<<static_cast<unsigned>(num_rows), kThreads, 0, stream>>>(src, dst, num_rows);
    CUDA_CHECK(cudaGetLastError());
}

void loop4hc_workspace_entry(const float* anchor, const float* const* prev_exits,
                             std::int32_t num_prev, const Loop4HCEntryWeights& w,
                             std::int32_t tokens, float* out, const Loop4HCScratch& scratch,
                             cublasHandle_t cublas, cudaStream_t stream) {
    if (tokens <= 0) return;
    if (num_prev < 1 || num_prev >= kMaxCands) {
        throw std::invalid_argument("loop4hc_workspace_entry: num_prev must be in [1, 3]");
    }
    const int num_cands = num_prev + 1;
    CandPtrs srcs{};
    srcs.p[0] = anchor;
    for (int i = 0; i < num_prev; ++i) srcs.p[i + 1] = prev_exits[i];

    prepare_candidates_kernel<<<dim3(static_cast<unsigned>(tokens), kH), kThreads, 0, stream>>>(
        srcs, num_cands, tokens, w.rms_eps, scratch.cand, scratch.c_unit);
    CUDA_CHECK(cudaGetLastError());

    const int h_stride_rows = num_cands * tokens;
    run_stream_qk_proj(cublas, scratch.c_unit, h_stride_rows, w.q_proj, scratch.q_buf, tokens,
                       w.query_dim, stream);
    run_stream_qk_proj(cublas, scratch.c_unit, h_stride_rows, w.k_proj, scratch.k_buf,
                       h_stride_rows, w.query_dim, stream);

    depth_attn_mix_and_norm_kernel<<<dim3(static_cast<unsigned>(tokens), kH), kThreads, 0, stream>>>(
        scratch.q_buf, scratch.k_buf, w.q_horizon_emb, w.slot_biases, scratch.cand, scratch.c_unit,
        w.norm_s_w1, w.norm_a_w1, num_cands, tokens, w.query_dim, w.rms_eps, scratch.s_tilde,
        scratch.cat_flat);
    CUDA_CHECK(cudaGetLastError());

    run_fp32_matmul_nt(cublas, scratch.cat_flat, w.entry_a, scratch.h_rank, tokens, w.rank,
                       2 * kSD, stream);
    run_fp32_matmul_nn(cublas, scratch.h_rank, w.entry_b, scratch.delta, tokens, kSD, w.rank,
                       stream);

    bridge_epilogue_kernel<<<dim3(static_cast<unsigned>(tokens), kH), kThreads, 0, stream>>>(
        anchor, scratch.s_tilde, scratch.delta, w.g_open_eff, w.g_mix_eff, tokens, w.rms_eps, out);
    CUDA_CHECK(cudaGetLastError());
}

void loop4hc_cross_pass_mixer(const float* x_in, const float* const* prev_taps,
                              std::int32_t num_prev, const Loop4HCMixerWeights& w,
                              std::int32_t tokens, float* out, const Loop4HCScratch& scratch,
                              cublasHandle_t cublas, cudaStream_t stream) {
    if (tokens <= 0) return;
    if (num_prev < 1 || num_prev >= kMaxCands) {
        throw std::invalid_argument("loop4hc_cross_pass_mixer: num_prev must be in [1, 3]");
    }
    const int num_cands = num_prev + 1;
    CandPtrs srcs{};
    srcs.p[0] = x_in;
    for (int i = 0; i < num_prev; ++i) srcs.p[i + 1] = prev_taps[i];

    prepare_candidates_kernel<<<dim3(static_cast<unsigned>(tokens), kH), kThreads, 0, stream>>>(
        srcs, num_cands, tokens, w.rms_eps, scratch.cand, scratch.c_unit);
    CUDA_CHECK(cudaGetLastError());

    const int h_stride_rows = num_cands * tokens;
    run_stream_qk_proj(cublas, scratch.c_unit, h_stride_rows, w.q_proj, scratch.q_buf, tokens,
                       w.query_dim, stream);
    run_stream_qk_proj(cublas, scratch.c_unit, h_stride_rows, w.k_proj, scratch.k_buf,
                       h_stride_rows, w.query_dim, stream);

    depth_attn_mix_and_norm_kernel<<<dim3(static_cast<unsigned>(tokens), kH), kThreads, 0, stream>>>(
        scratch.q_buf, scratch.k_buf, w.q_horizon_emb, w.slot_biases, scratch.cand, scratch.c_unit,
        w.norm_w1, nullptr, num_cands, tokens, w.query_dim, w.rms_eps, scratch.s_tilde,
        scratch.cat_flat);
    CUDA_CHECK(cudaGetLastError());

    run_fp32_matmul_nt(cublas, scratch.cat_flat, w.mix_a, scratch.h_rank, tokens, w.rank, kSD,
                       stream);
    run_fp32_matmul_nn(cublas, scratch.h_rank, w.mix_b, scratch.delta, tokens, kSD, w.rank, stream);

    // Note: `out` may alias `x_in`; `scratch.cand` holds a copy of `x_in` at candidate 0.
    bridge_epilogue_kernel<<<dim3(static_cast<unsigned>(tokens), kH), kThreads, 0, stream>>>(
        scratch.cand, scratch.s_tilde, scratch.delta, w.g_state_eff, w.gamma_eff, tokens, w.rms_eps,
        out);
    CUDA_CHECK(cudaGetLastError());
}

void loop4hc_cd_hidden(const float* final_x, const float* ref_x, float omega, float rms_eps,
                       std::int32_t tokens, float* out, cudaStream_t stream) {
    if (tokens <= 0) return;
    if (omega == 0.0f) {
        if (out != final_x) {
            loop4hc_copy_stream(final_x, out, tokens, stream);
        }
        return;
    }
    loop_cd_hidden_kernel<<<dim3(static_cast<unsigned>(tokens), kH), kThreads, 0, stream>>>(
        final_x, ref_x, omega, rms_eps, tokens, out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
