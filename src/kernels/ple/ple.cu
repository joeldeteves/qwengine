// PLE kernels for Qwen4-35B-A3B: FP8 E4M3 n-gram row dequantization, the gated value / dilated
// conv mixer, and the conv-state fold used by speculative rollback.
#include "kernels/ple/ple.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/fp4_fp8_codec.cuh"
#include "kernels/common/math.h"
#include "kernels/common/pdl.cuh"

#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

using dims::kHidden;
using dims::kPleConvState;
using dims::kStreamHidden;

inline constexpr int kTokenRawBytes  = dims::kPleHeads * dims::kPleRowBytes;  // 16 * 128 = 2048
inline constexpr int kDequantThreads = kHidden / 8;                           // 256
static_assert(kTokenRawBytes == kHidden);
static_assert(dims::kPleHeadDim * dims::kPleHeads == kHidden);

__device__ __forceinline__ uint2 load_relaxed_sys_u2(const void* p) {
    uint2 v;
    asm volatile("ld.relaxed.sys.global.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p)
                 : "memory");
    return v;
}

// One CTA per token: 256 threads x 8 FP8 elements = 2048 BF16 outputs.
__launch_bounds__(kDequantThreads) __global__
    void ple_dequant_fp8_kernel(const std::uint8_t* rows, float scale, __nv_bfloat16* E) {
    pdl_trigger();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const std::uint8_t* src = rows + static_cast<std::int64_t>(t) * kTokenRawBytes + tid * 8;
    const uint2 q           = load_relaxed_sys_u2(src);
    pdl_wait();

    const std::uint32_t words[2] = {q.x, q.y};
    __align__(16) __nv_bfloat16 out[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float2 a = fp8_e4m3x2_to_float2(static_cast<std::uint16_t>(words[i] & 0xffffu));
        const float2 b = fp8_e4m3x2_to_float2(static_cast<std::uint16_t>(words[i] >> 16));
        out[4 * i + 0] = __float2bfloat16_rn(a.x * scale);
        out[4 * i + 1] = __float2bfloat16_rn(a.y * scale);
        out[4 * i + 2] = __float2bfloat16_rn(b.x * scale);
        out[4 * i + 3] = __float2bfloat16_rn(b.y * scale);
    }
    *reinterpret_cast<uint4*>(E + static_cast<std::int64_t>(t) * kHidden + tid * 8) =
        *reinterpret_cast<const uint4*>(out);
}

// ---------------------------------------------------------------- ple_mix

inline constexpr int kMixThreads   = 256;
inline constexpr int kMixPerThread = kHidden / kMixThreads;  // 8
static_assert(kMixPerThread * kMixThreads == kHidden);

// Deterministic block sum (fixed shuffle tree, warps summed in order); result in every thread.
__device__ __forceinline__ float ple_block_sum(float v, float* red) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, offset); }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) { red[threadIdx.x >> 5] = v; }
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < kMixThreads / 32; ++w) { s += red[w]; }
    return s;
}

__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Phase 1, one CTA per (stream s, token t): Kn, Qn, the gate, GV and c of one 2048 group.
__launch_bounds__(kMixThreads) __global__
    void ple_gate_kernel(const float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                         PleMixWeights w, __nv_bfloat16* c_record, float* gate_sig) {
    __shared__ float red[kMixThreads / 32];
    pdl_wait();
    pdl_trigger();
    X             = pdl_coherent(X);
    K             = pdl_coherent(K);
    V             = pdl_coherent(V);
    const int s   = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    // K, X and c share the [T][8192] = [T][4][2048] indexing.
    const std::int64_t group = static_cast<std::int64_t>(t) * kStreamHidden + s * kHidden;
    const float* nk          = w.norm_key + s * kHidden;
    const float* nq          = w.norm_query + s * kHidden;
    const float* nc          = w.norm_conv + s * kHidden;

    float kv[kMixPerThread], xv[kMixPerThread];
    float sk = 0.0f, sx = 0.0f;
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d = tid + i * kMixThreads;
        kv[i]       = __bfloat162float(K[group + d]);
        xv[i]       = X[group + d];
        sk += kv[i] * kv[i];
        sx += xv[i] * xv[i];
    }
    sk             = ple_block_sum(sk, red);
    sx             = ple_block_sum(sx, red);
    const float rk = 1.0f / sqrtf(sk / static_cast<float>(kHidden) + dims::kRmsEps);
    const float rx = 1.0f / sqrtf(sx / static_cast<float>(kHidden) + dims::kRmsEps);

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d    = tid + i * kMixThreads;
        const float kn = round_bf16(kv[i] * rk * nk[d]);
        const float qn = round_bf16(xv[i] * rx * nq[d]);
        dot += kn * qn;
    }
    dot = ple_block_sum(dot, red);

    float g = dot / 45.254833995939045f;  // sqrt(2048)
    g       = g == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
    const float sig = 1.0f / (1.0f + expf(-g));

    const __nv_bfloat16* v = V + static_cast<std::int64_t>(t) * kHidden;
    float gv[kMixPerThread];
    float sg = 0.0f;
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d = tid + i * kMixThreads;
        gv[i]       = round_bf16(sig * __bfloat162float(v[d]));
        sg += gv[i] * gv[i];
    }
    sg             = ple_block_sum(sg, red);
    const float rc = 1.0f / sqrtf(sg / static_cast<float>(kHidden) + dims::kRmsEps);
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d         = tid + i * kMixThreads;
        c_record[group + d] = __float2bfloat16_rn(gv[i] * rc * nc[d]);
    }
    if (tid == 0) { gate_sig[t * dims::kStreams + s] = sig; }
}

inline constexpr int kConvThreads    = 256;
inline constexpr int kChunksPerToken = kStreamHidden / 8;  // 1024

__device__ __forceinline__ void bf16x8_to_float(const uint4& packed, float (&out)[8]) {
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

inline constexpr std::int64_t kPleSlotElems =
    static_cast<std::int64_t>(kPleConvState) * kStreamHidden;

// Phase 2, one thread per (token, 8 channels): GV + silu(dilated conv over c), added to X.
__launch_bounds__(kConvThreads) __global__
    void ple_conv_kernel(float* X, const __nv_bfloat16* V, const float* conv_weight,
                         const __nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
                         const float* gate_sig, std::int32_t T,
                         const std::int32_t* single_slot) {
    pdl_wait();
    pdl_trigger();
    V        = pdl_coherent(V);
    c_record = pdl_coherent(c_record);
    gate_sig = pdl_coherent(gate_sig);
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<std::int64_t>(T) * kChunksPerToken) { return; }
    const int t     = static_cast<int>(idx / kChunksPerToken);
    const int chunk = static_cast<int>(idx - static_cast<std::int64_t>(t) * kChunksPerToken);
    const int ch0   = chunk * 8;
    const int s     = ch0 / kHidden;
    const int d0    = ch0 - s * kHidden;

    const __nv_bfloat16* state_row =
        conv_state + (single_slot ? static_cast<std::int64_t>(*single_slot) * kPleSlotElems : 0);

    const float sig = gate_sig[t * dims::kStreams + s];
    float v[8];
    bf16x8_to_float(*reinterpret_cast<const uint4*>(V + static_cast<std::int64_t>(t) * kHidden + d0),
                    v);

    float taps[dims::kPleConvTaps][8];
#pragma unroll
    for (int j = 0; j < dims::kPleConvTaps; ++j) {
        const int p              = t - kPleConvState + j * dims::kPleConvDilation;
        const __nv_bfloat16* src = p >= 0
                                       ? c_record + static_cast<std::int64_t>(p) * kStreamHidden
                                       : state_row + (kPleConvState + p) * kStreamHidden;
        bf16x8_to_float(*reinterpret_cast<const uint4*>(src + ch0), taps[j]);
    }

    float* x         = X + static_cast<std::int64_t>(t) * kStreamHidden + ch0;
    const float4* wv = reinterpret_cast<const float4*>(conv_weight) + ch0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float4 wt = wv[e];
        float acc       = 0.0f;
        acc             = fmaf(wt.x, taps[0][e], acc);
        acc             = fmaf(wt.y, taps[1][e], acc);
        acc             = fmaf(wt.z, taps[2][e], acc);
        acc             = fmaf(wt.w, taps[3][e], acc);
        const float gv  = round_bf16(sig * v[e]);
        const float act = acc / (1.0f + expf(-acc));
        x[e] += gv + act;
    }
}

// Tree-verify Phase 2: dilated conv over c using precomputed ancestor taps tree->ple_taps[t][0..3].
__launch_bounds__(kConvThreads) __global__
    void ple_conv_tree_kernel(float* X, const __nv_bfloat16* V, const float* conv_weight,
                              const __nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
                              const float* gate_sig, const TreeSpecDev* tree, std::int32_t T,
                              const std::int32_t* single_slot) {
    pdl_wait();
    pdl_trigger();
    V        = pdl_coherent(V);
    c_record = pdl_coherent(c_record);
    gate_sig = pdl_coherent(gate_sig);
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<std::int64_t>(T) * kChunksPerToken) { return; }
    const int t     = static_cast<int>(idx / kChunksPerToken);
    const int chunk = static_cast<int>(idx - static_cast<std::int64_t>(t) * kChunksPerToken);
    const int ch0   = chunk * 8;
    const int s     = ch0 / kHidden;
    const int d0    = ch0 - s * kHidden;

    const __nv_bfloat16* state_row =
        conv_state + (single_slot ? static_cast<std::int64_t>(*single_slot) * kPleSlotElems : 0);

    const float sig = gate_sig[t * dims::kStreams + s];
    float v[8];
    bf16x8_to_float(*reinterpret_cast<const uint4*>(V + static_cast<std::int64_t>(t) * kHidden + d0),
                    v);

    float taps[dims::kPleConvTaps][8];
#pragma unroll
    for (int j = 0; j < dims::kPleConvTaps; ++j) {
        const int p              = static_cast<int>(tree->ple_taps[t][j]);
        const __nv_bfloat16* src = p >= 0
                                       ? c_record + static_cast<std::int64_t>(p) * kStreamHidden
                                       : state_row + (kPleConvState + p) * kStreamHidden;
        bf16x8_to_float(*reinterpret_cast<const uint4*>(src + ch0), taps[j]);
    }

    float* x         = X + static_cast<std::int64_t>(t) * kStreamHidden + ch0;
    const float4* wv = reinterpret_cast<const float4*>(conv_weight) + ch0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float4 wt = wv[e];
        float acc       = 0.0f;
        acc             = fmaf(wt.x, taps[0][e], acc);
        acc             = fmaf(wt.y, taps[1][e], acc);
        acc             = fmaf(wt.z, taps[2][e], acc);
        acc             = fmaf(wt.w, taps[3][e], acc);
        const float gv  = round_bf16(sig * v[e]);
        const float act = acc / (1.0f + expf(-acc));
        x[e] += gv + act;
    }
}
// Batched decode Phase 2 + in-place state shift for B independent sequence slots.
__launch_bounds__(kConvThreads) __global__
    void ple_conv_batched_kernel(float* X, const __nv_bfloat16* V, const float* conv_weight,
                                 __nv_bfloat16* conv_states, const std::int32_t* slot_ids,
                                 const __nv_bfloat16* c_record, const float* gate_sig,
                                 std::int32_t B) {
    pdl_wait();
    pdl_trigger();
    V        = pdl_coherent(V);
    c_record = pdl_coherent(c_record);
    gate_sig = pdl_coherent(gate_sig);
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<std::int64_t>(B) * kChunksPerToken) { return; }
    const int b     = static_cast<int>(idx / kChunksPerToken);
    const int chunk = static_cast<int>(idx - static_cast<std::int64_t>(b) * kChunksPerToken);
    const int ch0   = chunk * 8;
    const int s     = ch0 / kHidden;
    const int d0    = ch0 - s * kHidden;

    const std::int32_t slot  = slot_ids[b];
    __nv_bfloat16* state_row = conv_states + static_cast<std::int64_t>(slot) * kPleSlotElems;
    const uint4 c_cur =
        *reinterpret_cast<const uint4*>(c_record + static_cast<std::int64_t>(b) * kStreamHidden + ch0);

    const float sig = gate_sig[b * dims::kStreams + s];
    float v[8];
    bf16x8_to_float(*reinterpret_cast<const uint4*>(V + static_cast<std::int64_t>(b) * kHidden + d0),
                    v);

    float taps[dims::kPleConvTaps][8];
#pragma unroll
    for (int j = 0; j < dims::kPleConvTaps - 1; ++j) {
        const uint4 raw =
            *reinterpret_cast<const uint4*>(state_row + (j * dims::kPleConvDilation) * kStreamHidden + ch0);
        bf16x8_to_float(raw, taps[j]);
    }
    bf16x8_to_float(c_cur, taps[dims::kPleConvTaps - 1]);

    float* x         = X + static_cast<std::int64_t>(b) * kStreamHidden + ch0;
    const float4* wv = reinterpret_cast<const float4*>(conv_weight) + ch0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float4 wt = wv[e];
        float acc       = 0.0f;
        acc             = fmaf(wt.x, taps[0][e], acc);
        acc             = fmaf(wt.y, taps[1][e], acc);
        acc             = fmaf(wt.z, taps[2][e], acc);
        acc             = fmaf(wt.w, taps[3][e], acc);
        const float gv  = round_bf16(sig * v[e]);
        const float act = acc / (1.0f + expf(-acc));
        x[e] += gv + act;
    }

#pragma unroll
    for (int i = 0; i < kPleConvState - 1; ++i) {
        const uint4 nxt =
            *reinterpret_cast<const uint4*>(state_row + (i + 1) * kStreamHidden + ch0);
        *reinterpret_cast<uint4*>(state_row + i * kStreamHidden + ch0) = nxt;
    }
    *reinterpret_cast<uint4*>(state_row + (kPleConvState - 1) * kStreamHidden + ch0) = c_cur;
}

template <bool kDeviceCount>
__global__ void ple_fold_kernel(__nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
                                const std::int32_t* n_commit, std::int32_t n_scalar,
                                std::int32_t max_commit, const std::int32_t* single_slot,
                                const std::int8_t* winning_path) {
    pdl_wait();
    pdl_trigger();
    c_record = pdl_coherent(c_record);
    if constexpr (kDeviceCount) n_commit = pdl_coherent(n_commit);
    const int chunk = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (chunk >= kChunksPerToken) { return; }
    int n = kDeviceCount ? *n_commit : n_scalar;
    n     = n < 0 ? 0 : (n > max_commit ? max_commit : n);
    if (n == 0) { return; }
    __nv_bfloat16* state_row =
        conv_state + (single_slot ? static_cast<std::int64_t>(*single_slot) * kPleSlotElems : 0);
    const int ch0 = chunk * 8;
#pragma unroll
    for (int i = 0; i < kPleConvState; ++i) {
        const int j = n + i;
        uint4 val;
        if (j < kPleConvState) {
            val = *reinterpret_cast<const uint4*>(state_row + j * kStreamHidden + ch0);
        } else {
            const int idx = j - kPleConvState;
            const int col = winning_path ? static_cast<int>(winning_path[idx]) : idx;
            val = *reinterpret_cast<const uint4*>(
                c_record + static_cast<std::int64_t>(col) * kStreamHidden + ch0);
        }
        *reinterpret_cast<uint4*>(state_row + i * kStreamHidden + ch0) = val;
    }
}

inline constexpr int kFoldThreads = 128;

} // namespace

void ple_dequant(const std::uint8_t* rows, std::int32_t T, float weight_scale, __nv_bfloat16* E,
                 cudaStream_t stream) {
    if (T == 0) { return; }
    if (reinterpret_cast<std::uintptr_t>(rows) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(E) % 16 != 0) {
        throw std::invalid_argument("ple_dequant: rows and E must be 16-byte aligned");
    }
    CUDA_CHECK(pdl_launch(ple_dequant_fp8_kernel, dim3(static_cast<unsigned int>(T)),
                          dim3(kDequantThreads), 0, stream, rows, weight_scale, E));
    CUDA_CHECK(cudaGetLastError());
}

std::size_t ple_mix_workspace_bytes(std::int32_t T) {
    return align_up<256>(static_cast<std::size_t>(T) * dims::kStreams * sizeof(float));
}

void ple_mix(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V, const PleMixWeights& w,
             __nv_bfloat16* conv_state, __nv_bfloat16* c_record, std::int32_t T,
             bool commit_state, void* workspace, std::size_t workspace_bytes,
             cudaStream_t stream, const std::int32_t* single_slot) {
    if (T == 0) { return; }
    if (T < 0 || T > 65535) { throw std::invalid_argument("ple_mix: T must be in [0, 65535]"); }
    if (!commit_state && T > dims::kMaxStepTokens) {
        throw std::invalid_argument("ple_mix: record-only (decode/verify) mode needs T <= kMaxStepTokens");
    }
    if (workspace_bytes < ple_mix_workspace_bytes(T)) {
        throw std::invalid_argument("ple_mix: workspace too small");
    }
    auto* gate_sig = static_cast<float*>(workspace);
    CUDA_CHECK(pdl_launch(ple_gate_kernel, dim3(dims::kStreams, static_cast<unsigned int>(T)),
                          dim3(kMixThreads), 0, stream, X, K, V, w, c_record, gate_sig));
    CUDA_CHECK(cudaGetLastError());
    const std::int64_t items = static_cast<std::int64_t>(T) * kChunksPerToken;
    CUDA_CHECK(pdl_launch(ple_conv_kernel,
                          dim3(static_cast<unsigned int>(div_up<std::int64_t>(items, kConvThreads))),
                          dim3(kConvThreads), 0, stream, X, V, w.conv_weight, conv_state, c_record,
                          gate_sig, T, single_slot));
    CUDA_CHECK(cudaGetLastError());
    if (commit_state) {
        CUDA_CHECK(pdl_launch(ple_fold_kernel<false>, dim3(div_up(kChunksPerToken, kFoldThreads)),
                              dim3(kFoldThreads), 0, stream, conv_state, c_record,
                              static_cast<const std::int32_t*>(nullptr), T, T, single_slot,
                              static_cast<const std::int8_t*>(nullptr)));
        CUDA_CHECK(cudaGetLastError());
    }
}

void ple_mix_batched(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                     const PleMixWeights& w, __nv_bfloat16* conv_states,
                     const std::int32_t* slot_ids, __nv_bfloat16* c_record, std::int32_t B,
                     void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    if (B == 0) { return; }
    if (B < 0 || B > dims::kMaxStepTokens) {
        throw std::invalid_argument("ple_mix_batched: B must be in [0, kMaxStepTokens]");
    }
    if (slot_ids == nullptr) {
        throw std::invalid_argument("ple_mix_batched: slot_ids must be non-null");
    }
    if (workspace_bytes < ple_mix_workspace_bytes(B)) {
        throw std::invalid_argument("ple_mix_batched: workspace too small");
    }
    auto* gate_sig = static_cast<float*>(workspace);
    CUDA_CHECK(pdl_launch(ple_gate_kernel, dim3(dims::kStreams, static_cast<unsigned int>(B)),
                          dim3(kMixThreads), 0, stream, X, K, V, w, c_record, gate_sig));
    CUDA_CHECK(cudaGetLastError());
    const std::int64_t items = static_cast<std::int64_t>(B) * kChunksPerToken;
    CUDA_CHECK(pdl_launch(ple_conv_batched_kernel,
                          dim3(static_cast<unsigned int>(div_up<std::int64_t>(items, kConvThreads))),
                          dim3(kConvThreads), 0, stream, X, V, w.conv_weight, conv_states, slot_ids,
                          c_record, gate_sig, B));
    CUDA_CHECK(cudaGetLastError());
}

void ple_mix_tree(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V, const PleMixWeights& w,
                  const __nv_bfloat16* conv_state, __nv_bfloat16* c_record, const TreeSpecDev* tree,
                  std::int32_t T, void* workspace, std::size_t workspace_bytes, cudaStream_t stream,
                  const std::int32_t* single_slot) {
    if (T == 0) { return; }
    if (T < 0 || T > dims::kMaxStepTokens) {
        throw std::invalid_argument("ple_mix_tree: T must be in [0, kMaxStepTokens]");
    }
    if (tree == nullptr) { throw std::invalid_argument("ple_mix_tree: tree must be non-null"); }
    if (workspace_bytes < ple_mix_workspace_bytes(T)) {
        throw std::invalid_argument("ple_mix_tree: workspace too small");
    }
    auto* gate_sig = static_cast<float*>(workspace);
    CUDA_CHECK(pdl_launch(ple_gate_kernel, dim3(dims::kStreams, static_cast<unsigned int>(T)),
                          dim3(kMixThreads), 0, stream, X, K, V, w, c_record, gate_sig));
    CUDA_CHECK(cudaGetLastError());
    const std::int64_t items = static_cast<std::int64_t>(T) * kChunksPerToken;
    CUDA_CHECK(pdl_launch(ple_conv_tree_kernel,
                          dim3(static_cast<unsigned int>(div_up<std::int64_t>(items, kConvThreads))),
                          dim3(kConvThreads), 0, stream, X, V, w.conv_weight, conv_state, c_record,
                          gate_sig, tree, T, single_slot));
    CUDA_CHECK(cudaGetLastError());
}

void ple_fold(__nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
              const std::int32_t* n_commit, std::int32_t max_commit, cudaStream_t stream,
              const std::int32_t* single_slot, const std::int8_t* winning_path) {
    CUDA_CHECK(pdl_launch(ple_fold_kernel<true>, dim3(div_up(kChunksPerToken, kFoldThreads)),
                          dim3(kFoldThreads), 0, stream, conv_state, c_record, n_commit, 0,
                          max_commit, single_slot, winning_path));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels
