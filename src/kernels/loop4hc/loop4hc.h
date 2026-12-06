#pragma once

// FP32 Depth-AttnRes recurrent-depth bridge kernels for Loop4-HC v3.0:
//   - loop4hc_workspace_entry: 4-stream depth attention over [anchor, exit_0..exit_{p-1}]
//     plus RMS-matched low-rank cross-stream residual bridge before Core pass p >= 1.
//   - loop4hc_cross_pass_mixer: 4-stream depth attention over [x, tap_0..tap_{p-1}]
//     plus RMS-matched low-rank cross-stream residual bridge after QSA exits (L15, 19, 23, 27).
//   - loop4hc_cd_hidden: per-stream RMS-matched LoopCD-Hidden extrapolation before Coda.
//
// All inputs and outputs are FP32 [T][4][2048] (matching qwengine's 4-stream residual ws.X).
// Zero host allocations or synchronizations; 100% CUDA-graph capturable.

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

inline constexpr std::int32_t kLoop4HCStreams       = 4;
inline constexpr std::int32_t kLoop4HCHidden       = 2048;
inline constexpr std::int32_t kLoop4HCStreamHidden = kLoop4HCStreams * kLoop4HCHidden;  // 8192
inline constexpr std::int32_t kLoop4HCMaxPasses    = 4;
inline constexpr std::int32_t kLoop4HCMaxMixers    = 4;

// Pre-folded device weights for Loop4HCPreFoldedWorkspaceEntry at one fixed pass p >= 1.
struct Loop4HCEntryWeights {
    const float* q_proj        = nullptr;  // FP32 [4][query_dim][2048] (transposed from HF [4,2048,Q])
    const float* k_proj        = nullptr;  // FP32 [4][query_dim][2048]
    const float* q_horizon_emb = nullptr;  // FP32 [4][query_dim]
    const float* slot_biases   = nullptr;  // FP32 [num_candidates][4]
    const float* norm_s_w1     = nullptr;  // FP32 [4][2048] (1 + norm_s.weight)
    const float* norm_a_w1     = nullptr;  // FP32 [4][2048] (1 + norm_a.weight)
    const float* entry_a       = nullptr;  // FP32 [rank][16384]
    const float* entry_b       = nullptr;  // FP32 [rank][8192] (transposed from HF [8192, rank])
    const float* g_open_eff    = nullptr;  // FP32 [4][2048] tanh(base + pass + rem)
    const float* g_mix_eff     = nullptr;  // FP32 [4][2048] tanh(base + pass + rem)
    std::int32_t rank          = 128;
    std::int32_t query_dim     = 64;
    float rms_eps              = 1e-6f;
};

// Pre-folded device weights for Loop4HCPreFoldedCrossPassMixer at one fixed (layer, pass p >= 1).
struct Loop4HCMixerWeights {
    const float* q_proj        = nullptr;  // FP32 [4][query_dim][2048]
    const float* k_proj        = nullptr;  // FP32 [4][query_dim][2048]
    const float* q_horizon_emb = nullptr;  // FP32 [4][query_dim]
    const float* slot_biases   = nullptr;  // FP32 [num_candidates][4]
    const float* norm_w1       = nullptr;  // FP32 [4][2048] (1 + norm.weight)
    const float* mix_a         = nullptr;  // FP32 [rank][8192]
    const float* mix_b         = nullptr;  // FP32 [rank][8192] (transposed from HF [8192, rank])
    const float* g_state_eff   = nullptr;  // FP32 [4][2048] tanh(base + pass + rem)
    const float* gamma_eff     = nullptr;  // FP32 [4][2048] tanh(base + pass + rem)
    std::int32_t rank          = 128;
    std::int32_t query_dim     = 64;
    float rms_eps              = 1e-6f;
};

// Scratch workspace for Loop4-HC bridges (sized for up to `max_tokens` rows).
struct Loop4HCScratch {
    float* cand     = nullptr;  // FP32 [max_candidates][max_tokens][8192]
    float* c_unit   = nullptr;  // FP32 [4][max_candidates][max_tokens][2048]
    float* q_buf    = nullptr;  // FP32 [4][max_tokens][query_dim]
    float* k_buf    = nullptr;  // FP32 [4][max_candidates][max_tokens][query_dim]
    float* s_tilde  = nullptr;  // FP32 [max_tokens][8192]
    float* cat_flat = nullptr;  // FP32 [max_tokens][16384]
    float* h_rank   = nullptr;  // FP32 [max_tokens][rank]
    float* delta    = nullptr;  // FP32 [max_tokens][8192]
};

std::size_t loop4hc_scratch_bytes(std::int32_t max_tokens, std::int32_t max_passes,
                                  std::int32_t rank = 128, std::int32_t query_dim = 64);

Loop4HCScratch loop4hc_scratch_bind(void* backing, std::size_t backing_bytes,
                                    std::int32_t max_tokens, std::int32_t max_passes,
                                    std::int32_t rank = 128, std::int32_t query_dim = 64);

// `prev_exits` holds `num_prev` device pointers (1..3), each FP32 [T][8192].
// `out` may alias `prev_exits[num_prev - 1]` (or any other buffer except `anchor`).
void loop4hc_workspace_entry(const float* anchor, const float* const* prev_exits,
                             std::int32_t num_prev, const Loop4HCEntryWeights& w,
                             std::int32_t tokens, float* out, const Loop4HCScratch& scratch,
                             cublasHandle_t cublas, cudaStream_t stream);

// `prev_taps` holds `num_prev` device pointers (1..3), each FP32 [T][8192].
// `out` may alias `x_in`.
void loop4hc_cross_pass_mixer(const float* x_in, const float* const* prev_taps,
                              std::int32_t num_prev, const Loop4HCMixerWeights& w,
                              std::int32_t tokens, float* out, const Loop4HCScratch& scratch,
                              cublasHandle_t cublas, cudaStream_t stream);

// Compute-stream float4 copy of FP32 [tokens][8192] stream buffer (CUDA-graph friendly).
void loop4hc_copy_stream(const float* src, float* dst, std::int32_t tokens, cudaStream_t stream);

// Per-stream RMS-matched LoopCD-Hidden extrapolation:
//   out = rms_match(final_x + omega * (final_x - ref_x), final_x)
// No-op if omega == 0.0f and out == final_x.
void loop4hc_cd_hidden(const float* final_x, const float* ref_x, float omega, float rms_eps,
                       std::int32_t tokens, float* out, cudaStream_t stream);

}  // namespace qwengine::kernels
