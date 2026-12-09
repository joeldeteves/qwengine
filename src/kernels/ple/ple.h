#pragma once

// Per-layer n-gram embedding (PLE), applied before layer 1's attention GR.
//
//   E   = 16 FP8-E4M3 rows x 128 scaled by weight_scale (ple_dequant) -> bf16 [T][2048]
//   K   = key(E) bf16 [T][8192], V = value(E) bf16 [T][2048]          (linear area)
//   Kn  = bf16(rmsnorm_2048-groups(K) * norm_key)
//   Qn  = bf16(rmsnorm_2048-groups(X) * norm_query)
//   g_s = sum_d Kn_s * Qn_s / sqrt(2048);  g_s = sign(g_s) * sqrt(max(|g_s|, 1e-6))
//   GV_s = bf16(sigmoid(g_s) * V)
//   c   = bf16(rmsnorm_2048-groups(GV) * norm_conv)
//   out = GV + silu(w0*c[t-9] + w1*c[t-6] + w2*c[t-3] + w3*c[t])   (depthwise, 8192 channels)
//   X  += out
// All norms use eps 1e-6 with FP32 effective multipliers (1+w). The conv state is the last 9 c
// vectors, BF16 [9][8192] oldest first (zero at sequence start).
#include "core/tree_spec.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

// E[t][i] = bf16(e4m3(rows[t*2048 + i]) * weight_scale) from raw FP8 E4M3 rows [T][16][128].
// `rows` may live in host-mapped pinned memory or device memory and must be 16-byte aligned.
// E is BF16 [T][2048].
void ple_dequant(const std::uint8_t* rows, std::int32_t T, float weight_scale, __nv_bfloat16* E,
                 cudaStream_t stream);

struct PleMixWeights {
    const float* norm_key    = nullptr; // [8192] (1+w)
    const float* norm_query  = nullptr; // [8192] (1+w)
    const float* norm_conv   = nullptr; // [8192] (1+w)
    const float* conv_weight = nullptr; // [8192][4], tap 3 multiplies c[t]
};

// Workspace for ple_mix over T tokens (per-(token, stream) gate values).
[[nodiscard]] std::size_t ple_mix_workspace_bytes(std::int32_t T);

/**
 * X FP32 [T][4][2048] += out (see above). K bf16 [T][8192], V bf16 [T][2048]. c_record
 * receives c, BF16 [T][8192]; column t's conv reads c_record for t-9+3j >= 0 and
 * conv_state[9 + t-9+3j] otherwise.
 *   commit_state == false (decode/verify, T <= kMaxStepTokens): conv_state is read only;
 *     ple_fold later commits the accepted prefix of c_record.
 *   commit_state == true (prefill chunk, any T): afterwards conv_state = last 9 of
 *     (conv_state || c[0:T]).
 */
void ple_mix(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V, const PleMixWeights& w,
             __nv_bfloat16* conv_state, __nv_bfloat16* c_record, std::int32_t T,
             bool commit_state, void* workspace, std::size_t workspace_bytes,
             cudaStream_t stream, const std::int32_t* single_slot = nullptr);

// Batched decode (B independent slots, 1 token per slot): token b mixes against and updates
// conv_states[slot_ids[b]] in place. Bit-exact with B sequential ple_mix(T=1, commit=true) calls.
void ple_mix_batched(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                     const PleMixWeights& w, __nv_bfloat16* conv_states,
                     const std::int32_t* slot_ids, __nv_bfloat16* c_record, std::int32_t B,
                     void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

// Tree-verify PLE mix (record-only, T <= 16): dilated conv reads ancestor taps via tree->ple_taps.
void ple_mix_tree(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V, const PleMixWeights& w,
                  const __nv_bfloat16* conv_state, __nv_bfloat16* c_record, const TreeSpecDev* tree,
                  std::int32_t T, void* workspace, std::size_t workspace_bytes, cudaStream_t stream,
                  const std::int32_t* single_slot = nullptr);

// conv_state = last 9 of (conv_state || c_record[winning_path[0:n]]) with n = clamp(*n_commit, 0, max_commit).
// When winning_path == nullptr, commits linear prefix 0..n-1.
void ple_fold(__nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
              const std::int32_t* n_commit, std::int32_t max_commit, cudaStream_t stream,
              const std::int32_t* single_slot = nullptr, const std::int8_t* winning_path = nullptr);

} // namespace qwengine::kernels
