#pragma once

// Small device-side glue for decode/verify steps: round transition after acceptance, selection of
// the accepted column's MTP state, and single-token step bookkeeping.
#include "core/model_dims.h"
#include "core/tree_spec.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwengine::model {

inline constexpr int32_t kStepMaxTokens = dims::kMaxStepTokens;
inline constexpr int32_t kStepMaxParallel = dims::kMaxParallel;
inline constexpr int32_t kMtpDrafts = 3;
inline constexpr int32_t kMaxMtpDrafts = 7;

// Device-resident step inputs, refreshed from device-mapped host memory at the start of every graph.
struct alignas(16) StepInDev {
  int32_t tokens[kStepMaxTokens];     // [anchor, d1..dk]
  int32_t positions[kStepMaxTokens];  // base + j
  int32_t drafts[kStepMaxTokens];     // d1..dk (tokens[1..k])
  int32_t k;                          // drafts in this step (T = k + 1)
  int32_t length;                     // committed length (RNG position base)
  uint32_t seq;                       // exchange sequence number
  int32_t draft_kind;                 // 1: drafts are the previous step's MTP/DFlash2 drafts d1..dk
  int32_t slot;                       // sequence slot index (0..max_parallel-1)
  int32_t rope_delta;                 // M-RoPE scalar position delta for multimodal sequences
  int32_t _pad[2];
  TreeSpecDev tree;                   // Tree-MTP topology (tree.active == 0 => linear fast path)
};
static_assert(sizeof(StepInDev) % 16 == 0, "StepInDev must be 16-byte aligned");

// Device-resident batched decode inputs (B independent sequence slots, 1 token per slot).
struct alignas(16) BatchedStepInDev {
  int32_t tokens[kStepMaxParallel];      // [B]
  int32_t positions[kStepMaxParallel];   // [B]
  int32_t slot_ids[kStepMaxParallel];    // [B]
  int32_t rope_deltas[kStepMaxParallel]; // [B] M-RoPE scalar position delta per slot
};
static_assert(sizeof(BatchedStepInDev) % 16 == 0, "BatchedStepInDev must be 16-byte aligned");

// Device-resident batched decode outputs (one sampled token per active slot).
struct alignas(16) BatchedStepOutDev {
  int32_t sampled[kStepMaxParallel];    // [B]
  int32_t _pad[4];
};
static_assert(sizeof(BatchedStepOutDev) % 16 == 0, "BatchedStepOutDev must be 16-byte aligned");

// Device-resident step outputs, stored to device-mapped host memory at the end of every graph.
struct alignas(16) StepOutDev {
  int32_t licensed[kStepMaxTokens];  // accepted drafts then the correction/bonus token
  int32_t licensed_count;            // accepted + 1
  int32_t accepted;
  int32_t anchor;                    // last licensed token (next step's anchor)
  int32_t length;
  int32_t mtp_drafts[kStepMaxTokens];  // next model drafts (3 for MTP, 7 for DFlash2)
  int32_t target[kStepMaxTokens];    // per-column argmax of the verify logits (diagnostics)
  float target_gap[kStepMaxTokens];  // optional diagnostics: top-1 minus top-2 before MTP
  int8_t winning_path[kStepMaxTokens]; // accepted node indices [0, c1, ..., c_acc]
  TreeSpecDev next_tree;             // next-round dynamic tree from Rank-0 MTP beam drafter
};

inline constexpr int32_t kBeamMaxWidth = 4;
inline constexpr int32_t kBeamPoolCap  = 128;

struct alignas(16) BeamStateDev {
  int32_t pool_token[kBeamPoolCap];
  int32_t pool_parent[kBeamPoolCap];
  int32_t pool_depth[kBeamPoolCap];
  float pool_logp[kBeamPoolCap];
  int32_t pool_size;
  int32_t active_beams;
  int32_t beam_token[kBeamMaxWidth];
  int32_t beam_pool_idx[kBeamMaxWidth];
  int32_t beam_positions[kBeamMaxWidth];
  float beam_logp[kBeamMaxWidth];
  int32_t cand_tok[kBeamMaxWidth][kBeamMaxWidth];
  float cand_logp[kBeamMaxWidth][kBeamMaxWidth];
  uint32_t beam_anc_mask[kBeamMaxWidth];
  TreeSpecDev beam_tree;
};
static_assert(sizeof(BeamStateDev) % 16 == 0, "BeamStateDev must be 16-byte aligned");

// Device scratch of the step (MTP bridge/AR bookkeeping).
struct alignas(16) StepScratch {
  int32_t alignment_ids[kStepMaxTokens];  // MTP bridge input tokens
  int32_t mtp_token[kStepMaxTokens];      // per-column MTP draft
  int32_t ar_positions[kStepMaxTokens];
  int32_t ar_token[kStepMaxTokens];
  int32_t bridge_pos;                     // in->positions[0] + out->accepted
  int32_t accept_done;                    // fused greedy verify column barrier (reset to 0)
  int32_t argmax_done[kStepMaxTokens];    // fused greedy argmax CTA barrier (reset to 0)
  unsigned long long argmax_key[kStepMaxTokens];  // fused greedy argmax winning key (reset to 0)
  unsigned long long local_key[kStepMaxTokens];   // TP2 rank-0 local shard winning key per col
  BeamStateDev beam;                              // Rank-0 batched dynamic beam drafter state
};

// Device-resident distributions the MTP drafts were drawn from. next[i] belongs to
// out.mtp_drafts[i] and is read by the following step's acceptance; bridge[c] is the bridge
// column c's (the column of the accepted count becomes next[0]).
struct alignas(16) StepDraftDists {
  kernels::DraftDistribution bridge[kStepMaxTokens];
  kernels::DraftDistribution next[kStepMaxTokens];
};

// dst <- src, `bytes` a multiple of 16: step inputs/outputs between device memory and
// device-mapped host memory. A kernel moves them, not a memcpy: copy engines serve the expert-swap
// transfers, behind which a small upload waits 30-50 µs.
void step_copy(void* dst, const void* src, std::size_t bytes, cudaStream_t s);

// Prepares a single-slot step (T = 1..8) for slot `in->slot`: sets GDN control source/destination
// slots, and on rank 0 (when configs_array != nullptr) copies configs_array[slot] -> active_config
// and (when slot_dists != nullptr) copies slot_dists[slot].next -> active_dists->next.
void step_prepare_single_slot(const StepInDev* in, kernels::GdnStepControl* gdn_control,
                              const kernels::SamplingConfig* configs_array,
                              kernels::SamplingConfig* active_config,
                              const StepDraftDists* slot_dists, StepDraftDists* active_dists,
                              cudaStream_t s);

// Saves active_dists->next -> slot_dists[in->slot].next after drafting so interleaved multi-slot
// speculative decoding preserves per-slot draft distributions.
void step_save_slot_dists(const StepInDev* in, const StepDraftDists* active_dists,
                          StepDraftDists* slot_dists, cudaStream_t s);

// T = 1 bookkeeping after sample(): licensed = {sampled}, count 1, accepted 0, anchor = sampled,
// length += 1.
void step_finish_single(const StepInDev* in, StepOutDev* out, cudaStream_t s);

// Optional verification diagnostics. No launch on the production path.
void step_logit_gaps(const float* logits, int32_t rows, StepOutDev* out, cudaStream_t s);

// After speculative_accept (verify, T = k + 1): GDN fold commit count = accepted + 1.
void step_set_gdn_commit(const StepOutDev* out, kernels::GdnStepControl* control, cudaStream_t s);

// MTP round transition: alignment_ids[j] = j < A ? in.tokens[j+1] : out.anchor (j < T);
// ar_positions[i] = in.positions[0] + A + 1 + i.
void step_mtp_transition(const StepInDev* in, const StepOutDev* out, int32_t T,
                         StepScratch* scratch, cudaStream_t s);

// dst[0] = src[A] for an FP32 [T][8192] stream tensor (A = out->accepted).
void step_select_hidden(const float* src, const StepOutDev* out, float* dst, cudaStream_t s);

// Select accepted row A of MTP QSA state (X_mtp -> x_ar, plus q/qkv/q_idx/inj row A -> row 0)
// so MTP indexer_score_topk, qsa_attention, and w.o run at T = 1 instead of T = 4.
void step_select_mtp_qsa(__nv_bfloat16* q, __nv_bfloat16* qkv, __nv_bfloat16* q_idx, float* inj,
                         const float* x_mtp, const StepOutDev* out, float* x_ar, cudaStream_t s,
                         int32_t tp = 1);

// Record MTP draft slot `slot` (0..kMtpDrafts-1): out->mtp_drafts[slot] = scratch->ar_token[slot] =
// scratch->mtp_token[0]. When dst != nullptr and src != nullptr, also copies src row 0 -> dst.
void step_ar_advance(const float* src, float* dst, StepOutDev* out, StepScratch* scratch,
                     int32_t slot, cudaStream_t s);

// Fused raw-greedy (temperature <= 0, no penalties) T=1 argmax + finish_single (+ optional MTP
// transition) in one vectorized float4 launch (replaces 2-launch sample + finish_single + mtp_trans).
void step_greedy_decode_1(const float* logits, int32_t vocab, const StepInDev* in, StepOutDev* out,
                          StepScratch* scratch, const kernels::SamplingConfig* config,
                          bool do_mtp_transition, cudaStream_t s);

// Fused raw-greedy verify argmax + greedy accept + length + GDN commit (+ optional MTP transition)
// in one vectorized float4 launch (replaces memset + argmax + memcpy + 2-launch accept + commit + trans).
void step_greedy_verify_accept(const float* logits, int32_t T, int32_t vocab, const StepInDev* in,
                               StepOutDev* out, StepScratch* scratch,
                               kernels::GdnStepControl* gdn_control,
                               const kernels::SamplingConfig* config, bool do_mtp_transition,
                               cudaStream_t s);

// Distributed TP2 raw-greedy shard argmax on rank 1: scans [T][shard_vocab] with global id offset
// `vocab_offset`, posted-writes T winning uint64_t order keys to `peer_recv[0..T)`, and signals
// `peer_flag` via `local_seq`.
void step_greedy_shard_argmax_push(const float* logits_shard, int32_t T, int32_t shard_vocab,
                                   int32_t vocab_offset, StepScratch* scratch,
                                   unsigned long long* peer_recv, uint32_t* peer_flag,
                                   uint32_t* local_seq, cudaStream_t s);

// Distributed TP2 raw-greedy T=1 decode on rank 0: scans rank 0's [shard_vocab], waits for rank 1's
// posted winning key in `peer_recv[0]`, merges, and finishes identically to step_greedy_decode_1.
void step_greedy_decode_1_tp2(const float* logits_shard, int32_t shard_vocab, const StepInDev* in,
                              StepOutDev* out, StepScratch* scratch,
                              const kernels::SamplingConfig* config, bool do_mtp_transition,
                              const unsigned long long* peer_recv, const uint32_t* local_flag,
                              uint32_t* local_seq, cudaStream_t s);

// Distributed TP2 raw-greedy T=2..8 verify+accept on rank 0: scans rank 0's [T][shard_vocab],
// waits for rank 1's posted winning keys in `peer_recv[0..T)`, merges, and finishes identically
// to step_greedy_verify_accept.
void step_greedy_verify_accept_tp2(const float* logits_shard, int32_t T, int32_t shard_vocab,
                                   const StepInDev* in, StepOutDev* out, StepScratch* scratch,
                                   kernels::GdnStepControl* gdn_control,
                                   const kernels::SamplingConfig* config, bool do_mtp_transition,
                                   const unsigned long long* peer_recv, const uint32_t* local_flag,
                                   uint32_t* local_seq, cudaStream_t s);

// Mirrors emitted token_counts updates onto rank 1 so TP2 distributed top-K sampling sees exact
// presence/frequency penalties on both shards.
void step_sync_token_counts(const StepOutDev* out, const kernels::SamplingConfig* config,
                            cudaStream_t s);
void step_batched_sync_token_counts(const BatchedStepInDev* in, const BatchedStepOutDev* out,
                                    int32_t B, const kernels::SamplingConfig* configs,
                                    cudaStream_t s);

// Fused raw-greedy draft argmax + optional hidden copy (src -> dst) + ar_advance in one launch
// (replaces 2-launch sample_drafts + step_ar_advance).
void step_greedy_draft_advance(const float* logits, int32_t vocab, const int32_t* id_map,
                               const float* src_hidden, float* dst_hidden, StepOutDev* out,
                               StepScratch* scratch, kernels::DraftDistribution* dist,
                               int32_t slot, cudaStream_t s);

// Draft head construction: dst row i = src row vocab[i] (FP8 codes of k bytes + BF16 scale).
// When `src_codes_hi != nullptr` (TP2 sharded lm_head), rows >= `split_row` read from the peer shard.
void gather_fp8_rows(const uint8_t* src_codes, const __nv_bfloat16* src_scales, const int32_t* vocab,
                     int32_t rows, int32_t k, uint8_t* dst_codes, __nv_bfloat16* dst_scales,
                     cudaStream_t s, const uint8_t* src_codes_hi = nullptr,
                     const __nv_bfloat16* src_scales_hi = nullptr, int32_t split_row = 0);

// BF16 mirror of gather_fp8_rows for `--dense bf16` draft heads (rows >= split_row read from peer).
void gather_bf16_rows(const __nv_bfloat16* src, const int32_t* vocab, int32_t rows, int32_t k,
                      __nv_bfloat16* dst, cudaStream_t s, const __nv_bfloat16* src_hi = nullptr,
                      int32_t split_row = 0);

// Runtime directional ablation (rank-1 or rank-2 when dir2/weight2 non-null) on a 4-stream GR delta:
//   X[t][s] += delta[t][s] - (*w1) * dot(d1, delta) * d1 - (*w2) * dot(d2, delta) * d2
void step_ablate_delta_add(float* X, const float* delta, const float* dir, const float* weight,
                           int32_t T, cudaStream_t s, const float* dir2 = nullptr,
                           const float* weight2 = nullptr);

// Exact FP32 log-softmax top-K extraction per row (out_vals FP32 [rows][K], out_ids I32 [rows][K]).
void step_log_softmax_topk(const float* logits, int32_t rows, int32_t vocab, int32_t K,
                           float* out_vals, int32_t* out_ids, cudaStream_t s);

// Exact FP32 log-softmax gathered at ref_ids [rows][K] plus row argmax [rows].
void step_log_softmax_gather(const float* logits, int32_t rows, int32_t vocab,
                             const int32_t* ref_ids, int32_t K, float* out_logprobs,
                             int32_t* out_argmax, cudaStream_t s);

// Tree-MTP bridge prep: gathers x_target[winning_path[min(j,A)]] -> x_bridge[j] and alignment_ids.
void step_mtp_tree_bridge_prep(const StepInDev* in, const StepOutDev* out, const float* x_target,
                               int32_t T, float* x_bridge, StepScratch* scratch, cudaStream_t s);

// Rank-0 dynamic beam drafter: root top-W init, batched depth expansion, and DFS tree finalization.
void step_beam_init_root(const float* logits, int32_t vocab, const int32_t* id_map, int32_t W,
                         const float* x_root, float* x_beam_out, const StepInDev* in,
                         const StepOutDev* out, BeamStateDev* beam, cudaStream_t s);

void step_beam_expand(const float* logits, int32_t vocab, const int32_t* id_map, int32_t W,
                      int32_t depth_step, const float* x_mtp_in, float* x_beam_out,
                      const StepInDev* in, const StepOutDev* out, BeamStateDev* beam,
                      cudaStream_t s);

void step_beam_finalize_tree(const BeamStateDev* beam, int32_t max_nodes, StepOutDev* out,
                             cudaStream_t s);

}  // namespace qwengine::model
