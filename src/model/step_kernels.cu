#include "model/step_kernels.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/pdl.cuh"
#include "kernels/common/score_id_order.cuh"

#include <stdexcept>

namespace qwengine::model {
namespace {

__global__ void copy16_kernel(int4* dst, const int4* src, int n) {
  for (int i = int(threadIdx.x); i < n; i += int(blockDim.x)) dst[i] = src[i];
}

__global__ void prepare_single_slot_kernel(const StepInDev* in,
                                           kernels::GdnStepControl* gdn_control,
                                           const kernels::SamplingConfig* configs_array,
                                           kernels::SamplingConfig* active_config,
                                           const StepDraftDists* slot_dists,
                                           StepDraftDists* active_dists) {
  const int32_t slot = in->slot;
  if (threadIdx.x == 0) {
    gdn_control->source_slot      = slot;
    gdn_control->destination_slot = slot;
    if (configs_array != nullptr && active_config != nullptr) {
      *active_config = configs_array[slot];
    }
  }
  if (slot_dists != nullptr && active_dists != nullptr) {
    constexpr int kVecs = int(sizeof(active_dists->next) / sizeof(int4));
    const auto* src     = reinterpret_cast<const int4*>(slot_dists[slot].next);
    auto* dst           = reinterpret_cast<int4*>(active_dists->next);
    for (int i = int(threadIdx.x); i < kVecs; i += int(blockDim.x)) dst[i] = src[i];
  }
}

__global__ void save_slot_dists_kernel(const StepInDev* in, const StepDraftDists* active_dists,
                                       StepDraftDists* slot_dists) {
  const int32_t slot  = in->slot;
  constexpr int kVecs = int(sizeof(active_dists->next) / sizeof(int4));
  const auto* src     = reinterpret_cast<const int4*>(active_dists->next);
  auto* dst           = reinterpret_cast<int4*>(slot_dists[slot].next);
  for (int i = int(threadIdx.x); i < kVecs; i += int(blockDim.x)) dst[i] = src[i];
}

__global__ void finish_single_kernel(const StepInDev* in, StepOutDev* out) {
  if (threadIdx.x != 0) return;
  out->licensed_count = 1;
  out->accepted = 0;
  out->anchor = out->licensed[0];
  out->length = in->length + 1;
}

__global__ void set_commit_kernel(const StepOutDev* out, kernels::GdnStepControl* control) {
  if (threadIdx.x == 0) control->commit = out->accepted + 1;
}

__global__ void logit_gaps_kernel(const float* logits, StepOutDev* out) {
  __shared__ float first[256], second[256];
  const int lane = threadIdx.x;
  const float* row = logits + std::size_t(blockIdx.x) * dims::kVocab;
  float a = -INFINITY, b = -INFINITY;
  for (int i = lane; i < dims::kVocab; i += blockDim.x) {
    const float v = row[i];
    if (v >= a) { b = a; a = v; }
    else b = fmaxf(b, v);
  }
  first[lane] = a;
  second[lane] = b;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (lane < stride) {
      second[lane] = fmaxf(fminf(first[lane], first[lane + stride]),
                           fmaxf(second[lane], second[lane + stride]));
      first[lane] = fmaxf(first[lane], first[lane + stride]);
    }
    __syncthreads();
  }
  if (lane == 0) out->target_gap[blockIdx.x] = first[0] - second[0];
}

__global__ void mtp_transition_kernel(const StepInDev* in, const StepOutDev* out, int32_t T,
                                      StepScratch* scratch) {
  const int32_t A = out->accepted;
  const int j = threadIdx.x;
  if (j < T) scratch->alignment_ids[j] = j < A ? in->tokens[j + 1] : out->anchor;
  if (j < kStepMaxTokens) scratch->ar_positions[j] = in->positions[0] + A + 1 + j;
  if (j == 0) scratch->bridge_pos = in->positions[0] + A;
}

__global__ void select_hidden_kernel(const float* src, const StepOutDev* out, float* dst) {
  const int32_t A = out->accepted;
  const float4* s = reinterpret_cast<const float4*>(src + std::size_t(A) * dims::kStreamHidden);
  float4* d = reinterpret_cast<float4*>(dst);
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < dims::kStreamHidden / 4;
       i += blockDim.x * gridDim.x)
    d[i] = s[i];
}

template <int TP>
__global__ void select_mtp_qsa_kernel(__nv_bfloat16* q, __nv_bfloat16* qkv, __nv_bfloat16* q_idx,
                                      float* inj, const float* x_mtp, const StepOutDev* out,
                                      float* x_ar) {
  kernels::pdl_wait();
  kernels::pdl_trigger();
  constexpr int kXVecs    = dims::kStreamHidden / 4;                              // 2048 float4
  constexpr int kQVecs    = (dims::kQsaAttnOut / TP) / 8;                         // 512 / TP uint4
  constexpr int kQkvVecs  = (dims::kQsaQProjRows / TP) / 8;                       // 1024 / TP uint4
  constexpr int kQkvRowV  = (dims::kQsaQkvRows / TP) / 8;                         // 1152 / TP uint4
  constexpr int kIdxVecs  = (dims::kIndexerHeads * dims::kIndexerHeadDim) / 8;    // 64 uint4
  const int32_t A = kernels::pdl_coherent(out)->accepted;
  const int tid = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (tid < kXVecs) {
    reinterpret_cast<float4*>(x_ar)[tid] =
        reinterpret_cast<const float4*>(kernels::pdl_coherent(x_mtp))[std::size_t(A) * kXVecs + tid];
    return;
  }
  if (A == 0) return;
  int off = tid - kXVecs;
  if (off < kQVecs) {
    auto* v = reinterpret_cast<uint4*>(kernels::pdl_coherent(q));
    v[off] = v[std::size_t(A) * kQVecs + off];
    return;
  }
  off -= kQVecs;
  if (off < kQkvVecs) {
    auto* v = reinterpret_cast<uint4*>(kernels::pdl_coherent(qkv));
    v[off] = v[std::size_t(A) * kQkvRowV + off];
    return;
  }
  off -= kQkvVecs;
  if (off < kIdxVecs) {
    auto* v = reinterpret_cast<uint4*>(kernels::pdl_coherent(q_idx));
    v[off] = v[std::size_t(A) * kIdxVecs + off];
    return;
  }
  if (off == kIdxVecs) {
    auto* v = reinterpret_cast<float4*>(kernels::pdl_coherent(inj));
    v[0] = v[A];
  }
}

__global__ void ar_advance_kernel(const float* src, float* dst, StepOutDev* out,
                                  StepScratch* scratch, int32_t slot) {
  if (dst != nullptr && src != nullptr) {
    const float4* s = reinterpret_cast<const float4*>(src);
    float4* d = reinterpret_cast<float4*>(dst);
    for (int t = threadIdx.x + blockIdx.x * blockDim.x; t < dims::kStreamHidden / 4;
         t += blockDim.x * gridDim.x)
      d[t] = s[t];
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const int32_t tok = scratch->mtp_token[0];
    out->mtp_drafts[slot] = tok;
    scratch->ar_token[slot] = tok;
  }
}

__device__ __forceinline__ unsigned long long block_max_key_256(unsigned long long key) {
  __shared__ unsigned long long warp_keys[8];
  const int lane = int(threadIdx.x) & 31;
  const int warp = int(threadIdx.x) >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned long long other = __shfl_down_sync(0xffffffffu, key, o);
    if (other > key) key = other;
  }
  if (lane == 0) warp_keys[warp] = key;
  __syncthreads();
  if (warp == 0) {
    key = lane < 8 ? warp_keys[lane] : 0ull;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const unsigned long long other = __shfl_down_sync(0xffffffffu, key, o);
      if (other > key) key = other;
    }
  }
  return key;
}

__device__ __forceinline__ void step_st_release_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t step_ld_acquire_sys(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ unsigned long long scan_row_argmax_key(const float* row, int32_t vocab,
                                                                  int32_t block_idx,
                                                                  int32_t num_blocks,
                                                                  int32_t vocab_offset = 0) {
  unsigned long long best = 0ull;
  const int32_t vec_n = vocab >> 2;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  const int32_t tid = block_idx * int32_t(blockDim.x) + int32_t(threadIdx.x);
  const int32_t stride = num_blocks * int32_t(blockDim.x);
  for (int32_t i = tid; i < vec_n; i += stride) {
    const float4 v = row4[i];
    const int32_t base = vocab_offset + (i << 2);
    const unsigned long long k0 = kernels::score_id_order_key(v.x, base);
    const unsigned long long k1 = kernels::score_id_order_key(v.y, base + 1);
    const unsigned long long k2 = kernels::score_id_order_key(v.z, base + 2);
    const unsigned long long k3 = kernels::score_id_order_key(v.w, base + 3);
    if (k0 > best) best = k0;
    if (k1 > best) best = k1;
    if (k2 > best) best = k2;
    if (k3 > best) best = k3;
  }
  if (block_idx == 0) {
    const int32_t tail = (vec_n << 2) + int32_t(threadIdx.x);
    if (tail < vocab) {
      const unsigned long long kt = kernels::score_id_order_key(row[tail], vocab_offset + tail);
      if (kt > best) best = kt;
    }
  }
  return block_max_key_256(best);
}

__launch_bounds__(256) __global__
    void greedy_decode_1_kernel(const float* __restrict__ logits, int32_t vocab,
                                const StepInDev* __restrict__ in, StepOutDev* __restrict__ out,
                                StepScratch* __restrict__ scratch,
                                const kernels::SamplingConfig* __restrict__ config,
                                int32_t do_mtp_transition) {
  kernels::pdl_wait();
  kernels::pdl_trigger();
  logits = kernels::pdl_coherent(logits);
  in     = kernels::pdl_coherent(in);
  const unsigned long long best =
      scan_row_argmax_key(logits, vocab, int32_t(blockIdx.x), int32_t(gridDim.x));
  if (threadIdx.x != 0) return;
  atomicMax(&scratch->argmax_key[0], best);
  __threadfence();
  if (atomicAdd(&scratch->argmax_done[0], 1) + 1 == int32_t(gridDim.x)) {
    const unsigned long long win = atomicExch(&scratch->argmax_key[0], 0ull);
    scratch->argmax_done[0] = 0;
    const int32_t picked = kernels::id_from_order_key(win);
    out->licensed[0] = picked;
    out->licensed_count = 1;
    out->accepted = 0;
    out->anchor = picked;
    out->length = in->length + 1;
    if (config->token_counts != nullptr) atomicAdd(&config->token_counts[picked], 1);
    if (do_mtp_transition) {
      const int32_t p0 = in->positions[0];
      scratch->alignment_ids[0] = picked;
      scratch->bridge_pos = p0;
#pragma unroll
      for (int j = 0; j < kMaxMtpDrafts; ++j) scratch->ar_positions[j] = p0 + 1 + j;
    }
  }
}

__launch_bounds__(256) __global__
    void greedy_verify_accept_kernel(const float* __restrict__ logits, int32_t T, int32_t vocab,
                                     const StepInDev* __restrict__ in, StepOutDev* __restrict__ out,
                                     StepScratch* __restrict__ scratch,
                                     kernels::GdnStepControl* __restrict__ gdn_control,
                                     const kernels::SamplingConfig* __restrict__ config,
                                     int32_t do_mtp_transition) {
  kernels::pdl_wait();
  kernels::pdl_trigger();
  logits = kernels::pdl_coherent(logits);
  in     = kernels::pdl_coherent(in);
  const int32_t col = int32_t(blockIdx.y);
  const float* row = logits + std::size_t(col) * dims::kVocab;
  const unsigned long long best =
      scan_row_argmax_key(row, vocab, int32_t(blockIdx.x), int32_t(gridDim.x));
  if (threadIdx.x != 0) return;
  atomicMax(&scratch->argmax_key[col], best);
  __threadfence();
  if (atomicAdd(&scratch->argmax_done[col], 1) + 1 == int32_t(gridDim.x)) {
    const unsigned long long win = atomicExch(&scratch->argmax_key[col], 0ull);
    scratch->argmax_done[col] = 0;
    out->target[col] = kernels::id_from_order_key(win);
    __threadfence();
    if (atomicAdd(&scratch->accept_done, 1) + 1 == T) {
      __threadfence();
      scratch->accept_done = 0;
      const int32_t k = T - 1;
      int32_t extent = in->k;
      if (extent < 0) extent = 0;
      if (extent > k) extent = k;
      int32_t a = 0;
      int32_t terminal = 0;
      if (in->tree.active) {
        int32_t cur = 0;
        out->winning_path[0] = 0;
        for (int32_t i = 0; i <= k; ++i) out->licensed[i] = 0;
        while (true) {
          const int32_t tgt = __ldcg(&out->target[cur]);
          int32_t matched = -1;
          for (int32_t ch = int32_t(in->tree.first_child[cur]); ch >= 0;
               ch = int32_t(in->tree.next_sibling[ch])) {
            if (ch <= extent && in->drafts[ch - 1] == tgt) {
              matched = ch;
              break;
            }
          }
          if (matched >= 0 && a + 1 < kTreeMaxNodes) {
            out->licensed[a] = tgt;
            ++a;
            out->winning_path[a] = static_cast<int8_t>(matched);
            cur = matched;
          } else {
            terminal = tgt;
            break;
          }
        }
        out->licensed[a] = terminal;
      } else {
        while (a < extent && __ldcg(&out->target[a]) == in->drafts[a]) ++a;
        terminal = __ldcg(&out->target[a]);
        for (int32_t i = 0; i <= k; ++i) out->licensed[i] = 0;
        for (int32_t i = 0; i < a; ++i) out->licensed[i] = in->drafts[i];
        out->licensed[a] = terminal;
        for (int32_t i = 0; i <= a; ++i) out->winning_path[i] = static_cast<int8_t>(i);
      }
      const int32_t produced = a + 1;
      out->licensed_count = produced;
      out->accepted = a;
      out->anchor = terminal;
      out->length = in->length + produced;
      if (config->token_counts != nullptr) {
        for (int32_t i = 0; i < produced; ++i) atomicAdd(&config->token_counts[out->licensed[i]], 1);
      }
      gdn_control->commit = produced;
      if (do_mtp_transition) {
        const int32_t p0 = in->positions[0];
        for (int32_t j = 0; j < T; ++j) {
          scratch->alignment_ids[j] = j < a ? out->licensed[j] : terminal;
        }
        scratch->bridge_pos = p0 + a;
#pragma unroll
        for (int32_t j = 0; j < kMaxMtpDrafts; ++j) scratch->ar_positions[j] = p0 + a + 1 + j;
      }
    }
  }
}

__launch_bounds__(256) __global__
    void greedy_shard_argmax_push_kernel(const float* __restrict__ logits_shard, int32_t T,
                                         int32_t shard_vocab, int32_t vocab_offset,
                                         StepScratch* __restrict__ scratch,
                                         unsigned long long* __restrict__ peer_recv,
                                         uint32_t* __restrict__ peer_flag,
                                         uint32_t* __restrict__ local_seq) {
  kernels::pdl_wait();
  kernels::pdl_trigger();
  logits_shard = kernels::pdl_coherent(logits_shard);
  const int32_t col = int32_t(blockIdx.y);
  const float* row = logits_shard + std::size_t(col) * shard_vocab;
  const unsigned long long best =
      scan_row_argmax_key(row, shard_vocab, int32_t(blockIdx.x), int32_t(gridDim.x), vocab_offset);
  if (threadIdx.x != 0) return;
  atomicMax(&scratch->argmax_key[col], best);
  __threadfence();
  if (atomicAdd(&scratch->argmax_done[col], 1) + 1 == int32_t(gridDim.x)) {
    const unsigned long long win = atomicExch(&scratch->argmax_key[col], 0ull);
    scratch->argmax_done[col] = 0;
    peer_recv[col] = win;
    // Flush this CTA's peer write to system scope before advancing accept_done.
    __threadfence_system();
    if (atomicAdd(&scratch->accept_done, 1) + 1 == T) {
      scratch->accept_done = 0;
      __threadfence_system();
      const uint32_t seq = local_seq[0] + 1u;
      local_seq[0] = seq;
      step_st_release_sys(peer_flag, seq);
    }
  }
}

__launch_bounds__(256) __global__
    void greedy_decode_1_tp2_kernel(const float* __restrict__ logits_shard, int32_t shard_vocab,
                                    const StepInDev* __restrict__ in, StepOutDev* __restrict__ out,
                                    StepScratch* __restrict__ scratch,
                                    const kernels::SamplingConfig* __restrict__ config,
                                    int32_t do_mtp_transition,
                                    const unsigned long long* __restrict__ peer_recv,
                                    const uint32_t* __restrict__ local_flag,
                                    uint32_t* __restrict__ local_seq) {
  kernels::pdl_wait();
  kernels::pdl_trigger();
  logits_shard = kernels::pdl_coherent(logits_shard);
  in           = kernels::pdl_coherent(in);
  const unsigned long long best =
      scan_row_argmax_key(logits_shard, shard_vocab, int32_t(blockIdx.x), int32_t(gridDim.x), 0);
  if (threadIdx.x != 0) return;
  atomicMax(&scratch->argmax_key[0], best);
  __threadfence();
  if (atomicAdd(&scratch->argmax_done[0], 1) + 1 == int32_t(gridDim.x)) {
    unsigned long long win = atomicExch(&scratch->argmax_key[0], 0ull);
    scratch->argmax_done[0] = 0;
    const uint32_t seq = local_seq[0] + 1u;
    local_seq[0] = seq;
    while (step_ld_acquire_sys(local_flag) < seq) {
    }
    const unsigned long long peer_win = peer_recv[0];
    if (peer_win > win) win = peer_win;
    const int32_t picked = kernels::id_from_order_key(win);
    out->licensed[0] = picked;
    out->licensed_count = 1;
    out->accepted = 0;
    out->anchor = picked;
    out->length = in->length + 1;
    if (config->token_counts != nullptr) atomicAdd(&config->token_counts[picked], 1);
    if (do_mtp_transition) {
      const int32_t p0 = in->positions[0];
      scratch->alignment_ids[0] = picked;
      scratch->bridge_pos = p0;
#pragma unroll
      for (int j = 0; j < kMaxMtpDrafts; ++j) scratch->ar_positions[j] = p0 + 1 + j;
    }
  }
}

__launch_bounds__(256) __global__
    void greedy_verify_accept_tp2_kernel(const float* __restrict__ logits_shard, int32_t T,
                                         int32_t shard_vocab, const StepInDev* __restrict__ in,
                                         StepOutDev* __restrict__ out,
                                         StepScratch* __restrict__ scratch,
                                         kernels::GdnStepControl* __restrict__ gdn_control,
                                         const kernels::SamplingConfig* __restrict__ config,
                                         int32_t do_mtp_transition,
                                         const unsigned long long* __restrict__ peer_recv,
                                         const uint32_t* __restrict__ local_flag,
                                         uint32_t* __restrict__ local_seq) {
  kernels::pdl_wait();
  kernels::pdl_trigger();
  logits_shard = kernels::pdl_coherent(logits_shard);
  in           = kernels::pdl_coherent(in);
  const int32_t col = int32_t(blockIdx.y);
  const float* row = logits_shard + std::size_t(col) * shard_vocab;
  const unsigned long long best =
      scan_row_argmax_key(row, shard_vocab, int32_t(blockIdx.x), int32_t(gridDim.x), 0);
  if (threadIdx.x != 0) return;
  atomicMax(&scratch->argmax_key[col], best);
  __threadfence();
  if (atomicAdd(&scratch->argmax_done[col], 1) + 1 == int32_t(gridDim.x)) {
    const unsigned long long win = atomicExch(&scratch->argmax_key[col], 0ull);
    scratch->argmax_done[col] = 0;
    scratch->local_key[col] = win;
    __threadfence();
    if (atomicAdd(&scratch->accept_done, 1) + 1 == T) {
      __threadfence();
      scratch->accept_done = 0;
      const uint32_t seq = local_seq[0] + 1u;
      local_seq[0] = seq;
      while (step_ld_acquire_sys(local_flag) < seq) {
      }
      int32_t targets[kStepMaxTokens];
      for (int32_t c = 0; c < T; ++c) {
        const unsigned long long lo_k = __ldcg(&scratch->local_key[c]);
        const unsigned long long hi_k = peer_recv[c];
        const unsigned long long w_k  = hi_k > lo_k ? hi_k : lo_k;
        const int32_t tid             = kernels::id_from_order_key(w_k);
        targets[c]                    = tid;
        out->target[c]                = tid;
      }
      const int32_t k = T - 1;
      int32_t extent = in->k;
      if (extent < 0) extent = 0;
      if (extent > k) extent = k;
      int32_t a = 0;
      int32_t terminal = 0;
      if (in->tree.active) {
        int32_t cur = 0;
        out->winning_path[0] = 0;
        for (int32_t i = 0; i <= k; ++i) out->licensed[i] = 0;
        while (true) {
          const int32_t tgt = targets[cur];
          int32_t matched = -1;
          for (int32_t ch = int32_t(in->tree.first_child[cur]); ch >= 0;
               ch = int32_t(in->tree.next_sibling[ch])) {
            if (ch <= extent && in->drafts[ch - 1] == tgt) {
              matched = ch;
              break;
            }
          }
          if (matched >= 0 && a + 1 < kTreeMaxNodes) {
            out->licensed[a] = tgt;
            ++a;
            out->winning_path[a] = static_cast<int8_t>(matched);
            cur = matched;
          } else {
            terminal = tgt;
            break;
          }
        }
        out->licensed[a] = terminal;
      } else {
        while (a < extent && targets[a] == in->drafts[a]) ++a;
        terminal = targets[a];
        for (int32_t i = 0; i <= k; ++i) out->licensed[i] = 0;
        for (int32_t i = 0; i < a; ++i) out->licensed[i] = in->drafts[i];
        out->licensed[a] = terminal;
        for (int32_t i = 0; i <= a; ++i) out->winning_path[i] = static_cast<int8_t>(i);
      }
      const int32_t produced = a + 1;
      out->licensed_count = produced;
      out->accepted = a;
      out->anchor = terminal;
      out->length = in->length + produced;
      if (config->token_counts != nullptr) {
        for (int32_t i = 0; i < produced; ++i) atomicAdd(&config->token_counts[out->licensed[i]], 1);
      }
      gdn_control->commit = produced;
      if (do_mtp_transition) {
        const int32_t p0 = in->positions[0];
        for (int32_t j = 0; j < T; ++j) {
          scratch->alignment_ids[j] = j < a ? out->licensed[j] : terminal;
        }
        scratch->bridge_pos = p0 + a;
#pragma unroll
        for (int32_t j = 0; j < kMaxMtpDrafts; ++j) scratch->ar_positions[j] = p0 + a + 1 + j;
      }
    }
  }
}

__global__ void sync_token_counts_kernel(const StepOutDev* __restrict__ out,
                                         const kernels::SamplingConfig* __restrict__ config) {
  int32_t* counts = config->token_counts;
  if (counts == nullptr) return;
  const int32_t n = out->licensed_count;
  const int32_t i = int32_t(threadIdx.x);
  if (i < n) {
    atomicAdd(&counts[out->licensed[i]], 1);
  }
}

__global__ void batched_sync_token_counts_kernel(const BatchedStepInDev* __restrict__ in,
                                                 const BatchedStepOutDev* __restrict__ out,
                                                 int32_t B,
                                                 const kernels::SamplingConfig* __restrict__ configs) {
  const int32_t b = int32_t(threadIdx.x);
  if (b < B) {
    int32_t* counts = configs[in->slot_ids[b]].token_counts;
    if (counts != nullptr) {
      atomicAdd(&counts[out->sampled[b]], 1);
    }
  }
}

__launch_bounds__(256) __global__
    void greedy_draft_advance_kernel(const float* __restrict__ logits, int32_t vocab,
                                     const int32_t* __restrict__ id_map,
                                     const float* __restrict__ src_hidden,
                                     float* __restrict__ dst_hidden, StepOutDev* __restrict__ out,
                                     StepScratch* __restrict__ scratch,
                                     kernels::DraftDistribution* __restrict__ dist, int32_t slot) {
  kernels::pdl_wait();
  kernels::pdl_trigger();
  logits = kernels::pdl_coherent(logits);
  if (src_hidden != nullptr && dst_hidden != nullptr) {
    src_hidden = kernels::pdl_coherent(src_hidden);
    constexpr int32_t kXVecs = dims::kStreamHidden / 4;
    const int32_t gid = int32_t(blockIdx.x) * int32_t(blockDim.x) + int32_t(threadIdx.x);
    const int32_t gstride = int32_t(gridDim.x) * int32_t(blockDim.x);
    const float4* s = reinterpret_cast<const float4*>(src_hidden);
    float4* d = reinterpret_cast<float4*>(dst_hidden);
    for (int32_t i = gid; i < kXVecs; i += gstride) d[i] = s[i];
  }
  const unsigned long long best =
      scan_row_argmax_key(logits, vocab, int32_t(blockIdx.x), int32_t(gridDim.x));
  if (threadIdx.x != 0) return;
  atomicMax(&scratch->argmax_key[0], best);
  __threadfence();
  if (atomicAdd(&scratch->argmax_done[0], 1) + 1 == int32_t(gridDim.x)) {
    const unsigned long long win = atomicExch(&scratch->argmax_key[0], 0ull);
    scratch->argmax_done[0] = 0;
    const int32_t row = kernels::id_from_order_key(win);
    const int32_t picked = id_map != nullptr ? id_map[row] : row;
    out->mtp_drafts[slot] = picked;
    scratch->ar_token[slot] = picked;
    if (dist != nullptr) dist->n = 0;
  }
}

__global__ void gather_rows_kernel(const uint8_t* src_codes, const __nv_bfloat16* src_scales,
                                   const int32_t* vocab, int32_t k, uint8_t* dst_codes,
                                   __nv_bfloat16* dst_scales, const uint8_t* src_codes_hi,
                                   const __nv_bfloat16* src_scales_hi, int32_t split_row) {
  const int32_t row = blockIdx.x;
  const int32_t src = vocab[row];
  const bool use_hi = (src_codes_hi != nullptr && src >= split_row);
  const int32_t idx = use_hi ? (src - split_row) : src;
  const auto* s =
      reinterpret_cast<const uint4*>((use_hi ? src_codes_hi : src_codes) + std::size_t(idx) * k);
  auto* d = reinterpret_cast<uint4*>(dst_codes + std::size_t(row) * k);
  for (int i = threadIdx.x; i < k / 16; i += blockDim.x) d[i] = s[i];
  if (threadIdx.x == 0) dst_scales[row] = (use_hi ? src_scales_hi : src_scales)[idx];
}

__global__ void gather_bf16_rows_kernel(const __nv_bfloat16* src, const int32_t* vocab, int32_t k,
                                        __nv_bfloat16* dst, const __nv_bfloat16* src_hi,
                                        int32_t split_row) {
  const int32_t row = blockIdx.x;
  const int32_t id  = vocab[row];
  const bool use_hi = (src_hi != nullptr && id >= split_row);
  const int32_t idx = use_hi ? (id - split_row) : id;
  const auto* s =
      reinterpret_cast<const uint4*>((use_hi ? src_hi : src) + std::size_t(idx) * k);
  auto* d = reinterpret_cast<uint4*>(dst + std::size_t(row) * k);
  for (int i = threadIdx.x; i < k / 8; i += blockDim.x) d[i] = s[i];
}

__global__ void ablate_delta_add_kernel(float* __restrict__ X, const float* __restrict__ delta,
                                        const float* __restrict__ dir1,
                                        const float* __restrict__ weight1_ptr,
                                        const float* __restrict__ dir2,
                                        const float* __restrict__ weight2_ptr) {
  const int idx = blockIdx.x;  // t * 4 + s
  const int tid = threadIdx.x;
  const float w1 = *weight1_ptr;
  const float w2 = (dir2 && weight2_ptr) ? *weight2_ptr : 0.0f;
  const std::size_t base = std::size_t(idx) * dims::kHidden;
  float* xrow = X + base;
  const float* drow = delta + base;
  if (w1 == 0.0f && w2 == 0.0f) {
    for (int d = tid; d < dims::kHidden; d += blockDim.x) xrow[d] += drow[d];
    return;
  }
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  for (int d = tid; d < dims::kHidden; d += blockDim.x) {
    const float v = drow[d];
    if (w1 != 0.0f) acc1 += dir1[d] * v;
    if (w2 != 0.0f) acc2 += dir2[d] * v;
  }
  __shared__ float smem1[256];
  __shared__ float smem2[256];
  smem1[tid] = acc1;
  smem2[tid] = acc2;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      smem1[tid] += smem1[tid + stride];
      smem2[tid] += smem2[tid + stride];
    }
    __syncthreads();
  }
  const float s1 = w1 * smem1[0];
  const float s2 = w2 * smem2[0];
  for (int d = tid; d < dims::kHidden; d += blockDim.x) {
    float out = drow[d];
    if (w1 != 0.0f) out -= s1 * dir1[d];
    if (w2 != 0.0f) out -= s2 * dir2[d];
    xrow[d] += out;
  }
}

__global__ void log_softmax_topk_kernel(const float* __restrict__ logits, int32_t vocab, int32_t K,
                                        float* __restrict__ out_vals,
                                        int32_t* __restrict__ out_ids) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* x = logits + std::size_t(row) * vocab;
  __shared__ float sval[256];
  __shared__ int32_t sidx[256];

  float local_max = -INFINITY;
  for (int i = tid; i < vocab; i += 256) local_max = fmaxf(local_max, x[i]);
  sval[tid] = local_max;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sval[tid] = fmaxf(sval[tid], sval[tid + s]);
    __syncthreads();
  }
  const float rmax = sval[0];

  float local_sum = 0.0f;
  for (int i = tid; i < vocab; i += 256) local_sum += expf(x[i] - rmax);
  sval[tid] = local_sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sval[tid] += sval[tid + s];
    __syncthreads();
  }
  const float lse = rmax + logf(sval[0]);

  float prev_val = INFINITY;
  int32_t prev_id = -1;
  for (int k = 0; k < K; ++k) {
    float bv = -INFINITY;
    int32_t bi = vocab;
    for (int i = tid; i < vocab; i += 256) {
      const float v = x[i];
      if ((v < prev_val || (v == prev_val && i > prev_id)) &&
          (v > bv || (v == bv && i < bi))) {
        bv = v;
        bi = i;
      }
    }
    sval[tid] = bv;
    sidx[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        const float ov = sval[tid + s];
        const int32_t oi = sidx[tid + s];
        if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) {
          sval[tid] = ov;
          sidx[tid] = oi;
        }
      }
      __syncthreads();
    }
    prev_val = sval[0];
    prev_id = sidx[0];
    if (tid == 0) {
      out_vals[std::size_t(row) * K + k] = prev_val - lse;
      out_ids[std::size_t(row) * K + k] = prev_id;
    }
    __syncthreads();
  }
}

__global__ void log_softmax_gather_kernel(const float* __restrict__ logits, int32_t vocab,
                                          const int32_t* __restrict__ ref_ids, int32_t K,
                                          float* __restrict__ out_lp,
                                          int32_t* __restrict__ out_argmax) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* x = logits + std::size_t(row) * vocab;
  __shared__ float sval[256];
  __shared__ int32_t sidx[256];

  float bv = -INFINITY;
  int32_t bi = vocab;
  for (int i = tid; i < vocab; i += 256) {
    const float v = x[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  sval[tid] = bv;
  sidx[tid] = bi;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = sval[tid + s];
      const int32_t oi = sidx[tid + s];
      if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) {
        sval[tid] = ov;
        sidx[tid] = oi;
      }
    }
    __syncthreads();
  }
  const float rmax = sval[0];
  if (tid == 0 && out_argmax != nullptr) out_argmax[row] = sidx[0];

  float local_sum = 0.0f;
  for (int i = tid; i < vocab; i += 256) local_sum += expf(x[i] - rmax);
  sval[tid] = local_sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sval[tid] += sval[tid + s];
    __syncthreads();
  }
  const float lse = rmax + logf(sval[0]);
  const int32_t* ids = ref_ids + std::size_t(row) * K;
  float* dst = out_lp + std::size_t(row) * K;
  for (int k = tid; k < K; k += 256) dst[k] = x[ids[k]] - lse;
}


// ---------------------------------------------------------------------------------------------
// Tree-MTP bridge prep + Rank-0 batched dynamic beam drafter kernels
// ---------------------------------------------------------------------------------------------
__global__ void mtp_tree_bridge_prep_kernel(const StepInDev* __restrict__ in,
                                            const StepOutDev* __restrict__ out,
                                            const float* __restrict__ x_target, int32_t T,
                                            float* __restrict__ x_bridge,
                                            StepScratch* __restrict__ scratch) {
  const int32_t row = int32_t(blockIdx.x);
  if (row >= T) return;
  const int32_t a = out->accepted;
  const int32_t clamped = row <= a ? row : a;
  const int32_t src_node =
      in->tree.active ? int32_t(out->winning_path[clamped]) : clamped;
  if (threadIdx.x == 0) {
    scratch->alignment_ids[row] = out->licensed[clamped];
    if (row == 0) {
      scratch->bridge_pos = in->positions[0] + a;
    }
  }
  const auto* src = reinterpret_cast<const float4*>(
      x_target + std::size_t(src_node) * dims::kStreamHidden);
  auto* dst = reinterpret_cast<float4*>(
      x_bridge + std::size_t(row) * dims::kStreamHidden);
  constexpr int32_t kVecs = dims::kStreamHidden / 4;
  for (int32_t i = int32_t(threadIdx.x); i < kVecs; i += int32_t(blockDim.x)) {
    dst[i] = src[i];
  }
}

// Per-row exact log-softmax top-W (W <= 4) extraction into beam->cand_tok[row] / cand_logp[row].
// One CTA (256 threads) per row.
__launch_bounds__(256) __global__
    void beam_row_topw_kernel(const float* __restrict__ logits, int32_t vocab,
                              const int32_t* __restrict__ id_map, int32_t W,
                              BeamStateDev* __restrict__ beam) {
  const int32_t row = int32_t(blockIdx.x);
  const int32_t tid = int32_t(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const float* lrow = logits + std::size_t(row) * std::size_t(vocab);

  // Pass 1: find row max + top-W (val, idx) per thread.
  float top_v[kBeamMaxWidth];
  int32_t top_i[kBeamMaxWidth];
#pragma unroll
  for (int k = 0; k < kBeamMaxWidth; ++k) {
    top_v[k] = -1e30f;
    top_i[k] = 0;
  }
  for (int32_t i = tid; i < vocab; i += 256) {
    const float v = lrow[i];
    if (v > top_v[W - 1]) {
      int pos = W - 1;
      while (pos > 0 && v > top_v[pos - 1]) {
        top_v[pos] = top_v[pos - 1];
        top_i[pos] = top_i[pos - 1];
        --pos;
      }
      top_v[pos] = v;
      top_i[pos] = i;
    }
  }
  __shared__ float s_v[256][kBeamMaxWidth];
  __shared__ int32_t s_i[256][kBeamMaxWidth];
#pragma unroll
  for (int k = 0; k < kBeamMaxWidth; ++k) {
    s_v[tid][k] = top_v[k];
    s_i[tid][k] = top_i[k];
  }
  __syncthreads();

  // Tree reduction of top-W across 256 threads -> thread 0.
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      float mv[kBeamMaxWidth];
      int32_t mi[kBeamMaxWidth];
      int a = 0, b = 0;
      for (int k = 0; k < W; ++k) {
        if (s_v[tid][a] >= s_v[tid + stride][b]) {
          mv[k] = s_v[tid][a];
          mi[k] = s_i[tid][a];
          ++a;
        } else {
          mv[k] = s_v[tid + stride][b];
          mi[k] = s_i[tid + stride][b];
          ++b;
        }
      }
      for (int k = 0; k < W; ++k) {
        s_v[tid][k] = mv[k];
        s_i[tid][k] = mi[k];
      }
    }
    __syncthreads();
  }

  const float max_val = s_v[0][0];

  // Pass 2: exact sum_exp for log-softmax denominator.
  float sum = 0.0f;
  for (int32_t i = tid; i < vocab; i += 256) {
    sum += __expf(lrow[i] - max_val);
  }
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
  __shared__ float warp_sum[8];
  if (lane == 0) warp_sum[warp] = sum;
  __syncthreads();
  if (tid == 0) {
    float total = 0.0f;
    for (int w = 0; w < 8; ++w) total += warp_sum[w];
    const float lse = max_val + logf(fmaxf(total, 1e-30f));
    for (int k = 0; k < W; ++k) {
      const int32_t raw_id = s_i[0][k];
      beam->cand_tok[row][k] = id_map != nullptr ? id_map[raw_id] : raw_id;
      beam->cand_logp[row][k] = s_v[0][k] - lse;
    }
  }
}

__global__ void beam_init_root_finish_kernel(int32_t W, const float* __restrict__ x_root,
                                             float* __restrict__ x_beam_out,
                                             const StepInDev* __restrict__ in,
                                             const StepOutDev* __restrict__ out,
                                             BeamStateDev* __restrict__ beam) {
  const int32_t tid = int32_t(threadIdx.x);
  if (tid == 0) {
    const int32_t p_base = in->positions[0] + out->accepted + 1;
    beam->pool_token[0] = out->anchor;
    beam->pool_parent[0] = -1;
    beam->pool_depth[0] = 0;
    beam->pool_logp[0] = 0.0f;
    beam->pool_size = 1 + W;
    beam->active_beams = W;

    TreeSpecDev& bt = beam->beam_tree;
    bt.active = 1;
    bt.num_nodes = W;
    bt.base_pos_offset = 0;
    bt._pad = 0;
    for (int32_t j = 0; j < kTreeMaxNodes; ++j) {
      bt.parent[j] = -1;
      bt.depth[j] = 0;
      bt.ancestor_mask[j] = 0;
      bt.first_child[j] = -1;
      bt.next_sibling[j] = -1;
      for (int t = 0; t < 4; ++t) bt.ple_taps[j][t] = -1;
    }
    for (int32_t w = 0; w < W; ++w) {
      const int32_t tok = beam->cand_tok[0][w];
      const float lp = beam->cand_logp[0][w];
      beam->pool_token[1 + w] = tok;
      beam->pool_parent[1 + w] = 0;
      beam->pool_depth[1 + w] = 1;
      beam->pool_logp[1 + w] = lp;

      beam->beam_token[w] = tok;
      beam->beam_pool_idx[w] = 1 + w;
      beam->beam_logp[w] = lp;
      beam->beam_positions[w] = p_base + w;
      const uint16_t mask = static_cast<uint16_t>(1u << w);
      beam->beam_anc_mask[w] = mask;
      bt.depth[w] = 0;
      bt.ancestor_mask[w] = mask;
    }
  }
  // Replicate x_root[0] -> x_beam_out[0..W-1]
  const auto* src = reinterpret_cast<const float4*>(x_root);
  constexpr int32_t kVecs = dims::kStreamHidden / 4;
  for (int32_t i = tid; i < kVecs; i += int32_t(blockDim.x)) {
    const float4 v = src[i];
    for (int32_t w = 0; w < W; ++w) {
      reinterpret_cast<float4*>(x_beam_out + std::size_t(w) * dims::kStreamHidden)[i] = v;
    }
  }
}

__global__ void beam_select_and_copy_kernel(int32_t W, int32_t depth_step,
                                            const float* __restrict__ x_mtp_in,
                                            float* __restrict__ x_beam_out,
                                            const StepInDev* __restrict__ in,
                                            const StepOutDev* __restrict__ out,
                                            BeamStateDev* __restrict__ beam) {
  __shared__ int32_t s_parent_w[kBeamMaxWidth];
  const int32_t tid = int32_t(threadIdx.x);
  if (tid == 0) {
    const int32_t p_base = in->positions[0] + out->accepted + 1;
    const int32_t total_cands = W * W;
    int32_t c_tok[kBeamMaxWidth * kBeamMaxWidth];
    int32_t c_par_pool[kBeamMaxWidth * kBeamMaxWidth];
    int32_t c_par_w[kBeamMaxWidth * kBeamMaxWidth];
    float c_logp[kBeamMaxWidth * kBeamMaxWidth];
    int32_t idx = 0;
    for (int32_t w = 0; w < W; ++w) {
      const float base_lp = beam->beam_logp[w];
      const int32_t par_pool = beam->beam_pool_idx[w];
      for (int32_t k = 0; k < W; ++k) {
        c_tok[idx] = beam->cand_tok[w][k];
        c_par_pool[idx] = par_pool;
        c_par_w[idx] = w;
        c_logp[idx] = base_lp + beam->cand_logp[w][k];
        ++idx;
      }
    }
    // Sort all W*W candidates descending by cumulative logp (W*W <= 16: tiny insertion sort).
    int32_t order[kBeamMaxWidth * kBeamMaxWidth];
    for (int32_t i = 0; i < total_cands; ++i) order[i] = i;
    for (int32_t i = 1; i < total_cands; ++i) {
      const int32_t key = order[i];
      int32_t j = i - 1;
      while (j >= 0 && c_logp[order[j]] < c_logp[key]) {
        order[j + 1] = order[j];
        --j;
      }
      order[j + 1] = key;
    }

    // Add candidates to pool (up to kBeamPoolCap). Top-W become next frontier beams.
    int32_t psize = beam->pool_size;
    int32_t next_pool_idx[kBeamMaxWidth];
    uint32_t old_anc[kBeamMaxWidth];
    for (int32_t w = 0; w < W; ++w) {
      next_pool_idx[w] = 0;
      old_anc[w] = beam->beam_anc_mask[w];
    }

    for (int32_t r = 0; r < total_cands && psize < kBeamPoolCap; ++r) {
      const int32_t ci = order[r];
      const int32_t pi = psize++;
      beam->pool_token[pi] = c_tok[ci];
      beam->pool_parent[pi] = c_par_pool[ci];
      beam->pool_depth[pi] = depth_step;
      beam->pool_logp[pi] = c_logp[ci];
      if (r < W) {
        next_pool_idx[r] = pi;
        s_parent_w[r] = c_par_w[ci];
      }
    }
    beam->pool_size = psize;

    if (x_beam_out != nullptr) {
      const int32_t kv_slot_base = (depth_step - 1) * W;
      TreeSpecDev& bt = beam->beam_tree;
      bt.active = 1;
      bt.num_nodes = W;
      bt.base_pos_offset = -kv_slot_base;
      for (int32_t r = 0; r < W; ++r) {
        const int32_t ci = order[r];
        const int32_t pw = c_par_w[ci];
        beam->beam_token[r] = c_tok[ci];
        beam->beam_pool_idx[r] = next_pool_idx[r];
        beam->beam_logp[r] = c_logp[ci];
        beam->beam_positions[r] = p_base + kv_slot_base + r;
        const uint32_t mask = old_anc[pw] | (1u << (kv_slot_base + r));
        beam->beam_anc_mask[r] = mask;
        bt.depth[r] = static_cast<int8_t>(depth_step - 1);
        bt.ancestor_mask[r] = mask;
      }
    }
  }
  __syncthreads();

  if (x_beam_out != nullptr) {
    constexpr int32_t kVecs = dims::kStreamHidden / 4;
    for (int32_t r = 0; r < W; ++r) {
      const int32_t pw = s_parent_w[r];
      const auto* src = reinterpret_cast<const float4*>(
          x_mtp_in + std::size_t(pw) * dims::kStreamHidden);
      auto* dst = reinterpret_cast<float4*>(
          x_beam_out + std::size_t(r) * dims::kStreamHidden);
      for (int32_t i = tid; i < kVecs; i += int32_t(blockDim.x)) {
        dst[i] = src[i];
      }
    }
  }
}

// Selects top-(max_nodes - 1) nodes from BeamStateDev::pool by cumulative logp,
// orders them in DFS pre-order (parent[t] < t), and populates out->next_tree and out->mtp_drafts.
__global__ void beam_finalize_tree_kernel(const BeamStateDev* __restrict__ beam,
                                          int32_t max_nodes, StepOutDev* __restrict__ out) {
  if (threadIdx.x != 0) return;
  const int32_t psize = beam->pool_size;
  const int32_t target_nodes =
      (max_nodes < kTreeMaxNodes ? max_nodes : kTreeMaxNodes);
  const int32_t num_select = (psize < target_nodes ? psize : target_nodes);

  // Mark selected pool entries: root 0 + top (num_select - 1) entries by pool_logp.
  bool selected[kBeamPoolCap];
  for (int32_t i = 0; i < kBeamPoolCap; ++i) selected[i] = false;
  selected[0] = true;

  for (int32_t picked = 1; picked < num_select; ++picked) {
    int32_t best_i = -1;
    float best_lp = -1e30f;
    for (int32_t i = 1; i < psize; ++i) {
      if (selected[i]) continue;
      // Only consider nodes whose parent is already selected (guarantees connectivity even if
      // numerical ties occur).
      const int32_t par = beam->pool_parent[i];
      if (par >= 0 && selected[par] && beam->pool_logp[i] > best_lp) {
        best_lp = beam->pool_logp[i];
        best_i = i;
      }
    }
    if (best_i < 0) break;
    selected[best_i] = true;
  }

  // Iterative DFS pre-order from pool node 0 over selected nodes.
  int32_t dfs_pool[kTreeMaxNodes];
  int8_t dfs_parent[kTreeMaxNodes];
  int32_t dfs_count = 0;

  int32_t stack_pool[kTreeMaxNodes];
  int8_t stack_parent_dfs[kTreeMaxNodes];
  int32_t sp = 0;
  stack_pool[sp] = 0;
  stack_parent_dfs[sp] = -1;
  ++sp;

  while (sp > 0 && dfs_count < target_nodes) {
    --sp;
    const int32_t pnode = stack_pool[sp];
    const int8_t par_dfs = stack_parent_dfs[sp];
    const int32_t my_dfs = dfs_count++;
    dfs_pool[my_dfs] = pnode;
    dfs_parent[my_dfs] = par_dfs;

    // Collect selected children of pnode, sorted descending by pool_logp, and push in reverse
    // so highest-probability child is visited first!
    int32_t ch_list[kTreeMaxNodes];
    int32_t ch_cnt = 0;
    for (int32_t i = 1; i < psize; ++i) {
      if (selected[i] && beam->pool_parent[i] == pnode) {
        ch_list[ch_cnt++] = i;
        if (ch_cnt == kTreeMaxNodes) break;
      }
    }
    for (int32_t i = 1; i < ch_cnt; ++i) {
      const int32_t key = ch_list[i];
      int32_t j = i - 1;
      while (j >= 0 && beam->pool_logp[ch_list[j]] < beam->pool_logp[key]) {
        ch_list[j + 1] = ch_list[j];
        --j;
      }
      ch_list[j + 1] = key;
    }
    for (int32_t i = ch_cnt - 1; i >= 0; --i) {
      if (sp < kTreeMaxNodes) {
        stack_pool[sp] = ch_list[i];
        stack_parent_dfs[sp] = static_cast<int8_t>(my_dfs);
        ++sp;
      }
    }
  }

  // Populate out->next_tree and out->mtp_drafts[0..dfs_count-2]
  TreeSpecDev& nt = out->next_tree;
  nt.active = (dfs_count > 1) ? 1 : 0;
  nt.num_nodes = dfs_count;
  nt.base_pos_offset = 0;
  nt._pad = 0;
  for (int32_t i = 0; i < kTreeMaxNodes; ++i) {
    nt.parent[i] = -1;
    nt.depth[i] = 0;
    nt.ancestor_mask[i] = 0;
    nt.first_child[i] = -1;
    nt.next_sibling[i] = -1;
    for (int32_t t = 0; t < 4; ++t) nt.ple_taps[i][t] = -1;
  }
  int8_t last_child[kTreeMaxNodes];
  for (int32_t i = 0; i < kTreeMaxNodes; ++i) last_child[i] = -1;

  for (int32_t i = 0; i < dfs_count; ++i) {
    const int8_t p = dfs_parent[i];
    nt.parent[i] = p;
    if (i == 0) {
      nt.depth[0] = 0;
      nt.ancestor_mask[0] = 1u;
    } else {
      nt.depth[i] = static_cast<int8_t>(nt.depth[p] + 1);
      nt.ancestor_mask[i] = nt.ancestor_mask[p] | (1u << i);
      if (nt.first_child[p] < 0) {
        nt.first_child[p] = static_cast<int8_t>(i);
      } else {
        nt.next_sibling[last_child[p]] = static_cast<int8_t>(i);
      }
      last_child[p] = static_cast<int8_t>(i);
      out->mtp_drafts[i - 1] = beam->pool_token[dfs_pool[i]];
    }
    // PLE dilated conv taps (-9, -6, -3, 0 hops)
    constexpr int32_t kHops[4] = {9, 6, 3, 0};
    for (int32_t t = 0; t < 4; ++t) {
      int32_t cur = i;
      int32_t rem = kHops[t];
      while (rem > 0 && cur >= 0) {
        cur = nt.parent[cur];
        --rem;
      }
      nt.ple_taps[i][t] = (cur >= 0) ? static_cast<int8_t>(cur)
                                     : static_cast<int8_t>(-1 - rem);
    }
  }
}

}  // namespace

void step_copy(void* dst, const void* src, std::size_t bytes, cudaStream_t s) {
  if (bytes % 16 != 0) throw std::invalid_argument("step_copy: size must be a multiple of 16");
  copy16_kernel<<<1, 32, 0, s>>>(static_cast<int4*>(dst), static_cast<const int4*>(src), int(bytes / 16));
  CUDA_CHECK(cudaGetLastError());
}

void step_prepare_single_slot(const StepInDev* in, kernels::GdnStepControl* gdn_control,
                              const kernels::SamplingConfig* configs_array,
                              kernels::SamplingConfig* active_config,
                              const StepDraftDists* slot_dists, StepDraftDists* active_dists,
                              cudaStream_t s) {
  prepare_single_slot_kernel<<<1, 32, 0, s>>>(in, gdn_control, configs_array, active_config,
                                              slot_dists, active_dists);
  CUDA_CHECK(cudaGetLastError());
}

void step_save_slot_dists(const StepInDev* in, const StepDraftDists* active_dists,
                          StepDraftDists* slot_dists, cudaStream_t s) {
  save_slot_dists_kernel<<<1, 32, 0, s>>>(in, active_dists, slot_dists);
  CUDA_CHECK(cudaGetLastError());
}

void step_finish_single(const StepInDev* in, StepOutDev* out, cudaStream_t s) {
  finish_single_kernel<<<1, 32, 0, s>>>(in, out);
  CUDA_CHECK(cudaGetLastError());
}

void step_logit_gaps(const float* logits, int32_t rows, StepOutDev* out, cudaStream_t s) {
  logit_gaps_kernel<<<rows, 256, 0, s>>>(logits, out);
  CUDA_CHECK(cudaGetLastError());
}

void step_set_gdn_commit(const StepOutDev* out, kernels::GdnStepControl* control, cudaStream_t s) {
  set_commit_kernel<<<1, 32, 0, s>>>(out, control);
  CUDA_CHECK(cudaGetLastError());
}

void step_mtp_transition(const StepInDev* in, const StepOutDev* out, int32_t T,
                         StepScratch* scratch, cudaStream_t s) {
  mtp_transition_kernel<<<1, 32, 0, s>>>(in, out, T, scratch);
  CUDA_CHECK(cudaGetLastError());
}

void step_select_hidden(const float* src, const StepOutDev* out, float* dst, cudaStream_t s) {
  select_hidden_kernel<<<dims::kStreamHidden / (4 * 256), 256, 0, s>>>(src, out, dst);
  CUDA_CHECK(cudaGetLastError());
}

void step_select_mtp_qsa(__nv_bfloat16* q, __nv_bfloat16* qkv, __nv_bfloat16* q_idx, float* inj,
                         const float* x_mtp, const StepOutDev* out, float* x_ar, cudaStream_t s,
                         int32_t tp) {
  if (tp == 2) {
    // 2048 + 256 + 512 + 64 + 1 = 2881 threads -> 12 CTAs of 256.
    CUDA_CHECK(kernels::pdl_launch(select_mtp_qsa_kernel<2>, dim3(12), dim3(256), 0, s, q, qkv,
                                   q_idx, inj, x_mtp, out, x_ar));
  } else {
    // 2048 + 512 + 1024 + 64 + 1 = 3649 threads -> 15 CTAs of 256.
    CUDA_CHECK(kernels::pdl_launch(select_mtp_qsa_kernel<1>, dim3(15), dim3(256), 0, s, q, qkv,
                                   q_idx, inj, x_mtp, out, x_ar));
  }
  CUDA_CHECK(cudaGetLastError());
}

void step_ar_advance(const float* src, float* dst, StepOutDev* out, StepScratch* scratch,
                     int32_t slot, cudaStream_t s) {
  const int blocks = (dst != nullptr && src != nullptr) ? dims::kStreamHidden / (4 * 256) : 1;
  const int threads = (dst != nullptr && src != nullptr) ? 256 : 32;
  ar_advance_kernel<<<blocks, threads, 0, s>>>(src, dst, out, scratch, slot);
  CUDA_CHECK(cudaGetLastError());
}

void step_greedy_decode_1(const float* logits, int32_t vocab, const StepInDev* in, StepOutDev* out,
                          StepScratch* scratch, const kernels::SamplingConfig* config,
                          bool do_mtp_transition, cudaStream_t s) {
  CUDA_CHECK(kernels::pdl_launch(greedy_decode_1_kernel, dim3(64), dim3(256), 0, s, logits, vocab,
                                 in, out, scratch, config, do_mtp_transition ? 1 : 0));
  CUDA_CHECK(cudaGetLastError());
}

void step_greedy_verify_accept(const float* logits, int32_t T, int32_t vocab, const StepInDev* in,
                               StepOutDev* out, StepScratch* scratch,
                               kernels::GdnStepControl* gdn_control,
                               const kernels::SamplingConfig* config, bool do_mtp_transition,
                               cudaStream_t s) {
  const dim3 grid(32, static_cast<unsigned int>(T));
  CUDA_CHECK(kernels::pdl_launch(greedy_verify_accept_kernel, grid, dim3(256), 0, s, logits, T,
                                 vocab, in, out, scratch, gdn_control, config,
                                 do_mtp_transition ? 1 : 0));
  CUDA_CHECK(cudaGetLastError());
}

void step_greedy_shard_argmax_push(const float* logits_shard, int32_t T, int32_t shard_vocab,
                                   int32_t vocab_offset, StepScratch* scratch,
                                   unsigned long long* peer_recv, uint32_t* peer_flag,
                                   uint32_t* local_seq, cudaStream_t s) {
  const int blocks = (T <= 1) ? 64 : (T <= 4 ? 32 : 16);
  const dim3 grid(static_cast<unsigned int>(blocks), static_cast<unsigned int>(T));
  CUDA_CHECK(kernels::pdl_launch(greedy_shard_argmax_push_kernel, grid, dim3(256), 0, s,
                                 logits_shard, T, shard_vocab, vocab_offset, scratch, peer_recv,
                                 peer_flag, local_seq));
  CUDA_CHECK(cudaGetLastError());
}

void step_greedy_decode_1_tp2(const float* logits_shard, int32_t shard_vocab, const StepInDev* in,
                              StepOutDev* out, StepScratch* scratch,
                              const kernels::SamplingConfig* config, bool do_mtp_transition,
                              const unsigned long long* peer_recv, const uint32_t* local_flag,
                              uint32_t* local_seq, cudaStream_t s) {
  CUDA_CHECK(kernels::pdl_launch(greedy_decode_1_tp2_kernel, dim3(64), dim3(256), 0, s,
                                 logits_shard, shard_vocab, in, out, scratch, config,
                                 do_mtp_transition ? 1 : 0, peer_recv, local_flag, local_seq));
  CUDA_CHECK(cudaGetLastError());
}

void step_greedy_verify_accept_tp2(const float* logits_shard, int32_t T, int32_t shard_vocab,
                                   const StepInDev* in, StepOutDev* out, StepScratch* scratch,
                                   kernels::GdnStepControl* gdn_control,
                                   const kernels::SamplingConfig* config, bool do_mtp_transition,
                                   const unsigned long long* peer_recv, const uint32_t* local_flag,
                                   uint32_t* local_seq, cudaStream_t s) {
  const int blocks = (T <= 4) ? 32 : 16;
  const dim3 grid(static_cast<unsigned int>(blocks), static_cast<unsigned int>(T));
  CUDA_CHECK(kernels::pdl_launch(greedy_verify_accept_tp2_kernel, grid, dim3(256), 0, s,
                                 logits_shard, T, shard_vocab, in, out, scratch, gdn_control,
                                 config, do_mtp_transition ? 1 : 0, peer_recv, local_flag,
                                 local_seq));
  CUDA_CHECK(cudaGetLastError());
}

void step_sync_token_counts(const StepOutDev* out, const kernels::SamplingConfig* config,
                            cudaStream_t s) {
  sync_token_counts_kernel<<<1, 32, 0, s>>>(out, config);
  CUDA_CHECK(cudaGetLastError());
}

void step_batched_sync_token_counts(const BatchedStepInDev* in, const BatchedStepOutDev* out,
                                    int32_t B, const kernels::SamplingConfig* configs,
                                    cudaStream_t s) {
  batched_sync_token_counts_kernel<<<1, 32, 0, s>>>(in, out, B, configs);
  CUDA_CHECK(cudaGetLastError());
}

void step_greedy_draft_advance(const float* logits, int32_t vocab, const int32_t* id_map,
                               const float* src_hidden, float* dst_hidden, StepOutDev* out,
                               StepScratch* scratch, kernels::DraftDistribution* dist,
                               int32_t slot, cudaStream_t s) {
  const int blocks = vocab > 65536 ? 64 : 16;
  CUDA_CHECK(kernels::pdl_launch(greedy_draft_advance_kernel, dim3(blocks), dim3(256), 0, s, logits,
                                 vocab, id_map, src_hidden, dst_hidden, out, scratch, dist, slot));
  CUDA_CHECK(cudaGetLastError());
}

void gather_fp8_rows(const uint8_t* src_codes, const __nv_bfloat16* src_scales, const int32_t* vocab,
                     int32_t rows, int32_t k, uint8_t* dst_codes, __nv_bfloat16* dst_scales,
                     cudaStream_t s, const uint8_t* src_codes_hi,
                     const __nv_bfloat16* src_scales_hi, int32_t split_row) {
  if (k % 16 != 0) throw std::invalid_argument("gather_fp8_rows: k must be a multiple of 16");
  gather_rows_kernel<<<rows, 128, 0, s>>>(src_codes, src_scales, vocab, k, dst_codes, dst_scales,
                                          src_codes_hi, src_scales_hi, split_row);
  CUDA_CHECK(cudaGetLastError());
}

void gather_bf16_rows(const __nv_bfloat16* src, const int32_t* vocab, int32_t rows, int32_t k,
                      __nv_bfloat16* dst, cudaStream_t s, const __nv_bfloat16* src_hi,
                      int32_t split_row) {
  if (k % 8 != 0) throw std::invalid_argument("gather_bf16_rows: k must be a multiple of 8");
  gather_bf16_rows_kernel<<<rows, 128, 0, s>>>(src, vocab, k, dst, src_hi, split_row);
  CUDA_CHECK(cudaGetLastError());
}

void step_ablate_delta_add(float* X, const float* delta, const float* dir, const float* weight,
                           int32_t T, cudaStream_t s, const float* dir2, const float* weight2) {
  ablate_delta_add_kernel<<<T * dims::kStreams, 256, 0, s>>>(X, delta, dir, weight, dir2, weight2);
  CUDA_CHECK(cudaGetLastError());
}

void step_log_softmax_topk(const float* logits, int32_t rows, int32_t vocab, int32_t K,
                           float* out_vals, int32_t* out_ids, cudaStream_t s) {
  log_softmax_topk_kernel<<<rows, 256, 0, s>>>(logits, vocab, K, out_vals, out_ids);
  CUDA_CHECK(cudaGetLastError());
}

void step_log_softmax_gather(const float* logits, int32_t rows, int32_t vocab,
                             const int32_t* ref_ids, int32_t K, float* out_logprobs,
                             int32_t* out_argmax, cudaStream_t s) {
  log_softmax_gather_kernel<<<rows, 256, 0, s>>>(logits, vocab, ref_ids, K, out_logprobs,
                                                 out_argmax);
  CUDA_CHECK(cudaGetLastError());
}


void step_mtp_tree_bridge_prep(const StepInDev* in, const StepOutDev* out, const float* x_target,
                               int32_t T, float* x_bridge, StepScratch* scratch, cudaStream_t s) {
  mtp_tree_bridge_prep_kernel<<<dim3(static_cast<unsigned int>(T)), dim3(256), 0, s>>>(
      in, out, x_target, T, x_bridge, scratch);
  CUDA_CHECK(cudaGetLastError());
}

void step_beam_init_root(const float* logits, int32_t vocab, const int32_t* id_map, int32_t W,
                         const float* x_root, float* x_beam_out, const StepInDev* in,
                         const StepOutDev* out, BeamStateDev* beam, cudaStream_t s) {
  beam_row_topw_kernel<<<dim3(1), dim3(256), 0, s>>>(logits, vocab, id_map, W, beam);
  CUDA_CHECK(cudaGetLastError());
  beam_init_root_finish_kernel<<<dim3(1), dim3(256), 0, s>>>(W, x_root, x_beam_out, in, out, beam);
  CUDA_CHECK(cudaGetLastError());
}

void step_beam_expand(const float* logits, int32_t vocab, const int32_t* id_map, int32_t W,
                      int32_t depth_step, const float* x_mtp_in, float* x_beam_out,
                      const StepInDev* in, const StepOutDev* out, BeamStateDev* beam,
                      cudaStream_t s) {
  beam_row_topw_kernel<<<dim3(static_cast<unsigned int>(W)), dim3(256), 0, s>>>(
      logits, vocab, id_map, W, beam);
  CUDA_CHECK(cudaGetLastError());
  beam_select_and_copy_kernel<<<dim3(1), dim3(256), 0, s>>>(
      W, depth_step, x_mtp_in, x_beam_out, in, out, beam);
  CUDA_CHECK(cudaGetLastError());
}

void step_beam_finalize_tree(const BeamStateDev* beam, int32_t max_nodes, StepOutDev* out,
                             cudaStream_t s) {
  beam_finalize_tree_kernel<<<dim3(1), dim3(32), 0, s>>>(beam, max_nodes, out);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::model
