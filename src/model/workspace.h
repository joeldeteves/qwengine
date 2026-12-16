#pragma once

// Activation buffers and kernel scratch for one forward invocation of up to `max_tokens` tokens
// (the prefill chunk; decode/verify graphs use the leading rows of the same buffers). GDN and QSA
// scratch share one region because a layer is one or the other; the MTP layer reuses the main
// scratch after the main layers finished.
#include "core/arena.h"
#include "kernels/linear/linear.h"
#include "kernels/loop4hc/loop4hc.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::model {

struct WorkspaceOptions {
  int32_t max_tokens = 4096;   // prefill chunk (>= 16)
  int32_t logit_rows = 16;     // rows of the FP32 logits buffer (>= 16)
  int32_t max_blocks = 32768;  // indexer blocks (KV capacity / 4)
  bool dense_bf16 = false;     // size the BF16 linear workspaces too
  bool has_dflash = false;           // allocate DFlash2 tap + block scratch
  bool mtp_unsharded = false;        // rank-0 unsharded MTP needs tp=1 QSA/shared_h scratch
  int32_t tp = 1;                    // tensor-parallel factor (1 or 2)
  int32_t loop4hc_passes = 1;        // Loop4-HC recurrent passes (1 = disabled)
  bool loop4hc_prompt_split = false; // Prompt-Split only needs decode/verify tap rows (16)
  int32_t loop4hc_max_rank = 128;    // max(entry_rank, mixer_rank)
  int32_t loop4hc_query_dim = 64;    // Depth-AttnRes query_dim
  bool has_hccascade = false;        // allocate HC-Cascade v4.0 Hop-2 scratch
  bool hccascade_all_tokens = false; // size Hop-2 buffers for max_tokens (prefill) instead of 16
  int32_t hccascade_query_rank = 64; // Hop-2 query bottleneck rank
  int32_t num_main_qsa_caches = dims::kQsaLayers;  // exact main QSA cache count from ModelState
};

struct Workspace {
  WorkspaceOptions options;

  // Inputs (device).
  int32_t* tokens = nullptr;           // [max_tokens + 1], next prompt token for MTP
  int32_t* positions = nullptr;        // [max_tokens]
  int3* mrope_positions = nullptr;     // [max_tokens], 3D M-RoPE positions for multimodal prefill
  int32_t* vis_rows = nullptr;         // [max_tokens], row indices of visual pad tokens in chunk
  __nv_bfloat16* vis_embeds = nullptr; // [max_tokens][2048] (aliases Xn during embed())
  uint32_t* seq = nullptr;             // [1]

  // Residual streams and GR.
  float* X = nullptr;            // [T][4][2560]
  __nv_bfloat16* Xn = nullptr;   // [T][10240]
  float* inj = nullptr;          // [T][4]
  __nv_bfloat16* r = nullptr;    // [T][384], cols 320.. zero
  __nv_bfloat16* mix = nullptr;  // [T][2560]
  __nv_bfloat16* emb = nullptr;  // [T][2560]

  // GDN scratch (aliases the QSA scratch).
  __nv_bfloat16* qkvz = nullptr;      // [T][16384]
  float* ab = nullptr;                // [T][96]
  __nv_bfloat16* conv_out = nullptr;  // [T][10240]
  float* g = nullptr;                 // [T][48]
  float* beta = nullptr;              // [T][48]
  __nv_bfloat16* core = nullptr;      // [T][6144]
  __nv_bfloat16* normed = nullptr;    // [T][6144]

  // QSA scratch.
  __nv_bfloat16* qkv = nullptr;    // [T][13312]
  __nv_bfloat16* q = nullptr;      // [T][24][256]
  __nv_bfloat16* k = nullptr;      // [T][2][256]
  __nv_bfloat16* idx = nullptr;    // [T][640]
  __nv_bfloat16* q_idx = nullptr;  // [T][4][128]
  int32_t* selected = nullptr;     // [T][512]
  int32_t* counts = nullptr;       // [T]
  __nv_bfloat16* attn = nullptr;   // [T][6144]

  // MoE.
  float* router = nullptr;            // [T][513]
  __nv_bfloat16* shared_h = nullptr;  // [T][640]
  float* y_shared = nullptr;          // [T][2560]
  kernels::MoeDecodeWorkspace moe_decode{};
  kernels::MoePrefillWorkspace moe_prefill{};

  // PLE.
  __nv_bfloat16* E = nullptr;         // [T][2560]
  __nv_bfloat16* K = nullptr;         // [T][10240]
  __nv_bfloat16* V = nullptr;         // [T][2560]
  __nv_bfloat16* c_record = nullptr;  // [T][10240]

  // MTP & Tree-MTP.
  float* X_mtp = nullptr;            // [T][4][2048]
  float* X_mtp_bridge = nullptr;     // [16][4][2048] gathered winning_path hidden states
  float* x_beam[2] = {};             // [2][4][4][2048] ping-pong beam hidden states (W <= 4)
  __nv_bfloat16* qsa_idx_raw = nullptr;  // [num_main_qsa][16][128] tree indexer raw keys
  __nv_bfloat16* hid_n = nullptr;    // [T][8192]
  __nv_bfloat16* h = nullptr;        // [T*4][2048]
  __nv_bfloat16* e = nullptr;        // [T][2048]
  __nv_bfloat16* emb_n = nullptr;    // [T][2048]

  // Head.
  float* logits = nullptr;        // [logit_rows][248320] (full vocab on rank 0; unused on rank 1)
  float* logits_shard = nullptr;  // [logit_rows][124160] when tp == 2

  // DFlash2 (only populated when options.has_dflash is true).
  int32_t dflash_max_ctx_rows = 0;        // min(max_tokens, kDflashRingCapacity)
  __nv_bfloat16* dflash_feat = nullptr;   // [dflash_max_ctx_rows][10240]
  __nv_bfloat16* dflash_ctx = nullptr;    // [dflash_max_ctx_rows][2048]
  __nv_bfloat16* dflash_ctx_kv = nullptr; // [dflash_max_ctx_rows][512]
  __nv_bfloat16* dflash_x = nullptr;      // [8][2048]
  __nv_bfloat16* dflash_n = nullptr;      // [8][2048]
  __nv_bfloat16* dflash_conv_proj = nullptr;  // [8][512]
  __nv_bfloat16* dflash_conv_in = nullptr;    // [8][2048]
  __nv_bfloat16* dflash_qkv = nullptr;        // [8][2560]
  __nv_bfloat16* dflash_q = nullptr;          // [8][2048]
  __nv_bfloat16* dflash_k = nullptr;          // [8][256]
  __nv_bfloat16* dflash_v = nullptr;          // [8][256]
  __nv_bfloat16* dflash_attn_out = nullptr;   // [8][2048]
  __nv_bfloat16* dflash_sub_out = nullptr;    // [8][2048]
  __nv_bfloat16* dflash_mlp_h = nullptr;      // [8][6144]
  float* dflash_attn_ws = nullptr;            // split-K attention partials
  unsigned long long* dflash_topk_ws = nullptr;  // 2-stage top-16 partials
  float* dflash_topk_vals = nullptr;          // [7][16]
  int32_t* dflash_topk_ids = nullptr;         // [7][16]
  float* dflash_g = nullptr;                  // [7][256]
  int32_t* dflash_frontier = nullptr;         // [1]
  int32_t* dflash_supp_ids = nullptr;         // [512] out-of-draft-vocab recently-used token ids
  int32_t* dflash_supp_count = nullptr;       // [1] active supplement count (<= 512)
  float* dflash_supp_logits = nullptr;        // [7][512] supplement logits

  // Kernel scratch.
  void* linear_ws = nullptr;   std::size_t linear_ws_bytes = 0;
  void* gdn_ws = nullptr;      std::size_t gdn_ws_bytes = 0;
  void* ple_ws = nullptr;      std::size_t ple_ws_bytes = 0;
  void* score_ws = nullptr;    std::size_t score_ws_bytes = 0;
  void* attn_ws = nullptr;     std::size_t attn_ws_bytes = 0;
  void* sample_ws = nullptr;   std::size_t sample_ws_bytes = 0;
  void* accept_ws = nullptr;   std::size_t accept_ws_bytes = 0;

  // Loop4-HC v3.0 recurrent-depth buffers (allocated only when options.loop4hc_passes > 1).
  int32_t l4_tap_rows = 0;
  float* l4_anchor = nullptr;  // [l4_tap_rows][8192]
  // [mixer_slot 0..3][pass 0..passes-2] each FP32 [l4_tap_rows][8192]; mixer 3 (L27) holds exit m_p.
  float* l4_taps[kernels::kLoop4HCMaxMixers][kernels::kLoop4HCMaxPasses] = {};
  kernels::Loop4HCScratch l4_scratch{};
  std::size_t l4_scratch_bytes = 0;

  // Adaptive HC-Cascade v4.0 Hop-2 scratch (allocated only when options.has_hccascade is true).
  float* hc_u               = nullptr;  // [hc_max_rows]
  int32_t* hc_active_count  = nullptr;  // [1]
  float* hc_unit            = nullptr;  // [min(hc_max_rows, 64)][8192]
  float* hc_q_base          = nullptr;  // [min(hc_max_rows, 64)][2048]
  float* hc_mid             = nullptr;  // [min(hc_max_rows, 64)][query_rank]
  __nv_bfloat16* hc_q       = nullptr;  // [hc_max_rows][2048]
  float* hc_y               = nullptr;  // [hc_max_rows][2048]
};

class WorkspaceBuffer {
 public:
  static std::size_t device_bytes(const WorkspaceOptions& options);
  // Non-owning view into a placement loan; does not initialize/overwrite resident experts.
  static Workspace view(const WorkspaceOptions& options, void* memory, std::size_t bytes);
  // Initialize GR padding each time the loan changes from expert storage to scratch.
  static void initialize(const Workspace& workspace, cudaStream_t stream);
  explicit WorkspaceBuffer(const WorkspaceOptions& options);
  WorkspaceBuffer(const WorkspaceBuffer&) = delete;
  WorkspaceBuffer& operator=(const WorkspaceBuffer&) = delete;

  [[nodiscard]] Workspace& get() noexcept { return ws_; }
  [[nodiscard]] const Workspace& get() const noexcept { return ws_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return buffer_.bytes; }

 private:
  DeviceBuffer buffer_;
  Workspace ws_;
};

}  // namespace qwengine::model
