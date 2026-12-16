#pragma once

// Composition of the Qwen4-35B-A3B forward pass: embedding, 40 decoder layers
// (PLE at layer 1, attention GR, GDN or QSA mixer, MLP GR, GPU-resident NVFP4 MoE),
// final mixer + lm_head, and the MTP draft layer. Every launch goes to the caller's stream;
// nothing allocates or synchronizes, so decode/verify bodies are CUDA-graph capturable.
#include "core/tree_spec.h"
#include "kernels/comm/p2p_comm.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "model/dflash_weights.h"
#include "model/hccascade_weights.h"
#include "model/loop4hc_weights.h"
#include "model/state.h"
#include "model/weights.h"
#include "model/workspace.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>

namespace qwengine::model {

// Optional runtime directional ablation over residual-stream writes (used for Heretic search and
// runtime sidecar serving; null during standard inference = zero overhead).
struct RuntimeAblation {
    const float* dir_attn  = nullptr;  // device FP32 [40][2048], unit vectors (rank-1)
    const float* w_attn    = nullptr;  // device FP32 [40]
    const float* dir_mlp   = nullptr;  // device FP32 [40][2048], unit vectors (rank-1)
    const float* w_mlp     = nullptr;  // device FP32 [40]
    const float* dir2_attn = nullptr;  // optional orthogonal rank-2 [40][2048]
    const float* w2_attn   = nullptr;  // optional device FP32 [40]
    const float* dir2_mlp  = nullptr;  // optional orthogonal rank-2 [40][2048]
    const float* w2_mlp    = nullptr;  // optional device FP32 [40]
    // Host-side active layer bitmasks used during eager Prefill to skip zero-weight layers
    // bit-identically (Decode/Verify graphs always read device w_attn/w_mlp without recapture).
    uint64_t attn_mask     = ~uint64_t(0);
    uint64_t mlp_mask      = ~uint64_t(0);
};

enum class Pass : uint8_t { Prefill, Decode, Verify, BatchedDecode };

struct StepIo {
    int32_t T                  = 0;
    const int32_t* tokens      = nullptr;  // device [T]
    const int32_t* positions   = nullptr;  // device [T] (consecutive except BatchedDecode)
    Pass pass                  = Pass::Prefill;
    // Prefill only: host copy of positions[T-1] (sizes the indexer score grid) and host slot id.
    int32_t last_position      = 0;
    int32_t slot               = 0;
    // Device slot routing for CUDA-graph-capturable single-slot (Decode/Verify) or BatchedDecode.
    const int32_t* single_slot = nullptr;  // device [1]; nullptr => host `slot`
    const int32_t* slot_ids    = nullptr;  // device [T] for BatchedDecode
    // Paged QSA page table (tables == nullptr => identity mapping).
    kernels::PageTableView page_table{};
    // Optional multimodal M-RoPE positions (Prefill) or scalar rope_delta (Decode/Verify/Batched).
    kernels::QsaRopeView rope{};
    // Optional visual embeddings to scatter into ws.X during embed() (Prefill only).
    int32_t vis_count              = 0;
    const int32_t* vis_rows        = nullptr;  // device [vis_count]
    const __nv_bfloat16* vis_embeds = nullptr; // device BF16 [vis_count][2048]
    // Optional Loop4-HC per-step override: 0 = use ForwardContext default, 1 = single-pass fast path.
    int32_t loop_passes            = 0;
    // Per-step HC-Cascade v4.0 activation (false = baseline fast path, true = active).
    bool hccascade_active          = false;
    // Optional device-resident tree spec (Tree-MTP target verify or batched MTP beam step).
    const TreeSpecDev* tree        = nullptr;
};

struct ForwardContext {
    const ModelWeights* weights          = nullptr;
    ModelState* state                    = nullptr;
    Workspace* ws                        = nullptr;
    const uint8_t* ple_rows              = nullptr;  // device-visible staged FP8 n-gram rows
    float ple_weight_scale               = 1.0f;
    bool dense_bf16                      = false;
    kernels::Fp8LinearPath fp8_path      = kernels::Fp8LinearPath::Auto;
    kernels::CublasLtContext* cublas     = nullptr;
    // Background stream for GDN/PLE verify folds overlapped with MTP drafting.
    cudaStream_t bg_stream               = nullptr;
    // Auxiliary stream for short parallel branches inside a layer (GDN ab+gating, QSA indexer,
    // MoE shared expert).
    cudaStream_t aux_stream              = nullptr;
    const RuntimeAblation* ablation      = nullptr;
    const DFlashWeights* dflash          = nullptr;
    // Loop4-HC v3.0 recurrent-depth sidecar (loop4hc == nullptr or passes == 1 => disabled).
    const Loop4HCWeights* loop4hc        = nullptr;
    int32_t loop4hc_passes               = 1;
    bool loop4hc_prompt_split            = false;
    bool loop4hc_dflash_tap_pass0        = false;
    float loop4hc_cd_omega               = 0.0f;
    // Adaptive HC-Cascade v4.0 single-pass sidecar (hccascade == nullptr => disabled).
    const HCCascadeWeights* hccascade    = nullptr;
    float hccascade_u_thresh             = 0.0f;
    bool hccascade_hop2_enabled          = true;
    bool tp2_ar_bf16                     = false;
    cublasHandle_t loop4hc_cublas        = nullptr;
    // TP2 communicator & rank metadata (tp_size == 1 leaves comm == nullptr).
    kernels::P2pComm* comm               = nullptr;
    int32_t tp_size                      = 1;
    int32_t tp_rank                      = 0;
    bool mtp_rank0_only                  = false;    // run MTP unsharded (tp=1) on rank 0 only
    const Fp8Weight* peer_lm_head        = nullptr;  // rank 1's lm_head (on rank 0 for DFlash supplement)
};

class Forward {
public:
    explicit Forward(const ForwardContext& ctx);
    ~Forward();
    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    void set_workspace(Workspace& workspace) noexcept { ctx_.ws = &workspace; }
    void set_ablation(const RuntimeAblation* ablation) noexcept { ctx_.ablation = ablation; }
    // Optional prefill probe: called after stream sync right after attn_gr (kind=0) and mlp_gr (kind=1)
    // with ws.mix BF16 [T][2048] valid on device.
    void set_gr_read_hook(std::function<void(int32_t layer, int32_t kind, int32_t T)> hook) {
        gr_read_hook_ = std::move(hook);
    }

    void embed(const StepIo& io, cudaStream_t s);
    void layer_attn(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass = 0,
                    bool capture_dflash_core = true);
    void layer_moe(int32_t l, const StepIo& io, cudaStream_t s);
    void layer(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass = 0,
               bool capture_dflash_core = true);
    // Runs all 40 decoder layers (with Prelude -> Looped Core -> Coda when Loop4-HC is active).
    void run_all_layers(const StepIo& io, cudaStream_t s);
    // Loop4-HC bridge primitives (used by run_all_layers and run_all_layers_tp2).
    void loop4hc_save_anchor(int32_t T, cudaStream_t s);
    void loop4hc_save_tap(int32_t mixer_slot, int32_t pass, int32_t T, cudaStream_t s);
    void loop4hc_apply_entry(int32_t pass, int32_t T, cudaStream_t s);
    void loop4hc_apply_mixer(int32_t mixer_slot, int32_t pass, int32_t T, cudaStream_t s);
    void loop4hc_apply_cd(int32_t T, cudaStream_t s);
    void final_mixer(const MixerWeights& w, const float* X, int32_t rows, __nv_bfloat16* mix_out,
                     cudaStream_t s);
    void lm_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s);
    void draft_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s);
    void mtp_layer(const float* x_src, const StepIo& io, cudaStream_t s);
    void mtp_layer_kv_prep(const float* x_src, const StepIo& io, cudaStream_t s);
    void mtp_layer_finish_single(float* x_inout, const StepIo& io, cudaStream_t s);
    void mtp_layer_prefill(const float* x_src, const StepIo& io, cudaStream_t s);
    // Compacts accepted winning_path QSA KV slots and folds indexer ring/block_keys across all main QSA caches.
    void fold_qsa_tree(const int32_t* base_pos, const int8_t* winning_path, const int32_t* commit,
                       const kernels::PageTableView& pt, const kernels::QsaRopeView& rope,
                       cudaStream_t s, bool loop4hc_active = true);

    // DFlash2 context KV materialization (prefill: pos0_dev=nullptr; decode/verify: device pos0 &
    // valid_count guard so only committed rows enter the sliding-window ring).
    void dflash_context_materialize(int32_t T, const int32_t* pos0_dev,
                                    const int32_t* valid_count_dev, int32_t pos0_host,
                                    cudaStream_t s, int32_t slot = 0,
                                    const int32_t* single_slot = nullptr);
    // Batched decode DFlash2 context KV materialization (B independent slots) so every slot's
    // sliding-window KV ring stays exact across BatchedDecode -> B=1 DFlash2 transitions.
    void dflash_context_materialize_batched(int32_t B, const int32_t* positions_dev,
                                            const int32_t* slot_ids_dev, cudaStream_t s);
    // DFlash2 5-layer block-diffusion draft + candidate selector (writes 7 drafts + distributions).
    void dflash_draft_block(const int32_t* anchor_dev, const int32_t* pos0_dev,
                            const int32_t* add_count_dev, const uint32_t* seq_dev,
                            const kernels::SamplingConfig* sampling_cfg, int32_t* drafts_out,
                            kernels::DraftDistribution* dists_out, bool use_draft_head,
                            cudaStream_t s, const int32_t* single_slot = nullptr,
                            int32_t hop_offset = 0);

    // Background branch (verify GDN/PLE folds overlapped with MTP drafts).
    cudaStream_t fork_background(cudaStream_t s);
    void join_background(cudaStream_t s);

    [[nodiscard]] const ForwardContext& context() const noexcept { return ctx_; }

private:
    void dense(const __nv_bfloat16* x, int32_t T, const Fp8Weight& w,
               const kernels::LinearEpilogueParams& ep, cudaStream_t s);
    void dense(const __nv_bfloat16* x, int32_t T, const Bf16Weight& w,
               const kernels::LinearEpilogueParams& ep, cudaStream_t s);
    void gr_front(const float* X, int32_t T, const float* hc_norm, const __nv_bfloat16* inject,
                  const Fp8Weight& down, cudaStream_t s);
    void gr_read(const GrWeights& w, const float* X, int32_t T, cudaStream_t s);
    void ple(const StepIo& io, cudaStream_t s);
    void gdn(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass = 0);
    void qsa(const QsaWeights& w, int32_t cache, int32_t layer_idx, float* X, const StepIo& io,
             cudaStream_t s);
    void moe(const MoeWeights& w, int32_t l, float* X, const StepIo& io, cudaStream_t s);

    cudaStream_t fork_aux(const StepIo& io, cudaStream_t s);
    void join_aux(cudaStream_t s);

    ForwardContext ctx_;
    cudaEvent_t bg_fork_  = nullptr;
    cudaEvent_t bg_join_  = nullptr;
    bool bg_pending_      = false;
    cudaEvent_t aux_fork_ = nullptr;
    cudaEvent_t aux_join_ = nullptr;
    std::function<void(int32_t, int32_t, int32_t)> gr_read_hook_;
};

// Lockstep TP=2 execution of all 40 decoder layers (handles stock 0..39, Loop4-HC Prompt-Split,
// and Loop4-HC Uniform / Decode / Verify / BatchedDecode).
void run_all_layers_tp2(Forward& fwd0, Forward& fwd1, const StepIo& io0, const StepIo& io1,
                        cudaStream_t s0, cudaStream_t s1, int dev0, int dev1);

}  // namespace qwengine::model
