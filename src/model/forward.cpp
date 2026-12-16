#include "model/forward.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/hccascade/hccascade.h"
#include "kernels/loop4hc/loop4hc.h"
#include "kernels/mtp/mtp.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "model/step_kernels.h"

#include <algorithm>
#include <stdexcept>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

k::Fp8RowWeight fp8(const Fp8Weight& w) { return {w.codes, w.scales, w.n, w.k}; }
k::Bf16Weight bf16(const Bf16Weight& w) { return {w.data, w.n, w.k}; }

}  // namespace

Forward::Forward(const ForwardContext& ctx) : ctx_(ctx) {
    if (!ctx_.weights || !ctx_.state || !ctx_.ws || !ctx_.cublas) {
        throw std::invalid_argument("Forward: weights, state, workspace and cublas are required");
    }
    if (ctx_.dense_bf16 && !ctx_.weights->has_bf16()) {
        throw std::invalid_argument("Forward: dense_bf16 requires BF16 weight copies");
    }
    if (!ctx_.dense_bf16 && !ctx_.weights->lm_head().codes) {
        throw std::invalid_argument("Forward: FP8 dense mode requires FP8 weights");
    }
    if (ctx_.tp_size != 1 && ctx_.tp_size != 2) {
        throw std::invalid_argument("Forward: tp_size must be 1 or 2");
    }
    if (ctx_.tp_size == 2 && !ctx_.comm) {
        throw std::invalid_argument("Forward: tp_size == 2 requires P2pComm");
    }
    if (ctx_.bg_stream) {
        check(cudaEventCreateWithFlags(&bg_fork_, cudaEventDisableTiming), "bg fork event");
        check(cudaEventCreateWithFlags(&bg_join_, cudaEventDisableTiming), "bg join event");
    }
    if (ctx_.aux_stream && (ctx_.dense_bf16 || ctx_.fp8_path != k::Fp8LinearPath::A8)) {
        check(cudaEventCreateWithFlags(&aux_fork_, cudaEventDisableTiming), "aux fork event");
        check(cudaEventCreateWithFlags(&aux_join_, cudaEventDisableTiming), "aux join event");
    }
}

Forward::~Forward() {
    if (bg_fork_) cudaEventDestroy(bg_fork_);
    if (bg_join_) cudaEventDestroy(bg_join_);
    if (aux_fork_) cudaEventDestroy(aux_fork_);
    if (aux_join_) cudaEventDestroy(aux_join_);
}

cudaStream_t Forward::fork_background(cudaStream_t s) {
    if (!bg_fork_) return nullptr;
    check(cudaEventRecord(bg_fork_, s), "bg fork");
    check(cudaStreamWaitEvent(ctx_.bg_stream, bg_fork_, 0), "bg fork wait");
    bg_pending_ = true;
    return ctx_.bg_stream;
}

void Forward::join_background(cudaStream_t s) {
    if (!bg_pending_) return;
    check(cudaEventRecord(bg_join_, ctx_.bg_stream), "bg join");
    check(cudaStreamWaitEvent(s, bg_join_, 0), "bg join wait");
    bg_pending_ = false;
}

cudaStream_t Forward::fork_aux(const StepIo& io, cudaStream_t s) {
    if (!aux_fork_ || io.pass == Pass::Prefill ||
        (ctx_.dense_bf16 && io.T > k::kLinearBf16GemvMaxTokens)) {
        return nullptr;
    }
    check(cudaEventRecord(aux_fork_, s), "aux fork");
    check(cudaStreamWaitEvent(ctx_.aux_stream, aux_fork_, 0), "aux fork wait");
    return ctx_.aux_stream;
}

void Forward::join_aux(cudaStream_t s) {
    check(cudaEventRecord(aux_join_, ctx_.aux_stream), "aux join");
    check(cudaStreamWaitEvent(s, aux_join_, 0), "aux join wait");
}

void Forward::dense(const __nv_bfloat16* x, int32_t T, const Fp8Weight& w,
                    const k::LinearEpilogueParams& ep, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    if (ctx_.dense_bf16) {
        k::linear_bf16(x, T, {w.bf16, w.n, w.k}, ep, ctx_.cublas, ws.linear_ws, ws.linear_ws_bytes, s);
    } else {
        const k::Fp8LinearPath path =
            (w.n == dims::kVocab || w.n == dims::kVocab / 2) ? k::Fp8LinearPath::Auto : ctx_.fp8_path;
        k::linear_fp8(x, T, fp8(w), ep, ws.linear_ws, ws.linear_ws_bytes, s, path);
    }
}

void Forward::dense(const __nv_bfloat16* x, int32_t T, const Bf16Weight& w,
                    const k::LinearEpilogueParams& ep, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    k::linear_bf16(x, T, bf16(w), ep, ctx_.cublas, ws.linear_ws, ws.linear_ws_bytes, s);
}

void Forward::embed(const StepIo& io, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    k::embed_gather(ctx_.weights->embedding().device, io.tokens, io.T, ws.X, nullptr, s);
    if (io.vis_count > 0 && io.vis_rows != nullptr && io.vis_embeds != nullptr) {
        k::embed_scatter_visual(io.vis_embeds, io.vis_rows, io.vis_count, ws.X, s);
    }
}

void Forward::gr_front(const float* X, int32_t T, const float* hc_norm,
                       const __nv_bfloat16* inject, const Fp8Weight& down, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    if (T <= k::kGrNormDownMaxTokens) {
        if (ctx_.dense_bf16) {
            k::gr_norm_down_bf16(X, T, hc_norm, inject, down.bf16, ws.Xn,
                                 inject ? ws.inj : nullptr, ws.r, s);
            return;
        }
        if (ctx_.fp8_path != k::Fp8LinearPath::A8) {
            k::gr_norm_down(X, T, hc_norm, inject, down.codes, down.scales, ws.Xn,
                            inject ? ws.inj : nullptr, ws.r, s);
            return;
        }
    }
    k::gr_norm(X, T, hc_norm, inject, ws.Xn, inject ? ws.inj : nullptr, s);
    dense(ws.Xn, T, down, k::linear_silu_quarter(ws.r), s);
}

void Forward::gr_read(const GrWeights& w, const float* X, int32_t T, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    gr_front(X, T, w.hc_norm.data, w.inject.data, w.down, s);
    dense(ws.r, T, w.up, k::linear_gr_mix(ws.mix, ws.Xn), s);
}

void Forward::final_mixer(const MixerWeights& w, const float* X, int32_t rows,
                          __nv_bfloat16* mix_out, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    gr_front(X, rows, w.hc_norm.data, nullptr, w.down, s);
    dense(ws.r, rows, w.up, k::linear_gr_mix(mix_out, ws.Xn), s);
}

void Forward::lm_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s) {
    if (rows > ctx_.ws->options.logit_rows) throw std::invalid_argument("lm_head: too many rows");
    dense(mix, rows, ctx_.weights->lm_head(), k::linear_store_f32(logits), s);
}

void Forward::draft_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s) {
    if (rows > ctx_.ws->options.logit_rows) throw std::invalid_argument("draft_head: too many rows");
    if (!ctx_.weights->draft_head().loaded()) throw std::logic_error("draft_head: no draft vocabulary");
    dense(mix, rows, ctx_.weights->draft_head(), k::linear_store_f32(logits), s);
}

void Forward::ple(const StepIo& io, cudaStream_t s) {
    Workspace& ws       = *ctx_.ws;
    const PleWeights& w = ctx_.weights->ple();
    k::ple_dequant(ctx_.ple_rows, io.T, ctx_.ple_weight_scale, ws.E, s);
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        dense(ws.E, io.T, w.value, k::linear_store_bf16(ws.V), aux);
    }
    dense(ws.E, io.T, w.key, k::linear_store_bf16(ws.K), s);
    if (aux) {
        join_aux(s);
    } else {
        dense(ws.E, io.T, w.value, k::linear_store_bf16(ws.V), s);
    }
    const k::PleMixWeights mw{w.norm_key.data, w.norm_query.data, w.norm_conv.data, w.conv.data};
    if (io.pass == Pass::BatchedDecode) {
        k::ple_mix_batched(ws.X, ws.K, ws.V, mw, ctx_.state->ple_conv_state_base(), io.slot_ids,
                           ws.c_record, io.T, ws.ple_ws, ws.ple_ws_bytes, s);
    } else if (io.pass == Pass::Verify && io.tree != nullptr) {
        const __nv_bfloat16* cs = io.single_slot != nullptr
                                      ? ctx_.state->ple_conv_state_base()
                                      : ctx_.state->ple_conv_state(io.slot);
        k::ple_mix_tree(ws.X, ws.K, ws.V, mw, cs, ws.c_record, io.tree, io.T, ws.ple_ws,
                        ws.ple_ws_bytes, s, io.single_slot);
    } else if (io.single_slot != nullptr) {
        k::ple_mix(ws.X, ws.K, ws.V, mw, ctx_.state->ple_conv_state_base(), ws.c_record, io.T,
                   /*commit_state=*/io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s,
                   io.single_slot);
    } else {
        k::ple_mix(ws.X, ws.K, ws.V, mw, ctx_.state->ple_conv_state(io.slot), ws.c_record, io.T,
                   /*commit_state=*/io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s,
                   nullptr);
    }
}

void Forward::gdn(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass) {
    Workspace& ws       = *ctx_.ws;
    ModelState& st      = *ctx_.state;
    const GdnWeights& w = ctx_.weights->layer(l).gdn;
    const int32_t gi    = st.virtual_gdn_layer(l, loop_pass);
    const int32_t T     = io.T;
    const int32_t tp    = ctx_.tp_size;
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), aux);
        k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, aux, tp);
    }
    dense(ws.mix, T, w.qkvz, k::linear_store_bf16(ws.qkvz), s);
    if (!aux) dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), s);
    switch (io.pass) {
    case Pass::Prefill:
        k::gdn_conv_prefill(ws.qkvz, w.conv.data, st.gdn_conv(gi, io.slot),
                            st.gdn_conv(gi, io.slot), ws.conv_out, T, s, tp);
        k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s, tp);
        k::gdn_prefill(ws.conv_out, ws.g, ws.beta, st.gdn_recurrent(gi, io.slot),
                       st.gdn_recurrent(gi, io.slot), ws.core, T, ws.gdn_ws, ws.gdn_ws_bytes, s,
                       tp);
        break;
    case Pass::Decode:
        k::gdn_conv_decode(ws.qkvz, w.conv.data, st.gdn_pool(), gi, st.gdn_control(), ws.conv_out, s);
        if (aux) join_aux(s);
        else k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s, tp);
        k::gdn_recurrent_decode(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(),
                                ws.core, s);
        break;
    case Pass::Verify:
        if (io.tree != nullptr) {
            k::gdn_conv_record_tree(ws.qkvz, w.conv.data, st.gdn_pool(), gi, st.gdn_control(),
                                    io.tree, st.gdn_records(), T, ws.conv_out, s);
            if (aux) join_aux(s);
            else k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s, tp);
            k::gdn_recurrent_record_tree(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi,
                                         st.gdn_control(), io.tree, st.gdn_records(), T, ws.core,
                                         s);
        } else {
            k::gdn_conv_record(ws.qkvz, w.conv.data, st.gdn_pool(), gi, st.gdn_control(),
                               st.gdn_records(), T, ws.conv_out, s);
            if (aux) join_aux(s);
            else k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s, tp);
            k::gdn_recurrent_record(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(),
                                    st.gdn_records(), T, ws.core, s);
        }
        break;
    case Pass::BatchedDecode:
        k::gdn_conv_decode_batched(ws.qkvz, w.conv.data, st.gdn_pool(), gi, io.slot_ids, T,
                                   ws.conv_out, s);
        if (aux) join_aux(s);
        else k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s, tp);
        k::gdn_recurrent_decode_batched(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, io.slot_ids,
                                        T, ws.core, s);
        break;
    }
    k::gdn_out_norm(ws.core, ws.qkvz + dims::kGdnConvChannels / tp, dims::kGdnQkvzRows / tp,
                    w.norm.data, ws.normed, T, s, tp);
    const bool ablate_attn = ctx_.ablation && ctx_.ablation->dir_attn && ctx_.ablation->w_attn &&
                             (io.pass != Pass::Prefill || ((ctx_.ablation->attn_mask >> l) & 1ull));
    float* target_X = ws.X;
    if (ablate_attn) {
        check(cudaMemsetAsync(ws.X_mtp, 0,
                              std::size_t(T) * dims::kStreamHidden * sizeof(float), s),
              "gdn ablate zero");
        target_X = ws.X_mtp;
    }
    if (tp == 2) {
        const bool use_bf16_ar =
            ctx_.tp2_ar_bf16 || (io.pass == Pass::Prefill && T > 64);
        if (use_bf16_ar) {
            __nv_bfloat16* partial = ctx_.comm->partial_bf16(ctx_.tp_rank, /*slot=*/0);
            if (io.pass == Pass::Prefill && T >= 512) {
                const int32_t T0 = (T / 2) & ~15;
                const int32_t T1 = T - T0;
                dense(ws.normed, T0, w.out, k::linear_store_bf16(partial), s);
                ctx_.comm->enqueue_dma_slice_bf16(ctx_.tp_rank, /*slot=*/0, 0, T0, s,
                                                  /*is_last=*/false);
                dense(ws.normed + std::size_t(T0) * w.out.k, T1, w.out,
                      k::linear_store_bf16(partial + std::size_t(T0) * dims::kHidden), s);
                ctx_.comm->enqueue_dma_slice_bf16(ctx_.tp_rank, /*slot=*/0, T0, T1, s,
                                                  /*is_last=*/true);
                ctx_.comm->finish_allreduce_gr_write_bf16(ctx_.tp_rank, /*slot=*/0, T, ws.inj,
                                                          target_X, s);
            } else {
                dense(ws.normed, T, w.out, k::linear_store_bf16(partial), s);
                ctx_.comm->allreduce_gr_write_bf16(ctx_.tp_rank, /*slot=*/0, T, ws.inj, target_X,
                                                   s);
            }
        } else {
            float* partial = ctx_.comm->partial_f32(ctx_.tp_rank, /*slot=*/0);
            dense(ws.normed, T, w.out, k::linear_store_f32(partial), s);
            ctx_.comm->allreduce_gr_write_f32(ctx_.tp_rank, /*slot=*/0, T, ws.inj, target_X, s);
        }
    } else {
        dense(ws.normed, T, w.out, k::linear_gr_write(target_X, ws.inj), s);
    }
    if (ablate_attn) {
        step_ablate_delta_add(
            ws.X, ws.X_mtp, ctx_.ablation->dir_attn + std::size_t(l) * dims::kHidden,
            ctx_.ablation->w_attn + l, T, s,
            ctx_.ablation->dir2_attn ? ctx_.ablation->dir2_attn + std::size_t(l) * dims::kHidden : nullptr,
            ctx_.ablation->w2_attn ? ctx_.ablation->w2_attn + l : nullptr);
    }
}

void Forward::qsa(const QsaWeights& w, int32_t cache, int32_t layer_idx, float* X, const StepIo& io,
                  cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const QsaLayerState& st = ctx_.state->qsa(cache);
    const int32_t T         = io.T;
    const int32_t tp        = (layer_idx < 0 && ctx_.mtp_rank0_only) ? 1 : ctx_.tp_size;
    const int32_t max_blocks = io.pass == Pass::Prefill
                                   ? std::max<int32_t>(1, (io.last_position + 1) / 4)
                                   : ctx_.state->max_blocks();
    k::PageTableView pt     = io.page_table;
    __nv_bfloat16* ring     = st.ring;
    if (io.pass == Pass::BatchedDecode) {
        pt.slot_ids    = io.slot_ids;
        pt.single_slot = nullptr;
    } else if (io.single_slot != nullptr) {
        pt.single_slot = io.single_slot;
        pt.slot_ids    = nullptr;
    } else {
        ring = ctx_.state->qsa_ring(cache, io.slot);
    }
    k::QsaRopeView rope = io.rope;
    if (io.tree != nullptr) rope.tree = io.tree;
    if (rope.mrope_positions != nullptr && rope.mrope_ring == nullptr) {
        rope.mrope_ring = (io.single_slot == nullptr && io.pass != Pass::BatchedDecode)
                              ? ctx_.state->mrope_ring(io.slot)
                              : ctx_.state->mrope_ring_base();
    }
    auto run_indexer = [&](cudaStream_t st_s) {
        if (io.pass == Pass::BatchedDecode) {
            k::indexer_prepare_batched(ws.idx, io.positions, T, w.idx_q_norm.data,
                                       w.idx_k_norm.data, ring, st.block_keys, ws.q_idx, pt, st_s,
                                       rope);
        } else if (io.tree != nullptr) {
            __nv_bfloat16* raw_out =
                (layer_idx >= 0)
                    ? (ws.qsa_idx_raw + static_cast<std::size_t>(cache) * dims::kMaxStepTokens *
                                            dims::kIndexerHeadDim)
                    : nullptr;
            k::indexer_prepare_tree(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data,
                                    ring, st.block_keys, ws.q_idx, raw_out, io.tree, st_s, pt,
                                    rope);
        } else {
            k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, ring,
                               st.block_keys, ws.q_idx, st_s, pt, rope);
        }
        k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, T, max_blocks, ws.score_ws,
                              ws.score_ws_bytes, ws.selected, ws.counts, st_s, pt, io.tree);
    };
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), aux);
        run_indexer(aux);
    }
    dense(ws.mix, T, w.qkv, k::linear_store_bf16(ws.qkv), s);
    if (!aux) dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q,
                                  ws.k, s, pt, rope);
    if (aux) {
        join_aux(s);
    } else {
        run_indexer(s);
    }
    k::qsa_attention(st.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T, ws.attn_ws,
                     ws.attn_ws_bytes, ws.attn, s, pt, io.tree);
    const bool ablate_attn = layer_idx >= 0 && ctx_.ablation && ctx_.ablation->dir_attn &&
                             ctx_.ablation->w_attn &&
                             (io.pass != Pass::Prefill || ((ctx_.ablation->attn_mask >> layer_idx) & 1ull));
    float* target_X = X;
    if (ablate_attn) {
        check(cudaMemsetAsync(ws.X_mtp, 0,
                              std::size_t(T) * dims::kStreamHidden * sizeof(float), s),
              "qsa ablate zero");
        target_X = ws.X_mtp;
    }
    if (tp == 2) {
        const bool use_bf16_ar =
            ctx_.tp2_ar_bf16 || (io.pass == Pass::Prefill && T > 64);
        if (use_bf16_ar) {
            __nv_bfloat16* partial = ctx_.comm->partial_bf16(ctx_.tp_rank, /*slot=*/0);
            if (io.pass == Pass::Prefill && T >= 512) {
                const int32_t T0 = (T / 2) & ~15;
                const int32_t T1 = T - T0;
                dense(ws.attn, T0, w.o, k::linear_store_bf16(partial), s);
                ctx_.comm->enqueue_dma_slice_bf16(ctx_.tp_rank, /*slot=*/0, 0, T0, s,
                                                  /*is_last=*/false);
                dense(ws.attn + std::size_t(T0) * w.o.k, T1, w.o,
                      k::linear_store_bf16(partial + std::size_t(T0) * dims::kHidden), s);
                ctx_.comm->enqueue_dma_slice_bf16(ctx_.tp_rank, /*slot=*/0, T0, T1, s,
                                                  /*is_last=*/true);
                ctx_.comm->finish_allreduce_gr_write_bf16(ctx_.tp_rank, /*slot=*/0, T, ws.inj,
                                                          target_X, s);
            } else {
                dense(ws.attn, T, w.o, k::linear_store_bf16(partial), s);
                ctx_.comm->allreduce_gr_write_bf16(ctx_.tp_rank, /*slot=*/0, T, ws.inj, target_X,
                                                   s);
            }
        } else {
            float* partial = ctx_.comm->partial_f32(ctx_.tp_rank, /*slot=*/0);
            dense(ws.attn, T, w.o, k::linear_store_f32(partial), s);
            ctx_.comm->allreduce_gr_write_f32(ctx_.tp_rank, /*slot=*/0, T, ws.inj, target_X, s);
        }
    } else {
        dense(ws.attn, T, w.o, k::linear_gr_write(target_X, ws.inj), s);
    }
    if (ablate_attn) {
        step_ablate_delta_add(
            X, ws.X_mtp, ctx_.ablation->dir_attn + std::size_t(layer_idx) * dims::kHidden,
            ctx_.ablation->w_attn + layer_idx, T, s,
            ctx_.ablation->dir2_attn ? ctx_.ablation->dir2_attn + std::size_t(layer_idx) * dims::kHidden : nullptr,
            ctx_.ablation->w2_attn ? ctx_.ablation->w2_attn + layer_idx : nullptr);
    }
}

void Forward::moe(const MoeWeights& w, int32_t l, float* X, const StepIo& io, cudaStream_t s) {
    Workspace& ws    = *ctx_.ws;
    const int32_t T  = io.T;
    const bool mtp   = l < 0;
    const int32_t tp = (mtp && ctx_.mtp_rank0_only) ? 1 : ctx_.tp_size;
    const k::ExpertWeights& exp = mtp ? ctx_.weights->mtp().experts : ctx_.weights->layer(l).experts;
    const bool ablate_mlp =
        !mtp && ctx_.ablation && ctx_.ablation->dir_mlp && ctx_.ablation->w_mlp &&
        (io.pass != Pass::Prefill || ((ctx_.ablation->mlp_mask >> l) & 1ull));
    float* target_X = X;
    if (ablate_mlp) {
        check(cudaMemsetAsync(ws.X_mtp, 0,
                              std::size_t(T) * dims::kStreamHidden * sizeof(float), s),
              "moe ablate zero");
        target_X = ws.X_mtp;
    }
    dense(ws.mix, T, w.router, k::linear_store_f32(ws.router), s);
    if (!mtp && io.hccascade_active && ctx_.hccascade && ctx_.hccascade->has_router_refiner(l)) {
        const auto& rr = ctx_.hccascade->router_refiner(l);
        k::hccascade_router_refine(ws.Xn, rr.down_proj, rr.up_proj, T, rr.rank, rr.max_logit_delta,
                                   ws.router, dims::kRouterRows, s);
    }
    if (io.pass == Pass::Prefill) {
        dense(ws.mix, T, w.shared_gate_up, k::linear_swiglu(ws.shared_h), s);
        dense(ws.shared_h, T, w.shared_down,
              k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterRows), s);
        if (tp == 2 && (ctx_.tp2_ar_bf16 || T > 64)) {
            __nv_bfloat16* partial_bf16 = ctx_.comm->partial_bf16(ctx_.tp_rank, /*slot=*/1);
            k::moe_prefill(ws.mix, ws.router, dims::kRouterRows, T, exp, ws.y_shared, ws.inj,
                           target_X, ws.moe_prefill, s, tp, nullptr, partial_bf16);
            ctx_.comm->allreduce_gr_write_bf16(ctx_.tp_rank, /*slot=*/1, T, ws.inj, target_X, s);
        } else {
            float* partial = tp == 2 ? ctx_.comm->partial_f32(ctx_.tp_rank, /*slot=*/1) : nullptr;
            k::moe_prefill(ws.mix, ws.router, dims::kRouterRows, T, exp, ws.y_shared, ws.inj,
                           target_X, ws.moe_prefill, s, tp, partial);
            if (tp == 2) {
                ctx_.comm->allreduce_gr_write_f32(ctx_.tp_rank, /*slot=*/1, T, ws.inj, target_X, s);
            }
        }
    } else {
        const cudaStream_t aux    = fork_aux(io, s);
        const cudaStream_t shared = aux ? aux : s;
        dense(ws.mix, T, w.shared_gate_up, k::linear_swiglu(ws.shared_h), shared);
        dense(ws.shared_h, T, w.shared_down,
              k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterRows),
              shared);
        k::moe_route_decode(ws.router, dims::kRouterRows, T, ws.moe_decode.idx, ws.moe_decode.wts,
                            s);
        k::moe_up_decode(ws.mix, T, ws.moe_decode.idx, exp, ws.moe_decode.act, /*pdl=*/true, s, tp);
        if (aux) join_aux(s);
        if (tp == 2) {
            if (ctx_.tp2_ar_bf16) {
                __nv_bfloat16* partial = ctx_.comm->partial_bf16(ctx_.tp_rank, /*slot=*/1);
                k::moe_down_partial_decode_bf16(ws.moe_decode.act, T, ws.moe_decode.idx,
                                                ws.moe_decode.wts, exp, ws.y_shared, partial,
                                                /*pdl=*/false, s, tp);
                ctx_.comm->allreduce_gr_write_bf16(ctx_.tp_rank, /*slot=*/1, T, ws.inj, target_X,
                                                   s);
            } else {
                float* partial = ctx_.comm->partial_f32(ctx_.tp_rank, /*slot=*/1);
                k::moe_down_partial_decode_f32(ws.moe_decode.act, T, ws.moe_decode.idx,
                                               ws.moe_decode.wts, exp, ws.y_shared, partial,
                                               /*pdl=*/false, s, tp);
                ctx_.comm->allreduce_gr_write_f32(ctx_.tp_rank, /*slot=*/1, T, ws.inj, target_X, s);
            }
        } else {
            k::moe_down_combine_decode(ws.moe_decode.act, T, ws.moe_decode.idx, ws.moe_decode.wts,
                                       exp, ws.y_shared, ws.inj, target_X, /*pdl=*/!ablate_mlp, s,
                                       1);
        }
    }
    if (ablate_mlp) {
        step_ablate_delta_add(
            X, ws.X_mtp, ctx_.ablation->dir_mlp + std::size_t(l) * dims::kHidden,
            ctx_.ablation->w_mlp + l, T, s,
            ctx_.ablation->dir2_mlp ? ctx_.ablation->dir2_mlp + std::size_t(l) * dims::kHidden : nullptr,
            ctx_.ablation->w2_mlp ? ctx_.ablation->w2_mlp + l : nullptr);
    }
    if (!mtp && io.hccascade_active && ctx_.hccascade_hop2_enabled && ctx_.hccascade &&
        ctx_.hccascade->has_hop2(l)) {
        const auto& h2 = ctx_.hccascade->hop2(l);
        k::hccascade_hop2_prep(X, h2.u_gate_w, h2.u_gate_b, h2.query_down, h2.query_up_t, T,
                               h2.query_rank, ctx_.hccascade_u_thresh, ws.hc_u, ws.hc_active_count,
                               ws.hc_unit, ws.hc_q_base, ws.hc_mid, ws.hc_q, s);
        if (io.pass == Pass::Prefill) {
            dense(ws.hc_q, T, w.router, k::linear_store_f32(ws.router), s);
            k::hccascade_hop2_router_delta_add(ws.hc_q, h2.delta_down, h2.delta_up, T,
                                               h2.delta_rank, h2.max_logit_delta, ws.router,
                                               dims::kRouterRows, s);
            float* partial =
                (tp == 2) ? ctx_.comm->partial_f32(ctx_.tp_rank, /*slot=*/1) : ws.hc_y;
            k::moe_prefill(ws.hc_q, ws.router, dims::kRouterRows, T, exp, /*y_shared=*/nullptr,
                           /*inj=*/nullptr, /*X=*/nullptr, ws.moe_prefill, s, tp, partial);
            if (tp == 2) {
                ctx_.comm->allreduce_sum_f32(ctx_.tp_rank, /*slot=*/1, T, ws.hc_y, s);
            }
            k::hccascade_hop2_inject(ws.hc_y, ws.hc_u, /*active_count=*/nullptr, h2.out_down,
                                     h2.out_up_t, h2.g_hop2_eff, h2.lane0, h2.lane1, T, h2.out_rank,
                                     ctx_.hccascade_u_thresh, X, s);
        } else {
            k::hccascade_hop2_route_decode(ws.hc_q, w.router.data, h2.delta_down, h2.delta_up,
                                           ws.hc_u, ws.hc_active_count, T, h2.delta_rank,
                                           h2.max_logit_delta, ctx_.hccascade_u_thresh,
                                           ws.moe_decode.idx, ws.moe_decode.wts, s);
            k::moe_up_decode(ws.hc_q, T, ws.moe_decode.idx, exp, ws.moe_decode.act, /*pdl=*/false,
                             s, tp, ws.hc_active_count);
            if (tp == 2) {
                float* partial = ctx_.comm->partial_f32(ctx_.tp_rank, /*slot=*/1);
                k::moe_down_partial_decode_f32(ws.moe_decode.act, T, ws.moe_decode.idx,
                                               ws.moe_decode.wts, exp, /*y_shared=*/nullptr,
                                               partial, /*pdl=*/false, s, tp, ws.hc_active_count);
                ctx_.comm->allreduce_sum_f32(ctx_.tp_rank, /*slot=*/1, T, ws.hc_y, s,
                                             ws.hc_active_count);
            } else {
                k::moe_down_partial_decode_f32(ws.moe_decode.act, T, ws.moe_decode.idx,
                                               ws.moe_decode.wts, exp, /*y_shared=*/nullptr,
                                               ws.hc_y, /*pdl=*/false, s, 1, ws.hc_active_count);
            }
            k::hccascade_hop2_inject(ws.hc_y, ws.hc_u, ws.hc_active_count, h2.out_down, h2.out_up_t,
                                     h2.g_hop2_eff, h2.lane0, h2.lane1, T, h2.out_rank,
                                     ctx_.hccascade_u_thresh, X, s);
        }
    }
}

void Forward::layer_attn(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass,
                         bool capture_dflash_core) {
    Workspace& ws         = *ctx_.ws;
    const LayerWeights& L = ctx_.weights->layer(l);
    if (l == dims::kPleLayer) ple(io, s);
    gr_read(L.attn_gr, ws.X, io.T, s);
    if (ctx_.dflash && ctx_.dflash->loaded() && capture_dflash_core) {
        const int32_t tap_slot = ctx_.dflash->tap_slot_for_layer(l);
        if (tap_slot >= 0) {
            const int32_t row_off = std::max<int32_t>(0, io.T - ws.dflash_max_ctx_rows);
            k::dflash_capture_tap(ws.mix, io.T, row_off, tap_slot, ws.dflash_feat, s);
        }
    }
    if (gr_read_hook_ && io.pass == Pass::Prefill) {
        check(cudaStreamSynchronize(s), "gr_read_hook attn");
        gr_read_hook_(l, 0, io.T);
    }
    if (L.qsa) {
        qsa(L.attn, ctx_.state->virtual_qsa_cache(l, loop_pass), l, ws.X, io, s);
    } else {
        gdn(l, io, s, loop_pass);
    }
}

void Forward::layer_moe(int32_t l, const StepIo& io, cudaStream_t s) {
    Workspace& ws         = *ctx_.ws;
    const LayerWeights& L = ctx_.weights->layer(l);
    gr_read(L.mlp_gr, ws.X, io.T, s);
    if (gr_read_hook_ && io.pass == Pass::Prefill) {
        check(cudaStreamSynchronize(s), "gr_read_hook mlp");
        gr_read_hook_(l, 1, io.T);
    }
    moe(L.moe, l, ws.X, io, s);
}

void Forward::layer(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass,
                    bool capture_dflash_core) {
    layer_attn(l, io, s, loop_pass, capture_dflash_core);
    layer_moe(l, io, s);
}

void Forward::loop4hc_save_anchor(int32_t T, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    k::loop4hc_copy_stream(ws.X, ws.l4_anchor, T, s);
}

void Forward::loop4hc_save_tap(int32_t mixer_slot, int32_t pass, int32_t T, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    k::loop4hc_copy_stream(ws.X, ws.l4_taps[mixer_slot][pass], T, s);
}

void Forward::loop4hc_apply_entry(int32_t pass, int32_t T, cudaStream_t s) {
    Workspace& ws               = *ctx_.ws;
    const Loop4HCWeights& l4    = *ctx_.loop4hc;
    const int32_t exit_slot     = l4.num_mixers() - 1;
    const float* prev_exits[k::kLoop4HCMaxPasses] = {};
    for (int32_t j = 0; j < pass; ++j) prev_exits[j] = ws.l4_taps[exit_slot][j];
    k::loop4hc_workspace_entry(ws.l4_anchor, prev_exits, pass, l4.entry_weights(pass), T, ws.X,
                               ws.l4_scratch, ctx_.loop4hc_cublas, s);
}

void Forward::loop4hc_apply_mixer(int32_t mixer_slot, int32_t pass, int32_t T, cudaStream_t s) {
    Workspace& ws            = *ctx_.ws;
    const Loop4HCWeights& l4 = *ctx_.loop4hc;
    const float* prev_taps[k::kLoop4HCMaxPasses] = {};
    for (int32_t j = 0; j < pass; ++j) prev_taps[j] = ws.l4_taps[mixer_slot][j];
    k::loop4hc_cross_pass_mixer(ws.X, prev_taps, pass, l4.mixer_weights(mixer_slot, pass), T, ws.X,
                                ws.l4_scratch, ctx_.loop4hc_cublas, s);
}

void Forward::loop4hc_apply_cd(int32_t T, cudaStream_t s) {
    if (ctx_.loop4hc_cd_omega == 0.0f) return;
    Workspace& ws            = *ctx_.ws;
    const Loop4HCWeights& l4 = *ctx_.loop4hc;
    const int32_t exit_slot  = l4.num_mixers() - 1;
    k::loop4hc_cd_hidden(ws.X, ws.l4_taps[exit_slot][0], ctx_.loop4hc_cd_omega,
                         l4.config().rms_eps, T, ws.X, s);
}

void Forward::run_all_layers(const StepIo& io, cudaStream_t s) {
    const int32_t T_passes = io.loop_passes > 0 ? io.loop_passes : ctx_.loop4hc_passes;
    if (!ctx_.loop4hc || !ctx_.loop4hc->loaded() || T_passes <= 1) {
        for (int32_t l = 0; l < dims::kLayers; ++l) layer(l, io, s);
        return;
    }
    const Loop4HCWeights& l4 = *ctx_.loop4hc;
    const Loop4HCConfig& cfg = l4.config();

    if (io.pass == Pass::Prefill && ctx_.loop4hc_prompt_split) {
        for (int32_t l = 0; l < dims::kLayers; ++l) layer(l, io, s, 0, /*capture_dflash_core=*/true);
        const int32_t pos0 = io.last_position - io.T + 1;
        ctx_.state->fork_core_pass0_to_extra_passes(io.slot, pos0, io.T,
                                                    io.page_table.tables != nullptr, s);
        return;
    }

    // Prelude: L0 .. core_start - 1 (once, pass 0).
    for (int32_t l = 0; l < cfg.core_start; ++l) layer(l, io, s, 0, true);
    loop4hc_save_anchor(io.T, s);

    const bool tap_pass0 = ctx_.loop4hc_dflash_tap_pass0;

    // Core Pass 0: core_start .. core_end - 1.
    for (int32_t l = cfg.core_start; l < cfg.core_end; ++l) {
        layer(l, io, s, 0, /*capture_dflash_core=*/tap_pass0);
        const int32_t ms = l4.mixer_slot_for_layer(l);
        if (ms >= 0) loop4hc_save_tap(ms, 0, io.T, s);
    }

    // Core Extra Passes: p = 1 .. T_passes - 1.
    for (int32_t p = 1; p < T_passes; ++p) {
        loop4hc_apply_entry(p, io.T, s);
        const bool is_final = (p == T_passes - 1);
        for (int32_t l = cfg.core_start; l < cfg.core_end; ++l) {
            layer(l, io, s, p, /*capture_dflash_core=*/!tap_pass0 && is_final);
            const int32_t ms = l4.mixer_slot_for_layer(l);
            if (ms >= 0) {
                loop4hc_apply_mixer(ms, p, io.T, s);
                if (!is_final) loop4hc_save_tap(ms, p, io.T, s);
            }
        }
    }

    loop4hc_apply_cd(io.T, s);

    // Coda: core_end .. 39 (once, pass 0).
    for (int32_t l = cfg.core_end; l < dims::kLayers; ++l) layer(l, io, s, 0, true);
}

void run_all_layers_tp2(Forward& fwd0, Forward& fwd1, const StepIo& io0, const StepIo& io1,
                        cudaStream_t s0, cudaStream_t s1, int dev0, int dev1) {
    const auto& ctx0 = fwd0.context();

    auto run_layer_lockstep = [&](int32_t l, int32_t pass, bool capture_dflash_core) {
        CUDA_CHECK(cudaSetDevice(dev0));
        fwd0.layer_attn(l, io0, s0, pass, capture_dflash_core);
        CUDA_CHECK(cudaSetDevice(dev1));
        fwd1.layer_attn(l, io1, s1, pass, capture_dflash_core);
        CUDA_CHECK(cudaSetDevice(dev0));
        fwd0.layer_moe(l, io0, s0);
        CUDA_CHECK(cudaSetDevice(dev1));
        fwd1.layer_moe(l, io1, s1);
    };

    const int32_t T_passes = io0.loop_passes > 0 ? io0.loop_passes : ctx0.loop4hc_passes;
    if (!ctx0.loop4hc || !ctx0.loop4hc->loaded() || T_passes <= 1) {
        for (int32_t l = 0; l < dims::kLayers; ++l) run_layer_lockstep(l, 0, true);
        return;
    }

    const Loop4HCWeights& l4 = *ctx0.loop4hc;
    const Loop4HCConfig& cfg = l4.config();

    if (io0.pass == Pass::Prefill && ctx0.loop4hc_prompt_split) {
        for (int32_t l = 0; l < dims::kLayers; ++l) run_layer_lockstep(l, 0, true);
        const int32_t pos0 = io0.last_position - io0.T + 1;
        CUDA_CHECK(cudaSetDevice(dev0));
        ctx0.state->fork_core_pass0_to_extra_passes(io0.slot, pos0, io0.T,
                                                    io0.page_table.tables != nullptr, s0);
        CUDA_CHECK(cudaSetDevice(dev1));
        fwd1.context().state->fork_core_pass0_to_extra_passes(io1.slot, pos0, io1.T,
                                                               io1.page_table.tables != nullptr,
                                                               s1);
        return;
    }

    // Prelude.
    for (int32_t l = 0; l < cfg.core_start; ++l) run_layer_lockstep(l, 0, true);
    CUDA_CHECK(cudaSetDevice(dev0));
    fwd0.loop4hc_save_anchor(io0.T, s0);
    CUDA_CHECK(cudaSetDevice(dev1));
    fwd1.loop4hc_save_anchor(io1.T, s1);

    const bool tap_pass0 = ctx0.loop4hc_dflash_tap_pass0;

    // Core Pass 0.
    for (int32_t l = cfg.core_start; l < cfg.core_end; ++l) {
        run_layer_lockstep(l, 0, /*capture_dflash_core=*/tap_pass0);
        const int32_t ms = l4.mixer_slot_for_layer(l);
        if (ms >= 0) {
            CUDA_CHECK(cudaSetDevice(dev0));
            fwd0.loop4hc_save_tap(ms, 0, io0.T, s0);
            CUDA_CHECK(cudaSetDevice(dev1));
            fwd1.loop4hc_save_tap(ms, 0, io1.T, s1);
        }
    }

    // Core Extra Passes.
    for (int32_t p = 1; p < T_passes; ++p) {
        CUDA_CHECK(cudaSetDevice(dev0));
        fwd0.loop4hc_apply_entry(p, io0.T, s0);
        CUDA_CHECK(cudaSetDevice(dev1));
        fwd1.loop4hc_apply_entry(p, io1.T, s1);

        const bool is_final = (p == T_passes - 1);
        for (int32_t l = cfg.core_start; l < cfg.core_end; ++l) {
            run_layer_lockstep(l, p, /*capture_dflash_core=*/!tap_pass0 && is_final);
            const int32_t ms = l4.mixer_slot_for_layer(l);
            if (ms >= 0) {
                CUDA_CHECK(cudaSetDevice(dev0));
                fwd0.loop4hc_apply_mixer(ms, p, io0.T, s0);
                if (!is_final) fwd0.loop4hc_save_tap(ms, p, io0.T, s0);
                CUDA_CHECK(cudaSetDevice(dev1));
                fwd1.loop4hc_apply_mixer(ms, p, io1.T, s1);
                if (!is_final) fwd1.loop4hc_save_tap(ms, p, io1.T, s1);
            }
        }
    }

    if (ctx0.loop4hc_cd_omega != 0.0f) {
        CUDA_CHECK(cudaSetDevice(dev0));
        fwd0.loop4hc_apply_cd(io0.T, s0);
        CUDA_CHECK(cudaSetDevice(dev1));
        fwd1.loop4hc_apply_cd(io1.T, s1);
    }

    // Coda.
    for (int32_t l = cfg.core_end; l < dims::kLayers; ++l) run_layer_lockstep(l, 0, true);
}

void Forward::mtp_layer_kv_prep(const float* x_src, const StepIo& io, cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const MtpWeights& m     = ctx_.weights->mtp();
    const QsaLayerState& st = ctx_.state->qsa(ctx_.state->mtp_cache_index());
    if (!m.experts.loaded()) throw std::logic_error("MTP experts are not loaded");
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_layer: x_src may not alias ws.X_mtp");
    const int32_t T        = io.T;
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, aux);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, aux);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), aux);
    }
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.pre_fc_norm_hidden.data, ws.hid_n, s);
    dense(ws.hid_n, T * dims::kStreams, m.fc_hidden, k::linear_store_bf16(ws.h), s);
    if (aux) {
        join_aux(s);
    } else {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, s);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, s);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), s);
    }
    k::mtp_merge_streams(ws.h, ws.e, T, ws.X_mtp, s);
    gr_read(m.attn_gr, ws.X_mtp, T, s);
    const QsaWeights& w    = m.attn;
    k::PageTableView pt    = io.page_table;
    __nv_bfloat16* ring    = st.ring;
    if (io.pass == Pass::BatchedDecode) {
        pt.slot_ids    = io.slot_ids;
        pt.single_slot = nullptr;
    } else if (io.single_slot != nullptr) {
        pt.single_slot = io.single_slot;
        pt.slot_ids    = nullptr;
    } else {
        ring = ctx_.state->qsa_ring(ctx_.state->mtp_cache_index(), io.slot);
    }
    k::QsaRopeView rope = io.rope;
    if (rope.mrope_positions != nullptr && rope.mrope_ring == nullptr) {
        rope.mrope_ring = (io.single_slot == nullptr && io.pass != Pass::BatchedDecode)
                              ? ctx_.state->mrope_ring(io.slot)
                              : ctx_.state->mrope_ring_base();
    }
    auto run_idx_prep = [&](cudaStream_t st_s) {
        if (io.pass == Pass::BatchedDecode) {
            k::indexer_prepare_batched(ws.idx, io.positions, T, w.idx_q_norm.data,
                                       w.idx_k_norm.data, ring, st.block_keys, ws.q_idx, pt, st_s,
                                       rope);
        } else {
            k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, ring,
                               st.block_keys, ws.q_idx, st_s, pt, rope);
        }
    };
    const cudaStream_t aux2 = fork_aux(io, s);
    if (aux2) {
        dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), aux2);
        run_idx_prep(aux2);
    }
    dense(ws.mix, T, w.qkv, k::linear_store_bf16(ws.qkv), s);
    if (!aux2) dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q,
                                  ws.k, s, pt, rope);
    if (aux2) {
        join_aux(s);
    } else {
        run_idx_prep(s);
    }
}

void Forward::mtp_layer_finish_single(float* x_inout, const StepIo& io, cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const MtpWeights& m     = ctx_.weights->mtp();
    const QsaLayerState& st = ctx_.state->qsa(ctx_.state->mtp_cache_index());
    const QsaWeights& w     = m.attn;
    const int32_t max_blocks = ctx_.state->max_blocks();
    k::PageTableView pt     = io.page_table;
    if (io.single_slot != nullptr) {
        pt.single_slot = io.single_slot;
        pt.slot_ids    = nullptr;
    }
    k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, 1, max_blocks, ws.score_ws,
                          ws.score_ws_bytes, ws.selected, ws.counts, s, pt);
    k::qsa_attention(st.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, 1, ws.attn_ws,
                     ws.attn_ws_bytes, ws.attn, s, pt);
    const int32_t mtp_tp = ctx_.mtp_rank0_only ? 1 : ctx_.tp_size;
    if (mtp_tp == 2) {
        float* partial = ctx_.comm->partial_f32(ctx_.tp_rank, /*slot=*/0);
        dense(ws.attn, 1, w.o, k::linear_store_f32(partial), s);
        ctx_.comm->allreduce_gr_write_f32(ctx_.tp_rank, /*slot=*/0, 1, ws.inj, x_inout, s);
    } else {
        dense(ws.attn, 1, w.o, k::linear_gr_write(x_inout, ws.inj), s);
    }
    gr_read(m.mlp_gr, x_inout, 1, s);
    moe(m.moe, -1, x_inout, io, s);
}

void Forward::mtp_layer(const float* x_src, const StepIo& io, cudaStream_t s) {
    Workspace& ws       = *ctx_.ws;
    const MtpWeights& m = ctx_.weights->mtp();
    if (!m.experts.loaded()) throw std::logic_error("MTP experts are not loaded");
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_layer: x_src may not alias ws.X_mtp");
    const int32_t T        = io.T;
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, aux);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, aux);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), aux);
    }
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.pre_fc_norm_hidden.data, ws.hid_n, s);
    dense(ws.hid_n, T * dims::kStreams, m.fc_hidden, k::linear_store_bf16(ws.h), s);
    if (aux) {
        join_aux(s);
    } else {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, s);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, s);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), s);
    }
    k::mtp_merge_streams(ws.h, ws.e, T, ws.X_mtp, s);
    gr_read(m.attn_gr, ws.X_mtp, T, s);
    qsa(m.attn, ctx_.state->mtp_cache_index(), -1, ws.X_mtp, io, s);
    gr_read(m.mlp_gr, ws.X_mtp, T, s);
    moe(m.moe, -1, ws.X_mtp, io, s);
}

void Forward::mtp_layer_prefill(const float* x_src, const StepIo& io, cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const MtpWeights& m     = ctx_.weights->mtp();
    const QsaLayerState& st = ctx_.state->qsa(ctx_.state->mtp_cache_index());
    if (!m.experts.loaded()) throw std::logic_error("MTP experts are not loaded");
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_layer: x_src may not alias ws.X_mtp");
    const int32_t T = io.T;
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.pre_fc_norm_hidden.data, ws.hid_n, s);
    dense(ws.hid_n, T * dims::kStreams, m.fc_hidden, k::linear_store_bf16(ws.h), s);
    k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, s);
    k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, s);
    dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), s);
    k::mtp_merge_streams(ws.h, ws.e, T, ws.X_mtp, s);
    gr_read(m.attn_gr, ws.X_mtp, T, s);
    // Prefill only needs MTP's KV cache and indexer state; attention/O/MLP/MoE outputs are unused.
    const QsaWeights& w = m.attn;
    dense(ws.mix, T, w.qkv, k::linear_store_bf16(ws.qkv), s);
    dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::QsaRopeView rope = io.rope;
    if (rope.mrope_positions != nullptr && rope.mrope_ring == nullptr) {
        rope.mrope_ring = (io.single_slot == nullptr && io.pass != Pass::BatchedDecode)
                              ? ctx_.state->mrope_ring(io.slot)
                              : ctx_.state->mrope_ring_base();
    }
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q,
                                  ws.k, s, io.page_table, rope);
    k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data,
                       ctx_.state->qsa_ring(ctx_.state->mtp_cache_index(), io.slot), st.block_keys, ws.q_idx, s,
                       io.page_table, rope);
}

void Forward::fold_qsa_tree(const int32_t* base_pos, const int8_t* winning_path,
                            const int32_t* commit, const kernels::PageTableView& pt,
                            const kernels::QsaRopeView& rope, cudaStream_t s,
                            bool loop4hc_active) {
    Workspace& ws  = *ctx_.ws;
    ModelState& st = *ctx_.state;
    const int32_t passes = loop4hc_active ? st.loop4hc_passes() : 1;
    const int32_t cs     = ctx_.loop4hc ? ctx_.loop4hc->config().core_start : 0;
    const int32_t ce     = ctx_.loop4hc ? ctx_.loop4hc->config().core_end : 0;
    for (int32_t l = 0; l < dims::kLayers; ++l) {
        if (!dims::is_qsa_layer(l)) continue;
        const QsaWeights& w = ctx_.weights->layer(l).attn;
        const int32_t max_p = (passes > 1 && l >= cs && l < ce) ? passes : 1;
        for (int32_t p = 0; p < max_p; ++p) {
            const int32_t cache     = st.virtual_qsa_cache(l, p);
            const QsaLayerState& qs = st.qsa(cache);
            k::qsa_kv_compact_tree(qs.kv, base_pos, winning_path, commit, s, pt);
            const __nv_bfloat16* raw =
                ws.qsa_idx_raw + static_cast<std::size_t>(cache) * dims::kMaxStepTokens *
                                     dims::kIndexerHeadDim;
            k::indexer_fold_tree(raw, base_pos, winning_path, commit, w.idx_k_norm.data, qs.ring,
                                 qs.block_keys, s, pt, rope);
        }
    }
}

void Forward::dflash_context_materialize(int32_t T, const int32_t* pos0_dev,
                                         const int32_t* valid_count_dev, int32_t pos0_host,
                                         cudaStream_t s, int32_t slot,
                                         const int32_t* single_slot) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_context_materialize: DFlash2 is not loaded");
    }
    Workspace& ws            = *ctx_.ws;
    ModelState& st           = *ctx_.state;
    const DFlashWeights& df  = *ctx_.dflash;
    const DFlashConfig& cfg  = df.config();
    const int32_t tp         = ctx_.tp_size;
    const int32_t T_mat      = std::min(T, ws.dflash_max_ctx_rows);
    const int32_t pos_start  = pos0_host + (T - T_mat);
    if (T_mat <= 0) return;

    dense(ws.dflash_feat, T_mat, df.fc(), k::linear_store_bf16(ws.dflash_ctx), s);
    k::dflash_rmsnorm_bf16(ws.dflash_ctx, df.hidden_norm(), T_mat, cfg.rms_norm_eps, ws.dflash_ctx,
                           s);
    const int32_t base_slot        = single_slot ? 0 : slot;
    const std::size_t slot_stride  = single_slot ? st.dflash_slot_stride_elems() : 0;
    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_ctx, T_mat, L.kv_proj, k::linear_store_bf16(ws.dflash_ctx_kv), s);
        k::dflash_context_kv_write(ws.dflash_ctx_kv, L.k_norm, pos0_dev, valid_count_dev, T_mat,
                                   pos_start, k::kDflashRingCapacity, cfg.rms_norm_eps,
                                   st.dflash_k_ring(l, base_slot), st.dflash_v_ring(l, base_slot),
                                   s, single_slot, slot_stride, tp);
    }
}

void Forward::dflash_context_materialize_batched(int32_t B, const int32_t* positions_dev,
                                                 const int32_t* slot_ids_dev, cudaStream_t s) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_context_materialize_batched: DFlash2 is not loaded");
    }
    if (B <= 0) return;
    Workspace& ws           = *ctx_.ws;
    ModelState& st          = *ctx_.state;
    const DFlashWeights& df = *ctx_.dflash;
    const DFlashConfig& cfg = df.config();
    const int32_t tp        = ctx_.tp_size;

    dense(ws.dflash_feat, B, df.fc(), k::linear_store_bf16(ws.dflash_ctx), s);
    k::dflash_rmsnorm_bf16(ws.dflash_ctx, df.hidden_norm(), B, cfg.rms_norm_eps, ws.dflash_ctx, s);
    const std::size_t slot_stride = st.dflash_slot_stride_elems();
    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_ctx, B, L.kv_proj, k::linear_store_bf16(ws.dflash_ctx_kv), s);
        k::dflash_context_kv_write_batched(ws.dflash_ctx_kv, L.k_norm, positions_dev, slot_ids_dev,
                                           B, k::kDflashRingCapacity, slot_stride, cfg.rms_norm_eps,
                                           st.dflash_k_ring(l, 0), st.dflash_v_ring(l, 0), s, tp);
    }
}

void Forward::dflash_draft_block(const int32_t* anchor_dev, const int32_t* pos0_dev,
                                 const int32_t* add_count_dev, const uint32_t* seq_dev,
                                 const k::SamplingConfig* sampling_cfg, int32_t* drafts_out,
                                 k::DraftDistribution* dists_out, bool use_draft_head,
                                 cudaStream_t s, const int32_t* single_slot,
                                 int32_t hop_offset) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_draft_block: DFlash2 is not loaded");
    }
    Workspace& ws           = *ctx_.ws;
    ModelState& st          = *ctx_.state;
    const DFlashWeights& df = *ctx_.dflash;
    const DFlashConfig& cfg = df.config();
    const int32_t tp        = ctx_.tp_size;
    constexpr int32_t B     = k::kDflashBlockSize;
    constexpr int32_t S     = k::kDflashDraftSlots;

    // Hop 0 computes ws.dflash_frontier = pos0 + add_count; chained hops (hop_offset > 0) keep
    // ws.dflash_frontier pointing at the materialized target context boundary.
    k::dflash_embed_block(ctx_.weights->embedding().device, anchor_dev, cfg.mask_token_id,
                          df.layer(0).input_layernorm, B, cfg.rms_norm_eps, ws.dflash_x,
                          ws.dflash_n, pos0_dev, add_count_dev,
                          hop_offset == 0 ? ws.dflash_frontier : nullptr, s);

    const std::size_t slot_stride = single_slot ? st.dflash_slot_stride_elems() : 0;
    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_n, B, L.attention_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.attention_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        dense(ws.dflash_conv_in, B, L.qkv_proj, k::linear_store_bf16(ws.dflash_qkv), s);
        k::dflash_qk_norm_rope(ws.dflash_qkv, L.q_norm, L.k_norm, ws.dflash_frontier, B,
                               cfg.rms_norm_eps, ws.dflash_q, ws.dflash_k, ws.dflash_v, s, tp,
                               hop_offset);
        k::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v, st.dflash_k_ring(l, 0),
                                st.dflash_v_ring(l, 0), ws.dflash_frontier, B, cfg.sliding_window,
                                k::kDflashRingCapacity, cfg.is_causal, ws.dflash_attn_out,
                                ws.dflash_attn_ws, s, single_slot, slot_stride, tp, hop_offset);
        if (tp == 2) {
            __nv_bfloat16* partial = ctx_.comm->partial_bf16(ctx_.tp_rank, /*slot=*/0);
            dense(ws.dflash_attn_out, B, L.o_proj, k::linear_store_bf16(partial), s);
            ctx_.comm->allreduce_sum_bf16(ctx_.tp_rank, /*slot=*/0, B, ws.dflash_sub_out, s);
        } else {
            dense(ws.dflash_attn_out, B, L.o_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        }
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.attention_conv.base_kernel, ws.dflash_x,
                                          L.post_attention_layernorm, B, 0, cfg.rms_norm_eps,
                                          ws.dflash_n, s);

        dense(ws.dflash_n, B, L.mlp_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.mlp_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        dense(ws.dflash_conv_in, B, L.gate_up_proj, k::linear_swiglu(ws.dflash_mlp_h), s);
        if (tp == 2) {
            __nv_bfloat16* partial = ctx_.comm->partial_bf16(ctx_.tp_rank, /*slot=*/1);
            dense(ws.dflash_mlp_h, B, L.down_proj, k::linear_store_bf16(partial), s);
            ctx_.comm->allreduce_sum_bf16(ctx_.tp_rank, /*slot=*/1, B, ws.dflash_sub_out, s);
        } else {
            dense(ws.dflash_mlp_h, B, L.down_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        }
        const bool last_layer          = (l + 1 == k::kDflashLayers);
        const __nv_bfloat16* next_norm = last_layer ? df.norm() : df.layer(l + 1).input_layernorm;
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.mlp_conv.base_kernel, ws.dflash_x, next_norm, B,
                                          last_layer ? 1 : 0, cfg.rms_norm_eps, ws.dflash_n, s);
    }

    // ws.dflash_n[0..6] now holds the 7 final normalized mask hidden states.
    const bool use_short = use_draft_head && ctx_.weights->draft_head().loaded();
    const int32_t vocab  = use_short ? ctx_.weights->draft_head().n : ctx_.weights->lm_head().n;
    const int32_t* idmap = use_short ? ctx_.weights->draft_vocab() : nullptr;

    if (tp == 2 && ctx_.tp_rank == 1) {
        if (use_short) {
            draft_head(ws.dflash_n, S, ws.logits_shard, s);
        } else {
            lm_head(ws.dflash_n, S, ws.logits_shard, s);
        }
        k::dflash_topk16_push(ws.logits_shard, S, vocab, idmap,
                              use_short ? 0 : (dims::kVocab / 2), ws.dflash_topk_ws,
                              ctx_.comm->logit_topk_recv(0), k::P2pComm::kLogitTopK,
                              ctx_.comm->logit_topk_flag(0), ctx_.comm->logit_topk_seq(1), s);
        return;
    }

    StepIo fake_io;
    fake_io.pass           = Pass::Decode;
    fake_io.T              = S;
    const cudaStream_t aux = fork_aux(fake_io, s);
    auto launch_supp       = [&](cudaStream_t st_s) {
        const Fp8Weight* peer = ctx_.peer_lm_head;
        const int32_t split   = ctx_.weights->lm_head().n;
        if (ctx_.dense_bf16 && ctx_.weights->lm_head().bf16) {
            k::dflash_score_supplement_bf16(ws.dflash_n, S, ctx_.weights->lm_head().bf16,
                                            ws.dflash_supp_ids, ws.dflash_supp_count,
                                            ws.dflash_supp_logits, st_s,
                                            peer ? peer->bf16 : nullptr, split);
        } else {
            k::dflash_score_supplement_fp8(ws.dflash_n, S, ctx_.weights->lm_head().codes,
                                           ctx_.weights->lm_head().scales, ws.dflash_supp_ids,
                                           ws.dflash_supp_count, ws.dflash_supp_logits, st_s,
                                           peer ? peer->codes : nullptr,
                                           peer ? peer->scales : nullptr, split);
        }
    };
    if (aux) {
        dense(ws.dflash_n, S, df.selector().hidden_projection, k::linear_store_f32(ws.dflash_g),
              aux);
        if (use_short) launch_supp(aux);
    }

    float* logit_buf = (tp == 2) ? ws.logits_shard : ws.logits;
    if (use_short) {
        draft_head(ws.dflash_n, S, logit_buf, s);
    } else {
        lm_head(ws.dflash_n, S, logit_buf, s);
    }

    if (tp == 2) {
        // Overlap rank 0's local stage-1 top-16 scan with rank 1's stage-1 + P2P push.
        k::dflash_topk16_stage1(logit_buf, S, vocab, ws.dflash_topk_ws, s);
        if (!aux) {
            dense(ws.dflash_n, S, df.selector().hidden_projection,
                  k::linear_store_f32(ws.dflash_g), s);
            if (use_short) launch_supp(s);
        } else {
            join_aux(s);
        }
        ctx_.comm->wait_logit_topk_rank0(s);
        k::dflash_topk16_stage2(ws.dflash_topk_ws, S, idmap, ws.dflash_topk_vals,
                                ws.dflash_topk_ids, s,
                                use_short ? ws.dflash_supp_logits : nullptr,
                                use_short ? ws.dflash_supp_ids : nullptr,
                                use_short ? ws.dflash_supp_count : nullptr,
                                ctx_.comm->logit_topk_recv(0), k::P2pComm::kLogitTopK);
    } else {
        if (!aux) {
            dense(ws.dflash_n, S, df.selector().hidden_projection,
                  k::linear_store_f32(ws.dflash_g), s);
            if (use_short) launch_supp(s);
        } else {
            join_aux(s);
        }
        k::dflash_topk16(logit_buf, S, vocab, idmap, ws.dflash_topk_ws, ws.dflash_topk_vals,
                         ws.dflash_topk_ids, s, use_short ? ws.dflash_supp_logits : nullptr,
                         use_short ? ws.dflash_supp_ids : nullptr,
                         use_short ? ws.dflash_supp_count : nullptr);
    }
    k::dflash_select_candidates(ws.dflash_topk_vals, ws.dflash_topk_ids, ws.dflash_g,
                                df.selector().predecessor_codebook,
                                df.selector().successor_codebook, anchor_dev, ws.dflash_frontier,
                                seq_dev, sampling_cfg, S, drafts_out, dists_out, s, hop_offset);
}

}  // namespace qwengine::model
