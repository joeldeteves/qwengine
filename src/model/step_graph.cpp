#include "model/step_graph.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

struct DevLayout {
    std::size_t in, out, scratch, dists, config, counts, x_ar, total;
};

DevLayout dev_layout(bool rank0) {
    DevLayout l{};
    std::size_t off = 0;
    l.in      = off; off = align_up(off + sizeof(StepInDev));
    l.out     = off; off = align_up(off + sizeof(StepOutDev));
    l.scratch = off; off = align_up(off + sizeof(StepScratch));
    if (rank0) {
        l.dists  = off; off = align_up(off + sizeof(StepDraftDists));
        l.config = off; off = align_up(off + sizeof(k::SamplingConfig));
        l.counts = off; off = align_up(off + sizeof(int32_t) * dims::kVocab);
    }
    l.x_ar  = off; off = align_up(off + sizeof(float) * dims::kStreamHidden);
    l.total = off;
    return l;
}

constexpr int32_t kDraftPositionOffset = 2;

}  // namespace

StepRunner::StepRunner(ModelRuntime& rt, bool use_graphs, bool mtp, bool logit_diagnostics,
                       bool dflash)
    : rt_(rt),
      use_graphs_(use_graphs),
      mtp_(mtp),
      dflash_(dflash),
      logit_diagnostics_(logit_diagnostics) {
    if (mtp_ && dflash_) {
        throw std::invalid_argument("StepRunner: MTP and DFlash2 are mutually exclusive");
    }
    if (mtp_ && !rt_.options().mtp) {
        throw std::invalid_argument("StepRunner: MTP requires runtime MTP");
    }
    if (dflash_ && !rt_.has_dflash()) {
        throw std::invalid_argument("StepRunner: DFlash2 requires runtime DFlash2");
    }

    for (int r = 0; r < rt_.tp_size(); ++r) {
        const std::size_t idx = std::size_t(r);
        CUDA_CHECK(cudaSetDevice(rt_.device(r)));
        const DevLayout l = dev_layout(r == 0);
        dev_[idx]         = DeviceBuffer(l.total);
        dev_[idx].fill(0);
        auto* b       = static_cast<unsigned char*>(dev_[idx].p);
        in_dev_[idx]  = reinterpret_cast<StepInDev*>(b + l.in);
        out_dev_[idx] = reinterpret_cast<StepOutDev*>(b + l.out);
        scratch_[idx] = reinterpret_cast<StepScratch*>(b + l.scratch);
        x_ar_[idx]    = reinterpret_cast<float*>(b + l.x_ar);
        if (r == 0) {
            dists_        = reinterpret_cast<StepDraftDists*>(b + l.dists);
            config_dev_   = reinterpret_cast<k::SamplingConfig*>(b + l.config);
            token_counts_ = reinterpret_cast<int32_t*>(b + l.counts);
        }
    }
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));

    host_       = MappedHostBuffer(align_up(sizeof(StepInDev)) + sizeof(StepOutDev));
    in_host_    = static_cast<StepInDev*>(host_.data());
    out_host_   = reinterpret_cast<StepOutDev*>(static_cast<unsigned char*>(host_.data()) +
                                                align_up(sizeof(StepInDev)));
    in_mapped_  = static_cast<const StepInDev*>(host_.device_ptr());
    out_mapped_ = reinterpret_cast<StepOutDev*>(static_cast<unsigned char*>(host_.device_ptr()) +
                                                align_up(sizeof(StepInDev)));
    set_sampling(k::SamplingConfig{});
}

void StepRunner::set_sampling(const k::SamplingConfig& config) {
    const bool next_raw_greedy =
        !(config.temperature > 0.0f) && config.presence_penalty == 0.0f &&
        config.frequency_penalty == 0.0f;
    if (next_raw_greedy != raw_greedy_) {
        raw_greedy_ = next_raw_greedy;
        reset_graphs();
    }
    k::SamplingConfig c = config;
    c.token_counts      = token_counts_;
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));
    cudaStream_t s = rt_.stream(0);
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaMemsetAsync(token_counts_, 0, sizeof(int32_t) * dims::kVocab, s));
    CUDA_CHECK(cudaMemcpyAsync(config_dev_, &c, sizeof(c), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
}

void StepRunner::reset_graphs() {
    for (int r = 0; r < 2; ++r) {
        for (auto& g : graphs_[std::size_t(r)]) g.reset();
    }
}

void StepRunner::enqueue_mtp_rank0(int32_t T, const float* x_src, cudaStream_t s,
                                   bool transition_done) {
    Forward& fwd        = rt_.forward(0);
    Workspace& ws       = rt_.ws(0);
    const MtpWeights& m = rt_.weights(0).mtp();
    const int32_t tp    = rt_.tp_size();
    if (!transition_done) step_mtp_transition(in_dev_[0], out_dev_[0], T, scratch_[0], s);
    StepIo bio;
    bio.T         = T;
    bio.tokens    = scratch_[0]->alignment_ids;
    bio.positions = in_dev_[0]->positions;
    bio.pass      = T == 1 ? Pass::Decode : Pass::Verify;
    if (T == 1) {
        fwd.mtp_layer(x_src, bio, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, 1, ws.mix, s);
        draft_and_advance(&scratch_[0]->bridge_pos, 0, &dists_->next[0], ws.X_mtp, x_ar_[0], s);
    } else {
        fwd.mtp_layer_kv_prep(x_src, bio, s);
        step_select_mtp_qsa(ws.q, ws.qkv, ws.q_idx, ws.inj, ws.X_mtp, out_dev_[0], x_ar_[0], s, tp);
        StepIo mio1;
        mio1.T         = 1;
        mio1.positions = &scratch_[0]->bridge_pos;
        mio1.pass      = Pass::Decode;
        fwd.mtp_layer_finish_single(x_ar_[0], mio1, s);
        fwd.final_mixer(m.mixer, x_ar_[0], 1, ws.mix, s);
        draft_and_advance(&scratch_[0]->bridge_pos, 0, &dists_->next[0], nullptr, nullptr, s);
    }
    for (int32_t i = 0; i + 1 < kMtpDrafts; ++i) {
        if (tp == 2) {
            rt_.comm()->send_bytes_from_rank0(0, &scratch_[0]->ar_token[i],
                                              &scratch_[1]->ar_token[i], sizeof(int32_t), s);
        }
        StepIo aio;
        aio.T         = 1;
        aio.tokens    = &scratch_[0]->ar_token[i];
        aio.positions = &scratch_[0]->ar_positions[i];
        aio.pass      = Pass::Decode;
        fwd.mtp_layer(x_ar_[0], aio, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, 1, ws.mix, s);
        const bool need_hidden = (i + 2 < kMtpDrafts);
        draft_and_advance(&scratch_[0]->ar_positions[i], i + 1, &dists_->next[i + 1],
                          need_hidden ? ws.X_mtp : nullptr, need_hidden ? x_ar_[0] : nullptr, s);
    }
}

void StepRunner::enqueue_mtp_rank1(int32_t T, const float* x_src, cudaStream_t s) {
    Forward& fwd  = rt_.forward(1);
    Workspace& ws = rt_.ws(1);
    step_mtp_transition(in_dev_[1], out_dev_[1], T, scratch_[1], s);
    StepIo bio;
    bio.T         = T;
    bio.tokens    = scratch_[1]->alignment_ids;
    bio.positions = in_dev_[1]->positions;
    bio.pass      = T == 1 ? Pass::Decode : Pass::Verify;
    if (T == 1) {
        fwd.mtp_layer(x_src, bio, s);
        CUDA_CHECK(cudaMemcpyAsync(x_ar_[1], ws.X_mtp, sizeof(float) * dims::kStreamHidden,
                                   cudaMemcpyDeviceToDevice, s));
    } else {
        fwd.mtp_layer_kv_prep(x_src, bio, s);
        step_select_mtp_qsa(ws.q, ws.qkv, ws.q_idx, ws.inj, ws.X_mtp, out_dev_[1], x_ar_[1], s, 2);
        StepIo mio1;
        mio1.T         = 1;
        mio1.positions = &scratch_[1]->bridge_pos;
        mio1.pass      = Pass::Decode;
        fwd.mtp_layer_finish_single(x_ar_[1], mio1, s);
    }
    for (int32_t i = 0; i + 1 < kMtpDrafts; ++i) {
        rt_.comm()->send_bytes_from_rank0(1, nullptr, nullptr, sizeof(int32_t), s);
        StepIo aio;
        aio.T         = 1;
        aio.tokens    = &scratch_[1]->ar_token[i];
        aio.positions = &scratch_[1]->ar_positions[i];
        aio.pass      = Pass::Decode;
        fwd.mtp_layer(x_ar_[1], aio, s);
        const bool need_hidden = (i + 2 < kMtpDrafts);
        if (need_hidden) {
            CUDA_CHECK(cudaMemcpyAsync(x_ar_[1], ws.X_mtp, sizeof(float) * dims::kStreamHidden,
                                       cudaMemcpyDeviceToDevice, s));
        }
    }
}

void StepRunner::draft_tokens(int32_t rows, const int32_t* positions, int32_t overlay_len,
                              k::DraftDistribution* dist, cudaStream_t s) {
    Forward& fwd          = rt_.forward(0);
    Workspace& ws         = rt_.ws(0);
    const ModelWeights& w = rt_.weights(0);
    const bool head       = w.draft_head().codes != nullptr;
    const int32_t n       = head ? w.draft_head().n : dims::kVocab;
    if (head) {
        fwd.draft_head(ws.mix, rows, ws.logits, s);
    } else {
        fwd.lm_head(ws.mix, rows, ws.logits, s);
    }
    k::sample_drafts(ws.logits, rows, n, n, head ? w.draft_vocab() : nullptr, config_dev_, positions,
                     kDraftPositionOffset, &in_dev_[0]->seq, out_dev_[0]->mtp_drafts, overlay_len,
                     scratch_[0]->mtp_token, dist, ws.sample_ws, ws.sample_ws_bytes, s);
}

void StepRunner::draft_and_advance(const int32_t* position, int32_t slot,
                                   k::DraftDistribution* dist, const float* src_hidden,
                                   float* dst_hidden, cudaStream_t s) {
    if (!raw_greedy_) {
        draft_tokens(1, position, slot, dist, s);
        step_ar_advance(src_hidden, dst_hidden, out_dev_[0], scratch_[0], slot, s);
        return;
    }
    Forward& fwd          = rt_.forward(0);
    Workspace& ws         = rt_.ws(0);
    const ModelWeights& w = rt_.weights(0);
    const bool head       = w.draft_head().codes != nullptr;
    const int32_t n       = head ? w.draft_head().n : dims::kVocab;
    if (head) {
        fwd.draft_head(ws.mix, 1, ws.logits, s);
    } else {
        fwd.lm_head(ws.mix, 1, ws.logits, s);
    }
    step_greedy_draft_advance(ws.logits, n, head ? w.draft_vocab() : nullptr, src_hidden,
                              dst_hidden, out_dev_[0], scratch_[0], dist, slot, s);
}

void StepRunner::enqueue_step_rank0(int32_t T, cudaStream_t s, bool draft) {
    Forward& fwd   = rt_.forward(0);
    Workspace& ws  = rt_.ws(0);
    ModelState& st = rt_.state(0);
    const bool tp2 = rt_.tp_size() == 2;
    step_copy(in_dev_[0], in_mapped_, sizeof(StepInDev), s);
    StepIo io;
    io.T         = T;
    io.tokens    = in_dev_[0]->tokens;
    io.positions = in_dev_[0]->positions;
    io.pass      = T == 1 ? Pass::Decode : Pass::Verify;
    fwd.embed(io, s);
    for (int32_t l = 0; l < dims::kLayers; ++l) fwd.layer(l, io, s);
    fwd.final_mixer(rt_.weights(0).mixer(), ws.X, T, ws.mix, s);
    if (tp2) {
        const int32_t half = dims::kVocab / 2;
        float* lo_out      = (T == 1) ? ws.logits : ws.logits_shard;
        fwd.lm_head(ws.mix, T, lo_out, s);
        rt_.comm()->gather_logits_hi_f32(0, T, half, half, dims::kVocab,
                                         T == 1 ? nullptr : ws.logits_shard, ws.logits, s);
    } else {
        fwd.lm_head(ws.mix, T, ws.logits, s);
    }
    if (logit_diagnostics_) step_logit_gaps(ws.logits, T, out_dev_[0], s);
    bool transition_done = false;
    if (T == 1) {
        if (raw_greedy_) {
            step_greedy_decode_1(ws.logits, dims::kVocab, in_dev_[0], out_dev_[0], scratch_[0],
                                 config_dev_, draft && mtp_, s);
            transition_done = draft && mtp_;
        } else {
            k::sample(ws.logits, 1, dims::kVocab, config_dev_, in_dev_[0]->positions,
                      k::kSamplePurposeDecode, out_dev_[0]->licensed, ws.sample_ws,
                      ws.sample_ws_bytes, s);
            step_finish_single(in_dev_[0], out_dev_[0], s);
        }
    } else {
        if (raw_greedy_) {
            step_greedy_verify_accept(ws.logits, T, dims::kVocab, in_dev_[0], out_dev_[0],
                                      scratch_[0], st.gdn_control(), config_dev_, draft && mtp_, s);
            transition_done = draft && mtp_;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(&out_dev_[0]->length, &in_dev_[0]->length, sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, s));
            k::speculative_accept(out_dev_[0]->target, ws.logits, in_dev_[0]->drafts,
                                  &in_dev_[0]->k, T - 1, dims::kVocab, config_dev_,
                                  &out_dev_[0]->length, &out_dev_[0]->anchor, out_dev_[0]->licensed,
                                  &out_dev_[0]->licensed_count, &out_dev_[0]->accepted,
                                  ws.accept_ws, ws.accept_ws_bytes, s, dists_->next,
                                  &in_dev_[0]->draft_kind);
            step_set_gdn_commit(out_dev_[0], st.gdn_control(), s);
        }
    }
    const bool rank1_needs_out = tp2 && (T > 1 || (draft && mtp_));
    if (rank1_needs_out) {
        rt_.comm()->send_bytes_from_rank0(0, out_dev_[0], out_dev_[1], sizeof(StepOutDev), s);
    }
    if (T > 1) {
        constexpr int32_t kBackgroundFoldCtas = 128;
        const bool overlap_fold               = draft || dflash_;
        const cudaStream_t bg                 = overlap_fold ? fwd.fork_background(s) : nullptr;
        k::gdn_fold(st.gdn_pool(), st.gdn_records(), st.gdn_control(), T, bg ? bg : s,
                    bg ? kBackgroundFoldCtas : 0);
        k::ple_fold(st.ple_conv_state(), ws.c_record, &out_dev_[0]->licensed_count, T,
                    bg ? bg : s);
    }
    if (dflash_) {
        fwd.dflash_context_materialize(T, &in_dev_[0]->positions[0], &out_dev_[0]->licensed_count,
                                       0, s);
        if (draft) {
            fwd.dflash_draft_block(&out_dev_[0]->anchor, &in_dev_[0]->positions[0],
                                   &out_dev_[0]->licensed_count, &in_dev_[0]->seq, config_dev_,
                                   out_dev_[0]->mtp_drafts, dists_->next,
                                   rt_.options().dflash_use_draft_head, s);
        }
    } else if (draft && mtp_) {
        enqueue_mtp_rank0(T, ws.X, s, transition_done);
    }
    fwd.join_background(s);
    step_copy(out_mapped_, out_dev_[0], sizeof(StepOutDev), s);
}

void StepRunner::enqueue_step_rank1(int32_t T, cudaStream_t s, bool draft) {
    Forward& fwd   = rt_.forward(1);
    Workspace& ws  = rt_.ws(1);
    ModelState& st = rt_.state(1);
    step_copy(in_dev_[1], in_mapped_, sizeof(StepInDev), s);
    StepIo io;
    io.T         = T;
    io.tokens    = in_dev_[1]->tokens;
    io.positions = in_dev_[1]->positions;
    io.pass      = T == 1 ? Pass::Decode : Pass::Verify;
    fwd.embed(io, s);
    for (int32_t l = 0; l < dims::kLayers; ++l) fwd.layer(l, io, s);
    fwd.final_mixer(rt_.weights(1).mixer(), ws.X, T, ws.mix, s);
    const int32_t half = dims::kVocab / 2;
    fwd.lm_head(ws.mix, T, ws.logits_shard, s);
    rt_.comm()->gather_logits_hi_f32(1, T, half, half, dims::kVocab, ws.logits_shard,
                                     rt_.ws(0).logits, s);
    const bool need_out = (T > 1 || (draft && mtp_));
    if (need_out) {
        rt_.comm()->send_bytes_from_rank0(1, nullptr, nullptr, sizeof(StepOutDev), s);
    }
    if (T > 1) {
        step_set_gdn_commit(out_dev_[1], st.gdn_control(), s);
        constexpr int32_t kBackgroundFoldCtas = 128;
        const bool overlap_fold               = draft && mtp_;
        const cudaStream_t bg                 = overlap_fold ? fwd.fork_background(s) : nullptr;
        k::gdn_fold(st.gdn_pool(), st.gdn_records(), st.gdn_control(), T, bg ? bg : s,
                    bg ? kBackgroundFoldCtas : 0);
        k::ple_fold(st.ple_conv_state(), ws.c_record, &out_dev_[1]->licensed_count, T,
                    bg ? bg : s);
    }
    if (draft && mtp_) {
        enqueue_mtp_rank1(T, ws.X, s);
    }
    fwd.join_background(s);
}

void StepRunner::enqueue_step_tp2_eager(int32_t T, bool draft) {
    cudaStream_t s0 = rt_.stream(0);
    cudaStream_t s1 = rt_.stream(1);
    std::array<StepIo, 2> io{};
    for (int r = 0; r < 2; ++r) {
        CUDA_CHECK(cudaSetDevice(rt_.device(r)));
        cudaStream_t s = rt_.stream(r);
        step_copy(in_dev_[std::size_t(r)], in_mapped_, sizeof(StepInDev), s);
        io[std::size_t(r)].T         = T;
        io[std::size_t(r)].tokens    = in_dev_[std::size_t(r)]->tokens;
        io[std::size_t(r)].positions = in_dev_[std::size_t(r)]->positions;
        io[std::size_t(r)].pass      = T == 1 ? Pass::Decode : Pass::Verify;
        rt_.forward(r).embed(io[std::size_t(r)], s);
    }
    for (int32_t l = 0; l < dims::kLayers; ++l) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        rt_.forward(0).layer_attn(l, io[0], s0);
        CUDA_CHECK(cudaSetDevice(rt_.device(1)));
        rt_.forward(1).layer_attn(l, io[1], s1);
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        rt_.forward(0).layer_moe(l, io[0], s0);
        CUDA_CHECK(cudaSetDevice(rt_.device(1)));
        rt_.forward(1).layer_moe(l, io[1], s1);
    }
    // Tail: final mixer, lm_head, gather, sampling, folds, drafting.
    const int32_t half = dims::kVocab / 2;
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));
    rt_.forward(0).final_mixer(rt_.weights(0).mixer(), rt_.ws(0).X, T, rt_.ws(0).mix, s0);
    rt_.forward(0).lm_head(rt_.ws(0).mix, T, T == 1 ? rt_.ws(0).logits : rt_.ws(0).logits_shard,
                           s0);
    CUDA_CHECK(cudaSetDevice(rt_.device(1)));
    rt_.forward(1).final_mixer(rt_.weights(1).mixer(), rt_.ws(1).X, T, rt_.ws(1).mix, s1);
    rt_.forward(1).lm_head(rt_.ws(1).mix, T, rt_.ws(1).logits_shard, s1);
    rt_.comm()->gather_logits_hi_f32(1, T, half, half, dims::kVocab, rt_.ws(1).logits_shard,
                                     rt_.ws(0).logits, s1);
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));
    rt_.comm()->gather_logits_hi_f32(0, T, half, half, dims::kVocab,
                                     T == 1 ? nullptr : rt_.ws(0).logits_shard, rt_.ws(0).logits,
                                     s0);

    CUDA_CHECK(cudaSetDevice(rt_.device(0)));
    Workspace& ws0  = rt_.ws(0);
    ModelState& st0 = rt_.state(0);
    if (logit_diagnostics_) step_logit_gaps(ws0.logits, T, out_dev_[0], s0);
    bool transition_done = false;
    if (T == 1) {
        if (raw_greedy_) {
            step_greedy_decode_1(ws0.logits, dims::kVocab, in_dev_[0], out_dev_[0], scratch_[0],
                                 config_dev_, draft && mtp_, s0);
            transition_done = draft && mtp_;
        } else {
            k::sample(ws0.logits, 1, dims::kVocab, config_dev_, in_dev_[0]->positions,
                      k::kSamplePurposeDecode, out_dev_[0]->licensed, ws0.sample_ws,
                      ws0.sample_ws_bytes, s0);
            step_finish_single(in_dev_[0], out_dev_[0], s0);
        }
    } else {
        if (raw_greedy_) {
            step_greedy_verify_accept(ws0.logits, T, dims::kVocab, in_dev_[0], out_dev_[0],
                                      scratch_[0], st0.gdn_control(), config_dev_, draft && mtp_,
                                      s0);
            transition_done = draft && mtp_;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(&out_dev_[0]->length, &in_dev_[0]->length, sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, s0));
            k::speculative_accept(out_dev_[0]->target, ws0.logits, in_dev_[0]->drafts,
                                  &in_dev_[0]->k, T - 1, dims::kVocab, config_dev_,
                                  &out_dev_[0]->length, &out_dev_[0]->anchor, out_dev_[0]->licensed,
                                  &out_dev_[0]->licensed_count, &out_dev_[0]->accepted,
                                  ws0.accept_ws, ws0.accept_ws_bytes, s0, dists_->next,
                                  &in_dev_[0]->draft_kind);
            step_set_gdn_commit(out_dev_[0], st0.gdn_control(), s0);
        }
    }
    const bool rank1_needs_out = (T > 1 || (draft && mtp_));
    if (rank1_needs_out) {
        rt_.comm()->send_bytes_from_rank0(0, out_dev_[0], out_dev_[1], sizeof(StepOutDev), s0);
        CUDA_CHECK(cudaSetDevice(rt_.device(1)));
        rt_.comm()->send_bytes_from_rank0(1, nullptr, nullptr, sizeof(StepOutDev), s1);
    }
    if (T > 1) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        k::gdn_fold(st0.gdn_pool(), st0.gdn_records(), st0.gdn_control(), T, s0, 0);
        k::ple_fold(st0.ple_conv_state(), ws0.c_record, &out_dev_[0]->licensed_count, T, s0);
        CUDA_CHECK(cudaSetDevice(rt_.device(1)));
        ModelState& st1 = rt_.state(1);
        step_set_gdn_commit(out_dev_[1], st1.gdn_control(), s1);
        k::gdn_fold(st1.gdn_pool(), st1.gdn_records(), st1.gdn_control(), T, s1, 0);
        k::ple_fold(st1.ple_conv_state(), rt_.ws(1).c_record, &out_dev_[1]->licensed_count, T, s1);
    }
    if (dflash_) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        rt_.forward(0).dflash_context_materialize(T, &in_dev_[0]->positions[0],
                                                  &out_dev_[0]->licensed_count, 0, s0);
        if (draft) {
            rt_.forward(0).dflash_draft_block(&out_dev_[0]->anchor, &in_dev_[0]->positions[0],
                                              &out_dev_[0]->licensed_count, &in_dev_[0]->seq,
                                              config_dev_, out_dev_[0]->mtp_drafts, dists_->next,
                                              rt_.options().dflash_use_draft_head, s0);
        }
    } else if (draft && mtp_) {
        std::thread t1([&] {
            CUDA_CHECK(cudaSetDevice(rt_.device(1)));
            enqueue_mtp_rank1(T, rt_.ws(1).X, s1);
        });
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        enqueue_mtp_rank0(T, ws0.X, s0, transition_done);
        t1.join();
    }
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));
    step_copy(out_mapped_, out_dev_[0], sizeof(StepOutDev), s0);
}

StepResult StepRunner::finish(double seconds, bool draft) {
    StepResult r;
    r.count    = out_host_->licensed_count;
    r.accepted = out_host_->accepted;
    if (r.count < 1 || r.count > kStepMaxTokens) {
        throw std::runtime_error("step produced an invalid token count");
    }
    std::memcpy(r.licensed, out_host_->licensed, sizeof(int32_t) * std::size_t(r.count));
    const int32_t max_d = dflash_ ? k::kDflashDraftSlots : kMtpDrafts;
    r.mtp_count         = draft ? max_d : 0;
    if (draft) std::memcpy(r.mtp_drafts, out_host_->mtp_drafts, sizeof(int32_t) * std::size_t(max_d));
    if (logit_diagnostics_) {
        std::memcpy(r.target_gap, out_host_->target_gap, sizeof(float) * std::size_t(r.count));
    }
    r.seconds       = seconds;
    last_mtp_count_ = r.mtp_count;
    last_mtp_.fill(0);
    if (r.mtp_count > 0) {
        std::copy_n(r.mtp_drafts, r.mtp_count, last_mtp_.begin());
    }
    return r;
}

StepResult StepRunner::first_token(int32_t length) {
    const int32_t rows = rt_.last_rows();
    if (rows <= 0) throw std::logic_error("first_token: no prefill rows");
    const bool tp2 = rt_.tp_size() == 2;
    const auto t0  = std::chrono::steady_clock::now();

    for (int r = 0; r < rt_.tp_size(); ++r) {
        CUDA_CHECK(cudaSetDevice(rt_.device(r)));
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream(r)));
    }
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));

    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->positions[0] = rt_.position() - 1;
    in_host_->length       = length;
    in_host_->seq          = rt_.next_seq();

    cudaStream_t s0  = rt_.stream(0);
    Workspace& ws0   = rt_.ws(0);
    Forward& fwd0    = rt_.forward(0);
    step_copy(in_dev_[0], in_mapped_, sizeof(StepInDev), s0);
    const float* x_last0 = ws0.X + std::size_t(rows - 1) * dims::kStreamHidden;
    fwd0.final_mixer(rt_.weights(0).mixer(), x_last0, 1, ws0.mix, s0);
    fwd0.lm_head(ws0.mix, 1, ws0.logits, s0);

    if (tp2) {
        const int32_t half = dims::kVocab / 2;
        CUDA_CHECK(cudaSetDevice(rt_.device(1)));
        cudaStream_t s1      = rt_.stream(1);
        Workspace& ws1       = rt_.ws(1);
        Forward& fwd1        = rt_.forward(1);
        step_copy(in_dev_[1], in_mapped_, sizeof(StepInDev), s1);
        const float* x_last1 = ws1.X + std::size_t(rows - 1) * dims::kStreamHidden;
        fwd1.final_mixer(rt_.weights(1).mixer(), x_last1, 1, ws1.mix, s1);
        fwd1.lm_head(ws1.mix, 1, ws1.logits_shard, s1);
        rt_.comm()->gather_logits_hi_f32(1, 1, half, half, dims::kVocab, ws1.logits_shard,
                                         ws0.logits, s1);
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        rt_.comm()->gather_logits_hi_f32(0, 1, half, half, dims::kVocab, nullptr, ws0.logits, s0);
    }

    if (logit_diagnostics_) step_logit_gaps(ws0.logits, 1, out_dev_[0], s0);
    k::sample(ws0.logits, 1, dims::kVocab, config_dev_, in_dev_[0]->positions,
              k::kSamplePurposePrefill, out_dev_[0]->licensed, ws0.sample_ws, ws0.sample_ws_bytes,
              s0);
    step_finish_single(in_dev_[0], out_dev_[0], s0);
    const bool draft_mtp    = mtp_ && rt_.options().max_context - rt_.position() >= kMtpDrafts - 1;
    const bool draft_dflash = dflash_ && rt_.options().max_context - rt_.position() >= 1;
    const bool draft        = draft_mtp || draft_dflash;
    if (draft_dflash) {
        rt_.sync_dflash_supplement(s0);
        fwd0.dflash_draft_block(&out_dev_[0]->anchor, &in_dev_[0]->length, nullptr, &in_dev_[0]->seq,
                                config_dev_, out_dev_[0]->mtp_drafts, dists_->next,
                                rt_.options().dflash_use_draft_head, s0);
    } else if (draft_mtp) {
        if (tp2) {
            rt_.comm()->send_bytes_from_rank0(0, out_dev_[0], out_dev_[1], sizeof(StepOutDev), s0);
            CUDA_CHECK(cudaMemcpyAsync(x_ar_[0], x_last0, sizeof(float) * dims::kStreamHidden,
                                       cudaMemcpyDeviceToDevice, s0));
            std::thread t1([&] {
                CUDA_CHECK(cudaSetDevice(rt_.device(1)));
                cudaStream_t s1      = rt_.stream(1);
                const float* x_last1 = rt_.ws(1).X + std::size_t(rows - 1) * dims::kStreamHidden;
                rt_.comm()->send_bytes_from_rank0(1, nullptr, nullptr, sizeof(StepOutDev), s1);
                CUDA_CHECK(cudaMemcpyAsync(x_ar_[1], x_last1, sizeof(float) * dims::kStreamHidden,
                                           cudaMemcpyDeviceToDevice, s1));
                enqueue_mtp_rank1(1, x_ar_[1], s1);
            });
            CUDA_CHECK(cudaSetDevice(rt_.device(0)));
            enqueue_mtp_rank0(1, x_ar_[0], s0, /*transition_done=*/false);
            t1.join();
        } else {
            CUDA_CHECK(cudaMemcpyAsync(x_ar_[0], x_last0, sizeof(float) * dims::kStreamHidden,
                                       cudaMemcpyDeviceToDevice, s0));
            enqueue_mtp_rank0(1, x_ar_[0], s0, /*transition_done=*/false);
        }
    }
    step_copy(out_mapped_, out_dev_[0], sizeof(StepOutDev), s0);
    for (int r = 0; r < rt_.tp_size(); ++r) {
        CUDA_CHECK(cudaSetDevice(rt_.device(r)));
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream(r)));
    }
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return finish(secs, draft);
}

StepResult StepRunner::step(int32_t anchor, std::span<const int32_t> drafts, bool mtp_drafts) {
    const int32_t k = int32_t(drafts.size());
    const int32_t T = k + 1;
    if (T > dims::kMaxGraphWidth) throw std::invalid_argument("step: too many drafts");
    const int32_t p0 = rt_.position();
    if (T > rt_.options().max_context - p0) {
        throw std::length_error("step exceeds the context capacity");
    }
    const bool draft   = (mtp_ && rt_.options().max_context - p0 - T >= kMtpDrafts - 1) ||
                         (dflash_ && rt_.options().max_context - p0 - T >= 1);
    const bool graph   = use_graphs_ && ((!mtp_ && !dflash_) || draft);
    const bool tp2     = rt_.tp_size() == 2;
    const uint32_t seq = rt_.next_seq();

    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->tokens[0] = anchor;
    for (int32_t j = 0; j < k; ++j) {
        in_host_->tokens[j + 1] = drafts[std::size_t(j)];
        in_host_->drafts[j]     = drafts[std::size_t(j)];
    }
    for (int32_t j = 0; j < T; ++j) in_host_->positions[j] = p0 + j;
    in_host_->k          = k;
    in_host_->length     = p0;
    in_host_->seq        = seq;
    in_host_->draft_kind = mtp_drafts && k > 0 && k <= last_mtp_count_ &&
                           std::equal(drafts.begin(), drafts.end(), last_mtp_.begin());

    if (graph && !graphs_[0][std::size_t(T)]) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        {
            auto& g = graphs_[0][std::size_t(T)];
            DecodeGraphDefinition def;
            def.capture(rt_.stream(0), [&] { enqueue_step_rank0(T, rt_.stream(0), draft); });
            g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(rt_.stream(0));
            CUDA_CHECK(cudaStreamSynchronize(rt_.stream(0)));
        }
        if (tp2) {
            CUDA_CHECK(cudaSetDevice(rt_.device(1)));
            auto& g = graphs_[1][std::size_t(T)];
            DecodeGraphDefinition def;
            def.capture(rt_.stream(1), [&] { enqueue_step_rank1(T, rt_.stream(1), draft); });
            g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(rt_.stream(1));
            CUDA_CHECK(cudaStreamSynchronize(rt_.stream(1)));
            CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    // Gather T * 2048 B of FP8 PLE rows from mmap/RAM into host-mapped pinned memory before launch.
    rt_.ple_store().gather_tokens(in_host_->tokens, T, rt_.ngram_history(), rt_.ple_staging_host());
    if (dflash_) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        rt_.note_dflash_tokens(std::span<const int32_t>(&anchor, 1));
        rt_.sync_dflash_supplement(rt_.stream(0));
    }
    if (graph) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        graphs_[0][std::size_t(T)]->launch(rt_.stream(0));
        if (tp2) {
            CUDA_CHECK(cudaSetDevice(rt_.device(1)));
            graphs_[1][std::size_t(T)]->launch(rt_.stream(1));
        }
    } else {
        if (tp2) {
            enqueue_step_tp2_eager(T, draft);
        } else {
            CUDA_CHECK(cudaSetDevice(rt_.device(0)));
            enqueue_step_rank0(T, rt_.stream(0), draft);
        }
    }
    for (int r = 0; r < rt_.tp_size(); ++r) {
        CUDA_CHECK(cudaSetDevice(rt_.device(r)));
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream(r)));
    }
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    StepResult r = finish(secs, draft);
    int32_t processed[kStepMaxTokens];
    processed[0] = anchor;
    for (int32_t j = 0; j < r.accepted; ++j) processed[j + 1] = r.licensed[j];
    rt_.commit(std::span<const int32_t>(processed, std::size_t(r.accepted + 1)));
    return r;
}

}  // namespace qwengine::model
