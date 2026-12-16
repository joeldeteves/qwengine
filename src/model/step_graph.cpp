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
    std::size_t in, out, batched_in, batched_out, scratch, dists, slot_dists, config, configs,
        counts, x_ar, total;
};

DevLayout dev_layout(bool rank0, int32_t max_parallel) {
    DevLayout l{};
    std::size_t off = 0;
    l.in          = off; off = align_up(off + sizeof(StepInDev));
    l.out         = off; off = align_up(off + sizeof(StepOutDev));
    l.batched_in  = off; off = align_up(off + sizeof(BatchedStepInDev));
    l.batched_out = off; off = align_up(off + sizeof(BatchedStepOutDev));
    l.scratch     = off; off = align_up(off + sizeof(StepScratch));
    if (rank0) {
        l.dists      = off; off = align_up(off + sizeof(StepDraftDists));
        l.slot_dists = off; off = align_up(off + sizeof(StepDraftDists) * std::size_t(max_parallel));
    }
    l.config  = off; off = align_up(off + sizeof(k::SamplingConfig));
    l.configs = off; off = align_up(off + sizeof(k::SamplingConfig) * std::size_t(max_parallel));
    l.counts  = off; off = align_up(off + sizeof(int32_t) * dims::kVocab * std::size_t(max_parallel));
    l.x_ar    = off; off = align_up(off + sizeof(float) * dims::kStreamHidden);
    l.total = off;
    return l;
}

struct HostLayout {
    std::size_t in, out, batched_in, batched_out, total;
};

HostLayout host_layout() {
    HostLayout l{};
    std::size_t off = 0;
    l.in          = off; off = align_up(off + sizeof(StepInDev));
    l.out         = off; off = align_up(off + sizeof(StepOutDev));
    l.batched_in  = off; off = align_up(off + sizeof(BatchedStepInDev));
    l.batched_out = off; off = align_up(off + sizeof(BatchedStepOutDev));
    l.total       = off;
    return l;
}

constexpr int32_t kDraftPositionOffset = 2;

}  // namespace

StepRunner::StepRunner(ModelRuntime& rt, bool use_graphs, bool mtp, bool logit_diagnostics,
                       bool dflash)
    : rt_(rt),
      use_graphs_(use_graphs),
      mtp_(mtp),
      mtp_tree_(mtp && rt.options().mtp_tree),
      dflash_(dflash),
      logit_diagnostics_(logit_diagnostics),
      max_parallel_(rt.max_parallel()),
      captured_paged_mode_(rt.paged_mode()) {
    if (mtp_ && dflash_) {
        throw std::invalid_argument("StepRunner: MTP and DFlash2 are mutually exclusive");
    }
    if (mtp_ && !rt_.options().mtp) {
        throw std::invalid_argument("StepRunner: MTP requires runtime MTP");
    }
    if (dflash_ && !rt_.has_dflash()) {
        throw std::invalid_argument("StepRunner: DFlash2 requires runtime DFlash2");
    }

    slot_raw_greedy_.fill(true);

    for (int r = 0; r < rt_.tp_size(); ++r) {
        const std::size_t idx = std::size_t(r);
        CUDA_CHECK(cudaSetDevice(rt_.device(r)));
        const DevLayout l = dev_layout(r == 0, max_parallel_);
        dev_[idx]         = DeviceBuffer(l.total);
        dev_[idx].fill(0);
        auto* b               = static_cast<unsigned char*>(dev_[idx].p);
        in_dev_[idx]          = reinterpret_cast<StepInDev*>(b + l.in);
        out_dev_[idx]         = reinterpret_cast<StepOutDev*>(b + l.out);
        batched_in_dev_[idx]  = reinterpret_cast<BatchedStepInDev*>(b + l.batched_in);
        batched_out_dev_[idx] = reinterpret_cast<BatchedStepOutDev*>(b + l.batched_out);
        scratch_[idx]         = reinterpret_cast<StepScratch*>(b + l.scratch);
        x_ar_[idx]            = reinterpret_cast<float*>(b + l.x_ar);
        config_dev_[idx]   = reinterpret_cast<k::SamplingConfig*>(b + l.config);
        configs_dev_[idx]  = reinterpret_cast<k::SamplingConfig*>(b + l.configs);
        token_counts_[idx] = reinterpret_cast<int32_t*>(b + l.counts);
        if (r == 0) {
            dists_      = reinterpret_cast<StepDraftDists*>(b + l.dists);
            slot_dists_ = reinterpret_cast<StepDraftDists*>(b + l.slot_dists);
        }
    }
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));

    const HostLayout hl = host_layout();
    host_               = MappedHostBuffer(hl.total);
    auto* hb            = static_cast<unsigned char*>(host_.data());
    auto* db            = static_cast<unsigned char*>(host_.device_ptr());
    in_host_            = reinterpret_cast<StepInDev*>(hb + hl.in);
    out_host_           = reinterpret_cast<StepOutDev*>(hb + hl.out);
    batched_in_host_    = reinterpret_cast<BatchedStepInDev*>(hb + hl.batched_in);
    batched_out_host_   = reinterpret_cast<BatchedStepOutDev*>(hb + hl.batched_out);
    in_mapped_          = reinterpret_cast<const StepInDev*>(db + hl.in);
    out_mapped_         = reinterpret_cast<StepOutDev*>(db + hl.out);
    batched_in_mapped_  = reinterpret_cast<const BatchedStepInDev*>(db + hl.batched_in);
    batched_out_mapped_ = reinterpret_cast<BatchedStepOutDev*>(db + hl.batched_out);

    for (int32_t slot = 0; slot < max_parallel_; ++slot) {
        set_sampling(k::SamplingConfig{}, slot);
    }
}

void StepRunner::check_slot(int32_t slot) const {
    if (slot < 0 || slot >= max_parallel_) {
        throw std::out_of_range("StepRunner: slot out of range");
    }
}

void StepRunner::ensure_paged_mode_graphs() {
    if (rt_.paged_mode() != captured_paged_mode_) {
        reset_graphs();
        captured_paged_mode_ = rt_.paged_mode();
    }
}

void StepRunner::set_sampling(const k::SamplingConfig& config, int32_t slot) {
    check_slot(slot);
    slot_raw_greedy_[std::size_t(slot)] =
        !(config.temperature > 0.0f) && config.presence_penalty == 0.0f &&
        config.frequency_penalty == 0.0f;
    for (int r = 0; r < rt_.tp_size(); ++r) {
        const std::size_t idx = std::size_t(r);
        k::SamplingConfig c   = config;
        int32_t* slot_counts  = token_counts_[idx] + std::size_t(slot) * dims::kVocab;
        c.token_counts        = slot_counts;
        CUDA_CHECK(cudaSetDevice(rt_.device(r)));
        cudaStream_t s = rt_.stream(r);
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaMemsetAsync(slot_counts, 0, sizeof(int32_t) * dims::kVocab, s));
        CUDA_CHECK(cudaMemcpyAsync(configs_dev_[idx] + slot, &c, sizeof(c), cudaMemcpyHostToDevice, s));
        if (slot == 0) {
            CUDA_CHECK(cudaMemcpyAsync(config_dev_[idx], &c, sizeof(c), cudaMemcpyHostToDevice, s));
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));
}

void StepRunner::reset_graphs() {
    for (int r = 0; r < 2; ++r) {
        for (int lm = 0; lm < 2; ++lm) {
            for (int g = 0; g < 2; ++g) {
                for (auto& exec : graphs_[std::size_t(r)][std::size_t(lm)][std::size_t(g)]) {
                    exec.reset();
                }
            }
            for (auto& exec : batched_graphs_[std::size_t(r)][std::size_t(lm)]) exec.reset();
        }
    }
}

void StepRunner::enqueue_mtp_rank0(int32_t T, const float* x_src, cudaStream_t s,
                                   bool transition_done, bool raw_greedy) {
    Forward& fwd        = rt_.forward(0);
    Workspace& ws       = rt_.ws(0);
    ModelState& st      = rt_.state(0);
    const MtpWeights& m = rt_.weights(0).mtp();
    const k::PageTableView pt{rt_.paged_mode() ? st.page_table_base() : nullptr, nullptr,
                              &in_dev_[0]->slot, st.num_pages()};
    if (!transition_done) step_mtp_transition(in_dev_[0], out_dev_[0], T, scratch_[0], s);
    StepIo bio;
    bio.T               = T;
    bio.tokens          = scratch_[0]->alignment_ids;
    bio.positions       = in_dev_[0]->positions;
    bio.pass            = T == 1 ? Pass::Decode : Pass::Verify;
    bio.single_slot     = &in_dev_[0]->slot;
    bio.page_table      = pt;
    bio.rope.rope_delta = &in_dev_[0]->rope_delta;
    if (T == 1) {
        fwd.mtp_layer(x_src, bio, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, 1, ws.mix, s);
        draft_and_advance(&scratch_[0]->bridge_pos, 0, &dists_->next[0], ws.X_mtp, x_ar_[0], s,
                          raw_greedy);
    } else {
        fwd.mtp_layer_kv_prep(x_src, bio, s);
        step_select_mtp_qsa(ws.q, ws.qkv, ws.q_idx, ws.inj, ws.X_mtp, out_dev_[0], x_ar_[0], s, 1);
        StepIo mio1;
        mio1.T               = 1;
        mio1.positions       = &scratch_[0]->bridge_pos;
        mio1.pass            = Pass::Decode;
        mio1.single_slot     = &in_dev_[0]->slot;
        mio1.page_table      = pt;
        mio1.rope.rope_delta = &in_dev_[0]->rope_delta;
        fwd.mtp_layer_finish_single(x_ar_[0], mio1, s);
        fwd.final_mixer(m.mixer, x_ar_[0], 1, ws.mix, s);
        draft_and_advance(&scratch_[0]->bridge_pos, 0, &dists_->next[0], nullptr, nullptr, s,
                          raw_greedy);
    }
    const int32_t n_drafts = rt_.options().mtp_drafts;
    for (int32_t i = 0; i + 1 < n_drafts; ++i) {
        StepIo aio;
        aio.T               = 1;
        aio.tokens          = &scratch_[0]->ar_token[i];
        aio.positions       = &scratch_[0]->ar_positions[i];
        aio.pass            = Pass::Decode;
        aio.single_slot     = &in_dev_[0]->slot;
        aio.page_table      = pt;
        aio.rope.rope_delta = &in_dev_[0]->rope_delta;
        fwd.mtp_layer(x_ar_[0], aio, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, 1, ws.mix, s);
        const bool need_hidden = (i + 2 < n_drafts);
        draft_and_advance(&scratch_[0]->ar_positions[i], i + 1, &dists_->next[i + 1],
                          need_hidden ? ws.X_mtp : nullptr, need_hidden ? x_ar_[0] : nullptr, s,
                          raw_greedy);
    }
}

void StepRunner::enqueue_mtp_tree_rank0(int32_t T, const float* x_src, cudaStream_t s) {
    Forward& fwd          = rt_.forward(0);
    Workspace& ws         = rt_.ws(0);
    ModelState& st        = rt_.state(0);
    const ModelWeights& w = rt_.weights(0);
    const MtpWeights& m   = w.mtp();
    const bool use_dhead  = w.draft_head().loaded();
    const int32_t vocab_n = use_dhead ? w.draft_head().n : dims::kVocab;
    const int32_t* id_map = use_dhead ? w.draft_vocab() : nullptr;
    const int32_t W       = rt_.options().mtp_tree_width;
    const int32_t D       = rt_.options().mtp_tree_depth;
    const int32_t budget  = rt_.options().mtp_tree_budget;
    const k::PageTableView pt{rt_.paged_mode() ? st.page_table_base() : nullptr, nullptr,
                              &in_dev_[0]->slot, st.num_pages()};

    // Step 1: Bridge along the winning path (linear positions p0..p0+A in MTP KV cache).
    const float* x_root = nullptr;
    if (T == 1) {
        step_mtp_transition(in_dev_[0], out_dev_[0], 1, scratch_[0], s);
        StepIo bio;
        bio.T               = 1;
        bio.tokens          = scratch_[0]->alignment_ids;
        bio.positions       = in_dev_[0]->positions;
        bio.pass            = Pass::Decode;
        bio.single_slot     = &in_dev_[0]->slot;
        bio.page_table      = pt;
        bio.rope.rope_delta = &in_dev_[0]->rope_delta;
        fwd.mtp_layer(x_src, bio, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, 1, ws.mix, s);
        x_root = ws.X_mtp;
    } else {
        step_mtp_tree_bridge_prep(in_dev_[0], out_dev_[0], x_src, T, ws.X_mtp_bridge, scratch_[0],
                                  s);
        StepIo bio;
        bio.T               = T;
        bio.tokens          = scratch_[0]->alignment_ids;
        bio.positions       = in_dev_[0]->positions;
        bio.pass            = Pass::Verify;
        bio.single_slot     = &in_dev_[0]->slot;
        bio.page_table      = pt;
        bio.rope.rope_delta = &in_dev_[0]->rope_delta;
        fwd.mtp_layer_kv_prep(ws.X_mtp_bridge, bio, s);
        step_select_mtp_qsa(ws.q, ws.qkv, ws.q_idx, ws.inj, ws.X_mtp, out_dev_[0], x_ar_[0], s, 1);
        StepIo mio1;
        mio1.T               = 1;
        mio1.positions       = &scratch_[0]->bridge_pos;
        mio1.pass            = Pass::Decode;
        mio1.single_slot     = &in_dev_[0]->slot;
        mio1.page_table      = pt;
        mio1.rope.rope_delta = &in_dev_[0]->rope_delta;
        fwd.mtp_layer_finish_single(x_ar_[0], mio1, s);
        fwd.final_mixer(m.mixer, x_ar_[0], 1, ws.mix, s);
        x_root = x_ar_[0];
    }

    // Step 2: Root top-W candidates -> initialize beam frontier in ws.x_beam[0].
    if (use_dhead) {
        fwd.draft_head(ws.mix, 1, ws.logits, s);
    } else {
        fwd.lm_head(ws.mix, 1, ws.logits, s);
    }
    step_beam_init_root(ws.logits, vocab_n, id_map, W, x_root, ws.x_beam[0], in_dev_[0],
                        out_dev_[0], &scratch_[0]->beam, s);

    // Step 3: Batched beam expansion (T = W per depth, Rank-0 unsharded MTP, zero TP=2 sync).
    for (int32_t d = 2; d <= D; ++d) {
        const int32_t cur = (d - 2) & 1;
        const int32_t nxt = 1 - cur;
        StepIo b_io;
        b_io.T               = W;
        b_io.tokens          = scratch_[0]->beam.beam_token;
        b_io.positions       = scratch_[0]->beam.beam_positions;
        b_io.pass            = Pass::Verify;
        b_io.single_slot     = &in_dev_[0]->slot;
        b_io.page_table      = pt;
        b_io.rope.rope_delta = &in_dev_[0]->rope_delta;
        b_io.tree            = &scratch_[0]->beam.beam_tree;
        fwd.mtp_layer(ws.x_beam[cur], b_io, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, W, ws.mix, s);
        if (use_dhead) {
            fwd.draft_head(ws.mix, W, ws.logits, s);
        } else {
            fwd.lm_head(ws.mix, W, ws.logits, s);
        }
        step_beam_expand(ws.logits, vocab_n, id_map, W, d, ws.X_mtp,
                         (d < D) ? ws.x_beam[nxt] : nullptr, in_dev_[0], out_dev_[0],
                         &scratch_[0]->beam, s);
    }

    // Step 4: Prune top-(budget - 1) nodes by cumulative log-prob and serialize DFS pre-order tree.
    step_beam_finalize_tree(&scratch_[0]->beam, budget, out_dev_[0], s);
}

void StepRunner::enqueue_mtp_rank1(int32_t T, const float* x_src, cudaStream_t s) {
    Forward& fwd   = rt_.forward(1);
    Workspace& ws  = rt_.ws(1);
    ModelState& st = rt_.state(1);
    const k::PageTableView pt{rt_.paged_mode() ? st.page_table_base() : nullptr, nullptr,
                              &in_dev_[1]->slot, st.num_pages()};
    step_mtp_transition(in_dev_[1], out_dev_[1], T, scratch_[1], s);
    StepIo bio;
    bio.T               = T;
    bio.tokens          = scratch_[1]->alignment_ids;
    bio.positions       = in_dev_[1]->positions;
    bio.pass            = T == 1 ? Pass::Decode : Pass::Verify;
    bio.single_slot     = &in_dev_[1]->slot;
    bio.page_table      = pt;
    bio.rope.rope_delta = &in_dev_[1]->rope_delta;
    if (T == 1) {
        fwd.mtp_layer(x_src, bio, s);
        CUDA_CHECK(cudaMemcpyAsync(x_ar_[1], ws.X_mtp, sizeof(float) * dims::kStreamHidden,
                                   cudaMemcpyDeviceToDevice, s));
    } else {
        fwd.mtp_layer_kv_prep(x_src, bio, s);
        step_select_mtp_qsa(ws.q, ws.qkv, ws.q_idx, ws.inj, ws.X_mtp, out_dev_[1], x_ar_[1], s, 2);
        StepIo mio1;
        mio1.T               = 1;
        mio1.positions       = &scratch_[1]->bridge_pos;
        mio1.pass            = Pass::Decode;
        mio1.single_slot     = &in_dev_[1]->slot;
        mio1.page_table      = pt;
        mio1.rope.rope_delta = &in_dev_[1]->rope_delta;
        fwd.mtp_layer_finish_single(x_ar_[1], mio1, s);
    }
    const int32_t n_drafts = rt_.options().mtp_drafts;
    for (int32_t i = 0; i + 1 < n_drafts; ++i) {
        rt_.comm()->send_bytes_from_rank0(1, nullptr, nullptr, sizeof(int32_t), s);
        StepIo aio;
        aio.T               = 1;
        aio.tokens          = &scratch_[1]->ar_token[i];
        aio.positions       = &scratch_[1]->ar_positions[i];
        aio.pass            = Pass::Decode;
        aio.single_slot     = &in_dev_[1]->slot;
        aio.page_table      = pt;
        aio.rope.rope_delta = &in_dev_[1]->rope_delta;
        fwd.mtp_layer(x_ar_[1], aio, s);
        const bool need_hidden = (i + 2 < n_drafts);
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
    const bool head       = w.draft_head().loaded();
    const int32_t n       = head ? w.draft_head().n : dims::kVocab;
    if (head) {
        fwd.draft_head(ws.mix, rows, ws.logits, s);
    } else {
        fwd.lm_head(ws.mix, rows, ws.logits, s);
    }
    k::sample_drafts(ws.logits, rows, n, n, head ? w.draft_vocab() : nullptr, config_dev_[0],
                     positions, kDraftPositionOffset, &in_dev_[0]->seq, out_dev_[0]->mtp_drafts,
                     overlay_len, scratch_[0]->mtp_token, dist, ws.sample_ws, ws.sample_ws_bytes, s);
}

void StepRunner::draft_and_advance(const int32_t* position, int32_t slot,
                                   k::DraftDistribution* dist, const float* src_hidden,
                                   float* dst_hidden, cudaStream_t s, bool raw_greedy) {
    if (!raw_greedy) {
        draft_tokens(1, position, slot, dist, s);
        step_ar_advance(src_hidden, dst_hidden, out_dev_[0], scratch_[0], slot, s);
        return;
    }
    Forward& fwd          = rt_.forward(0);
    Workspace& ws         = rt_.ws(0);
    const ModelWeights& w = rt_.weights(0);
    const bool head       = w.draft_head().loaded();
    const int32_t n       = head ? w.draft_head().n : dims::kVocab;
    if (head) {
        fwd.draft_head(ws.mix, 1, ws.logits, s);
    } else {
        fwd.lm_head(ws.mix, 1, ws.logits, s);
    }
    step_greedy_draft_advance(ws.logits, n, head ? w.draft_vocab() : nullptr, src_hidden,
                              dst_hidden, out_dev_[0], scratch_[0], dist, slot, s);
}

void StepRunner::enqueue_step_rank0(int32_t T, cudaStream_t s, bool draft, bool raw_greedy,
                                    bool loop4hc_active) {
    Forward& fwd   = rt_.forward(0);
    Workspace& ws  = rt_.ws(0);
    ModelState& st = rt_.state(0);
    const bool tp2 = rt_.tp_size() == 2;
    const bool use_slot_dists = (mtp_ || dflash_) && max_parallel_ > 1;
    const bool dist_logits = tp2 && !logit_diagnostics_;
    step_copy(in_dev_[0], in_mapped_, sizeof(StepInDev), s);
    step_prepare_single_slot(in_dev_[0], st.gdn_control(), configs_dev_[0], config_dev_[0],
                             use_slot_dists ? slot_dists_ : nullptr,
                             use_slot_dists ? dists_ : nullptr, s);
    StepIo io;
    io.T               = T;
    io.tokens          = in_dev_[0]->tokens;
    io.positions       = in_dev_[0]->positions;
    io.pass            = T == 1 ? Pass::Decode : Pass::Verify;
    io.single_slot     = &in_dev_[0]->slot;
    io.page_table      = {rt_.paged_mode() ? st.page_table_base() : nullptr, nullptr, &in_dev_[0]->slot,
                          st.num_pages()};
    io.rope.rope_delta = &in_dev_[0]->rope_delta;
    io.loop_passes      = loop4hc_active ? 0 : 1;
    io.hccascade_active = rt_.has_hccascade() && loop4hc_active;
    io.tree            = (mtp_tree_ && T > 1) ? &in_dev_[0]->tree : nullptr;
    fwd.embed(io, s);
    fwd.run_all_layers(io, s);
    fwd.final_mixer(rt_.weights(0).mixer(), ws.X, T, ws.mix, s);
    bool transition_done = false;
    if (dist_logits) {
        const int32_t half = dims::kVocab / 2;
        k::P2pComm* comm   = rt_.comm();
        fwd.lm_head(ws.mix, T, ws.logits_shard, s);
        if (T == 1) {
            if (raw_greedy) {
                step_greedy_decode_1_tp2(ws.logits_shard, half, in_dev_[0], out_dev_[0],
                                         scratch_[0], config_dev_[0], draft && mtp_,
                                         comm->logit_topk_recv(0), comm->logit_topk_flag(0),
                                         comm->logit_topk_seq(0), s);
                transition_done = draft && mtp_;
            } else {
                k::sample_tp2(ws.logits_shard, 1, half, dims::kVocab, config_dev_[0],
                              in_dev_[0]->positions, k::kSamplePurposeDecode,
                              out_dev_[0]->licensed, ws.sample_ws, ws.sample_ws_bytes,
                              comm->logit_topk_recv(0), comm->logit_topk_flag(0),
                              comm->logit_topk_seq(0), s);
                step_finish_single(in_dev_[0], out_dev_[0], s);
            }
        } else {
            if (raw_greedy) {
                step_greedy_verify_accept_tp2(ws.logits_shard, T, half, in_dev_[0], out_dev_[0],
                                              scratch_[0], st.gdn_control(), config_dev_[0],
                                              draft && mtp_ && !mtp_tree_, comm->logit_topk_recv(0),
                                              comm->logit_topk_flag(0), comm->logit_topk_seq(0), s);
                transition_done = draft && mtp_ && !mtp_tree_;
            } else {
                CUDA_CHECK(cudaMemcpyAsync(&out_dev_[0]->length, &in_dev_[0]->length,
                                           sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
                k::speculative_accept_tp2(
                    ws.logits_shard, in_dev_[0]->drafts, &in_dev_[0]->k, T - 1, half, dims::kVocab,
                    config_dev_[0], &out_dev_[0]->length, &out_dev_[0]->anchor,
                    out_dev_[0]->licensed, &out_dev_[0]->licensed_count, &out_dev_[0]->accepted,
                    ws.accept_ws, ws.accept_ws_bytes, comm->logit_topk_recv(0),
                    comm->logit_topk_flag(0), comm->logit_topk_seq(0), s, dists_->next,
                    &in_dev_[0]->draft_kind, io.tree,
                    mtp_tree_ ? out_dev_[0]->winning_path : nullptr);
                step_set_gdn_commit(out_dev_[0], st.gdn_control(), s);
            }
        }
    } else {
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
        if (T == 1) {
            if (raw_greedy) {
                step_greedy_decode_1(ws.logits, dims::kVocab, in_dev_[0], out_dev_[0], scratch_[0],
                                     config_dev_[0], draft && mtp_, s);
                transition_done = draft && mtp_;
            } else {
                k::sample(ws.logits, 1, dims::kVocab, config_dev_[0], in_dev_[0]->positions,
                          k::kSamplePurposeDecode, out_dev_[0]->licensed, ws.sample_ws,
                          ws.sample_ws_bytes, s);
                step_finish_single(in_dev_[0], out_dev_[0], s);
            }
        } else {
            if (raw_greedy) {
                step_greedy_verify_accept(ws.logits, T, dims::kVocab, in_dev_[0], out_dev_[0],
                                          scratch_[0], st.gdn_control(), config_dev_[0],
                                          draft && mtp_ && !mtp_tree_, s);
                transition_done = draft && mtp_ && !mtp_tree_;
            } else {
                CUDA_CHECK(cudaMemcpyAsync(&out_dev_[0]->length, &in_dev_[0]->length,
                                           sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
                k::speculative_accept(out_dev_[0]->target, ws.logits, in_dev_[0]->drafts,
                                      &in_dev_[0]->k, T - 1, dims::kVocab, config_dev_[0],
                                      &out_dev_[0]->length, &out_dev_[0]->anchor,
                                      out_dev_[0]->licensed, &out_dev_[0]->licensed_count,
                                      &out_dev_[0]->accepted, ws.accept_ws, ws.accept_ws_bytes, s,
                                      dists_->next, &in_dev_[0]->draft_kind, io.tree,
                                      mtp_tree_ ? out_dev_[0]->winning_path : nullptr);
                step_set_gdn_commit(out_dev_[0], st.gdn_control(), s);
            }
        }
    }
    const bool rank1_needs_out = tp2 && (T > 1 || dflash_ || !raw_greedy);
    if (rank1_needs_out) {
        rt_.comm()->send_bytes_from_rank0(0, out_dev_[0], out_dev_[1], sizeof(StepOutDev), s);
    }
    if (T > 1) {
        const int32_t fold_layers = loop4hc_active ? st.num_gdn_layers() : dims::kGdnLayers;
#if defined(QWENGINE_MIN_ARCH) && QWENGINE_MIN_ARCH < 90
        // 24 CTAs tuned for stock 30 GDN layers; scale for Loop4-HC virtual layers (54 -> 44 CTAs).
        const int32_t bg_fold_ctas =
            std::min<int32_t>(48, std::max<int32_t>(24, (fold_layers * 24 + 29) / 30));
#else
        const int32_t bg_fold_ctas = 128;
#endif
        const bool overlap_fold = draft || dflash_;
        const cudaStream_t bg   = overlap_fold ? fwd.fork_background(s) : nullptr;
        const cudaStream_t fs   = bg ? bg : s;
        const int8_t* wpath     = mtp_tree_ ? out_dev_[0]->winning_path : nullptr;
        k::gdn_fold(st.gdn_pool(), st.gdn_records(), st.gdn_control(), T, fs,
                    bg ? bg_fold_ctas : 0, fold_layers, wpath);
        k::ple_fold(st.ple_conv_state_base(), ws.c_record, &out_dev_[0]->licensed_count, T,
                    fs, &in_dev_[0]->slot, wpath);
        if (mtp_tree_) {
            fwd.fold_qsa_tree(&in_dev_[0]->positions[0], wpath, &out_dev_[0]->licensed_count,
                              io.page_table, io.rope, fs, loop4hc_active);
        }
    }
    if (dflash_) {
        fwd.dflash_context_materialize(T, &in_dev_[0]->positions[0], &out_dev_[0]->licensed_count,
                                       0, s, 0, &in_dev_[0]->slot);
        if (draft) {
            fwd.dflash_draft_block(&out_dev_[0]->anchor, &in_dev_[0]->positions[0],
                                   &out_dev_[0]->licensed_count, &in_dev_[0]->seq, config_dev_[0],
                                   out_dev_[0]->mtp_drafts, dists_->next,
                                   rt_.options().dflash_use_draft_head, s, &in_dev_[0]->slot, 0);
            if (rt_.options().dflash_hops == 2) {
                constexpr int32_t S = k::kDflashDraftSlots;
                if (tp2) {
                    rt_.comm()->send_bytes_from_rank0(0, &out_dev_[0]->mtp_drafts[S - 1],
                                                      &out_dev_[1]->mtp_drafts[S - 1],
                                                      sizeof(int32_t), s);
                }
                fwd.dflash_draft_block(&out_dev_[0]->mtp_drafts[S - 1], &in_dev_[0]->positions[0],
                                       &out_dev_[0]->licensed_count, &in_dev_[0]->seq,
                                       config_dev_[0], out_dev_[0]->mtp_drafts + S,
                                       dists_->next + S, rt_.options().dflash_use_draft_head, s,
                                       &in_dev_[0]->slot, S);
            }
            if (use_slot_dists) step_save_slot_dists(in_dev_[0], dists_, slot_dists_, s);
        }
    } else if (draft && mtp_) {
        if (mtp_tree_) {
            enqueue_mtp_tree_rank0(T, ws.X, s);
        } else {
            enqueue_mtp_rank0(T, ws.X, s, transition_done, raw_greedy);
            if (use_slot_dists) step_save_slot_dists(in_dev_[0], dists_, slot_dists_, s);
        }
    }
    fwd.join_background(s);
    step_copy(out_mapped_, out_dev_[0], sizeof(StepOutDev), s);
}

void StepRunner::enqueue_step_rank1(int32_t T, cudaStream_t s, bool draft, bool raw_greedy,
                                    bool loop4hc_active) {
    Forward& fwd   = rt_.forward(1);
    Workspace& ws  = rt_.ws(1);
    ModelState& st = rt_.state(1);
    step_copy(in_dev_[1], in_mapped_, sizeof(StepInDev), s);
    step_prepare_single_slot(in_dev_[1], st.gdn_control(), configs_dev_[1], config_dev_[1], nullptr,
                             nullptr, s);
    StepIo io;
    io.T               = T;
    io.tokens          = in_dev_[1]->tokens;
    io.positions       = in_dev_[1]->positions;
    io.pass            = T == 1 ? Pass::Decode : Pass::Verify;
    io.single_slot     = &in_dev_[1]->slot;
    io.page_table      = {rt_.paged_mode() ? st.page_table_base() : nullptr, nullptr, &in_dev_[1]->slot,
                          st.num_pages()};
    io.rope.rope_delta = &in_dev_[1]->rope_delta;
    io.loop_passes      = loop4hc_active ? 0 : 1;
    io.hccascade_active = rt_.has_hccascade() && loop4hc_active;
    io.tree            = (mtp_tree_ && T > 1) ? &in_dev_[1]->tree : nullptr;
    fwd.embed(io, s);
    fwd.run_all_layers(io, s);
    fwd.final_mixer(rt_.weights(1).mixer(), ws.X, T, ws.mix, s);
    const int32_t half = dims::kVocab / 2;
    fwd.lm_head(ws.mix, T, ws.logits_shard, s);
    if (!logit_diagnostics_) {
        k::P2pComm* comm = rt_.comm();
        if (raw_greedy) {
            step_greedy_shard_argmax_push(ws.logits_shard, T, half, half, scratch_[1],
                                          comm->logit_topk_recv(0), comm->logit_topk_flag(0),
                                          comm->logit_topk_seq(1), s);
        } else if (T == 1) {
            k::sample_shard_topk_push(ws.logits_shard, 1, half, half, dims::kVocab, config_dev_[1],
                                      nullptr, nullptr, nullptr, 0, ws.sample_ws,
                                      ws.sample_ws_bytes, comm->logit_topk_recv(0),
                                      comm->logit_topk_flag(0), comm->logit_topk_seq(1), s);
        } else {
            k::sample_shard_topk_push(ws.logits_shard, T, half, half, dims::kVocab, config_dev_[1],
                                      nullptr, in_dev_[1]->drafts, &in_dev_[1]->k, T - 1,
                                      ws.accept_ws, ws.accept_ws_bytes, comm->logit_topk_recv(0),
                                      comm->logit_topk_flag(0), comm->logit_topk_seq(1), s,
                                      io.tree);
        }
    } else {
        rt_.comm()->gather_logits_hi_f32(1, T, half, half, dims::kVocab, ws.logits_shard,
                                         rt_.ws(0).logits, s);
    }
    const bool need_out = (T > 1 || dflash_ || !raw_greedy);
    if (need_out) {
        rt_.comm()->send_bytes_from_rank0(1, nullptr, nullptr, sizeof(StepOutDev), s);
        if (!raw_greedy) step_sync_token_counts(out_dev_[1], config_dev_[1], s);
    }
    if (T > 1) {
        step_set_gdn_commit(out_dev_[1], st.gdn_control(), s);
        const int32_t fold_layers = loop4hc_active ? st.num_gdn_layers() : dims::kGdnLayers;
#if defined(QWENGINE_MIN_ARCH) && QWENGINE_MIN_ARCH < 90
        const int32_t bg_fold_ctas =
            std::min<int32_t>(48, std::max<int32_t>(24, (fold_layers * 24 + 29) / 30));
#else
        const int32_t bg_fold_ctas = 128;
#endif
        const bool overlap_fold = dflash_;
        const cudaStream_t bg   = overlap_fold ? fwd.fork_background(s) : nullptr;
        const cudaStream_t fs   = bg ? bg : s;
        const int8_t* wpath     = mtp_tree_ ? out_dev_[1]->winning_path : nullptr;
        k::gdn_fold(st.gdn_pool(), st.gdn_records(), st.gdn_control(), T, fs,
                    bg ? bg_fold_ctas : 0, fold_layers, wpath);
        k::ple_fold(st.ple_conv_state_base(), ws.c_record, &out_dev_[1]->licensed_count, T,
                    fs, &in_dev_[1]->slot, wpath);
        if (mtp_tree_) {
            fwd.fold_qsa_tree(&in_dev_[1]->positions[0], wpath, &out_dev_[1]->licensed_count,
                              io.page_table, io.rope, fs, loop4hc_active);
        }
    }
    if (dflash_) {
        fwd.dflash_context_materialize(T, &in_dev_[1]->positions[0], &out_dev_[1]->licensed_count,
                                       0, s, 0, &in_dev_[1]->slot);
        if (draft) {
            fwd.dflash_draft_block(&out_dev_[1]->anchor, &in_dev_[1]->positions[0],
                                   &out_dev_[1]->licensed_count, &in_dev_[1]->seq, config_dev_[1],
                                   nullptr, nullptr, rt_.options().dflash_use_draft_head, s,
                                   &in_dev_[1]->slot, 0);
            if (rt_.options().dflash_hops == 2) {
                constexpr int32_t S = k::kDflashDraftSlots;
                rt_.comm()->send_bytes_from_rank0(1, nullptr, nullptr, sizeof(int32_t), s);
                fwd.dflash_draft_block(&out_dev_[1]->mtp_drafts[S - 1], &in_dev_[1]->positions[0],
                                       &out_dev_[1]->licensed_count, &in_dev_[1]->seq,
                                       config_dev_[1], nullptr, nullptr,
                                       rt_.options().dflash_use_draft_head, s, &in_dev_[1]->slot,
                                       S);
            }
        }
    }
    fwd.join_background(s);
}

void StepRunner::enqueue_step_tp2_eager(int32_t T, bool draft, bool raw_greedy,
                                        bool loop4hc_active) {
    cudaStream_t s0           = rt_.stream(0);
    cudaStream_t s1           = rt_.stream(1);
    const bool use_slot_dists = (mtp_ || dflash_) && max_parallel_ > 1;
    std::array<StepIo, 2> io{};
    for (int r = 0; r < 2; ++r) {
        CUDA_CHECK(cudaSetDevice(rt_.device(r)));
        cudaStream_t s = rt_.stream(r);
        ModelState& st = rt_.state(r);
        step_copy(in_dev_[std::size_t(r)], in_mapped_, sizeof(StepInDev), s);
        step_prepare_single_slot(in_dev_[std::size_t(r)], st.gdn_control(),
                                 configs_dev_[std::size_t(r)], config_dev_[std::size_t(r)],
                                 (r == 0 && use_slot_dists) ? slot_dists_ : nullptr,
                                 (r == 0 && use_slot_dists) ? dists_ : nullptr, s);
        io[std::size_t(r)].T               = T;
        io[std::size_t(r)].tokens          = in_dev_[std::size_t(r)]->tokens;
        io[std::size_t(r)].positions       = in_dev_[std::size_t(r)]->positions;
        io[std::size_t(r)].pass            = T == 1 ? Pass::Decode : Pass::Verify;
        io[std::size_t(r)].single_slot     = &in_dev_[std::size_t(r)]->slot;
        io[std::size_t(r)].page_table      = {rt_.paged_mode() ? st.page_table_base() : nullptr, nullptr,
                                              &in_dev_[std::size_t(r)]->slot, st.num_pages()};
        io[std::size_t(r)].rope.rope_delta = &in_dev_[std::size_t(r)]->rope_delta;
        io[std::size_t(r)].loop_passes      = loop4hc_active ? 0 : 1;
        io[std::size_t(r)].hccascade_active = rt_.has_hccascade() && loop4hc_active;
        io[std::size_t(r)].tree            = (mtp_tree_ && T > 1) ? &in_dev_[std::size_t(r)]->tree : nullptr;
        rt_.forward(r).embed(io[std::size_t(r)], s);
    }
    run_all_layers_tp2(rt_.forward(0), rt_.forward(1), io[0], io[1], s0, s1, rt_.device(0),
                       rt_.device(1));
    // Tail: final mixer, lm_head, distributed top-K/argmax (or full gather when diagnostics on).
    const int32_t half = dims::kVocab / 2;
    Workspace& ws0     = rt_.ws(0);
    Workspace& ws1     = rt_.ws(1);
    ModelState& st0    = rt_.state(0);
    k::P2pComm* comm   = rt_.comm();
    bool transition_done = false;
    if (!logit_diagnostics_) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        rt_.forward(0).final_mixer(rt_.weights(0).mixer(), ws0.X, T, ws0.mix, s0);
        rt_.forward(0).lm_head(ws0.mix, T, ws0.logits_shard, s0);
        CUDA_CHECK(cudaSetDevice(rt_.device(1)));
        rt_.forward(1).final_mixer(rt_.weights(1).mixer(), ws1.X, T, ws1.mix, s1);
        rt_.forward(1).lm_head(ws1.mix, T, ws1.logits_shard, s1);
        if (raw_greedy) {
            step_greedy_shard_argmax_push(ws1.logits_shard, T, half, half, scratch_[1],
                                          comm->logit_topk_recv(0), comm->logit_topk_flag(0),
                                          comm->logit_topk_seq(1), s1);
        } else if (T == 1) {
            k::sample_shard_topk_push(ws1.logits_shard, 1, half, half, dims::kVocab, config_dev_[1],
                                      nullptr, nullptr, nullptr, 0, ws1.sample_ws,
                                      ws1.sample_ws_bytes, comm->logit_topk_recv(0),
                                      comm->logit_topk_flag(0), comm->logit_topk_seq(1), s1);
        } else {
            k::sample_shard_topk_push(ws1.logits_shard, T, half, half, dims::kVocab, config_dev_[1],
                                      nullptr, in_dev_[1]->drafts, &in_dev_[1]->k, T - 1,
                                      ws1.accept_ws, ws1.accept_ws_bytes, comm->logit_topk_recv(0),
                                      comm->logit_topk_flag(0), comm->logit_topk_seq(1), s1,
                                      io[1].tree);
        }
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        if (T == 1) {
            if (raw_greedy) {
                step_greedy_decode_1_tp2(ws0.logits_shard, half, in_dev_[0], out_dev_[0],
                                         scratch_[0], config_dev_[0], draft && mtp_,
                                         comm->logit_topk_recv(0), comm->logit_topk_flag(0),
                                         comm->logit_topk_seq(0), s0);
                transition_done = draft && mtp_;
            } else {
                k::sample_tp2(ws0.logits_shard, 1, half, dims::kVocab, config_dev_[0],
                              in_dev_[0]->positions, k::kSamplePurposeDecode,
                              out_dev_[0]->licensed, ws0.sample_ws, ws0.sample_ws_bytes,
                              comm->logit_topk_recv(0), comm->logit_topk_flag(0),
                              comm->logit_topk_seq(0), s0);
                step_finish_single(in_dev_[0], out_dev_[0], s0);
            }
        } else {
            if (raw_greedy) {
                step_greedy_verify_accept_tp2(ws0.logits_shard, T, half, in_dev_[0], out_dev_[0],
                                              scratch_[0], st0.gdn_control(), config_dev_[0],
                                              draft && mtp_ && !mtp_tree_, comm->logit_topk_recv(0),
                                              comm->logit_topk_flag(0), comm->logit_topk_seq(0),
                                              s0);
                transition_done = draft && mtp_ && !mtp_tree_;
            } else {
                CUDA_CHECK(cudaMemcpyAsync(&out_dev_[0]->length, &in_dev_[0]->length,
                                           sizeof(int32_t), cudaMemcpyDeviceToDevice, s0));
                k::speculative_accept_tp2(
                    ws0.logits_shard, in_dev_[0]->drafts, &in_dev_[0]->k, T - 1, half, dims::kVocab,
                    config_dev_[0], &out_dev_[0]->length, &out_dev_[0]->anchor,
                    out_dev_[0]->licensed, &out_dev_[0]->licensed_count, &out_dev_[0]->accepted,
                    ws0.accept_ws, ws0.accept_ws_bytes, comm->logit_topk_recv(0),
                    comm->logit_topk_flag(0), comm->logit_topk_seq(0), s0, dists_->next,
                    &in_dev_[0]->draft_kind, io[0].tree,
                    mtp_tree_ ? out_dev_[0]->winning_path : nullptr);
                step_set_gdn_commit(out_dev_[0], st0.gdn_control(), s0);
            }
        }
    } else {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        rt_.forward(0).final_mixer(rt_.weights(0).mixer(), ws0.X, T, ws0.mix, s0);
        rt_.forward(0).lm_head(ws0.mix, T, T == 1 ? ws0.logits : ws0.logits_shard, s0);
        CUDA_CHECK(cudaSetDevice(rt_.device(1)));
        rt_.forward(1).final_mixer(rt_.weights(1).mixer(), ws1.X, T, ws1.mix, s1);
        rt_.forward(1).lm_head(ws1.mix, T, ws1.logits_shard, s1);
        comm->gather_logits_hi_f32(1, T, half, half, dims::kVocab, ws1.logits_shard, ws0.logits,
                                   s1);
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        comm->gather_logits_hi_f32(0, T, half, half, dims::kVocab,
                                   T == 1 ? nullptr : ws0.logits_shard, ws0.logits, s0);
        step_logit_gaps(ws0.logits, T, out_dev_[0], s0);
        if (T == 1) {
            if (raw_greedy) {
                step_greedy_decode_1(ws0.logits, dims::kVocab, in_dev_[0], out_dev_[0], scratch_[0],
                                     config_dev_[0], draft && mtp_, s0);
                transition_done = draft && mtp_;
            } else {
                k::sample(ws0.logits, 1, dims::kVocab, config_dev_[0], in_dev_[0]->positions,
                          k::kSamplePurposeDecode, out_dev_[0]->licensed, ws0.sample_ws,
                          ws0.sample_ws_bytes, s0);
                step_finish_single(in_dev_[0], out_dev_[0], s0);
            }
        } else {
            if (raw_greedy) {
                step_greedy_verify_accept(ws0.logits, T, dims::kVocab, in_dev_[0], out_dev_[0],
                                          scratch_[0], st0.gdn_control(), config_dev_[0],
                                          draft && mtp_ && !mtp_tree_, s0);
                transition_done = draft && mtp_ && !mtp_tree_;
            } else {
                CUDA_CHECK(cudaMemcpyAsync(&out_dev_[0]->length, &in_dev_[0]->length,
                                           sizeof(int32_t), cudaMemcpyDeviceToDevice, s0));
                k::speculative_accept(out_dev_[0]->target, ws0.logits, in_dev_[0]->drafts,
                                      &in_dev_[0]->k, T - 1, dims::kVocab, config_dev_[0],
                                      &out_dev_[0]->length, &out_dev_[0]->anchor,
                                      out_dev_[0]->licensed, &out_dev_[0]->licensed_count,
                                      &out_dev_[0]->accepted, ws0.accept_ws, ws0.accept_ws_bytes,
                                      s0, dists_->next, &in_dev_[0]->draft_kind, io[0].tree,
                                      mtp_tree_ ? out_dev_[0]->winning_path : nullptr);
                step_set_gdn_commit(out_dev_[0], st0.gdn_control(), s0);
            }
        }
    }
    const bool rank1_needs_out = (T > 1 || dflash_ || !raw_greedy);
    if (rank1_needs_out) {
        comm->send_bytes_from_rank0(0, out_dev_[0], out_dev_[1], sizeof(StepOutDev), s0);
        CUDA_CHECK(cudaSetDevice(rt_.device(1)));
        comm->send_bytes_from_rank0(1, nullptr, nullptr, sizeof(StepOutDev), s1);
        if (!raw_greedy) step_sync_token_counts(out_dev_[1], config_dev_[1], s1);
    }
    if (T > 1) {
        const int32_t fold_layers = loop4hc_active ? st0.num_gdn_layers() : dims::kGdnLayers;
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        const int8_t* wpath0 = mtp_tree_ ? out_dev_[0]->winning_path : nullptr;
        k::gdn_fold(st0.gdn_pool(), st0.gdn_records(), st0.gdn_control(), T, s0, 0, fold_layers,
                    wpath0);
        k::ple_fold(st0.ple_conv_state_base(), ws0.c_record, &out_dev_[0]->licensed_count, T, s0,
                    &in_dev_[0]->slot, wpath0);
        if (mtp_tree_) {
            rt_.forward(0).fold_qsa_tree(&in_dev_[0]->positions[0], wpath0,
                                         &out_dev_[0]->licensed_count, io[0].page_table,
                                         io[0].rope, s0, loop4hc_active);
        }
        CUDA_CHECK(cudaSetDevice(rt_.device(1)));
        ModelState& st1 = rt_.state(1);
        const int8_t* wpath1 = mtp_tree_ ? out_dev_[1]->winning_path : nullptr;
        step_set_gdn_commit(out_dev_[1], st1.gdn_control(), s1);
        k::gdn_fold(st1.gdn_pool(), st1.gdn_records(), st1.gdn_control(), T, s1, 0, fold_layers,
                    wpath1);
        k::ple_fold(st1.ple_conv_state_base(), ws1.c_record, &out_dev_[1]->licensed_count, T, s1,
                    &in_dev_[1]->slot, wpath1);
        if (mtp_tree_) {
            rt_.forward(1).fold_qsa_tree(&in_dev_[1]->positions[0], wpath1,
                                         &out_dev_[1]->licensed_count, io[1].page_table,
                                         io[1].rope, s1, loop4hc_active);
        }
    }
    if (dflash_) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        rt_.forward(0).dflash_context_materialize(T, &in_dev_[0]->positions[0],
                                                  &out_dev_[0]->licensed_count, 0, s0, 0,
                                                  &in_dev_[0]->slot);
        CUDA_CHECK(cudaSetDevice(rt_.device(1)));
        rt_.forward(1).dflash_context_materialize(T, &in_dev_[1]->positions[0],
                                                  &out_dev_[1]->licensed_count, 0, s1, 0,
                                                  &in_dev_[1]->slot);
        if (draft) {
            const bool two_hop = (rt_.options().dflash_hops == 2);
            constexpr int32_t S = k::kDflashDraftSlots;
            std::thread t1([&] {
                CUDA_CHECK(cudaSetDevice(rt_.device(1)));
                rt_.forward(1).dflash_draft_block(
                    &out_dev_[1]->anchor, &in_dev_[1]->positions[0], &out_dev_[1]->licensed_count,
                    &in_dev_[1]->seq, config_dev_[1], nullptr, nullptr,
                    rt_.options().dflash_use_draft_head, s1, &in_dev_[1]->slot, 0);
                if (two_hop) {
                    rt_.comm()->send_bytes_from_rank0(1, nullptr, nullptr, sizeof(int32_t), s1);
                    rt_.forward(1).dflash_draft_block(
                        &out_dev_[1]->mtp_drafts[S - 1], &in_dev_[1]->positions[0],
                        &out_dev_[1]->licensed_count, &in_dev_[1]->seq, config_dev_[1], nullptr,
                        nullptr, rt_.options().dflash_use_draft_head, s1, &in_dev_[1]->slot, S);
                }
            });
            CUDA_CHECK(cudaSetDevice(rt_.device(0)));
            rt_.forward(0).dflash_draft_block(&out_dev_[0]->anchor, &in_dev_[0]->positions[0],
                                              &out_dev_[0]->licensed_count, &in_dev_[0]->seq,
                                              config_dev_[0], out_dev_[0]->mtp_drafts, dists_->next,
                                              rt_.options().dflash_use_draft_head, s0,
                                              &in_dev_[0]->slot, 0);
            if (two_hop) {
                rt_.comm()->send_bytes_from_rank0(0, &out_dev_[0]->mtp_drafts[S - 1],
                                                  &out_dev_[1]->mtp_drafts[S - 1], sizeof(int32_t),
                                                  s0);
                rt_.forward(0).dflash_draft_block(
                    &out_dev_[0]->mtp_drafts[S - 1], &in_dev_[0]->positions[0],
                    &out_dev_[0]->licensed_count, &in_dev_[0]->seq, config_dev_[0],
                    out_dev_[0]->mtp_drafts + S, dists_->next + S,
                    rt_.options().dflash_use_draft_head, s0, &in_dev_[0]->slot, S);
            }
            if (use_slot_dists) step_save_slot_dists(in_dev_[0], dists_, slot_dists_, s0);
            t1.join();
        }
    } else if (draft && mtp_) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        if (mtp_tree_) {
            enqueue_mtp_tree_rank0(T, ws0.X, s0);
        } else {
            enqueue_mtp_rank0(T, ws0.X, s0, transition_done, raw_greedy);
            if (use_slot_dists) step_save_slot_dists(in_dev_[0], dists_, slot_dists_, s0);
        }
    }
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));
    step_copy(out_mapped_, out_dev_[0], sizeof(StepOutDev), s0);
}

void StepRunner::enqueue_batched_rank0(int32_t B, cudaStream_t s, bool loop4hc_active) {
    Forward& fwd   = rt_.forward(0);
    Workspace& ws  = rt_.ws(0);
    ModelState& st = rt_.state(0);
    const bool tp2 = rt_.tp_size() == 2;
    step_copy(batched_in_dev_[0], batched_in_mapped_, sizeof(BatchedStepInDev), s);
    StepIo io;
    io.T                = B;
    io.tokens           = batched_in_dev_[0]->tokens;
    io.positions        = batched_in_dev_[0]->positions;
    io.pass             = Pass::BatchedDecode;
    io.slot_ids         = batched_in_dev_[0]->slot_ids;
    io.page_table       = {rt_.paged_mode() ? st.page_table_base() : nullptr,
                           batched_in_dev_[0]->slot_ids, nullptr, st.num_pages()};
    io.rope.rope_deltas = batched_in_dev_[0]->rope_deltas;
    io.loop_passes      = loop4hc_active ? 0 : 1;
    io.hccascade_active = rt_.has_hccascade() && loop4hc_active;
    fwd.embed(io, s);
    fwd.run_all_layers(io, s);
    fwd.final_mixer(rt_.weights(0).mixer(), ws.X, B, ws.mix, s);
    if (tp2) {
        const int32_t half = dims::kVocab / 2;
        k::P2pComm* comm   = rt_.comm();
        fwd.lm_head(ws.mix, B, ws.logits_shard, s);
        k::sample_batched_tp2(ws.logits_shard, B, half, dims::kVocab, configs_dev_[0],
                              batched_in_dev_[0]->slot_ids, batched_in_dev_[0]->positions,
                              k::kSamplePurposeDecode, batched_out_dev_[0]->sampled, ws.sample_ws,
                              ws.sample_ws_bytes, comm->logit_topk_recv(0),
                              comm->logit_topk_flag(0), comm->logit_topk_seq(0), s);
        comm->send_bytes_from_rank0(0, batched_out_dev_[0], batched_out_dev_[1],
                                    sizeof(BatchedStepOutDev), s);
    } else {
        fwd.lm_head(ws.mix, B, ws.logits, s);
        k::sample_batched(ws.logits, B, dims::kVocab, configs_dev_[0], batched_in_dev_[0]->slot_ids,
                          batched_in_dev_[0]->positions, k::kSamplePurposeDecode,
                          batched_out_dev_[0]->sampled, ws.sample_ws, ws.sample_ws_bytes, s);
    }
    if (dflash_) {
        fwd.dflash_context_materialize_batched(B, batched_in_dev_[0]->positions,
                                               batched_in_dev_[0]->slot_ids, s);
    } else if (mtp_) {
        StepIo mio = io;
        mio.tokens = batched_out_dev_[0]->sampled;
        fwd.mtp_layer_kv_prep(ws.X, mio, s);
    }
    step_copy(batched_out_mapped_, batched_out_dev_[0], sizeof(BatchedStepOutDev), s);
}

void StepRunner::enqueue_batched_rank1(int32_t B, cudaStream_t s, bool loop4hc_active) {
    Forward& fwd   = rt_.forward(1);
    Workspace& ws  = rt_.ws(1);
    ModelState& st = rt_.state(1);
    step_copy(batched_in_dev_[1], batched_in_mapped_, sizeof(BatchedStepInDev), s);
    StepIo io;
    io.T                = B;
    io.tokens           = batched_in_dev_[1]->tokens;
    io.positions        = batched_in_dev_[1]->positions;
    io.pass             = Pass::BatchedDecode;
    io.slot_ids         = batched_in_dev_[1]->slot_ids;
    io.page_table       = {rt_.paged_mode() ? st.page_table_base() : nullptr,
                           batched_in_dev_[1]->slot_ids, nullptr, st.num_pages()};
    io.rope.rope_deltas = batched_in_dev_[1]->rope_deltas;
    io.loop_passes      = loop4hc_active ? 0 : 1;
    io.hccascade_active = rt_.has_hccascade() && loop4hc_active;
    fwd.embed(io, s);
    fwd.run_all_layers(io, s);
    fwd.final_mixer(rt_.weights(1).mixer(), ws.X, B, ws.mix, s);
    const int32_t half = dims::kVocab / 2;
    k::P2pComm* comm   = rt_.comm();
    fwd.lm_head(ws.mix, B, ws.logits_shard, s);
    k::sample_shard_topk_push(ws.logits_shard, B, half, half, dims::kVocab, configs_dev_[1],
                              batched_in_dev_[1]->slot_ids, nullptr, nullptr, 0, ws.sample_ws,
                              ws.sample_ws_bytes, comm->logit_topk_recv(0),
                              comm->logit_topk_flag(0), comm->logit_topk_seq(1), s);
    comm->send_bytes_from_rank0(1, nullptr, nullptr, sizeof(BatchedStepOutDev), s);
    step_batched_sync_token_counts(batched_in_dev_[1], batched_out_dev_[1], B, configs_dev_[1], s);
    if (dflash_) {
        fwd.dflash_context_materialize_batched(B, batched_in_dev_[1]->positions,
                                               batched_in_dev_[1]->slot_ids, s);
    }
}

void StepRunner::enqueue_batched_tp2_eager(int32_t B, bool loop4hc_active) {
    cudaStream_t s0 = rt_.stream(0);
    cudaStream_t s1 = rt_.stream(1);
    std::array<StepIo, 2> io{};
    for (int r = 0; r < 2; ++r) {
        CUDA_CHECK(cudaSetDevice(rt_.device(r)));
        cudaStream_t s = rt_.stream(r);
        ModelState& st = rt_.state(r);
        step_copy(batched_in_dev_[std::size_t(r)], batched_in_mapped_, sizeof(BatchedStepInDev), s);
        io[std::size_t(r)].T                = B;
        io[std::size_t(r)].tokens           = batched_in_dev_[std::size_t(r)]->tokens;
        io[std::size_t(r)].positions        = batched_in_dev_[std::size_t(r)]->positions;
        io[std::size_t(r)].pass             = Pass::BatchedDecode;
        io[std::size_t(r)].slot_ids         = batched_in_dev_[std::size_t(r)]->slot_ids;
        io[std::size_t(r)].page_table       = {rt_.paged_mode() ? st.page_table_base() : nullptr,
                                               batched_in_dev_[std::size_t(r)]->slot_ids, nullptr,
                                               st.num_pages()};
        io[std::size_t(r)].rope.rope_deltas = batched_in_dev_[std::size_t(r)]->rope_deltas;
        io[std::size_t(r)].loop_passes      = loop4hc_active ? 0 : 1;
        io[std::size_t(r)].hccascade_active = rt_.has_hccascade() && loop4hc_active;
        rt_.forward(r).embed(io[std::size_t(r)], s);
    }
    run_all_layers_tp2(rt_.forward(0), rt_.forward(1), io[0], io[1], s0, s1, rt_.device(0),
                       rt_.device(1));
    const int32_t half = dims::kVocab / 2;
    Workspace& ws0     = rt_.ws(0);
    Workspace& ws1     = rt_.ws(1);
    k::P2pComm* comm   = rt_.comm();
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));
    rt_.forward(0).final_mixer(rt_.weights(0).mixer(), ws0.X, B, ws0.mix, s0);
    rt_.forward(0).lm_head(ws0.mix, B, ws0.logits_shard, s0);
    CUDA_CHECK(cudaSetDevice(rt_.device(1)));
    rt_.forward(1).final_mixer(rt_.weights(1).mixer(), ws1.X, B, ws1.mix, s1);
    rt_.forward(1).lm_head(ws1.mix, B, ws1.logits_shard, s1);
    k::sample_shard_topk_push(ws1.logits_shard, B, half, half, dims::kVocab, configs_dev_[1],
                              batched_in_dev_[1]->slot_ids, nullptr, nullptr, 0, ws1.sample_ws,
                              ws1.sample_ws_bytes, comm->logit_topk_recv(0),
                              comm->logit_topk_flag(0), comm->logit_topk_seq(1), s1);
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));
    k::sample_batched_tp2(ws0.logits_shard, B, half, dims::kVocab, configs_dev_[0],
                          batched_in_dev_[0]->slot_ids, batched_in_dev_[0]->positions,
                          k::kSamplePurposeDecode, batched_out_dev_[0]->sampled, ws0.sample_ws,
                          ws0.sample_ws_bytes, comm->logit_topk_recv(0), comm->logit_topk_flag(0),
                          comm->logit_topk_seq(0), s0);
    comm->send_bytes_from_rank0(0, batched_out_dev_[0], batched_out_dev_[1],
                                sizeof(BatchedStepOutDev), s0);
    CUDA_CHECK(cudaSetDevice(rt_.device(1)));
    comm->send_bytes_from_rank0(1, nullptr, nullptr, sizeof(BatchedStepOutDev), s1);
    step_batched_sync_token_counts(batched_in_dev_[1], batched_out_dev_[1], B, configs_dev_[1], s1);
    if (dflash_) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        rt_.forward(0).dflash_context_materialize_batched(B, batched_in_dev_[0]->positions,
                                                          batched_in_dev_[0]->slot_ids, s0);
        CUDA_CHECK(cudaSetDevice(rt_.device(1)));
        rt_.forward(1).dflash_context_materialize_batched(B, batched_in_dev_[1]->positions,
                                                          batched_in_dev_[1]->slot_ids, s1);
    } else if (mtp_) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        StepIo mio0 = io[0];
        mio0.tokens = batched_out_dev_[0]->sampled;
        rt_.forward(0).mtp_layer_kv_prep(ws0.X, mio0, s0);
    }
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));
    step_copy(batched_out_mapped_, batched_out_dev_[0], sizeof(BatchedStepOutDev), s0);
}

StepResult StepRunner::finish(double seconds, bool draft, int32_t slot) {
    StepResult r;
    r.count    = out_host_->licensed_count;
    r.accepted = out_host_->accepted;
    if (r.count < 1 || r.count > kStepMaxTokens) {
        throw std::runtime_error("step produced an invalid token count");
    }
    std::memcpy(r.licensed, out_host_->licensed, sizeof(int32_t) * std::size_t(r.count));
    if (mtp_tree_) {
        if (draft && out_host_->next_tree.active && out_host_->next_tree.num_nodes > 1) {
            r.next_tree = out_host_->next_tree;
            r.mtp_count = std::min<int32_t>(out_host_->next_tree.num_nodes - 1, kStepMaxTokens - 1);
            std::memcpy(r.mtp_drafts, out_host_->mtp_drafts,
                        sizeof(int32_t) * std::size_t(r.mtp_count));
        } else {
            r.next_tree.active = 0;
            r.mtp_count        = 0;
        }
    } else {
        const int32_t max_d =
            dflash_ ? (rt_.options().dflash_hops * k::kDflashDraftSlots) : rt_.options().mtp_drafts;
        r.mtp_count = draft ? max_d : 0;
        if (draft) {
            std::memcpy(r.mtp_drafts, out_host_->mtp_drafts,
                        sizeof(int32_t) * std::size_t(max_d));
        }
    }
    if (logit_diagnostics_) {
        std::memcpy(r.target_gap, out_host_->target_gap, sizeof(float) * std::size_t(r.count));
    }
    r.seconds = seconds;
    last_mtp_count_[std::size_t(slot)] = r.mtp_count;
    last_mtp_[std::size_t(slot)].fill(0);
    if (r.mtp_count > 0) {
        std::copy_n(r.mtp_drafts, r.mtp_count, last_mtp_[std::size_t(slot)].begin());
    }
    return r;
}

StepResult StepRunner::first_token(int32_t length, int32_t slot) {
    check_slot(slot);
    const int32_t rows = rt_.last_rows(slot);
    if (rows <= 0) throw std::logic_error("first_token: no prefill rows");
    const bool tp2            = rt_.tp_size() == 2;
    const bool raw_greedy     = slot_raw_greedy_[std::size_t(slot)];
    const bool use_slot_dists = (mtp_ || dflash_) && max_parallel_ > 1;
    const auto t0             = std::chrono::steady_clock::now();

    for (int r = 0; r < rt_.tp_size(); ++r) {
        CUDA_CHECK(cudaSetDevice(rt_.device(r)));
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream(r)));
    }
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));

    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->positions[0] = rt_.position(slot) - 1;
    in_host_->length       = length;
    in_host_->seq          = rt_.next_seq();
    in_host_->slot         = slot;
    in_host_->rope_delta   = rt_.mrope_pos_delta(slot);

    cudaStream_t s0  = rt_.stream(0);
    Workspace& ws0   = rt_.ws(0);
    Forward& fwd0    = rt_.forward(0);
    step_copy(in_dev_[0], in_mapped_, sizeof(StepInDev), s0);
    step_prepare_single_slot(in_dev_[0], rt_.state(0).gdn_control(), configs_dev_[0],
                             config_dev_[0], nullptr, nullptr, s0);
    const float* x_last0 = ws0.X + std::size_t(rows - 1) * dims::kStreamHidden;
    fwd0.final_mixer(rt_.weights(0).mixer(), x_last0, 1, ws0.mix, s0);

    if (tp2 && !logit_diagnostics_) {
        const int32_t half = dims::kVocab / 2;
        k::P2pComm* comm   = rt_.comm();
        fwd0.lm_head(ws0.mix, 1, ws0.logits_shard, s0);
        CUDA_CHECK(cudaSetDevice(rt_.device(1)));
        cudaStream_t s1 = rt_.stream(1);
        Workspace& ws1  = rt_.ws(1);
        Forward& fwd1   = rt_.forward(1);
        step_copy(in_dev_[1], in_mapped_, sizeof(StepInDev), s1);
        step_prepare_single_slot(in_dev_[1], rt_.state(1).gdn_control(), configs_dev_[1],
                                 config_dev_[1], nullptr, nullptr, s1);
        const float* x_last1 = ws1.X + std::size_t(rows - 1) * dims::kStreamHidden;
        fwd1.final_mixer(rt_.weights(1).mixer(), x_last1, 1, ws1.mix, s1);
        fwd1.lm_head(ws1.mix, 1, ws1.logits_shard, s1);
        k::sample_shard_topk_push(ws1.logits_shard, 1, half, half, dims::kVocab, config_dev_[1],
                                  nullptr, nullptr, nullptr, 0, ws1.sample_ws, ws1.sample_ws_bytes,
                                  comm->logit_topk_recv(0), comm->logit_topk_flag(0),
                                  comm->logit_topk_seq(1), s1);
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        k::sample_tp2(ws0.logits_shard, 1, half, dims::kVocab, config_dev_[0],
                      in_dev_[0]->positions, k::kSamplePurposePrefill, out_dev_[0]->licensed,
                      ws0.sample_ws, ws0.sample_ws_bytes, comm->logit_topk_recv(0),
                      comm->logit_topk_flag(0), comm->logit_topk_seq(0), s0);
        step_finish_single(in_dev_[0], out_dev_[0], s0);
        comm->send_bytes_from_rank0(0, out_dev_[0], out_dev_[1], sizeof(StepOutDev), s0);
        CUDA_CHECK(cudaSetDevice(rt_.device(1)));
        comm->send_bytes_from_rank0(1, nullptr, nullptr, sizeof(StepOutDev), s1);
        step_sync_token_counts(out_dev_[1], config_dev_[1], s1);
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
    } else {
        fwd0.lm_head(ws0.mix, 1, ws0.logits, s0);
        if (tp2) {
            const int32_t half = dims::kVocab / 2;
            CUDA_CHECK(cudaSetDevice(rt_.device(1)));
            cudaStream_t s1 = rt_.stream(1);
            Workspace& ws1  = rt_.ws(1);
            Forward& fwd1   = rt_.forward(1);
            step_copy(in_dev_[1], in_mapped_, sizeof(StepInDev), s1);
            step_prepare_single_slot(in_dev_[1], rt_.state(1).gdn_control(), configs_dev_[1],
                                     config_dev_[1], nullptr, nullptr, s1);
            const float* x_last1 = ws1.X + std::size_t(rows - 1) * dims::kStreamHidden;
            fwd1.final_mixer(rt_.weights(1).mixer(), x_last1, 1, ws1.mix, s1);
            fwd1.lm_head(ws1.mix, 1, ws1.logits_shard, s1);
            rt_.comm()->gather_logits_hi_f32(1, 1, half, half, dims::kVocab, ws1.logits_shard,
                                             ws0.logits, s1);
            CUDA_CHECK(cudaSetDevice(rt_.device(0)));
            rt_.comm()->gather_logits_hi_f32(0, 1, half, half, dims::kVocab, nullptr, ws0.logits,
                                             s0);
        }
        if (logit_diagnostics_) step_logit_gaps(ws0.logits, 1, out_dev_[0], s0);
        k::sample(ws0.logits, 1, dims::kVocab, config_dev_[0], in_dev_[0]->positions,
                  k::kSamplePurposePrefill, out_dev_[0]->licensed, ws0.sample_ws,
                  ws0.sample_ws_bytes, s0);
        step_finish_single(in_dev_[0], out_dev_[0], s0);
        if (tp2) {
            rt_.comm()->send_bytes_from_rank0(0, out_dev_[0], out_dev_[1], sizeof(StepOutDev), s0);
            CUDA_CHECK(cudaSetDevice(rt_.device(1)));
            cudaStream_t s1 = rt_.stream(1);
            rt_.comm()->send_bytes_from_rank0(1, nullptr, nullptr, sizeof(StepOutDev), s1);
            step_sync_token_counts(out_dev_[1], config_dev_[1], s1);
            CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        }
    }
    const int32_t pos       = rt_.position(slot);
    const int32_t mtp_margin =
        mtp_tree_ ? (rt_.options().mtp_tree_width * rt_.options().mtp_tree_depth)
                  : rt_.options().mtp_drafts;
    const bool draft_mtp    = mtp_ && rt_.options().max_context - pos >= mtp_margin;
    const bool draft_dflash = dflash_ && rt_.options().max_context - pos >= 1;
    const bool draft        = draft_mtp || draft_dflash;
    if (draft_dflash) {
        rt_.sync_dflash_supplement(s0, slot);
        const bool two_hop = (rt_.options().dflash_hops == 2);
        constexpr int32_t S = k::kDflashDraftSlots;
        if (tp2) {
            std::thread t1([&] {
                CUDA_CHECK(cudaSetDevice(rt_.device(1)));
                cudaStream_t s1 = rt_.stream(1);
                rt_.forward(1).dflash_draft_block(&out_dev_[1]->anchor, &in_dev_[1]->length,
                                                  nullptr, &in_dev_[1]->seq, config_dev_[1],
                                                  nullptr, nullptr,
                                                  rt_.options().dflash_use_draft_head, s1,
                                                  &in_dev_[1]->slot, 0);
                if (two_hop) {
                    rt_.comm()->send_bytes_from_rank0(1, nullptr, nullptr, sizeof(int32_t), s1);
                    rt_.forward(1).dflash_draft_block(
                        &out_dev_[1]->mtp_drafts[S - 1], &in_dev_[1]->length, nullptr,
                        &in_dev_[1]->seq, config_dev_[1], nullptr, nullptr,
                        rt_.options().dflash_use_draft_head, s1, &in_dev_[1]->slot, S);
                }
            });
            CUDA_CHECK(cudaSetDevice(rt_.device(0)));
            fwd0.dflash_draft_block(&out_dev_[0]->anchor, &in_dev_[0]->length, nullptr,
                                    &in_dev_[0]->seq, config_dev_[0], out_dev_[0]->mtp_drafts,
                                    dists_->next, rt_.options().dflash_use_draft_head, s0,
                                    &in_dev_[0]->slot, 0);
            if (two_hop) {
                rt_.comm()->send_bytes_from_rank0(0, &out_dev_[0]->mtp_drafts[S - 1],
                                                  &out_dev_[1]->mtp_drafts[S - 1], sizeof(int32_t),
                                                  s0);
                fwd0.dflash_draft_block(&out_dev_[0]->mtp_drafts[S - 1], &in_dev_[0]->length,
                                        nullptr, &in_dev_[0]->seq, config_dev_[0],
                                        out_dev_[0]->mtp_drafts + S, dists_->next + S,
                                        rt_.options().dflash_use_draft_head, s0, &in_dev_[0]->slot,
                                        S);
            }
            if (use_slot_dists) step_save_slot_dists(in_dev_[0], dists_, slot_dists_, s0);
            t1.join();
        } else {
            fwd0.dflash_draft_block(&out_dev_[0]->anchor, &in_dev_[0]->length, nullptr,
                                    &in_dev_[0]->seq, config_dev_[0], out_dev_[0]->mtp_drafts,
                                    dists_->next, rt_.options().dflash_use_draft_head, s0,
                                    &in_dev_[0]->slot, 0);
            if (two_hop) {
                fwd0.dflash_draft_block(&out_dev_[0]->mtp_drafts[S - 1], &in_dev_[0]->length,
                                        nullptr, &in_dev_[0]->seq, config_dev_[0],
                                        out_dev_[0]->mtp_drafts + S, dists_->next + S,
                                        rt_.options().dflash_use_draft_head, s0, &in_dev_[0]->slot,
                                        S);
            }
            if (use_slot_dists) step_save_slot_dists(in_dev_[0], dists_, slot_dists_, s0);
        }
    } else if (draft_mtp) {
        CUDA_CHECK(cudaMemcpyAsync(x_ar_[0], x_last0, sizeof(float) * dims::kStreamHidden,
                                   cudaMemcpyDeviceToDevice, s0));
        if (mtp_tree_) {
            enqueue_mtp_tree_rank0(1, x_ar_[0], s0);
        } else {
            enqueue_mtp_rank0(1, x_ar_[0], s0, /*transition_done=*/false, raw_greedy);
            if (use_slot_dists) step_save_slot_dists(in_dev_[0], dists_, slot_dists_, s0);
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
    return finish(secs, draft, slot);
}

StepResult StepRunner::step(int32_t anchor, std::span<const int32_t> drafts, bool mtp_drafts,
                            int32_t slot, bool loop4hc_active, const TreeSpecDev* tree) {
    check_slot(slot);
    ensure_paged_mode_graphs();
    const int32_t k = int32_t(drafts.size());
    const int32_t T = k + 1;
    if (T > dims::kMaxGraphWidth) throw std::invalid_argument("step: too many drafts");
    const int32_t p0 = rt_.position(slot);
    if (T > rt_.options().max_context - p0) {
        throw std::length_error("step exceeds the context capacity");
    }
    const bool effective_loop = (rt_.has_loop4hc() || rt_.has_hccascade()) && loop4hc_active;
    if (effective_loop && rt_.loop4hc_needs_sync(slot)) {
        rt_.sync_loop4hc_extra_passes(slot);
    }
    const int l_idx          = effective_loop ? 1 : 0;
    const int32_t mtp_margin =
        mtp_tree_ ? (rt_.options().mtp_tree_width * rt_.options().mtp_tree_depth)
                  : rt_.options().mtp_drafts;
    const bool draft      = (mtp_ && rt_.options().max_context - p0 - T >= mtp_margin) ||
                            (dflash_ && rt_.options().max_context - p0 - T >= 1);
    const bool graph      = use_graphs_ && ((!mtp_ && !dflash_) || draft);
    const bool tp2        = rt_.tp_size() == 2;
    const bool raw_greedy = slot_raw_greedy_[std::size_t(slot)];
    const int g_idx       = raw_greedy ? 1 : 0;
    const uint32_t seq    = rt_.next_seq();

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
    in_host_->draft_kind = !mtp_tree_ && mtp_drafts && k > 0 &&
                           k <= last_mtp_count_[std::size_t(slot)] &&
                           std::equal(drafts.begin(), drafts.end(),
                                      last_mtp_[std::size_t(slot)].begin());
    in_host_->slot       = slot;
    in_host_->rope_delta = rt_.mrope_pos_delta(slot);
    if (mtp_tree_ && T > 1) {
        if (tree != nullptr && tree->active && tree->num_nodes == T) {
            in_host_->tree = *tree;
        } else {
            std::int8_t lin_par[kTreeMaxNodes];
            lin_par[0] = -1;
            for (int32_t j = 1; j < T; ++j) lin_par[j] = static_cast<std::int8_t>(j - 1);
            in_host_->tree = make_tree_spec_host(lin_par, T);
        }
    }

    if (graph && !graphs_[0][std::size_t(l_idx)][std::size_t(g_idx)][std::size_t(T)]) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        {
            auto& g = graphs_[0][std::size_t(l_idx)][std::size_t(g_idx)][std::size_t(T)];
            DecodeGraphDefinition def;
            def.capture(rt_.stream(0), [&] {
                enqueue_step_rank0(T, rt_.stream(0), draft, raw_greedy, effective_loop);
            });
            g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(rt_.stream(0));
            CUDA_CHECK(cudaStreamSynchronize(rt_.stream(0)));
        }
        if (tp2) {
            CUDA_CHECK(cudaSetDevice(rt_.device(1)));
            auto& g = graphs_[1][std::size_t(l_idx)][std::size_t(g_idx)][std::size_t(T)];
            DecodeGraphDefinition def;
            def.capture(rt_.stream(1), [&] {
                enqueue_step_rank1(T, rt_.stream(1), draft, raw_greedy, effective_loop);
            });
            g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(rt_.stream(1));
            CUDA_CHECK(cudaStreamSynchronize(rt_.stream(1)));
            CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    // Gather T * 2048 B of FP8 PLE rows from mmap/RAM into host-mapped pinned memory before launch.
    if (mtp_tree_ && T > 1 && in_host_->tree.active) {
        rt_.ple_store().gather_tree_tokens(in_host_->tokens, in_host_->tree.parent, T,
                                           rt_.ngram_history(slot), rt_.ple_staging_host());
    } else {
        rt_.ple_store().gather_tokens(in_host_->tokens, T, rt_.ngram_history(slot),
                                      rt_.ple_staging_host());
    }
    if (dflash_) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        rt_.note_dflash_tokens(std::span<const int32_t>(&anchor, 1), slot);
        rt_.sync_dflash_supplement(rt_.stream(0), slot);
    }
    if (graph) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        graphs_[0][std::size_t(l_idx)][std::size_t(g_idx)][std::size_t(T)]->launch(rt_.stream(0));
        if (tp2) {
            CUDA_CHECK(cudaSetDevice(rt_.device(1)));
            graphs_[1][std::size_t(l_idx)][std::size_t(g_idx)][std::size_t(T)]->launch(
                rt_.stream(1));
        }
    } else {
        if (tp2) {
            enqueue_step_tp2_eager(T, draft, raw_greedy, effective_loop);
        } else {
            CUDA_CHECK(cudaSetDevice(rt_.device(0)));
            enqueue_step_rank0(T, rt_.stream(0), draft, raw_greedy, effective_loop);
        }
    }
    for (int r = 0; r < rt_.tp_size(); ++r) {
        CUDA_CHECK(cudaSetDevice(rt_.device(r)));
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream(r)));
    }
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    StepResult r = finish(secs, draft, slot);
    int32_t processed[kStepMaxTokens];
    processed[0] = anchor;
    for (int32_t j = 0; j < r.accepted; ++j) processed[j + 1] = r.licensed[j];
    rt_.commit(std::span<const int32_t>(processed, std::size_t(r.accepted + 1)), slot);
    if (effective_loop) {
        rt_.mark_loop4hc_synced(slot);
    }
    return r;
}

BatchedStepResult StepRunner::step_batched(std::span<const BatchedSlotInput> batch,
                                           bool loop4hc_active) {
    ensure_paged_mode_graphs();
    const int32_t B = int32_t(batch.size());
    if (B < 1 || B > max_parallel_) {
        throw std::invalid_argument("step_batched: batch size out of range");
    }
    const bool effective_loop = (rt_.has_loop4hc() || rt_.has_hccascade()) && loop4hc_active;
    const int l_idx           = effective_loop ? 1 : 0;
    std::memset(batched_in_host_, 0, sizeof(BatchedStepInDev));
    for (int32_t b = 0; b < B; ++b) {
        const int32_t slot = batch[std::size_t(b)].slot;
        check_slot(slot);
        if (effective_loop && rt_.loop4hc_needs_sync(slot)) {
            rt_.sync_loop4hc_extra_passes(slot);
        }
        const int32_t pos = rt_.position(slot);
        if (pos >= rt_.options().max_context) {
            throw std::length_error("step_batched: slot exceeds context capacity");
        }
        batched_in_host_->tokens[b]      = batch[std::size_t(b)].token;
        batched_in_host_->positions[b]   = pos;
        batched_in_host_->slot_ids[b]    = slot;
        batched_in_host_->rope_deltas[b] = rt_.mrope_pos_delta(slot);
    }

    const bool tp2 = rt_.tp_size() == 2;
    if (use_graphs_ && !batched_graphs_[0][std::size_t(l_idx)][std::size_t(B)]) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        {
            auto& g = batched_graphs_[0][std::size_t(l_idx)][std::size_t(B)];
            DecodeGraphDefinition def;
            def.capture(rt_.stream(0),
                        [&] { enqueue_batched_rank0(B, rt_.stream(0), effective_loop); });
            g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(rt_.stream(0));
            CUDA_CHECK(cudaStreamSynchronize(rt_.stream(0)));
        }
        if (tp2) {
            CUDA_CHECK(cudaSetDevice(rt_.device(1)));
            auto& g = batched_graphs_[1][std::size_t(l_idx)][std::size_t(B)];
            DecodeGraphDefinition def;
            def.capture(rt_.stream(1),
                        [&] { enqueue_batched_rank1(B, rt_.stream(1), effective_loop); });
            g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(rt_.stream(1));
            CUDA_CHECK(cudaStreamSynchronize(rt_.stream(1)));
            CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    // Gather per-slot FP8 PLE rows using each slot's independent n-gram history.
    constexpr std::size_t kPleTokBytes = std::size_t(dims::kPleHeads) * dims::kPleRowBytes;
    for (int32_t b = 0; b < B; ++b) {
        const int32_t tok  = batch[std::size_t(b)].token;
        const int32_t slot = batch[std::size_t(b)].slot;
        rt_.ple_store().gather_tokens(&tok, 1, rt_.ngram_history(slot),
                                      rt_.ple_staging_host() + std::size_t(b) * kPleTokBytes);
    }

    if (use_graphs_) {
        CUDA_CHECK(cudaSetDevice(rt_.device(0)));
        batched_graphs_[0][std::size_t(l_idx)][std::size_t(B)]->launch(rt_.stream(0));
        if (tp2) {
            CUDA_CHECK(cudaSetDevice(rt_.device(1)));
            batched_graphs_[1][std::size_t(l_idx)][std::size_t(B)]->launch(rt_.stream(1));
        }
    } else {
        if (tp2) {
            enqueue_batched_tp2_eager(B, effective_loop);
        } else {
            CUDA_CHECK(cudaSetDevice(rt_.device(0)));
            enqueue_batched_rank0(B, rt_.stream(0), effective_loop);
        }
    }

    for (int r = 0; r < rt_.tp_size(); ++r) {
        CUDA_CHECK(cudaSetDevice(rt_.device(r)));
        CUDA_CHECK(cudaStreamSynchronize(rt_.stream(r)));
    }
    CUDA_CHECK(cudaSetDevice(rt_.device(0)));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    BatchedStepResult res;
    res.count   = B;
    res.seconds = secs;
    std::memcpy(res.sampled, batched_out_host_->sampled, sizeof(int32_t) * std::size_t(B));
    for (int32_t b = 0; b < B; ++b) {
        const int32_t slot = batch[std::size_t(b)].slot;
        const int32_t tok  = batch[std::size_t(b)].token;
        rt_.commit(std::span<const int32_t>(&tok, 1), slot);
        if (effective_loop) {
            rt_.mark_loop4hc_synced(slot);
        }
        if (dflash_) rt_.note_dflash_tokens(std::span<const int32_t>(&tok, 1), slot);
        last_mtp_count_[std::size_t(slot)] = 0;
        last_mtp_[std::size_t(slot)].fill(0);
    }
    return res;
}

}  // namespace qwengine::model
