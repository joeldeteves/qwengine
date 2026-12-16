#include "model/runtime.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "qwengine/types.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr int32_t kDefaultDraftVocab = 32768;

void try_set_device_flags() {
    const cudaError_t e = cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost);
    if (e == cudaErrorSetOnActiveProcess) {
        (void)cudaGetLastError();
    } else if (e != cudaSuccess) {
        throw std::runtime_error(std::string("cudaSetDeviceFlags failed: ") + cudaGetErrorString(e));
    }
}

}  // namespace

ModelRuntime::ModelRuntime(const RuntimeOptions& options) : options_(options) {
    if (options_.tp_size != 1 && options_.tp_size != 2) {
        throw std::invalid_argument("tp_size must be 1 or 2");
    }
    if (options_.max_parallel < 1 || options_.max_parallel > dims::kMaxParallel) {
        throw std::invalid_argument("max_parallel must be in [1, 8]");
    }
    if (options_.dflash_hops < 1 || options_.dflash_hops > 2) {
        throw std::invalid_argument("dflash_hops must be 1 or 2");
    }
    if (options_.mtp_drafts < 1 || options_.mtp_drafts > 7) {
        throw std::invalid_argument("mtp_drafts must be in [1, 7]");
    }
    if (options_.prefill_chunk < dims::kMaxStepTokens ||
        options_.prefill_chunk % dims::kMaxStepTokens != 0) {
        throw std::invalid_argument("prefill_chunk must be a positive multiple of " +
                                    std::to_string(dims::kMaxStepTokens));
    }
    if (options_.logit_rows < dims::kMaxStepTokens) options_.logit_rows = dims::kMaxStepTokens;

    tp_size_ = options_.tp_size;
    if (tp_size_ == 1) {
        int cur_dev = 0;
        CUDA_CHECK(cudaGetDevice(&cur_dev));
        devices_[0] = cur_dev;
        devices_[1] = cur_dev;
    } else {
        devices_ = options_.devices;
        if (devices_[0] == devices_[1]) {
            throw std::invalid_argument("TP2 requires two distinct CUDA devices");
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    config_       = ModelConfig::from_model_dir(options_.model_dir);
    if (options_.max_context > config_.max_positions) {
        throw std::invalid_argument("max_context exceeds model max_position_embeddings (" +
                                    std::to_string(config_.max_positions) + ")");
    }

    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        try_set_device_flags();
        int least_prio = 0, greatest_prio = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
        CUDA_CHECK(cudaStreamCreateWithPriority(&stream_[std::size_t(r)], cudaStreamNonBlocking,
                                                greatest_prio));
        CUDA_CHECK(cudaStreamCreateWithPriority(&bg_stream_[std::size_t(r)], cudaStreamNonBlocking,
                                                least_prio));
        const int aux_prio = std::min(least_prio, greatest_prio + 1);
        CUDA_CHECK(cudaStreamCreateWithPriority(&aux_stream_[std::size_t(r)], cudaStreamNonBlocking,
                                                aux_prio));
    }
    CUDA_CHECK(cudaSetDevice(devices_[0]));

    const bool has_dflash = !options_.dflash_dir.empty();
    if (has_dflash) options_.mtp = false;

    try {
        if (tp_size_ == 2) {
            comm_ = std::make_unique<kernels::P2pComm>(devices_, options_.prefill_chunk);
        }

        SafetensorsModel sf(options_.model_dir);
        std::optional<SafetensorsModel> experts_sf;
        if (!options_.experts_dir.empty()) {
            experts_sf.emplace(options_.experts_dir);
            spdlog::info("loading 40x256 NVFP4 routed experts from {}",
                         options_.experts_dir.string());
        }
        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
            WeightsOptions wopt;
            wopt.dense_bf16       = options_.dense_bf16;
            wopt.load_mtp_experts = options_.mtp && (r == 0);
            wopt.mtp_unsharded    = options_.mtp && (r == 0) && (tp_size_ == 2);
            wopt.read_threads     = options_.read_threads;
            wopt.tp_size          = tp_size_;
            wopt.tp_rank          = r;
            wopt.experts_model    = experts_sf ? &*experts_sf : nullptr;
            weights_[std::size_t(r)] = ModelWeights::load(sf, stream_[std::size_t(r)], wopt);
        }

        if (has_dflash) {
            for (int r = 0; r < tp_size_; ++r) {
                CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
                dflash_weights_[std::size_t(r)] = DFlashWeights::load(
                    options_.dflash_dir, stream_[std::size_t(r)], options_.dense_bf16, tp_size_, r);
            }
        }
        CUDA_CHECK(cudaSetDevice(devices_[0]));

        if (options_.load_vision && config_.vision.present &&
            VisionWeights::has_vision_tensors(sf)) {
            vision_rank_   = (tp_size_ == 2) ? 1 : 0;
            vision_device_ = devices_[std::size_t(vision_rank_)];
            CUDA_CHECK(cudaSetDevice(vision_device_));
            vision_weights_ = VisionWeights::load(
                sf, config_.vision, vision_device_, stream_[std::size_t(vision_rank_)]);
            vision_encoder_ = std::make_unique<VisionEncoder>(vision_weights_);
            CUDA_CHECK(cudaSetDevice(devices_[0]));
        }

        if (options_.mtp || (has_dflash && options_.dflash_use_draft_head)) {
            const std::filesystem::path vocab_path = options_.model_dir / "draft-vocab.bin";
            std::error_code ec;
            const auto bytes = std::filesystem::file_size(vocab_path, ec);
            std::vector<int32_t> vocab;
            if (!ec && (bytes == 32768 * sizeof(int32_t) || bytes == 49152 * sizeof(int32_t))) {
                vocab.resize(bytes / sizeof(int32_t));
                std::ifstream in(vocab_path, std::ios::binary);
                if (!in.read(reinterpret_cast<char*>(vocab.data()), std::streamsize(bytes))) {
                    throw StartupError("cannot read " + vocab_path.string());
                }
            } else {
                // Qwen4 BPE IDs 0..N-33 are ordered by merge frequency rank; append the 32 core
                // control/special tokens (248044..248075: <|endoftext|>, <|im_end|>, </think>,
                // <tool_call>, etc.).
                int32_t draft_vocab_size = kDefaultDraftVocab;
                if (has_dflash) {
                    if (const char* env = std::getenv("QWENGINE_DFLASH_DRAFT_VOCAB")) {
                        const int v = std::atoi(env);
                        if (v == 32768 || v == 49152) draft_vocab_size = v;
                    }
                }
                constexpr int32_t kSpecialBase  = 248044;
                constexpr int32_t kSpecialCount = 32;
                const int32_t bpe_count         = draft_vocab_size - kSpecialCount;
                vocab.resize(std::size_t(draft_vocab_size));
                for (int32_t i = 0; i < bpe_count; ++i) vocab[std::size_t(i)] = i;
                for (int32_t i = 0; i < kSpecialCount; ++i) {
                    vocab[std::size_t(bpe_count + i)] = kSpecialBase + i;
                }
            }
            if (tp_size_ == 2 && has_dflash) {
                const std::size_t half_v = vocab.size() / 2;
                std::vector<int32_t> vocab0(vocab.begin(), vocab.begin() + std::ptrdiff_t(half_v));
                std::vector<int32_t> vocab1(vocab.begin() + std::ptrdiff_t(half_v), vocab.end());
                CUDA_CHECK(cudaSetDevice(devices_[0]));
                weights_[0].build_draft_head(vocab0, stream_[0], &weights_[1].lm_head(),
                                             /*peer_is_lo=*/false);
                CUDA_CHECK(cudaSetDevice(devices_[1]));
                weights_[1].build_draft_head(vocab1, stream_[1], &weights_[0].lm_head(),
                                             /*peer_is_lo=*/true);
                CUDA_CHECK(cudaSetDevice(devices_[0]));
            } else {
                const Fp8Weight* lm_hi = tp_size_ == 2 ? &weights_[1].lm_head() : nullptr;
                weights_[0].build_draft_head(vocab, stream_[0], lm_hi);
            }
            if (has_dflash) {
                dflash_in_draft_vocab_.assign(dims::kVocab, 0);
                for (int32_t id : vocab) {
                    if (id >= 0 && id < dims::kVocab) dflash_in_draft_vocab_[std::size_t(id)] = 1;
                }
                dflash_supp_.resize(std::size_t(options_.max_parallel));
                for (auto& slot_supp : dflash_supp_) {
                    slot_supp.stamp.assign(dims::kVocab, 0);
                    slot_supp.epoch = 1;
                }
                dflash_supp_stage_ = std::make_unique<PinnedHostBuffer>(
                    sizeof(int32_t) * (kernels::kDflashMaxSupplement + 4));
            }
            spdlog::info("Draft head: {} draft-vocabulary rows ({:.1f} MiB {}){}", vocab.size(),
                         double(vocab.size()) * dims::kHidden * (options_.dense_bf16 ? 2.0 : 1.0) /
                             double(1 << 20),
                         options_.dense_bf16 ? "bf16" : "fp8",
                         has_dflash ? " + 512-token per-sequence supplement" : "");
        }

        bool has_loop4hc = false;
        if (!options_.loop4hc_sidecar.empty() && options_.loop4hc_passes > 1) {
            const auto sidecar_path =
                Loop4HCWeights::resolve_sidecar_path(options_.loop4hc_sidecar, options_.model_dir);
            if (!sidecar_path.empty()) {
                for (int r = 0; r < tp_size_; ++r) {
                    const int dev = devices_[std::size_t(r)];
                    CUDA_CHECK(cudaSetDevice(dev));
                    loop4hc_weights_[std::size_t(r)] = Loop4HCWeights::load(
                        sidecar_path, options_.loop4hc_passes, dev, stream_[std::size_t(r)]);
                    if (cublasCreate(&loop4hc_cublas_[std::size_t(r)]) != CUBLAS_STATUS_SUCCESS) {
                        throw StartupError("cublasCreate failed for Loop4-HC");
                    }
                }
                CUDA_CHECK(cudaSetDevice(devices_[0]));
                has_loop4hc = true;
            }
        }

        bool has_hccascade = false;
        if (!options_.hccascade_sidecar.empty()) {
            if (has_loop4hc) {
                throw StartupError(
                    "HC-Cascade v4.0 (--hccascade-sidecar) and Loop4-HC (--loop4hc-sidecar) are "
                    "mutually exclusive");
            }
            const auto hc_path = HCCascadeWeights::resolve_sidecar_path(options_.hccascade_sidecar,
                                                                        options_.model_dir);
            if (!hc_path.empty()) {
                for (int r = 0; r < tp_size_; ++r) {
                    const int dev = devices_[std::size_t(r)];
                    CUDA_CHECK(cudaSetDevice(dev));
                    hccascade_weights_[std::size_t(r)] = HCCascadeWeights::load(
                        hc_path, options_.hccascade_coda_scale, options_.hccascade_hop2_scale, dev,
                        stream_[std::size_t(r)]);
                }
                CUDA_CHECK(cudaSetDevice(devices_[0]));
                has_hccascade = true;
            }
        }

        const int32_t eos =
            config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
        ple_store_ = std::make_unique<io::PleStore>(sf, eos);

        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
            StateOptions sopt;
            sopt.max_context    = options_.max_context;
            sopt.kv_format      = options_.kv;
            sopt.has_mtp        = options_.mtp && (r == 0);
            sopt.has_dflash     = has_dflash;
            sopt.tp             = tp_size_;
            sopt.mtp_tp         = (options_.mtp && r == 0 && tp_size_ == 2) ? 1 : 0;
            sopt.max_parallel   = options_.max_parallel;
            sopt.loop4hc_passes = has_loop4hc ? options_.loop4hc_passes : 1;
            if (has_loop4hc) {
                sopt.core_start = loop4hc_weights_[0].config().core_start;
                sopt.core_end   = loop4hc_weights_[0].config().core_end;
            }
            state_[std::size_t(r)] = std::make_unique<ModelState>(sopt);

            WorkspaceOptions wsopt;
            wsopt.max_tokens           = options_.prefill_chunk;
            wsopt.logit_rows           = options_.logit_rows;
            wsopt.max_blocks           = (state_[std::size_t(r)]->capacity() + 3) / 4;
            wsopt.dense_bf16           = options_.dense_bf16;
            wsopt.has_dflash           = has_dflash;
            wsopt.mtp_unsharded        = options_.mtp && (r == 0) && (tp_size_ == 2);
            wsopt.tp                   = tp_size_;
            wsopt.loop4hc_passes       = has_loop4hc ? options_.loop4hc_passes : 1;
            wsopt.loop4hc_prompt_split = has_loop4hc && options_.loop4hc_prompt_split;
            wsopt.num_main_qsa_caches  = state_[std::size_t(r)]->mtp_cache_index();
            if (has_loop4hc) {
                const auto& l4cfg       = loop4hc_weights_[0].config();
                wsopt.loop4hc_max_rank  = std::max(l4cfg.entry_rank, l4cfg.mixer_rank);
                wsopt.loop4hc_query_dim = l4cfg.query_dim;
            }
            if (has_hccascade) {
                wsopt.has_hccascade        = true;
                wsopt.hccascade_all_tokens = options_.hccascade_all_tokens;
                wsopt.hccascade_query_rank = hccascade_weights_[0].config().hop2_query_rank;
            }
            workspace_[std::size_t(r)] = std::make_unique<WorkspaceBuffer>(wsopt);

            cublas_[std::size_t(r)] = std::make_unique<kernels::CublasLtContext>();
        }
        CUDA_CHECK(cudaSetDevice(devices_[0]));

        const std::size_t ple_bytes =
            std::size_t(options_.prefill_chunk) * dims::kPleHeads * dims::kPleRowBytes;
        ple_buf_       = MappedHostBuffer(ple_bytes);
        input_staging_ = std::make_unique<PinnedHostBuffer>(
            sizeof(int32_t) * (2 * std::size_t(options_.prefill_chunk) + 64));
    } catch (const std::exception& e) {
        const std::string what = e.what();
        if (what.find("out of memory") != std::string::npos ||
            what.find("cudaMalloc") != std::string::npos) {
            throw StartupError("not enough GPU memory for qwengine (" + what +
                               "); stop other GPU processes or lower --ctx / --prefill-chunk");
        }
        throw;
    }

    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        ForwardContext ctx;
        ctx.weights          = &weights_[std::size_t(r)];
        ctx.state            = state_[std::size_t(r)].get();
        ctx.ws               = &workspace_[std::size_t(r)]->get();
        ctx.ple_rows         = ple_staging_device();
        ctx.ple_weight_scale = ple_store_->weight_scale();
        ctx.dense_bf16       = options_.dense_bf16;
        ctx.fp8_path         = options_.fp8_path;
        ctx.cublas           = cublas_[std::size_t(r)].get();
        ctx.bg_stream        = bg_stream_[std::size_t(r)];
        ctx.aux_stream       = aux_stream_[std::size_t(r)];
        ctx.dflash               = has_dflash ? &dflash_weights_[std::size_t(r)] : nullptr;
        ctx.loop4hc              = has_loop4hc() ? &loop4hc_weights_[std::size_t(r)] : nullptr;
        ctx.loop4hc_passes       = has_loop4hc() ? options_.loop4hc_passes : 1;
        ctx.loop4hc_prompt_split     = has_loop4hc() && options_.loop4hc_prompt_split;
        ctx.loop4hc_dflash_tap_pass0 = has_loop4hc() && options_.loop4hc_dflash_tap_pass0;
        ctx.loop4hc_cd_omega         = has_loop4hc() ? options_.loop4hc_cd_omega : 0.0f;
        ctx.hccascade                = has_hccascade() ? &hccascade_weights_[std::size_t(r)] : nullptr;
        ctx.hccascade_u_thresh       = has_hccascade() ? options_.hccascade_u_thresh : 0.0f;
        ctx.hccascade_hop2_enabled   = has_hccascade() && !options_.hccascade_no_hop2;
        ctx.tp2_ar_bf16              = options_.tp2_ar_bf16;
        ctx.loop4hc_cublas       = loop4hc_cublas_[std::size_t(r)];
        ctx.comm                 = comm_.get();
        ctx.tp_size          = tp_size_;
        ctx.tp_rank          = r;
        ctx.mtp_rank0_only   = (tp_size_ == 2);
        ctx.peer_lm_head     = (r == 0 && tp_size_ == 2) ? &weights_[1].lm_head() : nullptr;
        forward_[std::size_t(r)] = std::make_unique<Forward>(ctx);
    }
    CUDA_CHECK(cudaSetDevice(devices_[0]));

    reset_sequence();
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("runtime ready in {:.1f} s: {}", secs, summary());
}

ModelRuntime::~ModelRuntime() {
    if (vision_encoder_) {
        cudaSetDevice(vision_device_);
        if (stream_[std::size_t(vision_rank_)]) {
            cudaStreamSynchronize(stream_[std::size_t(vision_rank_)]);
        }
        vision_encoder_.reset();
    }
    for (int r = tp_size_ - 1; r >= 0; --r) {
        const std::size_t idx = std::size_t(r);
        if (stream_[idx]) {
            cudaSetDevice(devices_[idx]);
            cudaStreamSynchronize(stream_[idx]);
            forward_[idx].reset();
            if (bg_stream_[idx]) {
                cudaStreamSynchronize(bg_stream_[idx]);
                cudaStreamDestroy(bg_stream_[idx]);
                bg_stream_[idx] = nullptr;
            }
            if (aux_stream_[idx]) {
                cudaStreamSynchronize(aux_stream_[idx]);
                cudaStreamDestroy(aux_stream_[idx]);
                aux_stream_[idx] = nullptr;
            }
            cudaStreamDestroy(stream_[idx]);
            stream_[idx] = nullptr;
            if (loop4hc_cublas_[idx]) {
                cublasDestroy(loop4hc_cublas_[idx]);
                loop4hc_cublas_[idx] = nullptr;
            }
            cublas_[idx].reset();
            workspace_[idx].reset();
            state_[idx].reset();
        }
    }
    comm_.reset();
    cudaSetDevice(devices_[0]);
}

void ModelRuntime::check_slot(int32_t slot) const {
    if (slot < 0 || slot >= options_.max_parallel) {
        throw std::out_of_range("slot out of range");
    }
}

void ModelRuntime::set_slot_page_table(int32_t slot, std::span<const int32_t> pages) {
    check_slot(slot);
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        state_[std::size_t(r)]->set_page_table(slot, pages.data(), int32_t(pages.size()),
                                               stream_[std::size_t(r)]);
    }
    CUDA_CHECK(cudaSetDevice(devices_[0]));
    paged_mode_ = true;
}

void ModelRuntime::reset_sequence() {
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        CUDA_CHECK(cudaStreamSynchronize(stream_[std::size_t(r)]));
        state_[std::size_t(r)]->reset(stream_[std::size_t(r)]);
    }
    CUDA_CHECK(cudaSetDevice(devices_[0]));
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    for (int32_t s = 0; s < options_.max_parallel; ++s) {
        history_[std::size_t(s)]         = io::NgramHistory::start(eos);
        position_[std::size_t(s)]           = 0;
        mrope_pos_delta_[std::size_t(s)]    = 0;
        last_rows_[std::size_t(s)]          = 0;
        loop4hc_synced_pos_[std::size_t(s)] = 0;
        reset_dflash_supplement({}, s);
    }
    dflash_supp_synced_slot_ = -1;
    paged_mode_              = options_.max_parallel > 1;
}

void ModelRuntime::reset_slot(int32_t slot) {
    check_slot(slot);
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        CUDA_CHECK(cudaStreamSynchronize(stream_[std::size_t(r)]));
        state_[std::size_t(r)]->reset_slot(slot, stream_[std::size_t(r)]);
        CUDA_CHECK(cudaStreamSynchronize(stream_[std::size_t(r)]));
    }
    CUDA_CHECK(cudaSetDevice(devices_[0]));
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_[std::size_t(slot)]         = io::NgramHistory::start(eos);
    position_[std::size_t(slot)]           = 0;
    mrope_pos_delta_[std::size_t(slot)]    = 0;
    last_rows_[std::size_t(slot)]          = 0;
    loop4hc_synced_pos_[std::size_t(slot)] = 0;
    reset_dflash_supplement({}, slot);
}

void ModelRuntime::reset_dflash_supplement(std::span<const int32_t> seed_tokens, int32_t slot) {
    if (dflash_in_draft_vocab_.empty()) return;
    check_slot(slot);
    DFlashSlotSupp& st = dflash_supp_[std::size_t(slot)];
    if (++st.epoch == 0) {
        std::fill(st.stamp.begin(), st.stamp.end(), 0u);
        st.epoch = 1;
    }
    st.count     = 0;
    st.write_pos = 0;
    st.dirty     = true;
    if (dflash_supp_synced_slot_ == slot) dflash_supp_synced_slot_ = -1;
    if (!seed_tokens.empty()) note_dflash_tokens(seed_tokens, slot);
}

void ModelRuntime::note_dflash_tokens(std::span<const int32_t> tokens, int32_t slot) {
    if (dflash_in_draft_vocab_.empty()) return;
    check_slot(slot);
    DFlashSlotSupp& st = dflash_supp_[std::size_t(slot)];
    const uint32_t ep  = st.epoch;
    for (const int32_t tok : tokens) {
        if (tok < 0 || tok >= dims::kVocab) continue;
        if (dflash_in_draft_vocab_[std::size_t(tok)]) continue;
        if (st.stamp[std::size_t(tok)] == ep) continue;
        if (st.count < kernels::kDflashMaxSupplement) {
            st.ids[std::size_t(st.count++)] = tok;
        } else {
            const int32_t old_tok           = st.ids[std::size_t(st.write_pos)];
            st.stamp[std::size_t(old_tok)]  = 0u;
            st.ids[std::size_t(st.write_pos)] = tok;
            st.write_pos = (st.write_pos + 1) % kernels::kDflashMaxSupplement;
        }
        st.stamp[std::size_t(tok)] = ep;
        st.dirty                   = true;
    }
}

void ModelRuntime::sync_dflash_supplement(cudaStream_t s, int32_t slot) {
    if (dflash_in_draft_vocab_.empty() || !dflash_supp_stage_) return;
    check_slot(slot);
    DFlashSlotSupp& st = dflash_supp_[std::size_t(slot)];
    if (!st.dirty && dflash_supp_synced_slot_ == slot) return;
    auto* stage = static_cast<int32_t*>(dflash_supp_stage_->data());
    stage[0]    = st.count;
    if (st.count > 0) {
        std::memcpy(stage + 4, st.ids.data(), sizeof(int32_t) * std::size_t(st.count));
        CUDA_CHECK(cudaMemcpyAsync(ws(0).dflash_supp_ids, stage + 4,
                                   sizeof(int32_t) * std::size_t(st.count),
                                   cudaMemcpyHostToDevice, s));
    }
    CUDA_CHECK(cudaMemcpyAsync(ws(0).dflash_supp_count, stage, sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    st.dirty                 = false;
    dflash_supp_synced_slot_ = slot;
}

uint32_t ModelRuntime::next_seq() {
    ++seq_;
    if (seq_ == 0) seq_ = 1;
    return seq_;
}

void ModelRuntime::commit(std::span<const int32_t> tokens, int32_t slot) {
    check_slot(slot);
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_[std::size_t(slot)] =
        history_[std::size_t(slot)].advanced(tokens.data(), int(tokens.size()), eos);
    position_[std::size_t(slot)] += int32_t(tokens.size());
    note_dflash_tokens(tokens, slot);
}

void ModelRuntime::prefill(std::span<const int32_t> tokens, const PrefillHooks* hooks,
                           std::optional<int32_t> next_token, int32_t slot,
                           const ChunkVisionData* vision) {
    check_slot(slot);
    if (tokens.empty()) return;
    if (position_[std::size_t(slot)] + int64_t(tokens.size()) > options_.max_context) {
        throw std::length_error("prompt exceeds the context capacity");
    }
    note_dflash_tokens(tokens, slot);
    std::size_t done = 0;
    int32_t vis_cursor = 0;
    while (done < tokens.size()) {
        int32_t T =
            int32_t(std::min<std::size_t>(std::size_t(options_.prefill_chunk), tokens.size() - done));
        // Snapshot hooks see exact 4096-token boundaries even with nondivisor chunk sizes.
        if (hooks && hooks->after_chunk) {
            T = std::min(T, 4096 - position_[std::size_t(slot)] % 4096);
        }
        const bool last     = done + std::size_t(T) == tokens.size();
        const bool has_next = !last || next_token.has_value();
        const int32_t next  = last ? next_token.value_or(0) : tokens[done + std::size_t(T)];
        ChunkVisionData slice{};
        std::vector<int32_t> local_rows;
        const ChunkVisionData* chunk_vis = nullptr;
        if (vision != nullptr) {
            if (vision->mrope_positions != nullptr) {
                slice.mrope_positions = vision->mrope_positions + done;
            }
            if (vision->vis_count > 0 && vision->vis_rows != nullptr &&
                vision->vis_embeds_host != nullptr) {
                const int32_t chunk_start = int32_t(done);
                const int32_t chunk_end   = chunk_start + T;
                while (vis_cursor < vision->vis_count && vision->vis_rows[vis_cursor] < chunk_start) {
                    ++vis_cursor;
                }
                const int32_t first_vis = vis_cursor;
                while (vis_cursor < vision->vis_count && vision->vis_rows[vis_cursor] < chunk_end) {
                    local_rows.push_back(vision->vis_rows[vis_cursor] - chunk_start);
                    ++vis_cursor;
                }
                if (!local_rows.empty()) {
                    slice.vis_count = int32_t(local_rows.size());
                    slice.vis_rows  = local_rows.data();
                    slice.vis_embeds_host =
                        vision->vis_embeds_host + std::size_t(first_vis) * dims::kHidden;
                }
            }
            if (slice.mrope_positions != nullptr || slice.vis_count > 0) chunk_vis = &slice;
        }
        prefill_chunk(tokens.data() + done, T, has_next, next, hooks, slot, chunk_vis);
        done += std::size_t(T);
    }
}

void ModelRuntime::prefill_one_chunk(std::span<const int32_t> tokens,
                                     std::optional<int32_t> next_token, const PrefillHooks* hooks,
                                     int32_t slot, const ChunkVisionData* vision) {
    check_slot(slot);
    if (tokens.empty()) return;
    if (int32_t(tokens.size()) > options_.prefill_chunk) {
        throw std::invalid_argument("prefill_one_chunk: chunk exceeds prefill_chunk");
    }
    if (position_[std::size_t(slot)] + int64_t(tokens.size()) > options_.max_context) {
        throw std::length_error("prompt exceeds the context capacity");
    }
    note_dflash_tokens(tokens, slot);
    prefill_chunk(tokens.data(), int32_t(tokens.size()), next_token.has_value(),
                  next_token.value_or(0), hooks, slot, vision);
}

void ModelRuntime::prefill_chunk(const int32_t* tokens, int32_t T, bool has_next, int32_t next,
                                 const PrefillHooks* hooks, int32_t slot,
                                 const ChunkVisionData* vision) {
    const int32_t p0 = position_[std::size_t(slot)];
    auto sync_all    = [&] {
        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
            CUDA_CHECK(cudaStreamSynchronize(stream_[std::size_t(r)]));
        }
        CUDA_CHECK(cudaSetDevice(devices_[0]));
    };

    if (loop4hc_needs_sync(slot)) {
        sync_loop4hc_extra_passes(slot);
    }
    auto* stage = static_cast<int32_t*>(input_staging_->data());
    sync_all();
    std::memcpy(stage, tokens, sizeof(int32_t) * std::size_t(T));
    stage[T]     = has_next ? next : 0;
    int32_t* pos = stage + T + 1;
    for (int32_t t = 0; t < T; ++t) pos[t] = p0 + t;

    // Gather FP8 PLE rows from host RAM/mmap into host-mapped pinned staging before layer 1.
    ple_store_->gather_tokens(tokens, T, history_[std::size_t(slot)], ple_staging_host());

    std::array<StepIo, 2> io{};
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        Workspace& w = ws(r);
        CUDA_CHECK(cudaMemcpyAsync(w.tokens, stage, sizeof(int32_t) * std::size_t(T + 1),
                                   cudaMemcpyHostToDevice, stream_[std::size_t(r)]));
        CUDA_CHECK(cudaMemcpyAsync(w.positions, pos, sizeof(int32_t) * std::size_t(T),
                                   cudaMemcpyHostToDevice, stream_[std::size_t(r)]));
        io[std::size_t(r)].T             = T;
        io[std::size_t(r)].tokens        = w.tokens;
        io[std::size_t(r)].positions     = w.positions;
        io[std::size_t(r)].pass          = Pass::Prefill;
        io[std::size_t(r)].last_position = p0 + T - 1;
        io[std::size_t(r)].slot          = slot;
        if (paged_mode_) {
            io[std::size_t(r)].page_table.tables = state_[std::size_t(r)]->page_table_row(slot);
            io[std::size_t(r)].page_table.stride = state_[std::size_t(r)]->num_pages();
        }
        if (vision != nullptr) {
            if (vision->mrope_positions != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(w.mrope_positions, vision->mrope_positions,
                                           sizeof(int3) * std::size_t(T), cudaMemcpyHostToDevice,
                                           stream_[std::size_t(r)]));
                io[std::size_t(r)].rope.mrope_positions = w.mrope_positions;
                io[std::size_t(r)].rope.mrope_ring      = state_[std::size_t(r)]->mrope_ring(slot);
            }
            if (vision->vis_count > 0 && vision->vis_rows != nullptr &&
                vision->vis_embeds_host != nullptr) {
                if (vision->vis_count > T) {
                    throw std::invalid_argument("prefill_chunk: vis_count exceeds T");
                }
                CUDA_CHECK(cudaMemcpyAsync(w.vis_rows, vision->vis_rows,
                                           sizeof(int32_t) * std::size_t(vision->vis_count),
                                           cudaMemcpyHostToDevice, stream_[std::size_t(r)]));
                CUDA_CHECK(cudaMemcpyAsync(
                    w.vis_embeds, vision->vis_embeds_host,
                    sizeof(__nv_bfloat16) * std::size_t(vision->vis_count) * dims::kHidden,
                    cudaMemcpyHostToDevice, stream_[std::size_t(r)]));
                io[std::size_t(r)].vis_count  = vision->vis_count;
                io[std::size_t(r)].vis_rows   = w.vis_rows;
                io[std::size_t(r)].vis_embeds = w.vis_embeds;
            }
        }
        io[std::size_t(r)].hccascade_active = has_hccascade() && options_.hccascade_all_tokens;
        forward_[std::size_t(r)]->embed(io[std::size_t(r)], stream_[std::size_t(r)]);
    }
    if (hooks && hooks->after_layer) {
        sync_all();
        hooks->after_layer(-1, p0, T);
    }
    if (!has_loop4hc() && hooks && hooks->after_layer) {
        for (int32_t l = 0; l < dims::kLayers; ++l) {
            for (int r = 0; r < tp_size_; ++r) {
                CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
                forward_[std::size_t(r)]->layer_attn(l, io[std::size_t(r)], stream_[std::size_t(r)]);
            }
            for (int r = 0; r < tp_size_; ++r) {
                CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
                forward_[std::size_t(r)]->layer_moe(l, io[std::size_t(r)], stream_[std::size_t(r)]);
            }
            sync_all();
            hooks->after_layer(l, p0, T);
        }
    } else if (tp_size_ == 1) {
        CUDA_CHECK(cudaSetDevice(devices_[0]));
        forward_[0]->run_all_layers(io[0], stream_[0]);
        if (hooks && hooks->after_layer) {
            sync_all();
            hooks->after_layer(dims::kLayers - 1, p0, T);
        }
    } else {
        run_all_layers_tp2(*forward_[0], *forward_[1], io[0], io[1], stream_[0], stream_[1],
                           devices_[0], devices_[1]);
        if (hooks && hooks->after_layer) {
            sync_all();
            hooks->after_layer(dims::kLayers - 1, p0, T);
        }
    }
    if (hooks && hooks->on_logits) {
        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
            Workspace& w = ws(r);
            forward_[std::size_t(r)]->final_mixer(weights_[std::size_t(r)].mixer(), w.X, T, w.mix,
                                                  stream_[std::size_t(r)]);
        }
        for (int32_t r0 = 0; r0 < T; r0 += options_.logit_rows) {
            const int32_t rows = std::min(options_.logit_rows, T - r0);
            if (tp_size_ == 1) {
                CUDA_CHECK(cudaSetDevice(devices_[0]));
                Workspace& w0 = ws(0);
                forward_[0]->lm_head(w0.mix + std::size_t(r0) * dims::kHidden, rows, w0.logits,
                                     stream_[0]);
                CUDA_CHECK(cudaStreamSynchronize(stream_[0]));
                hooks->on_logits(p0 + r0, rows, w0.logits);
            } else {
                const int32_t half = dims::kVocab / 2;
                Workspace& w0      = ws(0);
                Workspace& w1      = ws(1);
                CUDA_CHECK(cudaSetDevice(devices_[0]));
                float* lo_out = (rows == 1) ? w0.logits : w0.logits_shard;
                forward_[0]->lm_head(w0.mix + std::size_t(r0) * dims::kHidden, rows, lo_out,
                                     stream_[0]);
                CUDA_CHECK(cudaSetDevice(devices_[1]));
                forward_[1]->lm_head(w1.mix + std::size_t(r0) * dims::kHidden, rows,
                                     w1.logits_shard, stream_[1]);
                comm_->gather_logits_hi_f32(1, rows, half, half, dims::kVocab, w1.logits_shard,
                                            w0.logits, stream_[1]);
                CUDA_CHECK(cudaSetDevice(devices_[0]));
                comm_->gather_logits_hi_f32(0, rows, half, half, dims::kVocab,
                                            rows == 1 ? nullptr : w0.logits_shard, w0.logits,
                                            stream_[0]);
                sync_all();
                hooks->on_logits(p0 + r0, rows, w0.logits);
            }
        }
    }
    if (options_.mtp) {
        const int32_t cols = has_next ? T : T - 1;
        if (cols > 0) {
            CUDA_CHECK(cudaSetDevice(devices_[0]));
            Workspace& w      = ws(0);
            StepIo mio        = io[0];
            mio.T             = cols;
            mio.tokens        = w.tokens + 1;
            mio.last_position = p0 + cols - 1;
            forward_[0]->mtp_layer_prefill(w.X, mio, stream_[0]);
        }
    }
    if (has_dflash()) {
        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
            forward_[std::size_t(r)]->dflash_context_materialize(
                T, nullptr, nullptr, p0, stream_[std::size_t(r)], slot, nullptr);
        }
        CUDA_CHECK(cudaSetDevice(devices_[0]));
    }
    sync_all();

    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_[std::size_t(slot)] = history_[std::size_t(slot)].advanced(tokens, T, eos);
    position_[std::size_t(slot)] += T;
    loop4hc_synced_pos_[std::size_t(slot)] = position_[std::size_t(slot)];
    last_rows_[std::size_t(slot)] = T;
    if (hooks && hooks->after_chunk) hooks->after_chunk(position_[std::size_t(slot)]);
}

void ModelRuntime::sync_loop4hc_extra_passes(int32_t slot) const {
    check_slot(slot);
    if (!has_loop4hc()) return;
    const int32_t synced = loop4hc_synced_pos_[std::size_t(slot)];
    const int32_t pos    = position_[std::size_t(slot)];
    if (synced >= pos) return;
    const int32_t gap = pos - synced;
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        state_[std::size_t(r)]->fork_core_pass0_to_extra_passes(slot, synced, gap, paged_mode_,
                                                                stream_[std::size_t(r)]);
    }
    CUDA_CHECK(cudaSetDevice(devices_[0]));
    loop4hc_synced_pos_[std::size_t(slot)] = pos;
}

std::size_t ModelRuntime::snapshot_bytes() const {
    std::size_t total = 0;
    for (int r = 0; r < tp_size_; ++r) {
        for (const auto& reg : state_[std::size_t(r)]->snapshot_regions(0)) {
            total += (reg.bytes + 255) / 256 * 256;
        }
    }
    return total;
}

void ModelRuntime::snapshot_to(void* host, int32_t slot) const {
    check_slot(slot);
    if (loop4hc_needs_sync(slot)) {
        sync_loop4hc_extra_passes(slot);
    }
    auto* dst = static_cast<unsigned char*>(host);
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        cudaStream_t s = stream_[std::size_t(r)];
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (const auto& reg : state_[std::size_t(r)]->snapshot_regions(slot)) {
            CUDA_CHECK(cudaMemcpyAsync(dst, reg.data, reg.bytes, cudaMemcpyDeviceToHost, s));
            dst += (reg.bytes + 255) / 256 * 256;
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    CUDA_CHECK(cudaSetDevice(devices_[0]));
}

void ModelRuntime::restore_from(const void* host, int32_t position,
                                const io::NgramHistory& history, int32_t slot) {
    check_slot(slot);
    if (position < 0 || position > options_.max_context) {
        throw std::out_of_range("snapshot position");
    }
    const auto* src = static_cast<const unsigned char*>(host);
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        cudaStream_t s = stream_[std::size_t(r)];
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (const auto& reg : state_[std::size_t(r)]->snapshot_regions(slot)) {
            CUDA_CHECK(cudaMemcpyAsync(reg.data, src, reg.bytes, cudaMemcpyHostToDevice, s));
            src += (reg.bytes + 255) / 256 * 256;
        }
        const kernels::GdnStepControl control{slot, slot, 0, 0};
        CUDA_CHECK(cudaMemcpyAsync(state_[std::size_t(r)]->gdn_control(), &control, sizeof(control),
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    CUDA_CHECK(cudaSetDevice(devices_[0]));
    position_[std::size_t(slot)]           = position;
    loop4hc_synced_pos_[std::size_t(slot)] = position;
    history_[std::size_t(slot)]            = history;
    last_rows_[std::size_t(slot)]          = 0;
}

std::string ModelRuntime::summary() const {
    constexpr double kGiB = double(1ull << 30);
    std::ostringstream o;
    o << std::fixed << std::setprecision(2);
    if (tp_size_ == 2) {
        o << "tp 2 (gpus " << devices_[0] << "," << devices_[1] << "), per-gpu: ";
    }
    o << "dense " << double(weights_[0].dense_vram_bytes()) / kGiB << " GiB, "
      << "experts " << double(weights_[0].experts_vram_bytes()) / kGiB << " GiB, "
      << "state " << double(state_[0]->bytes()) / kGiB << " GiB, "
      << "workspace " << double(workspace_[0]->bytes()) / kGiB << " GiB, "
      << "PLE mmap " << double(ple_store_->table_bytes()) / kGiB << " GiB, "
      << "ctx " << options_.max_context << ", chunk " << options_.prefill_chunk << ", kv "
      << (options_.kv == kernels::QsaKvFormat::K8V4   ? "k8v4"
          : options_.kv == kernels::QsaKvFormat::K8V8 ? "k8v8"
                                                      : "bf16")
      << ", dense " << (options_.dense_bf16 ? "bf16" : "fp8")
      << ", mtp " << (options_.mtp ? "on" : "off");
    if (options_.max_parallel > 1) {
        o << ", parallel " << options_.max_parallel;
    }
    if (has_dflash()) {
        o << ", dflash2 " << double(dflash_weights_[0].vram_bytes()) / kGiB << " GiB";
    }
    if (has_loop4hc()) {
        o << ", loop4hc T=" << options_.loop4hc_passes
          << (options_.loop4hc_prompt_split ? " (prompt-split)" : " (uniform)")
          << (options_.loop4hc_thinking_only ? " (thinking-only)" : "");
        if (options_.loop4hc_cd_omega != 0.0f) {
            o << " omega=" << options_.loop4hc_cd_omega;
        }
        o << " " << double(loop4hc_weights_[0].vram_bytes()) / double(1ull << 20) << " MiB"
          << " (gdn=" << state_[0]->num_gdn_layers()
          << ", qsa=" << state_[0]->num_main_qsa_caches() << ")";
    }
    if (has_hccascade()) {
        o << ", hccascade-v4.0"
          << (options_.hccascade_no_hop2 ? " (router-only)" : " (router+hop2)")
          << (options_.hccascade_all_tokens ? " (all-tokens)" : " (thinking-only)");
        if (options_.hccascade_coda_scale != 1.0f) {
            o << " coda=" << options_.hccascade_coda_scale;
        }
        if (options_.hccascade_hop2_scale != 1.0f) {
            o << " hop2=" << options_.hccascade_hop2_scale;
        }
        if (options_.hccascade_u_thresh > 0.0f) {
            o << " u_thresh=" << options_.hccascade_u_thresh;
        }
        o << " " << double(hccascade_weights_[0].vram_bytes()) / double(1ull << 20) << " MiB";
    }
    if (vision_weights_.loaded()) {
        o << ", vision " << double(vision_weights_.vram_bytes()) / kGiB << " GiB (gpu "
          << vision_device_ << ")";
    }
    return o.str();
}

}  // namespace qwengine::model
