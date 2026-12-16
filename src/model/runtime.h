#pragma once

// ModelRuntime owns everything one loaded Qwen4-35B-A3B model needs: GPU-resident weights (FP8
// dense + NVFP4 routed experts + optional MTP), mmap/RAM FP8 PLE n-gram table, per-sequence
// state, workspace, and the Forward composer. Supports single-GPU (tp_size = 1) and single-process
// peer-to-peer 2-GPU tensor parallelism (tp_size = 2).
#include "core/arena.h"
#include "core/host_memory.h"
#include "io/ple_store.h"
#include "kernels/comm/p2p_comm.h"
#include "kernels/linear/linear.h"
#include "kernels/qsa/qsa.h"
#include "model/config.h"
#include "model/dflash_weights.h"
#include "model/forward.h"
#include "model/hccascade_weights.h"
#include "model/loop4hc_weights.h"
#include "model/state.h"
#include "model/vision_encoder.h"
#include "model/vision_weights.h"
#include "model/weights.h"
#include "model/workspace.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace qwengine::model {

struct RuntimeOptions {
    std::filesystem::path model_dir;
    std::filesystem::path experts_dir;
    int32_t max_context              = 131072;
    int32_t prefill_chunk            = 4096;
    kernels::QsaKvFormat kv          = kernels::QsaKvFormat::K8V8;
    bool dense_bf16                  = false;
    kernels::Fp8LinearPath fp8_path  = kernels::Fp8LinearPath::Auto;
    bool mtp                         = true;
    int32_t mtp_drafts               = 3;
    bool mtp_tree                    = false;
    int32_t mtp_tree_width           = 2;
    int32_t mtp_tree_depth           = 6;
    int32_t mtp_tree_budget          = 8;
    std::filesystem::path dflash_dir;
    bool dflash_use_draft_head       = true;
    int32_t dflash_hops              = 1;
    int32_t logit_rows               = 16;
    int read_threads                 = 8;
    int tp_size                      = 1;
    std::array<int, 2> devices       = {0, 1};
    int32_t max_parallel             = 1;
    bool load_vision                 = true;
    // Loop4-HC v3.0 opt-in recurrent-depth sidecar (empty sidecar or passes == 1 => disabled).
    std::string loop4hc_sidecar;
    int32_t loop4hc_passes           = 1;
    bool loop4hc_prompt_split        = false;
    bool loop4hc_thinking_only       = false;
    bool loop4hc_dflash_tap_pass0    = false;
    float loop4hc_cd_omega           = 0.0f;
    // Adaptive HC-Cascade v4.0 single-pass sidecar (empty sidecar => disabled).
    std::string hccascade_sidecar;
    float hccascade_coda_scale       = 1.0f;
    float hccascade_hop2_scale       = 1.0f;
    float hccascade_u_thresh         = 0.0f;
    bool hccascade_no_hop2           = false;
    bool hccascade_all_tokens        = false;
    bool tp2_ar_bf16                 = false;
};

// Optional multimodal payload for one prefill chunk of T tokens:
//   - mrope_positions: host int3 [T] (t, h, w) per token; nullptr => standard 1D positions.
//   - vis_rows: host int32 [vis_count], chunk-local row indices [0..T-1] of visual pad tokens.
//   - vis_embeds_host: host BF16 [vis_count][2048], projected visual embeddings to scatter into X.
struct ChunkVisionData {
    const int3* mrope_positions        = nullptr;
    int32_t vis_count                  = 0;
    const int32_t* vis_rows            = nullptr;
    const __nv_bfloat16* vis_embeds_host = nullptr;
};

struct PrefillHooks {
    // Called (after a stream sync) once the embedding (layer = -1) and each main layer finished
    // for the chunk at rows [0, T) = positions [pos0, pos0 + T).
    std::function<void(int32_t layer, int32_t pos0, int32_t T)> after_layer;
    // When set, logits are computed for every position of the chunk in slices of logit_rows and
    // passed as device FP32 [rows][248320] (valid until the callback returns).
    std::function<void(int32_t pos0, int32_t rows, const float* logits)> on_logits;
    // Called after every completed chunk with the new position (e.g. to take session snapshots).
    std::function<void(int32_t position)> after_chunk;
};

class ModelRuntime {
public:
    explicit ModelRuntime(const RuntimeOptions& options);
    ~ModelRuntime();
    ModelRuntime(const ModelRuntime&)            = delete;
    ModelRuntime& operator=(const ModelRuntime&) = delete;

    [[nodiscard]] const RuntimeOptions& options() const noexcept { return options_; }
    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
    [[nodiscard]] int tp_size() const noexcept { return tp_size_; }
    [[nodiscard]] int32_t max_parallel() const noexcept { return options_.max_parallel; }
    [[nodiscard]] bool paged_mode() const noexcept { return paged_mode_; }
    void set_paged_mode(bool enabled) noexcept { paged_mode_ = enabled; }
    void set_slot_page_table(int32_t slot, std::span<const int32_t> pages);
    [[nodiscard]] int device(int rank = 0) const noexcept { return devices_[std::size_t(rank)]; }
    [[nodiscard]] kernels::P2pComm* comm() const noexcept { return comm_.get(); }

    [[nodiscard]] const ModelWeights& weights(int rank = 0) const noexcept {
        return weights_[std::size_t(rank)];
    }
    [[nodiscard]] const DFlashWeights& dflash_weights(int rank = 0) const noexcept {
        return dflash_weights_[std::size_t(rank)];
    }
    [[nodiscard]] bool has_dflash() const noexcept { return dflash_weights_[0].loaded(); }
    [[nodiscard]] bool has_loop4hc() const noexcept {
        return loop4hc_weights_[0].loaded() && options_.loop4hc_passes > 1;
    }
    [[nodiscard]] const Loop4HCWeights& loop4hc_weights(int rank = 0) const noexcept {
        return loop4hc_weights_[std::size_t(rank)];
    }
    [[nodiscard]] bool has_hccascade() const noexcept { return hccascade_weights_[0].loaded(); }
    [[nodiscard]] const HCCascadeWeights& hccascade_weights(int rank = 0) const noexcept {
        return hccascade_weights_[std::size_t(rank)];
    }
    [[nodiscard]] bool has_vision() const noexcept { return vision_encoder_ != nullptr; }
    [[nodiscard]] VisionEncoder* vision_encoder() const noexcept { return vision_encoder_.get(); }
    [[nodiscard]] int vision_device() const noexcept { return vision_device_; }
    [[nodiscard]] cudaStream_t vision_stream() const noexcept {
        return stream_[std::size_t(vision_rank_)];
    }
    [[nodiscard]] ModelState& state(int rank = 0) noexcept { return *state_[std::size_t(rank)]; }
    [[nodiscard]] const ModelState& state(int rank = 0) const noexcept {
        return *state_[std::size_t(rank)];
    }
    [[nodiscard]] Workspace& ws(int rank = 0) noexcept {
        return workspace_[std::size_t(rank)]->get();
    }
    [[nodiscard]] const WorkspaceBuffer& workspace_buffer(int rank = 0) const noexcept {
        return *workspace_[std::size_t(rank)];
    }
    [[nodiscard]] Forward& forward(int rank = 0) noexcept { return *forward_[std::size_t(rank)]; }
    [[nodiscard]] cudaStream_t stream(int rank = 0) const noexcept {
        return stream_[std::size_t(rank)];
    }
    [[nodiscard]] io::PleStore& ple_store() noexcept { return *ple_store_; }
    [[nodiscard]] const io::PleStore& ple_store() const noexcept { return *ple_store_; }
    [[nodiscard]] uint8_t* ple_staging_host() const noexcept {
        return static_cast<uint8_t*>(ple_buf_.data());
    }
    [[nodiscard]] const uint8_t* ple_staging_device() const noexcept {
        return static_cast<const uint8_t*>(ple_buf_.device_ptr());
    }
    [[nodiscard]] std::size_t host_pinned_bytes() const noexcept {
        return ple_buf_.size() + (input_staging_ ? input_staging_->size() : 0);
    }

    // New sequence: zero all state across all slots, position 0, n-gram history at sequence start.
    void reset_sequence();
    // Reset one slot's recurrent/ring state (GDN, PLE, QSA rings, DFlash2 ring), position, history.
    void reset_slot(int32_t slot);
    [[nodiscard]] int32_t position(int32_t slot = 0) const noexcept {
        return position_[std::size_t(slot)];
    }
    [[nodiscard]] int32_t mrope_pos_delta(int32_t slot = 0) const noexcept {
        return mrope_pos_delta_[std::size_t(slot)];
    }
    void set_mrope_pos_delta(int32_t slot, int32_t delta) {
        check_slot(slot);
        mrope_pos_delta_[std::size_t(slot)] = delta;
    }
    [[nodiscard]] const io::NgramHistory& ngram_history(int32_t slot = 0) const noexcept {
        return history_[std::size_t(slot)];
    }

    // Eager prefill of `tokens` at the slot's current position (chunks of prefill_chunk). When MTP
    // is enabled, the MTP layer runs over every prompt position whose next token is known.
    void prefill(std::span<const int32_t> tokens, const PrefillHooks* hooks = nullptr,
                 std::optional<int32_t> next_token = std::nullopt, int32_t slot = 0,
                 const ChunkVisionData* vision = nullptr);
    // Run a single eager prefill chunk (size <= prefill_chunk) on `slot` for chunked prefill.
    void prefill_one_chunk(std::span<const int32_t> tokens,
                           std::optional<int32_t> next_token = std::nullopt,
                           const PrefillHooks* hooks = nullptr, int32_t slot = 0,
                           const ChunkVisionData* vision = nullptr);
    [[nodiscard]] int32_t last_rows(int32_t slot = 0) const noexcept {
        return last_rows_[std::size_t(slot)];
    }

    // Next nonzero step sequence number (used by draft RNG).
    uint32_t next_seq();

    // Advance position/history after tokens were committed by a decode/verify step.
    void commit(std::span<const int32_t> tokens, int32_t slot = 0);

    // Loop4-HC thinking-only state tracking: passes 1..T-1 are kept synced up to
    // loop4hc_synced_pos_[slot]. Whenever a slot ran single-pass steps (synced < position) and
    // later needs Loop4-HC passes, a page registration, prefill, or snapshot, fork the gap.
    [[nodiscard]] bool loop4hc_needs_sync(int32_t slot = 0) const noexcept {
        return has_loop4hc() && loop4hc_synced_pos_[std::size_t(slot)] < position_[std::size_t(slot)];
    }
    void mark_loop4hc_synced(int32_t slot = 0) noexcept {
        loop4hc_synced_pos_[std::size_t(slot)] = position_[std::size_t(slot)];
    }
    void sync_loop4hc_extra_passes(int32_t slot = 0) const;

    // DFlash2 per-sequence recently-used out-of-draft-vocab token supplement (<= 512 ids).
    void reset_dflash_supplement(std::span<const int32_t> seed_tokens = {}, int32_t slot = 0);
    void note_dflash_tokens(std::span<const int32_t> tokens, int32_t slot = 0);
    void sync_dflash_supplement(cudaStream_t s, int32_t slot = 0);

    // Session/prefix snapshots (GDN recurrent + conv, PLE conv, indexer raw-key rings, DFlash2).
    [[nodiscard]] std::size_t snapshot_bytes() const;
    void snapshot_to(void* host, int32_t slot = 0) const;
    void restore_from(const void* host, int32_t position, const io::NgramHistory& history,
                      int32_t slot = 0);

    [[nodiscard]] std::string summary() const;

private:
    void prefill_chunk(const int32_t* tokens, int32_t T, bool has_next, int32_t next,
                       const PrefillHooks* hooks, int32_t slot,
                       const ChunkVisionData* vision = nullptr);
    void check_slot(int32_t slot) const;

    struct DFlashSlotSupp {
        std::vector<uint32_t> stamp;
        uint32_t epoch = 1;
        std::array<int32_t, kernels::kDflashMaxSupplement> ids{};
        int32_t count     = 0;
        int32_t write_pos = 0;
        bool dirty        = true;
    };

    RuntimeOptions options_;
    int tp_size_ = 1;
    std::array<int, 2> devices_{0, 1};
    ModelConfig config_;
    std::unique_ptr<kernels::P2pComm> comm_;
    std::array<cudaStream_t, 2> stream_{nullptr, nullptr};
    std::array<cudaStream_t, 2> bg_stream_{nullptr, nullptr};   // lowest priority; verify GDN/PLE folds
    std::array<cudaStream_t, 2> aux_stream_{nullptr, nullptr};  // short parallel branches inside a layer
    std::array<ModelWeights, 2> weights_{};
    std::array<DFlashWeights, 2> dflash_weights_{};
    std::array<Loop4HCWeights, 2> loop4hc_weights_{};
    std::array<cublasHandle_t, 2> loop4hc_cublas_{nullptr, nullptr};
    std::array<HCCascadeWeights, 2> hccascade_weights_{};
    VisionWeights vision_weights_;
    std::unique_ptr<VisionEncoder> vision_encoder_;
    int vision_rank_   = 0;
    int vision_device_ = 0;
    std::unique_ptr<io::PleStore> ple_store_;
    std::array<std::unique_ptr<ModelState>, 2> state_{};
    std::array<std::unique_ptr<WorkspaceBuffer>, 2> workspace_{};
    std::array<std::unique_ptr<kernels::CublasLtContext>, 2> cublas_{};
    MappedHostBuffer ple_buf_;
    std::unique_ptr<PinnedHostBuffer> input_staging_;
    std::array<std::unique_ptr<Forward>, 2> forward_{};
    std::array<io::NgramHistory, dims::kMaxParallel> history_{};
    std::array<int32_t, dims::kMaxParallel> position_{};
    std::array<int32_t, dims::kMaxParallel> mrope_pos_delta_{};
    std::array<int32_t, dims::kMaxParallel> last_rows_{};
    mutable std::array<int32_t, dims::kMaxParallel> loop4hc_synced_pos_{};
    bool paged_mode_ = false;
    uint32_t seq_    = 0;

    // Host tracking for DFlash2 per-slot supplement (only active when draft_head is built).
    std::vector<uint8_t> dflash_in_draft_vocab_;
    std::vector<DFlashSlotSupp> dflash_supp_;
    int32_t dflash_supp_synced_slot_ = -1;
    std::unique_ptr<PinnedHostBuffer> dflash_supp_stage_;
};

}  // namespace qwengine::model
