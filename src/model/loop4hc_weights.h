#pragma once

// Loop4-HC v3.0 zero-LoRA sidecar loader & load-time pre-folder.
//
// Reads a Loop4-HC safetensors sidecar (FP32 or BF16, always stored on GPU in FP32) plus its
// companion metadata JSON, validates zero-LoRA compatibility, transposes Q/K projections to
// [4, query_dim, 2048], and pre-folds horizon embeddings and tanh() gates for every extra pass
// p in [1, num_passes - 1] so CUDA-Graph capture stays completely static.

#include "core/arena.h"
#include "core/device.h"
#include "kernels/loop4hc/loop4hc.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace qwengine::model {

struct Loop4HCConfig {
    std::string version            = "loop4-hc-v3.0-zero-lora";
    std::int32_t num_hidden_layers = 40;
    std::int32_t hidden_size       = 2048;
    std::int32_t hc_count          = 4;
    std::int32_t core_start        = 12;
    std::int32_t core_end          = 28;
    std::vector<std::int32_t> mixer_layers = {15, 19, 23, 27};
    std::int32_t entry_rank        = 128;
    std::int32_t mixer_rank        = 128;
    std::int32_t query_dim         = 64;
    std::int32_t max_trained_passes = 4;
    float rms_eps                  = 1e-6f;
    bool per_pass_conditioning     = true;
    std::int32_t lora_rank         = 0;
    std::int32_t coda_lora_rank    = 0;
    std::int32_t router_lora_rank  = 0;
};

enum class Loop4HCPrecision {
    Fp32,
    Bf16Mixed,
};

class Loop4HCWeights {
public:
    Loop4HCWeights() = default;

    // Resolves a Loop4-HC safetensors file from `explicit_spec` (file, directory, or "auto") and
    // `model_dir` (checking `<model_dir>/loop4hc/` and `<model_dir>/config.json["loop4hc"]`).
    // Returns empty path if `explicit_spec` is empty and no sidecar is requested.
    static std::filesystem::path resolve_sidecar_path(const std::string& explicit_spec,
                                                      const std::filesystem::path& model_dir);

    // Loads and pre-folds the sidecar for `num_passes` (in [2, 4]) onto `device`.
    static Loop4HCWeights load(const std::filesystem::path& safetensors_path,
                               std::int32_t num_passes, int device, cudaStream_t stream);

    [[nodiscard]] bool loaded() const noexcept { return buf_.p != nullptr; }
    [[nodiscard]] int device() const noexcept { return device_; }
    [[nodiscard]] std::int32_t num_passes() const noexcept { return num_passes_; }
    [[nodiscard]] Loop4HCPrecision precision() const noexcept { return precision_; }
    [[nodiscard]] const Loop4HCConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const std::filesystem::path& source_path() const noexcept { return source_path_; }
    [[nodiscard]] std::size_t vram_bytes() const noexcept { return vram_bytes_; }

    // Returns [0, num_mixers) if `layer_id` has a CrossPassMixer, or -1 otherwise.
    [[nodiscard]] std::int32_t mixer_slot_for_layer(std::int32_t layer_id) const noexcept;
    [[nodiscard]] std::int32_t num_mixers() const noexcept {
        return static_cast<std::int32_t>(cfg_.mixer_layers.size());
    }

    // Pre-folded weights for pass `p` in [1, num_passes - 1].
    [[nodiscard]] kernels::Loop4HCEntryWeights entry_weights(std::int32_t pass) const;
    [[nodiscard]] kernels::Loop4HCMixerWeights mixer_weights(std::int32_t mixer_slot,
                                                             std::int32_t pass) const;

private:
    struct EntryShared {
        const float* q_proj    = nullptr;  // [4][Q][2048]
        const float* k_proj    = nullptr;  // [4][Q][2048]
        const float* norm_s_w1 = nullptr;  // [4][2048]
        const float* norm_a_w1 = nullptr;  // [4][2048]
        const float* entry_a   = nullptr;  // [rank][16384]
        const float* entry_b   = nullptr;  // [rank][8192] (transposed for coalesced decode)
    };
    struct EntryPass {
        const float* q_horizon_emb = nullptr;  // [4][Q]
        const float* slot_biases   = nullptr;  // [p+1][4]
        const float* g_open_eff    = nullptr;  // [4][2048]
        const float* g_mix_eff     = nullptr;  // [4][2048]
    };
    struct MixerShared {
        const float* q_proj  = nullptr;  // [4][Q][2048]
        const float* k_proj  = nullptr;  // [4][Q][2048]
        const float* norm_w1 = nullptr;  // [4][2048]
        const float* mix_a   = nullptr;  // [rank][8192]
        const float* mix_b   = nullptr;  // [rank][8192] (transposed for coalesced decode)
    };
    struct MixerPass {
        const float* q_horizon_emb = nullptr;  // [4][Q]
        const float* slot_biases   = nullptr;  // [p+1][4]
        const float* g_state_eff   = nullptr;  // [4][2048]
        const float* gamma_eff     = nullptr;  // [4][2048]
    };

    int device_                 = 0;
    std::int32_t num_passes_    = 1;
    Loop4HCPrecision precision_ = Loop4HCPrecision::Fp32;
    std::size_t vram_bytes_     = 0;
    std::filesystem::path source_path_;
    Loop4HCConfig cfg_;
    DeviceBuffer buf_;

    EntryShared entry_shared_{};
    std::vector<EntryPass> entry_passes_;  // indexed by [pass - 1]
    std::vector<MixerShared> mixer_shared_;
    std::vector<std::vector<MixerPass>> mixer_passes_;  // [mixer_slot][pass - 1]
    std::array<std::int32_t, 40> layer_to_mixer_slot_{};
};

}  // namespace qwengine::model
