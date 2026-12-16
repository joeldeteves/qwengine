#pragma once

// Adaptive HC-Cascade v4.0 single-pass sidecar loader & load-time pre-folder.
//
// Reads `hc_cascade_v40_qwen4_35b_{fp32,bf16}.safetensors` + companion `config.json`, validates
// tensor shapes and finiteness, converts BF16 -> FP32 on load (always stored on GPU in FP32,
// ~73 MiB/GPU), transposes `query_up` and `out_up` for coalesced decode reads, pre-multiplies
// Coda router refiners (l >= coda_start) by `coda_scale`, and pre-folds `g_hop2_eff =
// hop2_scale * tanh(g_hop2)`.

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace qwengine::model {

struct HCCascadeConfig {
    std::string version            = "hc-cascade-v4.0-single-pass";
    std::int32_t num_hidden_layers = dims::kLayers;        // 40
    std::int32_t hidden_size       = dims::kHidden;        // 2048
    std::int32_t hc_count          = dims::kStreams;       // 4
    std::int32_t num_experts       = dims::kExperts;    // 256
    std::int32_t core_start        = 12;
    std::int32_t core_end          = 28;
    std::int32_t coda_start        = 28;
    std::int32_t router_refine_rank     = 16;
    float router_max_logit_delta        = 4.0f;
    std::int32_t hop2_query_rank        = 64;
    std::int32_t hop2_router_delta_rank = 16;
    std::int32_t hop2_out_rank          = 32;
    std::array<std::int32_t, 2> hop2_target_lanes = {2, 3};
    std::vector<std::int32_t> router_refine_layers;
    std::vector<std::int32_t> hop2_layers;
};

struct HCCascadeRouterRefinerView {
    const float* down_proj = nullptr;  // [router_refine_rank][8192] FP32
    const float* up_proj   = nullptr;  // [256][router_refine_rank] FP32 (pre-scaled by coda_scale for l >= coda_start)
    std::int32_t rank      = 0;
    float max_logit_delta  = 4.0f;
};

struct HCCascadeHop2View {
    const float* u_gate_w   = nullptr;  // [8192] FP32
    float u_gate_b          = 0.0f;     // scalar FP32
    const float* query_down = nullptr;  // [query_rank][8192] FP32
    const float* query_up_t = nullptr;  // [query_rank][2048] FP32 (transposed)
    const float* delta_down = nullptr;  // [delta_rank][2048] FP32
    const float* delta_up   = nullptr;  // [256][delta_rank] FP32
    const float* out_down   = nullptr;  // [out_rank][2048] FP32
    const float* out_up_t   = nullptr;  // [2][out_rank][2048] FP32 (transposed per target lane)
    const float* g_hop2_eff = nullptr;  // [2][2048] FP32 (hop2_scale * tanh(g_hop2))
    std::int32_t query_rank = 0;
    std::int32_t delta_rank = 0;
    std::int32_t out_rank   = 0;
    float max_logit_delta   = 4.0f;
    std::int32_t lane0      = 2;
    std::int32_t lane1      = 3;
};

enum class HCCascadePrecision {
    Fp32,
    Bf16,
};

class HCCascadeWeights {
public:
    HCCascadeWeights() = default;

    // Resolves an HC-Cascade safetensors file from `explicit_spec` (file, directory, or "auto")
    // and `model_dir` (checking `<model_dir>/hc_cascade/` and `<model_dir>/config.json["hc_cascade"]`).
    static std::filesystem::path resolve_sidecar_path(const std::string& explicit_spec,
                                                      const std::filesystem::path& model_dir);

    // Loads and pre-folds the sidecar onto `device`.
    static HCCascadeWeights load(const std::filesystem::path& safetensors_path,
                                 float coda_scale, float hop2_scale, int device,
                                 cudaStream_t stream);

    [[nodiscard]] bool loaded() const noexcept { return buf_.p != nullptr; }
    [[nodiscard]] int device() const noexcept { return device_; }
    [[nodiscard]] HCCascadePrecision precision() const noexcept { return precision_; }
    [[nodiscard]] const HCCascadeConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const std::filesystem::path& source_path() const noexcept { return source_path_; }
    [[nodiscard]] std::size_t vram_bytes() const noexcept { return vram_bytes_; }
    [[nodiscard]] float coda_scale() const noexcept { return coda_scale_; }
    [[nodiscard]] float hop2_scale() const noexcept { return hop2_scale_; }

    [[nodiscard]] bool has_router_refiner(std::int32_t layer_id) const noexcept {
        return layer_id >= 0 && layer_id < static_cast<std::int32_t>(router_by_layer_.size()) &&
               router_by_layer_[layer_id].down_proj != nullptr;
    }
    [[nodiscard]] const HCCascadeRouterRefinerView& router_refiner(std::int32_t layer_id) const noexcept {
        return router_by_layer_[layer_id];
    }

    [[nodiscard]] bool has_hop2(std::int32_t layer_id) const noexcept {
        return layer_id >= 0 && layer_id < static_cast<std::int32_t>(hop2_by_layer_.size()) &&
               hop2_by_layer_[layer_id].u_gate_w != nullptr;
    }
    [[nodiscard]] const HCCascadeHop2View& hop2(std::int32_t layer_id) const noexcept {
        return hop2_by_layer_[layer_id];
    }

private:
    int device_                   = 0;
    HCCascadePrecision precision_ = HCCascadePrecision::Fp32;
    float coda_scale_             = 1.0f;
    float hop2_scale_             = 1.0f;
    std::size_t vram_bytes_       = 0;
    std::filesystem::path source_path_;
    HCCascadeConfig cfg_;
    DeviceBuffer buf_;

    std::vector<HCCascadeRouterRefinerView> router_by_layer_;
    std::vector<HCCascadeHop2View> hop2_by_layer_;
};

}  // namespace qwengine::model
