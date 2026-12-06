#pragma once

// Single-GPU BF16 Vision Transformer encoder for Qwen4-35B-A3B (Qwen3-VL ViT).
// Accepts packed BF16 patches + grid_thw list and outputs merged [N_vis_tokens, 2048] BF16
// embeddings ready to scatter into LLM prefill hidden states.
//
// Transient activation scratch is allocated per encode batch (bounded by max_patches_per_batch)
// and released afterward so idle VRAM overhead is strictly the 851.8 MiB ViT weights.

#include "model/vision_weights.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace qwengine::model {

struct GridThw {
    std::int32_t t = 1;
    std::int32_t h = 0;
    std::int32_t w = 0;

    [[nodiscard]] std::int32_t patches() const noexcept { return t * h * w; }
    [[nodiscard]] std::int32_t merged_tokens(std::int32_t merge = 2) const noexcept {
        return (t * h * w) / (merge * merge);
    }
};

class VisionEncoder {
public:
    explicit VisionEncoder(const VisionWeights& weights, std::int32_t max_patches_per_batch = 16384);
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&)            = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    [[nodiscard]] const VisionWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] int device() const noexcept { return weights_.device(); }

    // Encodes packed BF16 patches (`sum(grid.t * grid.h * grid.w)` rows of length
    // `in_channels * temporal_patch * patch_size * patch_size = 1536`) into merged BF16
    // embeddings (`sum(t*h*w / merge^2)` rows of length `out_hidden_size = 2048`).
    std::vector<__nv_bfloat16> encode(std::span<const __nv_bfloat16> patches_bf16,
                                      std::span<const GridThw> grids) const;

private:
    void encode_batch(const __nv_bfloat16* patches_host, std::int32_t total_patches,
                      std::span<const GridThw> batch_grids, __nv_bfloat16* out_host) const;

    const VisionWeights& weights_;
    std::int32_t max_patches_per_batch_ = 16384;
    cudaStream_t stream_                = nullptr;
    cublasHandle_t cublas_              = nullptr;
};

}  // namespace qwengine::model
