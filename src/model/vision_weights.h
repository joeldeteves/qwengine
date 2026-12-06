#pragma once

// GPU-resident BF16 weights of the Qwen4-35B-A3B (Qwen3-VL) Vision Transformer loaded from
// SafetensorsModel (`model.visual.*`, 333 tensors, ~851.8 MiB BF16). Lives on a single GPU
// (GPU 1 in TP=2, GPU 0 in TP=1) with zero TP collectives inside the ViT.

#include "core/arena.h"
#include "core/safetensors.h"
#include "model/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace qwengine::model {

struct VisionLayerNormWeights {
    const __nv_bfloat16* weight = nullptr;
    const __nv_bfloat16* bias   = nullptr;
};

struct VisionLinearWeights {
    const __nv_bfloat16* weight = nullptr;  // [out_dim, in_dim]
    const __nv_bfloat16* bias   = nullptr;  // [out_dim]
    std::int32_t out_dim        = 0;
    std::int32_t in_dim         = 0;
};

struct VisionBlockWeights {
    VisionLayerNormWeights norm1;
    VisionLinearWeights qkv;   // [3 * hidden, hidden]
    VisionLinearWeights proj;  // [hidden, hidden]
    VisionLayerNormWeights norm2;
    VisionLinearWeights fc1;   // [inter, hidden]
    VisionLinearWeights fc2;   // [hidden, inter]
};

struct VisionMergerWeights {
    VisionLayerNormWeights norm;  // [hidden] (use_postshuffle_norm = false)
    VisionLinearWeights fc1;      // [hidden * merge^2, hidden * merge^2]
    VisionLinearWeights fc2;      // [out_hidden, hidden * merge^2]
};

class VisionWeights {
public:
    static bool has_vision_tensors(const SafetensorsModel& model);
    static VisionWeights load(const SafetensorsModel& model, const VisionConfig& cfg, int device,
                              cudaStream_t stream);

    VisionWeights()                                = default;
    VisionWeights(VisionWeights&&) noexcept        = default;
    VisionWeights& operator=(VisionWeights&&) noexcept = default;

    [[nodiscard]] bool loaded() const noexcept { return buf_.bytes != 0; }
    [[nodiscard]] int device() const noexcept { return device_; }
    [[nodiscard]] std::uint64_t vram_bytes() const noexcept { return buf_.bytes; }
    [[nodiscard]] const VisionConfig& config() const noexcept { return cfg_; }

    [[nodiscard]] const VisionLinearWeights& patch_embed() const noexcept { return patch_embed_; }
    [[nodiscard]] const __nv_bfloat16* pos_embed() const noexcept { return pos_embed_; }
    [[nodiscard]] const std::vector<VisionBlockWeights>& blocks() const noexcept { return blocks_; }
    [[nodiscard]] const VisionMergerWeights& merger() const noexcept { return merger_; }

private:
    int device_ = 0;
    VisionConfig cfg_{};
    DeviceBuffer buf_;
    VisionLinearWeights patch_embed_{};
    const __nv_bfloat16* pos_embed_ = nullptr;
    std::vector<VisionBlockWeights> blocks_;
    VisionMergerWeights merger_{};
};

}  // namespace qwengine::model
