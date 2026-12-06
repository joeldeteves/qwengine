#pragma once

// Typed model configuration read from a Hugging Face model directory's config.json and
// generation_config.json and validated against qwengine::dims.
#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace qwengine::model {

struct SamplingDefaults {
    float temperature  = 1.0f;
    float top_p        = 0.95f;
    std::int32_t top_k = 20;
};

struct VisionConfig {
    bool present                   = false;
    std::int32_t depth             = 27;
    std::int32_t hidden_size       = 1152;
    std::int32_t num_heads         = 16;
    std::int32_t intermediate_size = 4304;
    std::int32_t out_hidden_size   = 2048;
    std::int32_t in_channels       = 3;
    std::int32_t patch_size        = 16;
    std::int32_t temporal_patch    = 2;
    std::int32_t spatial_merge     = 2;
    std::int32_t num_pos_embeds    = 2304;
    float rope_theta               = 10000.0f;
    std::int32_t image_token_id    = 248056;
    std::int32_t video_token_id    = 248057;
    std::int32_t vision_start_id   = 248053;
    std::int32_t vision_end_id     = 248054;
    std::int64_t min_pixels        = 65536;
    std::int64_t max_pixels        = 16777216;
    std::array<float, 3> image_mean = {0.5f, 0.5f, 0.5f};
    std::array<float, 3> image_std  = {0.5f, 0.5f, 0.5f};
};

struct ModelConfig {
    std::int32_t hidden        = 0;
    std::int32_t streams       = 0;  // hc_count
    std::int32_t layers        = 0;
    std::int32_t vocab         = 0;
    float rms_eps              = 0;
    std::int32_t max_positions = 0;
    std::vector<bool> qsa_layer;  // per layer: full (QSA) attention vs GDN

    std::int32_t gr_lowrank = 0;

    std::int32_t gdn_qk_heads   = 0;
    std::int32_t gdn_v_heads    = 0;
    std::int32_t gdn_head_dim   = 0;
    std::int32_t gdn_conv_width = 0;

    std::int32_t qsa_heads          = 0;
    std::int32_t qsa_kv_heads       = 0;
    std::int32_t qsa_head_dim       = 0;
    std::int32_t rotary_dim         = 0;  // head_dim * partial_rotary_factor
    float rope_theta                = 0;
    std::int32_t indexer_heads      = 0;
    std::int32_t indexer_head_dim   = 0;
    std::int32_t indexer_block      = 0;  // compress ratio
    std::int32_t indexer_top_blocks = 0;  // budget / compress ratio

    std::int32_t experts      = 0;
    std::int32_t top_k        = 0;
    bool norm_topk_prob       = true;
    std::int32_t expert_inter = 0;
    std::int32_t shared_inter = 0;

    std::int32_t ple_layer     = 0;  // zero-based decoder layer index
    std::int32_t ple_conv_taps = 0;
    std::int32_t mtp_layers    = 0;
    float mtp_rope_theta       = 0;

    std::array<std::int32_t, 3> mrope_section = {11, 11, 10};
    bool mrope_interleaved                    = true;
    VisionConfig vision;

    std::vector<std::int32_t> eos_token_ids;
    std::int32_t pad_token_id = -1;
    SamplingDefaults sampling;

    static ModelConfig from_model_dir(const std::filesystem::path& model_dir);
};

}  // namespace qwengine::model
