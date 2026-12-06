#pragma once

#include "vision/image_processor.h"

#include <qwengine/types.h>

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

namespace qwengine::vision {

struct Pos3D {
    std::int32_t t = 0;
    std::int32_t h = 0;
    std::int32_t w = 0;

    [[nodiscard]] friend constexpr bool operator==(Pos3D a, Pos3D b) noexcept {
        return a.t == b.t && a.h == b.h && a.w == b.w;
    }
};

struct VisionSpecialTokens {
    std::int32_t vision_start_id = 248053;
    std::int32_t vision_end_id   = 248054;
    std::int32_t image_token_id  = 248056;
    std::int32_t video_token_id  = 248057;
    std::int32_t spatial_merge   = 2;
};

struct ExpandedMediaSpan {
    std::size_t media_index = 0;
    bool is_video           = false;
    std::array<std::int32_t, 3> grid_thw{1, 0, 0};
    std::uint64_t content_hash = 0;
    // Token index range [token_begin, token_end) in the expanded prompt covered by this media item.
    std::int32_t token_begin = 0;
    std::int32_t token_end   = 0;
    // Exact expanded-prompt token positions of every visual pad token (in ViT output order).
    std::vector<std::int32_t> vis_token_indices;
};

struct ExpandedPrompt {
    std::vector<TokenId> token_ids;
    std::vector<Pos3D> mrope_positions;
    std::int32_t mrope_pos_delta = 0;
    std::vector<ExpandedMediaSpan> media_spans;
    // Per-64-token-page multimodal content + M-RoPE salt (0 for pure-text standard-1D pages).
    std::vector<std::uint64_t> page_salts;
    // Per-token identity tag (0 for pure-text 1D tokens) for single-slot SessionStore prefix checks.
    std::vector<std::uint64_t> token_tags;
};

// Expands template-emitted [vision_start, image_pad/video_pad, vision_end] placeholders into
// exact visual pad token sequences (+ video timestamps "<%.1f seconds>"), computes 3D M-RoPE
// coordinates + mrope_pos_delta matching Qwen4ExpModel.get_rope_index, and derives collision-free
// 64-token APC page salts.
[[nodiscard]] ExpandedPrompt expand_multimodal_prompt(
    std::span<const TokenId> base_tokens,
    std::span<const PreprocessedMedia> media,
    const std::function<std::vector<TokenId>(std::string_view)>& tokenize_fn,
    const VisionSpecialTokens& special = {},
    std::int32_t page_tokens = 64);

// Computes the exact page salt for a post-prompt decode page `page_idx` whose 64 tokens sit at
// standard 1D positions shifted by `mrope_pos_delta` (matches expand_multimodal_prompt's salt for
// post-media text pages, so multi-turn follow-ups reuse cached assistant output pages too).
[[nodiscard]] std::uint64_t compute_decode_page_salt(std::int32_t page_idx,
                                                     std::int32_t mrope_pos_delta,
                                                     std::int32_t page_tokens = 64) noexcept;

// Per-token identity tag for a 1D text/decode token at sequence index `idx` with 3D pos
// `(pos_1d, pos_1d, pos_1d)` (0 when `pos_1d == idx`).
[[nodiscard]] std::uint64_t compute_text_token_tag(std::int32_t idx,
                                                   std::int32_t pos_1d) noexcept;

}  // namespace qwengine::vision
