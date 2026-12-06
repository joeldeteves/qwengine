#include "vision/prompt_expander.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace qwengine::vision {
namespace {

constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::uint64_t hash_pos3d(Pos3D p) noexcept {
    std::uint64_t h = splitmix64(static_cast<std::uint64_t>(static_cast<std::uint32_t>(p.t)));
    h = splitmix64(h ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(p.h)) << 1));
    h = splitmix64(h ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(p.w)) << 2));
    return h;
}

std::uint64_t compute_page_salt_impl(std::int32_t page_idx,
                                     std::span<const Pos3D> positions,
                                     std::span<const ExpandedMediaSpan> media_spans,
                                     std::int32_t page_tokens) noexcept {
    const std::int32_t p0 = page_idx * page_tokens;
    const std::int32_t p1 = p0 + page_tokens;
    bool all_standard_1d  = true;
    for (std::int32_t k = 0; k < page_tokens; ++k) {
        const std::int32_t idx = p0 + k;
        const Pos3D p          = positions[std::size_t(k)];
        if (p.t != idx || p.h != idx || p.w != idx) {
            all_standard_1d = false;
            break;
        }
    }
    bool any_media = false;
    for (const ExpandedMediaSpan& ms : media_spans) {
        if (ms.token_begin < p1 && ms.token_end > p0) {
            any_media = true;
            break;
        }
    }
    if (all_standard_1d && !any_media) {
        return 0ULL;
    }

    std::uint64_t h = splitmix64(0x766973696f6e5047ULL ^ static_cast<std::uint64_t>(page_idx));
    for (std::int32_t k = 0; k < page_tokens; ++k) {
        h = splitmix64(h ^ hash_pos3d(positions[std::size_t(k)]));
    }
    for (const ExpandedMediaSpan& ms : media_spans) {
        if (ms.token_begin < p1 && ms.token_end > p0) {
            h = splitmix64(h ^ ms.content_hash);
            h = splitmix64(h ^ (static_cast<std::uint64_t>(ms.token_begin) << 32) ^
                           static_cast<std::uint64_t>(static_cast<std::uint32_t>(ms.token_end)));
        }
    }
    return h == 0 ? 1ULL : h;
}

}  // namespace

std::uint64_t compute_text_token_tag(std::int32_t idx, std::int32_t pos_1d) noexcept {
    if (pos_1d == idx) return 0ULL;
    const std::uint64_t tag = splitmix64(0x1111ULL ^ hash_pos3d(Pos3D{pos_1d, pos_1d, pos_1d}));
    return tag == 0 ? 1ULL : tag;
}

std::uint64_t compute_decode_page_salt(std::int32_t page_idx,
                                       std::int32_t mrope_pos_delta,
                                       std::int32_t page_tokens) noexcept {
    if (mrope_pos_delta == 0) return 0ULL;
    const std::int32_t p0 = page_idx * page_tokens;
    std::uint64_t h       = splitmix64(0x766973696f6e5047ULL ^ static_cast<std::uint64_t>(page_idx));
    for (std::int32_t k = 0; k < page_tokens; ++k) {
        const std::int32_t v = p0 + k + mrope_pos_delta;
        h = splitmix64(h ^ hash_pos3d(Pos3D{v, v, v}));
    }
    return h == 0 ? 1ULL : h;
}

ExpandedPrompt expand_multimodal_prompt(
    std::span<const TokenId> base_tokens,
    std::span<const PreprocessedMedia> media,
    const std::function<std::vector<TokenId>(std::string_view)>& tokenize_fn,
    const VisionSpecialTokens& special,
    std::int32_t page_tokens) {
    ExpandedPrompt out;
    if (media.empty()) {
        out.token_ids.assign(base_tokens.begin(), base_tokens.end());
        out.mrope_positions.resize(base_tokens.size());
        for (std::size_t i = 0; i < base_tokens.size(); ++i) {
            const auto p = static_cast<std::int32_t>(i);
            out.mrope_positions[i] = Pos3D{p, p, p};
        }
        out.mrope_pos_delta = 0;
        out.token_tags.assign(base_tokens.size(), 0ULL);
        return out;
    }

    const std::int32_t merge = std::max<std::int32_t>(1, special.spatial_merge);
    std::size_t est_tokens   = base_tokens.size();
    for (const auto& m : media) {
        est_tokens += static_cast<std::size_t>(m.merged_tokens(merge)) +
                      static_cast<std::size_t>(m.grid_thw[0]) * 16;
    }
    out.token_ids.reserve(est_tokens);
    out.mrope_positions.reserve(est_tokens);
    out.token_tags.reserve(est_tokens);
    out.media_spans.reserve(media.size());

    auto push_text_token = [&](TokenId tok, std::int32_t& cur) {
        const std::int32_t idx = static_cast<std::int32_t>(out.token_ids.size());
        const Pos3D pos{cur, cur, cur};
        out.token_ids.push_back(tok);
        out.mrope_positions.push_back(pos);
        out.token_tags.push_back(compute_text_token_tag(idx, cur));
        ++cur;
    };

    std::size_t m_idx  = 0;
    std::int32_t cur   = 0;
    std::size_t i      = 0;
    while (i < base_tokens.size()) {
        const bool is_media_marker =
            (i + 2 < base_tokens.size()) &&
            base_tokens[i] == special.vision_start_id &&
            base_tokens[i + 2] == special.vision_end_id &&
            (base_tokens[i + 1] == special.image_token_id ||
             base_tokens[i + 1] == special.video_token_id);

        if (!is_media_marker) {
            push_text_token(base_tokens[i], cur);
            ++i;
            continue;
        }

        if (m_idx >= media.size()) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "chat template produced more media placeholders than attachments");
        }
        const bool marker_is_video = (base_tokens[i + 1] == special.video_token_id);
        const PreprocessedMedia& m = media[m_idx];
        if (m.is_video != marker_is_video) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "media placeholder modality mismatch between template and request");
        }

        const std::int32_t t_grid = m.grid_thw[0];
        const std::int32_t h_m    = m.grid_thw[1] / merge;
        const std::int32_t w_m    = m.grid_thw[2] / merge;
        if (t_grid <= 0 || h_m <= 0 || w_m <= 0 ||
            (m.grid_thw[1] % merge) != 0 || (m.grid_thw[2] % merge) != 0) {
            throw RequestError(RequestErrorKind::InvalidRequest, "invalid preprocessed media grid");
        }

        ExpandedMediaSpan span;
        span.media_index  = m_idx;
        span.is_video     = m.is_video;
        span.grid_thw     = m.grid_thw;
        span.content_hash = m.content_hash;
        span.token_begin  = static_cast<std::int32_t>(out.token_ids.size());
        span.vis_token_indices.reserve(static_cast<std::size_t>(t_grid) *
                                       static_cast<std::size_t>(h_m) *
                                       static_cast<std::size_t>(w_m));

        const TokenId pad_id = m.is_video ? special.video_token_id : special.image_token_id;
        for (std::int32_t f = 0; f < t_grid; ++f) {
            if (m.is_video) {
                const double ts = (static_cast<std::size_t>(f) < m.frame_timestamps.size())
                                      ? m.frame_timestamps[std::size_t(f)]
                                      : static_cast<double>(f);
                char ts_buf[64];
                std::snprintf(ts_buf, sizeof(ts_buf), "<%.1f seconds>", ts);
                const std::vector<TokenId> ts_tokens = tokenize_fn(ts_buf);
                for (TokenId tok : ts_tokens) {
                    push_text_token(tok, cur);
                }
            }

            push_text_token(special.vision_start_id, cur);

            for (std::int32_t r = 0; r < h_m; ++r) {
                for (std::int32_t c = 0; c < w_m; ++c) {
                    const std::int32_t tok_idx = static_cast<std::int32_t>(out.token_ids.size());
                    const Pos3D pos{cur, cur + r, cur + c};
                    span.vis_token_indices.push_back(tok_idx);
                    out.token_ids.push_back(pad_id);
                    out.mrope_positions.push_back(pos);
                    std::uint64_t tag = splitmix64(m.content_hash ^ hash_pos3d(pos));
                    out.token_tags.push_back(tag == 0 ? 1ULL : tag);
                }
            }
            cur += std::max(h_m, w_m);

            push_text_token(special.vision_end_id, cur);
        }

        span.token_end = static_cast<std::int32_t>(out.token_ids.size());
        out.media_spans.push_back(std::move(span));
        ++m_idx;
        i += 3;
    }

    if (m_idx != media.size()) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "chat template produced fewer media placeholders than attachments");
    }

    std::int32_t max_pos = -1;
    for (const Pos3D& p : out.mrope_positions) {
        max_pos = std::max({max_pos, p.t, p.h, p.w});
    }
    out.mrope_pos_delta =
        (max_pos + 1) - static_cast<std::int32_t>(out.token_ids.size());

    const std::int32_t num_pages =
        static_cast<std::int32_t>(out.token_ids.size()) / page_tokens;
    out.page_salts.resize(static_cast<std::size_t>(num_pages), 0ULL);
    for (std::int32_t pg = 0; pg < num_pages; ++pg) {
        const auto pos_slice = std::span<const Pos3D>(out.mrope_positions)
                                   .subspan(static_cast<std::size_t>(pg) * page_tokens,
                                            static_cast<std::size_t>(page_tokens));
        out.page_salts[std::size_t(pg)] =
            compute_page_salt_impl(pg, pos_slice, out.media_spans, page_tokens);
    }

    return out;
}

}  // namespace qwengine::vision
