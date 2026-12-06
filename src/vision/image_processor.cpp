#include "vision/image_processor.h"

#include "qwengine/types.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb/stb_image.h"

#ifdef QWENGINE_HAVE_WEBP
#include <webp/decode.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace qwengine::vision {
namespace {

constexpr int64_t kMaxRawDecodedPixels = 256LL * 1024LL * 1024LL;  // 256 MP bomb guard
constexpr int32_t kMaxImageDim         = 32768;

[[noreturn]] void bad_request(const std::string& msg) {
    throw qwengine::RequestError(qwengine::RequestErrorKind::InvalidRequest, msg);
}

// Python-compatible round-half-to-even.
int64_t round_half_to_even(double x) {
    const double f = std::floor(x);
    const double d = x - f;
    if (d < 0.5) return static_cast<int64_t>(f);
    if (d > 0.5) return static_cast<int64_t>(f) + 1;
    const int64_t fi = static_cast<int64_t>(f);
    return (fi & 1LL) == 0 ? fi : (fi + 1);
}

// IEEE-754 float32 -> BF16 round-to-nearest-even.
inline std::uint16_t float_to_bf16_rn(float f) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
    }
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

// Keys bicubic filter (a = -0.5, identical to PIL BICUBIC & torchvision antialias=True).
inline double bicubic_kernel(double x) noexcept {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    }
    if (x < 2.0) {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    }
    return 0.0;
}

struct ResampleCoeffs {
    int32_t out_len = 0;
    int32_t max_k   = 0;
    std::vector<int32_t> bounds;  // [out_len * 2]: {xmin, ksize}
    std::vector<float> weights;   // [out_len * max_k]
};

ResampleCoeffs build_bicubic_coeffs(int32_t in_size, int32_t out_size) {
    ResampleCoeffs c;
    c.out_len = out_size;
    const double scale  = static_cast<double>(in_size) / static_cast<double>(out_size);
    const double filter_scale = std::max(1.0, scale);
    const double support      = 2.0 * filter_scale;
    c.max_k                   = static_cast<int32_t>(std::ceil(support)) * 2 + 1;
    c.bounds.resize(static_cast<std::size_t>(out_size) * 2);
    c.weights.assign(static_cast<std::size_t>(out_size) * static_cast<std::size_t>(c.max_k), 0.0f);

    const double inv_scale = 1.0 / filter_scale;
    for (int32_t i = 0; i < out_size; ++i) {
        const double center = (static_cast<double>(i) + 0.5) * scale;
        int32_t xmin        = static_cast<int32_t>(std::floor(center - support + 0.5));
        int32_t xmax        = static_cast<int32_t>(std::floor(center + support + 0.5));
        if (xmin < 0) xmin = 0;
        if (xmax > in_size) xmax = in_size;
        const int32_t ksize = std::max<int32_t>(0, xmax - xmin);

        double wsum = 0.0;
        float* wrow = c.weights.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(c.max_k);
        for (int32_t k = 0; k < ksize; ++k) {
            const double dist = (static_cast<double>(xmin + k) + 0.5 - center) * inv_scale;
            const double w    = bicubic_kernel(dist);
            wrow[k]           = static_cast<float>(w);
            wsum += w;
        }
        if (wsum != 0.0) {
            const float inv = static_cast<float>(1.0 / wsum);
            for (int32_t k = 0; k < ksize; ++k) wrow[k] *= inv;
        }
        c.bounds[static_cast<std::size_t>(i) * 2]     = xmin;
        c.bounds[static_cast<std::size_t>(i) * 2 + 1] = ksize;
    }
    return c;
}

inline std::uint8_t clamp_u8(float v) noexcept {
    if (v <= 0.0f) return 0;
    if (v >= 255.0f) return 255;
    return static_cast<std::uint8_t>(std::lrintf(v));
}

bool is_webp_magic(std::span<const std::uint8_t> b) noexcept {
    return b.size() >= 12 && std::memcmp(b.data(), "RIFF", 4) == 0 &&
           std::memcmp(b.data() + 8, "WEBP", 4) == 0;
}

std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

}  // namespace

RgbImage decode_image_bytes(std::span<const std::uint8_t> bytes) {
    if (bytes.empty()) bad_request("empty image payload");
    if (bytes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        bad_request("image payload exceeds 2 GiB decoder limit");
    }

    if (is_webp_magic(bytes)) {
#ifdef QWENGINE_HAVE_WEBP
        int w = 0, h = 0;
        if (!WebPGetInfo(bytes.data(), bytes.size(), &w, &h)) {
            bad_request("invalid WebP image header");
        }
        if (w <= 0 || h <= 0 || w > kMaxImageDim || h > kMaxImageDim ||
            int64_t(w) * int64_t(h) > kMaxRawDecodedPixels) {
            bad_request("WebP image dimensions out of bounds");
        }
        RgbImage img;
        img.width  = w;
        img.height = h;
        img.rgb.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3u);
        if (!WebPDecodeRGBInto(bytes.data(), bytes.size(), img.rgb.data(), img.rgb.size(), w * 3)) {
            bad_request("failed to decode WebP image");
        }
        return img;
#else
        bad_request("WebP image decoding is unavailable (built without libwebp)");
#endif
    }

    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp)) {
        bad_request(std::string("failed to parse image header: ") +
                    (stbi_failure_reason() ? stbi_failure_reason() : "unsupported format"));
    }
    if (w <= 0 || h <= 0 || w > kMaxImageDim || h > kMaxImageDim ||
        int64_t(w) * int64_t(h) > kMaxRawDecodedPixels) {
        bad_request("image dimensions out of bounds (" + std::to_string(w) + "x" +
                    std::to_string(h) + ")");
    }
    unsigned char* raw =
        stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 3);
    if (!raw) {
        bad_request(std::string("failed to decode image: ") +
                    (stbi_failure_reason() ? stbi_failure_reason() : "corrupt data"));
    }
    RgbImage img;
    img.width  = w;
    img.height = h;
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3u;
    img.rgb.assign(raw, raw + n);
    stbi_image_free(raw);
    return img;
}

std::pair<int32_t, int32_t> smart_resize(int32_t height, int32_t width, int32_t factor,
                                         int64_t min_pixels, int64_t max_pixels) {
    if (height <= 0 || width <= 0) bad_request("image dimensions must be positive");
    if (factor <= 0) bad_request("smart_resize factor must be positive");
    const double aspect =
        static_cast<double>(std::max(height, width)) / static_cast<double>(std::min(height, width));
    if (aspect > 200.0) {
        bad_request("image aspect ratio exceeds 200:1 (" + std::to_string(width) + "x" +
                    std::to_string(height) + ")");
    }
    int64_t h_bar = std::max<int64_t>(
        factor, round_half_to_even(static_cast<double>(height) / static_cast<double>(factor)) *
                    factor);
    int64_t w_bar = std::max<int64_t>(
        factor, round_half_to_even(static_cast<double>(width) / static_cast<double>(factor)) *
                    factor);

    if (h_bar * w_bar > max_pixels) {
        const double beta =
            std::sqrt((static_cast<double>(height) * static_cast<double>(width)) /
                      static_cast<double>(max_pixels));
        h_bar = std::max<int64_t>(
            factor, static_cast<int64_t>(std::floor(static_cast<double>(height) / beta / factor)) *
                        factor);
        w_bar = std::max<int64_t>(
            factor, static_cast<int64_t>(std::floor(static_cast<double>(width) / beta / factor)) *
                        factor);
    } else if (h_bar * w_bar < min_pixels) {
        const double beta =
            std::sqrt(static_cast<double>(min_pixels) /
                      (static_cast<double>(height) * static_cast<double>(width)));
        h_bar = static_cast<int64_t>(std::ceil(static_cast<double>(height) * beta / factor)) *
                factor;
        w_bar = static_cast<int64_t>(std::ceil(static_cast<double>(width) * beta / factor)) *
                factor;
    }
    return {static_cast<int32_t>(h_bar), static_cast<int32_t>(w_bar)};
}

RgbImage resize_bicubic_rgb(const RgbImage& src, int32_t dst_h, int32_t dst_w) {
    if (src.width == dst_w && src.height == dst_h) return src;
    if (src.width <= 0 || src.height <= 0 || dst_w <= 0 || dst_h <= 0) {
        bad_request("invalid dimensions for bicubic resize");
    }

    const ResampleCoeffs cx = build_bicubic_coeffs(src.width, dst_w);
    const ResampleCoeffs cy = build_bicubic_coeffs(src.height, dst_h);

    // Horizontal pass: src [src_h, src_w, 3] -> tmp [src_h, dst_w, 3] in FP32.
    std::vector<float> tmp(static_cast<std::size_t>(src.height) * static_cast<std::size_t>(dst_w) *
                           3u);
    for (int32_t y = 0; y < src.height; ++y) {
        const std::uint8_t* srow =
            src.rgb.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(src.width) * 3u;
        float* drow =
            tmp.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_w) * 3u;
        for (int32_t x = 0; x < dst_w; ++x) {
            const int32_t xmin  = cx.bounds[static_cast<std::size_t>(x) * 2];
            const int32_t ksize = cx.bounds[static_cast<std::size_t>(x) * 2 + 1];
            const float* wrow =
                cx.weights.data() + static_cast<std::size_t>(x) * static_cast<std::size_t>(cx.max_k);
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int32_t k = 0; k < ksize; ++k) {
                const float w       = wrow[k];
                const std::size_t o = static_cast<std::size_t>(xmin + k) * 3u;
                r += w * static_cast<float>(srow[o]);
                g += w * static_cast<float>(srow[o + 1]);
                b += w * static_cast<float>(srow[o + 2]);
            }
            const std::size_t d = static_cast<std::size_t>(x) * 3u;
            drow[d]             = r;
            drow[d + 1]         = g;
            drow[d + 2]         = b;
        }
    }

    // Vertical pass: tmp [src_h, dst_w, 3] -> dst [dst_h, dst_w, 3] uint8.
    RgbImage dst;
    dst.width  = dst_w;
    dst.height = dst_h;
    dst.rgb.resize(static_cast<std::size_t>(dst_h) * static_cast<std::size_t>(dst_w) * 3u);
    for (int32_t y = 0; y < dst_h; ++y) {
        const int32_t ymin  = cy.bounds[static_cast<std::size_t>(y) * 2];
        const int32_t ksize = cy.bounds[static_cast<std::size_t>(y) * 2 + 1];
        const float* wrow =
            cy.weights.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(cy.max_k);
        std::uint8_t* drow =
            dst.rgb.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_w) * 3u;
        for (int32_t x = 0; x < dst_w; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            const std::size_t x3 = static_cast<std::size_t>(x) * 3u;
            for (int32_t k = 0; k < ksize; ++k) {
                const float w = wrow[k];
                const float* srow =
                    tmp.data() +
                    static_cast<std::size_t>(ymin + k) * static_cast<std::size_t>(dst_w) * 3u + x3;
                r += w * srow[0];
                g += w * srow[1];
                b += w * srow[2];
            }
            drow[x3]     = clamp_u8(r);
            drow[x3 + 1] = clamp_u8(g);
            drow[x3 + 2] = clamp_u8(b);
        }
    }
    return dst;
}

std::uint64_t compute_media_content_hash(const PreprocessedMedia& m) noexcept {
    std::uint64_t h = 0xcbf29ce484222325ull;
    auto mix        = [&](std::uint64_t v) {
        h ^= v;
        h *= 0x100000001b3ull;
    };
    mix(m.is_video ? 1ull : 0ull);
    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(m.grid_thw[0])));
    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(m.grid_thw[1])));
    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(m.grid_thw[2])));
    for (double ts : m.frame_timestamps) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &ts, sizeof(bits));
        mix(bits);
    }
    const std::size_t n = m.patches_bf16.size();
    std::size_t i       = 0;
    for (; i + 4 <= n; i += 4) {
        std::uint64_t w = 0;
        std::memcpy(&w, m.patches_bf16.data() + i, sizeof(w));
        mix(w);
    }
    for (; i < n; ++i) mix(m.patches_bf16[i]);
    return splitmix64(h);
}

PreprocessedMedia pack_frames_to_patches(std::span<const RgbImage> frames,
                                         const ImagePreprocessConfig& cfg, bool is_video,
                                         std::vector<double> frame_timestamps) {
    if (frames.empty()) bad_request("pack_frames_to_patches: empty frame list");
    const int32_t H = frames[0].height;
    const int32_t W = frames[0].width;
    const int32_t P = cfg.patch_size;
    const int32_t T = cfg.temporal_patch_size;
    const int32_t M = cfg.spatial_merge_size;
    if (H % (P * M) != 0 || W % (P * M) != 0) {
        bad_request("resized frame dimensions must be divisible by patch_size * spatial_merge_size");
    }
    for (const auto& f : frames) {
        if (f.height != H || f.width != W ||
            f.rgb.size() != static_cast<std::size_t>(H) * static_cast<std::size_t>(W) * 3u) {
            bad_request("inconsistent frame dimensions in video");
        }
    }

    // Pad frame count to a multiple of temporal_patch_size (2) by repeating the last frame.
    const std::size_t raw_f = frames.size();
    const std::size_t pad_f = ((raw_f + static_cast<std::size_t>(T) - 1) /
                               static_cast<std::size_t>(T)) *
                              static_cast<std::size_t>(T);
    const int32_t grid_t = static_cast<int32_t>(pad_f / static_cast<std::size_t>(T));
    const int32_t grid_h = H / P;
    const int32_t grid_w = W / P;
    const int32_t patch_dim = 3 * T * P * P;  // 1536

    PreprocessedMedia out;
    out.is_video         = is_video;
    out.grid_thw         = {grid_t, grid_h, grid_w};
    out.frame_timestamps = std::move(frame_timestamps);
    out.patches_bf16.resize(static_cast<std::size_t>(grid_t) * static_cast<std::size_t>(grid_h) *
                            static_cast<std::size_t>(grid_w) * static_cast<std::size_t>(patch_dim));

    // Precompute uint8 -> normalized BF16 lookup tables per channel for fast exact packing.
    std::array<std::array<std::uint16_t, 256>, 3> lut{};
    for (int c = 0; c < 3; ++c) {
        const float inv_255 = 1.0f / 255.0f;
        const float inv_std = 1.0f / cfg.std_dev[std::size_t(c)];
        const float mean    = cfg.mean[std::size_t(c)];
        for (int v = 0; v < 256; ++v) {
            const float norm = (static_cast<float>(v) * inv_255 - mean) * inv_std;
            lut[std::size_t(c)][std::size_t(v)] = float_to_bf16_rn(norm);
        }
    }

    const int32_t blocks_h = grid_h / M;
    const int32_t blocks_w = grid_w / M;
    std::size_t dst_row    = 0;

    for (int32_t tg = 0; tg < grid_t; ++tg) {
        const std::uint8_t* f_ptrs[2];
        for (int32_t dt = 0; dt < T; ++dt) {
            const std::size_t fi = std::min<std::size_t>(
                static_cast<std::size_t>(tg * T + dt), raw_f - 1);
            f_ptrs[dt] = frames[fi].rgb.data();
        }
        for (int32_t br = 0; br < blocks_h; ++br) {
            for (int32_t bc = 0; bc < blocks_w; ++bc) {
                for (int32_t ir = 0; ir < M; ++ir) {
                    const int32_t py0 = (br * M + ir) * P;
                    for (int32_t ic = 0; ic < M; ++ic) {
                        const int32_t px0 = (bc * M + ic) * P;
                        std::uint16_t* dst =
                            out.patches_bf16.data() + dst_row * static_cast<std::size_t>(patch_dim);
                        ++dst_row;
                        for (int c = 0; c < 3; ++c) {
                            const auto& clut = lut[std::size_t(c)];
                            for (int dt = 0; dt < T; ++dt) {
                                const std::uint8_t* fbase = f_ptrs[dt];
                                std::uint16_t* d =
                                    dst + static_cast<std::size_t>((c * T + dt) * P * P);
                                for (int pr = 0; pr < P; ++pr) {
                                    const std::uint8_t* row =
                                        fbase +
                                        (static_cast<std::size_t>(py0 + pr) *
                                             static_cast<std::size_t>(W) +
                                         static_cast<std::size_t>(px0)) *
                                            3u +
                                        static_cast<std::size_t>(c);
                                    for (int pc = 0; pc < P; ++pc) {
                                        d[pr * P + pc] = clut[row[static_cast<std::size_t>(pc) * 3u]];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    out.content_hash = compute_media_content_hash(out);
    return out;
}

PreprocessedMedia preprocess_image_bytes(std::span<const std::uint8_t> bytes,
                                         const ImagePreprocessConfig& cfg) {
    RgbImage raw = decode_image_bytes(bytes);
    const int32_t factor = cfg.patch_size * cfg.spatial_merge_size;
    const auto [h_bar, w_bar] =
        smart_resize(raw.height, raw.width, factor, cfg.min_pixels, cfg.max_pixels);
    RgbImage resized = resize_bicubic_rgb(raw, h_bar, w_bar);
    std::array<RgbImage, 1> single{std::move(resized)};
    return pack_frames_to_patches(single, cfg, /*is_video=*/false);
}

}  // namespace qwengine::vision
