#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace qwengine::vision {

struct RgbImage {
    int width  = 0;
    int height = 0;
    std::vector<std::uint8_t> rgb;  // tightly packed RGB24: height * width * 3
};

struct ImagePreprocessConfig {
    int32_t patch_size           = 16;
    int32_t temporal_patch_size  = 2;
    int32_t spatial_merge_size   = 2;
    int64_t min_pixels           = 65536;
    int64_t max_pixels           = 1048576;
    std::array<float, 3> mean    = {0.5f, 0.5f, 0.5f};
    std::array<float, 3> std_dev = {0.5f, 0.5f, 0.5f};
};

struct PreprocessedMedia {
    bool is_video = false;
    std::array<int32_t, 3> grid_thw{1, 0, 0};  // [T_grid, H_grid, W_grid]
    // Normalized BF16 patch rows stored as raw uint16_t IEEE-754 BF16 bits:
    // shape [T_grid * H_grid * W_grid, 3 * 2 * 16 * 16 (= 1536)] in spatial-merge block order.
    std::vector<std::uint16_t> patches_bf16;
    // Video only: midpoint timestamp (seconds) per temporal pair [T_grid].
    std::vector<double> frame_timestamps;
    // Deterministic 64-bit content digest over grid_thw + patches_bf16 + frame_timestamps.
    std::uint64_t content_hash = 0;

    [[nodiscard]] int32_t num_patches() const noexcept {
        return grid_thw[0] * grid_thw[1] * grid_thw[2];
    }
    [[nodiscard]] int32_t merged_tokens(int32_t spatial_merge = 2) const noexcept {
        return grid_thw[0] * (grid_thw[1] / spatial_merge) * (grid_thw[2] / spatial_merge);
    }
};

// Decode JPEG/PNG/BMP/GIF/TGA/PSD/PNM (and WebP when libwebp is linked) into RGB24.
[[nodiscard]] RgbImage decode_image_bytes(std::span<const std::uint8_t> bytes);

// Qwen2VLImageProcessorFast.smart_resize: returns {h_bar, w_bar} multiples of `factor`.
[[nodiscard]] std::pair<int32_t, int32_t> smart_resize(int32_t height, int32_t width,
                                                       int32_t factor, int64_t min_pixels,
                                                       int64_t max_pixels);

// Exact PIL / torchvision bicubic (Keys a=-0.5, antialias when downsampling) RGB24 resizer.
[[nodiscard]] RgbImage resize_bicubic_rgb(const RgbImage& src, int32_t dst_h, int32_t dst_w);

// Pack 1 or more RGB24 frames (all already resized to h_bar x w_bar) into BF16 patches + hash.
[[nodiscard]] PreprocessedMedia pack_frames_to_patches(
    std::span<const RgbImage> frames, const ImagePreprocessConfig& cfg, bool is_video,
    std::vector<double> frame_timestamps = {});

// End-to-end still image decode + smart_resize + bicubic + normalize + BF16 patch pack.
[[nodiscard]] PreprocessedMedia preprocess_image_bytes(std::span<const std::uint8_t> bytes,
                                                       const ImagePreprocessConfig& cfg);

// Compute 64-bit FNV-1a / SplitMix64 digest of preprocessed media.
[[nodiscard]] std::uint64_t compute_media_content_hash(const PreprocessedMedia& m) noexcept;

}  // namespace qwengine::vision
