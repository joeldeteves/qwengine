#pragma once

#include "vision/image_processor.h"
#include "vision/media_acquire.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace qwengine::vision {

struct VideoDecodeConfig {
    double target_fps             = 2.0;
    int32_t min_frames            = 4;
    int32_t max_frames            = 64;
    int32_t patch_size            = 16;
    int32_t temporal_patch_size   = 2;
    int32_t spatial_merge_size    = 2;
    int64_t frame_min_pixels      = 65536;
    int64_t frame_max_pixels      = 262144;
    int timeout_s                 = 30;
    std::array<float, 3> mean     = {0.5f, 0.5f, 0.5f};
    std::array<float, 3> std_dev  = {0.5f, 0.5f, 0.5f};
};

// Decode an encoded video container (.mp4/.webm/.mkv/.mov) via ffprobe + ffmpeg subprocesses.
// Never invokes a shell; uses fork+execvp with explicit argv and bounded stdout/timeout.
[[nodiscard]] PreprocessedMedia preprocess_video_container(
    std::span<const std::uint8_t> container_bytes, const VideoDecodeConfig& cfg,
    std::optional<double> requested_fps = std::nullopt);

// Decode a frame-array video (list of image URLs / data URIs) in-process via stb_image.
[[nodiscard]] PreprocessedMedia preprocess_video_frames(
    const std::vector<std::string>& frame_urls, const MediaAcquireConfig& acquire_cfg,
    const VideoDecodeConfig& cfg, std::optional<double> source_fps = std::nullopt);

}  // namespace qwengine::vision
