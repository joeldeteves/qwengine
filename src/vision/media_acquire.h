#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace qwengine::vision {

struct MediaAcquireConfig {
    bool allow_remote_media       = false;
    bool allow_private_media_urls = false;
    std::size_t max_media_bytes   = 64ull * 1024ull * 1024ull;  // 64 MiB
    long connect_timeout_s        = 5;
    long total_timeout_s          = 15;
    int max_redirects             = 3;
};

struct AcquiredMedia {
    std::vector<std::uint8_t> bytes;
    std::string mime_type;
};

// True when compiled with libcurl support for --allow-remote-media.
[[nodiscard]] bool have_curl_support() noexcept;

// Decode base64 text (whitespace tolerated) into raw bytes, rejecting > max_bytes.
[[nodiscard]] std::vector<std::uint8_t> decode_base64(std::string_view input,
                                                      std::size_t max_bytes);

// Acquire media bytes from a data:<mime>;base64,... URI or (when allowed) http(s):// URL.
// Throws qwengine::RequestError(InvalidRequest, ...) on policy/validation/fetch failure.
[[nodiscard]] AcquiredMedia acquire_media(std::string_view url, const MediaAcquireConfig& cfg);

}  // namespace qwengine::vision
