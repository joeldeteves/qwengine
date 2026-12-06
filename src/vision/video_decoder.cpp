#include "vision/video_decoder.h"

#include "qwengine/types.h"

#include <nlohmann/json.hpp>

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace qwengine::vision {
namespace {

[[noreturn]] void bad_request(const std::string& msg) {
    throw qwengine::RequestError(qwengine::RequestErrorKind::InvalidRequest, msg);
}

struct TempFile {
    std::string path;
    TempFile() = default;
    ~TempFile() {
        if (!path.empty()) ::unlink(path.c_str());
    }
    TempFile(const TempFile&)            = delete;
    TempFile& operator=(const TempFile&) = delete;
    TempFile(TempFile&& o) noexcept : path(std::move(o.path)) { o.path.clear(); }
    TempFile& operator=(TempFile&& o) noexcept {
        if (this != &o) {
            if (!path.empty()) ::unlink(path.c_str());
            path = std::move(o.path);
            o.path.clear();
        }
        return *this;
    }
};

TempFile write_temp_file(std::span<const std::uint8_t> data) {
    char tmpl[] = "/tmp/qwengine-vid-XXXXXX";
    const int fd = ::mkstemp(tmpl);
    if (fd < 0) bad_request("failed to create temporary file for video decoding");
    TempFile tf;
    tf.path = tmpl;

    std::size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            bad_request("failed to write temporary video file");
        }
        off += static_cast<std::size_t>(n);
    }
    ::close(fd);
    return tf;
}

struct SubprocessResult {
    int exit_code = -1;
    bool not_found = false;
    bool timed_out = false;
    bool overflow  = false;
    std::vector<std::uint8_t> stdout_bytes;
    std::string stderr_text;
};

SubprocessResult run_subprocess(const std::vector<std::string>& args, std::size_t max_stdout_bytes,
                                int timeout_s) {
    int out_pipe[2]{-1, -1};
    int err_pipe[2]{-1, -1};
    int exec_pipe[2]{-1, -1};
    if (::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0 || ::pipe(exec_pipe) != 0) {
        bad_request("failed to create pipes for video decoder subprocess");
    }
    ::fcntl(exec_pipe[1], F_SETFD, FD_CLOEXEC);

    const pid_t pid = ::fork();
    if (pid < 0) {
        for (int fd : {out_pipe[0], out_pipe[1], err_pipe[0], err_pipe[1], exec_pipe[0], exec_pipe[1]})
            if (fd >= 0) ::close(fd);
        bad_request("fork() failed for video decoder subprocess");
    }
    if (pid == 0) {
        // Child: wire stdout/stderr, redirect stdin to /dev/null, execvp directly.
        const int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::close(devnull);
        }
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        ::close(exec_pipe[0]);

        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        const int err = errno;
        const ssize_t wr = ::write(exec_pipe[1], &err, sizeof(err));
        (void)wr;
        ::_exit(127);
    }

    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    ::close(exec_pipe[1]);

    SubprocessResult res;
    int exec_err = 0;
    if (::read(exec_pipe[0], &exec_err, sizeof(exec_err)) == sizeof(exec_err)) {
        if (exec_err == ENOENT) res.not_found = true;
    }
    ::close(exec_pipe[0]);

    ::fcntl(out_pipe[0], F_SETFL, O_NONBLOCK);
    ::fcntl(err_pipe[0], F_SETFL, O_NONBLOCK);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
    bool out_open       = true;
    bool err_open       = true;
    std::array<std::uint8_t, 65536> buf{};

    while (out_open || err_open) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            res.timed_out = true;
            ::kill(pid, SIGKILL);
            break;
        }
        const int rem_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        struct pollfd pfds[2]{};
        nfds_t nfds = 0;
        int out_idx = -1, err_idx = -1;
        if (out_open) {
            out_idx           = static_cast<int>(nfds);
            pfds[nfds].fd     = out_pipe[0];
            pfds[nfds].events = POLLIN;
            ++nfds;
        }
        if (err_open) {
            err_idx           = static_cast<int>(nfds);
            pfds[nfds].fd     = err_pipe[0];
            pfds[nfds].events = POLLIN;
            ++nfds;
        }
        const int pr = ::poll(pfds, nfds, std::min(rem_ms, 250));
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;

        if (out_idx >= 0 && (pfds[out_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
            while (true) {
                const ssize_t n = ::read(out_pipe[0], buf.data(), buf.size());
                if (n > 0) {
                    if (res.stdout_bytes.size() + static_cast<std::size_t>(n) > max_stdout_bytes) {
                        res.overflow = true;
                        ::kill(pid, SIGKILL);
                        out_open = false;
                        err_open = false;
                        break;
                    }
                    res.stdout_bytes.insert(res.stdout_bytes.end(), buf.data(), buf.data() + n);
                } else if (n == 0) {
                    out_open = false;
                    break;
                } else {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    out_open = false;
                    break;
                }
            }
        }
        if (err_idx >= 0 && (pfds[err_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
            while (true) {
                const ssize_t n = ::read(err_pipe[0], buf.data(), buf.size());
                if (n > 0) {
                    if (res.stderr_text.size() < 4096) {
                        res.stderr_text.append(reinterpret_cast<const char*>(buf.data()),
                                               static_cast<std::size_t>(n));
                    }
                } else if (n == 0) {
                    err_open = false;
                    break;
                } else {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    err_open = false;
                    break;
                }
            }
        }
    }

    ::close(out_pipe[0]);
    ::close(err_pipe[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
    return res;
}

double parse_rational(const std::string& s) {
    if (s.empty()) return 0.0;
    const std::size_t slash = s.find('/');
    try {
        if (slash == std::string::npos) return std::stod(s);
        const double num = std::stod(s.substr(0, slash));
        const double den = std::stod(s.substr(slash + 1));
        return (den > 0.0) ? (num / den) : 0.0;
    } catch (...) {
        return 0.0;
    }
}

// Compute Qwen3VLVideoProcessor linspace frame indices and per-pair midpoint timestamps.
std::vector<int32_t> sample_frame_indices(int32_t total_frames, double source_fps,
                                          double target_fps, int32_t min_frames,
                                          int32_t max_frames) {
    if (total_frames <= 0) bad_request("video contains zero frames");
    int32_t nframes = static_cast<int32_t>(
        std::llround(static_cast<double>(total_frames) / source_fps * target_fps));
    nframes = std::max(min_frames, std::min({nframes, max_frames, total_frames}));
    if (nframes <= 0) nframes = 1;
    // Keep even count when possible (matches temporal_patch_size = 2).
    if (nframes > 1 && (nframes & 1) == 1) {
        if (nframes + 1 <= std::min(max_frames, total_frames)) ++nframes;
        else --nframes;
    }

    std::vector<int32_t> indices(static_cast<std::size_t>(nframes));
    if (nframes == 1) {
        indices[0] = 0;
    } else {
        const double step = static_cast<double>(total_frames - 1) / static_cast<double>(nframes - 1);
        for (int32_t i = 0; i < nframes; ++i) {
            indices[static_cast<std::size_t>(i)] = static_cast<int32_t>(std::floor(step * i + 1e-9));
        }
    }
    return indices;
}

std::vector<double> compute_pair_timestamps(const std::vector<int32_t>& indices,
                                            double source_fps) {
    const double fps = source_fps > 0.0 ? source_fps : 24.0;
    std::vector<int32_t> padded = indices;
    if (padded.size() % 2 == 1) padded.push_back(padded.back());
    std::vector<double> ts;
    ts.reserve(padded.size() / 2);
    for (std::size_t i = 0; i < padded.size(); i += 2) {
        const double t0 = static_cast<double>(padded[i]) / fps;
        const double t1 = static_cast<double>(padded[i + 1]) / fps;
        ts.push_back(0.5 * (t0 + t1));
    }
    return ts;
}

}  // namespace

PreprocessedMedia preprocess_video_container(std::span<const std::uint8_t> container_bytes,
                                             const VideoDecodeConfig& cfg,
                                             std::optional<double> requested_fps) {
    if (container_bytes.empty()) bad_request("empty video payload");
    TempFile tmp = write_temp_file(container_bytes);

    // 1. Probe dimensions, fps, duration, nb_frames via ffprobe.
    const SubprocessResult probe = run_subprocess(
        {"ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_frames,avg_frame_rate,r_frame_rate,duration", "-show_entries",
         "format=duration", "-of", "json", tmp.path},
        1024 * 1024, std::min(cfg.timeout_s, 15));
    if (probe.not_found) {
        bad_request(
            "encoded video decoding requires ffmpeg/ffprobe installed on PATH (ffprobe not found)");
    }
    if (probe.timed_out) bad_request("ffprobe timed out probing video container");
    if (probe.exit_code != 0) {
        bad_request("ffprobe failed to inspect video container: " + probe.stderr_text);
    }

    int32_t width     = 0;
    int32_t height    = 0;
    int32_t nb_frames = 0;
    double src_fps    = 0.0;
    double duration   = 0.0;
    try {
        const auto j = nlohmann::json::parse(probe.stdout_bytes.begin(), probe.stdout_bytes.end());
        if (!j.contains("streams") || !j["streams"].is_array() || j["streams"].empty()) {
            bad_request("video container contains no video stream");
        }
        const auto& st = j["streams"][0];
        width          = st.value("width", 0);
        height         = st.value("height", 0);
        if (st.contains("avg_frame_rate") && st["avg_frame_rate"].is_string()) {
            src_fps = parse_rational(st["avg_frame_rate"].get<std::string>());
        }
        if (src_fps <= 0.0 && st.contains("r_frame_rate") && st["r_frame_rate"].is_string()) {
            src_fps = parse_rational(st["r_frame_rate"].get<std::string>());
        }
        if (st.contains("nb_frames") && st["nb_frames"].is_string()) {
            try {
                nb_frames = std::stoi(st["nb_frames"].get<std::string>());
            } catch (...) {}
        }
        if (st.contains("duration") && st["duration"].is_string()) {
            try {
                duration = std::stod(st["duration"].get<std::string>());
            } catch (...) {}
        }
        if (duration <= 0.0 && j.contains("format") && j["format"].contains("duration") &&
            j["format"]["duration"].is_string()) {
            try {
                duration = std::stod(j["format"]["duration"].get<std::string>());
            } catch (...) {}
        }
    } catch (const qwengine::RequestError&) {
        throw;
    } catch (const std::exception& e) {
        bad_request(std::string("failed to parse ffprobe output: ") + e.what());
    }

    if (width <= 0 || height <= 0) bad_request("video stream has invalid dimensions");
    if (src_fps <= 0.0) src_fps = 24.0;
    if (nb_frames <= 0 && duration > 0.0) {
        nb_frames = std::max<int32_t>(1, static_cast<int32_t>(std::llround(duration * src_fps)));
    }

    const int32_t factor = cfg.patch_size * cfg.spatial_merge_size;
    const auto [h_bar, w_bar] =
        smart_resize(height, width, factor, cfg.frame_min_pixels, cfg.frame_max_pixels);
    const double target_fps = requested_fps.value_or(cfg.target_fps);

    // 2. Build filter graph and decode bounded RGB24 frames via ffmpeg.
    std::string vf;
    std::vector<double> timestamps;
    int32_t expected_max_frames = cfg.max_frames;

    if (nb_frames > 0) {
        const std::vector<int32_t> indices =
            sample_frame_indices(nb_frames, src_fps, target_fps, cfg.min_frames, cfg.max_frames);
        expected_max_frames = static_cast<int32_t>(indices.size());
        timestamps          = compute_pair_timestamps(indices, src_fps);
        std::ostringstream sel;
        sel << "select='";
        for (std::size_t i = 0; i < indices.size(); ++i) {
            if (i > 0) sel << "+";
            sel << "eq(n\\," << indices[i] << ")";
        }
        sel << "',scale=" << w_bar << ":" << h_bar << ":flags=bicubic";
        vf = sel.str();
    } else {
        // Fallback when container omits duration & nb_frames (e.g. streamed WebM).
        std::ostringstream sel;
        sel << "fps=" << target_fps << ",scale=" << w_bar << ":" << h_bar << ":flags=bicubic";
        vf = sel.str();
    }

    const std::size_t frame_bytes =
        static_cast<std::size_t>(h_bar) * static_cast<std::size_t>(w_bar) * 3u;
    const std::size_t max_out_bytes =
        frame_bytes * static_cast<std::size_t>(cfg.max_frames + 2);

    const SubprocessResult dec = run_subprocess(
        {"ffmpeg", "-nostdin", "-v", "error", "-i", tmp.path, "-vf", vf, "-fps_mode",
         "passthrough", "-frames:v", std::to_string(expected_max_frames), "-f", "rawvideo",
         "-pix_fmt", "rgb24", "pipe:1"},
        max_out_bytes, cfg.timeout_s);
    if (dec.not_found) {
        bad_request(
            "encoded video decoding requires ffmpeg installed on PATH (ffmpeg not found)");
    }
    if (dec.timed_out) bad_request("ffmpeg timed out decoding video container");
    if (dec.overflow) bad_request("ffmpeg output exceeded maximum frame buffer size");
    if (dec.exit_code != 0) {
        bad_request("ffmpeg failed to decode video: " + dec.stderr_text);
    }

    const std::size_t got_frames = dec.stdout_bytes.size() / frame_bytes;
    if (got_frames == 0) bad_request("ffmpeg decoded zero frames from video container");

    std::vector<RgbImage> frames(got_frames);
    for (std::size_t i = 0; i < got_frames; ++i) {
        frames[i].width  = w_bar;
        frames[i].height = h_bar;
        const std::uint8_t* p = dec.stdout_bytes.data() + i * frame_bytes;
        frames[i].rgb.assign(p, p + frame_bytes);
    }

    const std::size_t pairs = (got_frames + 1) / 2;
    if (timestamps.size() != pairs) {
        timestamps.resize(pairs);
        const double step = 1.0 / std::max(0.1, target_fps);
        for (std::size_t k = 0; k < pairs; ++k) {
            const double t0 = static_cast<double>(2 * k) * step;
            const double t1 = static_cast<double>(std::min<std::size_t>(2 * k + 1, got_frames - 1)) * step;
            timestamps[k]   = 0.5 * (t0 + t1);
        }
    }

    ImagePreprocessConfig icfg;
    icfg.patch_size          = cfg.patch_size;
    icfg.temporal_patch_size = cfg.temporal_patch_size;
    icfg.spatial_merge_size  = cfg.spatial_merge_size;
    icfg.min_pixels          = cfg.frame_min_pixels;
    icfg.max_pixels          = cfg.frame_max_pixels;
    icfg.mean                = cfg.mean;
    icfg.std_dev             = cfg.std_dev;
    return pack_frames_to_patches(frames, icfg, /*is_video=*/true, std::move(timestamps));
}

PreprocessedMedia preprocess_video_frames(const std::vector<std::string>& frame_urls,
                                          const MediaAcquireConfig& acquire_cfg,
                                          const VideoDecodeConfig& cfg,
                                          std::optional<double> source_fps) {
    if (frame_urls.empty()) bad_request("video frame array is empty");
    const double fps = source_fps.value_or(24.0);
    const std::vector<int32_t> indices = sample_frame_indices(
        static_cast<int32_t>(frame_urls.size()), fps, cfg.target_fps, cfg.min_frames, cfg.max_frames);
    std::vector<double> timestamps = compute_pair_timestamps(indices, fps);

    const int32_t factor = cfg.patch_size * cfg.spatial_merge_size;
    int32_t h_bar = 0, w_bar = 0;
    std::vector<RgbImage> frames;
    frames.reserve(indices.size());

    for (std::size_t i = 0; i < indices.size(); ++i) {
        const std::size_t src_idx = static_cast<std::size_t>(indices[i]);
        const AcquiredMedia media = acquire_media(frame_urls[src_idx], acquire_cfg);
        RgbImage img              = decode_image_bytes(media.bytes);
        if (i == 0) {
            std::tie(h_bar, w_bar) = smart_resize(img.height, img.width, factor,
                                                  cfg.frame_min_pixels, cfg.frame_max_pixels);
        }
        frames.push_back(resize_bicubic_rgb(img, h_bar, w_bar));
    }

    ImagePreprocessConfig icfg;
    icfg.patch_size          = cfg.patch_size;
    icfg.temporal_patch_size = cfg.temporal_patch_size;
    icfg.spatial_merge_size  = cfg.spatial_merge_size;
    icfg.min_pixels          = cfg.frame_min_pixels;
    icfg.max_pixels          = cfg.frame_max_pixels;
    icfg.mean                = cfg.mean;
    icfg.std_dev             = cfg.std_dev;
    return pack_frames_to_patches(frames, icfg, /*is_video=*/true, std::move(timestamps));
}

}  // namespace qwengine::vision
