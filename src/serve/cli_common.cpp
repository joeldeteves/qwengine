// Number parsing adapted from cinference:src/serve/serve_options.cpp @ 383e5db. See NOTICE.
#include "serve/cli_common.h"
#include "vision/media_acquire.h"

#include <cerrno>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace qwengine::serve {

LogLevel parse_log_level(std::string_view value) {
    if (value == "trace") return LogLevel::Trace;
    if (value == "debug") return LogLevel::Debug;
    if (value == "info") return LogLevel::Info;
    if (value == "warning" || value == "warn") return LogLevel::Warning;
    if (value == "error") return LogLevel::Error;
    if (value == "critical") return LogLevel::Critical;
    if (value == "off") return LogLevel::Off;
    throw std::invalid_argument("invalid log level: " + std::string(value));
}

int parse_nonnegative_int(const char* text, const char* label) {
    char* end        = nullptr;
    errno            = 0;
    const long value = std::strtol(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value >= lo) || !(value <= hi)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<float>(value);
}

std::uint64_t parse_u64(const char* text, const char* label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

KvCacheStorage parse_kv_storage(std::string_view value) {
    if (value == "k8v8") return KvCacheStorage::K8V8;
    if (value == "k8v4") return KvCacheStorage::K8V4;
    if (value == "bf16") return KvCacheStorage::BF16;
    throw std::invalid_argument("invalid --kv (expected k8v8|k8v4|bf16): " + std::string(value));
}

SpeculativeBackend parse_spec_backend(std::string_view value) {
    if (value == "auto") return SpeculativeBackend::Auto;
    if (value == "mtp") return SpeculativeBackend::Mtp;
    if (value == "mtp-tree") return SpeculativeBackend::MtpTree;
    if (value == "dflash") return SpeculativeBackend::DFlash;
    if (value == "lookup") return SpeculativeBackend::Lookup;
    if (value == "none") return SpeculativeBackend::None;
    throw std::invalid_argument("invalid --spec (expected auto|mtp|mtp-tree|dflash|lookup|none): " +
                                std::string(value));
}

bool parse_dense_bf16(std::string_view value) {
    if (value == "fp8") return false;
    if (value == "bf16") return true;
    throw std::invalid_argument("invalid --dense (expected fp8|bf16): " + std::string(value));
}

namespace {

std::uint32_t parse_u32(const char* text, const char* label) {
    return static_cast<std::uint32_t>(parse_nonnegative_int(text, label));
}

} // namespace

bool parse_engine_flag(std::string_view arg, const RequireValue& value, EngineOptions& options) {
    if (arg == "--model-dir" || arg == "--pack") {
        options.model_dir = value(arg == "--pack" ? "--pack" : "--model-dir");
    } else if (arg == "--experts-dir") {
        options.experts_dir = value("--experts-dir");
    } else if (arg == "--dflash-dir") {
        options.dflash_dir = value("--dflash-dir");
    } else if (arg == "--dflash-draft-head") {
        options.dflash_use_draft_head = true;
    } else if (arg == "--dflash-full-head") {
        options.dflash_use_draft_head = false;
    } else if (arg == "--dflash-hops") {
        options.dflash_hops = parse_u32(value("--dflash-hops"), "dflash-hops");
        if (options.dflash_hops < 1 || options.dflash_hops > 2) {
            throw std::invalid_argument("--dflash-hops must be 1 or 2");
        }
    } else if (arg == "--mtp-drafts") {
        options.mtp_drafts = parse_u32(value("--mtp-drafts"), "mtp-drafts");
        if (options.mtp_drafts < 1 || options.mtp_drafts > 7) {
            throw std::invalid_argument("--mtp-drafts must be in [1,7]");
        }
    } else if (arg == "--mtp-tree-width") {
        options.mtp_tree_width = parse_u32(value("--mtp-tree-width"), "mtp-tree-width");
        if (options.mtp_tree_width < 1 || options.mtp_tree_width > 4) {
            throw std::invalid_argument("--mtp-tree-width must be in [1,4]");
        }
    } else if (arg == "--mtp-tree-depth") {
        options.mtp_tree_depth = parse_u32(value("--mtp-tree-depth"), "mtp-tree-depth");
        if (options.mtp_tree_depth < 2 || options.mtp_tree_depth > 8) {
            throw std::invalid_argument("--mtp-tree-depth must be in [2,8]");
        }
    } else if (arg == "--mtp-tree-budget") {
        options.mtp_tree_budget = parse_u32(value("--mtp-tree-budget"), "mtp-tree-budget");
        if (options.mtp_tree_budget < 4 || options.mtp_tree_budget > 16) {
            throw std::invalid_argument("--mtp-tree-budget must be in [4,16]");
        }
    } else if (arg == "--loop4hc-sidecar") {
        options.loop4hc_sidecar = value("--loop4hc-sidecar");
    } else if (arg == "--loop4hc-passes") {
        options.loop4hc_passes = parse_u32(value("--loop4hc-passes"), "loop4hc-passes");
        if (options.loop4hc_passes < 1 || options.loop4hc_passes > 4) {
            throw std::invalid_argument("--loop4hc-passes must be in [1,4]");
        }
    } else if (arg == "--loop4hc-prompt-split") {
        options.loop4hc_prompt_split = true;
    } else if (arg == "--loop4hc-thinking-only") {
        options.loop4hc_thinking_only = true;
    } else if (arg == "--loop4hc-cd-omega") {
        options.loop4hc_cd_omega =
            parse_float_in(value("--loop4hc-cd-omega"), "loop4hc-cd-omega", -1.0F, 1.0F);
    } else if (arg == "--loop4hc-dflash-tap") {
        const std::string_view tap(value("--loop4hc-dflash-tap"));
        if (tap == "final") options.loop4hc_dflash_tap_pass0 = false;
        else if (tap == "pass0") options.loop4hc_dflash_tap_pass0 = true;
        else throw std::invalid_argument("--loop4hc-dflash-tap expects 'final' or 'pass0'");
    } else if (arg == "--hccascade-sidecar") {
        options.hccascade_sidecar = value("--hccascade-sidecar");
    } else if (arg == "--hccascade-coda-scale") {
        options.hccascade_coda_scale =
            parse_float_in(value("--hccascade-coda-scale"), "hccascade-coda-scale", 0.0F, 4.0F);
    } else if (arg == "--hccascade-hop2-scale") {
        options.hccascade_hop2_scale =
            parse_float_in(value("--hccascade-hop2-scale"), "hccascade-hop2-scale", 0.0F, 4.0F);
    } else if (arg == "--hccascade-u-thresh") {
        options.hccascade_u_thresh =
            parse_float_in(value("--hccascade-u-thresh"), "hccascade-u-thresh", 0.0F, 1.0F);
    } else if (arg == "--hccascade-no-hop2") {
        options.hccascade_no_hop2 = true;
    } else if (arg == "--hccascade-all-tokens") {
        options.hccascade_all_tokens = true;
    } else if (arg == "--tp2-ar") {
        const std::string_view ar(value("--tp2-ar"));
        if (ar == "fp32") options.tp2_ar_bf16 = false;
        else if (ar == "bf16") options.tp2_ar_bf16 = true;
        else throw std::invalid_argument("--tp2-ar expects 'fp32' or 'bf16'");
    } else if (arg == "--ctx") {
        options.max_context = parse_u32(value("--ctx"), "ctx");
    } else if (arg == "--parallel") {
        options.max_parallel = parse_u32(value("--parallel"), "parallel");
    } else if (arg == "--batch-min") {
        options.batch_min = parse_u32(value("--batch-min"), "batch-min");
    } else if (arg == "--prefill-chunk") {
        options.prefill_chunk = parse_u32(value("--prefill-chunk"), "prefill-chunk");
    } else if (arg == "--spec") {
        options.speculative.backend = parse_spec_backend(value("--spec"));
    } else if (arg == "--kv") {
        options.kv_cache = parse_kv_storage(value("--kv"));
    } else if (arg == "--dense") {
        options.dense_bf16 = parse_dense_bf16(value("--dense"));
    } else if (arg == "--no-cuda-graph") {
        options.use_cuda_graph = false;
    } else if (arg == "--read-threads") {
        options.read_threads = parse_nonnegative_int(value("--read-threads"), "read-threads");
    } else if (arg == "--snapshots") {
        options.snapshots = parse_u32(value("--snapshots"), "snapshots");
    } else if (arg == "--device") {
        options.device     = parse_nonnegative_int(value("--device"), "device");
        options.devices[0] = options.device;
    } else if (arg == "--tp") {
        options.tp_size = parse_nonnegative_int(value("--tp"), "tp");
    } else if (arg == "--devices") {
        const std::string_view spec(value("--devices"));
        const std::size_t comma = spec.find(',');
        if (comma == std::string_view::npos || spec.find(',', comma + 1) != std::string_view::npos) {
            throw std::invalid_argument("--devices expects D0,D1 (two comma-separated GPU ids)");
        }
        const std::string a(spec.substr(0, comma));
        const std::string b(spec.substr(comma + 1));
        options.devices[0] = parse_nonnegative_int(a.c_str(), "devices[0]");
        options.devices[1] = parse_nonnegative_int(b.c_str(), "devices[1]");
        options.device     = options.devices[0];
    } else if (arg == "--chat-template") {
        options.chat_template_path = value("--chat-template");
    } else if (arg == "--no-vision") {
        options.vision.enabled = false;
    } else if (arg == "--vision-min-pixels") {
        options.vision.min_pixels =
            static_cast<std::int64_t>(parse_u64(value("--vision-min-pixels"), "vision-min-pixels"));
    } else if (arg == "--vision-max-pixels") {
        options.vision.max_pixels =
            static_cast<std::int64_t>(parse_u64(value("--vision-max-pixels"), "vision-max-pixels"));
    } else if (arg == "--vision-video-max-pixels") {
        options.vision.video_max_pixels = static_cast<std::int64_t>(
            parse_u64(value("--vision-video-max-pixels"), "vision-video-max-pixels"));
    } else if (arg == "--vision-video-fps") {
        options.vision.video_fps =
            static_cast<double>(parse_float_in(value("--vision-video-fps"), "vision-video-fps",
                                               0.05F, 60.0F));
    } else if (arg == "--vision-max-frames") {
        options.vision.max_frames =
            parse_nonnegative_int(value("--vision-max-frames"), "vision-max-frames");
    } else if (arg == "--vision-max-media-bytes") {
        options.vision.max_media_bytes =
            static_cast<std::size_t>(parse_u64(value("--vision-max-media-bytes"),
                                               "vision-max-media-bytes"));
    } else if (arg == "--allow-remote-media") {
        options.vision.allow_remote_media = true;
    } else if (arg == "--allow-private-media-urls") {
        options.vision.allow_private_media_urls = true;
    } else {
        return false;
    }
    return true;
}

bool parse_sampling_flag(std::string_view arg, const RequireValue& value,
                         SamplingOverrides& overrides) {
    if (arg == "--temperature") {
        overrides.temperature = parse_float_in(value("--temperature"), "temperature", 0.0F, 2.0F);
    } else if (arg == "--top-p") {
        overrides.top_p = parse_float_in(value("--top-p"), "top-p", 0.0F, 1.0F);
    } else if (arg == "--top-k") {
        const int top_k = parse_nonnegative_int(value("--top-k"), "top-k");
        if (top_k > 20) throw std::invalid_argument("top-k must be in [0,20]");
        overrides.top_k = top_k;
    } else if (arg == "--min-p") {
        overrides.min_p = parse_float_in(value("--min-p"), "min-p", 0.0F, 1.0F);
    } else if (arg == "--presence-penalty") {
        overrides.presence_penalty =
            parse_float_in(value("--presence-penalty"), "presence-penalty", -2.0F, 2.0F);
    } else if (arg == "--frequency-penalty") {
        overrides.frequency_penalty =
            parse_float_in(value("--frequency-penalty"), "frequency-penalty", -2.0F, 2.0F);
    } else if (arg == "--seed") {
        overrides.seed = parse_u64(value("--seed"), "seed");
    } else {
        return false;
    }
    return true;
}

void validate_engine_options(const EngineOptions& options) {
    if (options.model_dir.empty()) throw std::invalid_argument("--model-dir is required");
    if (options.max_context == 0) throw std::invalid_argument("--ctx must be positive");
    if (options.max_parallel < 1 || options.max_parallel > 8) {
        throw std::invalid_argument("--parallel must be in [1,8]");
    }
    if (options.batch_min != 0 && (options.batch_min < 2 || options.batch_min > 8)) {
        throw std::invalid_argument("--batch-min must be 0 (auto) or in [2,8]");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % 8 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a positive multiple of 8");
    }
    if (options.read_threads < 1 || options.read_threads > 64) {
        throw std::invalid_argument("--read-threads must be in [1,64]");
    }
    if (options.snapshots == 0) throw std::invalid_argument("--snapshots must be positive");
    if (options.tp_size != 1 && options.tp_size != 2) {
        throw std::invalid_argument("--tp must be 1 or 2");
    }
    if (options.tp_size == 2 && options.devices[0] == options.devices[1]) {
        throw std::invalid_argument("--tp 2 requires two distinct CUDA devices (--devices D0,D1)");
    }
    if (options.vision.min_pixels < 1024 || options.vision.max_pixels < options.vision.min_pixels) {
        throw std::invalid_argument("--vision-max-pixels must be >= --vision-min-pixels (>= 1024)");
    }
    if (options.vision.video_max_pixels < 1024) {
        throw std::invalid_argument("--vision-video-max-pixels must be >= 1024");
    }
    if (options.vision.max_frames < 1 || options.vision.max_frames > 1024) {
        throw std::invalid_argument("--vision-max-frames must be in [1,1024]");
    }
    if (options.vision.max_media_bytes == 0) {
        throw std::invalid_argument("--vision-max-media-bytes must be positive");
    }
    if (options.vision.allow_remote_media && !vision::have_curl_support()) {
        throw std::invalid_argument("--allow-remote-media requires libcurl support in this build");
    }
    if (options.dflash_hops < 1 || options.dflash_hops > 2) {
        throw std::invalid_argument("--dflash-hops must be 1 or 2");
    }
    if (options.mtp_drafts < 1 || options.mtp_drafts > 7) {
        throw std::invalid_argument("--mtp-drafts must be in [1,7]");
    }
    if (options.loop4hc_passes > 4) {
        throw std::invalid_argument("--loop4hc-passes must be in [1,4]");
    }
    if (options.loop4hc_passes > 1 && options.loop4hc_sidecar.empty()) {
        throw std::invalid_argument("--loop4hc-passes > 1 requires --loop4hc-sidecar PATH (or auto)");
    }
    if (options.loop4hc_cd_omega < -1.0F || options.loop4hc_cd_omega > 1.0F) {
        throw std::invalid_argument("--loop4hc-cd-omega must be in [-1.0,1.0]");
    }
    if (!options.hccascade_sidecar.empty() && !options.loop4hc_sidecar.empty()) {
        throw std::invalid_argument("--hccascade-sidecar and --loop4hc-sidecar are mutually exclusive");
    }
    if (options.hccascade_u_thresh < 0.0F || options.hccascade_u_thresh > 1.0F) {
        throw std::invalid_argument("--hccascade-u-thresh must be in [0.0,1.0]");
    }
}

std::string engine_flags_usage() {
    return "  --model-dir PATH          Qwen4-35B-A3B-NVFP4 directory (required; alias --pack)\n"
           "  --experts-dir PATH        override directory/shards for 40x256 NVFP4 routed experts\n"
           "  --dflash-dir PATH         DFlash2 draft checkpoint dir (replaces MTP when set)\n"
           "  --dflash-full-head        use full 248K lm_head for DFlash2 unary top-16 (default: 32K + 512 supplement)\n"
           "  --dflash-hops 1|2         DFlash2 chained draft hops: 1 (7 drafts) or 2 (14 drafts, default 1)\n"
           "  --mtp-drafts N            linear MTP draft count per step, 1..7 (default 3)\n"
           "  --mtp-tree-width N        Tree-MTP beam width, 1..4 (default 2)\n"
           "  --mtp-tree-depth N        Tree-MTP beam depth, 2..8 (default 6)\n"
           "  --mtp-tree-budget N       Tree-MTP verify node budget T, 4..16 (default 8)\n"
           "  --loop4hc-sidecar PATH    Loop4-HC v3.0 zero-LoRA sidecar (file, dir, or 'auto')\n"
           "  --loop4hc-passes N        Loop4-HC core passes, 1..4 (default 3 when sidecar set, 1 otherwise)\n"
           "  --loop4hc-prompt-split    run 1 pass during prefill and N passes during decode (T_prompt=1 -> T_gen=N)\n"
       "  --loop4hc-thinking-only   run N passes inside <think>...</think> and 1 pass after </think>\n"
           "  --loop4hc-cd-omega F      LoopCD-Hidden extrapolation omega in [-1.0, 1.0] (default 0.0)\n"
           "  --loop4hc-dflash-tap M    DFlash2 core tap source: final|pass0 (default final)\n"
           "  --hccascade-sidecar PATH  HC-Cascade v4.0 single-pass sidecar (file, dir, or 'auto')\n"
           "  --hccascade-coda-scale F  scale Coda router refiners (L28..39), default 1.0\n"
           "  --hccascade-hop2-scale F  scale Hop-2 injection gain, default 1.0\n"
           "  --hccascade-u-thresh F    skip Hop-2 MoE on tokens with u_t < F, 0.0..1.0 (default 0.0)\n"
           "  --hccascade-no-hop2       disable Hop-2 MoE (keep 28-layer router refiner only)\n"
           "  --hccascade-all-tokens    run HC-Cascade on prefill & answer tokens too (default: <think> only)\n"
           "  --tp2-ar fp32|bf16        TP=2 decode/verify AllReduce wire precision (default fp32)\n"
           "  --ctx N                   max context tokens (default 131072)\n"
           "  --parallel N              concurrent sequence slots, 1..8 (default 1)\n"
           "  --batch-min N             min decoding slots for batched decode, 0=auto or 2..8 (default 0)\n"
           "  --prefill-chunk N         prefill chunk tokens, multiple of 8 (default 4096)\n"
           "  --spec auto|mtp|mtp-tree|dflash|lookup|none  speculative decoding source (default auto)\n"
           "  --kv k8v8|k8v4|bf16       KV cache storage (default k8v8)\n"
           "  --dense fp8|bf16          dense weights (bf16 = validation mode; default fp8)\n"
           "  --no-cuda-graph           eager decode steps\n"
           "  --read-threads N          safetensors loader threads (default 8)\n"
           "  --snapshots N             session snapshot slots (default 6)\n"
           "  --device N                CUDA device for TP1 (default 0)\n"
           "  --tp 1|2                  tensor parallelism degree (default 1)\n"
           "  --devices D0,D1           CUDA device pair for --tp 2 (default 0,1)\n"
           "  --chat-template FILE      override <model-dir>/tokenizer-compat/chat_template.jinja\n"
           "  --no-vision               disable loading vision encoder weights\n"
           "  --vision-max-pixels N     max resized image pixels (default 1048576)\n"
           "  --vision-video-max-pixels N  max resized pixels per video frame (default 262144)\n"
           "  --vision-video-fps F      target video sampling FPS (default 2.0)\n"
           "  --vision-max-frames N     max sampled video frames (default 64)\n"
           "  --vision-max-media-bytes N  max bytes per media attachment (default 67108864)\n"
           "  --allow-remote-media      allow fetching http(s):// image/video URLs (SSRF-guarded)\n"
           "  --allow-private-media-urls  allow private/loopback IPs with --allow-remote-media\n";
}

std::string sampling_flags_usage() {
    return "  --temperature F [0,2]  --top-p F [0,1]  --top-k N [0,20]  --min-p F [0,1]\n"
           "  --presence-penalty F [-2,2]  --frequency-penalty F [-2,2]  --seed N\n";
}

} // namespace qwengine::serve
