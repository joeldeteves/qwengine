#include "model/hccascade_weights.h"

#include "core/safetensors.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace qwengine::model {
namespace {

using nlohmann::json;

constexpr std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t{255}; }

float bf16_to_fp32(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f               = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

void check_finite_f32(const std::vector<float>& values, std::string_view label) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i])) {
            throw std::runtime_error("HCCascadeWeights: non-finite float in '" +
                                     std::string(label) + "' at index " + std::to_string(i));
        }
    }
}

std::vector<float> read_tensor_fp32(const SafetensorsFile& sf, const std::string& name,
                                    const std::vector<std::int64_t>& expected_shape,
                                    bool& saw_bf16) {
    const SafetensorsTensor& t = sf.at(name);
    if (!expected_shape.empty() && t.shape != expected_shape) {
        throw std::runtime_error("HCCascadeWeights: unexpected shape for '" + name + "'");
    }
    const std::size_t n = static_cast<std::size_t>(t.numel());
    std::vector<float> out(n);
    if (t.dtype == "F32") {
        sf.read(t, out.data());
    } else if (t.dtype == "BF16") {
        saw_bf16 = true;
        std::vector<std::uint16_t> raw(n);
        sf.read(t, raw.data());
        for (std::size_t i = 0; i < n; ++i) out[i] = bf16_to_fp32(raw[i]);
    } else {
        throw std::runtime_error("HCCascadeWeights: unsupported dtype '" + t.dtype + "' for '" +
                                 name + "' (expected F32 or BF16)");
    }
    check_finite_f32(out, name);
    return out;
}

// Transpose 2D row-major [R, C] -> [C, R].
std::vector<float> transpose_2d(const std::vector<float>& src, int R, int C) {
    std::vector<float> dst(src.size());
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            dst[static_cast<std::size_t>(c) * R + r] = src[static_cast<std::size_t>(r) * C + c];
        }
    }
    return dst;
}

// Transpose out_up [2 * H, R] -> [2, R, H].
std::vector<float> transpose_out_up(const std::vector<float>& src, int H, int R) {
    std::vector<float> dst(src.size());
    for (int lane = 0; lane < 2; ++lane) {
        for (int d = 0; d < H; ++d) {
            for (int r = 0; r < R; ++r) {
                dst[(static_cast<std::size_t>(lane) * R + r) * H + d] =
                    src[(static_cast<std::size_t>(lane) * H + d) * R + r];
            }
        }
    }
    return dst;
}

std::filesystem::path pick_safetensors_in_dir(const std::filesystem::path& dir) {
    if (!std::filesystem::exists(dir) || !std::filesystem::is_directory(dir)) return {};
    std::vector<std::filesystem::path> fp32_matches;
    std::vector<std::filesystem::path> bf16_matches;
    std::vector<std::filesystem::path> other_matches;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (!entry.is_regular_file()) continue;
        const auto& p = entry.path();
        if (p.extension() != ".safetensors") continue;
        const std::string fname = p.filename().string();
        if (fname.find("_fp32") != std::string::npos) {
            fp32_matches.push_back(p);
        } else if (fname.find("_bf16") != std::string::npos) {
            bf16_matches.push_back(p);
        } else {
            other_matches.push_back(p);
        }
    }
    auto pick_first = [](std::vector<std::filesystem::path>& v) -> std::filesystem::path {
        if (v.empty()) return {};
        std::sort(v.begin(), v.end());
        return v.front();
    };
    if (auto p = pick_first(fp32_matches); !p.empty()) return p;
    if (auto p = pick_first(bf16_matches); !p.empty()) return p;
    return pick_first(other_matches);
}

std::filesystem::path resolve_contained_relative(const std::filesystem::path& base_dir,
                                                 const std::string& rel) {
    if (rel.empty()) return {};
    const std::filesystem::path rel_path(rel);
    if (rel_path.is_absolute()) {
        throw std::runtime_error("HCCascade: config.json hc_cascade path must be relative: " + rel);
    }
    for (const auto& part : rel_path) {
        if (part == "..") {
            throw std::runtime_error("HCCascade: config.json hc_cascade path escapes model_dir: " +
                                     rel);
        }
    }
    const std::filesystem::path joined    = (base_dir / rel_path).lexically_normal();
    const std::filesystem::path norm_base = base_dir.lexically_normal();
    auto b_it                             = norm_base.begin();
    auto j_it                             = joined.begin();
    for (; b_it != norm_base.end(); ++b_it) {
        if (b_it->empty() || *b_it == ".") continue;
        if (j_it == joined.end() || *b_it != *j_it) {
            throw std::runtime_error("HCCascade: config.json hc_cascade path escapes model_dir: " +
                                     rel);
        }
        ++j_it;
    }
    return joined;
}

HCCascadeConfig load_companion_config(const std::filesystem::path& safetensors_path) {
    HCCascadeConfig cfg{};
    const std::filesystem::path cfg_path = safetensors_path.parent_path() / "config.json";
    if (std::filesystem::exists(cfg_path)) {
        std::ifstream ifs(cfg_path);
        if (ifs) {
            json j;
            ifs >> j;
            const json& src = (j.contains("hc_cascade") && j["hc_cascade"].is_object())
                                  ? j["hc_cascade"]
                                  : j;
            if (src.contains("version") && src["version"].is_string()) {
                cfg.version = src["version"].get<std::string>();
            }
            if (src.contains("num_hidden_layers") && src["num_hidden_layers"].is_number_integer()) {
                cfg.num_hidden_layers = src["num_hidden_layers"].get<std::int32_t>();
            }
            if (src.contains("hidden_size") && src["hidden_size"].is_number_integer()) {
                cfg.hidden_size = src["hidden_size"].get<std::int32_t>();
            }
            if (src.contains("hc_count") && src["hc_count"].is_number_integer()) {
                cfg.hc_count = src["hc_count"].get<std::int32_t>();
            }
            if (src.contains("num_experts") && src["num_experts"].is_number_integer()) {
                cfg.num_experts = src["num_experts"].get<std::int32_t>();
            }
            std::int32_t rr_start = cfg.core_start;
            std::int32_t rr_end   = cfg.num_hidden_layers;
            if (src.contains("hop2_start") && src["hop2_start"].is_number_integer()) {
                cfg.core_start = src["hop2_start"].get<std::int32_t>();
            } else if (src.contains("core_start") && src["core_start"].is_number_integer()) {
                cfg.core_start = src["core_start"].get<std::int32_t>();
            }
            if (src.contains("hop2_end") && src["hop2_end"].is_number_integer()) {
                cfg.core_end = src["hop2_end"].get<std::int32_t>();
            } else if (src.contains("core_end") && src["core_end"].is_number_integer()) {
                cfg.core_end = src["core_end"].get<std::int32_t>();
            }
            if (src.contains("router_refine_start") && src["router_refine_start"].is_number_integer()) {
                rr_start = src["router_refine_start"].get<std::int32_t>();
            } else {
                rr_start = cfg.core_start;
            }
            if (src.contains("router_refine_end") && src["router_refine_end"].is_number_integer()) {
                rr_end = src["router_refine_end"].get<std::int32_t>();
            } else {
                rr_end = cfg.num_hidden_layers;
            }
            cfg.coda_start = src.value("coda_start", cfg.core_end);
            if (src.contains("router_refine_rank") &&
                src["router_refine_rank"].is_number_integer()) {
                cfg.router_refine_rank = src["router_refine_rank"].get<std::int32_t>();
            }
            if (src.contains("router_max_logit_delta") &&
                src["router_max_logit_delta"].is_number()) {
                cfg.router_max_logit_delta = src["router_max_logit_delta"].get<float>();
            }
            if (src.contains("hop2_query_rank") && src["hop2_query_rank"].is_number_integer()) {
                cfg.hop2_query_rank = src["hop2_query_rank"].get<std::int32_t>();
            }
            if (src.contains("hop2_router_rank") && src["hop2_router_rank"].is_number_integer()) {
                cfg.hop2_router_delta_rank = src["hop2_router_rank"].get<std::int32_t>();
            } else if (src.contains("hop2_router_delta_rank") &&
                       src["hop2_router_delta_rank"].is_number_integer()) {
                cfg.hop2_router_delta_rank = src["hop2_router_delta_rank"].get<std::int32_t>();
            }
            if (!src.contains("router_refine_layers")) {
                cfg.router_refine_layers.clear();
                for (std::int32_t l = rr_start; l < rr_end; ++l) {
                    cfg.router_refine_layers.push_back(l);
                }
            }
            if (src.contains("hop2_out_rank") && src["hop2_out_rank"].is_number_integer()) {
                cfg.hop2_out_rank = src["hop2_out_rank"].get<std::int32_t>();
            }
            if (src.contains("hop2_target_lanes") && src["hop2_target_lanes"].is_array() &&
                src["hop2_target_lanes"].size() == 2) {
                cfg.hop2_target_lanes[0] = src["hop2_target_lanes"][0].get<std::int32_t>();
                cfg.hop2_target_lanes[1] = src["hop2_target_lanes"][1].get<std::int32_t>();
            }
            if (src.contains("router_refine_layers") && src["router_refine_layers"].is_array()) {
                cfg.router_refine_layers =
                    src["router_refine_layers"].get<std::vector<std::int32_t>>();
            }
            if (src.contains("hop2_layers") && src["hop2_layers"].is_array()) {
                cfg.hop2_layers = src["hop2_layers"].get<std::vector<std::int32_t>>();
            }
        }
    }

    if (cfg.router_refine_layers.empty()) {
        for (std::int32_t l = cfg.core_start; l < cfg.num_hidden_layers; ++l) {
            cfg.router_refine_layers.push_back(l);
        }
    }
    if (cfg.hop2_layers.empty()) {
        for (std::int32_t l = cfg.core_start; l < cfg.core_end; ++l) {
            cfg.hop2_layers.push_back(l);
        }
    }
    return cfg;
}

}  // namespace

std::filesystem::path HCCascadeWeights::resolve_sidecar_path(
    const std::string& explicit_spec, const std::filesystem::path& model_dir) {
    if (explicit_spec.empty()) return {};

    if (explicit_spec != "auto") {
        const std::filesystem::path p(explicit_spec);
        if (!std::filesystem::exists(p)) {
            throw std::runtime_error("HCCascade: sidecar path does not exist: " + explicit_spec);
        }
        if (std::filesystem::is_directory(p)) {
            const auto found = pick_safetensors_in_dir(p);
            if (found.empty()) {
                throw std::runtime_error("HCCascade: no .safetensors file found in directory: " +
                                         explicit_spec);
            }
            return found;
        }
        return p;
    }

    // "auto": check `<model_dir>/config.json["hc_cascade"]`, then `<model_dir>/hc_cascade/`.
    const std::filesystem::path cfg_path = model_dir / "config.json";
    if (std::filesystem::exists(cfg_path)) {
        std::ifstream ifs(cfg_path);
        if (ifs) {
            try {
                json j;
                ifs >> j;
                if (j.contains("hc_cascade")) {
                    const auto& hc = j["hc_cascade"];
                    std::string rel;
                    if (hc.is_string()) {
                        rel = hc.get<std::string>();
                    } else if (hc.is_object() && hc.contains("weights") && hc["weights"].is_string()) {
                        rel = hc["weights"].get<std::string>();
                    }
                    if (!rel.empty()) {
                        const auto target = resolve_contained_relative(model_dir, rel);
                        if (std::filesystem::is_regular_file(target)) return target;
                        if (std::filesystem::is_directory(target)) {
                            if (auto f = pick_safetensors_in_dir(target); !f.empty()) return f;
                        }
                    }
                }
            } catch (const std::exception& e) {
                spdlog::warn("HCCascade: failed to parse {}: {}", cfg_path.string(), e.what());
            }
        }
    }

    if (auto f = pick_safetensors_in_dir(model_dir / "hc_cascade"); !f.empty()) return f;

    throw std::runtime_error("HCCascade: --hccascade-sidecar auto requested, but no sidecar found "
                             "under " +
                             (model_dir / "hc_cascade").string());
}

HCCascadeWeights HCCascadeWeights::load(const std::filesystem::path& safetensors_path,
                                        float coda_scale, float hop2_scale, int device,
                                        cudaStream_t stream) {
    if (!std::isfinite(coda_scale) || !std::isfinite(hop2_scale)) {
        throw std::invalid_argument("HCCascadeWeights: coda_scale and hop2_scale must be finite");
    }

    HCCascadeWeights out;
    out.device_      = device;
    out.source_path_ = safetensors_path;
    out.coda_scale_  = coda_scale;
    out.hop2_scale_  = hop2_scale;
    out.cfg_         = load_companion_config(safetensors_path);

    if (out.cfg_.num_hidden_layers != dims::kLayers || out.cfg_.hidden_size != dims::kHidden ||
        out.cfg_.hc_count != dims::kStreams || out.cfg_.num_experts != dims::kExperts) {
        throw std::runtime_error("HCCascadeWeights: sidecar dimensions do not match Qwen4-35B-A3B");
    }
    if (out.cfg_.hop2_target_lanes[0] < 0 || out.cfg_.hop2_target_lanes[0] >= dims::kStreams ||
        out.cfg_.hop2_target_lanes[1] < 0 || out.cfg_.hop2_target_lanes[1] >= dims::kStreams ||
        out.cfg_.hop2_target_lanes[0] == out.cfg_.hop2_target_lanes[1]) {
        throw std::runtime_error("HCCascadeWeights: invalid hop2_target_lanes");
    }

    SafetensorsFile sf(safetensors_path);
    bool saw_bf16 = false;

    const int H  = dims::kHidden;
    const int SH = dims::kStreamHidden;
    const int E  = dims::kExperts;
    const int rr = out.cfg_.router_refine_rank;
    const int qr = out.cfg_.hop2_query_rank;
    const int dr = out.cfg_.hop2_router_delta_rank;
    const int or_ = out.cfg_.hop2_out_rank;

    struct PendingBlob {
        std::vector<float> host;
        std::size_t offset = 0;
        const float** dst  = nullptr;
    };
    std::vector<PendingBlob> blobs;
    std::size_t total_bytes = 0;
    auto push_blob          = [&](std::vector<float> data, const float** dst) {
        const std::size_t bytes = data.size() * sizeof(float);
        const std::size_t off   = total_bytes;
        total_bytes             = align256(total_bytes + bytes);
        blobs.push_back(PendingBlob{std::move(data), off, dst});
    };

    out.router_by_layer_.resize(dims::kLayers);
    out.hop2_by_layer_.resize(dims::kLayers);

    for (std::int32_t l : out.cfg_.router_refine_layers) {
        if (l < 0 || l >= dims::kLayers) {
            throw std::runtime_error("HCCascadeWeights: router_refine layer out of range: " +
                                     std::to_string(l));
        }
        const std::string pfx = "router_refiners." + std::to_string(l) + ".";
        auto down = read_tensor_fp32(sf, pfx + "down_proj.weight", {rr, SH}, saw_bf16);
        auto up   = read_tensor_fp32(sf, pfx + "up_proj.weight", {E, rr}, saw_bf16);
        if (l >= out.cfg_.coda_start && coda_scale != 1.0f) {
            for (float& v : up) v *= coda_scale;
        }
        auto& view          = out.router_by_layer_[l];
        view.rank           = rr;
        view.max_logit_delta = out.cfg_.router_max_logit_delta;
        push_blob(std::move(down), &view.down_proj);
        push_blob(std::move(up), &view.up_proj);
    }

    for (std::int32_t l : out.cfg_.hop2_layers) {
        if (l < 0 || l >= dims::kLayers) {
            throw std::runtime_error("HCCascadeWeights: hop2 layer out of range: " +
                                     std::to_string(l));
        }
        const std::string pfx = "hop2_cascades." + std::to_string(l) + ".";
        auto ug_w = read_tensor_fp32(sf, pfx + "u_gate_w", {SH}, saw_bf16);
        auto ug_b = read_tensor_fp32(sf, pfx + "u_gate_b", {1}, saw_bf16);
        auto qd   = read_tensor_fp32(sf, pfx + "query_down", {qr, SH}, saw_bf16);
        auto qu   = read_tensor_fp32(sf, pfx + "query_up", {H, qr}, saw_bf16);
        auto rd   = read_tensor_fp32(sf, pfx + "router_delta_down", {dr, H}, saw_bf16);
        auto ru   = read_tensor_fp32(sf, pfx + "router_delta_up", {E, dr}, saw_bf16);
        auto od   = read_tensor_fp32(sf, pfx + "out_down", {or_, H}, saw_bf16);
        auto ou   = read_tensor_fp32(sf, pfx + "out_up", {2 * H, or_}, saw_bf16);
        auto gh   = read_tensor_fp32(sf, pfx + "g_hop2", {2, H}, saw_bf16);

        auto qu_t = transpose_2d(qu, H, qr);
        auto ou_t = transpose_out_up(ou, H, or_);
        for (float& v : gh) {
            v = hop2_scale * std::tanh(v);
        }

        auto& view           = out.hop2_by_layer_[l];
        view.u_gate_b        = ug_b[0];
        view.query_rank      = qr;
        view.delta_rank      = dr;
        view.out_rank        = or_;
        view.max_logit_delta = out.cfg_.router_max_logit_delta;
        view.lane0           = out.cfg_.hop2_target_lanes[0];
        view.lane1           = out.cfg_.hop2_target_lanes[1];

        push_blob(std::move(ug_w), &view.u_gate_w);
        push_blob(std::move(qd), &view.query_down);
        push_blob(std::move(qu_t), &view.query_up_t);
        push_blob(std::move(rd), &view.delta_down);
        push_blob(std::move(ru), &view.delta_up);
        push_blob(std::move(od), &view.out_down);
        push_blob(std::move(ou_t), &view.out_up_t);
        push_blob(std::move(gh), &view.g_hop2_eff);
    }

    out.precision_ = saw_bf16 ? HCCascadePrecision::Bf16 : HCCascadePrecision::Fp32;

    // Pack all pre-folded tensors into one contiguous pinned/host staging buffer and upload once.
    std::vector<std::uint8_t> staging(total_bytes, 0);
    for (const auto& b : blobs) {
        std::memcpy(staging.data() + b.offset, b.host.data(), b.host.size() * sizeof(float));
    }

    int prev_dev = 0;
    CUDA_CHECK(cudaGetDevice(&prev_dev));
    struct DevGuard {
        int prev;
        ~DevGuard() { cudaSetDevice(prev); }
    } guard{prev_dev};
    CUDA_CHECK(cudaSetDevice(device));

    out.buf_        = DeviceBuffer(total_bytes);
    out.vram_bytes_ = total_bytes;
    CUDA_CHECK(cudaMemcpyAsync(out.buf_.p, staging.data(), total_bytes, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto* base = static_cast<const std::uint8_t*>(out.buf_.p);
    for (const auto& b : blobs) {
        *b.dst = reinterpret_cast<const float*>(base + b.offset);
    }

    spdlog::info("HCCascade v4.0 loaded on GPU {} from {} ({}, {:.2f} MiB, {} router refiners, "
                 "{} hop2 layers, coda_scale={:.2f}, hop2_scale={:.2f})",
                 device, safetensors_path.string(),
                 saw_bf16 ? "BF16->FP32" : "FP32",
                 static_cast<double>(total_bytes) / (1024.0 * 1024.0),
                 out.cfg_.router_refine_layers.size(), out.cfg_.hop2_layers.size(), coda_scale,
                 hop2_scale);

    return out;
}

}  // namespace qwengine::model
