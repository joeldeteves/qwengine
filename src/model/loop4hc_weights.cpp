#include "model/loop4hc_weights.h"

#include "core/safetensors.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace qwengine::model {
namespace {

using nlohmann::json;

constexpr std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t{255}; }

std::int32_t clamp_slot(std::int32_t idx, std::int32_t n_slots) {
    if (n_slots <= 0) return 0;
    return std::max<std::int32_t>(0, std::min<std::int32_t>(idx, n_slots - 1));
}

float bf16_to_fp32(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f               = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

std::vector<float> read_tensor_fp32(const SafetensorsFile& sf, const std::string& name,
                                    const std::vector<std::int64_t>& expected_shape = {}) {
    const SafetensorsTensor& t = sf.at(name);
    if (!expected_shape.empty() && t.shape != expected_shape) {
        throw std::runtime_error("Loop4HCWeights: unexpected shape for '" + name + "'");
    }
    const std::size_t n = static_cast<std::size_t>(t.numel());
    std::vector<float> out(n);
    if (t.dtype == "F32") {
        sf.read(t, out.data());
    } else if (t.dtype == "BF16") {
        std::vector<std::uint16_t> raw(n);
        sf.read(t, raw.data());
        for (std::size_t i = 0; i < n; ++i) out[i] = bf16_to_fp32(raw[i]);
    } else {
        throw std::runtime_error("Loop4HCWeights: unsupported dtype '" + t.dtype + "' for '" +
                                 name + "' (expected F32 or BF16)");
    }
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

// Transpose [H, D, Q] -> [H, Q, D].
std::vector<float> transpose_hdq_to_hqd(const std::vector<float>& src, int H, int D, int Q) {
    std::vector<float> dst(src.size());
    for (int h = 0; h < H; ++h) {
        for (int d = 0; d < D; ++d) {
            for (int q = 0; q < Q; ++q) {
                dst[(static_cast<std::size_t>(h) * Q + q) * D + d] =
                    src[(static_cast<std::size_t>(h) * D + d) * Q + q];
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

Loop4HCConfig load_sidecar_config(const std::filesystem::path& safetensors_path) {
    Loop4HCConfig cfg;
    std::filesystem::path json_path = safetensors_path;
    json_path.replace_extension(".json");
    if (!std::filesystem::exists(json_path)) {
        const auto alt = safetensors_path.parent_path() / "loop4hc_config.json";
        if (std::filesystem::exists(alt)) json_path = alt;
    }
    if (!std::filesystem::exists(json_path)) {
        spdlog::warn("Loop4HC: no companion metadata JSON found next to {}; using v3.0 defaults",
                     safetensors_path.string());
        return cfg;
    }
    std::ifstream in(json_path);
    if (!in) {
        throw std::runtime_error("Loop4HC: cannot open metadata JSON " + json_path.string());
    }
    const json j = json::parse(in);
    if (j.contains("version") && j["version"].is_string()) cfg.version = j["version"];
    if (j.contains("num_hidden_layers")) cfg.num_hidden_layers = j["num_hidden_layers"];
    if (j.contains("hidden_size")) cfg.hidden_size = j["hidden_size"];
    if (j.contains("hc_count")) cfg.hc_count = j["hc_count"];
    if (j.contains("core_start")) cfg.core_start = j["core_start"];
    if (j.contains("core_end")) cfg.core_end = j["core_end"];
    if (j.contains("mixer_layers") && j["mixer_layers"].is_array()) {
        cfg.mixer_layers.clear();
        for (const auto& v : j["mixer_layers"]) cfg.mixer_layers.push_back(v.get<std::int32_t>());
    }
    if (j.contains("entry_rank")) cfg.entry_rank = j["entry_rank"];
    if (j.contains("mixer_rank")) cfg.mixer_rank = j["mixer_rank"];
    if (j.contains("query_dim")) cfg.query_dim = j["query_dim"];
    if (j.contains("max_trained_passes")) cfg.max_trained_passes = j["max_trained_passes"];
    if (j.contains("rms_eps")) cfg.rms_eps = j["rms_eps"];
    if (j.contains("lora_rank")) cfg.lora_rank = j["lora_rank"];
    if (j.contains("coda_lora_rank")) cfg.coda_lora_rank = j["coda_lora_rank"];
    if (j.contains("router_lora_rank")) cfg.router_lora_rank = j["router_lora_rank"];
    return cfg;
}

}  // namespace

std::filesystem::path Loop4HCWeights::resolve_sidecar_path(
    const std::string& explicit_spec, const std::filesystem::path& model_dir) {
    if (explicit_spec.empty()) return {};

    if (explicit_spec == "auto") {
        // 1. Check <model_dir>/loop4hc/
        if (auto p = pick_safetensors_in_dir(model_dir / "loop4hc"); !p.empty()) return p;
        // 2. Check <model_dir>/config.json["loop4hc"]
        const auto cfg_path = model_dir / "config.json";
        if (std::filesystem::exists(cfg_path)) {
            std::ifstream in(cfg_path);
            if (in) {
                try {
                    const json j = json::parse(in);
                    if (j.contains("loop4hc")) {
                        std::string rel;
                        if (j["loop4hc"].is_string()) {
                            rel = j["loop4hc"].get<std::string>();
                        } else if (j["loop4hc"].is_object()) {
                            if (j["loop4hc"].contains("sidecar") && j["loop4hc"]["sidecar"].is_string()) {
                                rel = j["loop4hc"]["sidecar"].get<std::string>();
                            } else if (j["loop4hc"].contains("path") && j["loop4hc"]["path"].is_string()) {
                                rel = j["loop4hc"]["path"].get<std::string>();
                            }
                        }
                        if (!rel.empty()) {
                            std::filesystem::path cand(rel);
                            if (cand.is_relative()) cand = model_dir / cand;
                            if (std::filesystem::is_directory(cand)) {
                                if (auto p = pick_safetensors_in_dir(cand); !p.empty()) return p;
                            } else if (std::filesystem::is_regular_file(cand)) {
                                return cand;
                            }
                        }
                    }
                } catch (...) {
                    // Ignore malformed optional loop4hc metadata in base config.json
                }
            }
        }
        throw std::runtime_error("Loop4HC: --loop4hc-sidecar=auto could not find a sidecar in " +
                                 (model_dir / "loop4hc").string());
    }

    std::filesystem::path p(explicit_spec);
    if (!std::filesystem::exists(p)) {
        throw std::runtime_error("Loop4HC: sidecar path does not exist: " + p.string());
    }
    if (std::filesystem::is_directory(p)) {
        auto picked = pick_safetensors_in_dir(p);
        if (picked.empty()) {
            throw std::runtime_error("Loop4HC: no .safetensors file found in directory " +
                                     p.string());
        }
        return picked;
    }
    return p;
}

Loop4HCWeights Loop4HCWeights::load(const std::filesystem::path& safetensors_path,
                                    std::int32_t num_passes, int device, cudaStream_t stream) {
    if (num_passes < 2 || num_passes > kernels::kLoop4HCMaxPasses) {
        throw std::invalid_argument("Loop4HCWeights: num_passes must be in [2, 4]");
    }

    Loop4HCWeights w;
    w.device_      = device;
    w.num_passes_  = num_passes;
    w.source_path_ = safetensors_path;
    w.cfg_         = load_sidecar_config(safetensors_path);
    w.layer_to_mixer_slot_.fill(-1);

    const auto& cfg = w.cfg_;
    if (cfg.lora_rank != 0 || cfg.coda_lora_rank != 0 || cfg.router_lora_rank != 0) {
        throw std::runtime_error(
            "Loop4HCWeights: only Zero-LoRA sidecars (lora_rank=coda_lora_rank=router_lora_rank=0) "
            "are supported");
    }
    if (cfg.num_hidden_layers != 40 || cfg.hidden_size != kernels::kLoop4HCHidden ||
        cfg.hc_count != kernels::kLoop4HCStreams) {
        throw std::runtime_error("Loop4HCWeights: sidecar dims do not match Qwen4-35B-A3B (40L, "
                                 "2048H, 4 streams)");
    }
    if (cfg.core_start < 0 || cfg.core_end > 40 || cfg.core_start >= cfg.core_end) {
        throw std::runtime_error("Loop4HCWeights: invalid core_start/core_end");
    }
    if (cfg.mixer_layers.size() > static_cast<std::size_t>(kernels::kLoop4HCMaxMixers)) {
        throw std::runtime_error("Loop4HCWeights: too many mixer_layers (max 4)");
    }
    for (std::size_t i = 0; i < cfg.mixer_layers.size(); ++i) {
        const std::int32_t lid = cfg.mixer_layers[i];
        if (lid < cfg.core_start || lid >= cfg.core_end) {
            throw std::runtime_error("Loop4HCWeights: mixer layer outside [core_start, core_end)");
        }
        w.layer_to_mixer_slot_[static_cast<std::size_t>(lid)] = static_cast<std::int32_t>(i);
    }

    const int H  = cfg.hc_count;
    const int D  = cfg.hidden_size;
    const int SD = H * D;
    const int Q  = cfg.query_dim;
    const int RE = cfg.entry_rank;
    const int RM = cfg.mixer_rank;
    const int extra_passes = num_passes - 1;

    SafetensorsFile sf(safetensors_path);

    // Stage all FP32 tensors into a single contiguous host buffer, then copy once to GPU.
    struct StagingItem {
        std::vector<float> data;
        std::size_t offset = 0;
        const float** dst  = nullptr;
    };
    std::vector<StagingItem> items;
    std::size_t total_bytes = 0;
    auto push_vec = [&](std::vector<float> v, const float** dst) {
        const std::size_t off = align256(total_bytes);
        const std::size_t bytes = v.size() * sizeof(float);
        items.push_back(StagingItem{std::move(v), off, dst});
        total_bytes = off + bytes;
    };

    // --- WorkspaceEntry ---
    {
        const std::string pfx = "workspace_entry.";
        const auto& q_pass_t  = sf.at(pfx + "q_pass_emb");
        if (q_pass_t.shape.size() != 3 || q_pass_t.shape[1] != H || q_pass_t.shape[2] != Q) {
            throw std::runtime_error("Loop4HCWeights: invalid workspace_entry.q_pass_emb shape");
        }
        const std::int32_t max_ep = static_cast<std::int32_t>(q_pass_t.shape[0]);

        auto q_proj = read_tensor_fp32(sf, pfx + "q_proj", {H, D, Q});
        auto k_proj = read_tensor_fp32(sf, pfx + "k_proj", {H, D, Q});
        auto norm_s = read_tensor_fp32(sf, pfx + "norm_s.weight", {H, D});
        auto norm_a = read_tensor_fp32(sf, pfx + "norm_a.weight", {H, D});
        for (float& v : norm_s) v += 1.0f;
        for (float& v : norm_a) v += 1.0f;
        auto entry_a = read_tensor_fp32(sf, pfx + "entry_a", {RE, 2 * SD});
        auto entry_b = read_tensor_fp32(sf, pfx + "entry_b", {SD, RE});

        push_vec(transpose_hdq_to_hqd(q_proj, H, D, Q), &w.entry_shared_.q_proj);
        push_vec(transpose_hdq_to_hqd(k_proj, H, D, Q), &w.entry_shared_.k_proj);
        push_vec(std::move(norm_s), &w.entry_shared_.norm_s_w1);
        push_vec(std::move(norm_a), &w.entry_shared_.norm_a_w1);
        push_vec(std::move(entry_a), &w.entry_shared_.entry_a);
        push_vec(transpose_2d(entry_b, SD, RE), &w.entry_shared_.entry_b);

        const auto q_pass   = read_tensor_fp32(sf, pfx + "q_pass_emb", {max_ep, H, Q});
        const auto q_rem    = read_tensor_fp32(sf, pfx + "q_rem_emb", {max_ep, H, Q});
        const auto anc_bias = read_tensor_fp32(sf, pfx + "anchor_logit_bias", {H});
        const auto slot_b   = read_tensor_fp32(sf, pfx + "slot_bias", {max_ep, H});
        const auto go_base  = read_tensor_fp32(sf, pfx + "g_open_base", {H, D});
        const auto go_pass  = read_tensor_fp32(sf, pfx + "g_open_pass", {max_ep, H, D});
        const auto go_rem   = read_tensor_fp32(sf, pfx + "g_open_rem", {max_ep, H, D});
        const auto gm_base  = read_tensor_fp32(sf, pfx + "g_mix_base", {H, D});
        const auto gm_pass  = read_tensor_fp32(sf, pfx + "g_mix_pass", {max_ep, H, D});
        const auto gm_rem   = read_tensor_fp32(sf, pfx + "g_mix_rem", {max_ep, H, D});

        w.entry_passes_.resize(static_cast<std::size_t>(extra_passes));
        for (int p = 1; p < num_passes; ++p) {
            const int pi = clamp_slot(p - 1, max_ep);
            const int ri = clamp_slot(num_passes - 1 - p, max_ep);
            auto& ep     = w.entry_passes_[static_cast<std::size_t>(p - 1)];

            std::vector<float> q_hor(static_cast<std::size_t>(H) * Q);
            for (int i = 0; i < H * Q; ++i) {
                q_hor[i] = q_pass[static_cast<std::size_t>(pi) * H * Q + i] +
                           q_rem[static_cast<std::size_t>(ri) * H * Q + i];
            }
            const int num_cands = p + 1;
            std::vector<float> sb(static_cast<std::size_t>(num_cands) * H);
            for (int h = 0; h < H; ++h) sb[h] = anc_bias[h];
            for (int j = 0; j < p; ++j) {
                const int sj = clamp_slot(j, max_ep);
                for (int h = 0; h < H; ++h) {
                    sb[static_cast<std::size_t>(j + 1) * H + h] =
                        slot_b[static_cast<std::size_t>(sj) * H + h];
                }
            }
            std::vector<float> g_open(static_cast<std::size_t>(SD));
            std::vector<float> g_mix(static_cast<std::size_t>(SD));
            for (int i = 0; i < SD; ++i) {
                g_open[i] = std::tanh(go_base[i] + go_pass[static_cast<std::size_t>(pi) * SD + i] +
                                      go_rem[static_cast<std::size_t>(ri) * SD + i]);
                g_mix[i]  = std::tanh(gm_base[i] + gm_pass[static_cast<std::size_t>(pi) * SD + i] +
                                      gm_rem[static_cast<std::size_t>(ri) * SD + i]);
            }
            push_vec(std::move(q_hor), &ep.q_horizon_emb);
            push_vec(std::move(sb), &ep.slot_biases);
            push_vec(std::move(g_open), &ep.g_open_eff);
            push_vec(std::move(g_mix), &ep.g_mix_eff);
        }
    }

    // --- CrossPassMixers ---
    const std::size_t n_mix = cfg.mixer_layers.size();
    w.mixer_shared_.resize(n_mix);
    w.mixer_passes_.resize(n_mix);
    for (std::size_t m = 0; m < n_mix; ++m) {
        const std::string pfx =
            "cross_pass_mixers." + std::to_string(cfg.mixer_layers[m]) + ".";
        const auto& q_pass_t = sf.at(pfx + "q_pass_emb");
        if (q_pass_t.shape.size() != 3 || q_pass_t.shape[1] != H || q_pass_t.shape[2] != Q) {
            throw std::runtime_error("Loop4HCWeights: invalid " + pfx + "q_pass_emb shape");
        }
        const std::int32_t max_ep = static_cast<std::int32_t>(q_pass_t.shape[0]);

        auto q_proj = read_tensor_fp32(sf, pfx + "q_proj", {H, D, Q});
        auto k_proj = read_tensor_fp32(sf, pfx + "k_proj", {H, D, Q});
        auto norm_w = read_tensor_fp32(sf, pfx + "norm.weight", {H, D});
        for (float& v : norm_w) v += 1.0f;
        auto mix_a = read_tensor_fp32(sf, pfx + "mix_a", {RM, SD});
        auto mix_b = read_tensor_fp32(sf, pfx + "mix_b", {SD, RM});

        auto& ms = w.mixer_shared_[m];
        push_vec(transpose_hdq_to_hqd(q_proj, H, D, Q), &ms.q_proj);
        push_vec(transpose_hdq_to_hqd(k_proj, H, D, Q), &ms.k_proj);
        push_vec(std::move(norm_w), &ms.norm_w1);
        push_vec(std::move(mix_a), &ms.mix_a);
        push_vec(transpose_2d(mix_b, SD, RM), &ms.mix_b);

        const auto q_pass    = read_tensor_fp32(sf, pfx + "q_pass_emb", {max_ep, H, Q});
        const auto q_rem     = read_tensor_fp32(sf, pfx + "q_rem_emb", {max_ep, H, Q});
        const auto self_bias = read_tensor_fp32(sf, pfx + "self_logit_bias", {H});
        const auto slot_b    = read_tensor_fp32(sf, pfx + "slot_bias", {max_ep, H});
        const auto gs_base   = read_tensor_fp32(sf, pfx + "g_state_base", {H, D});
        const auto gs_pass   = read_tensor_fp32(sf, pfx + "g_state_pass", {max_ep, H, D});
        const auto gs_rem    = read_tensor_fp32(sf, pfx + "g_state_rem", {max_ep, H, D});
        const auto ga_base   = read_tensor_fp32(sf, pfx + "gamma_base", {H, D});
        const auto ga_pass   = read_tensor_fp32(sf, pfx + "gamma_pass", {max_ep, H, D});
        const auto ga_rem    = read_tensor_fp32(sf, pfx + "gamma_rem", {max_ep, H, D});

        w.mixer_passes_[m].resize(static_cast<std::size_t>(extra_passes));
        for (int p = 1; p < num_passes; ++p) {
            const int pi = clamp_slot(p - 1, max_ep);
            const int ri = clamp_slot(num_passes - 1 - p, max_ep);
            auto& mp     = w.mixer_passes_[m][static_cast<std::size_t>(p - 1)];

            std::vector<float> q_hor(static_cast<std::size_t>(H) * Q);
            for (int i = 0; i < H * Q; ++i) {
                q_hor[i] = q_pass[static_cast<std::size_t>(pi) * H * Q + i] +
                           q_rem[static_cast<std::size_t>(ri) * H * Q + i];
            }
            const int num_cands = p + 1;
            std::vector<float> sb(static_cast<std::size_t>(num_cands) * H);
            for (int h = 0; h < H; ++h) sb[h] = self_bias[h];
            for (int j = 0; j < p; ++j) {
                const int sj = clamp_slot(j, max_ep);
                for (int h = 0; h < H; ++h) {
                    sb[static_cast<std::size_t>(j + 1) * H + h] =
                        slot_b[static_cast<std::size_t>(sj) * H + h];
                }
            }
            std::vector<float> g_state(static_cast<std::size_t>(SD));
            std::vector<float> gamma(static_cast<std::size_t>(SD));
            for (int i = 0; i < SD; ++i) {
                g_state[i] = std::tanh(gs_base[i] + gs_pass[static_cast<std::size_t>(pi) * SD + i] +
                                       gs_rem[static_cast<std::size_t>(ri) * SD + i]);
                gamma[i]   = std::tanh(ga_base[i] + ga_pass[static_cast<std::size_t>(pi) * SD + i] +
                                       ga_rem[static_cast<std::size_t>(ri) * SD + i]);
            }
            push_vec(std::move(q_hor), &mp.q_horizon_emb);
            push_vec(std::move(sb), &mp.slot_biases);
            push_vec(std::move(g_state), &mp.g_state_eff);
            push_vec(std::move(gamma), &mp.gamma_eff);
        }
    }

    total_bytes = align256(total_bytes);
    std::vector<unsigned char> host_blob(total_bytes, 0);
    for (const auto& it : items) {
        std::memcpy(host_blob.data() + it.offset, it.data.data(), it.data.size() * sizeof(float));
    }

    int prev_dev = 0;
    CUDA_CHECK(cudaGetDevice(&prev_dev));
    struct DevGuard {
        int prev;
        ~DevGuard() { cudaSetDevice(prev); }
    } guard{prev_dev};
    CUDA_CHECK(cudaSetDevice(device));

    w.buf_        = DeviceBuffer(total_bytes);
    w.vram_bytes_ = total_bytes;
    auto* base    = static_cast<unsigned char*>(w.buf_.p);
    for (const auto& it : items) {
        *it.dst = reinterpret_cast<const float*>(base + it.offset);
    }
    CUDA_CHECK(cudaMemcpyAsync(w.buf_.p, host_blob.data(), total_bytes, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    spdlog::info("Loop4HC: loaded {} onto GPU {} ({:.2f} MiB FP32, passes={}, core={}..{})",
                 safetensors_path.filename().string(), device,
                 static_cast<double>(total_bytes) / (1024.0 * 1024.0), num_passes, cfg.core_start,
                 cfg.core_end);
    return w;
}

std::int32_t Loop4HCWeights::mixer_slot_for_layer(std::int32_t layer_id) const noexcept {
    if (layer_id < 0 || layer_id >= 40) return -1;
    return layer_to_mixer_slot_[static_cast<std::size_t>(layer_id)];
}

kernels::Loop4HCEntryWeights Loop4HCWeights::entry_weights(std::int32_t pass) const {
    if (pass < 1 || pass >= num_passes_) {
        throw std::out_of_range("Loop4HCWeights::entry_weights: pass out of range");
    }
    const auto& ep = entry_passes_[static_cast<std::size_t>(pass - 1)];
    kernels::Loop4HCEntryWeights out{};
    out.q_proj        = entry_shared_.q_proj;
    out.k_proj        = entry_shared_.k_proj;
    out.q_horizon_emb = ep.q_horizon_emb;
    out.slot_biases   = ep.slot_biases;
    out.norm_s_w1     = entry_shared_.norm_s_w1;
    out.norm_a_w1     = entry_shared_.norm_a_w1;
    out.entry_a       = entry_shared_.entry_a;
    out.entry_b       = entry_shared_.entry_b;
    out.g_open_eff    = ep.g_open_eff;
    out.g_mix_eff     = ep.g_mix_eff;
    out.rank          = cfg_.entry_rank;
    out.query_dim     = cfg_.query_dim;
    out.rms_eps       = cfg_.rms_eps;
    return out;
}

kernels::Loop4HCMixerWeights Loop4HCWeights::mixer_weights(std::int32_t mixer_slot,
                                                           std::int32_t pass) const {
    if (mixer_slot < 0 || mixer_slot >= num_mixers() || pass < 1 || pass >= num_passes_) {
        throw std::out_of_range("Loop4HCWeights::mixer_weights: slot or pass out of range");
    }
    const auto& ms = mixer_shared_[static_cast<std::size_t>(mixer_slot)];
    const auto& mp = mixer_passes_[static_cast<std::size_t>(mixer_slot)]
                                  [static_cast<std::size_t>(pass - 1)];
    kernels::Loop4HCMixerWeights out{};
    out.q_proj        = ms.q_proj;
    out.k_proj        = ms.k_proj;
    out.q_horizon_emb = mp.q_horizon_emb;
    out.slot_biases   = mp.slot_biases;
    out.norm_w1       = ms.norm_w1;
    out.mix_a         = ms.mix_a;
    out.mix_b         = ms.mix_b;
    out.g_state_eff   = mp.g_state_eff;
    out.gamma_eff     = mp.gamma_eff;
    out.rank          = cfg_.mixer_rank;
    out.query_dim     = cfg_.query_dim;
    out.rms_eps       = cfg_.rms_eps;
    return out;
}

}  // namespace qwengine::model
