#include "model/vision_weights.h"

#include "core/device.h"

#include <spdlog/spdlog.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwengine::model {
namespace {

constexpr std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t{255}; }

struct PendingCopy {
    std::string name;
    SafetensorsRef ref;
    std::size_t offset = 0;
    std::size_t bytes  = 0;
    const __nv_bfloat16** dst_ptr = nullptr;
};

}  // namespace

bool VisionWeights::has_vision_tensors(const SafetensorsModel& model) {
    return static_cast<bool>(model.find("model.visual.patch_embed.proj.weight"));
}

VisionWeights VisionWeights::load(const SafetensorsModel& model, const VisionConfig& cfg,
                                  int device, cudaStream_t stream) {
    VisionWeights w;
    w.device_ = device;
    w.cfg_    = cfg;
    if (!cfg.present || !has_vision_tensors(model)) return w;

    int prev_dev = 0;
    CUDA_CHECK(cudaGetDevice(&prev_dev));
    struct DevGuard {
        int prev;
        ~DevGuard() { cudaSetDevice(prev); }
    } guard{prev_dev};
    CUDA_CHECK(cudaSetDevice(device));

    std::vector<PendingCopy> plan;
    std::size_t total_bytes = 0;

    auto add = [&](const std::string& name, const __nv_bfloat16** target, std::int64_t expected_elems) {
        SafetensorsRef ref = model.find(name);
        if (!ref) {
            throw std::runtime_error("VisionWeights: missing tensor '" + name + "'");
        }
        if (ref->dtype != "BF16") {
            throw std::runtime_error("VisionWeights: expected BF16 for '" + name + "', got " +
                                     ref->dtype);
        }
        if (ref->numel() != expected_elems) {
            throw std::runtime_error("VisionWeights: unexpected numel for '" + name + "': got " +
                                     std::to_string(ref->numel()) + ", expected " +
                                     std::to_string(expected_elems));
        }
        const std::size_t off = align256(total_bytes);
        plan.push_back(PendingCopy{name, ref, off, static_cast<std::size_t>(ref->bytes), target});
        total_bytes = off + static_cast<std::size_t>(ref->bytes);
    };

    const std::int32_t H    = cfg.hidden_size;
    const std::int32_t I    = cfg.intermediate_size;
    const std::int32_t O    = cfg.out_hidden_size;
    const std::int32_t Pdim = cfg.in_channels * cfg.temporal_patch * cfg.patch_size * cfg.patch_size;
    const std::int32_t Mdim = H * cfg.spatial_merge * cfg.spatial_merge;

    w.patch_embed_.out_dim = H;
    w.patch_embed_.in_dim  = Pdim;
    add("model.visual.patch_embed.proj.weight", &w.patch_embed_.weight, std::int64_t(H) * Pdim);
    add("model.visual.patch_embed.proj.bias", &w.patch_embed_.bias, H);
    add("model.visual.pos_embed.weight", &w.pos_embed_, std::int64_t(cfg.num_pos_embeds) * H);

    w.blocks_.resize(static_cast<std::size_t>(cfg.depth));
    for (int l = 0; l < cfg.depth; ++l) {
        const std::string p = "model.visual.blocks." + std::to_string(l) + ".";
        auto& b             = w.blocks_[static_cast<std::size_t>(l)];
        add(p + "norm1.weight", &b.norm1.weight, H);
        add(p + "norm1.bias", &b.norm1.bias, H);
        b.qkv.out_dim = 3 * H;
        b.qkv.in_dim  = H;
        add(p + "attn.qkv.weight", &b.qkv.weight, std::int64_t(3) * H * H);
        add(p + "attn.qkv.bias", &b.qkv.bias, 3 * H);
        b.proj.out_dim = H;
        b.proj.in_dim  = H;
        add(p + "attn.proj.weight", &b.proj.weight, std::int64_t(H) * H);
        add(p + "attn.proj.bias", &b.proj.bias, H);
        add(p + "norm2.weight", &b.norm2.weight, H);
        add(p + "norm2.bias", &b.norm2.bias, H);
        b.fc1.out_dim = I;
        b.fc1.in_dim  = H;
        add(p + "mlp.linear_fc1.weight", &b.fc1.weight, std::int64_t(I) * H);
        add(p + "mlp.linear_fc1.bias", &b.fc1.bias, I);
        b.fc2.out_dim = H;
        b.fc2.in_dim  = I;
        add(p + "mlp.linear_fc2.weight", &b.fc2.weight, std::int64_t(H) * I);
        add(p + "mlp.linear_fc2.bias", &b.fc2.bias, H);
    }

    add("model.visual.merger.norm.weight", &w.merger_.norm.weight, H);
    add("model.visual.merger.norm.bias", &w.merger_.norm.bias, H);
    w.merger_.fc1.out_dim = Mdim;
    w.merger_.fc1.in_dim  = Mdim;
    add("model.visual.merger.linear_fc1.weight", &w.merger_.fc1.weight, std::int64_t(Mdim) * Mdim);
    add("model.visual.merger.linear_fc1.bias", &w.merger_.fc1.bias, Mdim);
    w.merger_.fc2.out_dim = O;
    w.merger_.fc2.in_dim  = Mdim;
    add("model.visual.merger.linear_fc2.weight", &w.merger_.fc2.weight, std::int64_t(O) * Mdim);
    add("model.visual.merger.linear_fc2.bias", &w.merger_.fc2.bias, O);

    total_bytes = align256(total_bytes);
    w.buf_      = DeviceBuffer(total_bytes);
    auto* base  = static_cast<unsigned char*>(w.buf_.p);

    // Stage through a reusable host buffer (~32 MiB) to keep peak host RAM small during load.
    std::size_t max_tensor = 0;
    for (const auto& c : plan) max_tensor = std::max(max_tensor, c.bytes);
    std::vector<unsigned char> host_tmp(max_tensor);

    for (const auto& c : plan) {
        c.ref.file->read(*c.ref.tensor, host_tmp.data());
        CUDA_CHECK(cudaMemcpyAsync(base + c.offset, host_tmp.data(), c.bytes,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        *c.dst_ptr = reinterpret_cast<const __nv_bfloat16*>(base + c.offset);
    }

    spdlog::info("loaded Qwen4 vision tower on GPU {}: {} blocks, {:.1f} MiB BF16", device,
                 cfg.depth, static_cast<double>(total_bytes) / (1024.0 * 1024.0));
    return w;
}

}  // namespace qwengine::model
