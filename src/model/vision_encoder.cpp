#include "model/vision_encoder.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/nvtx.h"
#include "kernels/vision/vision.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwengine::model {
namespace {

constexpr std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t{255}; }

struct DevGuard {
    int prev = 0;
    explicit DevGuard(int target) {
        CUDA_CHECK(cudaGetDevice(&prev));
        if (prev != target) CUDA_CHECK(cudaSetDevice(target));
    }
    ~DevGuard() { cudaSetDevice(prev); }
};

void compute_axis_bilinear_align_corners(std::int32_t n, std::int32_t side,
                                         std::vector<std::int32_t>& lo,
                                         std::vector<std::int32_t>& hi,
                                         std::vector<float>& w_lo, std::vector<float>& w_hi) {
    lo.resize(static_cast<std::size_t>(n));
    hi.resize(static_cast<std::size_t>(n));
    w_lo.resize(static_cast<std::size_t>(n));
    w_hi.resize(static_cast<std::size_t>(n));
    for (std::int32_t i = 0; i < n; ++i) {
        const float pos = (n <= 1) ? 0.0f
                                   : static_cast<float>(i) * static_cast<float>(side - 1) /
                                         static_cast<float>(n - 1);
        const std::int32_t l = std::min(static_cast<std::int32_t>(std::floor(pos)), side - 1);
        const std::int32_t h = std::min(l + 1, side - 1);
        const float frac     = pos - static_cast<float>(l);
        lo[static_cast<std::size_t>(i)]   = l;
        hi[static_cast<std::size_t>(i)]   = h;
        w_lo[static_cast<std::size_t>(i)] = 1.0f - frac;
        w_hi[static_cast<std::size_t>(i)] = frac;
    }
}

}  // namespace

VisionEncoder::VisionEncoder(const VisionWeights& weights, std::int32_t max_patches_per_batch)
    : weights_(weights), max_patches_per_batch_(std::max<std::int32_t>(256, max_patches_per_batch)) {
    if (!weights_.loaded()) {
        throw std::invalid_argument("VisionEncoder: VisionWeights is not loaded");
    }
    DevGuard guard(weights_.device());
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
        throw std::runtime_error("VisionEncoder: cublasCreate failed");
    }
}

VisionEncoder::~VisionEncoder() {
    DevGuard guard(weights_.device());
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
}

std::vector<__nv_bfloat16> VisionEncoder::encode(std::span<const __nv_bfloat16> patches_bf16,
                                                 std::span<const GridThw> grids) const {
    const VisionConfig& cfg = weights_.config();
    const std::int32_t merge = cfg.spatial_merge;
    const std::int32_t pdim  = cfg.in_channels * cfg.temporal_patch * cfg.patch_size * cfg.patch_size;

    std::int64_t total_patches = 0;
    std::int64_t total_merged  = 0;
    // Expand each (t, h, w) into per-frame-pair entries (1, h, w) because ViT attention is per-frame
    // (merge_temporal = false), allowing clean chunking of long videos along frame boundaries.
    std::vector<GridThw> frame_grids;
    for (const GridThw& g : grids) {
        if (g.t <= 0 || g.h <= 0 || g.w <= 0 || (g.h % merge) != 0 || (g.w % merge) != 0) {
            throw std::invalid_argument("VisionEncoder: invalid grid_thw");
        }
        total_patches += g.patches();
        total_merged += g.merged_tokens(merge);
        for (std::int32_t ti = 0; ti < g.t; ++ti) {
            frame_grids.push_back(GridThw{1, g.h, g.w});
        }
    }
    if (patches_bf16.size() != static_cast<std::size_t>(total_patches) * static_cast<std::size_t>(pdim)) {
        throw std::invalid_argument("VisionEncoder: patches buffer size mismatch");
    }

    std::vector<__nv_bfloat16> output(static_cast<std::size_t>(total_merged) *
                                      static_cast<std::size_t>(cfg.out_hidden_size));
    if (total_patches == 0) return output;

    nvtx::ScopedRange nvtx_encode(nvtx::Name::VisionEncode, nvtx::Category::Vision);
    std::size_t g_idx      = 0;
    std::int64_t patch_off = 0;
    std::int64_t out_off   = 0;
    while (g_idx < frame_grids.size()) {
        std::size_t g_end      = g_idx;
        std::int32_t batch_pts = 0;
        while (g_end < frame_grids.size()) {
            const std::int32_t fp = frame_grids[g_end].patches();
            if (batch_pts > 0 && batch_pts + fp > max_patches_per_batch_) break;
            batch_pts += fp;
            ++g_end;
        }
        const std::int32_t batch_merged = batch_pts / (merge * merge);
        encode_batch(patches_bf16.data() + patch_off * pdim, batch_pts,
                     std::span<const GridThw>(frame_grids.data() + g_idx, g_end - g_idx),
                     output.data() + out_off * cfg.out_hidden_size);
        patch_off += batch_pts;
        out_off += batch_merged;
        g_idx = g_end;
    }
    return output;
}

void VisionEncoder::encode_batch(const __nv_bfloat16* patches_host, std::int32_t N,
                                 std::span<const GridThw> batch_grids,
                                 __nv_bfloat16* out_host) const {
    const VisionConfig& cfg  = weights_.config();
    const std::int32_t H     = cfg.hidden_size;        // 1152
    const std::int32_t I     = cfg.intermediate_size;  // 4304
    const std::int32_t O     = cfg.out_hidden_size;    // 2048
    const std::int32_t merge = cfg.spatial_merge;      // 2
    const std::int32_t Mdim  = H * merge * merge;      // 4608
    const std::int32_t Pdim  = cfg.in_channels * cfg.temporal_patch * cfg.patch_size * cfg.patch_size;
    const std::int32_t side  = static_cast<std::int32_t>(std::lround(std::sqrt(cfg.num_pos_embeds)));
    const std::int32_t hd    = H / cfg.num_heads;      // 72
    const std::int32_t Nm    = N / (merge * merge);

    // Precompute host metadata: bilinear pos_embed 4-taps, 2D RoPE (h, w), and cu_seqlens.
    std::vector<std::int32_t> interp_idx(static_cast<std::size_t>(N) * 4);
    std::vector<float> interp_w(static_cast<std::size_t>(N) * 4);
    std::vector<std::int32_t> pos_hw(static_cast<std::size_t>(N) * 2);
    std::vector<std::int32_t> cu_seqlens;
    cu_seqlens.reserve(batch_grids.size() + 1);
    cu_seqlens.push_back(0);
    std::int32_t max_seg_len = 0;

    std::vector<std::int32_t> h_lo, h_hi, w_lo, w_hi;
    std::vector<float> hw_lo, hw_hi, ww_lo, ww_hi;
    std::int32_t cursor = 0;
    for (const GridThw& g : batch_grids) {
        compute_axis_bilinear_align_corners(g.h, side, h_lo, h_hi, hw_lo, hw_hi);
        compute_axis_bilinear_align_corners(g.w, side, w_lo, w_hi, ww_lo, ww_hi);
        const std::int32_t blocks_h = g.h / merge;
        const std::int32_t blocks_w = g.w / merge;
        for (std::int32_t ti = 0; ti < g.t; ++ti) {
            for (std::int32_t bh = 0; bh < blocks_h; ++bh) {
                for (std::int32_t bw = 0; bw < blocks_w; ++bw) {
                    for (std::int32_t ir = 0; ir < merge; ++ir) {
                        for (std::int32_t ic = 0; ic < merge; ++ic) {
                            const std::int32_t r = bh * merge + ir;
                            const std::int32_t c = bw * merge + ic;
                            const std::size_t ur = static_cast<std::size_t>(r);
                            const std::size_t uc = static_cast<std::size_t>(c);
                            pos_hw[static_cast<std::size_t>(cursor) * 2 + 0] = r;
                            pos_hw[static_cast<std::size_t>(cursor) * 2 + 1] = c;

                            const std::size_t b4 = static_cast<std::size_t>(cursor) * 4;
                            interp_idx[b4 + 0]   = h_lo[ur] * side + w_lo[uc];
                            interp_idx[b4 + 1]   = h_lo[ur] * side + w_hi[uc];
                            interp_idx[b4 + 2]   = h_hi[ur] * side + w_lo[uc];
                            interp_idx[b4 + 3]   = h_hi[ur] * side + w_hi[uc];
                            interp_w[b4 + 0]     = hw_lo[ur] * ww_lo[uc];
                            interp_w[b4 + 1]     = hw_lo[ur] * ww_hi[uc];
                            interp_w[b4 + 2]     = hw_hi[ur] * ww_lo[uc];
                            interp_w[b4 + 3]     = hw_hi[ur] * ww_hi[uc];
                            ++cursor;
                        }
                    }
                }
            }
            const std::int32_t seg = g.h * g.w;
            max_seg_len            = std::max(max_seg_len, seg);
            cu_seqlens.push_back(cursor);
        }
    }

    DevGuard guard(weights_.device());

    // Single transient workspace allocation for the batch (released at scope exit).
    // Buffers:
    //   x:       [N, H]       BF16 (residual stream)
    //   norm:    [N, H]       BF16 (LayerNorm output & attn output / proj output)
    //   big:     max([N, Pdim], [N, 3*H], [N, I], [Nm, Mdim]) BF16
    //   aux:     max([N, H], [Nm, O]) BF16
    //   meta:    interp_idx [N, 4] + interp_w [N, 4] + pos_hw [N, 2] + cu_seqlens [segs + 1]
    const std::size_t sz_x    = align256(static_cast<std::size_t>(N) * H * sizeof(__nv_bfloat16));
    const std::size_t sz_norm = sz_x;
    const std::size_t big_el  = std::max<std::size_t>(
        {static_cast<std::size_t>(N) * Pdim, static_cast<std::size_t>(N) * 3 * H,
         static_cast<std::size_t>(N) * I, static_cast<std::size_t>(Nm) * Mdim});
    const std::size_t sz_big  = align256(big_el * sizeof(__nv_bfloat16));
    const std::size_t aux_el  = std::max<std::size_t>(static_cast<std::size_t>(N) * H,
                                                      static_cast<std::size_t>(Nm) * O);
    const std::size_t sz_aux  = align256(aux_el * sizeof(__nv_bfloat16));
    const std::size_t sz_idx  = align256(interp_idx.size() * sizeof(std::int32_t));
    const std::size_t sz_iw   = align256(interp_w.size() * sizeof(float));
    const std::size_t sz_pos  = align256(pos_hw.size() * sizeof(std::int32_t));
    const std::size_t sz_cu   = align256(cu_seqlens.size() * sizeof(std::int32_t));

    DeviceBuffer scratch(sz_x + sz_norm + sz_big + sz_aux + sz_idx + sz_iw + sz_pos + sz_cu);
    auto* p = static_cast<unsigned char*>(scratch.p);
    auto* d_x    = reinterpret_cast<__nv_bfloat16*>(p); p += sz_x;
    auto* d_norm = reinterpret_cast<__nv_bfloat16*>(p); p += sz_norm;
    auto* d_big  = reinterpret_cast<__nv_bfloat16*>(p); p += sz_big;
    auto* d_aux  = reinterpret_cast<__nv_bfloat16*>(p); p += sz_aux;
    auto* d_idx  = reinterpret_cast<std::int32_t*>(p);  p += sz_idx;
    auto* d_iw   = reinterpret_cast<float*>(p);         p += sz_iw;
    auto* d_pos  = reinterpret_cast<std::int32_t*>(p);  p += sz_pos;
    auto* d_cu   = reinterpret_cast<std::int32_t*>(p);

    // Upload patches and metadata.
    CUDA_CHECK(cudaMemcpyAsync(d_big, patches_host,
                               static_cast<std::size_t>(N) * Pdim * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_idx, interp_idx.data(), interp_idx.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_iw, interp_w.data(), interp_w.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_pos, pos_hw.data(), pos_hw.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_cu, cu_seqlens.data(), cu_seqlens.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream_));

    // 1. Patch embedding + bias + bilinear interpolated pos_embed.
    {
        nvtx::ScopedRange nvtx_pe(nvtx::Name::VisionPatchEmbedding, nvtx::Category::Vision);
        const auto& pe = weights_.patch_embed();
        kernels::vision_gemm_bf16(cublas_, d_big, pe.weight, d_x, N, H, Pdim, stream_);
        kernels::vision_add_bias_pos_embed(d_x, pe.bias, weights_.pos_embed(), d_idx, d_iw, N, H,
                                           stream_);
    }

    // 2. 27 ViT blocks.
    const std::int32_t num_segs = static_cast<std::int32_t>(cu_seqlens.size()) - 1;
    for (const auto& blk : weights_.blocks()) {
        nvtx::ScopedRange nvtx_layer(nvtx::Name::VisionLayer, nvtx::Category::Vision);
        // Self-attention branch
        {
            nvtx::ScopedRange nvtx_attn(nvtx::Name::VisionAttention, nvtx::Category::Vision);
            kernels::vision_layernorm_bf16(d_x, blk.norm1.weight, blk.norm1.bias, d_norm, N, H,
                                           1e-6f, stream_);
            kernels::vision_gemm_bf16(cublas_, d_norm, blk.qkv.weight, d_big, N, 3 * H, H, stream_);
            kernels::vision_qkv_bias_rope_2d_bf16(d_big, blk.qkv.bias, d_pos, N, cfg.num_heads, hd,
                                                  cfg.rope_theta, stream_);
            kernels::vision_attention_bf16(d_big, d_cu, num_segs, max_seg_len, d_norm, N,
                                           cfg.num_heads, hd, stream_);
            kernels::vision_gemm_bf16(cublas_, d_norm, blk.proj.weight, d_aux, N, H, H, stream_);
            kernels::vision_bias_residual_bf16(d_aux, blk.proj.bias, d_x, N, H, stream_);
        }
        // MLP branch (gelu_pytorch_tanh)
        {
            nvtx::ScopedRange nvtx_mlp(nvtx::Name::VisionMlp, nvtx::Category::Vision);
            kernels::vision_layernorm_bf16(d_x, blk.norm2.weight, blk.norm2.bias, d_norm, N, H,
                                           1e-6f, stream_);
            kernels::vision_gemm_bf16(cublas_, d_norm, blk.fc1.weight, d_big, N, I, H, stream_);
            kernels::vision_bias_gelu_bf16(d_big, blk.fc1.bias, N, I, /*tanh_approx=*/true,
                                           stream_);
            kernels::vision_gemm_bf16(cublas_, d_big, blk.fc2.weight, d_aux, N, H, I, stream_);
            kernels::vision_bias_residual_bf16(d_aux, blk.fc2.bias, d_x, N, H, stream_);
        }
    }

    // 3. 2x2 Spatial Merger (use_postshuffle_norm = false, exact erf GELU).
    {
        nvtx::ScopedRange nvtx_merge(nvtx::Name::VisionMerge, nvtx::Category::Vision);
        const auto& m = weights_.merger();
        kernels::vision_layernorm_bf16(d_x, m.norm.weight, m.norm.bias, d_norm, N, H, 1e-6f,
                                       stream_);
        // d_norm is already in merge-block order [Nm, merge*merge*H = 4608]!
        kernels::vision_gemm_bf16(cublas_, d_norm, m.fc1.weight, d_big, Nm, Mdim, Mdim, stream_);
        kernels::vision_bias_gelu_bf16(d_big, m.fc1.bias, Nm, Mdim, /*tanh_approx=*/false, stream_);
        kernels::vision_gemm_bf16(cublas_, d_big, m.fc2.weight, d_aux, Nm, O, Mdim, stream_);
        kernels::vision_add_bias_bf16(d_aux, m.fc2.bias, Nm, O, stream_);
    }

    // Copy merged [Nm, O] BF16 embeddings to host.
    CUDA_CHECK(cudaMemcpyAsync(out_host, d_aux,
                               static_cast<std::size_t>(Nm) * O * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

}  // namespace qwengine::model
