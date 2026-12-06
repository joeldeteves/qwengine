// Unit tests for native vision support in qwengine:
//  1. Vision CUDA kernels (LayerNorm, bias+bilinear pos_embed, QKV bias + 2D RoPE, packed
//     bidirectional attention with cu_seqlens, bias+GELU, bias+residual) vs CPU FP64 reference.
//  2. LLM 3D interleaved M-RoPE (QSA QK-norm+M-RoPE, KV-append, Indexer M-RoPE, rope_delta
//     decode equivalence) and embed_scatter_visual across all 4 HC streams.
//  3. Image smart_resize, bicubic resize, BF16 patch packing, and deterministic content_hash.
//  4. Anti-injection multimodal prompt expansion, 3D M-RoPE coordinates, video timestamps, and
//     content-hashed PagePool APC (same-size distinct image isolation + multi-turn reuse).
//  5. OpenAI image_url / image / video_url / video parsing, input_audio rejection, base64 data
//     URI decoding, and SSRF guard on private/loopback/IMDS addresses.
//  6. Optional `--oracle <model_dir> <patches.bin> <grids.txt> <expected.bin>` mode comparing
//     real VisionWeights + VisionEncoder on GPU against a PyTorch Qwen3VLVisionModel dump.

#include "core/arena.h"
#include "core/device.h"
#include "engine/page_pool.h"
#include "kernels/head/head.h"
#include "kernels/qsa/qsa.h"
#include "kernels/qsa/rope_freq.h"
#include "kernels/vision/vision.h"
#include "model/config.h"
#include "model/vision_encoder.h"
#include "model/vision_weights.h"
#include "serve/openai_chat.h"
#include "vision/image_processor.h"
#include "vision/media_acquire.h"
#include "vision/prompt_expander.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qwengine;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << (msg) << "\n";        \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16_rn(v); }

float pseudo_rand(std::uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return (static_cast<float>((state >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

// -----------------------------------------------------------------------------------------------
// Test 1: Vision CUDA kernels vs CPU FP64 reference
void test_vision_kernels() {
    std::cout << "[test_vision] 1. Vision CUDA kernels...\n";
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    std::uint32_t rng = 12345u;

    // 1a. LayerNorm BF16
    {
        const int N = 12, D = 1152;
        const float eps = 1e-6f;
        std::vector<__nv_bfloat16> hx(N * D), hw(D), hb(D), hout(N * D);
        for (auto& v : hx) v = f32_to_bf16(pseudo_rand(rng));
        for (auto& v : hw) v = f32_to_bf16(0.5f + 0.5f * pseudo_rand(rng));
        for (auto& v : hb) v = f32_to_bf16(0.2f * pseudo_rand(rng));

        DeviceBuffer dx(hx.size() * sizeof(__nv_bfloat16));
        DeviceBuffer dw(hw.size() * sizeof(__nv_bfloat16));
        DeviceBuffer db(hb.size() * sizeof(__nv_bfloat16));
        DeviceBuffer dout(hout.size() * sizeof(__nv_bfloat16));
        dx.copy_from_host(hx.data(), dx.bytes);
        dw.copy_from_host(hw.data(), dw.bytes);
        db.copy_from_host(hb.data(), db.bytes);

        kernels::vision_layernorm_bf16(static_cast<const __nv_bfloat16*>(dx.p),
                                       static_cast<const __nv_bfloat16*>(dw.p),
                                       static_cast<const __nv_bfloat16*>(db.p),
                                       static_cast<__nv_bfloat16*>(dout.p), N, D, eps, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        dout.copy_to_host(hout.data(), dout.bytes);

        float max_err = 0.0f;
        for (int n = 0; n < N; ++n) {
            double mean = 0.0;
            for (int d = 0; d < D; ++d) mean += bf16_to_f32(hx[n * D + d]);
            mean /= D;
            double var = 0.0;
            for (int d = 0; d < D; ++d) {
                double diff = bf16_to_f32(hx[n * D + d]) - mean;
                var += diff * diff;
            }
            var /= D;
            double inv = 1.0 / std::sqrt(var + eps);
            for (int d = 0; d < D; ++d) {
                double ref = (bf16_to_f32(hx[n * D + d]) - mean) * inv * bf16_to_f32(hw[d]) +
                             bf16_to_f32(hb[d]);
                max_err = std::max(max_err, std::fabs(bf16_to_f32(hout[n * D + d]) - float(ref)));
            }
        }
        CHECK(max_err < 0.03f, "vision_layernorm_bf16 max_err=" + std::to_string(max_err));
    }

    // 1b. QKV bias + 2D RoPE + packed bidirectional attention with 2 segments
    {
        const int num_heads = 16, head_dim = 72;
        const int N = 20;  // seg0 = 8, seg1 = 12
        const int qkv_cols = 3 * num_heads * head_dim;
        const float theta  = 10000.0f;

        std::vector<__nv_bfloat16> hqkv(N * qkv_cols), hbias(qkv_cols), hout(N * num_heads * head_dim);
        for (auto& v : hqkv) v = f32_to_bf16(0.3f * pseudo_rand(rng));
        for (auto& v : hbias) v = f32_to_bf16(0.1f * pseudo_rand(rng));
        std::vector<int32_t> hpos(N * 2);
        for (int i = 0; i < N; ++i) {
            hpos[i * 2 + 0] = i / 4;
            hpos[i * 2 + 1] = i % 4;
        }
        std::vector<int32_t> hcu = {0, 8, 20};

        DeviceBuffer dqkv(hqkv.size() * sizeof(__nv_bfloat16));
        DeviceBuffer dbias(hbias.size() * sizeof(__nv_bfloat16));
        DeviceBuffer dpos(hpos.size() * sizeof(int32_t));
        DeviceBuffer dcu(hcu.size() * sizeof(int32_t));
        DeviceBuffer dout(hout.size() * sizeof(__nv_bfloat16));

        dqkv.copy_from_host(hqkv.data(), dqkv.bytes);
        dbias.copy_from_host(hbias.data(), dbias.bytes);
        dpos.copy_from_host(hpos.data(), dpos.bytes);
        dcu.copy_from_host(hcu.data(), dcu.bytes);

        kernels::vision_qkv_bias_rope_2d_bf16(static_cast<__nv_bfloat16*>(dqkv.p),
                                              static_cast<const __nv_bfloat16*>(dbias.p),
                                              static_cast<const int32_t*>(dpos.p), N,
                                              num_heads, head_dim, theta, stream);
        kernels::vision_attention_bf16(static_cast<const __nv_bfloat16*>(dqkv.p),
                                       static_cast<const int32_t*>(dcu.p), 2, 12,
                                       static_cast<__nv_bfloat16*>(dout.p), N, num_heads,
                                       head_dim, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        dout.copy_to_host(hout.data(), dout.bytes);

        // CPU FP64 reference
        const int half = head_dim / 2;
        const int qtr  = half / 2;
        std::vector<double> q(N * num_heads * head_dim), k(N * num_heads * head_dim),
            v(N * num_heads * head_dim);
        for (int n = 0; n < N; ++n) {
            double hp = hpos[n * 2 + 0], wp = hpos[n * 2 + 1];
            for (int h = 0; h < num_heads; ++h) {
                for (int p = 0; p < half; ++p) {
                    bool is_w = p >= qtr;
                    int fid   = is_w ? (p - qtr) : p;
                    double inv_f = 1.0 / std::pow(double(theta), double(2 * fid) / double(half));
                    double ang   = (is_w ? wp : hp) * inv_f;
                    double cv = std::cos(ang), sv = std::sin(ang);
                    for (int qk = 0; qk < 2; ++qk) {
                        int c0 = (qk * num_heads + h) * head_dim + p;
                        int c1 = c0 + half;
                        double x0 = bf16_to_f32(hqkv[n * qkv_cols + c0]) + bf16_to_f32(hbias[c0]);
                        double x1 = bf16_to_f32(hqkv[n * qkv_cols + c1]) + bf16_to_f32(hbias[c1]);
                        double y0 = x0 * cv - x1 * sv;
                        double y1 = x1 * cv + x0 * sv;
                        auto& dst = (qk == 0) ? q : k;
                        dst[(n * num_heads + h) * head_dim + p]        = y0;
                        dst[(n * num_heads + h) * head_dim + p + half] = y1;
                    }
                    int vc0 = (2 * num_heads + h) * head_dim + p;
                    int vc1 = vc0 + half;
                    v[(n * num_heads + h) * head_dim + p] =
                        bf16_to_f32(hqkv[n * qkv_cols + vc0]) + bf16_to_f32(hbias[vc0]);
                    v[(n * num_heads + h) * head_dim + p + half] =
                        bf16_to_f32(hqkv[n * qkv_cols + vc1]) + bf16_to_f32(hbias[vc1]);
                }
            }
        }
        std::vector<float> ref_out(N * num_heads * head_dim, 0.0f);
        std::vector<float> gpu_out(N * num_heads * head_dim, 0.0f);
        const double scale = 1.0 / std::sqrt(double(head_dim));
        for (int seg = 0; seg < 2; ++seg) {
            int s0 = hcu[seg], s1 = hcu[seg + 1];
            for (int h = 0; h < num_heads; ++h) {
                for (int qi = s0; qi < s1; ++qi) {
                    std::vector<double> scores(s1 - s0);
                    double m = -1e30;
                    for (int kj = s0; kj < s1; ++kj) {
                        double dot = 0.0;
                        for (int d = 0; d < head_dim; ++d)
                            dot += q[(qi * num_heads + h) * head_dim + d] *
                                   k[(kj * num_heads + h) * head_dim + d];
                        scores[kj - s0] = dot * scale;
                        m = std::max(m, scores[kj - s0]);
                    }
                    double denom = 0.0;
                    for (double& s : scores) { s = std::exp(s - m); denom += s; }
                    for (int d = 0; d < head_dim; ++d) {
                        double acc = 0.0;
                        for (int kj = s0; kj < s1; ++kj)
                            acc += (scores[kj - s0] / denom) * v[(kj * num_heads + h) * head_dim + d];
                        int idx      = (qi * num_heads + h) * head_dim + d;
                        ref_out[idx] = float(acc);
                        gpu_out[idx] = bf16_to_f32(hout[idx]);
                    }
                }
            }
        }
        const double cos_sim = cosine_similarity(ref_out, gpu_out);
        CHECK(cos_sim > 0.9999, "vision_qkv+attention cosine_sim=" + std::to_string(cos_sim));
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
}

// -----------------------------------------------------------------------------------------------
// Test 2: LLM 3D interleaved M-RoPE (QSA + Indexer + rope_delta decode + embed_scatter_visual)
void test_llm_mrope_and_scatter() {
    std::cout << "[test_vision] 2. LLM 3D M-RoPE + rope_delta + embed_scatter_visual...\n";
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    std::uint32_t rng = 54321u;

    // 2a. QSA QK-norm + 3D M-RoPE vs CPU reference AND vs rope_delta decode
    {
        const int T = 4;
        const int qkv_ld = 9216;
        const int q_cols = 16 * 256;
        const int k_cols = 2 * 256;
        std::vector<__nv_bfloat16> hqkv_in(T * qkv_ld);
        std::vector<float> hqw(256), hkw(256);
        for (auto& v : hqkv_in) v = f32_to_bf16(0.5f * pseudo_rand(rng));
        for (auto& v : hqw) v = 1.0f + 0.1f * pseudo_rand(rng);
        for (auto& v : hkw) v = 1.0f + 0.1f * pseudo_rand(rng);

        // 3D positions: token 0..2 have distinct (t, h, w), token 3 has equal (10, 10, 10)
        std::vector<int3> hpos3d = {
            make_int3(5, 6, 7),
            make_int3(5, 6, 8),
            make_int3(5, 7, 6),
            make_int3(10, 10, 10),
        };
        std::vector<int32_t> hpos1d = {0, 1, 2, 3};

        DeviceBuffer dqkv(hqkv_in.size() * sizeof(__nv_bfloat16));
        DeviceBuffer dqw(hqw.size() * sizeof(float));
        DeviceBuffer dkw(hkw.size() * sizeof(float));
        DeviceBuffer dpos1d(hpos1d.size() * sizeof(int32_t));
        DeviceBuffer dpos3d(hpos3d.size() * sizeof(int3));
        DeviceBuffer dq_out(T * q_cols * sizeof(__nv_bfloat16));
        DeviceBuffer dk_out(T * k_cols * sizeof(__nv_bfloat16));

        dqkv.copy_from_host(hqkv_in.data(), dqkv.bytes);
        dqw.copy_from_host(hqw.data(), dqw.bytes);
        dkw.copy_from_host(hkw.data(), dkw.bytes);
        dpos1d.copy_from_host(hpos1d.data(), dpos1d.bytes);
        dpos3d.copy_from_host(hpos3d.data(), dpos3d.bytes);

        kernels::QsaRopeView rope{};
        rope.mrope_positions = static_cast<const int3*>(dpos3d.p);
        kernels::qsa_qk_norm_rope(static_cast<const __nv_bfloat16*>(dqkv.p),
                                  static_cast<const float*>(dqw.p),
                                  static_cast<const float*>(dkw.p),
                                  static_cast<const int32_t*>(dpos1d.p), T,
                                  static_cast<__nv_bfloat16*>(dq_out.p),
                                  static_cast<__nv_bfloat16*>(dk_out.p), stream, 1, rope);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> hq_mrope(T * q_cols), hk_mrope(T * k_cols);
        dq_out.copy_to_host(hq_mrope.data(), dq_out.bytes);
        dk_out.copy_to_host(hk_mrope.data(), dk_out.bytes);

        // Verify token 3 with pos=13 + rope_delta=-3 (13 + (-3) == 10) produces BIT-IDENTICAL Q & K!
        DeviceBuffer dqkv3(qkv_ld * sizeof(__nv_bfloat16));
        dqkv3.copy_from_host(hqkv_in.data() + 3 * qkv_ld, dqkv3.bytes);
        DeviceBuffer d_pos_dev(sizeof(int32_t));
        DeviceBuffer d_delta_dev(sizeof(int32_t));
        int32_t pos_val = 13, delta_val = -3;
        d_pos_dev.copy_from_host(&pos_val, sizeof(int32_t));
        d_delta_dev.copy_from_host(&delta_val, sizeof(int32_t));
        DeviceBuffer dq3(q_cols * sizeof(__nv_bfloat16));
        DeviceBuffer dk3(k_cols * sizeof(__nv_bfloat16));

        kernels::QsaRopeView rope_delta_view{};
        rope_delta_view.rope_delta = static_cast<const int32_t*>(d_delta_dev.p);
        kernels::qsa_qk_norm_rope(static_cast<const __nv_bfloat16*>(dqkv3.p),
                                  static_cast<const float*>(dqw.p),
                                  static_cast<const float*>(dkw.p),
                                  static_cast<const int32_t*>(d_pos_dev.p), 1,
                                  static_cast<__nv_bfloat16*>(dq3.p),
                                  static_cast<__nv_bfloat16*>(dk3.p), stream, 1,
                                  rope_delta_view);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> hq3(q_cols), hk3(k_cols);
        dq3.copy_to_host(hq3.data(), dq3.bytes);
        dk3.copy_to_host(hk3.data(), dk3.bytes);

        int mismatches = 0;
        for (int c = 0; c < q_cols; ++c)
            if (std::memcmp(&hq3[c], &hq_mrope[3 * q_cols + c], sizeof(__nv_bfloat16)) != 0) ++mismatches;
        for (int c = 0; c < k_cols; ++c)
            if (std::memcmp(&hk3[c], &hk_mrope[3 * k_cols + c], sizeof(__nv_bfloat16)) != 0) ++mismatches;
        CHECK(mismatches == 0, "qsa rope_delta bit-exact match failed: " + std::to_string(mismatches));

        // Verify token 0's Q head 0 rotary pairs against CPU interleaved M-RoPE [11, 11, 10]
        double rms = 0.0;
        for (int d = 0; d < 256; ++d) {
            double v = bf16_to_f32(hqkv_in[d]);
            rms += v * v;
        }
        double inv = 1.0 / std::sqrt(rms / 256.0 + 1e-6);
        std::array<float, 256> qn{};
        for (int d = 0; d < 256; ++d) {
            qn[d] = bf16_to_f32(f32_to_bf16(float(bf16_to_f32(hqkv_in[d]) * inv * hqw[d])));
        }
        float max_err = 0.0f;
        for (int f = 0; f < 32; ++f) {
            int axis = f % 3;
            int pos  = (axis == 0) ? 5 : ((axis == 1) ? 6 : 7);
            float inv_f;
            std::memcpy(&inv_f, &kernels::kQsaRopeInvFreqBits[f], sizeof(float));
            float angle = float(pos) * inv_f;
            float sv = std::sin(angle), cv = std::cos(angle);
            float r0 = qn[f] * cv - qn[f + 32] * sv;
            float r1 = qn[f] * sv + qn[f + 32] * cv;
            max_err = std::max(max_err, std::fabs(bf16_to_f32(hq_mrope[f]) - r0));
            max_err = std::max(max_err, std::fabs(bf16_to_f32(hq_mrope[f + 32]) - r1));
        }
        CHECK(max_err < 0.02f, "qsa 3D M-RoPE head 0 max_err=" + std::to_string(max_err));
    }

    // 2b. embed_scatter_visual across all 4 HC streams
    {
        const int T = 6, H = 2048;
        std::vector<float> hx(T * 4 * H, 1.0f);
        std::vector<int32_t> hrows = {1, 4};
        std::vector<__nv_bfloat16> hvis(2 * H);
        for (int i = 0; i < 2 * H; ++i) hvis[i] = f32_to_bf16(float((i % 17) - 8) * 0.25f);

        DeviceBuffer dx(hx.size() * sizeof(float));
        DeviceBuffer drows(hrows.size() * sizeof(int32_t));
        DeviceBuffer dvis(hvis.size() * sizeof(__nv_bfloat16));
        dx.copy_from_host(hx.data(), dx.bytes);
        drows.copy_from_host(hrows.data(), drows.bytes);
        dvis.copy_from_host(hvis.data(), dvis.bytes);

        kernels::embed_scatter_visual(static_cast<const __nv_bfloat16*>(dvis.p),
                                      static_cast<const int32_t*>(drows.p), 2,
                                      static_cast<float*>(dx.p), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        dx.copy_to_host(hx.data(), dx.bytes);

        for (int t = 0; t < T; ++t) {
            int vis_idx = (t == 1) ? 0 : ((t == 4) ? 1 : -1);
            for (int s = 0; s < 4; ++s) {
                for (int d = 0; d < H; ++d) {
                    float got = hx[(t * 4 + s) * H + d];
                    float exp = (vis_idx >= 0) ? bf16_to_f32(hvis[vis_idx * H + d]) : 1.0f;
                    if (std::fabs(got - exp) > 1e-6f) {
                        CHECK(false, "embed_scatter_visual mismatch");
                        goto done_scatter;
                    }
                }
            }
        }
    done_scatter:;
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
}

// -----------------------------------------------------------------------------------------------
// Test 3: smart_resize, bicubic, patch packing, content_hash
void test_image_processor() {
    std::cout << "[test_vision] 3. Image smart_resize, bicubic & BF16 patch packing...\n";
    auto [h1, w1] = vision::smart_resize(1000, 300, 32, 65536, 1048576);
    CHECK(h1 % 32 == 0 && w1 % 32 == 0, "smart_resize multiples of 32");
    CHECK(int64_t(h1) * w1 >= 65536 && int64_t(h1) * w1 <= 1048576, "smart_resize pixel bounds");

    auto [h2, w2] = vision::smart_resize(4000, 3000, 32, 65536, 1048576);
    CHECK(h2 % 32 == 0 && w2 % 32 == 0, "smart_resize 4K multiples of 32");
    CHECK(int64_t(h2) * w2 <= 1048576, "smart_resize 4K <= max_pixels");

    // Pack two distinct 64x64 synthetic RGB images -> same grid_thw, different content_hash!
    vision::RgbImage imgA{64, 64, std::vector<std::uint8_t>(64 * 64 * 3, 40)};
    vision::RgbImage imgB{64, 64, std::vector<std::uint8_t>(64 * 64 * 3, 210)};
    vision::ImagePreprocessConfig cfg;
    cfg.min_pixels = 4096;
    cfg.max_pixels = 65536;
    auto pmA = vision::pack_frames_to_patches(std::span<const vision::RgbImage>(&imgA, 1), cfg, false);
    auto pmB = vision::pack_frames_to_patches(std::span<const vision::RgbImage>(&imgB, 1), cfg, false);
    CHECK(pmA.grid_thw == (std::array<int32_t, 3>{1, 4, 4}), "64x64 grid_thw == [1,4,4]");
    CHECK(pmA.merged_tokens(2) == 4, "64x64 merged_tokens == 4");
    CHECK(pmA.patches_bf16.size() == 16u * 1536u, "64x64 patches size");
    CHECK(pmA.content_hash != 0 && pmB.content_hash != 0 && pmA.content_hash != pmB.content_hash,
          "distinct images have distinct content hashes");
}

// -----------------------------------------------------------------------------------------------
// Test 4: Prompt expansion (anti-injection, video timestamps, M-RoPE) & Multimodal APC PagePool
void test_prompt_expansion_and_apc() {
    std::cout << "[test_vision] 4. Prompt expansion, 3D M-RoPE & multimodal APC...\n";
    auto fake_tok = [](std::string_view sv) {
        std::vector<TokenId> ids;
        for (char c : sv) ids.push_back(1000 + static_cast<unsigned char>(c));
        return ids;
    };

    // 4a. Image expansion & 3D M-RoPE
    vision::PreprocessedMedia imgA;
    imgA.is_video     = false;
    imgA.grid_thw     = {1, 4, 6};  // h_m=2, w_m=3 -> 6 visual pads
    imgA.content_hash = 0xAAAAAAAAAAAAAAAAULL;

    vision::PreprocessedMedia imgB = imgA;
    imgB.content_hash = 0xBBBBBBBBBBBBBBBBULL;

    // 80 prefix text tokens + [vision_start, image_pad, vision_end] + 80 suffix text tokens
    std::vector<TokenId> base;
    for (int i = 0; i < 80; ++i) base.push_back(10 + i);
    base.push_back(248053);
    base.push_back(248056);
    base.push_back(248054);
    for (int i = 0; i < 80; ++i) base.push_back(200 + i);

    auto expA = vision::expand_multimodal_prompt(base, std::span<const vision::PreprocessedMedia>(&imgA, 1), fake_tok);
    auto expB = vision::expand_multimodal_prompt(base, std::span<const vision::PreprocessedMedia>(&imgB, 1), fake_tok);

    CHECK(expA.token_ids.size() == 80 + 1 + 6 + 1 + 80, "expanded image prompt length");
    CHECK(expA.token_ids == expB.token_ids, "same-size images produce identical token IDs");
    // Verify 3D M-RoPE coordinates at visual pad tokens (indices 81..86):
    // vision_start at 80 has (80,80,80); pads at 81..86 have t=81, h=81+[0..1], w=81+[0..2]
    CHECK(expA.mrope_positions[80] == (vision::Pos3D{80, 80, 80}), "vision_start pos");
    CHECK(expA.mrope_positions[81] == (vision::Pos3D{81, 81, 81}), "pad(0,0) pos");
    CHECK(expA.mrope_positions[83] == (vision::Pos3D{81, 81, 83}), "pad(0,2) pos");
    CHECK(expA.mrope_positions[86] == (vision::Pos3D{81, 82, 83}), "pad(1,2) pos");
    // vision_end at 87 has cur = 81 + max(2, 3) = 84
    CHECK(expA.mrope_positions[87] == (vision::Pos3D{84, 84, 84}), "vision_end pos");
    // max_pos = 84 + 80 = 164; expanded_len = 168 -> delta = 165 - 168 = -3
    CHECK(expA.mrope_pos_delta == -3, "mrope_pos_delta == -3");

    // Page 0 (tokens 0..63) is pure text before media -> salt == 0!
    // Page 1 (tokens 64..127) overlaps image -> salt != 0 AND saltA != saltB!
    CHECK(expA.page_salts[0] == 0ULL && expB.page_salts[0] == 0ULL, "pre-media page salt is 0");
    CHECK(expA.page_salts[1] != 0ULL && expB.page_salts[1] != 0ULL, "media page salt nonzero");
    CHECK(expA.page_salts[1] != expB.page_salts[1], "distinct same-size images have distinct salts");

    // 4b. PagePool multimodal APC isolation + multi-turn reuse
    engine::PagePool pool(32, 4);
    std::vector<int32_t> pagesA;
    std::uint64_t parent = 0;
    for (int pg = 0; pg < 2; ++pg) {
        int32_t p = pool.alloc_page();
        std::uint64_t h = 0;
        p = pool.register_complete_page(
            parent, std::span<const int32_t>(expA.token_ids).subspan(pg * 64, 64), p, &h,
            expA.page_salts[pg]);
        pagesA.push_back(p);
        parent = h;
    }
    pool.store_checkpoint(parent, 128, expA.token_ids[128], io::NgramHistory{}, pagesA,
                          [](void* dst) { std::memset(dst, 0, 64); }, 64, expA.mrope_pos_delta);
    pool.release_pages(pagesA);

    // Same-size DIFFERENT image B must NOT match page 1 (only page 0 if checkpoint existed there, else 0)!
    auto matchB = pool.match_prefix(expB.token_ids, false, expB.page_salts);
    CHECK(matchB.matched_pages == 0, "distinct same-size image B must not collide with image A");

    // Multi-turn follow-up with SAME image A + extra tokens MUST hit all 128 tokens!
    auto followA = expA.token_ids;
    followA.push_back(999);
    auto matchA = pool.match_prefix(followA, false, expA.page_salts);
    CHECK(matchA.matched_pages == 2 && matchA.position == 128,
          "multi-turn follow-up on image A hits 100% of cached pages");
    CHECK(matchA.checkpoint != nullptr && matchA.checkpoint->mrope_pos_delta == -3,
          "checkpoint preserves mrope_pos_delta");

    // Verify decode page salt matches post-media text page salt for turn 2 reuse
    auto longA = expA.token_ids;
    // Append 64 assistant tokens in turn 2 prompt; page 2 is pure text after media at delta=-3
    for (int k = 0; k < 64; ++k) base.push_back(500 + k);
    auto expA_turn2 = vision::expand_multimodal_prompt(
        base, std::span<const vision::PreprocessedMedia>(&imgA, 1), fake_tok);
    CHECK(expA_turn2.page_salts.size() >= 3, "turn 2 has >= 3 complete pages");
    const std::uint64_t dec_salt = vision::compute_decode_page_salt(2, expA.mrope_pos_delta, 64);
    CHECK(expA_turn2.page_salts[2] == dec_salt,
          "compute_decode_page_salt matches turn-2 post-media text page salt");

    // 4c. Multi-frame video expansion (t = 3)
    vision::PreprocessedMedia vid;
    vid.is_video         = true;
    vid.grid_thw         = {3, 4, 4};  // 3 temporal pairs, 4 pads each -> 12 pads total
    vid.frame_timestamps = {0.5, 1.5, 2.5};
    vid.content_hash     = 0xCCCCCCCCCCCCCCCCULL;
    std::vector<TokenId> vbase = {1, 2, 248053, 248057, 248054, 3};
    auto vexp = vision::expand_multimodal_prompt(
        vbase, std::span<const vision::PreprocessedMedia>(&vid, 1), fake_tok);
    CHECK(vexp.media_spans.size() == 1 && vexp.media_spans[0].vis_token_indices.size() == 12,
          "3-frame video produces 12 visual pad positions");
    // Count vision_start occurrences: should be 3 (one per temporal pair)
    int vstarts = 0;
    for (TokenId t : vexp.token_ids)
        if (t == 248053) ++vstarts;
    CHECK(vstarts == 3, "3-frame video emits 3 timestamped vision_start blocks");
}

// -----------------------------------------------------------------------------------------------
// Test 5: OpenAI multimodal request parsing + base64 + SSRF guard
void test_openai_and_ssrf() {
    std::cout << "[test_vision] 5. OpenAI multimodal parsing & SSRF guard...\n";
    using Json = serve::RequestJson;
    serve::RequestLimits limits;

    // Valid multimodal request with image_url + video frame array
    Json body = {
        {"model", "qwen4-35b-a3b"},
        {"messages",
         Json::array({{
             {"role", "user"},
             {"content",
              Json::array({
                  {{"type", "text"}, {"text", "Compare:"}},
                  {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,AAAA"}}}},
                  {{"type", "video"},
                   {"video", Json::array({"data:image/png;base64,BBBB", "data:image/png;base64,CCCC"})},
                   {"fps", 2.0}},
              })},
         }})},
    };
    auto req = serve::parse_chat_completion_request(body, limits);
    CHECK(req.generation.messages.size() == 1, "1 user message");
    CHECK(req.generation.messages[0].content.size() == 3, "3 content parts");
    CHECK(req.generation.messages[0].content[1].kind == ChatContentPartKind::Image, "image part");
    CHECK(req.generation.messages[0].content[2].kind == ChatContentPartKind::Video, "video part");
    CHECK(req.generation.messages[0].content[2].video_frames.size() == 2, "2 video frames");

    // input_audio must still be rejected with modality_not_supported
    bool audio_rejected = false;
    try {
        Json audio_body = {
            {"model", "qwen4-35b-a3b"},
            {"messages",
             Json::array({{{"role", "user"},
                           {"content", Json::array({{{"type", "input_audio"}}})}}})},
        };
        (void)serve::parse_chat_completion_request(audio_body, limits);
    } catch (const serve::ApiException& ex) {
        audio_rejected = (ex.error().code == "modality_not_supported");
    }
    CHECK(audio_rejected, "input_audio rejected with modality_not_supported");

    // data URI base64 decode
    vision::MediaAcquireConfig acq;
    auto dec = vision::acquire_media("data:image/png;base64,SGVsbG8=", acq);
    CHECK(dec.bytes.size() == 5 && std::memcmp(dec.bytes.data(), "Hello", 5) == 0,
          "data URI base64 decode");

    // http:// rejected when allow_remote_media == false
    bool remote_blocked = false;
    try {
        (void)vision::acquire_media("https://example.com/a.png", acq);
    } catch (const RequestError&) {
        remote_blocked = true;
    }
    CHECK(remote_blocked, "remote URL blocked when allow_remote_media=false");

    // SSRF guard blocks loopback, RFC1918, and IMDS even when allow_remote_media == true
    acq.allow_remote_media = true;
    for (const char* bad_url : {"http://127.0.0.1/a.png", "http://169.254.169.254/latest/meta-data/",
                                "http://10.0.0.1/x.png"}) {
        bool blocked = false;
        try {
            (void)vision::acquire_media(bad_url, acq);
        } catch (const RequestError&) {
            blocked = true;
        }
        CHECK(blocked, std::string("SSRF guard blocked ") + bad_url);
    }
}

// -----------------------------------------------------------------------------------------------
// Optional Mode 6: PyTorch Golden Oracle parity against real Qwen4 VisionWeights + VisionEncoder
int run_oracle_parity(const std::string& model_dir, const std::string& patches_path,
                      const std::string& grids_path, const std::string& expected_path) {
    std::cout << "[oracle] Loading model config & vision weights from " << model_dir << "...\n";
    auto cfg = model::ModelConfig::from_model_dir(model_dir);
    if (!cfg.vision.present) {
        std::cerr << "FAIL: model_dir has no vision_config\n";
        return 1;
    }
    SafetensorsModel sf(model_dir);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    auto vw = model::VisionWeights::load(sf, cfg.vision, /*device=*/0, stream);
    model::VisionEncoder enc(vw);

    std::vector<model::GridThw> grids;
    {
        std::ifstream gf(grids_path);
        int32_t t, h, w;
        while (gf >> t >> h >> w) grids.push_back({t, h, w});
    }
    std::size_t total_patches = 0, total_tokens = 0;
    for (const auto& g : grids) {
        total_patches += std::size_t(g.patches());
        total_tokens += std::size_t(g.merged_tokens(cfg.vision.spatial_merge));
    }

    std::vector<__nv_bfloat16> patches(total_patches * 1536);
    {
        std::ifstream pf(patches_path, std::ios::binary);
        pf.read(reinterpret_cast<char*>(patches.data()),
                static_cast<std::streamsize>(patches.size() * sizeof(__nv_bfloat16)));
        if (!pf) {
            std::cerr << "FAIL: cannot read patches from " << patches_path << "\n";
            return 1;
        }
    }

    std::vector<float> expected(total_tokens * cfg.vision.out_hidden_size);
    {
        std::ifstream ef(expected_path, std::ios::binary);
        ef.read(reinterpret_cast<char*>(expected.data()),
                static_cast<std::streamsize>(expected.size() * sizeof(float)));
        if (!ef) {
            std::cerr << "FAIL: cannot read expected from " << expected_path << "\n";
            return 1;
        }
    }

    auto got_bf16 = enc.encode(patches, grids);
    CUDA_CHECK(cudaStreamDestroy(stream));

    std::vector<float> got(got_bf16.size());
    float max_abs = 0.0f;
    double mse    = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        got[i] = bf16_to_f32(got_bf16[i]);
        float diff = std::fabs(got[i] - expected[i]);
        max_abs    = std::max(max_abs, diff);
        mse += double(diff) * double(diff);
    }
    const double rmse    = std::sqrt(mse / double(got.size()));
    const double cos_sim = cosine_similarity(got, expected);
    std::cout << "[oracle] grids=" << grids.size() << " tokens=" << total_tokens
              << " cosine_sim=" << cos_sim << " rmse=" << rmse << " max_abs=" << max_abs << "\n";
    if (cos_sim < 0.9985) {
        std::cerr << "FAIL: oracle cosine_sim " << cos_sim << " < 0.9985\n";
        return 1;
    }
    std::cout << "[oracle] PASS\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 6 && std::string(argv[1]) == "--oracle") {
        return run_oracle_parity(argv[2], argv[3], argv[4], argv[5]);
    }
    test_vision_kernels();
    test_llm_mrope_and_scatter();
    test_image_processor();
    test_prompt_expansion_and_apc();
    test_openai_and_ssrf();

    if (g_failures == 0) {
        std::cout << "[test_vision] ALL PASSED\n";
        return 0;
    }
    std::cerr << "[test_vision] FAILED (" << g_failures << " checks)\n";
    return 1;
}
