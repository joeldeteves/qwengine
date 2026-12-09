// GPU + host kernel tests for PLE hashing/dequant/mix and GR norm_down (Qwen4-35B-A3B dims).
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "io/ple_store.h"
#include <filesystem>
#include <fstream>
#include <unistd.h>
#include "kernels/gr/gr.h"
#include "kernels/linear/linear.h"
#include "kernels/ple/ple.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_ngram_hashing() {
    io::PleParams p{};
    p.multipliers[0] = 1000003LL;
    p.multipliers[1] = 2000003LL;
    p.multipliers[2] = 3000017LL;
    p.eos            = 248046;
    int64_t off      = 0;
    for (int h = 0; h < io::kNgramHeads; ++h) {
        p.head_sizes[h]   = 10007 + h * 13;
        p.head_offsets[h] = off;
        off += p.head_sizes[h];
    }
    p.total_rows = uint64_t(off);

    const int32_t toks[4] = {10, 20, p.eos, 30};
    uint64_t ids[4 * io::kNgramHeads] = {};
    auto hist = io::NgramHistory::start(p.eos);
    io::ngram_row_ids(p, toks, 4, hist, ids);

    // Token 3 follows eos: h1 = eos, so h2 must reset to eos (not 20).
    const int64_t m2 = (int64_t(30) * p.multipliers[0]) ^ (int64_t(p.eos) * p.multipliers[1]);
    const int64_t m3 = m2 ^ (int64_t(p.eos) * p.multipliers[2]);
    for (int h = 0; h < 8; ++h) {
        const uint64_t want = uint64_t(m2 % p.head_sizes[h] + p.head_offsets[h]);
        require(ids[3 * io::kNgramHeads + h] == want, "bigram hash mismatch after EOS");
    }
    for (int h = 8; h < 16; ++h) {
        const uint64_t want = uint64_t(m3 % p.head_sizes[h] + p.head_offsets[h]);
        require(ids[3 * io::kNgramHeads + h] == want, "trigram hash mismatch after EOS reset");
    }

    // Streaming one token at a time must match batched computation.
    uint64_t stream_ids[4 * io::kNgramHeads] = {};
    auto hcur = io::NgramHistory::start(p.eos);
    for (int t = 0; t < 4; ++t) {
        io::ngram_row_ids(p, &toks[t], 1, hcur, &stream_ids[t * io::kNgramHeads]);
        hcur = hcur.advanced(&toks[t], 1, p.eos);
    }
    for (int i = 0; i < 4 * io::kNgramHeads; ++i) {
        require(ids[i] == stream_ids[i], "streaming vs batched ngram_row_ids mismatch");
    }

    // Regression: multipliers whose 64-bit product overflows signed int64_t and sets bit 63
    // must wrap cleanly in uint64_t and use non-negative Euclidean modulo (matching PyTorch %).
    {
        io::PleParams pb = p;
        pb.multipliers[0] = 0x5851f42d4c957f2dLL;  // > 2^62; product with token > 2 sets bit 63
        pb.multipliers[1] = 0x2545f4914f6cdd1dLL;
        pb.multipliers[2] = 0x14057b7ef767814fLL;
        const int32_t big_toks[3] = {123456, 200001, 240000};
        uint64_t big_ids[3 * io::kNgramHeads] = {};
        auto hb = io::NgramHistory::start(pb.eos);
        io::ngram_row_ids(pb, big_toks, 3, hb, big_ids);
        for (int t = 0; t < 3; ++t) {
            for (int h = 0; h < io::kNgramHeads; ++h) {
                const uint64_t got = big_ids[t * io::kNgramHeads + h];
                const uint64_t lo = uint64_t(pb.head_offsets[h]);
                const uint64_t hi = lo + uint64_t(pb.head_sizes[h]);
                require(got >= lo && got < hi,
                        "ngram_row_ids out of head range on bit-63 overflow hash");
            }
        }
    }
    std::cout << "  ngram_row_ids ok\n";
}

void test_ple_dequant() {
    constexpr int T = 7;
    constexpr float kScale = 0.005126953125f;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> exp_dist(1, 13);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_int_distribution<int> sgn_dist(0, 1);

    std::vector<uint8_t> h_rows(std::size_t(T) * dims::kHidden);
    for (auto& b : h_rows) b = uint8_t((sgn_dist(rng) << 7) | (exp_dist(rng) << 3) | man_dist(rng));

    DeviceBuffer d_rows(h_rows.size());
    DeviceBuffer d_E(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_rows.p, h_rows.data(), h_rows.size(), cudaMemcpyHostToDevice));
    ple_dequant(static_cast<const uint8_t*>(d_rows.p), T, kScale,
                static_cast<__nv_bfloat16*>(d_E.p), nullptr);
    std::vector<__nv_bfloat16> h_E(std::size_t(T) * dims::kHidden);
    CUDA_CHECK(cudaMemcpy(h_E.data(), d_E.p, h_E.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    double max_err = 0.0;
    for (std::size_t i = 0; i < h_rows.size(); ++i) {
        __nv_fp8_e4m3 f8;
        f8.__x = h_rows[i];
        const float want = __bfloat162float(__float2bfloat16(float(f8) * kScale));
        const float got  = __bfloat162float(h_E[i]);
        max_err = std::max(max_err, std::fabs(double(got - want)));
    }
    std::cout << "  ple_dequant max_abs_err=" << max_err << "\n";
    require(max_err < 1e-6, "ple_dequant mismatch");
}

void test_gr_norm_down_equivalence() {
    // Compare fused gr_norm_down against unfused gr_norm + linear_fp8(256, 8192, SiluQuarter)
    // across token counts 1..16, with and without inject, and under repeated CUDA Graph replay.
    constexpr int kMaxT = kGrNormDownMaxTokens;
    std::mt19937 rng(99);
    std::normal_distribution<float> ndist(0.0f, 0.5f);

    std::vector<float> h_X(std::size_t(kMaxT) * dims::kStreamHidden);
    std::vector<float> h_norm(dims::kStreamHidden);
    std::vector<__nv_bfloat16> h_inj(std::size_t(dims::kStreams) * dims::kStreamHidden);
    std::vector<__nv_bfloat16> h_down_bf16(std::size_t(dims::kGrLowRank) * dims::kStreamHidden);
    for (auto& v : h_X) v = ndist(rng);
    for (auto& v : h_norm) v = 1.0f + 0.1f * ndist(rng);
    for (auto& v : h_inj) v = __float2bfloat16(0.05f * ndist(rng));
    for (auto& v : h_down_bf16) v = __float2bfloat16(0.03f * ndist(rng));

    DeviceBuffer d_X(h_X.size() * sizeof(float));
    DeviceBuffer d_norm(h_norm.size() * sizeof(float));
    DeviceBuffer d_inj(h_inj.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_down_bf16(h_down_bf16.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_down_codes(std::size_t(dims::kGrLowRank) * dims::kStreamHidden);
    DeviceBuffer d_down_scales(std::size_t(dims::kGrLowRank) * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_X.p, h_X.data(), d_X.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm.p, h_norm.data(), d_norm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), d_inj.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_bf16.p, h_down_bf16.data(), d_down_bf16.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_down_bf16.p), dims::kGrLowRank,
                             dims::kStreamHidden, static_cast<uint8_t*>(d_down_codes.p),
                             static_cast<__nv_bfloat16*>(d_down_scales.p), nullptr);

    DeviceBuffer d_Xn1(std::size_t(kMaxT) * dims::kStreamHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_Xn2(std::size_t(kMaxT) * dims::kStreamHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_inj1(std::size_t(kMaxT) * dims::kStreams * sizeof(float));
    DeviceBuffer d_inj2(std::size_t(kMaxT) * dims::kStreams * sizeof(float));
    DeviceBuffer d_r1(std::size_t(kMaxT) * dims::kGrLowRankPadded * sizeof(__nv_bfloat16));
    DeviceBuffer d_r2(std::size_t(kMaxT) * dims::kGrLowRankPadded * sizeof(__nv_bfloat16));
    const std::size_t ws_bytes =
        linear_fp8_workspace_bytes(dims::kGrLowRank, dims::kStreamHidden, kMaxT);
    DeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));
    Fp8RowWeight w{static_cast<const uint8_t*>(d_down_codes.p),
                   static_cast<const __nv_bfloat16*>(d_down_scales.p), dims::kGrLowRank,
                   dims::kStreamHidden};

    for (bool with_inj : {true, false}) {
        for (int T : {1, 2, 4, 5, 8, 12, 16}) {
            d_r1.fill(0);
            d_r2.fill(0);
            d_Xn1.fill(0);
            d_Xn2.fill(0);
            d_inj1.fill(0);
            d_inj2.fill(0);

            const __nv_bfloat16* inj_w = with_inj ? static_cast<const __nv_bfloat16*>(d_inj.p) : nullptr;
            float* inj_o1 = with_inj ? static_cast<float*>(d_inj1.p) : nullptr;
            float* inj_o2 = with_inj ? static_cast<float*>(d_inj2.p) : nullptr;

            gr_norm(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_norm.p),
                    inj_w, static_cast<__nv_bfloat16*>(d_Xn1.p), inj_o1, nullptr);
            linear_fp8(static_cast<const __nv_bfloat16*>(d_Xn1.p), T, w,
                       linear_silu_quarter(static_cast<__nv_bfloat16*>(d_r1.p)), d_ws.p, d_ws.bytes,
                       nullptr);

            gr_norm_down(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_norm.p),
                         inj_w, static_cast<const uint8_t*>(d_down_codes.p),
                         static_cast<const __nv_bfloat16*>(d_down_scales.p),
                         static_cast<__nv_bfloat16*>(d_Xn2.p), inj_o2,
                         static_cast<__nv_bfloat16*>(d_r2.p), nullptr);

            const std::size_t r_elems  = std::size_t(T) * dims::kGrLowRankPadded;
            const std::size_t xn_elems = std::size_t(T) * dims::kStreamHidden;
            std::vector<__nv_bfloat16> h_r1(r_elems), h_r2(r_elems);
            std::vector<__nv_bfloat16> h_xn1(xn_elems), h_xn2(xn_elems);
            std::vector<float> h_i1(std::size_t(T) * 4), h_i2(std::size_t(T) * 4);
            CUDA_CHECK(cudaMemcpy(h_r1.data(), d_r1.p, r_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_r2.data(), d_r2.p, r_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_xn1.data(), d_Xn1.p, xn_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_xn2.data(), d_Xn2.p, xn_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            if (with_inj) {
                CUDA_CHECK(cudaMemcpy(h_i1.data(), d_inj1.p, h_i1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_i2.data(), d_inj2.p, h_i2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            std::size_t xn_mismatch = 0;
            for (std::size_t i = 0; i < xn_elems; ++i) {
                if (__bfloat16_as_ushort(h_xn1[i]) != __bfloat16_as_ushort(h_xn2[i])) ++xn_mismatch;
            }
            double r_err = 0.0, r_ref = 0.0;
            for (std::size_t i = 0; i < r_elems; ++i) {
                const double a = __bfloat162float(h_r1[i]);
                const double b = __bfloat162float(h_r2[i]);
                r_err += (a - b) * (a - b);
                r_ref += a * a;
            }
            double i_err = 0.0;
            if (with_inj) {
                for (std::size_t i = 0; i < h_i1.size(); ++i)
                    i_err = std::max(i_err, std::fabs(double(h_i1[i] - h_i2[i])));
            }
            const double rel = std::sqrt(r_err / r_ref);
            if (T == 4 && with_inj) {
                std::cout << "  gr_norm_down vs unfused (T=4) rel_rmse=" << rel
                          << " inj_max_err=" << i_err << " xn_mismatch=" << xn_mismatch << "\n";
            }
            require(xn_mismatch == 0, "gr_norm_down Xn mismatch");
            require(rel < 1e-2 && i_err < 1e-4, "gr_norm_down equivalence failed");
        }
    }

    // Repeated CUDA Graph replay check (verifies Split-K counter reset & L1/L2 coherence).
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    constexpr int kGraphT = 8;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int rep = 0; rep < 4; ++rep) {
        gr_norm_down(static_cast<const float*>(d_X.p), kGraphT, static_cast<const float*>(d_norm.p),
                     static_cast<const __nv_bfloat16*>(d_inj.p),
                     static_cast<const uint8_t*>(d_down_codes.p),
                     static_cast<const __nv_bfloat16*>(d_down_scales.p),
                     static_cast<__nv_bfloat16*>(d_Xn2.p), static_cast<float*>(d_inj2.p),
                     static_cast<__nv_bfloat16*>(d_r2.p), stream);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));

    // Compare graph output against unfused reference for kGraphT.
    gr_norm(static_cast<const float*>(d_X.p), kGraphT, static_cast<const float*>(d_norm.p),
            static_cast<const __nv_bfloat16*>(d_inj.p), static_cast<__nv_bfloat16*>(d_Xn1.p),
            static_cast<float*>(d_inj1.p), nullptr);
    linear_fp8(static_cast<const __nv_bfloat16*>(d_Xn1.p), kGraphT, w,
               linear_silu_quarter(static_cast<__nv_bfloat16*>(d_r1.p)), d_ws.p, d_ws.bytes,
               nullptr);
    std::vector<__nv_bfloat16> g_r1(std::size_t(kGraphT) * dims::kGrLowRankPadded);
    std::vector<__nv_bfloat16> g_r2(g_r1.size());
    CUDA_CHECK(cudaMemcpy(g_r1.data(), d_r1.p, g_r1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_r2.data(), d_r2.p, g_r2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    double g_err = 0.0, g_ref = 0.0;
    for (std::size_t i = 0; i < g_r1.size(); ++i) {
        const double a = __bfloat162float(g_r1[i]);
        const double b = __bfloat162float(g_r2[i]);
        g_err += (a - b) * (a - b);
        g_ref += a * a;
    }
    require(std::sqrt(g_err / g_ref) < 1e-2, "gr_norm_down CUDA Graph replay mismatch");
    std::cout << "  gr_norm_down all T in {1,2,4,5,8,12,16} (inject/no-inject) + graph replay OK\n";

    // BF16 counterpart: compare fused gr_norm_down_bf16 against unfused gr_norm + linear_bf16.
    Bf16Weight w_bf16{static_cast<const __nv_bfloat16*>(d_down_bf16.p), dims::kGrLowRank,
                      dims::kStreamHidden};
    for (bool with_inj : {true, false}) {
        for (int T : {1, 2, 4, 5, 8, 12, 16}) {
            d_r1.fill(0);
            d_r2.fill(0);
            d_Xn1.fill(0);
            d_Xn2.fill(0);
            d_inj1.fill(0);
            d_inj2.fill(0);

            const __nv_bfloat16* inj_w =
                with_inj ? static_cast<const __nv_bfloat16*>(d_inj.p) : nullptr;
            float* inj_o1 = with_inj ? static_cast<float*>(d_inj1.p) : nullptr;
            float* inj_o2 = with_inj ? static_cast<float*>(d_inj2.p) : nullptr;

            gr_norm(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_norm.p),
                    inj_w, static_cast<__nv_bfloat16*>(d_Xn1.p), inj_o1, nullptr);
            linear_bf16(static_cast<const __nv_bfloat16*>(d_Xn1.p), T, w_bf16,
                        linear_silu_quarter(static_cast<__nv_bfloat16*>(d_r1.p)), nullptr, nullptr,
                        0, nullptr);

            gr_norm_down_bf16(static_cast<const float*>(d_X.p), T,
                              static_cast<const float*>(d_norm.p), inj_w,
                              static_cast<const __nv_bfloat16*>(d_down_bf16.p),
                              static_cast<__nv_bfloat16*>(d_Xn2.p), inj_o2,
                              static_cast<__nv_bfloat16*>(d_r2.p), nullptr);

            const std::size_t r_elems  = std::size_t(T) * dims::kGrLowRankPadded;
            const std::size_t xn_elems = std::size_t(T) * dims::kStreamHidden;
            std::vector<__nv_bfloat16> h_r1(r_elems), h_r2(r_elems);
            std::vector<__nv_bfloat16> h_xn1(xn_elems), h_xn2(xn_elems);
            std::vector<float> h_i1(std::size_t(T) * 4), h_i2(std::size_t(T) * 4);
            CUDA_CHECK(cudaMemcpy(h_r1.data(), d_r1.p, r_elems * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_r2.data(), d_r2.p, r_elems * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_xn1.data(), d_Xn1.p, xn_elems * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_xn2.data(), d_Xn2.p, xn_elems * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToHost));
            if (with_inj) {
                CUDA_CHECK(cudaMemcpy(h_i1.data(), d_inj1.p, h_i1.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_i2.data(), d_inj2.p, h_i2.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost));
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            std::size_t xn_mismatch = 0;
            for (std::size_t i = 0; i < xn_elems; ++i) {
                if (__bfloat16_as_ushort(h_xn1[i]) != __bfloat16_as_ushort(h_xn2[i])) ++xn_mismatch;
            }
            double r_err = 0.0, r_ref = 0.0;
            for (std::size_t i = 0; i < r_elems; ++i) {
                const double a = __bfloat162float(h_r1[i]);
                const double b = __bfloat162float(h_r2[i]);
                r_err += (a - b) * (a - b);
                r_ref += a * a;
            }
            double i_err = 0.0;
            if (with_inj) {
                for (std::size_t i = 0; i < h_i1.size(); ++i)
                    i_err = std::max(i_err, std::fabs(double(h_i1[i] - h_i2[i])));
            }
            const double rel = std::sqrt(r_err / r_ref);
            if (T == 4 && with_inj) {
                std::cout << "  gr_norm_down_bf16 vs unfused (T=4) rel_rmse=" << rel
                          << " inj_max_err=" << i_err << " xn_mismatch=" << xn_mismatch << "\n";
            }
            require(xn_mismatch == 0, "gr_norm_down_bf16 Xn mismatch");
            require(rel < 1e-2 && i_err < 1e-4, "gr_norm_down_bf16 equivalence failed");
        }
    }

    // CUDA Graph replay check for gr_norm_down_bf16.
    cudaStream_t bstream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&bstream));
    cudaGraph_t bgraph = nullptr;
    cudaGraphExec_t bexec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
    for (int rep = 0; rep < 4; ++rep) {
        gr_norm_down_bf16(static_cast<const float*>(d_X.p), kGraphT,
                          static_cast<const float*>(d_norm.p),
                          static_cast<const __nv_bfloat16*>(d_inj.p),
                          static_cast<const __nv_bfloat16*>(d_down_bf16.p),
                          static_cast<__nv_bfloat16*>(d_Xn2.p), static_cast<float*>(d_inj2.p),
                          static_cast<__nv_bfloat16*>(d_r2.p), bstream);
    }
    CUDA_CHECK(cudaStreamEndCapture(bstream, &bgraph));
    CUDA_CHECK(cudaGraphInstantiate(&bexec, bgraph, nullptr, nullptr, 0));
    for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaGraphLaunch(bexec, bstream));
    CUDA_CHECK(cudaStreamSynchronize(bstream));
    CUDA_CHECK(cudaGraphExecDestroy(bexec));
    CUDA_CHECK(cudaGraphDestroy(bgraph));
    CUDA_CHECK(cudaStreamDestroy(bstream));

    gr_norm(static_cast<const float*>(d_X.p), kGraphT, static_cast<const float*>(d_norm.p),
            static_cast<const __nv_bfloat16*>(d_inj.p), static_cast<__nv_bfloat16*>(d_Xn1.p),
            static_cast<float*>(d_inj1.p), nullptr);
    linear_bf16(static_cast<const __nv_bfloat16*>(d_Xn1.p), kGraphT, w_bf16,
                linear_silu_quarter(static_cast<__nv_bfloat16*>(d_r1.p)), nullptr, nullptr, 0,
                nullptr);
    CUDA_CHECK(cudaMemcpy(g_r1.data(), d_r1.p, g_r1.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_r2.data(), d_r2.p, g_r2.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    double bg_err = 0.0, bg_ref = 0.0;
    for (std::size_t i = 0; i < g_r1.size(); ++i) {
        const double a = __bfloat162float(g_r1[i]);
        const double b = __bfloat162float(g_r2[i]);
        bg_err += (a - b) * (a - b);
        bg_ref += a * a;
    }
    require(std::sqrt(bg_err / bg_ref) < 1e-2, "gr_norm_down_bf16 CUDA Graph replay mismatch");
    std::cout
        << "  gr_norm_down_bf16 all T in {1,2,4,5,8,12,16} (inject/no-inject) + graph replay OK\n";
}

void test_fp8_reg_mma_epilogues() {
    // Verify linear_fp8 across all Ampere reg_mma epilogues (StoreBf16, StoreF32, SwiGlu,
    // SharedScale, GrMix) and token counts T in {4, 5, 8, 9, 16} against per-token T=1 reference.
    std::mt19937 rng(2026);
    std::normal_distribution<float> ndist(0.0f, 0.35f);
    constexpr int kTestTs[] = {4, 5, 8, 9, 16};
    constexpr int kMaxT = 16;

    auto make_fp8_weight = [&](int N, int K, DeviceBuffer& d_codes, DeviceBuffer& d_scales) {
        std::vector<__nv_bfloat16> h_w(std::size_t(N) * K);
        for (auto& v : h_w) v = __float2bfloat16(ndist(rng));
        DeviceBuffer d_bf16(h_w.size() * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(d_bf16.p, h_w.data(), d_bf16.bytes, cudaMemcpyHostToDevice));
        d_codes  = DeviceBuffer(std::size_t(N) * K);
        d_scales = DeviceBuffer(std::size_t(N) * sizeof(__nv_bfloat16));
        quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_bf16.p), N, K,
                                  static_cast<uint8_t*>(d_codes.p),
                                  static_cast<__nv_bfloat16*>(d_scales.p), nullptr);
        return Fp8RowWeight{static_cast<const uint8_t*>(d_codes.p),
                         static_cast<const __nv_bfloat16*>(d_scales.p), N, K};
    };

    DeviceBuffer d_ws(1024 * 1024);

    // 1) StoreBf16 [2048, 2048] and StoreF32 [2048, 2048]
    {
        constexpr int N = 2048, K = 2048;
        DeviceBuffer d_codes, d_scales;
        Fp8RowWeight w = make_fp8_weight(N, K, d_codes, d_scales);
        std::vector<__nv_bfloat16> h_x(std::size_t(kMaxT) * K);
        for (auto& v : h_x) v = __float2bfloat16(ndist(rng));
        DeviceBuffer d_x(h_x.size() * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));

        DeviceBuffer d_ref_bf16(std::size_t(kMaxT) * N * sizeof(__nv_bfloat16));
        DeviceBuffer d_out_bf16(std::size_t(kMaxT) * N * sizeof(__nv_bfloat16));
        DeviceBuffer d_ref_f32(std::size_t(kMaxT) * N * sizeof(float));
        DeviceBuffer d_out_f32(std::size_t(kMaxT) * N * sizeof(float));

        for (int t = 0; t < kMaxT; ++t) {
            const auto* xt = static_cast<const __nv_bfloat16*>(d_x.p) + std::size_t(t) * K;
            linear_fp8(xt, 1, w,
                       linear_store_bf16(static_cast<__nv_bfloat16*>(d_ref_bf16.p) + std::size_t(t) * N),
                       d_ws.p, d_ws.bytes, nullptr);
            linear_fp8(xt, 1, w,
                       linear_store_f32(static_cast<float*>(d_ref_f32.p) + std::size_t(t) * N),
                       d_ws.p, d_ws.bytes, nullptr);
        }

        std::vector<__nv_bfloat16> h_ref_b(std::size_t(kMaxT) * N), h_got_b(std::size_t(kMaxT) * N);
        std::vector<float> h_ref_f(std::size_t(kMaxT) * N), h_got_f(std::size_t(kMaxT) * N);
        CUDA_CHECK(cudaMemcpy(h_ref_b.data(), d_ref_bf16.p, d_ref_bf16.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ref_f.data(), d_ref_f32.p, d_ref_f32.bytes, cudaMemcpyDeviceToHost));

        for (int T : kTestTs) {
            linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
                       linear_store_bf16(static_cast<__nv_bfloat16*>(d_out_bf16.p)), d_ws.p,
                       d_ws.bytes, nullptr);
            linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
                       linear_store_f32(static_cast<float*>(d_out_f32.p)), d_ws.p, d_ws.bytes,
                       nullptr);
            CUDA_CHECK(cudaMemcpy(h_got_b.data(), d_out_bf16.p, std::size_t(T) * N * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_got_f.data(), d_out_f32.p, std::size_t(T) * N * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());
            double err_b = 0.0, ref_b = 0.0, max_f = 0.0;
            for (std::size_t i = 0; i < std::size_t(T) * N; ++i) {
                const double a = __bfloat162float(h_ref_b[i]), b = __bfloat162float(h_got_b[i]);
                err_b += (a - b) * (a - b);
                ref_b += a * a;
                max_f = std::max(max_f, std::fabs(double(h_ref_f[i] - h_got_f[i])));
            }
            require(std::sqrt(err_b / ref_b) < 1e-3, "linear_fp8 StoreBf16 reg_mma mismatch");
            require(max_f < 1e-3, "linear_fp8 StoreF32 reg_mma mismatch");
        }
    }

    // 2) SwiGlu [512, 2048]
    {
        constexpr int N = 512, K = 2048, Half = N / 2;
        DeviceBuffer d_codes, d_scales;
        Fp8RowWeight w = make_fp8_weight(N, K, d_codes, d_scales);
        std::vector<__nv_bfloat16> h_x(std::size_t(kMaxT) * K);
        for (auto& v : h_x) v = __float2bfloat16(ndist(rng));
        DeviceBuffer d_x(h_x.size() * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
        DeviceBuffer d_ref(std::size_t(kMaxT) * Half * sizeof(__nv_bfloat16));
        DeviceBuffer d_out(std::size_t(kMaxT) * Half * sizeof(__nv_bfloat16));
        for (int t = 0; t < kMaxT; ++t) {
            linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p) + std::size_t(t) * K, 1, w,
                       linear_swiglu(static_cast<__nv_bfloat16*>(d_ref.p) + std::size_t(t) * Half),
                       d_ws.p, d_ws.bytes, nullptr);
        }
        std::vector<__nv_bfloat16> h_ref(std::size_t(kMaxT) * Half), h_got(std::size_t(kMaxT) * Half);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref.p, d_ref.bytes, cudaMemcpyDeviceToHost));
        for (int T : kTestTs) {
            linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
                       linear_swiglu(static_cast<__nv_bfloat16*>(d_out.p)), d_ws.p, d_ws.bytes,
                       nullptr);
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.p, std::size_t(T) * Half * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());
            double err = 0.0, ref = 0.0;
            for (std::size_t i = 0; i < std::size_t(T) * Half; ++i) {
                const double a = __bfloat162float(h_ref[i]), b = __bfloat162float(h_got[i]);
                err += (a - b) * (a - b);
                ref += a * a;
            }
            require(std::sqrt(err / ref) < 2e-3, "linear_fp8 SwiGlu reg_mma mismatch");
        }
    }

    // 3) SharedScale [2048, 256]
    {
        constexpr int N = 2048, K = 256;
        DeviceBuffer d_codes, d_scales;
        Fp8RowWeight w = make_fp8_weight(N, K, d_codes, d_scales);
        std::vector<__nv_bfloat16> h_x(std::size_t(kMaxT) * K);
        std::vector<float> h_gate(kMaxT);
        for (auto& v : h_x) v = __float2bfloat16(ndist(rng));
        for (auto& v : h_gate) v = ndist(rng);
        DeviceBuffer d_x(h_x.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_gate(h_gate.size() * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gate.p, h_gate.data(), d_gate.bytes, cudaMemcpyHostToDevice));
        DeviceBuffer d_ref(std::size_t(kMaxT) * N * sizeof(float));
        DeviceBuffer d_out(std::size_t(kMaxT) * N * sizeof(float));
        for (int t = 0; t < kMaxT; ++t) {
            linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p) + std::size_t(t) * K, 1, w,
                       linear_shared_scale(static_cast<float*>(d_ref.p) + std::size_t(t) * N,
                                           static_cast<const float*>(d_gate.p) + t, 1),
                       d_ws.p, d_ws.bytes, nullptr);
        }
        std::vector<float> h_ref(std::size_t(kMaxT) * N), h_got(std::size_t(kMaxT) * N);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref.p, d_ref.bytes, cudaMemcpyDeviceToHost));
        for (int T : kTestTs) {
            linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
                       linear_shared_scale(static_cast<float*>(d_out.p),
                                           static_cast<const float*>(d_gate.p), 1),
                       d_ws.p, d_ws.bytes, nullptr);
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.p, std::size_t(T) * N * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());
            double max_e = 0.0;
            for (std::size_t i = 0; i < std::size_t(T) * N; ++i)
                max_e = std::max(max_e, std::fabs(double(h_ref[i] - h_got[i])));
            require(max_e < 1e-4, "linear_fp8 SharedScale reg_mma mismatch");
        }
    }

    // 4) GrMix [8192, 256]
    {
        constexpr int N = 8192, K = 256, Dims = N / 4;
        DeviceBuffer d_codes, d_scales;
        Fp8RowWeight w = make_fp8_weight(N, K, d_codes, d_scales);
        std::vector<__nv_bfloat16> h_x(std::size_t(kMaxT) * K);
        std::vector<__nv_bfloat16> h_xn(std::size_t(kMaxT) * N);
        for (auto& v : h_x) v = __float2bfloat16(ndist(rng));
        for (auto& v : h_xn) v = __float2bfloat16(ndist(rng));
        DeviceBuffer d_x(h_x.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_xn(h_xn.size() * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_xn.p, h_xn.data(), d_xn.bytes, cudaMemcpyHostToDevice));
        DeviceBuffer d_ref(std::size_t(kMaxT) * Dims * sizeof(__nv_bfloat16));
        DeviceBuffer d_out(std::size_t(kMaxT) * Dims * sizeof(__nv_bfloat16));
        for (int t = 0; t < kMaxT; ++t) {
            linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p) + std::size_t(t) * K, 1, w,
                       linear_gr_mix(static_cast<__nv_bfloat16*>(d_ref.p) + std::size_t(t) * Dims,
                                     static_cast<const __nv_bfloat16*>(d_xn.p) + std::size_t(t) * N),
                       d_ws.p, d_ws.bytes, nullptr);
        }
        std::vector<__nv_bfloat16> h_ref(std::size_t(kMaxT) * Dims), h_got(std::size_t(kMaxT) * Dims);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref.p, d_ref.bytes, cudaMemcpyDeviceToHost));
        for (int T : kTestTs) {
            linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
                       linear_gr_mix(static_cast<__nv_bfloat16*>(d_out.p),
                                     static_cast<const __nv_bfloat16*>(d_xn.p)),
                       d_ws.p, d_ws.bytes, nullptr);
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.p, std::size_t(T) * Dims * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());
            double err = 0.0, ref = 0.0;
            for (std::size_t i = 0; i < std::size_t(T) * Dims; ++i) {
                const double a = __bfloat162float(h_ref[i]), b = __bfloat162float(h_got[i]);
                err += (a - b) * (a - b);
                ref += a * a;
            }
            require(std::sqrt(err / ref) < 1e-3, "linear_fp8 GrMix reg_mma mismatch");
        }
    }
    std::cout << "  linear_fp8 reg_mma all epilogues (StoreBf16/StoreF32/SwiGlu/SharedScale/GrMix) OK\n";
}

void test_bf16_reg_mma_epilogues() {
    // Verify linear_bf16 across Ampere reg_mma epilogues (StoreBf16, StoreF32, SwiGlu,
    // SharedScale, GrMix, odd-row router N=257, and TP=2 DFlash2 shapes) at T in {4, 5, 8, 9, 16}
    // against per-token T=1 GEMV reference.
    std::mt19937 rng(2027);
    std::normal_distribution<float> ndist(0.0f, 0.35f);
    constexpr int kTestTs[] = {4, 5, 8, 9, 16};
    constexpr int kMaxT = 16;

    auto make_bf16_weight = [&](int N, int K, DeviceBuffer& d_w) {
        std::vector<__nv_bfloat16> h_w(std::size_t(N) * K);
        for (auto& v : h_w) v = __float2bfloat16(ndist(rng));
        d_w = DeviceBuffer(h_w.size() * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(d_w.p, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice));
        return Bf16Weight{static_cast<const __nv_bfloat16*>(d_w.p), N, K};
    };

    DeviceBuffer d_ws(4 * 1024 * 1024);

    // 1) StoreBf16 [1280, 2048] + [2048, 1024] + StoreF32 odd-row router [257, 2048]
    {
        constexpr int N = 257, K = 2048;
        DeviceBuffer d_w;
        Bf16Weight w = make_bf16_weight(N, K, d_w);
        std::vector<__nv_bfloat16> h_x(std::size_t(kMaxT) * K);
        for (auto& v : h_x) v = __float2bfloat16(ndist(rng));
        DeviceBuffer d_x(h_x.size() * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));

        DeviceBuffer d_ref(std::size_t(kMaxT) * N * sizeof(float));
        DeviceBuffer d_out(std::size_t(kMaxT) * N * sizeof(float));
        for (int t = 0; t < kMaxT; ++t) {
            linear_bf16(static_cast<const __nv_bfloat16*>(d_x.p) + std::size_t(t) * K, 1, w,
                        linear_store_f32(static_cast<float*>(d_ref.p) + std::size_t(t) * N),
                        nullptr, d_ws.p, d_ws.bytes, nullptr);
        }
        std::vector<float> h_ref(std::size_t(kMaxT) * N), h_got(std::size_t(kMaxT) * N);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref.p, d_ref.bytes, cudaMemcpyDeviceToHost));
        for (int T : kTestTs) {
            linear_bf16(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
                        linear_store_f32(static_cast<float*>(d_out.p)), nullptr, d_ws.p, d_ws.bytes,
                        nullptr);
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.p, std::size_t(T) * N * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());
            double max_e = 0.0;
            for (std::size_t i = 0; i < std::size_t(T) * N; ++i)
                max_e = std::max(max_e, std::fabs(double(h_ref[i] - h_got[i])));
            require(max_e < 1e-3, "linear_bf16 StoreF32 odd-row router [257, 2048] mismatch");
        }
    }

    // 2) TP=2 DFlash2 StoreBf16 [1280, 2048], [2048, 1024], [2048, 3072]
    for (const auto [N, K] : std::vector<std::pair<int, int>>{{1280, 2048}, {2048, 1024}, {2048, 3072}}) {
        DeviceBuffer d_w;
        Bf16Weight w = make_bf16_weight(N, K, d_w);
        std::vector<__nv_bfloat16> h_x(std::size_t(kMaxT) * K);
        for (auto& v : h_x) v = __float2bfloat16(ndist(rng));
        DeviceBuffer d_x(h_x.size() * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
        DeviceBuffer d_ref(std::size_t(kMaxT) * N * sizeof(__nv_bfloat16));
        DeviceBuffer d_out(std::size_t(kMaxT) * N * sizeof(__nv_bfloat16));
        for (int t = 0; t < kMaxT; ++t) {
            linear_bf16(static_cast<const __nv_bfloat16*>(d_x.p) + std::size_t(t) * K, 1, w,
                        linear_store_bf16(static_cast<__nv_bfloat16*>(d_ref.p) + std::size_t(t) * N),
                        nullptr, d_ws.p, d_ws.bytes, nullptr);
        }
        std::vector<__nv_bfloat16> h_ref(std::size_t(kMaxT) * N), h_got(std::size_t(kMaxT) * N);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref.p, d_ref.bytes, cudaMemcpyDeviceToHost));
        for (int T : kTestTs) {
            linear_bf16(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
                        linear_store_bf16(static_cast<__nv_bfloat16*>(d_out.p)), nullptr, d_ws.p,
                        d_ws.bytes, nullptr);
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.p, std::size_t(T) * N * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());
            double err = 0.0, ref = 0.0;
            for (std::size_t i = 0; i < std::size_t(T) * N; ++i) {
                const double a = __bfloat162float(h_ref[i]), b = __bfloat162float(h_got[i]);
                err += (a - b) * (a - b);
                ref += a * a;
            }
            require(std::sqrt(err / ref) < 1e-3, "linear_bf16 StoreBf16 DFlash2 shape mismatch");
        }
    }

    // 3) TP=2 DFlash2 SwiGlu [6144, 2048]
    {
        constexpr int N = 6144, K = 2048, Half = N / 2;
        DeviceBuffer d_w;
        Bf16Weight w = make_bf16_weight(N, K, d_w);
        std::vector<__nv_bfloat16> h_x(std::size_t(kMaxT) * K);
        for (auto& v : h_x) v = __float2bfloat16(ndist(rng));
        DeviceBuffer d_x(h_x.size() * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
        DeviceBuffer d_ref(std::size_t(kMaxT) * Half * sizeof(__nv_bfloat16));
        DeviceBuffer d_out(std::size_t(kMaxT) * Half * sizeof(__nv_bfloat16));
        for (int t = 0; t < kMaxT; ++t) {
            linear_bf16(static_cast<const __nv_bfloat16*>(d_x.p) + std::size_t(t) * K, 1, w,
                        linear_swiglu(static_cast<__nv_bfloat16*>(d_ref.p) + std::size_t(t) * Half),
                        nullptr, d_ws.p, d_ws.bytes, nullptr);
        }
        std::vector<__nv_bfloat16> h_ref(std::size_t(kMaxT) * Half), h_got(std::size_t(kMaxT) * Half);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref.p, d_ref.bytes, cudaMemcpyDeviceToHost));
        for (int T : kTestTs) {
            linear_bf16(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
                        linear_swiglu(static_cast<__nv_bfloat16*>(d_out.p)), nullptr, d_ws.p,
                        d_ws.bytes, nullptr);
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.p, std::size_t(T) * Half * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());
            double err = 0.0, ref = 0.0;
            for (std::size_t i = 0; i < std::size_t(T) * Half; ++i) {
                const double a = __bfloat162float(h_ref[i]), b = __bfloat162float(h_got[i]);
                err += (a - b) * (a - b);
                ref += a * a;
            }
            require(std::sqrt(err / ref) < 2e-3, "linear_bf16 SwiGlu [6144, 2048] mismatch");
        }
    }

    // 4) SharedScale [2048, 256] and GrMix [8192, 256]
    {
        constexpr int N = 2048, K = 256;
        DeviceBuffer d_w;
        Bf16Weight w = make_bf16_weight(N, K, d_w);
        std::vector<__nv_bfloat16> h_x(std::size_t(kMaxT) * K);
        std::vector<float> h_gate(kMaxT);
        for (auto& v : h_x) v = __float2bfloat16(ndist(rng));
        for (auto& v : h_gate) v = ndist(rng);
        DeviceBuffer d_x(h_x.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_gate(h_gate.size() * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gate.p, h_gate.data(), d_gate.bytes, cudaMemcpyHostToDevice));
        DeviceBuffer d_ref(std::size_t(kMaxT) * N * sizeof(float));
        DeviceBuffer d_out(std::size_t(kMaxT) * N * sizeof(float));
        for (int t = 0; t < kMaxT; ++t) {
            linear_bf16(static_cast<const __nv_bfloat16*>(d_x.p) + std::size_t(t) * K, 1, w,
                        linear_shared_scale(static_cast<float*>(d_ref.p) + std::size_t(t) * N,
                                            static_cast<const float*>(d_gate.p) + t, 1),
                        nullptr, d_ws.p, d_ws.bytes, nullptr);
        }
        std::vector<float> h_ref(std::size_t(kMaxT) * N), h_got(std::size_t(kMaxT) * N);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref.p, d_ref.bytes, cudaMemcpyDeviceToHost));
        for (int T : kTestTs) {
            linear_bf16(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
                        linear_shared_scale(static_cast<float*>(d_out.p),
                                            static_cast<const float*>(d_gate.p), 1),
                        nullptr, d_ws.p, d_ws.bytes, nullptr);
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.p, std::size_t(T) * N * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());
            double max_e = 0.0;
            for (std::size_t i = 0; i < std::size_t(T) * N; ++i)
                max_e = std::max(max_e, std::fabs(double(h_ref[i] - h_got[i])));
            require(max_e < 1e-4, "linear_bf16 SharedScale reg_mma mismatch");
        }
    }
    {
        constexpr int N = 8192, K = 256, Dims = N / 4;
        DeviceBuffer d_w;
        Bf16Weight w = make_bf16_weight(N, K, d_w);
        std::vector<__nv_bfloat16> h_x(std::size_t(kMaxT) * K);
        std::vector<__nv_bfloat16> h_xn(std::size_t(kMaxT) * N);
        for (auto& v : h_x) v = __float2bfloat16(ndist(rng));
        for (auto& v : h_xn) v = __float2bfloat16(ndist(rng));
        DeviceBuffer d_x(h_x.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_xn(h_xn.size() * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_xn.p, h_xn.data(), d_xn.bytes, cudaMemcpyHostToDevice));
        DeviceBuffer d_ref(std::size_t(kMaxT) * Dims * sizeof(__nv_bfloat16));
        DeviceBuffer d_out(std::size_t(kMaxT) * Dims * sizeof(__nv_bfloat16));
        for (int t = 0; t < kMaxT; ++t) {
            linear_bf16(static_cast<const __nv_bfloat16*>(d_x.p) + std::size_t(t) * K, 1, w,
                        linear_gr_mix(static_cast<__nv_bfloat16*>(d_ref.p) + std::size_t(t) * Dims,
                                      static_cast<const __nv_bfloat16*>(d_xn.p) + std::size_t(t) * N),
                        nullptr, d_ws.p, d_ws.bytes, nullptr);
        }
        std::vector<__nv_bfloat16> h_ref(std::size_t(kMaxT) * Dims), h_got(std::size_t(kMaxT) * Dims);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref.p, d_ref.bytes, cudaMemcpyDeviceToHost));
        for (int T : kTestTs) {
            linear_bf16(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
                        linear_gr_mix(static_cast<__nv_bfloat16*>(d_out.p),
                                      static_cast<const __nv_bfloat16*>(d_xn.p)),
                        nullptr, d_ws.p, d_ws.bytes, nullptr);
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.p, std::size_t(T) * Dims * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());
            double err = 0.0, ref = 0.0;
            for (std::size_t i = 0; i < std::size_t(T) * Dims; ++i) {
                const double a = __bfloat162float(h_ref[i]), b = __bfloat162float(h_got[i]);
                err += (a - b) * (a - b);
                ref += a * a;
            }
            require(std::sqrt(err / ref) < 1e-3, "linear_bf16 GrMix reg_mma mismatch");
        }
    }
    std::cout << "  linear_bf16 reg_mma all epilogues (StoreBf16/StoreF32/SwiGlu/SharedScale/GrMix/odd-N) OK\n";
}

void write_synthetic_safetensors(const std::filesystem::path& path, const std::string& tensor_name,
                                 float value) {
    const std::string header = "{\"" + tensor_name +
                               "\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[0,4]}}";
    const std::uint64_t hlen = static_cast<std::uint64_t>(header.size());
    std::ofstream out(path, std::ios::binary);
    require(static_cast<bool>(out), "failed to open synthetic safetensors for write");
    out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    require(static_cast<bool>(out), "failed to write synthetic safetensors");
}

void test_safetensors_multishard_dir() {
    namespace fs = std::filesystem;
    const fs::path base =
        fs::temp_directory_path() / ("qwengine_test_st_" + std::to_string(::getpid()));
    fs::remove_all(base);
    fs::create_directories(base);

    // 1) Empty directory throws cleanly
    bool threw_empty = false;
    try {
        SafetensorsModel m(base);
        (void)m;
    } catch (const std::runtime_error&) {
        threw_empty = true;
    }
    require(threw_empty, "empty directory must throw");

    // 2) Multi-shard directory without index JSON loads and resolves all shards
    write_synthetic_safetensors(base / "shard-00014.safetensors",
                                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2",
                                0.125f);
    write_synthetic_safetensors(base / "shard-00015.safetensors",
                                "model.language_model.layers.39.mlp.experts.255.down_proj.weight_scale_2",
                                0.375f);
    {
        SafetensorsModel m(base);
        require(m.files().size() == 2, "expected 2 shards");
        require(m.size() == 2, "expected 2 tensors");
        float v0 = 0.0f, v1 = 0.0f;
        const auto r0 =
            m.at("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2");
        const auto r1 =
            m.at("model.language_model.layers.39.mlp.experts.255.down_proj.weight_scale_2");
        r0.file->read(*r0.tensor, &v0);
        r1.file->read(*r1.tensor, &v1);
        require(v0 == 0.125f && v1 == 0.375f, "multi-shard tensor values mismatch");
    }

    // 3) Duplicate tensor across shards throws cleanly
    write_synthetic_safetensors(base / "shard-00016.safetensors",
                                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2",
                                0.5f);
    bool threw_dup = false;
    try {
        SafetensorsModel m(base);
        (void)m;
    } catch (const std::runtime_error&) {
        threw_dup = true;
    }
    require(threw_dup, "duplicate tensor across shards must throw");

    fs::remove_all(base);
    std::cout << "  safetensors multi-shard directory scan + duplicate/empty checks OK\n";
}

}  // namespace

int main() {
    std::cout << "[test_ple_and_kernels]\n";
    test_ngram_hashing();
    test_ple_dequant();
    test_gr_norm_down_equivalence();
    test_fp8_reg_mma_epilogues();
    test_bf16_reg_mma_epilogues();
    test_safetensors_multishard_dir();
    std::cout << "PASS\n";
    return 0;
}
