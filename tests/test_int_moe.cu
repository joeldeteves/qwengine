// GPU kernel tests for compressed-tensors INT4/INT5 MoE (repack + decode/verify + prefill + TP2)
// covering all three Qwen4-35B-A3B-QAT-HAWQ configs: (INT4, g64), (INT4, g128), (INT5, g128)
// against independent FP64 CPU reference oracles.
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

constexpr int kH    = dims::kHidden;       // 2048
constexpr int kI    = dims::kExpertInter;  // 512
constexpr int kE    = dims::kExperts;      // 256
constexpr int kTopK = dims::kTopK;         // 8
constexpr int kRld  = dims::kRouterRows;   // 257

double bf16_to_f64(__nv_bfloat16 x) { return double(__bfloat162float(x)); }
double silu(double x) { return x / (1.0 + std::exp(-x)); }

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

// Pack unsigned B-bit integers along K into little-endian I32 stream (no padding bits).
void pack_ct_k(const std::vector<uint8_t>& u, int E_act, int N, int K, int bits,
               std::vector<uint32_t>& out) {
    const int k_packed = (K * bits) / 32;
    out.assign(std::size_t(kE) * N * k_packed, 0u);
    for (int e = 0; e < E_act; ++e) {
        for (int n = 0; n < N; ++n) {
            uint32_t* dst = out.data() + (std::size_t(e) * N + n) * k_packed;
            const uint8_t* src = u.data() + (std::size_t(e) * N + n) * K;
            for (int k = 0; k < K; ++k) {
                const uint64_t val = uint64_t(src[k]) & ((1ull << bits) - 1ull);
                const int bit_pos  = k * bits;
                const int word     = bit_pos >> 5;
                const int shift    = bit_pos & 31;
                dst[word] |= uint32_t(val << shift);
                if (shift + bits > 32) {
                    dst[word + 1] |= uint32_t(val >> (32 - shift));
                }
            }
        }
    }
}

// Pack unsigned B-bit zero-points along N into [E, N_zp_packed, G] I32.
void pack_ct_zp_n(const std::vector<uint8_t>& zp, int E_act, int N, int G, int bits,
                  std::vector<uint32_t>& out) {
    const int n_zp = (N * bits + 31) / 32;
    out.assign(std::size_t(kE) * n_zp * G, 0u);
    for (int e = 0; e < E_act; ++e) {
        for (int n = 0; n < N; ++n) {
            const int bit_pos = n * bits;
            const int word    = bit_pos >> 5;
            const int shift   = bit_pos & 31;
            for (int g = 0; g < G; ++g) {
                const uint64_t val =
                    uint64_t(zp[(std::size_t(e) * N + n) * G + g]) & ((1ull << bits) - 1ull);
                out[(std::size_t(e) * n_zp + word) * G + g] |= uint32_t(val << shift);
                if (shift + bits > 32) {
                    out[(std::size_t(e) * n_zp + word + 1) * G + g] |=
                        uint32_t(val >> (32 - shift));
                }
            }
        }
    }
}

// Reconstruct an uncompressed B-bit integer from our split 4+1 Marlin-nibble layout.
uint8_t unpack_repacked_val(const uint8_t* lo4_row, const uint32_t* hi1_row, int k, int bits) {
    const int w        = k >> 3;
    const int j        = k & 7;
    const uint32_t wd  = reinterpret_cast<const uint32_t*>(lo4_row)[w];
    const int shift    = ((j & 1) ? 16 : 0) + 4 * (j >> 1);
    uint8_t val        = uint8_t((wd >> shift) & 0xFu);
    if (bits == 5) {
        const uint32_t hi = hi1_row[k >> 5];
        const int pair    = (k & 31) >> 1;
        const int bit     = ((k & 1) ? 16 : 0) + pair;
        val |= uint8_t(((hi >> bit) & 1u) << 4);
    }
    return val;
}

void test_quant_config(ExpertQuant q, int tp) {
    const int bits       = expert_quant_bits(q);
    const int group_size = expert_quant_group_size(q);
    const int max_u      = (1 << bits) - 1;
    const int li         = kI / tp;
    const int rank       = (tp == 2) ? 1 : 0;  // Exercise non-zero rank slice on TP=2!

    std::cout << "  Testing " << expert_quant_name(q) << " (bits=" << bits
              << ", g=" << group_size << ", tp=" << tp << ", rank=" << rank << ")\n";

    std::mt19937 rng(1000u + uint32_t(bits) * 100u + uint32_t(group_size) + uint32_t(tp));
    std::uniform_int_distribution<int> udist(0, max_u);
    std::uniform_real_distribution<float> sdist(0.005f, 0.04f);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    constexpr int kActiveExperts = 16;
    const int g_up               = kH / group_size;
    const int g_dn               = kI / group_size;
    const int g_dn_loc           = li / group_size;

    // Generate raw uncompressed integer weights, BF16 scales, and integer zero-points.
    std::vector<uint8_t> h_u13(std::size_t(kActiveExperts) * (2 * kI) * kH);
    std::vector<__nv_bfloat16> h_s13(std::size_t(kE) * (2 * kI) * g_up, __float2bfloat16(0.0f));
    std::vector<uint8_t> h_z13(std::size_t(kActiveExperts) * (2 * kI) * g_up);

    std::vector<uint8_t> h_u2(std::size_t(kActiveExperts) * kH * kI);
    std::vector<__nv_bfloat16> h_s2(std::size_t(kE) * kH * g_dn, __float2bfloat16(0.0f));
    std::vector<uint8_t> h_z2(std::size_t(kActiveExperts) * kH * g_dn);

    for (auto& v : h_u13) v = uint8_t(udist(rng));
    for (auto& v : h_z13) v = uint8_t(udist(rng));
    for (std::size_t i = 0; i < std::size_t(kActiveExperts) * (2 * kI) * g_up; ++i)
        h_s13[i] = __float2bfloat16(sdist(rng));

    for (auto& v : h_u2) v = uint8_t(udist(rng));
    for (auto& v : h_z2) v = uint8_t(udist(rng));
    for (std::size_t i = 0; i < std::size_t(kActiveExperts) * kH * g_dn; ++i)
        h_s2[i] = __float2bfloat16(sdist(rng));

    // Pack into compressed-tensors safetensors layout.
    std::vector<uint32_t> ct_p13, ct_z13, ct_p2, ct_z2;
    pack_ct_k(h_u13, kActiveExperts, 2 * kI, kH, bits, ct_p13);
    pack_ct_zp_n(h_z13, kActiveExperts, 2 * kI, g_up, bits, ct_z13);
    pack_ct_k(h_u2, kActiveExperts, kH, kI, bits, ct_p2);
    pack_ct_zp_n(h_z2, kActiveExperts, kH, g_dn, bits, ct_z2);

    // Upload compressed-tensors buffers and run GPU repack.
    DeviceBuffer d_ct_p13(ct_p13.size() * sizeof(uint32_t));
    DeviceBuffer d_ct_s13(h_s13.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_ct_z13(ct_z13.size() * sizeof(uint32_t));
    DeviceBuffer d_ct_p2(ct_p2.size() * sizeof(uint32_t));
    DeviceBuffer d_ct_s2(h_s2.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_ct_z2(ct_z2.size() * sizeof(uint32_t));
    CUDA_CHECK(cudaMemcpy(d_ct_p13.p, ct_p13.data(), d_ct_p13.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ct_s13.p, h_s13.data(), d_ct_s13.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ct_z13.p, ct_z13.data(), d_ct_z13.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ct_p2.p, ct_p2.data(), d_ct_p2.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ct_s2.p, h_s2.data(), d_ct_s2.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ct_z2.p, ct_z2.data(), d_ct_z2.bytes, cudaMemcpyHostToDevice));

    DeviceBuffer d_w13_lo4(std::size_t(kE) * (2 * li) * (kH / 2));
    DeviceBuffer d_w13_hi1(bits == 5 ? std::size_t(kE) * (2 * li) * (kH / 8) : 0);
    DeviceBuffer d_w13_sc(std::size_t(kE) * (2 * li) * g_up * sizeof(__nv_bfloat16));
    DeviceBuffer d_w13_zp(std::size_t(kE) * (2 * li) * g_up);

    DeviceBuffer d_w2_lo4(std::size_t(kE) * kH * (li / 2));
    DeviceBuffer d_w2_hi1(bits == 5 ? std::size_t(kE) * kH * (li / 8) : 0);
    DeviceBuffer d_w2_sc(std::size_t(kE) * kH * g_dn_loc * sizeof(__nv_bfloat16));
    DeviceBuffer d_w2_zp(std::size_t(kE) * kH * g_dn_loc);

    repack_ct_int_experts(static_cast<const uint32_t*>(d_ct_p13.p),
                          static_cast<const __nv_bfloat16*>(d_ct_s13.p),
                          static_cast<const uint32_t*>(d_ct_z13.p), kE, 2 * kI, kH, bits,
                          group_size, /*is_gate_up=*/true, tp, rank,
                          static_cast<uint8_t*>(d_w13_lo4.p),
                          bits == 5 ? static_cast<uint32_t*>(d_w13_hi1.p) : nullptr,
                          static_cast<__nv_bfloat16*>(d_w13_sc.p),
                          static_cast<uint8_t*>(d_w13_zp.p), nullptr);

    repack_ct_int_experts(static_cast<const uint32_t*>(d_ct_p2.p),
                          static_cast<const __nv_bfloat16*>(d_ct_s2.p),
                          static_cast<const uint32_t*>(d_ct_z2.p), kE, kH, kI, bits, group_size,
                          /*is_gate_up=*/false, tp, rank,
                          static_cast<uint8_t*>(d_w2_lo4.p),
                          bits == 5 ? static_cast<uint32_t*>(d_w2_hi1.p) : nullptr,
                          static_cast<__nv_bfloat16*>(d_w2_sc.p), static_cast<uint8_t*>(d_w2_zp.p),
                          nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    // 1. Bit-exact verification of repack_ct_int_experts on expert 0 and expert 3.
    {
        std::vector<uint8_t> r_lo4(std::size_t(2 * li) * (kH / 2));
        std::vector<uint32_t> r_hi1(bits == 5 ? std::size_t(2 * li) * (kH / 32) : 0);
        std::vector<__nv_bfloat16> r_sc(std::size_t(2 * li) * g_up);
        std::vector<uint8_t> r_zp(std::size_t(2 * li) * g_up);
        for (int e : {0, 3}) {
            CUDA_CHECK(cudaMemcpy(r_lo4.data(),
                                  static_cast<const uint8_t*>(d_w13_lo4.p) +
                                      std::size_t(e) * r_lo4.size(),
                                  r_lo4.size(), cudaMemcpyDeviceToHost));
            if (bits == 5) {
                CUDA_CHECK(cudaMemcpy(r_hi1.data(),
                                      static_cast<const uint32_t*>(d_w13_hi1.p) +
                                          std::size_t(e) * r_hi1.size(),
                                      r_hi1.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            }
            CUDA_CHECK(cudaMemcpy(r_sc.data(),
                                  static_cast<const __nv_bfloat16*>(d_w13_sc.p) +
                                      std::size_t(e) * r_sc.size(),
                                  r_sc.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r_zp.data(),
                                  static_cast<const uint8_t*>(d_w13_zp.p) +
                                      std::size_t(e) * r_zp.size(),
                                  r_zp.size(), cudaMemcpyDeviceToHost));
            for (int r = 0; r < 2 * li; ++r) {
                const int src_row = (r & 1) ? (kI + rank * li + (r >> 1)) : (rank * li + (r >> 1));
                for (int k = 0; k < kH; ++k) {
                    const uint8_t got = unpack_repacked_val(
                        r_lo4.data() + std::size_t(r) * (kH / 2),
                        bits == 5 ? (r_hi1.data() + std::size_t(r) * (kH / 32)) : nullptr, k, bits);
                    const uint8_t exp_v = h_u13[(std::size_t(e) * (2 * kI) + src_row) * kH + k];
                    require(got == exp_v, "repack w13 weight bit mismatch");
                }
                for (int g = 0; g < g_up; ++g) {
                    require(__bfloat16_as_ushort(r_sc[std::size_t(r) * g_up + g]) ==
                                __bfloat16_as_ushort(
                                    h_s13[(std::size_t(e) * (2 * kI) + src_row) * g_up + g]),
                            "repack w13 scale mismatch");
                    require(r_zp[std::size_t(r) * g_up + g] ==
                                h_z13[(std::size_t(e) * (2 * kI) + src_row) * g_up + g],
                            "repack w13 zp mismatch");
                }
            }
        }
    }

    IntExperts ie{};
    ie.w13_lo4   = static_cast<const uint8_t*>(d_w13_lo4.p);
    ie.w13_hi1   = bits == 5 ? static_cast<const uint32_t*>(d_w13_hi1.p) : nullptr;
    ie.w13_scale = static_cast<const __nv_bfloat16*>(d_w13_sc.p);
    ie.w13_zp    = static_cast<const uint8_t*>(d_w13_zp.p);
    ie.w2_lo4    = static_cast<const uint8_t*>(d_w2_lo4.p);
    ie.w2_hi1    = bits == 5 ? static_cast<const uint32_t*>(d_w2_hi1.p) : nullptr;
    ie.w2_scale  = static_cast<const __nv_bfloat16*>(d_w2_sc.p);
    ie.w2_zp     = static_cast<const uint8_t*>(d_w2_zp.p);
    const ExpertWeights exp = ExpertWeights::from_int(q, ie);

    constexpr int kMaxT = 65;
    DeviceBuffer d_x(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_router(kMaxT * kRld * sizeof(float));
    DeviceBuffer d_yshared(kMaxT * kH * sizeof(float));
    DeviceBuffer d_inj(kMaxT * 4 * sizeof(float));
    DeviceBuffer d_X_dec(kMaxT * 4 * kH * sizeof(float));
    DeviceBuffer d_X_pre(kMaxT * 4 * kH * sizeof(float));
    DeviceBuffer d_yf32(kMaxT * kH * sizeof(float));
    DeviceBuffer d_ybf16(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_ypre_part(kMaxT * kH * sizeof(float));
    DeviceBuffer d_dec_ws(moe_decode_workspace_bytes());
    DeviceBuffer d_pre_ws(moe_prefill_workspace_bytes(kMaxT));
    MoeDecodeWorkspace dec_ws  = make_moe_decode_workspace(d_dec_ws.p);
    MoePrefillWorkspace pre_ws = make_moe_prefill_workspace(d_pre_ws.p, kMaxT);

    auto run_case = [&](int T, bool check_decode) {
        std::vector<__nv_bfloat16> h_x(std::size_t(T) * kH);
        std::vector<float> h_router(std::size_t(T) * kRld, -50.0f);
        std::vector<float> h_yshared(std::size_t(T) * kH);
        std::vector<float> h_inj(std::size_t(T) * 4);
        std::vector<float> h_X0(std::size_t(T) * 4 * kH);

        for (auto& v : h_x) v = __float2bfloat16(fdist(rng) * 0.5f);
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < kActiveExperts; ++e)
                h_router[std::size_t(t) * kRld + e] = fdist(rng) * 2.0f;
            h_router[std::size_t(t) * kRld + kE] = 0.25f;
        }
        for (auto& v : h_yshared) v = fdist(rng) * 0.1f;
        for (auto& v : h_inj) v = 0.5f + 0.5f * fdist(rng);
        for (auto& v : h_X0) v = fdist(rng) * 0.2f;

        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_router.p, h_router.data(), h_router.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_yshared.p, h_yshared.data(), h_yshared.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), h_inj.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_X_pre.p, h_X0.data(), h_X0.size() * sizeof(float),
                              cudaMemcpyHostToDevice));

        if (tp == 1) {
            moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p),
                        static_cast<const float*>(d_router.p), kRld, T, exp,
                        static_cast<const float*>(d_yshared.p),
                        static_cast<const float*>(d_inj.p), static_cast<float*>(d_X_pre.p), pre_ws,
                        nullptr, /*tp=*/1);
        } else {
            moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p),
                        static_cast<const float*>(d_router.p), kRld, T, exp,
                        static_cast<const float*>(d_yshared.p), nullptr, nullptr, pre_ws, nullptr,
                        /*tp=*/2, static_cast<float*>(d_ypre_part.p));
        }

        std::vector<float> h_X_pre(h_X0.size());
        std::vector<float> h_ypre_part(std::size_t(T) * kH);
        if (tp == 1) {
            CUDA_CHECK(cudaMemcpy(h_X_pre.data(), d_X_pre.p, h_X_pre.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
        } else {
            CUDA_CHECK(cudaMemcpy(h_ypre_part.data(), d_ypre_part.p,
                                  h_ypre_part.size() * sizeof(float), cudaMemcpyDeviceToHost));
        }

        std::vector<float> h_X_dec, h_yf32;
        std::vector<__nv_bfloat16> h_ybf16;
        if (check_decode) {
            moe_route_decode(static_cast<const float*>(d_router.p), kRld, T, dec_ws.idx, dec_ws.wts,
                             nullptr);
            moe_up_decode(static_cast<const __nv_bfloat16*>(d_x.p), T, dec_ws.idx, exp, dec_ws.act,
                          false, nullptr, tp);
            if (tp == 1) {
                CUDA_CHECK(cudaMemcpy(d_X_dec.p, h_X0.data(), h_X0.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
                moe_down_combine_decode(dec_ws.act, T, dec_ws.idx, dec_ws.wts, exp,
                                        static_cast<const float*>(d_yshared.p),
                                        static_cast<const float*>(d_inj.p),
                                        static_cast<float*>(d_X_dec.p), false, nullptr, /*tp=*/1);
                h_X_dec.resize(h_X0.size());
                CUDA_CHECK(cudaMemcpy(h_X_dec.data(), d_X_dec.p, h_X_dec.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost));
            } else {
                moe_down_partial_decode_f32(dec_ws.act, T, dec_ws.idx, dec_ws.wts, exp,
                                            static_cast<const float*>(d_yshared.p),
                                            static_cast<float*>(d_yf32.p), false, nullptr,
                                            /*tp=*/2);
                moe_down_partial_decode_bf16(dec_ws.act, T, dec_ws.idx, dec_ws.wts, exp,
                                             static_cast<const float*>(d_yshared.p),
                                             static_cast<__nv_bfloat16*>(d_ybf16.p), false, nullptr,
                                             /*tp=*/2);
                h_yf32.resize(std::size_t(T) * kH);
                h_ybf16.resize(std::size_t(T) * kH);
                CUDA_CHECK(cudaMemcpy(h_yf32.data(), d_yf32.p, h_yf32.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_ybf16.data(), d_ybf16.p,
                                      h_ybf16.size() * sizeof(__nv_bfloat16),
                                      cudaMemcpyDeviceToHost));
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // Independent FP64 CPU oracle on representative tokens.
        std::vector<int> check_tokens = {0};
        if (T > 8) {
            check_tokens.push_back(7);
            check_tokens.push_back(8);
        }
        if (T > 1 && T - 1 != 8) check_tokens.push_back(T - 1);

        double max_rel_pre = 0.0, max_rel_dec = 0.0, max_rel_bf16 = 0.0;
        for (int t : check_tokens) {
            const float* rrow = h_router.data() + std::size_t(t) * kRld;
            float rmax        = rrow[0];
            for (int e = 1; e < kE; ++e) rmax = std::max(rmax, rrow[e]);
            std::vector<double> probs(kE);
            double sum_exp = 0.0;
            for (int e = 0; e < kE; ++e) {
                probs[e] = std::exp(double(rrow[e] - rmax));
                sum_exp += probs[e];
            }
            for (int e = 0; e < kE; ++e) probs[e] /= sum_exp;
            std::vector<int> order(kE);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + kTopK, order.end(),
                              [&](int a, int b) {
                                  return rrow[a] != rrow[b] ? rrow[a] > rrow[b] : a < b;
                              });
            double wsum = 0.0;
            for (int k = 0; k < kTopK; ++k) wsum += probs[order[k]];

            std::vector<double> y_acc(kH, 0.0);
            for (int h = 0; h < kH; ++h) y_acc[h] = double(h_yshared[std::size_t(t) * kH + h]);

            for (int k = 0; k < kTopK; ++k) {
                const int e      = order[k];
                const double wk  = probs[e] / wsum;
                std::vector<double> act(li);
                for (int i = 0; i < li; ++i) {
                    const int g_row = rank * li + i;
                    const int u_row = kI + rank * li + i;
                    double acc_g = 0.0, acc_u = 0.0;
                    for (int g = 0; g < g_up; ++g) {
                        const double sc_g = bf16_to_f64(
                            h_s13[(std::size_t(e) * (2 * kI) + g_row) * g_up + g]);
                        const double zp_g =
                            double(h_z13[(std::size_t(e) * (2 * kI) + g_row) * g_up + g]);
                        const double sc_u = bf16_to_f64(
                            h_s13[(std::size_t(e) * (2 * kI) + u_row) * g_up + g]);
                        const double zp_u =
                            double(h_z13[(std::size_t(e) * (2 * kI) + u_row) * g_up + g]);
                        double sg = 0.0, su = 0.0;
                        for (int j = 0; j < group_size; ++j) {
                            const int col  = g * group_size + j;
                            const double x = bf16_to_f64(h_x[std::size_t(t) * kH + col]);
                            const double wg =
                                double(h_u13[(std::size_t(e) * (2 * kI) + g_row) * kH + col]) -
                                zp_g;
                            const double wu =
                                double(h_u13[(std::size_t(e) * (2 * kI) + u_row) * kH + col]) -
                                zp_u;
                            sg += wg * x;
                            su += wu * x;
                        }
                        acc_g += sg * sc_g;
                        acc_u += su * sc_u;
                    }
                    act[i] = bf16_to_f64(__float2bfloat16(float(silu(acc_g) * acc_u)));
                }
                for (int h = 0; h < kH; ++h) {
                    double acc = 0.0;
                    for (int g = 0; g < g_dn_loc; ++g) {
                        const int g_full = (rank * li) / group_size + g;
                        const double sc =
                            bf16_to_f64(h_s2[(std::size_t(e) * kH + h) * g_dn + g_full]);
                        const double zp =
                            double(h_z2[(std::size_t(e) * kH + h) * g_dn + g_full]);
                        double s = 0.0;
                        for (int j = 0; j < group_size; ++j) {
                            const int col_loc  = g * group_size + j;
                            const int col_full = rank * li + col_loc;
                            const double w2 =
                                double(h_u2[(std::size_t(e) * kH + h) * kI + col_full]) - zp;
                            s += w2 * act[col_loc];
                        }
                        acc += s * sc;
                    }
                    y_acc[h] += wk * acc;
                }
            }

            double err_pre = 0.0, err_dec = 0.0, err_bf16 = 0.0, ref_sq = 0.0;
            if (tp == 1) {
                for (int s = 0; s < 4; ++s) {
                    const double inj_s = double(h_inj[std::size_t(t) * 4 + s]);
                    for (int h = 0; h < kH; ++h) {
                        const std::size_t idx = (std::size_t(t) * 4 + s) * kH + h;
                        const double ref      = double(h_X0[idx]) + inj_s * y_acc[h];
                        const double vp       = double(h_X_pre[idx]);
                        err_pre += (vp - ref) * (vp - ref);
                        ref_sq += ref * ref;
                        if (check_decode) {
                            const double vd = double(h_X_dec[idx]);
                            err_dec += (vd - ref) * (vd - ref);
                        }
                    }
                }
            } else {
                for (int h = 0; h < kH; ++h) {
                    const std::size_t idx = std::size_t(t) * kH + h;
                    const double ref      = y_acc[h];
                    const double vp       = double(h_ypre_part[idx]);
                    err_pre += (vp - ref) * (vp - ref);
                    ref_sq += ref * ref;
                    if (check_decode) {
                        const double vd = double(h_yf32[idx]);
                        const double vb = bf16_to_f64(h_ybf16[idx]);
                        err_dec += (vd - ref) * (vd - ref);
                        err_bf16 += (vb - ref) * (vb - ref);
                    }
                }
            }
            max_rel_pre = std::max(max_rel_pre, std::sqrt(err_pre / ref_sq));
            if (check_decode) {
                max_rel_dec = std::max(max_rel_dec, std::sqrt(err_dec / ref_sq));
                if (tp == 2) max_rel_bf16 = std::max(max_rel_bf16, std::sqrt(err_bf16 / ref_sq));
            }
        }
        std::cout << "    T=" << T << " prefill_rel_rmse=" << max_rel_pre;
        if (check_decode) {
            std::cout << " decode_rel_rmse=" << max_rel_dec;
            if (tp == 2) std::cout << " decode_bf16_rel_rmse=" << max_rel_bf16;
        }
        std::cout << "\n";
        require(max_rel_pre < 1.5e-2, "INT MoE prefill relative RMSE too large");
        if (check_decode) {
            require(max_rel_dec < 5e-3, "INT MoE decode relative RMSE too large");
            if (tp == 2) require(max_rel_bf16 < 1.5e-2, "INT MoE TP=2 bf16 partial RMSE too large");
        }
    };

    run_case(1, true);
    run_case(4, true);
    run_case(12, true);
    run_case(16, true);
    run_case(35, false);
    if (tp == 1) run_case(65, false);  // Exercises tm=128 prefill tile path
}

}  // namespace

int main() {
    std::cout << "[test_int_moe]\n";
    for (ExpertQuant q : {ExpertQuant::Int4G64, ExpertQuant::Int4G128, ExpertQuant::Int5G128}) {
        test_quant_config(q, /*tp=*/1);
        test_quant_config(q, /*tp=*/2);
    }
    std::cout << "PASS\n";
    return 0;
}
