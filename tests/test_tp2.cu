// Unit tests for TP2 P2P communication (eager + dual-stream CUDA Graphs) and
// numerical parity of TP2 sharded kernels (MoE, GDN, QSA) against TP1.
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/comm/p2p_comm.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/moe/moe.h"
#include "kernels/qsa/qsa.h"
#include "model/step_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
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

bool has_two_p2p_gpus() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) return false;
    int can01 = 0, can10 = 0;
    cudaDeviceCanAccessPeer(&can01, 0, 1);
    cudaDeviceCanAccessPeer(&can10, 1, 0);
    return can01 && can10;
}

// ---------------------------------------------------------------------------------------------
// 1. P2pComm: fused allreduce_gr_write (f32 + bf16), allreduce_sum_f32, gather_logits_hi_f32,
//    send_bytes_from_rank0, and dual-stream CUDA Graph replay.
void test_p2p_comm() {
    constexpr int kH = dims::kHidden;  // 2048
    constexpr int kS = dims::kStreams; // 4
    constexpr int kT = 8;

    P2pComm comm({0, 1}, 64);
    cudaStream_t s0 = nullptr, s1 = nullptr;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    std::vector<float> h_p0(kT * kH), h_p1(kT * kH), h_inj(kT * kS), h_x_init(kT * kS * kH);
    for (float& v : h_p0) v = fdist(rng);
    for (float& v : h_p1) v = fdist(rng);
    for (float& v : h_inj) v = fdist(rng);
    for (float& v : h_x_init) v = fdist(rng);

    float *d_x0 = nullptr, *d_x1 = nullptr;
    float *d_inj0 = nullptr, *d_inj1 = nullptr;
    float *d_sum0 = nullptr, *d_sum1 = nullptr;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&d_x0, h_x_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inj0, h_inj.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sum0, kT * kH * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x0, h_x_init.data(), h_x_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj0, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(comm.partial_f32(0, 0), h_p0.data(), h_p0.size() * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaMalloc(&d_x1, h_x_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inj1, h_inj.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sum1, kT * kH * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x1, h_x_init.data(), h_x_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj1, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(comm.partial_f32(1, 0), h_p1.data(), h_p1.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Eager FP32 allreduce_gr_write + allreduce_sum_f32
    CUDA_CHECK(cudaSetDevice(0));
    comm.allreduce_gr_write_f32(0, 0, kT, d_inj0, d_x0, s0);
    comm.allreduce_sum_f32(0, 0, kT, d_sum0, s0);
    CUDA_CHECK(cudaSetDevice(1));
    comm.allreduce_gr_write_f32(1, 0, kT, d_inj1, d_x1, s1);
    comm.allreduce_sum_f32(1, 0, kT, d_sum1, s1);

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamSynchronize(s0));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamSynchronize(s1));

    std::vector<float> out_x0(h_x_init.size()), out_x1(h_x_init.size()), out_sum0(kT * kH), out_sum1(kT * kH);
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpy(out_x0.data(), d_x0, out_x0.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_sum0.data(), d_sum0, out_sum0.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaMemcpy(out_x1.data(), d_x1, out_x1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_sum1.data(), d_sum1, out_sum1.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Bit-identical across ranks and accurate vs CPU oracle
    require(std::memcmp(out_x0.data(), out_x1.data(), out_x0.size() * sizeof(float)) == 0,
            "P2P allreduce_gr_write_f32 X not bit-identical across GPUs");
    require(std::memcmp(out_sum0.data(), out_sum1.data(), out_sum0.size() * sizeof(float)) == 0,
            "P2P allreduce_sum_f32 not bit-identical across GPUs");
    float max_err = 0.0f;
    for (int t = 0; t < kT; ++t) {
        for (int s = 0; s < kS; ++s) {
            for (int d = 0; d < kH; ++d) {
                const float ref = h_x_init[(t * kS + s) * kH + d] +
                                  h_inj[t * kS + s] * (h_p0[t * kH + d] + h_p1[t * kH + d]);
                max_err = std::max(max_err, std::fabs(out_x0[(t * kS + s) * kH + d] - ref));
            }
        }
    }
    require(max_err < 1e-5f, "P2P allreduce_gr_write_f32 numeric mismatch");

    // Dual-stream CUDA Graph replay: 50 iterations of 4 ping-pong BF16 allreduce_gr_write ops
    std::vector<__nv_bfloat16> h_b0(kT * kH), h_b1(kT * kH);
    for (int i = 0; i < kT * kH; ++i) {
        h_b0[i] = __float2bfloat16(h_p0[i]);
        h_b1[i] = __float2bfloat16(h_p1[i]);
    }
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpy(comm.partial_bf16(0, 0), h_b0.data(), h_b0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(comm.partial_bf16(0, 1), h_b0.data(), h_b0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_x0, 0, h_x_init.size() * sizeof(float)));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaMemcpy(comm.partial_bf16(1, 0), h_b1.data(), h_b1.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(comm.partial_bf16(1, 1), h_b1.data(), h_b1.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_x1, 0, h_x_init.size() * sizeof(float)));

    // Also test send_bytes_from_rank0 inside the same CUDA Graph
    uint32_t *d_ctrl0 = nullptr, *d_ctrl1 = nullptr;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&d_ctrl0, 64));
    std::array<uint32_t, 16> h_ctrl{};
    for (int i = 0; i < 16; ++i) h_ctrl[i] = 0xA5000000u + uint32_t(i * 17 + 3);
    CUDA_CHECK(cudaMemcpy(d_ctrl0, h_ctrl.data(), 64, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaMalloc(&d_ctrl1, 64));
    CUDA_CHECK(cudaMemset(d_ctrl1, 0, 64));

    cudaGraph_t g0 = nullptr, g1 = nullptr;
    cudaGraphExec_t ge0 = nullptr, ge1 = nullptr;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeRelaxed));
    for (int step = 0; step < 4; ++step) {
        comm.allreduce_gr_write_bf16(0, step & 1, kT, d_inj0, d_x0, s0);
    }
    comm.send_bytes_from_rank0(0, d_ctrl0, d_ctrl1, 64, s0);
    CUDA_CHECK(cudaStreamEndCapture(s0, &g0));
    CUDA_CHECK(cudaGraphInstantiate(&ge0, g0, nullptr, nullptr, 0));

    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed));
    for (int step = 0; step < 4; ++step) {
        comm.allreduce_gr_write_bf16(1, step & 1, kT, d_inj1, d_x1, s1);
    }
    comm.send_bytes_from_rank0(1, d_ctrl0, d_ctrl1, 64, s1);
    CUDA_CHECK(cudaStreamEndCapture(s1, &g1));
    CUDA_CHECK(cudaGraphInstantiate(&ge1, g1, nullptr, nullptr, 0));

    constexpr int kIters = 50;
    for (int it = 0; it < kIters; ++it) {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaGraphLaunch(ge0, s0));
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaGraphLaunch(ge1, s1));
    }
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamSynchronize(s0));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamSynchronize(s1));

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpy(out_x0.data(), d_x0, out_x0.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaMemcpy(out_x1.data(), d_x1, out_x1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::array<uint32_t, 16> h_ctrl_out{};
    CUDA_CHECK(cudaMemcpy(h_ctrl_out.data(), d_ctrl1, 64, cudaMemcpyDeviceToHost));

    require(std::memcmp(out_x0.data(), out_x1.data(), out_x0.size() * sizeof(float)) == 0,
            "CUDA Graph P2P allreduce_gr_write_bf16 X not bit-identical across GPUs");
    require(h_ctrl_out == h_ctrl, "CUDA Graph P2P send_bytes_from_rank0 mismatch");

    float max_gerr = 0.0f;
    for (int t = 0; t < kT; ++t) {
        for (int s = 0; s < kS; ++s) {
            for (int d = 0; d < kH; ++d) {
                const float y = __bfloat162float(h_b0[t * kH + d]) + __bfloat162float(h_b1[t * kH + d]);
                const float ref = float(4 * kIters) * h_inj[t * kS + s] * y;
                max_gerr = std::max(max_gerr, std::fabs(out_x0[(t * kS + s) * kH + d] - ref));
            }
        }
    }
    require(max_gerr < 1e-2f, "CUDA Graph P2P allreduce_gr_write_bf16 numeric mismatch");

    // Stress variable-T (T=1, 8, 3, 1, 8) back-to-back on the SAME slot=0 inside a dual CUDA Graph
    // to verify single-flag arrive + parity double-buffering across varying CTA counts (8 vs 16).
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpy(comm.partial_f32(0, 0), h_p0.data(), h_p0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_x0, 0, h_x_init.size() * sizeof(float)));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaMemcpy(comm.partial_f32(1, 0), h_p1.data(), h_p1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_x1, 0, h_x_init.size() * sizeof(float)));
    const std::array<int, 5> kMixT = {1, 8, 3, 1, 8};
    cudaGraph_t mg0 = nullptr, mg1 = nullptr;
    cudaGraphExec_t mge0 = nullptr, mge1 = nullptr;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeRelaxed));
    for (int t_step : kMixT) comm.allreduce_gr_write_f32(0, 0, t_step, d_inj0, d_x0, s0);
    CUDA_CHECK(cudaStreamEndCapture(s0, &mg0));
    CUDA_CHECK(cudaGraphInstantiate(&mge0, mg0, nullptr, nullptr, 0));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed));
    for (int t_step : kMixT) comm.allreduce_gr_write_f32(1, 0, t_step, d_inj1, d_x1, s1);
    CUDA_CHECK(cudaStreamEndCapture(s1, &mg1));
    CUDA_CHECK(cudaGraphInstantiate(&mge1, mg1, nullptr, nullptr, 0));
    constexpr int kMixIters = 25;
    for (int it = 0; it < kMixIters; ++it) {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaGraphLaunch(mge0, s0));
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaGraphLaunch(mge1, s1));
    }
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamSynchronize(s0));
    CUDA_CHECK(cudaMemcpy(out_x0.data(), d_x0, out_x0.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    CUDA_CHECK(cudaMemcpy(out_x1.data(), d_x1, out_x1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    require(std::memcmp(out_x0.data(), out_x1.data(), out_x0.size() * sizeof(float)) == 0,
            "Mixed-T CUDA Graph P2P allreduce_gr_write_f32 X not bit-identical across GPUs");
    float max_merr = 0.0f;
    for (int t = 0; t < kT; ++t) {
        int hits = 0;
        for (int t_step : kMixT) if (t < t_step) ++hits;
        for (int s = 0; s < kS; ++s) {
            for (int d = 0; d < kH; ++d) {
                const float ref = float(hits * kMixIters) * h_inj[t * kS + s] *
                                  (h_p0[t * kH + d] + h_p1[t * kH + d]);
                max_merr = std::max(max_merr, std::fabs(out_x0[(t * kS + s) * kH + d] - ref));
            }
        }
    }
    require(max_merr < 1e-3f, "Mixed-T CUDA Graph P2P allreduce_gr_write_f32 numeric mismatch");
    CUDA_CHECK(cudaGraphExecDestroy(mge0));
    CUDA_CHECK(cudaGraphDestroy(mg0));
    CUDA_CHECK(cudaGraphExecDestroy(mge1));
    CUDA_CHECK(cudaGraphDestroy(mg1));

    // Test gather_logits_hi_f32 for rows=1 and rows=8
    constexpr int kLo = 124160;
    constexpr int kHi = 124160;
    constexpr int kV  = kLo + kHi;
    float *d_full0 = nullptr, *d_shard0 = nullptr, *d_shard1 = nullptr;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&d_full0, std::size_t(kT) * kV * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_shard0, std::size_t(kT) * kLo * sizeof(float)));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaMalloc(&d_shard1, std::size_t(kT) * kHi * sizeof(float)));

    std::vector<float> h_lo(std::size_t(kT) * kLo), h_hi(std::size_t(kT) * kHi);
    for (std::size_t i = 0; i < h_lo.size(); ++i) h_lo[i] = float((i % 997) - 400) * 0.01f;
    for (std::size_t i = 0; i < h_hi.size(); ++i) h_hi[i] = float((i % 991) - 300) * 0.01f;

    for (int rows : {1, kT}) {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMemset(d_full0, 0, std::size_t(rows) * kV * sizeof(float)));
        if (rows == 1) {
            CUDA_CHECK(cudaMemcpy(d_full0, h_lo.data(), std::size_t(kLo) * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMemcpy(d_shard0, h_lo.data(), std::size_t(rows) * kLo * sizeof(float), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaMemcpy(d_shard1, h_hi.data(), std::size_t(rows) * kHi * sizeof(float), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaSetDevice(1));
        comm.gather_logits_hi_f32(1, rows, kLo, kHi, kV, d_shard1, d_full0, s1);
        CUDA_CHECK(cudaSetDevice(0));
        comm.gather_logits_hi_f32(0, rows, kLo, kHi, kV, rows > 1 ? d_shard0 : nullptr, d_full0, s0);

        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamSynchronize(s0));
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaStreamSynchronize(s1));

        std::vector<float> got(std::size_t(rows) * kV);
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMemcpy(got.data(), d_full0, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < kLo; ++c) {
                require(got[std::size_t(r) * kV + c] == h_lo[std::size_t(r) * kLo + c],
                        "gather_logits_hi_f32 lo half mismatch");
            }
            for (int c = 0; c < kHi; ++c) {
                require(got[std::size_t(r) * kV + kLo + c] == h_hi[std::size_t(r) * kHi + c],
                        "gather_logits_hi_f32 hi half mismatch");
            }
        }
    }

    // Test allreduce_sum_bf16 (push T=8 and pull-large T=128) for bit-exact parity across GPUs.
    {
        constexpr int kBigT = 128;
        P2pComm big_comm({0, 1}, kBigT);
        std::vector<__nv_bfloat16> hb0(std::size_t(kBigT) * kH), hb1(std::size_t(kBigT) * kH);
        for (std::size_t i = 0; i < hb0.size(); ++i) {
            hb0[i] = __float2bfloat16(float(int(i % 131) - 65) * 0.015625f);
            hb1[i] = __float2bfloat16(float(int(i % 113) - 56) * 0.015625f);
        }
        __nv_bfloat16 *db_out0 = nullptr, *db_out1 = nullptr;
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMalloc(&db_out0, hb0.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(big_comm.partial_bf16(0, 0), hb0.data(),
                              hb0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaMalloc(&db_out1, hb1.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(big_comm.partial_bf16(1, 0), hb1.data(),
                              hb1.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        for (int t_test : {1, 8, kBigT}) {
            CUDA_CHECK(cudaSetDevice(0));
            big_comm.allreduce_sum_bf16(0, 0, t_test, db_out0, s0);
            CUDA_CHECK(cudaSetDevice(1));
            big_comm.allreduce_sum_bf16(1, 0, t_test, db_out1, s1);
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaStreamSynchronize(s0));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaStreamSynchronize(s1));
            std::vector<__nv_bfloat16> o0(std::size_t(t_test) * kH), o1(std::size_t(t_test) * kH);
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpy(o0.data(), db_out0, o0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaMemcpy(o1.data(), db_out1, o1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            require(std::memcmp(o0.data(), o1.data(), o0.size() * sizeof(__nv_bfloat16)) == 0,
                    "allreduce_sum_bf16 output not bit-identical across GPUs");
            for (std::size_t i = 0; i < o0.size(); ++i) {
                const __nv_bfloat16 ref =
                    __float2bfloat16_rn(__bfloat162float(hb0[i]) + __bfloat162float(hb1[i]));
                require(std::memcmp(&o0[i], &ref, sizeof(__nv_bfloat16)) == 0,
                        "allreduce_sum_bf16 numeric mismatch");
            }
        }
        CUDA_CHECK(cudaSetDevice(0));
        cudaFree(db_out0);
        CUDA_CHECK(cudaSetDevice(1));
        cudaFree(db_out1);
    }

    CUDA_CHECK(cudaSetDevice(0));
    cudaGraphExecDestroy(ge0);
    cudaGraphDestroy(g0);
    cudaFree(d_x0);
    cudaFree(d_inj0);
    cudaFree(d_sum0);
    cudaFree(d_ctrl0);
    cudaFree(d_full0);
    cudaFree(d_shard0);
    cudaStreamDestroy(s0);

    CUDA_CHECK(cudaSetDevice(1));
    cudaGraphExecDestroy(ge1);
    cudaGraphDestroy(g1);
    cudaFree(d_x1);
    cudaFree(d_inj1);
    cudaFree(d_sum1);
    cudaFree(d_ctrl1);
    cudaFree(d_shard1);
    cudaStreamDestroy(s1);
    CUDA_CHECK(cudaSetDevice(0));

    std::cout << "  P2pComm (eager + 50x dual CUDA Graph + gather_logits + send_bytes) ok (max_err="
              << max_err << ")\n";
}

// ---------------------------------------------------------------------------------------------
// 2. Sharded MoE TP2 vs TP1 parity (decode M=1,8 + prefill T=64)
void test_moe_tp2_parity() {
    constexpr int kH    = dims::kHidden;      // 2048
    constexpr int kI    = dims::kExpertInter; // 512
    constexpr int kI2   = kI / 2;             // 256
    constexpr int kE    = dims::kExperts;     // 256
    constexpr int kRld  = dims::kRouterRows;  // 257
    constexpr int kS    = dims::kStreams;     // 4

    std::mt19937 rng(777);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_int_distribution<int> exp_dist(4, 9);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);

    const std::size_t w13_bytes       = std::size_t(kE) * (2 * kI) * (kH / 2);
    const std::size_t w13_scale_bytes = std::size_t(kE) * (2 * kI) * (kH / 16);
    const std::size_t w2_bytes        = std::size_t(kE) * kH * (kI / 2);
    const std::size_t w2_scale_bytes  = std::size_t(kE) * kH * (kI / 16);

    std::vector<uint8_t> h_w13(w13_bytes, 0), h_w13_s(w13_scale_bytes, 0);
    std::vector<uint8_t> h_w2(w2_bytes, 0), h_w2_s(w2_scale_bytes, 0);
    std::vector<float> h_gfac(kE, 0.25f), h_ufac(kE, 0.25f), h_dfac(kE, 0.25f);

    constexpr int kActive = 20;
    for (int e = 0; e < kActive; ++e) {
        for (int r = 0; r < 2 * kI; ++r) {
            uint8_t* dst = &h_w13[(std::size_t(e) * (2 * kI) + r) * (kH / 2)];
            for (int c = 0; c < kH / 2; ++c) dst[c] = uint8_t(nib_dist(rng) | (nib_dist(rng) << 4));
            uint8_t* sdst = &h_w13_s[(std::size_t(e) * (2 * kI) + r) * (kH / 16)];
            for (int g = 0; g < kH / 16; ++g) sdst[g] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        }
        for (int r = 0; r < kH; ++r) {
            uint8_t* dst = &h_w2[(std::size_t(e) * kH + r) * (kI / 2)];
            for (int c = 0; c < kI / 2; ++c) dst[c] = uint8_t(nib_dist(rng) | (nib_dist(rng) << 4));
            uint8_t* sdst = &h_w2_s[(std::size_t(e) * kH + r) * (kI / 16)];
            for (int g = 0; g < kI / 16; ++g) sdst[g] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        }
    }

    // Build rank-0 and rank-1 sharded expert weights
    std::array<std::vector<uint8_t>, 2> sh_w13, sh_w13_s, sh_w2, sh_w2_s;
    for (int rk = 0; rk < 2; ++rk) {
        sh_w13[rk].resize(w13_bytes / 2);
        sh_w13_s[rk].resize(w13_scale_bytes / 2);
        sh_w2[rk].resize(w2_bytes / 2);
        sh_w2_s[rk].resize(w2_scale_bytes / 2);
        for (int e = 0; e < kE; ++e) {
            // w13: rows [rk*512 .. rk*512+512)
            std::memcpy(&sh_w13[rk][std::size_t(e) * (2 * kI2) * (kH / 2)],
                        &h_w13[(std::size_t(e) * (2 * kI) + rk * (2 * kI2)) * (kH / 2)],
                        std::size_t(2 * kI2) * (kH / 2));
            std::memcpy(&sh_w13_s[rk][std::size_t(e) * (2 * kI2) * (kH / 16)],
                        &h_w13_s[(std::size_t(e) * (2 * kI) + rk * (2 * kI2)) * (kH / 16)],
                        std::size_t(2 * kI2) * (kH / 16));
            // w2: cols [rk*128 .. rk*128+128) bytes, scale cols [rk*16 .. rk*16+16)
            for (int r = 0; r < kH; ++r) {
                std::memcpy(&sh_w2[rk][(std::size_t(e) * kH + r) * (kI2 / 2)],
                            &h_w2[(std::size_t(e) * kH + r) * (kI / 2) + rk * (kI2 / 2)],
                            kI2 / 2);
                std::memcpy(&sh_w2_s[rk][(std::size_t(e) * kH + r) * (kI2 / 16)],
                            &h_w2_s[(std::size_t(e) * kH + r) * (kI / 16) + rk * (kI2 / 16)],
                            kI2 / 16);
            }
        }
    }

    auto alloc_experts = [&](const std::vector<uint8_t>& w13, const std::vector<uint8_t>& w13s,
                             const std::vector<uint8_t>& w2, const std::vector<uint8_t>& w2s) {
        Nvfp4Experts ex{};
        uint8_t *dw13, *dw13s, *dw2, *dw2s;
        float *dg, *du, *dd;
        CUDA_CHECK(cudaMalloc(&dw13, w13.size()));
        CUDA_CHECK(cudaMalloc(&dw13s, w13s.size()));
        CUDA_CHECK(cudaMalloc(&dw2, w2.size()));
        CUDA_CHECK(cudaMalloc(&dw2s, w2s.size()));
        CUDA_CHECK(cudaMalloc(&dg, kE * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&du, kE * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dd, kE * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dw13, w13.data(), w13.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw13s, w13s.data(), w13s.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw2, w2.data(), w2.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dg, h_gfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(du, h_ufac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dd, h_dfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
        ex.w13 = dw13; ex.w13_scale = dw13s;
        ex.w2 = dw2; ex.w2_scale = dw2s;
        ex.w13_gate_factor = dg; ex.w13_up_factor = du; ex.w2_factor = dd;
        return ex;
    };
    auto free_experts = [](Nvfp4Experts& ex) {
        cudaFree(const_cast<uint8_t*>(ex.w13));
        cudaFree(const_cast<uint8_t*>(ex.w13_scale));
        cudaFree(const_cast<uint8_t*>(ex.w2));
        cudaFree(const_cast<uint8_t*>(ex.w2_scale));
        cudaFree(const_cast<float*>(ex.w13_gate_factor));
        cudaFree(const_cast<float*>(ex.w13_up_factor));
        cudaFree(const_cast<float*>(ex.w2_factor));
    };

    CUDA_CHECK(cudaSetDevice(0));
    Nvfp4Experts ex_tp1 = alloc_experts(h_w13, h_w13_s, h_w2, h_w2_s);
    Nvfp4Experts ex_rk0 = alloc_experts(sh_w13[0], sh_w13_s[0], sh_w2[0], sh_w2_s[0]);
    Nvfp4Experts ex_rk1 = alloc_experts(sh_w13[1], sh_w13_s[1], sh_w2[1], sh_w2_s[1]);

    // Test decode (M=1 and M=8) and prefill (T=64) on device 0 (comparing sum of partial0 + partial1 against TP1)
    for (int M : {1, 8}) {
        std::vector<__nv_bfloat16> h_x(M * kH);
        std::vector<float> h_rl(M * kRld, -1e9f), h_ys0(M * kH), h_ys1(M * kH), h_ys(M * kH);
        std::vector<float> h_inj(M * kS), h_X(M * kS * kH, 0.0f);
        for (auto& v : h_x) v = __float2bfloat16(fdist(rng));
        for (int t = 0; t < M; ++t) {
            for (int e = 0; e < kActive; ++e) h_rl[t * kRld + e] = fdist(rng) * 3.0f;
            h_rl[t * kRld + kE] = 0.0f;
        }
        for (int i = 0; i < M * kH; ++i) {
            h_ys0[i] = fdist(rng);
            h_ys1[i] = fdist(rng);
            h_ys[i]  = h_ys0[i] + h_ys1[i];
        }
        for (float& v : h_inj) v = fdist(rng);

        __nv_bfloat16* d_x = nullptr;
        float *d_rl = nullptr, *d_ys = nullptr, *d_ys0 = nullptr, *d_ys1 = nullptr;
        float *d_inj = nullptr, *d_X1 = nullptr, *d_p0 = nullptr, *d_p1 = nullptr;
        void* d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_rl, h_rl.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ys, h_ys.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ys0, h_ys0.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ys1, h_ys1.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_X1, h_X.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_p0, M * kH * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_p1, M * kH * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ws, moe_decode_workspace_bytes()));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rl, h_rl.data(), h_rl.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ys, h_ys.data(), h_ys.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ys0, h_ys0.data(), h_ys0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ys1, h_ys1.data(), h_ys1.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_X1, 0, h_X.size() * sizeof(float)));

        MoeDecodeWorkspace ws = make_moe_decode_workspace(d_ws);
        moe_route_decode(d_rl, kRld, M, ws.idx, ws.wts, nullptr);
        moe_up_decode(d_x, M, ws.idx, ex_tp1, ws.act, false, nullptr, 1);
        moe_down_combine_decode(ws.act, M, ws.idx, ws.wts, ex_tp1, d_ys, d_inj, d_X1, false, nullptr, 1);

        moe_up_decode(d_x, M, ws.idx, ex_rk0, ws.act, false, nullptr, 2);
        moe_down_partial_decode_f32(ws.act, M, ws.idx, ws.wts, ex_rk0, d_ys0, d_p0, false, nullptr, 2);

        moe_up_decode(d_x, M, ws.idx, ex_rk1, ws.act, false, nullptr, 2);
        moe_down_partial_decode_f32(ws.act, M, ws.idx, ws.wts, ex_rk1, d_ys1, d_p1, false, nullptr, 2);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got_X1(h_X.size()), got_p0(M * kH), got_p1(M * kH);
        CUDA_CHECK(cudaMemcpy(got_X1.data(), d_X1, got_X1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_p0.data(), d_p0, got_p0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_p1.data(), d_p1, got_p1.size() * sizeof(float), cudaMemcpyDeviceToHost));

        float max_diff = 0.0f, max_mag = 0.0f;
        for (int t = 0; t < M; ++t) {
            for (int s = 0; s < kS; ++s) {
                for (int d = 0; d < kH; ++d) {
                    const float ref = got_X1[(t * kS + s) * kH + d];
                    const float tp2_x = h_inj[t * kS + s] * (got_p0[t * kH + d] + got_p1[t * kH + d]);
                    max_diff = std::max(max_diff, std::fabs(ref - tp2_x));
                    max_mag  = std::max(max_mag, std::fabs(ref));
                }
            }
        }
        const float rel = max_mag > 0.0f ? max_diff / max_mag : max_diff;
        std::cout << "  MoE decode M=" << M << " TP2 vs TP1 (max_diff=" << max_diff
                  << ", max_mag=" << max_mag << ", rel=" << rel << ")\n";
        require(rel < 1e-5f, "MoE decode TP2 vs TP1 parity mismatch");

        cudaFree(d_x); cudaFree(d_rl); cudaFree(d_ys); cudaFree(d_ys0); cudaFree(d_ys1);
        cudaFree(d_inj); cudaFree(d_X1); cudaFree(d_p0); cudaFree(d_p1); cudaFree(d_ws);
    }

    // Prefill T=64 parity
    {
        constexpr int T = 64;
        std::vector<__nv_bfloat16> h_x(T * kH);
        std::vector<float> h_rl(T * kRld, -1e9f), h_ys0(T * kH), h_ys1(T * kH), h_ys(T * kH);
        std::vector<float> h_inj(T * kS);
        for (auto& v : h_x) v = __float2bfloat16(fdist(rng));
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < kActive; ++e) h_rl[t * kRld + e] = fdist(rng) * 3.0f;
            h_rl[t * kRld + kE] = 0.0f;
        }
        for (int i = 0; i < T * kH; ++i) {
            h_ys0[i] = fdist(rng);
            h_ys1[i] = fdist(rng);
            h_ys[i]  = h_ys0[i] + h_ys1[i];
        }
        for (float& v : h_inj) v = fdist(rng);

        __nv_bfloat16* d_x = nullptr;
        float *d_rl = nullptr, *d_ys = nullptr, *d_ys0 = nullptr, *d_ys1 = nullptr;
        float *d_inj = nullptr, *d_X1 = nullptr, *d_p0 = nullptr, *d_p1 = nullptr;
        void* d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_rl, h_rl.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ys, h_ys.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ys0, h_ys0.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ys1, h_ys1.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_X1, T * kS * kH * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_p0, T * kH * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_p1, T * kH * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ws, moe_prefill_workspace_bytes(T)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rl, h_rl.data(), h_rl.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ys, h_ys.data(), h_ys.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ys0, h_ys0.data(), h_ys0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ys1, h_ys1.data(), h_ys1.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_X1, 0, T * kS * kH * sizeof(float)));

        MoePrefillWorkspace pws = make_moe_prefill_workspace(d_ws, T);
        moe_prefill(d_x, d_rl, kRld, T, ex_tp1, d_ys, d_inj, d_X1, pws, nullptr, 1, nullptr);
        moe_prefill(d_x, d_rl, kRld, T, ex_rk0, d_ys0, d_inj, d_X1, pws, nullptr, 2, d_p0);
        moe_prefill(d_x, d_rl, kRld, T, ex_rk1, d_ys1, d_inj, d_X1, pws, nullptr, 2, d_p1);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got_X1(T * kS * kH), got_p0(T * kH), got_p1(T * kH);
        CUDA_CHECK(cudaMemcpy(got_X1.data(), d_X1, got_X1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_p0.data(), d_p0, got_p0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_p1.data(), d_p1, got_p1.size() * sizeof(float), cudaMemcpyDeviceToHost));

        float max_diff = 0.0f, max_mag = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < kS; ++s) {
                for (int d = 0; d < kH; ++d) {
                    const float ref = got_X1[(t * kS + s) * kH + d];
                    const float tp2_x = h_inj[t * kS + s] * (got_p0[t * kH + d] + got_p1[t * kH + d]);
                    max_diff = std::max(max_diff, std::fabs(ref - tp2_x));
                    max_mag  = std::max(max_mag, std::fabs(ref));
                }
            }
        }
        const float rel = max_mag > 0.0f ? max_diff / max_mag : max_diff;
        std::cout << "  MoE prefill T=64 TP2 vs TP1 (max_diff=" << max_diff
                  << ", max_mag=" << max_mag << ", rel=" << rel << ")\n";
        // moe_prefill stores per-expert down output in BF16 (1 ULP ~ 0.0039), so partial BF16 rounding is ~0.003.
        require(rel < 5e-3f, "MoE prefill TP2 vs TP1 parity mismatch");

        cudaFree(d_x); cudaFree(d_rl); cudaFree(d_ys); cudaFree(d_ys0); cudaFree(d_ys1);
        cudaFree(d_inj); cudaFree(d_X1); cudaFree(d_p0); cudaFree(d_p1); cudaFree(d_ws);
    }

    free_experts(ex_tp1);
    free_experts(ex_rk0);
    free_experts(ex_rk1);
}

// ---------------------------------------------------------------------------------------------
// 3. Sharded GDN TP2 vs TP1 parity (prefill T=128 + decode T=1)
void test_gdn_tp2_parity() {
    using D1 = gdn_dims::Sharded<1>;
    using D2 = gdn_dims::Sharded<2>;
    constexpr int T = 128;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);

    std::vector<__nv_bfloat16> h_qkvz1(T * D1::kQkvzLd);
    std::vector<float> h_ab1(T * D1::kAbLd), h_convw1(D1::kConvChannels * 4);
    std::vector<float> h_alog1(D1::kValueHeads), h_dt1(D1::kValueHeads), h_nw(D1::kHeadDim);
    for (auto& v : h_qkvz1) v = __float2bfloat16(fdist(rng));
    for (float& v : h_ab1) v = fdist(rng);
    for (float& v : h_convw1) v = fdist(rng);
    for (float& v : h_alog1) v = -2.0f + fdist(rng);
    for (float& v : h_dt1) v = fdist(rng);
    for (float& v : h_nw) v = 1.0f + fdist(rng);

    // Slice into rank 0 and rank 1
    std::array<std::vector<__nv_bfloat16>, 2> h_qkvz2;
    std::array<std::vector<float>, 2> h_ab2, h_convw2, h_alog2, h_dt2;
    for (int rk = 0; rk < 2; ++rk) {
        h_qkvz2[rk].resize(T * D2::kQkvzLd);
        h_ab2[rk].resize(T * D2::kAbLd);
        h_convw2[rk].resize(D2::kConvChannels * 4);
        h_alog2[rk].resize(D2::kValueHeads);
        h_dt2[rk].resize(D2::kValueHeads);
        for (int t = 0; t < T; ++t) {
            const auto* src = &h_qkvz1[t * D1::kQkvzLd];
            auto* dst = &h_qkvz2[rk][t * D2::kQkvzLd];
            // Q(1024), K(1024), V(2048), Z(2048)
            std::memcpy(dst, src + rk * D2::kKeyDim, D2::kKeyDim * sizeof(__nv_bfloat16));
            std::memcpy(dst + D2::kKeyDim, src + D1::kKeyDim + rk * D2::kKeyDim, D2::kKeyDim * sizeof(__nv_bfloat16));
            std::memcpy(dst + 2 * D2::kKeyDim, src + 2 * D1::kKeyDim + rk * D2::kValueDim, D2::kValueDim * sizeof(__nv_bfloat16));
            std::memcpy(dst + D2::kConvChannels, src + D1::kConvChannels + rk * D2::kValueDim, D2::kValueDim * sizeof(__nv_bfloat16));

            const float* asrc = &h_ab1[t * D1::kAbLd];
            float* adst = &h_ab2[rk][t * D2::kAbLd];
            std::memcpy(adst, asrc + rk * D2::kValueHeads, D2::kValueHeads * sizeof(float));
            std::memcpy(adst + D2::kValueHeads, asrc + D1::kValueHeads + rk * D2::kValueHeads, D2::kValueHeads * sizeof(float));
        }
        // conv_w: Q(1024), K(1024), V(2048) x 4
        std::memcpy(&h_convw2[rk][0], &h_convw1[rk * D2::kKeyDim * 4], D2::kKeyDim * 4 * sizeof(float));
        std::memcpy(&h_convw2[rk][D2::kKeyDim * 4], &h_convw1[(D1::kKeyDim + rk * D2::kKeyDim) * 4], D2::kKeyDim * 4 * sizeof(float));
        std::memcpy(&h_convw2[rk][2 * D2::kKeyDim * 4], &h_convw1[(2 * D1::kKeyDim + rk * D2::kValueDim) * 4], D2::kValueDim * 4 * sizeof(float));
        std::memcpy(h_alog2[rk].data(), &h_alog1[rk * D2::kValueHeads], D2::kValueHeads * sizeof(float));
        std::memcpy(h_dt2[rk].data(), &h_dt1[rk * D2::kValueHeads], D2::kValueHeads * sizeof(float));
    }

    auto run_gdn = [&](int tp, const std::vector<__nv_bfloat16>& qkvz, const std::vector<float>& ab,
                       const std::vector<float>& convw, const std::vector<float>& alog,
                       const std::vector<float>& dt) {
        const int vdim   = D1::kValueDim / tp;
        const int vheads = D1::kValueHeads / tp;
        const int cch    = D1::kConvChannels / tp;
        const int qld    = D1::kQkvzLd / tp;
        __nv_bfloat16 *d_qkvz, *d_conv_out, *d_core, *d_out, *d_cs;
        float *d_ab, *d_cw, *d_al, *d_dt, *d_nw, *d_g, *d_b, *d_rs;
        void* d_ws = nullptr;
        const std::size_t ws_bytes = gdn_prefill_workspace_bytes(T, tp);
        CUDA_CHECK(cudaMalloc(&d_qkvz, qkvz.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_conv_out, T * cch * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_core, T * vdim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out, T * vdim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_cs, D1::kConvHistory * cch * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ab, ab.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cw, convw.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_al, alog.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dt, dt.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_g, T * vheads * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b, T * vheads * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rs, std::size_t(vheads) * 128 * 128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ws, std::max<std::size_t>(ws_bytes, 256)));
        CUDA_CHECK(cudaMemcpy(d_qkvz, qkvz.data(), qkvz.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ab, ab.data(), ab.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cw, convw.data(), convw.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_al, alog.data(), alog.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt, dt.data(), dt.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_cs, 0, D1::kConvHistory * cch * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_rs, 0, std::size_t(vheads) * 128 * 128 * sizeof(float)));

        gdn_conv_prefill(d_qkvz, d_cw, d_cs, d_cs, d_conv_out, T, nullptr, tp);
        gdn_gating(d_ab, d_al, d_dt, d_g, d_b, T, nullptr, tp);
        gdn_prefill(d_conv_out, d_g, d_b, d_rs, d_rs, d_core, T, d_ws, ws_bytes, nullptr, tp);
        gdn_out_norm(d_core, d_qkvz + cch, qld, d_nw, d_out, T, nullptr, tp);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> out(T * vdim);
        CUDA_CHECK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        cudaFree(d_qkvz); cudaFree(d_conv_out); cudaFree(d_core); cudaFree(d_out); cudaFree(d_cs);
        cudaFree(d_ab); cudaFree(d_cw); cudaFree(d_al); cudaFree(d_dt); cudaFree(d_nw);
        cudaFree(d_g); cudaFree(d_b); cudaFree(d_rs); cudaFree(d_ws);
        return out;
    };

    CUDA_CHECK(cudaSetDevice(0));
    auto out1  = run_gdn(1, h_qkvz1, h_ab1, h_convw1, h_alog1, h_dt1);
    auto out20 = run_gdn(2, h_qkvz2[0], h_ab2[0], h_convw2[0], h_alog2[0], h_dt2[0]);
    auto out21 = run_gdn(2, h_qkvz2[1], h_ab2[1], h_convw2[1], h_alog2[1], h_dt2[1]);

    float max_diff = 0.0f;
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < D2::kValueDim; ++d) {
            max_diff = std::max(max_diff, std::fabs(__bfloat162float(out1[t * D1::kValueDim + d]) -
                                                    __bfloat162float(out20[t * D2::kValueDim + d])));
            max_diff = std::max(max_diff, std::fabs(__bfloat162float(out1[t * D1::kValueDim + D2::kValueDim + d]) -
                                                    __bfloat162float(out21[t * D2::kValueDim + d])));
        }
    }
    require(max_diff < 1e-4f, "GDN TP2 vs TP1 parity mismatch");
    std::cout << "  GDN prefill T=" << T << " TP2 vs TP1 ok (max_diff=" << max_diff << ")\n";
}

// ---------------------------------------------------------------------------------------------
// 4. Sharded QSA TP2 vs TP1 parity across K8V8, K8V4, BF16
void test_qsa_tp2_parity() {
    constexpr int T    = 64;
    constexpr int kCap = 128;
    constexpr int kQkv1 = 9216;
    constexpr int kQkv2 = 4608;

    std::mt19937 rng(999);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);

    std::vector<__nv_bfloat16> h_qkv1(T * kQkv1);
    std::vector<float> h_qn(256), h_kn(256);
    std::vector<int32_t> h_pos(T);
    for (auto& v : h_qkv1) v = __float2bfloat16(fdist(rng));
    for (float& v : h_qn) v = 1.0f + fdist(rng);
    for (float& v : h_kn) v = 1.0f + fdist(rng);
    for (int t = 0; t < T; ++t) h_pos[t] = t;

    std::array<std::vector<__nv_bfloat16>, 2> h_qkv2;
    for (int rk = 0; rk < 2; ++rk) {
        h_qkv2[rk].resize(T * kQkv2);
        for (int t = 0; t < T; ++t) {
            const auto* src = &h_qkv1[t * kQkv1];
            auto* dst = &h_qkv2[rk][t * kQkv2];
            // 8 Q+gate heads (4096) | 1 K head (256) | 1 V head (256)
            std::memcpy(dst, src + rk * 4096, 4096 * sizeof(__nv_bfloat16));
            std::memcpy(dst + 4096, src + 8192 + rk * 256, 256 * sizeof(__nv_bfloat16));
            std::memcpy(dst + 4352, src + 8704 + rk * 256, 256 * sizeof(__nv_bfloat16));
        }
    }

    auto run_qsa = [&](QsaKvFormat fmt, int tp, const std::vector<__nv_bfloat16>& qkv) {
        const int qheads  = 16 / tp;
        const int kvheads = 2 / tp;
        const std::size_t kv_bytes = qsa_kv_layer_bytes(fmt, kCap, tp);
        const std::size_t ws_bytes = qsa_attention_workspace_bytes(T, tp);
        void *d_kv = nullptr, *d_ws = nullptr;
        __nv_bfloat16 *d_qkv, *d_q, *d_k, *d_out;
        float *d_qn, *d_kn;
        int32_t *d_pos, *d_sel, *d_cnt;
        CUDA_CHECK(cudaMalloc(&d_kv, kv_bytes));
        CUDA_CHECK(cudaMalloc(&d_ws, std::max<std::size_t>(ws_bytes, 256)));
        CUDA_CHECK(cudaMalloc(&d_qkv, qkv.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_q, T * qheads * 256 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_k, T * kvheads * 256 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out, T * qheads * 256 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_qn, 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kn, 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pos, T * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sel, T * 512 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_cnt, T * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_qkv, qkv.data(), qkv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qn, h_qn.data(), 256 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), 256 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_sel, 0, T * 512 * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_cnt, 0, T * sizeof(int32_t)));

        QsaKvCache cache = qsa_kv_cache_view(fmt, d_kv, kCap, tp);
        qsa_qk_norm_rope_kv_append(cache, d_qkv, d_qn, d_kn, d_pos, T, d_q, d_k, nullptr);
        qsa_attention(cache, d_q, d_qkv, d_pos, d_sel, d_cnt, T, d_ws, ws_bytes, d_out, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> out(T * qheads * 256);
        CUDA_CHECK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        cudaFree(d_kv); cudaFree(d_ws); cudaFree(d_qkv); cudaFree(d_q); cudaFree(d_k); cudaFree(d_out);
        cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_pos); cudaFree(d_sel); cudaFree(d_cnt);
        return out;
    };

    CUDA_CHECK(cudaSetDevice(0));
    for (QsaKvFormat fmt : {QsaKvFormat::K8V8, QsaKvFormat::K8V4, QsaKvFormat::BF16}) {
        auto out1  = run_qsa(fmt, 1, h_qkv1);
        auto out20 = run_qsa(fmt, 2, h_qkv2[0]);
        auto out21 = run_qsa(fmt, 2, h_qkv2[1]);

        float max_diff = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < 2048; ++d) {
                max_diff = std::max(max_diff, std::fabs(__bfloat162float(out1[t * 4096 + d]) -
                                                        __bfloat162float(out20[t * 2048 + d])));
                max_diff = std::max(max_diff, std::fabs(__bfloat162float(out1[t * 4096 + 2048 + d]) -
                                                        __bfloat162float(out21[t * 2048 + d])));
            }
        }
        require(max_diff == 0.0f, "QSA TP2 vs TP1 parity mismatch");
        std::cout << "  QSA fmt=" << int(fmt) << " T=" << T << " TP2 vs TP1 bit-exact ok\n";
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// 5. Distributed TP2 logit argmax & top-20 sampling/speculative parity against full-vocab reference
void test_tp2_distributed_logits() {
    using namespace qwengine::model;
    constexpr int kHalf = dims::kVocab / 2;
    constexpr int kV    = dims::kVocab;
    constexpr int kT    = 8;

    P2pComm comm({0, 1}, 64);
    cudaStream_t s0 = nullptr, s1 = nullptr;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> fdist(-8.0f, 8.0f);
    std::vector<float> h_full(std::size_t(kT) * kV);
    for (float& v : h_full) v = fdist(rng);

    // Plant tricky peaks across both shards and an exact tie across the shard boundary!
    h_full[0 * kV + (kHalf - 1)] = 15.0f;  // exact tie with kHalf -> lower id (kHalf - 1) must win
    h_full[0 * kV + kHalf]       = 15.0f;
    h_full[1 * kV + (kHalf + 7)] = 16.5f;  // clear upper-shard winner
    h_full[2 * kV + 1234]        = 14.25f; // clear lower-shard winner
    h_full[3 * kV + (kV - 1)]    = 17.0f;  // last vocab id winner
    // Also plant close top-20 cluster split across both shards for every row
    for (int r = 0; r < kT; ++r) {
        for (int j = 0; j < 12; ++j) {
            h_full[std::size_t(r) * kV + 100 + j * 13]        = 10.0f + float(j) * 0.25f;
            h_full[std::size_t(r) * kV + kHalf + 200 + j * 17] = 10.1f + float(j) * 0.25f;
        }
    }

    std::vector<float> h_lo(std::size_t(kT) * kHalf), h_hi(std::size_t(kT) * kHalf);
    for (int r = 0; r < kT; ++r) {
        std::memcpy(&h_lo[std::size_t(r) * kHalf], &h_full[std::size_t(r) * kV],
                    std::size_t(kHalf) * sizeof(float));
        std::memcpy(&h_hi[std::size_t(r) * kHalf], &h_full[std::size_t(r) * kV + kHalf],
                    std::size_t(kHalf) * sizeof(float));
    }

    float *d_full0 = nullptr, *d_lo0 = nullptr, *d_hi1 = nullptr;
    void *d_sws0 = nullptr, *d_aws0 = nullptr, *d_sws1 = nullptr, *d_aws1 = nullptr;
    const std::size_t sws_bytes = sampling_workspace_bytes(kV, kT);
    const std::size_t aws_bytes = speculative_accept_workspace_bytes(kV, kT - 1);

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&d_full0, h_full.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lo0, h_lo.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sws0, sws_bytes));
    CUDA_CHECK(cudaMalloc(&d_aws0, aws_bytes));
    CUDA_CHECK(cudaMemcpy(d_full0, h_full.data(), h_full.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lo0, h_lo.data(), h_lo.size() * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaMalloc(&d_hi1, h_hi.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sws1, sws_bytes));
    CUDA_CHECK(cudaMalloc(&d_aws1, aws_bytes));
    CUDA_CHECK(cudaMemcpy(d_hi1, h_hi.data(), h_hi.size() * sizeof(float), cudaMemcpyHostToDevice));

    // --- 5a. Raw greedy T=1 & T=8 (+ 20x dual CUDA Graph replay) ---
    StepInDev h_in{};
    h_in.k      = kT - 1;
    h_in.length = 100;
    for (int i = 0; i < kT; ++i) h_in.positions[i] = 100 + i;
    h_in.drafts[0] = kHalf - 1; // matches row 0 exact tie winner
    h_in.drafts[1] = kHalf + 7; // matches row 1 upper-shard winner
    h_in.drafts[2] = 99999;     // mismatch at row 2 -> accepted = 2, terminal = 1234

    StepInDev* d_in0 = nullptr;
    StepOutDev *d_out_ref = nullptr, *d_out_tp2 = nullptr;
    StepScratch *d_scr0 = nullptr, *d_scr1 = nullptr;
    GdnStepControl *d_gdn_ref = nullptr, *d_gdn_tp2 = nullptr;
    SamplingConfig* d_cfg_raw = nullptr;

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&d_in0, sizeof(StepInDev)));
    CUDA_CHECK(cudaMalloc(&d_out_ref, sizeof(StepOutDev)));
    CUDA_CHECK(cudaMalloc(&d_out_tp2, sizeof(StepOutDev)));
    CUDA_CHECK(cudaMalloc(&d_scr0, sizeof(StepScratch)));
    CUDA_CHECK(cudaMalloc(&d_gdn_ref, sizeof(GdnStepControl)));
    CUDA_CHECK(cudaMalloc(&d_gdn_tp2, sizeof(GdnStepControl)));
    CUDA_CHECK(cudaMalloc(&d_cfg_raw, sizeof(SamplingConfig)));
    CUDA_CHECK(cudaMemcpy(d_in0, &h_in, sizeof(StepInDev), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out_ref, 0, sizeof(StepOutDev)));
    CUDA_CHECK(cudaMemset(d_out_tp2, 0, sizeof(StepOutDev)));
    CUDA_CHECK(cudaMemset(d_scr0, 0, sizeof(StepScratch)));
    CUDA_CHECK(cudaMemset(d_gdn_ref, 0, sizeof(GdnStepControl)));
    CUDA_CHECK(cudaMemset(d_gdn_tp2, 0, sizeof(GdnStepControl)));
    SamplingConfig raw_cfg{};
    CUDA_CHECK(cudaMemcpy(d_cfg_raw, &raw_cfg, sizeof(SamplingConfig), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaMalloc(&d_scr1, sizeof(StepScratch)));
    CUDA_CHECK(cudaMemset(d_scr1, 0, sizeof(StepScratch)));

    // T=1 raw greedy
    CUDA_CHECK(cudaSetDevice(0));
    step_greedy_decode_1(d_full0, kV, d_in0, d_out_ref, d_scr0, d_cfg_raw, false, s0);
    CUDA_CHECK(cudaStreamSynchronize(s0));
    CUDA_CHECK(cudaSetDevice(1));
    step_greedy_shard_argmax_push(d_hi1, 1, kHalf, kHalf, d_scr1, comm.logit_topk_recv(0),
                                  comm.logit_topk_flag(0), comm.logit_topk_seq(1), s1);
    CUDA_CHECK(cudaSetDevice(0));
    step_greedy_decode_1_tp2(d_lo0, kHalf, d_in0, d_out_tp2, d_scr0, d_cfg_raw, false,
                             comm.logit_topk_recv(0), comm.logit_topk_flag(0),
                             comm.logit_topk_seq(0), s0);
    CUDA_CHECK(cudaStreamSynchronize(s0));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamSynchronize(s1));

    StepOutDev h_out_ref{}, h_out_tp2{};
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpy(&h_out_ref, d_out_ref, sizeof(StepOutDev), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_out_tp2, d_out_tp2, sizeof(StepOutDev), cudaMemcpyDeviceToHost));
    require(h_out_ref.licensed[0] == kHalf - 1, "T=1 tie-break expected kHalf - 1");
    require(std::memcmp(&h_out_ref, &h_out_tp2, sizeof(StepOutDev)) == 0,
            "TP2 greedy_decode_1 mismatch vs full-vocab reference");

    // T=8 raw greedy verify + 20x dual CUDA Graph replay
    step_greedy_verify_accept(d_full0, kT, kV, d_in0, d_out_ref, d_scr0, d_gdn_ref, d_cfg_raw,
                              false, s0);
    CUDA_CHECK(cudaStreamSynchronize(s0));

    cudaGraph_t g0 = nullptr, g1 = nullptr;
    cudaGraphExec_t ge0 = nullptr, ge1 = nullptr;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeRelaxed));
    step_greedy_verify_accept_tp2(d_lo0, kT, kHalf, d_in0, d_out_tp2, d_scr0, d_gdn_tp2, d_cfg_raw,
                                  false, comm.logit_topk_recv(0), comm.logit_topk_flag(0),
                                  comm.logit_topk_seq(0), s0);
    CUDA_CHECK(cudaStreamEndCapture(s0, &g0));
    CUDA_CHECK(cudaGraphInstantiate(&ge0, g0, nullptr, nullptr, 0));

    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed));
    step_greedy_shard_argmax_push(d_hi1, kT, kHalf, kHalf, d_scr1, comm.logit_topk_recv(0),
                                  comm.logit_topk_flag(0), comm.logit_topk_seq(1), s1);
    CUDA_CHECK(cudaStreamEndCapture(s1, &g1));
    CUDA_CHECK(cudaGraphInstantiate(&ge1, g1, nullptr, nullptr, 0));

    for (int it = 0; it < 20; ++it) {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaGraphLaunch(ge0, s0));
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaGraphLaunch(ge1, s1));
    }
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamSynchronize(s0));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamSynchronize(s1));

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpy(&h_out_ref, d_out_ref, sizeof(StepOutDev), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_out_tp2, d_out_tp2, sizeof(StepOutDev), cudaMemcpyDeviceToHost));
    require(h_out_ref.accepted == 2 && h_out_ref.anchor == 1234,
            "T=8 greedy verify expected accepted=2 anchor=1234");
    require(std::memcmp(&h_out_ref, &h_out_tp2, sizeof(StepOutDev)) == 0,
            "TP2 greedy_verify_accept (CUDA Graph x20) mismatch vs full-vocab reference");
    cudaGraphExecDestroy(ge0); cudaGraphDestroy(g0);
    CUDA_CHECK(cudaSetDevice(1));
    cudaGraphExecDestroy(ge1); cudaGraphDestroy(g1);

    // --- 5b. Sampled + penalized heterogeneous sample_batched (B=4) & speculative_accept (T=8) ---
    constexpr int kB = 4;
    std::vector<int32_t> h_counts(std::size_t(kB) * kV, 0);
    h_counts[1 * kV + (kHalf + 7)] = 3; // penalize upper-shard winner on slot 1
    h_counts[2 * kV + 1234]        = 4; // penalize lower-shard winner on slot 2
    h_counts[2 * kV + (kHalf + 200 + 11 * 17)] = 2;

    int32_t *d_cnt_ref = nullptr, *d_cnt0 = nullptr, *d_cnt1 = nullptr;
    SamplingConfig *d_cfgs_ref = nullptr, *d_cfgs0 = nullptr, *d_cfgs1 = nullptr;
    int32_t *d_slots0 = nullptr, *d_slots1 = nullptr, *d_pos0 = nullptr;
    int32_t *d_out_bref = nullptr, *d_out_btp2 = nullptr;

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&d_cnt_ref, h_counts.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt0, h_counts.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cfgs_ref, kB * sizeof(SamplingConfig)));
    CUDA_CHECK(cudaMalloc(&d_cfgs0, kB * sizeof(SamplingConfig)));
    CUDA_CHECK(cudaMalloc(&d_slots0, kB * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos0, kB * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_bref, kB * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_btp2, kB * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_cnt_ref, h_counts.data(), h_counts.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cnt0, h_counts.data(), h_counts.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaMalloc(&d_cnt1, h_counts.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cfgs1, kB * sizeof(SamplingConfig)));
    CUDA_CHECK(cudaMalloc(&d_slots1, kB * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_cnt1, h_counts.data(), h_counts.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::array<SamplingConfig, kB> cfgs_ref{}, cfgs0{}, cfgs1{};
    // slot 0: raw greedy; slot 1: penalized greedy; slot 2: stochastic + penalties; slot 3: stochastic top_k=5
    cfgs_ref[0] = {0.0f, 20, 1.0f, 0.0f, 0.0f, 0.0f, 11ull, d_cnt_ref + 0 * kV};
    cfgs_ref[1] = {0.0f, 20, 1.0f, 0.0f, 2.0f, 1.5f, 22ull, d_cnt_ref + 1 * kV};
    cfgs_ref[2] = {0.8f, 20, 0.9f, 0.05f, 1.0f, 0.5f, 33ull, d_cnt_ref + 2 * kV};
    cfgs_ref[3] = {1.1f, 5, 0.95f, 0.0f, 0.0f, 0.0f, 44ull, d_cnt_ref + 3 * kV};
    for (int i = 0; i < kB; ++i) {
        cfgs0[i] = cfgs_ref[i]; cfgs0[i].token_counts = d_cnt0 + i * kV;
        cfgs1[i] = cfgs_ref[i]; cfgs1[i].token_counts = d_cnt1 + i * kV;
    }
    int32_t h_slots[kB] = {0, 1, 2, 3};
    int32_t h_pos[kB]   = {50, 60, 70, 80};
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpy(d_cfgs_ref, cfgs_ref.data(), kB * sizeof(SamplingConfig), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cfgs0, cfgs0.data(), kB * sizeof(SamplingConfig), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots0, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos0, h_pos, sizeof(h_pos), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaMemcpy(d_cfgs1, cfgs1.data(), kB * sizeof(SamplingConfig), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots1, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaSetDevice(0));
    sample_batched(d_full0, kB, kV, d_cfgs_ref, d_slots0, d_pos0, kSamplePurposeDecode,
                   d_out_bref, d_sws0, sws_bytes, s0);
    CUDA_CHECK(cudaStreamSynchronize(s0));

    CUDA_CHECK(cudaSetDevice(1));
    sample_shard_topk_push(d_hi1, kB, kHalf, kHalf, kV, d_cfgs1, d_slots1, nullptr, nullptr, 0,
                           d_sws1, sws_bytes, comm.logit_topk_recv(0), comm.logit_topk_flag(0),
                           comm.logit_topk_seq(1), s1);
    CUDA_CHECK(cudaSetDevice(0));
    sample_batched_tp2(d_lo0, kB, kHalf, kV, d_cfgs0, d_slots0, d_pos0, kSamplePurposeDecode,
                       d_out_btp2, d_sws0, sws_bytes, comm.logit_topk_recv(0),
                       comm.logit_topk_flag(0), comm.logit_topk_seq(0), s0);
    CUDA_CHECK(cudaStreamSynchronize(s0));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamSynchronize(s1));

    int32_t got_bref[kB]{}, got_btp2[kB]{};
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpy(got_bref, d_out_bref, sizeof(got_bref), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_btp2, d_out_btp2, sizeof(got_btp2), cudaMemcpyDeviceToHost));
    for (int b = 0; b < kB; ++b) {
        require(got_bref[b] == got_btp2[b], "TP2 sample_batched_tp2 mismatch vs full-vocab reference");
    }

    // --- 5c. Stochastic + penalized speculative_accept (T=8) ---
    int32_t *d_drafts0 = nullptr, *d_drafts1 = nullptr, *d_ext0 = nullptr, *d_ext1 = nullptr;
    int32_t *d_len_ref = nullptr, *d_len_tp2 = nullptr, *d_anc_ref = nullptr, *d_anc_tp2 = nullptr;
    int32_t *d_lic_ref = nullptr, *d_lic_tp2 = nullptr, *d_cnt_lic_ref = nullptr, *d_cnt_lic_tp2 = nullptr;
    int32_t *d_acc_ref = nullptr, *d_acc_tp2 = nullptr, *d_tgt_ref = nullptr;
    int32_t h_drafts[kT - 1] = {kHalf - 1, kHalf + 7, 1234, kV - 1, 100 + 11 * 13, kHalf + 200 + 11 * 17, 42};
    int32_t h_ext = kT - 1, h_len = 250;

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&d_drafts0, sizeof(h_drafts)));
    CUDA_CHECK(cudaMalloc(&d_ext0, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_len_ref, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_len_tp2, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_anc_ref, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_anc_tp2, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_lic_ref, kT * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_lic_tp2, kT * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt_lic_ref, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt_lic_tp2, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_acc_ref, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_acc_tp2, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tgt_ref, kT * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_drafts0, h_drafts, sizeof(h_drafts), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ext0, &h_ext, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_len_ref, &h_len, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_len_tp2, &h_len, sizeof(int32_t), cudaMemcpyHostToDevice));
    // Reset slot-2 counts identically on ref, rank0, rank1 before speculative_accept
    CUDA_CHECK(cudaMemcpy(d_cnt_ref, h_counts.data(), h_counts.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cnt0, h_counts.data(), h_counts.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaMalloc(&d_drafts1, sizeof(h_drafts)));
    CUDA_CHECK(cudaMalloc(&d_ext1, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_drafts1, h_drafts, sizeof(h_drafts), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ext1, &h_ext, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cnt1, h_counts.data(), h_counts.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaSetDevice(0));
    speculative_accept(d_tgt_ref, d_full0, d_drafts0, d_ext0, kT - 1, kV, d_cfgs_ref + 2,
                       d_len_ref, d_anc_ref, d_lic_ref, d_cnt_lic_ref, d_acc_ref, d_aws0, aws_bytes,
                       s0);
    CUDA_CHECK(cudaStreamSynchronize(s0));

    CUDA_CHECK(cudaSetDevice(1));
    sample_shard_topk_push(d_hi1, kT, kHalf, kHalf, kV, d_cfgs1 + 2, nullptr, d_drafts1, d_ext1,
                           kT - 1, d_aws1, aws_bytes, comm.logit_topk_recv(0),
                           comm.logit_topk_flag(0), comm.logit_topk_seq(1), s1);
    CUDA_CHECK(cudaSetDevice(0));
    speculative_accept_tp2(d_lo0, d_drafts0, d_ext0, kT - 1, kHalf, kV, d_cfgs0 + 2, d_len_tp2,
                           d_anc_tp2, d_lic_tp2, d_cnt_lic_tp2, d_acc_tp2, d_aws0, aws_bytes,
                           comm.logit_topk_recv(0), comm.logit_topk_flag(0),
                           comm.logit_topk_seq(0), s0);
    CUDA_CHECK(cudaStreamSynchronize(s0));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamSynchronize(s1));

    int32_t len_r = 0, len_t = 0, anc_r = 0, anc_t = 0, n_r = 0, n_t = 0, acc_r = 0, acc_t = 0;
    int32_t lic_r[kT]{}, lic_t[kT]{};
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpy(&len_r, d_len_ref, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&len_t, d_len_tp2, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&anc_r, d_anc_ref, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&anc_t, d_anc_tp2, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&n_r, d_cnt_lic_ref, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&n_t, d_cnt_lic_tp2, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&acc_r, d_acc_ref, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&acc_t, d_acc_tp2, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(lic_r, d_lic_ref, sizeof(lic_r), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(lic_t, d_lic_tp2, sizeof(lic_t), cudaMemcpyDeviceToHost));
    require(len_r == len_t && anc_r == anc_t && n_r == n_t && acc_r == acc_t &&
                std::memcmp(lic_r, lic_t, sizeof(lic_r)) == 0,
            "TP2 speculative_accept_tp2 mismatch vs full-vocab reference");

    // Cleanup
    CUDA_CHECK(cudaSetDevice(0));
    cudaFree(d_full0); cudaFree(d_lo0); cudaFree(d_sws0); cudaFree(d_aws0);
    cudaFree(d_in0); cudaFree(d_out_ref); cudaFree(d_out_tp2); cudaFree(d_scr0);
    cudaFree(d_gdn_ref); cudaFree(d_gdn_tp2); cudaFree(d_cfg_raw);
    cudaFree(d_cnt_ref); cudaFree(d_cnt0); cudaFree(d_cfgs_ref); cudaFree(d_cfgs0);
    cudaFree(d_slots0); cudaFree(d_pos0); cudaFree(d_out_bref); cudaFree(d_out_btp2);
    cudaFree(d_drafts0); cudaFree(d_ext0); cudaFree(d_len_ref); cudaFree(d_len_tp2);
    cudaFree(d_anc_ref); cudaFree(d_anc_tp2); cudaFree(d_lic_ref); cudaFree(d_lic_tp2);
    cudaFree(d_cnt_lic_ref); cudaFree(d_cnt_lic_tp2); cudaFree(d_acc_ref); cudaFree(d_acc_tp2);
    cudaFree(d_tgt_ref);
    cudaStreamDestroy(s0);

    CUDA_CHECK(cudaSetDevice(1));
    cudaFree(d_hi1); cudaFree(d_sws1); cudaFree(d_aws1); cudaFree(d_scr1);
    cudaFree(d_cnt1); cudaFree(d_cfgs1); cudaFree(d_slots1);
    cudaFree(d_drafts1); cudaFree(d_ext1);
    cudaStreamDestroy(s1);
    CUDA_CHECK(cudaSetDevice(0));

    std::cout << "  TP2 distributed logits (greedy T=1/T=8 Graph x20 + batched B=4 + speculative T=8) bit-exact ok\n";
}

int main() {
    std::cout << "Running TP2 kernel & P2P tests...\n";
    if (has_two_p2p_gpus()) {
        test_p2p_comm();
        test_tp2_distributed_logits();
    } else {
        std::cout << "  [skip] P2pComm & distributed logit tests require >= 2 peer-accessible GPUs\n";
    }
    test_moe_tp2_parity();
    test_gdn_tp2_parity();
    test_qsa_tp2_parity();
    std::cout << "All TP2 tests passed.\n";
    return 0;
}
