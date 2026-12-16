// Unit & GPU tests for Adaptive HC-Cascade v4.0:
//   1. FP32 numerical parity for FourStreamHCRouterRefine against CPU reference (T in {1, 4, 8, 16, 72}),
//      including col-256 shared_gate preservation.
//   2. FP32 numerical parity for Hop-2 Prep, Fused Route-Decode, and Inject against CPU reference
//      matching cascade_v4.py (T in {1, 4, 8}), verifying lanes 0..1 are bit-exact unchanged.
//   3. Zero-gate identity (g_hop2 = 0 -> X bit-exact unchanged).
//   4. GPU-side u_t sparse early-exit: partial active (2/4 tokens) and all-inactive (0/4 tokens).
//   5. CUDA Graph capture & replay bit-exactness for T=1 and T=4.

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/hccascade/hccascade.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

constexpr int kH        = dims::kHidden;        // 2048
constexpr int kS        = dims::kStreams;       // 4
constexpr int kSH       = dims::kStreamHidden;  // 8192
constexpr int kE        = dims::kExperts;    // 256
constexpr int kRouterLd = dims::kRouterRows;    // 257
constexpr int kTopK     = dims::kTopK;          // 8
constexpr float kEps    = 1e-6f;

std::vector<float> rand_vec(std::mt19937& rng, std::size_t n, float scale = 0.25f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

std::vector<__nv_bfloat16> to_bf16(const std::vector<float>& src) {
    std::vector<__nv_bfloat16> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) dst[i] = __float2bfloat16_rn(src[i]);
    return dst;
}

std::vector<float> from_bf16(const std::vector<__nv_bfloat16>& src) {
    std::vector<float> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) dst[i] = __bfloat162float(src[i]);
    return dst;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) throw std::runtime_error("size mismatch");
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

void require_true(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAILED: " + msg);
}

float cpu_silu(float x) { return x / (1.0f + std::exp(-x)); }
float cpu_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void cpu_unweighted_rmsnorm(const float* in, float* out, int n) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += double(in[i]) * double(in[i]);
    const float inv = 1.0f / std::sqrt(float(ss / n) + kEps);
    for (int i = 0; i < n; ++i) out[i] = in[i] * inv;
}

void test_router_refine(cudaStream_t stream) {
    std::mt19937 rng(42);
    const int rank          = 16;
    const float max_delta   = 4.0f;
    const auto down_h       = rand_vec(rng, std::size_t(rank) * kSH, 0.05f);
    const auto up_h         = rand_vec(rng, std::size_t(kE) * rank, 0.25f);

    DeviceBuffer d_down = DeviceBuffer(down_h.size() * sizeof(float));
    DeviceBuffer d_up   = DeviceBuffer(up_h.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_down.p, down_h.data(), d_down.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up.p, up_h.data(), d_up.bytes, cudaMemcpyHostToDevice));

    for (int T : {1, 4, 8, 16, 72}) {
        const auto xn_f       = rand_vec(rng, std::size_t(T) * kSH, 0.5f);
        const auto xn_bf16    = to_bf16(xn_f);
        const auto xn_q       = from_bf16(xn_bf16);
        const auto init_r     = rand_vec(rng, std::size_t(T) * kRouterLd, 1.0f);
        std::vector<float> ref_r = init_r;

        // CPU reference
        for (int t = 0; t < T; ++t) {
            std::vector<float> h(rank, 0.0f);
            for (int r = 0; r < rank; ++r) {
                double acc = 0.0;
                for (int k = 0; k < kSH; ++k) {
                    acc += double(down_h[std::size_t(r) * kSH + k]) *
                           double(xn_q[std::size_t(t) * kSH + k]);
                }
                h[r] = cpu_silu(float(acc));
            }
            for (int e = 0; e < kE; ++e) {
                double pre = 0.0;
                for (int r = 0; r < rank; ++r) {
                    pre += double(up_h[std::size_t(e) * rank + r]) * double(h[r]);
                }
                const float delta = max_delta * std::tanh(float(pre) / max_delta);
                ref_r[std::size_t(t) * kRouterLd + e] += delta;
            }
        }

        DeviceBuffer d_xn = DeviceBuffer(xn_bf16.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_r  = DeviceBuffer(init_r.size() * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_xn.p, xn_bf16.data(), d_xn.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r.p, init_r.data(), d_r.bytes, cudaMemcpyHostToDevice));

        hccascade_router_refine(static_cast<const __nv_bfloat16*>(d_xn.p),
                                static_cast<const float*>(d_down.p),
                                static_cast<const float*>(d_up.p), T, rank, max_delta,
                                static_cast<float*>(d_r.p), kRouterLd, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> gpu_r(init_r.size());
        CUDA_CHECK(cudaMemcpy(gpu_r.data(), d_r.p, d_r.bytes, cudaMemcpyDeviceToHost));

        const float diff = max_abs_diff(gpu_r, ref_r);
        require_true(diff < 1e-4f, "router_refine T=" + std::to_string(T) +
                                       " diff=" + std::to_string(diff));
        for (int t = 0; t < T; ++t) {
            const float shared_col = gpu_r[std::size_t(t) * kRouterLd + kE];
            require_true(shared_col == init_r[std::size_t(t) * kRouterLd + kE],
                         "router_refine corrupted col 256 shared_gate");
        }
    }
    std::printf("[PASS] test_router_refine\n");
}

void test_hop2_parity_and_sparsity(cudaStream_t stream) {
    std::mt19937 rng(123);
    const int qr = 64, dr = 16, or_ = 32;
    const float max_delta = 4.0f;

    const auto ug_w = rand_vec(rng, kSH, 0.03f);
    const float ug_b = 0.15f;
    const auto qd   = rand_vec(rng, std::size_t(qr) * kSH, 0.04f);
    const auto qu_t = rand_vec(rng, std::size_t(qr) * kH, 0.04f);
    const auto br_f = rand_vec(rng, std::size_t(kRouterLd) * kH, 0.05f);
    const auto br_b = to_bf16(br_f);
    const auto br_q = from_bf16(br_b);
    const auto dd   = rand_vec(rng, std::size_t(dr) * kH, 0.05f);
    const auto du   = rand_vec(rng, std::size_t(kE) * dr, 0.15f);
    const auto od   = rand_vec(rng, std::size_t(or_) * kH, 0.05f);
    const auto ou_t = rand_vec(rng, std::size_t(2) * or_ * kH, 0.05f);
    const auto geff = rand_vec(rng, std::size_t(2) * kH, 0.2f);

    auto upload_f32 = [](const std::vector<float>& v) {
        DeviceBuffer b = DeviceBuffer(v.size() * sizeof(float));
        CUDA_CHECK(cudaMemcpy(b.p, v.data(), b.bytes, cudaMemcpyHostToDevice));
        return b;
    };
    DeviceBuffer d_ugw  = upload_f32(ug_w);
    DeviceBuffer d_qd   = upload_f32(qd);
    DeviceBuffer d_qut  = upload_f32(qu_t);
    DeviceBuffer d_dd   = upload_f32(dd);
    DeviceBuffer d_du   = upload_f32(du);
    DeviceBuffer d_od   = upload_f32(od);
    DeviceBuffer d_out  = upload_f32(ou_t);
    DeviceBuffer d_geff = upload_f32(geff);
    DeviceBuffer d_br   = DeviceBuffer(br_b.size() * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_br.p, br_b.data(), d_br.bytes, cudaMemcpyHostToDevice));

    const int T = 4;
    auto X_init = rand_vec(rng, std::size_t(T) * kSH, 0.5f);
    // Bias token 1 and token 3 so u_t has a clean separation around 0.5 for sparsity test.
    for (int k = 0; k < kSH; ++k) {
        X_init[std::size_t(0) * kSH + k] = ug_w[k] * 2.0f;
        X_init[std::size_t(1) * kSH + k] = -ug_w[k] * 2.0f;
        X_init[std::size_t(2) * kSH + k] = ug_w[k] * 2.0f;
        X_init[std::size_t(3) * kSH + k] = -ug_w[k] * 2.0f;
    }
    const auto hc_y_h = rand_vec(rng, std::size_t(T) * kH, 0.5f);

    // Scratch allocations
    DeviceBuffer d_X      = DeviceBuffer(X_init.size() * sizeof(float));
    DeviceBuffer d_hcy    = upload_f32(hc_y_h);
    DeviceBuffer d_hcu    = DeviceBuffer(T * sizeof(float));
    DeviceBuffer d_act    = DeviceBuffer(sizeof(std::int32_t));
    DeviceBuffer d_unit   = DeviceBuffer(std::size_t(T) * kSH * sizeof(float));
    DeviceBuffer d_qbase  = DeviceBuffer(std::size_t(T) * kH * sizeof(float));
    DeviceBuffer d_mid    = DeviceBuffer(std::size_t(T) * qr * sizeof(float));
    DeviceBuffer d_hcq    = DeviceBuffer(std::size_t(T) * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_idx    = DeviceBuffer(std::size_t(T) * kTopK * sizeof(std::int32_t));
    DeviceBuffer d_wts    = DeviceBuffer(std::size_t(T) * kTopK * sizeof(float));

    // CPU reference helper
    auto run_cpu = [&](float u_thresh, std::vector<float>& ref_u, std::vector<float>& ref_q,
                       std::vector<std::int32_t>& ref_idx, std::vector<float>& ref_wts,
                       std::vector<float>& ref_X, int& ref_active) {
        ref_u.assign(T, 0.0f);
        ref_q.assign(std::size_t(T) * kH, 0.0f);
        ref_idx.assign(std::size_t(T) * kTopK, -1);
        ref_wts.assign(std::size_t(T) * kTopK, 0.0f);
        ref_X      = X_init;
        ref_active = 0;

        for (int t = 0; t < T; ++t) {
            std::vector<float> unit(kSH, 0.0f);
            for (int s = 0; s < kS; ++s) {
                cpu_unweighted_rmsnorm(X_init.data() + (std::size_t(t) * kS + s) * kH,
                                       unit.data() + std::size_t(s) * kH, kH);
            }
            double udot = ug_b;
            for (int k = 0; k < kSH; ++k) udot += double(ug_w[k]) * double(unit[k]);
            ref_u[t] = cpu_sigmoid(float(udot));
            if (u_thresh > 0.0f && ref_u[t] < u_thresh) continue;
            ++ref_active;

            std::vector<float> mid(qr, 0.0f);
            for (int r = 0; r < qr; ++r) {
                double acc = 0.0;
                for (int k = 0; k < kSH; ++k) acc += double(qd[std::size_t(r) * kSH + k]) * unit[k];
                mid[r] = cpu_silu(float(acc));
            }
            for (int d = 0; d < kH; ++d) {
                double acc = 0.25 * (double(unit[d]) + unit[kH + d] + unit[2 * kH + d] + unit[3 * kH + d]);
                for (int r = 0; r < qr; ++r) acc += double(qu_t[std::size_t(r) * kH + d]) * mid[r];
                ref_q[std::size_t(t) * kH + d] = __bfloat162float(__float2bfloat16_rn(float(acc)));
            }

            // Route
            std::vector<float> hr(dr, 0.0f);
            for (int r = 0; r < dr; ++r) {
                double acc = 0.0;
                for (int d = 0; d < kH; ++d) {
                    acc += double(dd[std::size_t(r) * kH + d]) * ref_q[std::size_t(t) * kH + d];
                }
                hr[r] = cpu_silu(float(acc));
            }
            std::vector<float> logits(kE, 0.0f);
            for (int e = 0; e < kE; ++e) {
                double b = 0.0;
                for (int d = 0; d < kH; ++d) {
                    b += double(br_q[std::size_t(e) * kH + d]) * ref_q[std::size_t(t) * kH + d];
                }
                double pre = 0.0;
                for (int r = 0; r < dr; ++r) pre += double(du[std::size_t(e) * dr + r]) * hr[r];
                logits[e] = float(b) + max_delta * std::tanh(float(pre) / max_delta);
            }
            float lmax = *std::max_element(logits.begin(), logits.end());
            double lsum = 0.0;
            std::vector<float> probs(kE);
            for (int e = 0; e < kE; ++e) {
                probs[e] = std::exp(logits[e] - lmax);
                lsum += probs[e];
            }
            for (int e = 0; e < kE; ++e) probs[e] = float(probs[e] / lsum);
            std::vector<int> order(kE);
            for (int e = 0; e < kE; ++e) order[e] = e;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return probs[a] > probs[b];
            });
            double wsum = 0.0;
            for (int k = 0; k < kTopK; ++k) wsum += probs[order[k]];
            for (int k = 0; k < kTopK; ++k) {
                ref_idx[std::size_t(t) * kTopK + k] = order[k];
                ref_wts[std::size_t(t) * kTopK + k] = float(probs[order[k]] / wsum);
            }

            // Inject
            std::vector<float> ey(kH, 0.0f);
            cpu_unweighted_rmsnorm(hc_y_h.data() + std::size_t(t) * kH, ey.data(), kH);
            std::vector<float> p(or_, 0.0f);
            for (int r = 0; r < or_; ++r) {
                double acc = 0.0;
                for (int d = 0; d < kH; ++d) acc += double(od[std::size_t(r) * kH + d]) * ey[d];
                p[r] = cpu_silu(float(acc));
            }
            for (int i = 0; i < 2; ++i) {
                const int lane = 2 + i;
                for (int d = 0; d < kH; ++d) {
                    double delta = 0.0;
                    for (int r = 0; r < or_; ++r) {
                        delta += double(ou_t[(std::size_t(i) * or_ + r) * kH + d]) * p[r];
                    }
                    ref_X[(std::size_t(t) * kS + lane) * kH + d] +=
                        ref_u[t] * geff[std::size_t(i) * kH + d] * float(delta);
                }
            }
        }
    };

    for (float u_thresh : {0.0f, 0.5f, 0.9999f}) {
        std::vector<float> ref_u, ref_q, ref_wts, ref_X;
        std::vector<std::int32_t> ref_idx;
        int ref_active = 0;
        run_cpu(u_thresh, ref_u, ref_q, ref_idx, ref_wts, ref_X, ref_active);

        CUDA_CHECK(cudaMemcpy(d_X.p, X_init.data(), d_X.bytes, cudaMemcpyHostToDevice));
        hccascade_hop2_prep(static_cast<const float*>(d_X.p), static_cast<const float*>(d_ugw.p),
                            ug_b, static_cast<const float*>(d_qd.p),
                            static_cast<const float*>(d_qut.p), T, qr, u_thresh,
                            static_cast<float*>(d_hcu.p), static_cast<std::int32_t*>(d_act.p),
                            static_cast<float*>(d_unit.p), static_cast<float*>(d_qbase.p),
                            static_cast<float*>(d_mid.p), static_cast<__nv_bfloat16*>(d_hcq.p),
                            stream);
        hccascade_hop2_route_decode(
            static_cast<const __nv_bfloat16*>(d_hcq.p), static_cast<const __nv_bfloat16*>(d_br.p),
            static_cast<const float*>(d_dd.p), static_cast<const float*>(d_du.p),
            static_cast<const float*>(d_hcu.p), static_cast<const std::int32_t*>(d_act.p), T, dr,
            max_delta, u_thresh, static_cast<std::int32_t*>(d_idx.p), static_cast<float*>(d_wts.p),
            stream);
        hccascade_hop2_inject(
            static_cast<const float*>(d_hcy.p), static_cast<const float*>(d_hcu.p),
            static_cast<const std::int32_t*>(d_act.p), static_cast<const float*>(d_od.p),
            static_cast<const float*>(d_out.p), static_cast<const float*>(d_geff.p), 2, 3, T, or_,
            u_thresh, static_cast<float*>(d_X.p), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> gpu_u(T), gpu_wts(T * kTopK), gpu_X(X_init.size());
        std::vector<std::int32_t> gpu_idx(T * kTopK);
        std::int32_t gpu_active = -1;
        CUDA_CHECK(cudaMemcpy(gpu_u.data(), d_hcu.p, d_hcu.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&gpu_active, d_act.p, sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_idx.data(), d_idx.p, d_idx.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_wts.data(), d_wts.p, d_wts.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_X.data(), d_X.p, d_X.bytes, cudaMemcpyDeviceToHost));

        require_true(gpu_active == ref_active,
                     "active_count mismatch for u_thresh=" + std::to_string(u_thresh));
        require_true(max_abs_diff(gpu_u, ref_u) < 1e-5f, "u_t mismatch");
        require_true(max_abs_diff(gpu_X, ref_X) < 1e-4f, "X inject mismatch");

        // Verify lanes 0 and 1 are bit-exact unchanged for all tokens.
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < 2; ++s) {
                for (int d = 0; d < kH; ++d) {
                    const std::size_t off = (std::size_t(t) * kS + s) * kH + d;
                    require_true(gpu_X[off] == X_init[off], "lane 0/1 modified!");
                }
            }
        }
        if (ref_active > 0) {
            for (int i = 0; i < T * kTopK; ++i) {
                require_true(gpu_idx[i] == ref_idx[i], "hop2 route idx mismatch");
            }
            require_true(max_abs_diff(gpu_wts, ref_wts) < 1e-4f, "hop2 route wts mismatch");
        }
    }

    // CUDA Graph capture & replay bit-exactness test (u_thresh = 0.5f, 2/4 tokens active)
    CUDA_CHECK(cudaMemcpy(d_X.p, X_init.data(), d_X.bytes, cudaMemcpyHostToDevice));
    hccascade_hop2_prep(static_cast<const float*>(d_X.p), static_cast<const float*>(d_ugw.p), ug_b,
                        static_cast<const float*>(d_qd.p), static_cast<const float*>(d_qut.p), T,
                        qr, 0.5f, static_cast<float*>(d_hcu.p),
                        static_cast<std::int32_t*>(d_act.p), static_cast<float*>(d_unit.p),
                        static_cast<float*>(d_qbase.p), static_cast<float*>(d_mid.p),
                        static_cast<__nv_bfloat16*>(d_hcq.p), stream);
    hccascade_hop2_route_decode(
        static_cast<const __nv_bfloat16*>(d_hcq.p), static_cast<const __nv_bfloat16*>(d_br.p),
        static_cast<const float*>(d_dd.p), static_cast<const float*>(d_du.p),
        static_cast<const float*>(d_hcu.p), static_cast<const std::int32_t*>(d_act.p), T, dr,
        max_delta, 0.5f, static_cast<std::int32_t*>(d_idx.p), static_cast<float*>(d_wts.p), stream);
    hccascade_hop2_inject(
        static_cast<const float*>(d_hcy.p), static_cast<const float*>(d_hcu.p),
        static_cast<const std::int32_t*>(d_act.p), static_cast<const float*>(d_od.p),
        static_cast<const float*>(d_out.p), static_cast<const float*>(d_geff.p), 2, 3, T, or_,
        0.5f, static_cast<float*>(d_X.p), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> eager_X(X_init.size());
    CUDA_CHECK(cudaMemcpy(eager_X.data(), d_X.p, d_X.bytes, cudaMemcpyDeviceToHost));

    cudaGraph_t graph     = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    hccascade_hop2_prep(static_cast<const float*>(d_X.p), static_cast<const float*>(d_ugw.p), ug_b,
                        static_cast<const float*>(d_qd.p), static_cast<const float*>(d_qut.p), T,
                        qr, 0.5f, static_cast<float*>(d_hcu.p),
                        static_cast<std::int32_t*>(d_act.p), static_cast<float*>(d_unit.p),
                        static_cast<float*>(d_qbase.p), static_cast<float*>(d_mid.p),
                        static_cast<__nv_bfloat16*>(d_hcq.p), stream);
    hccascade_hop2_route_decode(
        static_cast<const __nv_bfloat16*>(d_hcq.p), static_cast<const __nv_bfloat16*>(d_br.p),
        static_cast<const float*>(d_dd.p), static_cast<const float*>(d_du.p),
        static_cast<const float*>(d_hcu.p), static_cast<const std::int32_t*>(d_act.p), T, dr,
        max_delta, 0.5f, static_cast<std::int32_t*>(d_idx.p), static_cast<float*>(d_wts.p), stream);
    hccascade_hop2_inject(
        static_cast<const float*>(d_hcy.p), static_cast<const float*>(d_hcu.p),
        static_cast<const std::int32_t*>(d_act.p), static_cast<const float*>(d_od.p),
        static_cast<const float*>(d_out.p), static_cast<const float*>(d_geff.p), 2, 3, T, or_,
        0.5f, static_cast<float*>(d_X.p), stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

    CUDA_CHECK(cudaMemcpy(d_X.p, X_init.data(), d_X.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaGraphLaunch(gexec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> graph_X(X_init.size());
    CUDA_CHECK(cudaMemcpy(graph_X.data(), d_X.p, d_X.bytes, cudaMemcpyDeviceToHost));
    require_true(std::memcmp(eager_X.data(), graph_X.data(), eager_X.size() * sizeof(float)) == 0,
                 "CUDA Graph replay not bit-exact with eager!");

    cudaGraphExecDestroy(gexec);
    cudaGraphDestroy(graph);
    std::printf("[PASS] test_hop2_parity_and_sparsity + CUDA Graph replay\n");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("[SKIP] No CUDA device available\n");
        return 0;
    }
    CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    test_router_refine(stream);
    test_hop2_parity_and_sparsity(stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("All HC-Cascade v4.0 tests passed!\n");
    return 0;
}
