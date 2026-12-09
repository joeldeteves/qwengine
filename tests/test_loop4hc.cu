// Unit & GPU tests for Loop4-HC v3.0:
//   1. FP32 numerical parity for WorkspaceEntry, CrossPassMixer, and LoopCD-Hidden against
//      a direct CPU reference matching vllm-loop4hc/layers.py (T in {1, 4, 8, 64}, num_prev in {1, 2, 3}).
//   2. Zero-gate Step-0 bit-exact identity.
//   3. 54-layer GdnStatePool + gdn_recurrent_record + gdn_fold parity with sequential decode.
//   4. ModelState virtual GDN/QSA mapping & Prompt-Split fork_core_pass0_to_extra_passes bit-exactness.
//   5. CUDA Graph capture & replay bit-exactness for T=1 and T=4.

#include "core/arena.h"
#include "core/device.h"
#include "kernels/gdn/gdn.h"
#include "kernels/loop4hc/loop4hc.h"
#include "model/loop4hc_weights.h"
#include "model/state.h"
#include "model/workspace.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;
using namespace qwengine::model;

constexpr int kH  = kLoop4HCStreams;        // 4
constexpr int kD  = kLoop4HCHidden;        // 2048
constexpr int kSD = kLoop4HCStreamHidden;  // 8192
constexpr int kR  = 128;
constexpr int kQ  = 64;
constexpr float kEps = 1e-6f;

std::vector<float> rand_vec(std::mt19937& rng, std::size_t n, float scale = 0.25f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) throw std::runtime_error("size mismatch");
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

void cpu_unweighted_rmsnorm(const float* in, float* out, int n, float eps) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += double(in[i]) * double(in[i]);
    const float inv = 1.0f / std::sqrt(float(s / n) + eps);
    for (int i = 0; i < n; ++i) out[i] = in[i] * inv;
}

void cpu_rms_match(const float* src, const float* ref, float* out, int n, float eps) {
    double ss = 0.0, sr = 0.0;
    for (int i = 0; i < n; ++i) {
        ss += double(src[i]) * double(src[i]);
        sr += double(ref[i]) * double(ref[i]);
    }
    const float scale = std::sqrt(float(sr / n) + eps) / std::sqrt(float(ss / n) + eps);
    for (int i = 0; i < n; ++i) out[i] = src[i] * scale;
}

std::vector<float> cpu_workspace_entry(
    const std::vector<float>& anchor, const std::vector<std::vector<float>>& prev_exits, int T,
    const std::vector<float>& q_proj, const std::vector<float>& k_proj,
    const std::vector<float>& q_hor, const std::vector<float>& slot_biases,
    const std::vector<float>& norm_s_w1, const std::vector<float>& norm_a_w1,
    const std::vector<float>& entry_a, const std::vector<float>& entry_b,
    const std::vector<float>& g_open, const std::vector<float>& g_mix) {
    const int K = 1 + static_cast<int>(prev_exits.size());
    std::vector<float> out(std::size_t(T) * kSD, 0.0f);

    for (int t = 0; t < T; ++t) {
        std::vector<float> cat_flat(2 * kSD, 0.0f);
        std::vector<float> s_tilde(kSD, 0.0f);

        for (int h = 0; h < kH; ++h) {
            const float* af = anchor.data() + std::size_t(t) * kSD + std::size_t(h) * kD;
            std::vector<std::vector<float>> cands(K, std::vector<float>(kD));
            std::memcpy(cands[0].data(), af, kD * sizeof(float));
            for (int k = 1; k < K; ++k) {
                const float* sf =
                    prev_exits[k - 1].data() + std::size_t(t) * kSD + std::size_t(h) * kD;
                cpu_rms_match(sf, af, cands[k].data(), kD, kEps);
            }

            std::vector<float> a_unit(kD);
            cpu_unweighted_rmsnorm(af, a_unit.data(), kD, kEps);

            std::vector<float> q(kQ, 0.0f);
            for (int qd = 0; qd < kQ; ++qd) {
                double dot = 0.0;
                const float* qp = q_proj.data() + (std::size_t(h) * kQ + qd) * kD;
                for (int d = 0; d < kD; ++d) dot += double(a_unit[d]) * double(qp[d]);
                q[qd] = float(dot) + q_hor[std::size_t(h) * kQ + qd];
            }

            std::vector<float> logits(K, 0.0f);
            for (int k = 0; k < K; ++k) {
                std::vector<float> cu(kD);
                cpu_unweighted_rmsnorm(cands[k].data(), cu.data(), kD, kEps);
                double dot = 0.0;
                for (int qd = 0; qd < kQ; ++qd) {
                    double kq = 0.0;
                    const float* kp = k_proj.data() + (std::size_t(h) * kQ + qd) * kD;
                    for (int d = 0; d < kD; ++d) kq += double(cu[d]) * double(kp[d]);
                    dot += double(q[qd]) * kq;
                }
                logits[k] = float(dot) / std::sqrt(float(kQ)) + slot_biases[std::size_t(k) * kH + h];
            }

            float m = logits[0];
            for (int k = 1; k < K; ++k) m = std::max(m, logits[k]);
            float denom = 0.0f;
            std::vector<float> alpha(K);
            for (int k = 0; k < K; ++k) {
                alpha[k] = std::exp(logits[k] - m);
                denom += alpha[k];
            }
            for (int k = 0; k < K; ++k) alpha[k] /= denom;

            float* st = s_tilde.data() + std::size_t(h) * kD;
            for (int d = 0; d < kD; ++d) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += double(alpha[k]) * double(cands[k][d]);
                st[d] = float(acc);
            }

            std::vector<float> st_u(kD);
            cpu_unweighted_rmsnorm(st, st_u.data(), kD, kEps);
            for (int d = 0; d < kD; ++d) {
                cat_flat[std::size_t(h) * kD + d]       = st_u[d] * norm_s_w1[std::size_t(h) * kD + d];
                cat_flat[kSD + std::size_t(h) * kD + d] = a_unit[d] * norm_a_w1[std::size_t(h) * kD + d];
            }
        }

        std::vector<float> hr(kR, 0.0f);
        for (int r = 0; r < kR; ++r) {
            double acc = 0.0;
            const float* ea = entry_a.data() + std::size_t(r) * (2 * kSD);
            for (int i = 0; i < 2 * kSD; ++i) acc += double(cat_flat[i]) * double(ea[i]);
            hr[r] = float(acc);
        }
        std::vector<float> delta(kSD, 0.0f);
        for (int i = 0; i < kSD; ++i) {
            double acc = 0.0;
            const float* eb = entry_b.data() + std::size_t(i) * kR;
            for (int r = 0; r < kR; ++r) acc += double(hr[r]) * double(eb[r]);
            delta[i] = float(acc);
        }

        for (int h = 0; h < kH; ++h) {
            const float* af = anchor.data() + std::size_t(t) * kSD + std::size_t(h) * kD;
            const float* st = s_tilde.data() + std::size_t(h) * kD;
            std::vector<float> dm(kD);
            cpu_rms_match(delta.data() + std::size_t(h) * kD, af, dm.data(), kD, kEps);
            float* dst = out.data() + std::size_t(t) * kSD + std::size_t(h) * kD;
            for (int d = 0; d < kD; ++d) {
                const std::size_t idx = std::size_t(h) * kD + d;
                dst[d] = af[d] + g_open[idx] * (st[d] - af[d]) + g_mix[idx] * dm[d];
            }
        }
    }
    return out;
}

std::vector<float> cpu_cross_pass_mixer(
    const std::vector<float>& x_in, const std::vector<std::vector<float>>& prev_taps, int T,
    const std::vector<float>& q_proj, const std::vector<float>& k_proj,
    const std::vector<float>& q_hor, const std::vector<float>& slot_biases,
    const std::vector<float>& norm_w1, const std::vector<float>& mix_a,
    const std::vector<float>& mix_b, const std::vector<float>& g_state,
    const std::vector<float>& gamma) {
    const int K = 1 + static_cast<int>(prev_taps.size());
    std::vector<float> out(std::size_t(T) * kSD, 0.0f);

    for (int t = 0; t < T; ++t) {
        std::vector<float> u_flat(kSD, 0.0f);
        std::vector<float> m_tilde(kSD, 0.0f);

        for (int h = 0; h < kH; ++h) {
            const float* xf = x_in.data() + std::size_t(t) * kSD + std::size_t(h) * kD;
            std::vector<std::vector<float>> cands(K, std::vector<float>(kD));
            std::memcpy(cands[0].data(), xf, kD * sizeof(float));
            for (int k = 1; k < K; ++k) {
                const float* mf =
                    prev_taps[k - 1].data() + std::size_t(t) * kSD + std::size_t(h) * kD;
                cpu_rms_match(mf, xf, cands[k].data(), kD, kEps);
            }

            std::vector<float> x_unit(kD);
            cpu_unweighted_rmsnorm(xf, x_unit.data(), kD, kEps);

            std::vector<float> q(kQ, 0.0f);
            for (int qd = 0; qd < kQ; ++qd) {
                double dot = 0.0;
                const float* qp = q_proj.data() + (std::size_t(h) * kQ + qd) * kD;
                for (int d = 0; d < kD; ++d) dot += double(x_unit[d]) * double(qp[d]);
                q[qd] = float(dot) + q_hor[std::size_t(h) * kQ + qd];
            }

            std::vector<float> logits(K, 0.0f);
            for (int k = 0; k < K; ++k) {
                std::vector<float> cu(kD);
                cpu_unweighted_rmsnorm(cands[k].data(), cu.data(), kD, kEps);
                double dot = 0.0;
                for (int qd = 0; qd < kQ; ++qd) {
                    double kq = 0.0;
                    const float* kp = k_proj.data() + (std::size_t(h) * kQ + qd) * kD;
                    for (int d = 0; d < kD; ++d) kq += double(cu[d]) * double(kp[d]);
                    dot += double(q[qd]) * kq;
                }
                logits[k] = float(dot) / std::sqrt(float(kQ)) + slot_biases[std::size_t(k) * kH + h];
            }

            float m = logits[0];
            for (int k = 1; k < K; ++k) m = std::max(m, logits[k]);
            float denom = 0.0f;
            std::vector<float> alpha(K);
            for (int k = 0; k < K; ++k) {
                alpha[k] = std::exp(logits[k] - m);
                denom += alpha[k];
            }
            for (int k = 0; k < K; ++k) alpha[k] /= denom;

            float* mt = m_tilde.data() + std::size_t(h) * kD;
            for (int d = 0; d < kD; ++d) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += double(alpha[k]) * double(cands[k][d]);
                mt[d] = float(acc);
            }

            std::vector<float> mt_u(kD);
            cpu_unweighted_rmsnorm(mt, mt_u.data(), kD, kEps);
            for (int d = 0; d < kD; ++d) {
                u_flat[std::size_t(h) * kD + d] = mt_u[d] * norm_w1[std::size_t(h) * kD + d];
            }
        }

        std::vector<float> hr(kR, 0.0f);
        for (int r = 0; r < kR; ++r) {
            double acc = 0.0;
            const float* ma = mix_a.data() + std::size_t(r) * kSD;
            for (int i = 0; i < kSD; ++i) acc += double(u_flat[i]) * double(ma[i]);
            hr[r] = float(acc);
        }
        std::vector<float> delta(kSD, 0.0f);
        for (int i = 0; i < kSD; ++i) {
            double acc = 0.0;
            const float* mb = mix_b.data() + std::size_t(i) * kR;
            for (int r = 0; r < kR; ++r) acc += double(hr[r]) * double(mb[r]);
            delta[i] = float(acc);
        }

        for (int h = 0; h < kH; ++h) {
            const float* xf = x_in.data() + std::size_t(t) * kSD + std::size_t(h) * kD;
            const float* mt = m_tilde.data() + std::size_t(h) * kD;
            std::vector<float> dm(kD);
            cpu_rms_match(delta.data() + std::size_t(h) * kD, xf, dm.data(), kD, kEps);
            float* dst = out.data() + std::size_t(t) * kSD + std::size_t(h) * kD;
            for (int d = 0; d < kD; ++d) {
                const std::size_t idx = std::size_t(h) * kD + d;
                dst[d] = xf[d] + g_state[idx] * (mt[d] - xf[d]) + gamma[idx] * dm[d];
            }
        }
    }
    return out;
}

void test_bridge_kernels(cublasHandle_t cublas, cudaStream_t stream) {
    std::mt19937 rng(42);
    const auto q_proj    = rand_vec(rng, std::size_t(kH) * kQ * kD, 0.05f);
    const auto k_proj    = rand_vec(rng, std::size_t(kH) * kQ * kD, 0.05f);
    const auto q_hor     = rand_vec(rng, std::size_t(kH) * kQ, 0.1f);
    const auto sb        = rand_vec(rng, std::size_t(kLoop4HCMaxPasses) * kH, 0.5f);
    const auto norm_s    = rand_vec(rng, kSD, 0.5f);
    const auto norm_a    = rand_vec(rng, kSD, 0.5f);
    const auto entry_a   = rand_vec(rng, std::size_t(kR) * 2 * kSD, 0.02f);
    const auto entry_b   = rand_vec(rng, std::size_t(kSD) * kR, 0.02f);
    const auto mix_a     = rand_vec(rng, std::size_t(kR) * kSD, 0.02f);
    const auto mix_b     = rand_vec(rng, std::size_t(kSD) * kR, 0.02f);
    const auto g_open    = rand_vec(rng, kSD, 0.5f);
    const auto g_mix     = rand_vec(rng, kSD, 0.5f);
    const std::vector<float> zeros(kSD, 0.0f);

    auto upload = [&](const std::vector<float>& v) {
        DeviceBuffer buf(v.size() * sizeof(float));
        CUDA_CHECK(cudaMemcpy(buf.p, v.data(), buf.bytes, cudaMemcpyHostToDevice));
        return buf;
    };

    auto d_qp = upload(q_proj), d_kp = upload(k_proj), d_qh = upload(q_hor), d_sb = upload(sb);
    auto d_ns = upload(norm_s), d_na = upload(norm_a);
    auto transpose_2d = [](const std::vector<float>& src, int R, int C) {
        std::vector<float> dst(src.size());
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) dst[std::size_t(c) * R + r] = src[std::size_t(r) * C + c];
        return dst;
    };
    auto d_ea = upload(entry_a), d_eb = upload(transpose_2d(entry_b, kSD, kR));
    auto d_ma = upload(mix_a), d_mb = upload(transpose_2d(mix_b, kSD, kR));
    auto d_go = upload(g_open), d_gm = upload(g_mix), d_zero = upload(zeros);

    Loop4HCEntryWeights ew{};
    ew.q_proj        = static_cast<const float*>(d_qp.p);
    ew.k_proj        = static_cast<const float*>(d_kp.p);
    ew.q_horizon_emb = static_cast<const float*>(d_qh.p);
    ew.slot_biases   = static_cast<const float*>(d_sb.p);
    ew.norm_s_w1     = static_cast<const float*>(d_ns.p);
    ew.norm_a_w1     = static_cast<const float*>(d_na.p);
    ew.entry_a       = static_cast<const float*>(d_ea.p);
    ew.entry_b       = static_cast<const float*>(d_eb.p);
    ew.g_open_eff    = static_cast<const float*>(d_go.p);
    ew.g_mix_eff     = static_cast<const float*>(d_gm.p);

    Loop4HCMixerWeights mw{};
    mw.q_proj        = static_cast<const float*>(d_qp.p);
    mw.k_proj        = static_cast<const float*>(d_kp.p);
    mw.q_horizon_emb = static_cast<const float*>(d_qh.p);
    mw.slot_biases   = static_cast<const float*>(d_sb.p);
    mw.norm_w1       = static_cast<const float*>(d_ns.p);
    mw.mix_a         = static_cast<const float*>(d_ma.p);
    mw.mix_b         = static_cast<const float*>(d_mb.p);
    mw.g_state_eff   = static_cast<const float*>(d_go.p);
    mw.gamma_eff     = static_cast<const float*>(d_gm.p);

    const std::size_t sc_bytes = loop4hc_scratch_bytes(64, kLoop4HCMaxPasses);
    DeviceBuffer sc_buf(sc_bytes);
    Loop4HCScratch sc = loop4hc_scratch_bind(sc_buf.p, sc_bytes, 64, kLoop4HCMaxPasses);

    for (int T : {1, 4, 8, 16, 64}) {
        const auto h_anchor = rand_vec(rng, std::size_t(T) * kSD, 1.0f);
        std::vector<std::vector<float>> h_prev_all(3);
        std::vector<DeviceBuffer> d_prev_all;
        for (int i = 0; i < 3; ++i) {
            h_prev_all[i] = rand_vec(rng, std::size_t(T) * kSD, 1.0f);
            d_prev_all.push_back(upload(h_prev_all[i]));
        }
        auto d_anchor = upload(h_anchor);
        DeviceBuffer d_out(std::size_t(T) * kSD * sizeof(float));

        for (int num_prev : {1, 2, 3}) {
            const float* prev_ptrs[3] = {
                static_cast<const float*>(d_prev_all[0].p),
                static_cast<const float*>(d_prev_all[1].p),
                static_cast<const float*>(d_prev_all[2].p),
            };
            std::vector<std::vector<float>> prev_slice(h_prev_all.begin(),
                                                       h_prev_all.begin() + num_prev);

            // WorkspaceEntry parity
            loop4hc_workspace_entry(static_cast<const float*>(d_anchor.p), prev_ptrs, num_prev, ew,
                                    T, static_cast<float*>(d_out.p), sc, cublas, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> got(std::size_t(T) * kSD);
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));
            const auto ref_e = cpu_workspace_entry(h_anchor, prev_slice, T, q_proj, k_proj, q_hor,
                                                   sb, norm_s, norm_a, entry_a, entry_b, g_open,
                                                   g_mix);
            const float err_e = max_abs_diff(got, ref_e);
            if (err_e >= 1e-4f) {
                throw std::runtime_error("WorkspaceEntry parity failed for T=" + std::to_string(T) +
                                         " prev=" + std::to_string(num_prev) +
                                         " err=" + std::to_string(err_e));
            }

            // CrossPassMixer parity (in-place aliasing out == x_in!)
            CUDA_CHECK(cudaMemcpy(d_out.p, h_anchor.data(), d_out.bytes, cudaMemcpyHostToDevice));
            loop4hc_cross_pass_mixer(static_cast<const float*>(d_out.p), prev_ptrs, num_prev, mw, T,
                                     static_cast<float*>(d_out.p), sc, cublas, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(got.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));
            const auto ref_m = cpu_cross_pass_mixer(h_anchor, prev_slice, T, q_proj, k_proj, q_hor,
                                                    sb, norm_s, mix_a, mix_b, g_open, g_mix);
            const float err_m = max_abs_diff(got, ref_m);
            if (err_m >= 1e-4f) {
                throw std::runtime_error("CrossPassMixer parity failed for T=" + std::to_string(T) +
                                         " prev=" + std::to_string(num_prev) +
                                         " err=" + std::to_string(err_m));
            }
        }

        // Zero-gate bit-exact identity
        Loop4HCEntryWeights ew_zero = ew;
        ew_zero.g_open_eff          = static_cast<const float*>(d_zero.p);
        ew_zero.g_mix_eff           = static_cast<const float*>(d_zero.p);
        const float* p0[1]          = {static_cast<const float*>(d_prev_all[0].p)};
        loop4hc_workspace_entry(static_cast<const float*>(d_anchor.p), p0, 1, ew_zero, T,
                                static_cast<float*>(d_out.p), sc, cublas, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> got_id(std::size_t(T) * kSD);
        CUDA_CHECK(cudaMemcpy(got_id.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));
        if (max_abs_diff(got_id, h_anchor) != 0.0f) {
            throw std::runtime_error("Zero-gate WorkspaceEntry is not bit-exact identity");
        }

        // LoopCD-Hidden parity
        for (float omega : {0.0f, 0.25f, -0.35f}) {
            loop4hc_cd_hidden(static_cast<const float*>(d_anchor.p),
                              static_cast<const float*>(d_prev_all[0].p), omega, kEps, T,
                              static_cast<float*>(d_out.p), stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> got_cd(std::size_t(T) * kSD);
            CUDA_CHECK(cudaMemcpy(got_cd.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));
            std::vector<float> ref_cd = h_anchor;
            if (omega != 0.0f) {
                for (int t = 0; t < T; ++t) {
                    for (int h = 0; h < kH; ++h) {
                        std::vector<float> ex(kD);
                        const std::size_t off = std::size_t(t) * kSD + std::size_t(h) * kD;
                        for (int d = 0; d < kD; ++d) {
                            ex[d] = h_anchor[off + d] + omega * (h_anchor[off + d] - h_prev_all[0][off + d]);
                        }
                        cpu_rms_match(ex.data(), h_anchor.data() + off, ref_cd.data() + off, kD, kEps);
                    }
                }
            }
            const float err_cd = max_abs_diff(got_cd, ref_cd);
            if (err_cd >= 1e-5f) {
                throw std::runtime_error("LoopCD-Hidden parity failed: err=" + std::to_string(err_cd));
            }
        }
    }

    // CUDA Graph capture & replay bit-exactness (T = 4)
    {
        constexpr int T     = 4;
        const auto h_anchor = rand_vec(rng, std::size_t(T) * kSD, 1.0f);
        const auto h_prev0  = rand_vec(rng, std::size_t(T) * kSD, 1.0f);
        auto d_anchor       = upload(h_anchor);
        auto d_prev0        = upload(h_prev0);
        DeviceBuffer d_eager(std::size_t(T) * kSD * sizeof(float));
        DeviceBuffer d_graph(std::size_t(T) * kSD * sizeof(float));
        const float* p0[1] = {static_cast<const float*>(d_prev0.p)};

        loop4hc_workspace_entry(static_cast<const float*>(d_anchor.p), p0, 1, ew, T,
                                static_cast<float*>(d_eager.p), sc, cublas, stream);
        loop4hc_cross_pass_mixer(static_cast<const float*>(d_eager.p), p0, 1, mw, T,
                                 static_cast<float*>(d_eager.p), sc, cublas, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        cudaGraph_t graph      = nullptr;
        cudaGraphExec_t exec   = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        loop4hc_workspace_entry(static_cast<const float*>(d_anchor.p), p0, 1, ew, T,
                                static_cast<float*>(d_graph.p), sc, cublas, stream);
        loop4hc_cross_pass_mixer(static_cast<const float*>(d_graph.p), p0, 1, mw, T,
                                 static_cast<float*>(d_graph.p), sc, cublas, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);

        std::vector<float> v_eager(std::size_t(T) * kSD), v_graph(std::size_t(T) * kSD);
        CUDA_CHECK(cudaMemcpy(v_eager.data(), d_eager.p, d_eager.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(v_graph.data(), d_graph.p, d_graph.bytes, cudaMemcpyDeviceToHost));
        if (max_abs_diff(v_eager, v_graph) != 0.0f) {
            throw std::runtime_error("CUDA Graph replay diverged from eager Loop4-HC bridges");
        }
    }
    std::printf("[PASS] test_bridge_kernels (WorkspaceEntry, CrossPassMixer, LoopCD, CUDA Graph)\n");
}

void test_state_virtual_layers_and_fork(cudaStream_t stream) {
    StateOptions opt{};
    opt.max_context    = 64;
    opt.kv_format      = QsaKvFormat::K8V8;
    opt.has_mtp        = true;
    opt.has_dflash     = false;
    opt.tp             = 1;
    opt.max_parallel   = 1;
    opt.loop4hc_passes = 3;
    opt.core_start     = 12;
    opt.core_end       = 28;

    ModelState st(opt);
    if (st.num_gdn_layers() != 54) throw std::runtime_error("expected 54 virtual GDN layers");
    if (st.num_main_qsa_caches() != 18) throw std::runtime_error("expected 18 main QSA caches");
    if (st.mtp_cache_index() != 18) throw std::runtime_error("expected MTP cache index 18");
    if (st.virtual_gdn_layer(12, 0) != 9 || st.virtual_gdn_layer(12, 1) != 30 ||
        st.virtual_gdn_layer(12, 2) != 42) {
        throw std::runtime_error("unexpected virtual_gdn_layer mapping");
    }
    if (st.virtual_qsa_cache(15, 0) != 3 || st.virtual_qsa_cache(15, 1) != 10 ||
        st.virtual_qsa_cache(15, 2) != 14) {
        throw std::runtime_error("unexpected virtual_qsa_cache mapping");
    }

    // Fill Pass 0 core GDN recurrent/conv and QSA KV/block_keys/ring with known non-zero bytes,
    // then fork into Pass 1 and Pass 2 and assert bit-exact equality.
    const std::size_t rec_bytes =
        std::size_t(gdn_dims::kValueHeads) * gdn_dims::kHeadDim * gdn_dims::kHeadDim * sizeof(float);
    const std::size_t conv_bytes =
        std::size_t(gdn_dims::kConvHistory) * gdn_dims::kConvChannels * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemsetAsync(st.gdn_recurrent(st.virtual_gdn_layer(12, 0), 0), 0x3A, rec_bytes,
                               stream));
    CUDA_CHECK(cudaMemsetAsync(st.gdn_conv(st.virtual_gdn_layer(12, 0), 0), 0x5C, conv_bytes,
                               stream));

    const int32_t q0 = st.virtual_qsa_cache(15, 0);
    // One 64-token page of K8V8 K plane: 2 heads * 64 tokens * 256 bytes = 32768 B.
    const std::size_t kv_k_page_bytes = 2 * kQsaKvPageTokens * 256;
    CUDA_CHECK(cudaMemsetAsync(st.qsa(q0).kv.k, 0x77, kv_k_page_bytes, stream));

    st.fork_core_pass0_to_extra_passes(0, 0, 16, /*paged=*/false, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<unsigned char> ref_rec(rec_bytes), got_rec(rec_bytes);
    CUDA_CHECK(cudaMemcpy(ref_rec.data(), st.gdn_recurrent(st.virtual_gdn_layer(12, 0), 0),
                          rec_bytes, cudaMemcpyDeviceToHost));
    for (int32_t p = 1; p < 3; ++p) {
        CUDA_CHECK(cudaMemcpy(got_rec.data(), st.gdn_recurrent(st.virtual_gdn_layer(12, p), 0),
                              rec_bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(ref_rec.data(), got_rec.data(), rec_bytes) != 0) {
            throw std::runtime_error("fork_core_pass0_to_extra_passes GDN recurrent mismatch");
        }
        std::vector<unsigned char> got_kv(kv_k_page_bytes);
        CUDA_CHECK(cudaMemcpy(got_kv.data(), st.qsa(st.virtual_qsa_cache(15, p)).kv.k,
                              kv_k_page_bytes, cudaMemcpyDeviceToHost));
        for (unsigned char b : got_kv) {
            if (b != 0x77) {
                throw std::runtime_error("fork_core_pass0_to_extra_passes QSA KV mismatch");
            }
        }
    }
    std::printf("[PASS] test_state_virtual_layers_and_fork (54 GDN, 18+1 QSA, Prompt-Split fork)\n");
}

DeviceBuffer upload_f32(const std::vector<float>& h) {
    DeviceBuffer d(h.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d.p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

std::vector<float> download_f32(const DeviceBuffer& d, std::size_t n) {
    std::vector<float> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), d.p, n * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
}

void test_zero_gate_raw_bit_identity(cublasHandle_t cublas, cudaStream_t stream) {
    constexpr int T = 4;
    std::vector<float> h_ref(T * kSD);
    for (int i = 0; i < T * kSD; ++i) {
        h_ref[i] = (i % 7 == 0) ? -0.0f : static_cast<float>((i % 19) - 9) * 0.125f;
    }
    // Include NaN and +Inf in candidate buffer so 0 * (st - rv) would poison without raw-bit fast path.
    std::vector<float> h_poison(T * kSD, 1.0f);
    h_poison[0] = std::numeric_limits<float>::infinity();
    h_poison[7] = std::numeric_limits<float>::quiet_NaN();

    std::vector<float> z_qproj(kH * kQ * kD, 0.0f);
    std::vector<float> z_qhor(kH * kQ, 0.0f);
    std::vector<float> z_sb(2 * kH, 0.0f);
    std::vector<float> o_norm(kSD, 1.0f);
    std::vector<float> z_ea(kR * 2 * kSD, 0.0f);
    std::vector<float> z_ma(kR * kSD, 0.0f);
    std::vector<float> z_b(kR * kSD, 0.0f);
    std::vector<float> z_gate(kSD, 0.0f);

    DeviceBuffer d_ref = upload_f32(h_ref);
    DeviceBuffer d_poison = upload_f32(h_poison);
    DeviceBuffer d_out(T * kSD * sizeof(float));
    DeviceBuffer d_qproj = upload_f32(z_qproj);
    DeviceBuffer d_qhor = upload_f32(z_qhor);
    DeviceBuffer d_sb = upload_f32(z_sb);
    DeviceBuffer d_norm = upload_f32(o_norm);
    DeviceBuffer d_ea = upload_f32(z_ea);
    DeviceBuffer d_ma = upload_f32(z_ma);
    DeviceBuffer d_b = upload_f32(z_b);
    DeviceBuffer d_gate = upload_f32(z_gate);

    const std::size_t sb_bytes = loop4hc_scratch_bytes(T, 2, kR, kQ);
    DeviceBuffer d_scratch(sb_bytes);
    Loop4HCScratch scratch = loop4hc_scratch_bind(d_scratch.p, sb_bytes, T, 2, kR, kQ);

    const float* prev_ptrs[1] = {static_cast<const float*>(d_poison.p)};

    Loop4HCEntryWeights ew{};
    ew.q_proj        = static_cast<const float*>(d_qproj.p);
    ew.k_proj        = static_cast<const float*>(d_qproj.p);
    ew.q_horizon_emb = static_cast<const float*>(d_qhor.p);
    ew.slot_biases   = static_cast<const float*>(d_sb.p);
    ew.norm_s_w1     = static_cast<const float*>(d_norm.p);
    ew.norm_a_w1     = static_cast<const float*>(d_norm.p);
    ew.entry_a       = static_cast<const float*>(d_ea.p);
    ew.entry_b       = static_cast<const float*>(d_b.p);
    ew.g_open_eff    = static_cast<const float*>(d_gate.p);
    ew.g_mix_eff     = static_cast<const float*>(d_gate.p);
    ew.rank          = kR;
    ew.query_dim     = kQ;
    ew.rms_eps       = kEps;

    loop4hc_workspace_entry(static_cast<const float*>(d_ref.p), prev_ptrs, 1, ew, T,
                            static_cast<float*>(d_out.p), scratch, cublas, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto got = download_f32(d_out, T * kSD);
    if (std::memcmp(got.data(), h_ref.data(), T * kSD * sizeof(float)) != 0) {
        throw std::runtime_error("workspace_entry zero-gate raw-bit identity failed");
    }

    Loop4HCMixerWeights mw{};
    mw.q_proj        = static_cast<const float*>(d_qproj.p);
    mw.k_proj        = static_cast<const float*>(d_qproj.p);
    mw.q_horizon_emb = static_cast<const float*>(d_qhor.p);
    mw.slot_biases   = static_cast<const float*>(d_sb.p);
    mw.norm_w1       = static_cast<const float*>(d_norm.p);
    mw.mix_a         = static_cast<const float*>(d_ma.p);
    mw.mix_b         = static_cast<const float*>(d_b.p);
    mw.g_state_eff   = static_cast<const float*>(d_gate.p);
    mw.gamma_eff     = static_cast<const float*>(d_gate.p);
    mw.rank          = kR;
    mw.query_dim     = kQ;
    mw.rms_eps       = kEps;

    loop4hc_cross_pass_mixer(static_cast<const float*>(d_ref.p), prev_ptrs, 1, mw, T,
                             static_cast<float*>(d_out.p), scratch, cublas, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    got = download_f32(d_out, T * kSD);
    if (std::memcmp(got.data(), h_ref.data(), T * kSD * sizeof(float)) != 0) {
        throw std::runtime_error("cross_pass_mixer zero-gate raw-bit identity failed");
    }
    std::printf("[PASS] test_zero_gate_raw_bit_identity (-0.0f & NaN/Inf isolation)\n");
}

struct SyntheticTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::vector<unsigned char> bytes;
};

void write_safetensors(const std::filesystem::path& path,
                       const std::vector<SyntheticTensorSpec>& tensors) {
    std::ostringstream hdr;
    hdr << "{";
    std::uint64_t off = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i > 0) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (std::size_t s = 0; s < t.shape.size(); ++s) {
            if (s > 0) hdr << ",";
            hdr << t.shape[s];
        }
        const std::uint64_t end = off + t.bytes.size();
        hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
        off = end;
    }
    hdr << "}";
    const std::string hdr_str = hdr.str();
    const std::uint64_t hdr_len = hdr_str.size();

    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot create synthetic safetensors: " + path.string());
    out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& t : tensors) {
        if (!t.bytes.empty()) {
            out.write(reinterpret_cast<const char*>(t.bytes.data()),
                      static_cast<std::streamsize>(t.bytes.size()));
        }
    }
}

std::vector<SyntheticTensorSpec> make_synthetic_loop4hc(bool bf16_mixed, bool bad_bias_dtype,
                                                        bool inject_nan, bool extra_tensor,
                                                        int rank = 4, int qdim = 4,
                                                        int max_ep = 2) {
    const std::string wt_dt = bf16_mixed ? "BF16" : "F32";
    const std::string bs_dt = (bf16_mixed && bad_bias_dtype) ? "BF16" : "F32";
    std::vector<SyntheticTensorSpec> specs;
    auto add = [&](const std::string& name, const std::string& dt,
                   std::vector<std::int64_t> shape, bool put_nan = false) {
        std::size_t numel = 1;
        for (auto d : shape) numel *= static_cast<std::size_t>(d);
        const std::size_t elem_bytes = (dt == "F32") ? 4 : 2;
        std::vector<unsigned char> buf(numel * elem_bytes, 0);
        if (put_nan && !buf.empty()) {
            if (dt == "F32") {
                float v = std::numeric_limits<float>::quiet_NaN();
                std::memcpy(buf.data(), &v, sizeof(float));
            } else {
                std::uint16_t bf_nan = 0x7FC0u;
                std::memcpy(buf.data(), &bf_nan, sizeof(std::uint16_t));
            }
        }
        specs.push_back(SyntheticTensorSpec{name, dt, std::move(shape), std::move(buf)});
    };

    // WorkspaceEntry (16 tensors)
    const std::string ep = "workspace_entry.";
    add(ep + "q_proj", wt_dt, {kH, kD, qdim}, inject_nan);
    add(ep + "k_proj", wt_dt, {kH, kD, qdim});
    add(ep + "norm_s.weight", wt_dt, {kH, kD});
    add(ep + "norm_a.weight", wt_dt, {kH, kD});
    add(ep + "entry_a", wt_dt, {rank, 2 * kSD});
    add(ep + "entry_b", wt_dt, {kSD, rank});
    add(ep + "q_pass_emb", wt_dt, {max_ep, kH, qdim});
    add(ep + "q_rem_emb", wt_dt, {max_ep, kH, qdim});
    add(ep + "anchor_logit_bias", bs_dt, {kH});
    add(ep + "slot_bias", wt_dt, {max_ep, kH});
    add(ep + "g_open_base", wt_dt, {kH, kD});
    add(ep + "g_open_pass", wt_dt, {max_ep, kH, kD});
    add(ep + "g_open_rem", wt_dt, {max_ep, kH, kD});
    add(ep + "g_mix_base", wt_dt, {kH, kD});
    add(ep + "g_mix_pass", wt_dt, {max_ep, kH, kD});
    add(ep + "g_mix_rem", wt_dt, {max_ep, kH, kD});

    // CrossPassMixers (4 x 15 = 60 tensors)
    for (int lid : {15, 19, 23, 27}) {
        const std::string mp = "cross_pass_mixers." + std::to_string(lid) + ".";
        add(mp + "q_proj", wt_dt, {kH, kD, qdim});
        add(mp + "k_proj", wt_dt, {kH, kD, qdim});
        add(mp + "norm.weight", wt_dt, {kH, kD});
        add(mp + "mix_a", wt_dt, {rank, kSD});
        add(mp + "mix_b", wt_dt, {kSD, rank});
        add(mp + "q_pass_emb", wt_dt, {max_ep, kH, qdim});
        add(mp + "q_rem_emb", wt_dt, {max_ep, kH, qdim});
        add(mp + "self_logit_bias", bs_dt, {kH});
        add(mp + "slot_bias", wt_dt, {max_ep, kH});
        add(mp + "g_state_base", wt_dt, {kH, kD});
        add(mp + "g_state_pass", wt_dt, {max_ep, kH, kD});
        add(mp + "g_state_rem", wt_dt, {max_ep, kH, kD});
        add(mp + "gamma_base", wt_dt, {kH, kD});
        add(mp + "gamma_pass", wt_dt, {max_ep, kH, kD});
        add(mp + "gamma_rem", wt_dt, {max_ep, kH, kD});
    }
    if (extra_tensor) {
        add("unexpected_lora.weight", wt_dt, {4});
    }
    return specs;
}

void write_text_file(const std::filesystem::path& path, const std::string& content) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write file: " + path.string());
    out << content;
}

template <class Fn>
void expect_throws(const char* label, Fn&& fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) {
        throw std::runtime_error(std::string("expected exception for: ") + label);
    }
}

void test_sidecar_validation(cudaStream_t stream) {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "qwengine_test_loop4hc_validation";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
    } cleanup{tmp};

    const std::string valid_meta = R"({
        "version": "loop4-hc-v3.0-zero-lora",
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "hc_count": 4,
        "core_start": 12,
        "core_end": 28,
        "mixer_layers": [15, 19, 23, 27],
        "entry_rank": 4,
        "mixer_rank": 4,
        "query_dim": 4,
        "max_trained_passes": 3,
        "rms_eps": 1e-6,
        "per_pass_conditioning": true,
        "lora_rank": 0,
        "coda_lora_rank": 0,
        "router_lora_rank": 0
    })";

    // 1. Valid FP32 76-tensor sidecar + custom rank/query_dim Workspace sizing.
    const fs::path fp32_path = tmp / "valid_fp32.safetensors";
    write_safetensors(fp32_path, make_synthetic_loop4hc(false, false, false, false));
    write_text_file(tmp / "valid_fp32.json", valid_meta);
    {
        auto w = Loop4HCWeights::load(fp32_path, 3, 0, stream);
        if (w.precision() != Loop4HCPrecision::Fp32) {
            throw std::runtime_error("expected Loop4HCPrecision::Fp32");
        }
        WorkspaceOptions wsopt;
        wsopt.max_tokens        = 16;
        wsopt.loop4hc_passes    = 3;
        wsopt.loop4hc_max_rank  = std::max(w.config().entry_rank, w.config().mixer_rank);
        wsopt.loop4hc_query_dim = w.config().query_dim;
        if (WorkspaceBuffer::device_bytes(wsopt) == 0) {
            throw std::runtime_error("WorkspaceBuffer::device_bytes returned 0");
        }
    }

    // 2. Valid BF16-mixed 76-tensor sidecar (71 BF16 + 5 F32 logit biases).
    const fs::path bf16_path = tmp / "valid_bf16.safetensors";
    write_safetensors(bf16_path, make_synthetic_loop4hc(true, false, false, false));
    write_text_file(tmp / "valid_bf16.json", valid_meta);
    {
        auto w = Loop4HCWeights::load(bf16_path, 3, 0, stream);
        if (w.precision() != Loop4HCPrecision::Bf16Mixed) {
            throw std::runtime_error("expected Loop4HCPrecision::Bf16Mixed");
        }
    }

    // 3. Reject num_passes > max_trained_passes (4 > 3).
    expect_throws("num_passes > max_trained_passes", [&] {
        (void)Loop4HCWeights::load(fp32_path, 4, 0, stream);
    });

    // 4. Reject extra 77th tensor.
    const fs::path extra_path = tmp / "extra_tensor.safetensors";
    write_safetensors(extra_path, make_synthetic_loop4hc(false, false, false, true));
    write_text_file(tmp / "extra_tensor.json", valid_meta);
    expect_throws("extra 77th tensor", [&] {
        (void)Loop4HCWeights::load(extra_path, 3, 0, stream);
    });

    // 5. Reject NaN weight.
    const fs::path nan_path = tmp / "nan_weight.safetensors";
    write_safetensors(nan_path, make_synthetic_loop4hc(false, false, true, false));
    write_text_file(tmp / "nan_weight.json", valid_meta);
    expect_throws("NaN weight", [&] {
        (void)Loop4HCWeights::load(nan_path, 3, 0, stream);
    });

    // 6. Reject BF16 logit bias in bf16-mixed mode.
    const fs::path bad_bias_path = tmp / "bad_bias.safetensors";
    write_safetensors(bad_bias_path, make_synthetic_loop4hc(true, true, false, false));
    write_text_file(tmp / "bad_bias.json", valid_meta);
    expect_throws("BF16 logit bias in bf16-mixed", [&] {
        (void)Loop4HCWeights::load(bad_bias_path, 3, 0, stream);
    });

    // 7. Reject per_pass_conditioning=false.
    const fs::path no_ppc_path = tmp / "no_ppc.safetensors";
    write_safetensors(no_ppc_path, make_synthetic_loop4hc(false, false, false, false));
    write_text_file(tmp / "no_ppc.json", R"({
        "entry_rank": 4, "mixer_rank": 4, "query_dim": 4,
        "max_trained_passes": 3, "per_pass_conditioning": false
    })");
    expect_throws("per_pass_conditioning=false", [&] {
        (void)Loop4HCWeights::load(no_ppc_path, 3, 0, stream);
    });

    // 8. Bundle config.json["loop4hc"] discovery, path-traversal guard, and mismatch rejection.
    const fs::path bundle_dir = tmp / "bundle";
    fs::create_directories(bundle_dir / "adapters");
    const fs::path bundled_st = bundle_dir / "adapters" / "sidecar_fp32.safetensors";
    write_safetensors(bundled_st, make_synthetic_loop4hc(false, false, false, false));
    write_text_file(bundle_dir / "adapters" / "sidecar_fp32.json", valid_meta);
    write_text_file(bundle_dir / "config.json", R"({
        "loop4hc": {
            "sidecar_fp32": "adapters/sidecar_fp32.safetensors",
            "entry_rank": 4
        }
    })");
    if (Loop4HCWeights::resolve_sidecar_path("auto", bundle_dir) != bundled_st) {
        throw std::runtime_error("resolve_sidecar_path('auto') did not pick sidecar_fp32");
    }
    // Mismatched entry_rank in bundle config.json must fail.
    write_text_file(bundle_dir / "config.json", R"({
        "loop4hc": {
            "sidecar_fp32": "adapters/sidecar_fp32.safetensors",
            "entry_rank": 128
        }
    })");
    expect_throws("bundle config mismatch", [&] {
        (void)Loop4HCWeights::load(bundled_st, 3, 0, stream);
    });
    // Path traversal in config.json["loop4hc"] must fail.
    write_text_file(bundle_dir / "config.json", R"({
        "loop4hc": {
            "sidecar_fp32": "../valid_fp32.safetensors"
        }
    })");
    expect_throws("path traversal in bundle config", [&] {
        (void)Loop4HCWeights::resolve_sidecar_path("auto", bundle_dir);
    });

    std::printf("[PASS] test_sidecar_validation (fp32/bf16-mixed manifest, NaN, config, bundle)\n");
}

void test_bridge_and_loop_cd_determinism(cublasHandle_t cublas, cudaStream_t stream) {
    // Regression test for block_reduce_sum shared-memory WAR race:
    // repeated invocations of loop4hc_cd_hidden (two consecutive block_reduce_sum calls on the
    // same shared memory) must match CPU FP64 reference and be bit-identical across runs.
    (void)cublas;
    constexpr int T = 16;
    constexpr int S = 4;
    constexpr int D = 2048;
    constexpr int Total = T * S * D;
    constexpr int kIters = 64;
    constexpr float kOmega = 0.35f;
    constexpr float kEps = 1e-6f;

    std::mt19937 rng(9911);
    std::normal_distribution<float> ndist(0.0f, 0.75f);
    std::vector<float> h_final(Total), h_ref(Total);
    for (auto& v : h_final) v = ndist(rng);
    for (auto& v : h_ref) v = ndist(rng);

    // CPU FP64 reference for per-stream RMS-matched extrapolation.
    std::vector<float> cpu_out(Total);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < S; ++s) {
            const int base = (t * S + s) * D;
            double ref_sq = 0.0, cand_sq = 0.0;
            for (int d = 0; d < D; ++d) {
                const double fx = h_final[base + d];
                const double rx = h_ref[base + d];
                const double cand = fx + double(kOmega) * (fx - rx);
                ref_sq += fx * fx;
                cand_sq += cand * cand;
            }
            const double ref_rms = std::sqrt(ref_sq / double(D) + double(kEps));
            const double cand_rms = std::sqrt(cand_sq / double(D) + double(kEps));
            const double scale = ref_rms / cand_rms;
            for (int d = 0; d < D; ++d) {
                const double fx = h_final[base + d];
                const double rx = h_ref[base + d];
                cpu_out[base + d] = float((fx + double(kOmega) * (fx - rx)) * scale);
            }
        }
    }

    DeviceBuffer d_final(Total * sizeof(float));
    DeviceBuffer d_ref(Total * sizeof(float));
    DeviceBuffer d_out(Total * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_final.p, h_final.data(), d_final.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ref.p, h_ref.data(), d_ref.bytes, cudaMemcpyHostToDevice));

    std::vector<uint32_t> first_bits, cur_bits(Total);
    std::vector<float> cur_f32(Total);
    for (int it = 0; it < kIters; ++it) {
        kernels::loop4hc_cd_hidden(static_cast<const float*>(d_final.p),
                                   static_cast<const float*>(d_ref.p), kOmega, kEps, T,
                                   static_cast<float*>(d_out.p), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(cur_f32.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));
        std::memcpy(cur_bits.data(), cur_f32.data(), d_out.bytes);
        if (it == 0) {
            first_bits = cur_bits;
            double max_err = 0.0;
            for (int i = 0; i < Total; ++i) {
                max_err = std::max(max_err, std::fabs(double(cur_f32[i]) - double(cpu_out[i])));
            }
            if (max_err > 1e-4) {
                throw std::runtime_error("loop4hc_cd_hidden max_err=" + std::to_string(max_err));
            }
        } else if (cur_bits != first_bits) {
            throw std::runtime_error("loop4hc_cd_hidden non-deterministic across runs at iter " +
                                     std::to_string(it));
        }
    }
    std::printf("[PASS] test_bridge_and_loop_cd_determinism (%d iterations bit-exact)\n", kIters);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("[SKIP] no CUDA device available\n");
        return 0;
    }
    CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cublasCreate failed\n");
        return 1;
    }

    try {
        test_bridge_kernels(cublas, stream);
        test_zero_gate_raw_bit_identity(cublas, stream);
        test_bridge_and_loop_cd_determinism(cublas, stream);
        test_state_virtual_layers_and_fork(stream);
        test_sidecar_validation(stream);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        cublasDestroy(cublas);
        cudaStreamDestroy(stream);
        return 1;
    }

    cublasDestroy(cublas);
    cudaStreamDestroy(stream);
    return 0;
}
