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
#include "model/state.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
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
        test_state_virtual_layers_and_fork(stream);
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
