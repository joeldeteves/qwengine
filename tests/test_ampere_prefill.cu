// GPU kernel parity tests for Ampere prefill upgrades:
//   1. 2D-tiled GDN Conv1d prefill (T >= 32, TP=1/2) vs sequential gdn_conv_decode (bit-exact).
//   2. Tensor-Core chunk-64 WY GDN prefill (T=64, 128, 300, 1024, TP=1/2) vs sequential decode.
//   3. Multi-query (BQ=16) dense & union-bitmask sparse QSA prefill (BF16 & K8V8, linear & paged,
//      TP=1/2, including the dense/sparse boundary at p=2050 and 4096-token sparse union) vs
//      single-token reference qsa_attention_kernel.

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace qwengine;
namespace k = qwengine::kernels;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

template <typename T>
void upload(DeviceBuffer& buf, const std::vector<T>& host) {
    CUDA_CHECK(cudaMemcpy(buf.p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
}

template <typename T>
std::vector<T> download(const void* dev, std::size_t count) {
    std::vector<T> out(count);
    CUDA_CHECK(cudaMemcpy(out.data(), dev, count * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

std::vector<__nv_bfloat16> rand_bf16(std::size_t n, std::mt19937& rng, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<__nv_bfloat16> v(n);
    for (auto& x : v) x = __float2bfloat16(dist(rng));
    return v;
}

std::vector<float> rand_f32(std::size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

// ---------------------------------------------------------------------------------------------
// 1. 2D-tiled GDN Conv1d prefill vs sequential decode (bit-exact)
template <int TP>
void test_gdn_conv_tiled() {
    using D = k::gdn_dims::Sharded<TP>;
    std::mt19937 rng(100 + TP);
    const std::vector<int> widths = {32, 65, 256};

    const std::vector<float> h_w          = rand_f32(std::size_t(D::kConvChannels) * 4, rng, -0.5f, 0.5f);
    const std::vector<__nv_bfloat16> h_s0 = rand_bf16(D::kConvLayerElems, rng, 0.5f);

    DeviceBuffer d_w(h_w.size() * sizeof(float));
    upload(d_w, h_w);

    const std::size_t pool_bytes = k::gdn_state_pool_bytes(1, TP, 1);
    DeviceBuffer d_pool_mem(pool_bytes);
    k::GdnStatePool pool = k::gdn_state_pool_bind(d_pool_mem.p, pool_bytes, 1, TP, 1);
    DeviceBuffer d_ctrl(sizeof(k::GdnStepControl));
    k::GdnStepControl ctrl{0, 0, 1, 0};
    CUDA_CHECK(cudaMemcpy(d_ctrl.p, &ctrl, sizeof(ctrl), cudaMemcpyHostToDevice));

    for (int T : widths) {
        const auto h_qkvz = rand_bf16(std::size_t(T) * D::kQkvzLd, rng, 0.5f);
        DeviceBuffer d_qkvz(h_qkvz.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_sin(D::kConvLayerElems * sizeof(__nv_bfloat16));
        DeviceBuffer d_sout(D::kConvLayerElems * sizeof(__nv_bfloat16));
        DeviceBuffer d_out_pre(std::size_t(T) * D::kConvChannels * sizeof(__nv_bfloat16));
        DeviceBuffer d_out_ref(std::size_t(T) * D::kConvChannels * sizeof(__nv_bfloat16));
        upload(d_qkvz, h_qkvz);
        upload(d_sin, h_s0);

        k::gdn_conv_prefill(static_cast<const __nv_bfloat16*>(d_qkvz.p),
                            static_cast<const float*>(d_w.p),
                            static_cast<const __nv_bfloat16*>(d_sin.p),
                            static_cast<__nv_bfloat16*>(d_sout.p),
                            static_cast<__nv_bfloat16*>(d_out_pre.p), T, nullptr, TP);

        CUDA_CHECK(cudaMemcpy(k::gdn_conv_state(pool, 0, 0), h_s0.data(),
                              h_s0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        for (int t = 0; t < T; ++t) {
            k::gdn_conv_decode(static_cast<const __nv_bfloat16*>(d_qkvz.p) +
                                   std::size_t(t) * D::kQkvzLd,
                               static_cast<const float*>(d_w.p), pool, 0,
                               static_cast<const k::GdnStepControl*>(d_ctrl.p),
                               static_cast<__nv_bfloat16*>(d_out_ref.p) +
                                   std::size_t(t) * D::kConvChannels,
                               nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        const auto pre_y  = download<__nv_bfloat16>(d_out_pre.p, std::size_t(T) * D::kConvChannels);
        const auto ref_y  = download<__nv_bfloat16>(d_out_ref.p, std::size_t(T) * D::kConvChannels);
        const auto pre_st = download<__nv_bfloat16>(d_sout.p, D::kConvLayerElems);
        const auto ref_st = download<__nv_bfloat16>(k::gdn_conv_state(pool, 0, 0), D::kConvLayerElems);

        float max_y = 0.0f, max_s = 0.0f;
        for (std::size_t i = 0; i < pre_y.size(); ++i) {
            max_y = std::max(max_y, std::fabs(__bfloat162float(pre_y[i]) - __bfloat162float(ref_y[i])));
        }
        for (std::size_t i = 0; i < pre_st.size(); ++i) {
            max_s = std::max(max_s, std::fabs(__bfloat162float(pre_st[i]) - __bfloat162float(ref_st[i])));
        }
        std::cout << "  GDN conv tiled TP=" << TP << " T=" << T << " max_y=" << max_y
                  << " max_s=" << max_s << "\n";
        require(max_y == 0.0f && max_s == 0.0f, "tiled GDN conv1d must be bit-exact with decode");
    }
}

// ---------------------------------------------------------------------------------------------
// 2. Tensor-Core chunk-64 WY GDN prefill vs sequential gdn_recurrent_decode
template <int TP>
void test_gdn_wy_prefill() {
    using D = k::gdn_dims::Sharded<TP>;
    std::mt19937 rng(200 + TP);
    const std::vector<int> widths = {64, 128, 300, 1024};

    const std::size_t pool_bytes = k::gdn_state_pool_bytes(1, TP, 1);
    DeviceBuffer d_pool_mem(pool_bytes);
    k::GdnStatePool pool = k::gdn_state_pool_bind(d_pool_mem.p, pool_bytes, 1, TP, 1);
    DeviceBuffer d_ctrl(sizeof(k::GdnStepControl));
    k::GdnStepControl ctrl{0, 0, 1, 0};
    CUDA_CHECK(cudaMemcpy(d_ctrl.p, &ctrl, sizeof(ctrl), cudaMemcpyHostToDevice));

    for (int T : widths) {
        const auto h_conv  = rand_bf16(std::size_t(T) * D::kConvChannels, rng, 0.5f);
        const auto h_g     = rand_f32(std::size_t(T) * D::kValueHeads, rng, -0.15f, -0.005f);
        const auto h_beta  = rand_f32(std::size_t(T) * D::kValueHeads, rng, 0.05f, 0.9f);
        const auto h_s0    = rand_f32(D::kRecurrentLayerElems, rng, -0.25f, 0.25f);

        const std::size_t ws_bytes = k::gdn_prefill_workspace_bytes(T, TP);
        DeviceBuffer d_conv(h_conv.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_g(h_g.size() * sizeof(float));
        DeviceBuffer d_beta(h_beta.size() * sizeof(float));
        DeviceBuffer d_sin(h_s0.size() * sizeof(float));
        DeviceBuffer d_sout(h_s0.size() * sizeof(float));
        DeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));
        DeviceBuffer d_out_pre(std::size_t(T) * D::kValueDim * sizeof(__nv_bfloat16));
        DeviceBuffer d_out_ref(std::size_t(T) * D::kValueDim * sizeof(__nv_bfloat16));
        upload(d_conv, h_conv);
        upload(d_g, h_g);
        upload(d_beta, h_beta);
        upload(d_sin, h_s0);

        k::gdn_prefill(static_cast<const __nv_bfloat16*>(d_conv.p),
                       static_cast<const float*>(d_g.p), static_cast<const float*>(d_beta.p),
                       static_cast<const float*>(d_sin.p), static_cast<float*>(d_sout.p),
                       static_cast<__nv_bfloat16*>(d_out_pre.p), T, d_ws.p, ws_bytes, nullptr, TP);

        CUDA_CHECK(cudaMemcpy(k::gdn_recurrent_state(pool, 0, 0), h_s0.data(),
                              h_s0.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int t = 0; t < T; ++t) {
            k::gdn_recurrent_decode(
                static_cast<const __nv_bfloat16*>(d_conv.p) + std::size_t(t) * D::kConvChannels,
                static_cast<const float*>(d_g.p) + std::size_t(t) * D::kValueHeads,
                static_cast<const float*>(d_beta.p) + std::size_t(t) * D::kValueHeads, pool, 0,
                static_cast<const k::GdnStepControl*>(d_ctrl.p),
                static_cast<__nv_bfloat16*>(d_out_ref.p) + std::size_t(t) * D::kValueDim, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        const auto pre_y  = download<__nv_bfloat16>(d_out_pre.p, std::size_t(T) * D::kValueDim);
        const auto ref_y  = download<__nv_bfloat16>(d_out_ref.p, std::size_t(T) * D::kValueDim);
        const auto pre_st = download<float>(d_sout.p, D::kRecurrentLayerElems);
        const auto ref_st = download<float>(k::gdn_recurrent_state(pool, 0, 0), D::kRecurrentLayerElems);

        double err_y = 0.0, ref_y_sq = 0.0, max_abs_y = 0.0;
        for (std::size_t i = 0; i < pre_y.size(); ++i) {
            const double a = __bfloat162float(pre_y[i]);
            const double b = __bfloat162float(ref_y[i]);
            max_abs_y      = std::max(max_abs_y, std::fabs(a - b));
            err_y += (a - b) * (a - b);
            ref_y_sq += b * b;
        }
        double err_s = 0.0, ref_s_sq = 0.0, max_abs_s = 0.0;
        for (std::size_t i = 0; i < pre_st.size(); ++i) {
            const double a = pre_st[i];
            const double b = ref_st[i];
            max_abs_s      = std::max(max_abs_s, std::fabs(a - b));
            err_s += (a - b) * (a - b);
            ref_s_sq += b * b;
        }
        const double rmse_y = std::sqrt(err_y / std::max(ref_y_sq, 1e-12));
        const double rmse_s = std::sqrt(err_s / std::max(ref_s_sq, 1e-12));
        std::cout << "  GDN TC-WY TP=" << TP << " T=" << T << " y_max=" << max_abs_y
                  << " y_rmse=" << rmse_y << " s_max=" << max_abs_s << " s_rmse=" << rmse_s << "\n";
        require(max_abs_y < 2e-2 && rmse_y < 5e-3, "GDN TC-WY output parity failed");
        require(max_abs_s < 2e-2 && rmse_s < 5e-3, "GDN TC-WY state parity failed");
    }
}

// ---------------------------------------------------------------------------------------------
// 3. Multi-query (BQ=16) QSA prefill (dense + boundary + sparse union, BF16 & K8V8, linear & paged)
void test_qsa_bq16_case(k::QsaKvFormat fmt, int tp, int T, bool paged) {
    std::mt19937 rng(300 + int(fmt) * 31 + tp * 17 + T + (paged ? 1 : 0));
    const int q_heads  = 16 / tp;
    const int kv_heads = 2 / tp;
    const int qkv_ld   = q_heads * 512 + kv_heads * 512;
    const int o_dim    = q_heads * 256;
    const int cap      = ((T + 63) / 64) * 64;
    const int num_pg   = cap / 64;

    const auto h_qkv    = rand_bf16(std::size_t(T) * qkv_ld, rng, 0.5f);
    const auto h_idx    = rand_bf16(std::size_t(T) * dims::kIndexerRows, rng, 0.5f);
    const auto h_qnorm  = rand_f32(256, rng, 0.7f, 1.3f);
    const auto h_knorm  = rand_f32(256, rng, 0.7f, 1.3f);
    const auto h_iqnorm = rand_f32(128, rng, 0.7f, 1.3f);
    const auto h_iknorm = rand_f32(128, rng, 0.7f, 1.3f);
    std::vector<int32_t> h_pos(T);
    std::iota(h_pos.begin(), h_pos.end(), 0);

    const std::size_t kv_bytes   = k::qsa_kv_layer_bytes(fmt, cap, tp);
    const std::size_t idx_state  = k::indexer_state_bytes(cap);
    const std::size_t ring_bytes = std::size_t(k::kQsaIndexerRing) * 128 * sizeof(__nv_bfloat16);
    const std::size_t blk_bytes  = idx_state - ring_bytes;
    const std::size_t idx_ws_b   = k::indexer_score_workspace_bytes(T, cap / 4);
    const std::size_t attn_ws_b  = k::qsa_attention_workspace_bytes(T, tp);

    DeviceBuffer d_kv(kv_bytes);
    DeviceBuffer d_ring(ring_bytes);
    DeviceBuffer d_bk(blk_bytes);
    DeviceBuffer d_qkv(h_qkv.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_idx(h_idx.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_q(std::size_t(T) * o_dim * sizeof(__nv_bfloat16));
    DeviceBuffer d_k(std::size_t(T) * kv_heads * 256 * sizeof(__nv_bfloat16));
    DeviceBuffer d_qidx(std::size_t(T) * 512 * sizeof(__nv_bfloat16));
    DeviceBuffer d_qnorm(256 * sizeof(float));
    DeviceBuffer d_knorm(256 * sizeof(float));
    DeviceBuffer d_iqnorm(128 * sizeof(float));
    DeviceBuffer d_iknorm(128 * sizeof(float));
    DeviceBuffer d_pos(std::size_t(T) * sizeof(int32_t));
    DeviceBuffer d_sel(std::size_t(T) * 512 * sizeof(int32_t));
    DeviceBuffer d_cnt(std::size_t(T) * sizeof(int32_t));
    DeviceBuffer d_idx_ws(std::max<std::size_t>(idx_ws_b, 256));
    DeviceBuffer d_attn_ws(std::max<std::size_t>(attn_ws_b, 256));
    DeviceBuffer d_out_pre(std::size_t(T) * o_dim * sizeof(__nv_bfloat16));
    DeviceBuffer d_out_ref(std::size_t(o_dim) * sizeof(__nv_bfloat16));

    CUDA_CHECK(cudaMemset(d_kv.p, 0, kv_bytes));
    CUDA_CHECK(cudaMemset(d_ring.p, 0, ring_bytes));
    CUDA_CHECK(cudaMemset(d_bk.p, 0, blk_bytes));
    upload(d_qkv, h_qkv);
    upload(d_idx, h_idx);
    upload(d_qnorm, h_qnorm);
    upload(d_knorm, h_knorm);
    upload(d_iqnorm, h_iqnorm);
    upload(d_iknorm, h_iknorm);
    upload(d_pos, h_pos);

    k::PageTableView pt{};
    DeviceBuffer d_pt(std::max<std::size_t>(std::size_t(num_pg) * sizeof(int32_t), 16));
    DeviceBuffer d_slot(sizeof(int32_t));
    if (paged) {
        std::vector<int32_t> perm(num_pg);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        upload(d_pt, perm);
        int32_t slot0 = 0;
        CUDA_CHECK(cudaMemcpy(d_slot.p, &slot0, sizeof(int32_t), cudaMemcpyHostToDevice));
        pt.tables      = static_cast<const int32_t*>(d_pt.p);
        pt.single_slot = static_cast<const int32_t*>(d_slot.p);
        pt.stride      = num_pg;
    }

    k::QsaKvCache cache = k::qsa_kv_cache_view(fmt, d_kv.p, cap, tp);
    k::qsa_qk_norm_rope_kv_append(cache, static_cast<const __nv_bfloat16*>(d_qkv.p),
                                  static_cast<const float*>(d_qnorm.p),
                                  static_cast<const float*>(d_knorm.p),
                                  static_cast<const int32_t*>(d_pos.p), T,
                                  static_cast<__nv_bfloat16*>(d_q.p),
                                  static_cast<__nv_bfloat16*>(d_k.p), nullptr, pt);
    k::indexer_prepare(static_cast<const __nv_bfloat16*>(d_idx.p),
                       static_cast<const int32_t*>(d_pos.p), T,
                       static_cast<const float*>(d_iqnorm.p),
                       static_cast<const float*>(d_iknorm.p),
                       static_cast<__nv_bfloat16*>(d_ring.p),
                       static_cast<__nv_bfloat16*>(d_bk.p),
                       static_cast<__nv_bfloat16*>(d_qidx.p), nullptr, pt);
    k::indexer_score_topk(static_cast<const __nv_bfloat16*>(d_qidx.p),
                          static_cast<const __nv_bfloat16*>(d_bk.p),
                          static_cast<const int32_t*>(d_pos.p), T, cap / 4, d_idx_ws.p, idx_ws_b,
                          static_cast<int32_t*>(d_sel.p), static_cast<int32_t*>(d_cnt.p), nullptr,
                          pt);

    // Run BQ=16 prefill kernel (T > 16).
    k::qsa_attention(cache, static_cast<const __nv_bfloat16*>(d_q.p),
                     static_cast<const __nv_bfloat16*>(d_qkv.p),
                     static_cast<const int32_t*>(d_pos.p), static_cast<const int32_t*>(d_sel.p),
                     static_cast<const int32_t*>(d_cnt.p), T, d_attn_ws.p, attn_ws_b,
                     static_cast<__nv_bfloat16*>(d_out_pre.p), nullptr, pt);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto pre_all = download<__nv_bfloat16>(d_out_pre.p, std::size_t(T) * o_dim);

    // Sample positions spanning first tile, partial tail, and dense/sparse boundary (p=2050/2051).
    std::vector<int> sample_pos = {0, 1, 15, 16, T / 2, T - 2, T - 1};
    if (T > 2052) {
        sample_pos.push_back(2047);
        sample_pos.push_back(2048);
        sample_pos.push_back(2050);
        sample_pos.push_back(2051);
        sample_pos.push_back(2052);
    }
    std::sort(sample_pos.begin(), sample_pos.end());
    sample_pos.erase(std::unique(sample_pos.begin(), sample_pos.end()), sample_pos.end());

    double max_abs = 0.0, err_sq = 0.0, ref_sq = 0.0;
    for (int t : sample_pos) {
        if (t < 0 || t >= T) continue;
        // tokens=1 dispatches to reference qsa_attention_kernel.
        k::qsa_attention(cache,
                         static_cast<const __nv_bfloat16*>(d_q.p) + std::size_t(t) * o_dim,
                         static_cast<const __nv_bfloat16*>(d_qkv.p) + std::size_t(t) * qkv_ld,
                         static_cast<const int32_t*>(d_pos.p) + t,
                         static_cast<const int32_t*>(d_sel.p) + std::size_t(t) * 512,
                         static_cast<const int32_t*>(d_cnt.p) + t, 1, d_attn_ws.p, attn_ws_b,
                         static_cast<__nv_bfloat16*>(d_out_ref.p), nullptr, pt);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto ref_row = download<__nv_bfloat16>(d_out_ref.p, o_dim);
        for (int i = 0; i < o_dim; ++i) {
            const double a = __bfloat162float(pre_all[std::size_t(t) * o_dim + i]);
            const double b = __bfloat162float(ref_row[i]);
            max_abs        = std::max(max_abs, std::fabs(a - b));
            err_sq += (a - b) * (a - b);
            ref_sq += b * b;
        }
    }
    const double rmse = std::sqrt(err_sq / std::max(ref_sq, 1e-12));
    std::cout << "  QSA BQ16 fmt=" << (fmt == k::QsaKvFormat::BF16 ? "BF16" : "K8V8")
              << " TP=" << tp << " T=" << T << (paged ? " paged" : " linear")
              << " max_abs=" << max_abs << " rel_rmse=" << rmse << "\n";
    require(max_abs < 1.5e-2 && rmse < 3e-3, "QSA BQ=16 prefill parity failed");
}

}  // namespace

int main() {
    std::cout << "[test_ampere_prefill]\n";
    test_gdn_conv_tiled<1>();
    test_gdn_conv_tiled<2>();
    test_gdn_wy_prefill<1>();
    test_gdn_wy_prefill<2>();
    for (int tp : {1, 2}) {
        for (k::QsaKvFormat fmt : {k::QsaKvFormat::BF16, k::QsaKvFormat::K8V8}) {
            test_qsa_bq16_case(fmt, tp, 64, false);
            test_qsa_bq16_case(fmt, tp, 198, true);
            test_qsa_bq16_case(fmt, tp, 2064, true);
            test_qsa_bq16_case(fmt, tp, 4096, true);
        }
    }
    std::cout << "PASS\n";
    return 0;
}
