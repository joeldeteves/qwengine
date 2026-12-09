#include "core/device.h"
#include "core/model_dims.h"
#include "core/tree_spec.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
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

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));             \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    std::size_t n = 0;
    explicit DevBuf(std::size_t count) : n(count) {
        if (count > 0) CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    }
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const std::vector<T>& h) {
        CUDA_CHECK(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void upload_one(const T& v) {
        CUDA_CHECK(cudaMemcpy(ptr, &v, sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> h(n);
        if (n > 0) CUDA_CHECK(cudaMemcpy(h.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
    void zero() {
        if (n > 0) CUDA_CHECK(cudaMemset(ptr, 0, n * sizeof(T)));
    }
};

// Nontrivial 16-node branching tree (depths 0..5, multiple sibling branches):
//   0 -> {1 -> {2 -> {3 -> 4, 5}, 6 -> 7 -> {8, 9 -> 10}}, 11 -> {12 -> 13, 14 -> 15}}
TreeSpecDev make_branching_tree_16() {
    const std::int8_t parents[16] = {
        -1, 0, 1, 2, 3, 2, 1, 6, 7, 7, 9, 0, 11, 12, 11, 14
    };
    return make_tree_spec_host(parents, 16);
}

std::vector<int> path_to_node(const TreeSpecDev& t, int node) {
    std::vector<int> p;
    for (int cur = node; cur >= 0; cur = static_cast<int>(t.parent[cur])) p.push_back(cur);
    std::reverse(p.begin(), p.end());
    return p;
}

float max_abs_diff_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    float mx = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i])));
    }
    return mx;
}

// =========================================================================
// Test 1: GDN conv_record_tree + TreeWY recurrent_record_tree + gdn_fold
// =========================================================================
void test_gdn_tree() {
    std::printf("[Test 1] GDN conv_record_tree + TreeWY + gdn_fold...\n");
    constexpr int T       = 16;
    constexpr int TP      = 1;
    constexpr int kLayers = 1;
    const TreeSpecDev h_tree = make_branching_tree_16();
    DevBuf<TreeSpecDev> d_tree(1);
    d_tree.upload_one(h_tree);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> g_dist(-1.5f, -0.05f);
    std::uniform_real_distribution<float> b_dist(0.05f, 0.95f);

    std::vector<__nv_bfloat16> h_qkvz(T * gdn_dims::kQkvzLd);
    std::vector<float> h_conv_w(gdn_dims::kConvChannels * 4);
    std::vector<__nv_bfloat16> h_conv_init(gdn_dims::kConvLayerElems);
    std::vector<float> h_S_init(gdn_dims::kRecurrentLayerElems);
    std::vector<float> h_g(T * gdn_dims::kValueHeads);
    std::vector<float> h_beta(T * gdn_dims::kValueHeads);

    for (auto& x : h_qkvz) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_conv_w) x = dist(rng);
    for (auto& x : h_conv_init) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_S_init) x = dist(rng);
    for (auto& x : h_g) x = g_dist(rng);
    for (auto& x : h_beta) x = b_dist(rng);

    const std::size_t pool_bytes = gdn_state_pool_bytes(2, TP, kLayers);
    const std::size_t rec_bytes  = gdn_records_bytes(TP, kLayers);
    DevBuf<std::uint8_t> d_pool_tree_mem(pool_bytes), d_pool_ref_mem(pool_bytes);
    DevBuf<std::uint8_t> d_rec_mem(rec_bytes);
    d_pool_tree_mem.zero();
    d_pool_ref_mem.zero();
    d_rec_mem.zero();

    GdnStatePool pool_tree = gdn_state_pool_bind(d_pool_tree_mem.ptr, pool_bytes, 2, TP, kLayers);
    GdnStatePool pool_ref  = gdn_state_pool_bind(d_pool_ref_mem.ptr, pool_bytes, 2, TP, kLayers);
    GdnRecords recs        = gdn_records_bind(d_rec_mem.ptr, rec_bytes, TP, kLayers);

    CUDA_CHECK(cudaMemcpy(gdn_conv_state(pool_tree, 0, 0), h_conv_init.data(),
                          h_conv_init.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gdn_recurrent_state(pool_tree, 0, 0), h_S_init.data(),
                          h_S_init.size() * sizeof(float), cudaMemcpyHostToDevice));

    DevBuf<__nv_bfloat16> d_qkvz(h_qkvz.size());
    DevBuf<float> d_conv_w(h_conv_w.size()), d_g(h_g.size()), d_beta(h_beta.size());
    DevBuf<__nv_bfloat16> d_conv_out_tree(T * gdn_dims::kConvChannels);
    DevBuf<__nv_bfloat16> d_core_tree(T * gdn_dims::kValueDim);
    d_qkvz.upload(h_qkvz);
    d_conv_w.upload(h_conv_w);
    d_g.upload(h_g);
    d_beta.upload(h_beta);

    GdnStepControl h_ctrl{0, 1, 0, 0};
    DevBuf<GdnStepControl> d_ctrl(1);
    d_ctrl.upload_one(h_ctrl);

    // Run tree conv + TreeWY recurrent record
    gdn_conv_record_tree(d_qkvz.ptr, d_conv_w.ptr, pool_tree, 0, d_ctrl.ptr, d_tree.ptr, recs, T,
                         d_conv_out_tree.ptr, nullptr);
    gdn_recurrent_record_tree(d_conv_out_tree.ptr, d_g.ptr, d_beta.ptr, pool_tree, 0, d_ctrl.ptr,
                              d_tree.ptr, recs, T, d_core_tree.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto h_conv_tree = d_conv_out_tree.download();
    const auto h_core_tree = d_core_tree.download();

    // Verify EVERY node against sequential T=1 along its root-to-node path!
    DevBuf<__nv_bfloat16> d_conv_out_1(gdn_dims::kConvChannels);
    DevBuf<__nv_bfloat16> d_core_1(gdn_dims::kValueDim);
    GdnStepControl h_ref_ctrl{0, 0, 1, 0};
    DevBuf<GdnStepControl> d_ref_ctrl(1);
    d_ref_ctrl.upload_one(h_ref_ctrl);

    float max_conv_err = 0.0f;
    float max_rec_err  = 0.0f;
    for (int node = 0; node < T; ++node) {
        const auto path = path_to_node(h_tree, node);
        CUDA_CHECK(cudaMemcpy(gdn_conv_state(pool_ref, 0, 0), h_conv_init.data(),
                              h_conv_init.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn_recurrent_state(pool_ref, 0, 0), h_S_init.data(),
                              h_S_init.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int p : path) {
            gdn_conv_decode(d_qkvz.ptr + p * gdn_dims::kQkvzLd, d_conv_w.ptr, pool_ref, 0,
                            d_ref_ctrl.ptr, d_conv_out_1.ptr, nullptr);
            gdn_recurrent_decode(d_conv_out_1.ptr, d_g.ptr + p * gdn_dims::kValueHeads,
                                 d_beta.ptr + p * gdn_dims::kValueHeads, pool_ref, 0,
                                 d_ref_ctrl.ptr, d_core_1.ptr, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto ref_conv = d_conv_out_1.download();
        const auto ref_core = d_core_1.download();
        for (int i = 0; i < gdn_dims::kConvChannels; ++i) {
            max_conv_err = std::max(
                max_conv_err,
                std::fabs(__bfloat162float(h_conv_tree[node * gdn_dims::kConvChannels + i]) -
                          __bfloat162float(ref_conv[i])));
        }
        for (int i = 0; i < gdn_dims::kValueDim; ++i) {
            max_rec_err = std::max(
                max_rec_err,
                std::fabs(__bfloat162float(h_core_tree[node * gdn_dims::kValueDim + i]) -
                          __bfloat162float(ref_core[i])));
        }
    }
    std::printf("  GDN Tree vs Sequential T=1: max_conv_err=%.6e  max_rec_err=%.6e\n",
                max_conv_err, max_rec_err);
    CHECK_TRUE(max_conv_err == 0.0f, "GDN conv_record_tree not bit-exact!");
    CHECK_TRUE(max_rec_err < 5e-3f, "GDN TreeWY recurrent_record_tree error too large!");

    // Now test gdn_fold along a branching winning path: [0, 1, 6, 7, 9, 10] (length 6)
    const std::vector<std::int8_t> h_win = {0, 1, 6, 7, 9, 10};
    DevBuf<std::int8_t> d_win(h_win.size());
    d_win.upload(h_win);
    h_ctrl.commit = static_cast<std::int32_t>(h_win.size());
    d_ctrl.upload_one(h_ctrl);

    gdn_fold(pool_tree, recs, d_ctrl.ptr, T, nullptr, 0, kLayers, d_win.ptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Reference: sequential T=1 along [0, 1, 6, 7, 9, 10]
    CUDA_CHECK(cudaMemcpy(gdn_conv_state(pool_ref, 0, 0), h_conv_init.data(),
                          h_conv_init.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gdn_recurrent_state(pool_ref, 0, 0), h_S_init.data(),
                          h_S_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (std::int8_t p : h_win) {
        gdn_conv_decode(d_qkvz.ptr + p * gdn_dims::kQkvzLd, d_conv_w.ptr, pool_ref, 0,
                        d_ref_ctrl.ptr, d_conv_out_1.ptr, nullptr);
        gdn_recurrent_decode(d_conv_out_1.ptr, d_g.ptr + p * gdn_dims::kValueHeads,
                             d_beta.ptr + p * gdn_dims::kValueHeads, pool_ref, 0, d_ref_ctrl.ptr,
                             d_core_1.ptr, nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> fold_cs(gdn_dims::kConvLayerElems), ref_cs(gdn_dims::kConvLayerElems);
    std::vector<float> fold_S(gdn_dims::kRecurrentLayerElems), ref_S(gdn_dims::kRecurrentLayerElems);
    CUDA_CHECK(cudaMemcpy(fold_cs.data(), gdn_conv_state(pool_tree, 1, 0),
                          fold_cs.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_cs.data(), gdn_conv_state(pool_ref, 0, 0),
                          ref_cs.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(fold_S.data(), gdn_recurrent_state(pool_tree, 1, 0),
                          fold_S.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_S.data(), gdn_recurrent_state(pool_ref, 0, 0),
                          ref_S.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const int cs_diff = std::memcmp(fold_cs.data(), ref_cs.data(), fold_cs.size() * sizeof(__nv_bfloat16));
    float max_S_err = 0.0f;
    for (std::size_t i = 0; i < fold_S.size(); ++i) {
        max_S_err = std::max(max_S_err, std::fabs(fold_S[i] - ref_S[i]));
    }
    std::printf("  GDN Fold vs Sequential: conv_state_memcmp=%d  max_S_err=%.6e\n",
                cs_diff, max_S_err);
    CHECK_TRUE(cs_diff == 0, "GDN folded conv_state not bit-exact!");
    CHECK_TRUE(max_S_err == 0.0f, "GDN folded S state not bit-exact!");
    std::printf("  [PASS] Test 1 (GDN TreeWY + Conv + Fold)\n");
}

// =========================================================================
// Test 2: PLE ple_mix_tree + ple_fold
// =========================================================================
void test_ple_tree() {
    std::printf("[Test 2] PLE ple_mix_tree + ple_fold...\n");
    constexpr int T        = 16;
    constexpr int kHidden  = dims::kHidden;          // 2048
    constexpr int kTotal   = 4 * kHidden;            // 8192
    constexpr int kCsElems = 9 * kTotal;
    const TreeSpecDev h_tree = make_branching_tree_16();
    DevBuf<TreeSpecDev> d_tree(1);
    d_tree.upload_one(h_tree);

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

    std::vector<float> h_X(T * kTotal);
    std::vector<__nv_bfloat16> h_K(T * kTotal), h_V(T * kHidden);
    std::vector<float> h_nk(kTotal), h_nq(kTotal), h_nc(kTotal), h_cw(kTotal * 4);
    std::vector<__nv_bfloat16> h_cs_init(kCsElems);
    for (auto& x : h_X) x = dist(rng);
    for (auto& x : h_K) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_V) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_nk) x = 1.0f + dist(rng);
    for (auto& x : h_nq) x = 1.0f + dist(rng);
    for (auto& x : h_nc) x = 1.0f + dist(rng);
    for (auto& x : h_cw) x = dist(rng);
    for (auto& x : h_cs_init) x = __float2bfloat16_rn(dist(rng));

    DevBuf<float> d_X_tree(h_X.size()), d_X_1(kTotal);
    DevBuf<__nv_bfloat16> d_K(h_K.size()), d_V(h_V.size());
    DevBuf<float> d_nk(kTotal), d_nq(kTotal), d_nc(kTotal), d_cw(kTotal * 4);
    DevBuf<__nv_bfloat16> d_cs_tree(kCsElems), d_cs_ref(kCsElems);
    DevBuf<__nv_bfloat16> d_rec(T * kTotal), d_rec_1(kTotal);
    const std::size_t ws_b = ple_mix_workspace_bytes(T);
    DevBuf<std::uint8_t> d_ws(ws_b);

    d_X_tree.upload(h_X);
    d_K.upload(h_K);
    d_V.upload(h_V);
    d_nk.upload(h_nk);
    d_nq.upload(h_nq);
    d_nc.upload(h_nc);
    d_cw.upload(h_cw);
    d_cs_tree.upload(h_cs_init);

    PleMixWeights w{d_nk.ptr, d_nq.ptr, d_nc.ptr, d_cw.ptr};
    ple_mix_tree(d_X_tree.ptr, d_K.ptr, d_V.ptr, w, d_cs_tree.ptr, d_rec.ptr, d_tree.ptr, T,
                 d_ws.ptr, ws_b, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto h_X_out = d_X_tree.download();

    float max_err = 0.0f;
    for (int node = 0; node < T; ++node) {
        const auto path = path_to_node(h_tree, node);
        d_cs_ref.upload(h_cs_init);
        for (int p : path) {
            CUDA_CHECK(cudaMemcpy(d_X_1.ptr, h_X.data() + p * kTotal, kTotal * sizeof(float),
                                  cudaMemcpyHostToDevice));
            ple_mix(d_X_1.ptr, d_K.ptr + p * kTotal, d_V.ptr + p * kHidden, w, d_cs_ref.ptr,
                    d_rec_1.ptr, 1, true, d_ws.ptr, ws_b, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto ref_1 = d_X_1.download();
        for (int i = 0; i < kTotal; ++i) {
            max_err = std::max(max_err, std::fabs(h_X_out[node * kTotal + i] - ref_1[i]));
        }
    }
    std::printf("  PLE Tree vs Sequential T=1: max_err=%.6e\n", max_err);
    CHECK_TRUE(max_err == 0.0f, "PLE ple_mix_tree not bit-exact!");

    const std::vector<std::int8_t> h_win = {0, 1, 6, 7, 9, 10};
    DevBuf<std::int8_t> d_win(h_win.size());
    d_win.upload(h_win);
    DevBuf<std::int32_t> d_commit(1);
    d_commit.upload_one(static_cast<std::int32_t>(h_win.size()));

    ple_fold(d_cs_tree.ptr, d_rec.ptr, d_commit.ptr, T, nullptr, nullptr, d_win.ptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    d_cs_ref.upload(h_cs_init);
    for (std::int8_t p : h_win) {
        CUDA_CHECK(cudaMemcpy(d_X_1.ptr, h_X.data() + p * kTotal, kTotal * sizeof(float),
                              cudaMemcpyHostToDevice));
        ple_mix(d_X_1.ptr, d_K.ptr + p * kTotal, d_V.ptr + p * kHidden, w, d_cs_ref.ptr,
                d_rec_1.ptr, 1, true, d_ws.ptr, ws_b, nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto fold_cs = d_cs_tree.download();
    const auto ref_cs  = d_cs_ref.download();
    const int cs_diff  = std::memcmp(fold_cs.data(), ref_cs.data(), fold_cs.size() * sizeof(__nv_bfloat16));
    std::printf("  PLE Fold vs Sequential: conv_state_memcmp=%d\n", cs_diff);
    CHECK_TRUE(cs_diff == 0, "PLE folded conv_state not bit-exact!");
    std::printf("  [PASS] Test 2 (PLE Tree + Fold)\n");
}

// =========================================================================
// Test 3: QSA Tree (RoPE(depth) + ancestor_mask + KV compact + indexer fold)
// =========================================================================
void test_qsa_tree_format(QsaKvFormat fmt, const char* name) {
    std::printf("[Test 3 - %s] QSA Tree RoPE + ancestor_mask + KV compact + indexer fold...\n", name);
    constexpr int T       = 16;
    constexpr int p0      = 10;  // crosses 4-token block boundary 12 during commit!
    constexpr int cap     = 128;
    constexpr int TP      = 1;
    constexpr int qkv_ld  = 16 * 512 + 2 * 256 + 2 * 256;  // 9216
    constexpr int out_ld  = 16 * 256;                      // 4096
    constexpr int idx_ld  = 5 * 128;                       // 640

    const TreeSpecDev h_tree = make_branching_tree_16();
    DevBuf<TreeSpecDev> d_tree(1);
    d_tree.upload_one(h_tree);

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

    std::vector<__nv_bfloat16> h_prefix_qkv(p0 * qkv_ld);
    std::vector<__nv_bfloat16> h_prefix_idx(p0 * idx_ld);
    std::vector<__nv_bfloat16> h_tree_qkv(T * qkv_ld);
    std::vector<__nv_bfloat16> h_tree_idx(T * idx_ld);
    std::vector<float> h_qn(256, 1.0f), h_kn(256, 1.0f), h_iqn(128, 1.0f), h_ikn(128, 1.0f);
    for (auto& x : h_prefix_qkv) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_prefix_idx) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_tree_qkv) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_tree_idx) x = __float2bfloat16_rn(dist(rng));

    const std::size_t kv_bytes  = qsa_kv_layer_bytes(fmt, cap, TP);
    const std::size_t idx_bytes = indexer_state_bytes(cap);
    const std::size_t attn_ws_b = qsa_attention_workspace_bytes(T, TP);
    const std::size_t idx_ws_b  = indexer_score_workspace_bytes(T, cap / 4);

    DevBuf<std::uint8_t> d_kv_tree(kv_bytes), d_kv_ref(kv_bytes);
    DevBuf<std::uint8_t> d_idx_tree(idx_bytes), d_idx_ref(idx_bytes);
    d_kv_tree.zero();
    d_kv_ref.zero();
    d_idx_tree.zero();
    d_idx_ref.zero();

    QsaKvCache kv_tree = qsa_kv_cache_view(fmt, d_kv_tree.ptr, cap, TP);
    QsaKvCache kv_ref  = qsa_kv_cache_view(fmt, d_kv_ref.ptr, cap, TP);
    auto* ring_tree = reinterpret_cast<__nv_bfloat16*>(d_idx_tree.ptr);
    auto* blk_tree  = ring_tree + kQsaIndexerRing * 128;
    auto* ring_ref  = reinterpret_cast<__nv_bfloat16*>(d_idx_ref.ptr);
    auto* blk_ref   = ring_ref + kQsaIndexerRing * 128;

    DevBuf<__nv_bfloat16> d_pref_qkv(h_prefix_qkv.size()), d_pref_idx(h_prefix_idx.size());
    DevBuf<__nv_bfloat16> d_tree_qkv(h_tree_qkv.size()), d_tree_idx(h_tree_idx.size());
    DevBuf<float> d_qn(256), d_kn(256), d_iqn(128), d_ikn(128);
    d_pref_qkv.upload(h_prefix_qkv);
    d_pref_idx.upload(h_prefix_idx);
    d_tree_qkv.upload(h_tree_qkv);
    d_tree_idx.upload(h_tree_idx);
    d_qn.upload(h_qn);
    d_kn.upload(h_kn);
    d_iqn.upload(h_iqn);
    d_ikn.upload(h_ikn);

    DevBuf<__nv_bfloat16> d_q(T * 16 * 256), d_k_scr(T * 2 * 256), d_q_idx(T * 4 * 128);
    DevBuf<__nv_bfloat16> d_idx_raw(T * 128);
    DevBuf<std::int32_t> d_sel(T * 512), d_cnt(T);
    DevBuf<std::uint8_t> d_attn_ws(std::max<std::size_t>(attn_ws_b, 256));
    DevBuf<std::uint8_t> d_idx_ws(std::max<std::size_t>(idx_ws_b, 256));
    DevBuf<__nv_bfloat16> d_out_tree(T * out_ld), d_out_1(out_ld);

    std::vector<std::int32_t> h_pref_pos(p0);
    for (int i = 0; i < p0; ++i) h_pref_pos[i] = i;
    DevBuf<std::int32_t> d_pref_pos(p0);
    d_pref_pos.upload(h_pref_pos);
    qsa_qk_norm_rope_kv_append(kv_tree, d_pref_qkv.ptr, d_qn.ptr, d_kn.ptr, d_pref_pos.ptr, p0,
                               d_q.ptr, d_k_scr.ptr, nullptr);
    indexer_prepare(d_pref_idx.ptr, d_pref_pos.ptr, p0, d_iqn.ptr, d_ikn.ptr, ring_tree, blk_tree,
                    d_q_idx.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto kv_pref_snap  = d_kv_tree.download();
    const auto idx_pref_snap = d_idx_tree.download();

    std::vector<std::int32_t> h_tree_pos(T);
    for (int i = 0; i < T; ++i) h_tree_pos[i] = p0 + i;
    DevBuf<std::int32_t> d_tree_pos(T);
    d_tree_pos.upload(h_tree_pos);

    QsaRopeView rope_tree{};
    rope_tree.tree = d_tree.ptr;
    qsa_qk_norm_rope_kv_append(kv_tree, d_tree_qkv.ptr, d_qn.ptr, d_kn.ptr, d_tree_pos.ptr, T,
                               d_q.ptr, d_k_scr.ptr, nullptr, {}, rope_tree);
    indexer_prepare_tree(d_tree_idx.ptr, d_tree_pos.ptr, T, d_iqn.ptr, d_ikn.ptr, ring_tree,
                         blk_tree, d_q_idx.ptr, d_idx_raw.ptr, d_tree.ptr, nullptr);
    indexer_score_topk(d_q_idx.ptr, blk_tree, d_tree_pos.ptr, T, cap / 4, d_idx_ws.ptr,
                       d_idx_ws.n, d_sel.ptr, d_cnt.ptr, nullptr, {}, d_tree.ptr);
    qsa_attention(kv_tree, d_q.ptr, d_tree_qkv.ptr, d_tree_pos.ptr, d_sel.ptr, d_cnt.ptr, T,
                  d_attn_ws.ptr, d_attn_ws.n, d_out_tree.ptr, nullptr, {}, d_tree.ptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto h_out_tree = d_out_tree.download();

    DevBuf<std::int32_t> d_pos_1(1);
    float max_attn_err = 0.0f;
    for (int node = 0; node < T; ++node) {
        const auto path = path_to_node(h_tree, node);
        d_kv_ref.upload(kv_pref_snap);
        d_idx_ref.upload(idx_pref_snap);
        for (int step = 0; step < static_cast<int>(path.size()); ++step) {
            const int n = path[step];
            d_pos_1.upload_one(p0 + step);
            qsa_qk_norm_rope_kv_append(kv_ref, d_tree_qkv.ptr + n * qkv_ld, d_qn.ptr, d_kn.ptr,
                                       d_pos_1.ptr, 1, d_q.ptr, d_k_scr.ptr, nullptr);
            indexer_prepare(d_tree_idx.ptr + n * idx_ld, d_pos_1.ptr, 1, d_iqn.ptr, d_ikn.ptr,
                            ring_ref, blk_ref, d_q_idx.ptr, nullptr);
            indexer_score_topk(d_q_idx.ptr, blk_ref, d_pos_1.ptr, 1, cap / 4, d_idx_ws.ptr,
                               d_idx_ws.n, d_sel.ptr, d_cnt.ptr, nullptr);
            qsa_attention(kv_ref, d_q.ptr, d_tree_qkv.ptr + n * qkv_ld, d_pos_1.ptr, d_sel.ptr,
                          d_cnt.ptr, 1, d_attn_ws.ptr, d_attn_ws.n, d_out_1.ptr, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto ref_1 = d_out_1.download();
        for (int i = 0; i < out_ld; ++i) {
            max_attn_err = std::max(
                max_attn_err,
                std::fabs(__bfloat162float(h_out_tree[node * out_ld + i]) -
                          __bfloat162float(ref_1[i])));
        }
    }
    std::printf("  QSA %s Tree vs Sequential T=1: max_attn_err=%.6e\n", name, max_attn_err);
    CHECK_TRUE(max_attn_err < 2e-3f, "QSA tree attention output mismatch!");

    const std::vector<std::int8_t> h_win = {0, 1, 6, 7, 9, 10};
    DevBuf<std::int8_t> d_win(h_win.size());
    d_win.upload(h_win);
    DevBuf<std::int32_t> d_commit(1);
    d_commit.upload_one(static_cast<std::int32_t>(h_win.size()));
    DevBuf<std::int32_t> d_base_pos(1);
    d_base_pos.upload_one(p0);

    qsa_kv_compact_tree(kv_tree, d_base_pos.ptr, d_win.ptr, d_commit.ptr, nullptr);
    indexer_fold_tree(d_idx_raw.ptr, d_base_pos.ptr, d_win.ptr, d_commit.ptr, d_ikn.ptr,
                      ring_tree, blk_tree, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    d_kv_ref.upload(kv_pref_snap);
    d_idx_ref.upload(idx_pref_snap);
    for (int step = 0; step < static_cast<int>(h_win.size()); ++step) {
        const int n = h_win[step];
        d_pos_1.upload_one(p0 + step);
        qsa_qk_norm_rope_kv_append(kv_ref, d_tree_qkv.ptr + n * qkv_ld, d_qn.ptr, d_kn.ptr,
                                   d_pos_1.ptr, 1, d_q.ptr, d_k_scr.ptr, nullptr);
        indexer_prepare(d_tree_idx.ptr + n * idx_ld, d_pos_1.ptr, 1, d_iqn.ptr, d_ikn.ptr,
                        ring_ref, blk_ref, d_q_idx.ptr, nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    d_pos_1.upload_one(p0 + static_cast<int>(h_win.size()));
    DevBuf<__nv_bfloat16> d_next_tree(out_ld), d_next_ref(out_ld);
    qsa_qk_norm_rope_kv_append(kv_tree, d_tree_qkv.ptr, d_qn.ptr, d_kn.ptr, d_pos_1.ptr, 1,
                               d_q.ptr, d_k_scr.ptr, nullptr);
    indexer_prepare(d_tree_idx.ptr, d_pos_1.ptr, 1, d_iqn.ptr, d_ikn.ptr, ring_tree, blk_tree,
                    d_q_idx.ptr, nullptr);
    indexer_score_topk(d_q_idx.ptr, blk_tree, d_pos_1.ptr, 1, cap / 4, d_idx_ws.ptr, d_idx_ws.n,
                       d_sel.ptr, d_cnt.ptr, nullptr);
    qsa_attention(kv_tree, d_q.ptr, d_tree_qkv.ptr, d_pos_1.ptr, d_sel.ptr, d_cnt.ptr, 1,
                  d_attn_ws.ptr, d_attn_ws.n, d_next_tree.ptr, nullptr);

    qsa_qk_norm_rope_kv_append(kv_ref, d_tree_qkv.ptr, d_qn.ptr, d_kn.ptr, d_pos_1.ptr, 1,
                               d_q.ptr, d_k_scr.ptr, nullptr);
    indexer_prepare(d_tree_idx.ptr, d_pos_1.ptr, 1, d_iqn.ptr, d_ikn.ptr, ring_ref, blk_ref,
                    d_q_idx.ptr, nullptr);
    indexer_score_topk(d_q_idx.ptr, blk_ref, d_pos_1.ptr, 1, cap / 4, d_idx_ws.ptr, d_idx_ws.n,
                       d_sel.ptr, d_cnt.ptr, nullptr);
    qsa_attention(kv_ref, d_q.ptr, d_tree_qkv.ptr, d_pos_1.ptr, d_sel.ptr, d_cnt.ptr, 1,
                  d_attn_ws.ptr, d_attn_ws.n, d_next_ref.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto next_t = d_next_tree.download();
    const auto next_r = d_next_ref.download();
    const float next_err = max_abs_diff_bf16(next_t, next_r);

    const auto idx_t = d_idx_tree.download();
    const auto idx_r = d_idx_ref.download();
    const int idx_diff = std::memcmp(idx_t.data(), idx_r.data(),
                                     (kQsaIndexerRing + 4) * 128 * sizeof(__nv_bfloat16));
    std::printf("  QSA %s Compact+Fold: next_tok_err=%.6e  indexer_memcmp=%d\n",
                name, next_err, idx_diff);
    CHECK_TRUE(next_err == 0.0f, "QSA post-compact next-token attention not bit-exact!");
    CHECK_TRUE(idx_diff == 0, "QSA folded indexer ring/block_keys not bit-exact!");
    std::printf("  [PASS] Test 3 - %s\n", name);
}

// =========================================================================
// Test 4: Head Lossless Tree Verify (Greedy + Stochastic 0.0 KLD)
// =========================================================================
void test_head_tree_verify() {
    std::printf("[Test 4] Head lossless tree verify (greedy + stochastic 0.0 KLD)...\n");
    constexpr int k = 15;
    constexpr int T = k + 1;
    constexpr int vocab = 1024;
    const TreeSpecDev h_tree = make_branching_tree_16();
    DevBuf<TreeSpecDev> d_tree(1);
    d_tree.upload_one(h_tree);

    std::vector<std::int32_t> h_drafts(k);
    for (int i = 0; i < k; ++i) h_drafts[i] = 100 + (i + 1);
    DevBuf<std::int32_t> d_drafts(k);
    d_drafts.upload(h_drafts);

    std::vector<std::int32_t> h_targets(T, 999);
    h_targets[0]  = 111;
    h_targets[11] = 114;
    h_targets[14] = 115;
    h_targets[15] = 777;

    DevBuf<std::int32_t> d_targets(T);
    d_targets.upload(h_targets);
    DevBuf<float> d_logits(static_cast<std::size_t>(T) * dims::kVocab);
    d_logits.zero();

    DevBuf<std::int32_t> d_extent(1), d_len(1), d_anchor(1), d_lic(T), d_lic_cnt(1), d_acc(1);
    DevBuf<std::int8_t> d_win(T);
    d_extent.upload_one(k);
    d_len.upload_one(50);

    SamplingConfig h_cfg{};
    h_cfg.temperature = 0.0f;
    DevBuf<SamplingConfig> d_cfg(1);
    d_cfg.upload_one(h_cfg);

    const std::size_t ws_b = speculative_accept_workspace_bytes(vocab, k);
    DevBuf<std::uint8_t> d_ws(ws_b);

    speculative_accept(d_targets.ptr, d_logits.ptr, d_drafts.ptr, d_extent.ptr, k, vocab,
                       d_cfg.ptr, d_len.ptr, d_anchor.ptr, d_lic.ptr, d_lic_cnt.ptr, d_acc.ptr,
                       d_ws.ptr, ws_b, nullptr, nullptr, nullptr, d_tree.ptr, d_win.ptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto lic = d_lic.download();
    const auto win = d_win.download();
    const int acc  = d_acc.download()[0];
    const int cnt  = d_lic_cnt.download()[0];
    CHECK_TRUE(acc == 3 && cnt == 4, "Greedy tree walk accepted count wrong!");
    CHECK_TRUE(win[0] == 0 && win[1] == 11 && win[2] == 14 && win[3] == 15,
               "Greedy tree walk winning_path wrong!");
    CHECK_TRUE(lic[0] == 111 && lic[1] == 114 && lic[2] == 115 && lic[3] == 777,
               "Greedy tree walk licensed_tokens wrong!");
    std::printf("  Greedy tree walk: path=[0,11,14,15] tokens=[111,114,115,777] PASS\n");

    std::vector<float> h_logits_row(dims::kVocab, -50.0f);
    h_logits_row[101] = std::log(0.40f);
    h_logits_row[111] = std::log(0.25f);
    h_logits_row[200] = std::log(0.20f);
    h_logits_row[201] = std::log(0.15f);
    CUDA_CHECK(cudaMemcpy(d_logits.ptr, h_logits_row.data(), dims::kVocab * sizeof(float),
                          cudaMemcpyHostToDevice));
    std::vector<float> h_child_row(dims::kVocab, -50.0f);
    h_child_row[300] = 10.0f;
    for (int col = 1; col < T; ++col) {
        CUDA_CHECK(cudaMemcpy(d_logits.ptr + static_cast<std::size_t>(col) * dims::kVocab,
                              h_child_row.data(), dims::kVocab * sizeof(float),
                              cudaMemcpyHostToDevice));
    }

    h_cfg.temperature = 1.0f;
    h_cfg.top_k       = 20;
    h_cfg.top_p       = 1.0f;
    h_cfg.min_p       = 0.0f;

    constexpr int N = 4000;
    int hist[4] = {0, 0, 0, 0};
    for (int trial = 0; trial < N; ++trial) {
        h_cfg.seed = static_cast<unsigned long long>(trial + 1000);
        d_cfg.upload_one(h_cfg);
        d_len.upload_one(10);
        speculative_accept(d_targets.ptr, d_logits.ptr, d_drafts.ptr, d_extent.ptr, k, vocab,
                           d_cfg.ptr, d_len.ptr, d_anchor.ptr, d_lic.ptr, d_lic_cnt.ptr,
                           d_acc.ptr, d_ws.ptr, ws_b, nullptr, nullptr, nullptr, d_tree.ptr,
                           d_win.ptr);
        std::int32_t tok0 = 0;
        CUDA_CHECK(cudaMemcpy(&tok0, d_lic.ptr, sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        if (tok0 == 101) ++hist[0];
        else if (tok0 == 111) ++hist[1];
        else if (tok0 == 200) ++hist[2];
        else if (tok0 == 201) ++hist[3];
        else CHECK_TRUE(false, "Unexpected token drawn in stochastic tree test!");
    }
    const double p_true[4] = {0.40, 0.25, 0.20, 0.15};
    double kld = 0.0;
    for (int i = 0; i < 4; ++i) {
        const double q = static_cast<double>(hist[i]) / N;
        if (q > 0.0) kld += q * std::log(q / p_true[i]);
    }
    std::printf("  Stochastic tree verify (N=%d): empirical=[%.4f, %.4f, %.4f, %.4f] vs [0.40, 0.25, 0.20, 0.15]  KLD=%.6f\n",
                N, hist[0] / double(N), hist[1] / double(N), hist[2] / double(N),
                hist[3] / double(N), kld);
    CHECK_TRUE(kld < 5e-3, "Stochastic tree verify empirical KLD too high!");
    std::printf("  [PASS] Test 4 (Head Lossless Tree Verify)\n");
}

}  // namespace

int main() {
    test_gdn_tree();
    test_ple_tree();
    test_qsa_tree_format(QsaKvFormat::BF16, "BF16");
    test_qsa_tree_format(QsaKvFormat::K8V8, "K8V8");
    test_head_tree_verify();
    std::printf("\nALL TREE-MTP GPU UNIT TESTS PASSED!\n");
    return 0;
}
