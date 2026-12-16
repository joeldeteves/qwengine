// Unit & kernel parity tests for Unified Paged KV Pool + --parallel N batched kernels.
// Covers:
//   1. PagePool + PrefixCache (allocation, refcount sharing, dedup, LRU eviction, checkpoints)
//   2. Paged QSA (K8V8, K8V4, BF16; TP=1 and TP=2) + Batched QSA with shared prefix pages
//   3. Batched GDN (conv + recurrent; TP=1 and TP=2) vs sequential single-slot decode
//   4. Batched PLE mix vs sequential single-slot ple_mix
//   5. Batched DFlash2 context KV write vs sequential single-slot dflash_context_kv_write
//   6. Batched sampling (sample_batched) with heterogeneous per-slot configs vs sequential sample

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "engine/page_pool.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace qwengine;
namespace k = qwengine::kernels;

int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);               \
            ++g_failures;                                                                      \
            return;                                                                            \
        }                                                                                      \
    } while (0)

template <typename T>
std::vector<T> make_random_vec(std::size_t n, std::mt19937& rng, float lo = -1.0f, float hi = 1.0f);

template <>
std::vector<float> make_random_vec<float>(std::size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

template <>
std::vector<__nv_bfloat16> make_random_vec<__nv_bfloat16>(std::size_t n, std::mt19937& rng,
                                                          float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<__nv_bfloat16> v(n);
    for (auto& x : v) x = __float2bfloat16(dist(rng));
    return v;
}

template <typename T>
void upload(DeviceBuffer& buf, const std::vector<T>& host) {
    CUDA_CHECK(cudaMemcpy(buf.p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
}

template <typename T>
std::vector<T> download(const void* dev, std::size_t count) {
    std::vector<T> host(count);
    CUDA_CHECK(cudaMemcpy(host.data(), dev, count * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

// ---------------------------------------------------------------------------------------------
// 1. PagePool & PrefixCache unit tests
void test_page_pool() {
    std::printf("[test] PagePool + PrefixCache...\n");
    engine::PagePool pool(/*num_pages=*/6, /*checkpoint_slots=*/4);
    CHECK_TRUE(pool.num_pages() == 6, "num_pages");
    CHECK_TRUE(pool.free_pages() == 6, "initial free_pages");
    CHECK_TRUE(pool.available_pages() == 6, "initial available_pages");

    // Build 3 pages of synthetic tokens: p0, p1, p2 (64 tokens each).
    std::vector<int32_t> seqA(64 * 3 + 10);
    for (std::size_t i = 0; i < seqA.size(); ++i) seqA[i] = int32_t(1000 + i);

    int32_t pa0 = pool.alloc_page();
    int32_t pa1 = pool.alloc_page();
    int32_t pa2 = pool.alloc_page();
    CHECK_TRUE(pa0 >= 0 && pa1 >= 0 && pa2 >= 0, "alloc 3 pages");
    CHECK_TRUE(pool.active_pages() == 3, "active_pages == 3");

    uint64_t h0 = 0, h1 = 0, h2 = 0;
    int32_t c0 = pool.register_complete_page(0, std::span<const int32_t>(seqA).subspan(0, 64), pa0, &h0);
    int32_t c1 = pool.register_complete_page(h0, std::span<const int32_t>(seqA).subspan(64, 64), pa1, &h1);
    int32_t c2 = pool.register_complete_page(h1, std::span<const int32_t>(seqA).subspan(128, 64), pa2, &h2);
    CHECK_TRUE(c0 == pa0 && c1 == pa1 && c2 == pa2, "first registration keeps pages");

    // Store checkpoints at page 1 (pos 64) and page 2 (pos 128).
    io::NgramHistory hist{};
    std::array<int32_t, 1> pp1{c0};
    std::array<int32_t, 2> pp2{c0, c1};
    CHECK_TRUE(pool.store_checkpoint(h0, 64, seqA[64], hist, pp1,
                                     [](void* p) { std::memset(p, 0x11, 256); }, 256),
               "store ckpt 64");
    CHECK_TRUE(pool.store_checkpoint(h1, 128, seqA[128], hist, pp2,
                                     [](void* p) { std::memset(p, 0x22, 256); }, 256),
               "store ckpt 128");
    CHECK_TRUE(pool.checkpoints_occupied() == 2, "2 checkpoints occupied");

    // Second slot registers the exact same page 0 independently -> must deduplicate to c0!
    int32_t dup_p = pool.alloc_page();
    CHECK_TRUE(dup_p >= 0, "alloc dup page");
    uint64_t h0_dup = 0;
    int32_t canon   = pool.register_complete_page(0, std::span<const int32_t>(seqA).subspan(0, 64),
                                                  dup_p, &h0_dup);
    CHECK_TRUE(canon == c0 && h0_dup == h0, "dedup returns canonical page c0");
    // dup_p was released back to free_, so active_pages is still 3 (c0 refcount=2, c1=1, c2=1).
    CHECK_TRUE(pool.active_pages() == 3, "active_pages still 3 after dedup");

    // Match prefix on a new prompt sharing pages 0..1 + different tail.
    std::vector<int32_t> seqB = seqA;
    seqB[128]                 = 999999;  // differs at token 128
    auto m_dflash             = pool.match_prefix(seqB, /*mtp_mode=*/false);
    CHECK_TRUE(m_dflash.matched_pages == 2 && m_dflash.position == 128, "dflash matches 128");
    CHECK_TRUE(m_dflash.checkpoint != nullptr, "dflash ckpt non-null");
    CHECK_TRUE(static_cast<const uint8_t*>(m_dflash.checkpoint->buffer->data())[0] == 0x22,
               "ckpt payload matches");

    // In MTP mode, next_token at 128 differs (999999 != seqA[128]), so must fall back to pos 64!
    auto m_mtp = pool.match_prefix(seqB, /*mtp_mode=*/true);
    CHECK_TRUE(m_mtp.matched_pages == 1 && m_mtp.position == 64, "mtp falls back to 64");

    // Release c0 (slot 2), then release c0, c1, c2 (slot 1) -> all 3 move to LRU evictable.
    std::array<int32_t, 1> rel_dup{c0};
    pool.release_pages(rel_dup);
    CHECK_TRUE(pool.active_pages() == 3, "c0 still active (refcount 1)");
    std::array<int32_t, 3> rel_a{c0, c1, c2};
    pool.release_pages(rel_a);
    CHECK_TRUE(pool.active_pages() == 0, "all pages inactive");
    CHECK_TRUE(pool.evictable_pages() == 3, "3 pages evictable in LRU");

    // Allocate all 6 pages -> forces eviction of LRU pages & invalidates checkpoints using them.
    std::vector<int32_t> all6;
    for (int i = 0; i < 6; ++i) {
        int32_t p = pool.alloc_page();
        CHECK_TRUE(p >= 0, "alloc all 6 pages");
        all6.push_back(p);
    }
    CHECK_TRUE(pool.alloc_page() == -1, "exhausted pool returns -1");
    CHECK_TRUE(pool.checkpoints_occupied() == 0, "evicting pages invalidated checkpoints");
    pool.release_pages(all6);
    CHECK_TRUE(pool.free_pages() == 6, "all 6 pages freed");

    // Priority-aware checkpoint eviction & touch_checkpoint() LRU refresh.
    {
        engine::PagePool p2(/*num_pages=*/16, /*checkpoint_slots=*/2);
        std::vector<int32_t> s0(64 * 4 + 8);
        for (std::size_t i = 0; i < s0.size(); ++i) s0[i] = int32_t(5000 + i);
        std::array<int32_t, 4> pg{};
        std::array<uint64_t, 4> hh{};
        uint64_t par = 0;
        for (int i = 0; i < 4; ++i) {
            int32_t raw = p2.alloc_page();
            CHECK_TRUE(raw >= 0, "p2 alloc");
            pg[std::size_t(i)] = p2.register_complete_page(
                par, std::span<const int32_t>(s0).subspan(std::size_t(i) * 64, 64), raw,
                &hh[std::size_t(i)]);
            par = hh[std::size_t(i)];
        }
        io::NgramHistory h{};
        // Fill the 2 checkpoint slots with SystemPrefix (pos 64) and PromptEnd (pos 128).
        CHECK_TRUE(p2.store_checkpoint(hh[0], 64, s0[64], h,
                                       std::span<const int32_t>(pg.data(), 1),
                                       [](void* ptr) { std::memset(ptr, 0xA1, 128); }, 128, 0,
                                       engine::PagePool::CheckpointKind::SystemPrefix),
                   "store SystemPrefix");
        CHECK_TRUE(p2.store_checkpoint(hh[1], 128, s0[128], h,
                                       std::span<const int32_t>(pg.data(), 2),
                                       [](void* ptr) { std::memset(ptr, 0xB2, 128); }, 128, 0,
                                       engine::PagePool::CheckpointKind::PromptEnd),
                   "store PromptEnd");
        // Periodic checkpoint must NOT evict SystemPrefix or PromptEnd.
        CHECK_TRUE(!p2.store_checkpoint(hh[2], 192, s0[192], h,
                                        std::span<const int32_t>(pg.data(), 3),
                                        [](void* ptr) { std::memset(ptr, 0xC3, 128); }, 128, 0,
                                        engine::PagePool::CheckpointKind::Periodic),
                   "Periodic cannot evict boundary checkpoints");
        auto m1 = p2.match_prefix(std::span<const int32_t>(s0).subspan(0, 130), false);
        CHECK_TRUE(m1.position == 128 && m1.checkpoint != nullptr, "PromptEnd preserved");

        // Touch SystemPrefix (pos 64), then store a new PromptEnd (pos 192) -> must evict old
        // PromptEnd (pos 128), NOT SystemPrefix (pos 64).
        auto m_sys = p2.match_prefix(std::span<const int32_t>(s0).subspan(0, 70), false);
        CHECK_TRUE(m_sys.position == 64 && m_sys.checkpoint != nullptr, "SystemPrefix hit");
        p2.touch_checkpoint(m_sys.checkpoint);
        CHECK_TRUE(p2.store_checkpoint(hh[2], 192, s0[192], h,
                                       std::span<const int32_t>(pg.data(), 3),
                                       [](void* ptr) { std::memset(ptr, 0xD4, 128); }, 128, 0,
                                       engine::PagePool::CheckpointKind::PromptEnd),
                   "new PromptEnd evicts older PromptEnd");
        auto m_sys2 = p2.match_prefix(std::span<const int32_t>(s0).subspan(0, 70), false);
        CHECK_TRUE(m_sys2.position == 64, "SystemPrefix still alive after PromptEnd insert");
        auto m_evicted = p2.match_prefix(std::span<const int32_t>(s0).subspan(0, 130), false);
        CHECK_TRUE(m_evicted.position == 64, "old PromptEnd 128 was evicted");
        auto m_new = p2.match_prefix(std::span<const int32_t>(s0).subspan(0, 200), false);
        CHECK_TRUE(m_new.position == 192, "new PromptEnd 192 present");

        // Updating an existing Periodic checkpoint with PromptEnd promotes its kind.
        engine::PagePool p3(/*num_pages=*/8, /*checkpoint_slots=*/1);
        int32_t r0 = p3.alloc_page();
        int32_t r1 = p3.alloc_page();
        uint64_t u0 = 0, u1 = 0;
        r0 = p3.register_complete_page(0, std::span<const int32_t>(s0).subspan(0, 64), r0, &u0);
        r1 = p3.register_complete_page(u0, std::span<const int32_t>(s0).subspan(64, 64), r1, &u1);
        std::array<int32_t, 2> rp{r0, r1};
        CHECK_TRUE(p3.store_checkpoint(u0, 64, s0[64], h, std::span<const int32_t>(rp.data(), 1),
                                       [](void* ptr) { std::memset(ptr, 0x11, 128); }, 128, 0,
                                       engine::PagePool::CheckpointKind::Periodic),
                   "store initial Periodic");
        CHECK_TRUE(p3.store_checkpoint(u0, 64, s0[64], h, std::span<const int32_t>(rp.data(), 1),
                                       [](void* ptr) { std::memset(ptr, 0x12, 128); }, 128, 0,
                                       engine::PagePool::CheckpointKind::PromptEnd),
                   "promote Periodic to PromptEnd");
        CHECK_TRUE(!p3.store_checkpoint(u1, 128, s0[128], h, std::span<const int32_t>(rp.data(), 2),
                                        [](void* ptr) { std::memset(ptr, 0x22, 128); }, 128, 0,
                                        engine::PagePool::CheckpointKind::Periodic),
                   "promoted PromptEnd protected from Periodic eviction");

        p2.release_pages(pg);
        p3.release_pages(rp);
    }
    std::printf("  PASS\n");
}

// ---------------------------------------------------------------------------------------------
// 2. Paged QSA + Batched QSA parity (K8V8, K8V4, BF16; TP=1 and TP=2)
void test_qsa_paged_and_batched(k::QsaKvFormat fmt, int32_t tp) {
    const char* fname = fmt == k::QsaKvFormat::K8V8 ? "K8V8"
                      : fmt == k::QsaKvFormat::K8V4 ? "K8V4"
                                                    : "BF16";
    std::printf("[test] QSA paged & batched (%s, TP=%d)...\n", fname, tp);
    std::mt19937 rng(42 + int(fmt) * 17 + tp * 101);
    cudaStream_t s = nullptr;

    constexpr int32_t kSlots       = 4;
    constexpr int32_t kNumPages    = 16;
    constexpr int32_t kCapTokens   = kNumPages * k::kQsaKvPageTokens;  // 1024
    constexpr int32_t kPrefixToks  = 128;  // 2 complete shared prefix pages
    constexpr int32_t kSuffixToks  = 70;   // crosses page boundary (page 2 -> page 3)
    constexpr int32_t kTotalToks   = kPrefixToks + kSuffixToks;  // 198
    const int32_t qkv_dim          = dims::kQsaQkvRows / tp;
    const int32_t q_heads          = dims::kQsaHeads / tp;
    const int32_t kv_heads         = dims::kQsaKvHeads / tp;
    const int32_t o_dim            = q_heads * dims::kQsaHeadDim;

    // Shared layer weights.
    auto h_qnorm  = make_random_vec<float>(dims::kQsaHeadDim, rng, 0.5f, 1.5f);
    auto h_knorm  = make_random_vec<float>(dims::kQsaHeadDim, rng, 0.5f, 1.5f);
    auto h_iqnorm = make_random_vec<float>(dims::kIndexerHeadDim, rng, 0.5f, 1.5f);
    auto h_iknorm = make_random_vec<float>(dims::kIndexerHeadDim, rng, 0.5f, 1.5f);

    DeviceBuffer d_qnorm(h_qnorm.size() * sizeof(float));
    DeviceBuffer d_knorm(h_knorm.size() * sizeof(float));
    DeviceBuffer d_iqnorm(h_iqnorm.size() * sizeof(float));
    DeviceBuffer d_iknorm(h_iknorm.size() * sizeof(float));
    upload(d_qnorm, h_qnorm);
    upload(d_knorm, h_knorm);
    upload(d_iqnorm, h_iqnorm);
    upload(d_iknorm, h_iknorm);

    // Prefix inputs (shared across all 4 slots) + per-slot distinct suffix inputs.
    auto h_qkv_pref = make_random_vec<__nv_bfloat16>(std::size_t(kPrefixToks) * qkv_dim, rng);
    auto h_idx_pref = make_random_vec<__nv_bfloat16>(std::size_t(kPrefixToks) * dims::kIndexerRows, rng);

    std::array<std::vector<__nv_bfloat16>, kSlots> h_qkv_suf, h_idx_suf;
    for (int sl = 0; sl < kSlots; ++sl) {
        h_qkv_suf[sl] = make_random_vec<__nv_bfloat16>(std::size_t(kSuffixToks) * qkv_dim, rng);
        h_idx_suf[sl] = make_random_vec<__nv_bfloat16>(std::size_t(kSuffixToks) * dims::kIndexerRows, rng);
    }

    // Scratch buffers.
    const std::size_t kv_bytes  = k::qsa_kv_layer_bytes(fmt, kCapTokens, tp);
    const std::size_t blk_bytes = std::size_t(kCapTokens / 4) * dims::kIndexerHeadDim * sizeof(__nv_bfloat16);
    const std::size_t ring_bytes =
        std::size_t(k::kQsaIndexerRing) * dims::kIndexerHeadDim * sizeof(__nv_bfloat16);
    const std::size_t idx_ws_bytes = k::indexer_score_workspace_bytes(kTotalToks, kCapTokens / 4);
    const std::size_t attn_ws_bytes = k::qsa_attention_workspace_bytes(kTotalToks, tp);

    DeviceBuffer d_q(std::size_t(kTotalToks) * q_heads * dims::kQsaHeadDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_k(std::size_t(kTotalToks) * kv_heads * dims::kQsaHeadDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_qidx(std::size_t(kTotalToks) * dims::kIndexerHeads * dims::kIndexerHeadDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_sel(std::size_t(kTotalToks) * dims::kIndexerTopBlocks * sizeof(int32_t));
    DeviceBuffer d_cnt(std::size_t(kTotalToks) * sizeof(int32_t));
    DeviceBuffer d_out(std::size_t(kTotalToks) * o_dim * sizeof(__nv_bfloat16));
    DeviceBuffer d_idx_ws(idx_ws_bytes);
    DeviceBuffer d_attn_ws(attn_ws_bytes);
    DeviceBuffer d_pos(std::size_t(kTotalToks) * sizeof(int32_t));
    DeviceBuffer d_qkv(std::size_t(kTotalToks) * qkv_dim * sizeof(__nv_bfloat16));
    DeviceBuffer d_idx(std::size_t(kTotalToks) * dims::kIndexerRows * sizeof(__nv_bfloat16));

    // Reference: for each slot, run contiguous identity-mapped QSA over prefix + suffix.
    std::array<std::vector<__nv_bfloat16>, kSlots> ref_last_out;
    {
        DeviceBuffer ref_kv_buf(kv_bytes);
        DeviceBuffer ref_bk(blk_bytes);
        DeviceBuffer ref_ring(ring_bytes);
        k::QsaKvCache ref_kv = k::qsa_kv_cache_view(fmt, ref_kv_buf.p, kCapTokens, tp);

        std::vector<int32_t> h_pos(kTotalToks);
        std::iota(h_pos.begin(), h_pos.end(), 0);
        upload(d_pos, h_pos);

        for (int sl = 0; sl < kSlots; ++sl) {
            CUDA_CHECK(cudaMemset(ref_kv_buf.p, 0, kv_bytes));
            CUDA_CHECK(cudaMemset(ref_bk.p, 0, blk_bytes));
            CUDA_CHECK(cudaMemset(ref_ring.p, 0, ring_bytes));

            std::vector<__nv_bfloat16> full_qkv = h_qkv_pref;
            full_qkv.insert(full_qkv.end(), h_qkv_suf[sl].begin(), h_qkv_suf[sl].end());
            std::vector<__nv_bfloat16> full_idx = h_idx_pref;
            full_idx.insert(full_idx.end(), h_idx_suf[sl].begin(), h_idx_suf[sl].end());
            upload(d_qkv, full_qkv);
            upload(d_idx, full_idx);

            k::qsa_qk_norm_rope_kv_append(ref_kv, static_cast<const __nv_bfloat16*>(d_qkv.p),
                                          static_cast<const float*>(d_qnorm.p),
                                          static_cast<const float*>(d_knorm.p),
                                          static_cast<const int32_t*>(d_pos.p), kTotalToks,
                                          static_cast<__nv_bfloat16*>(d_q.p),
                                          static_cast<__nv_bfloat16*>(d_k.p), s);
            k::indexer_prepare(static_cast<const __nv_bfloat16*>(d_idx.p),
                               static_cast<const int32_t*>(d_pos.p), kTotalToks,
                               static_cast<const float*>(d_iqnorm.p),
                               static_cast<const float*>(d_iknorm.p),
                               static_cast<__nv_bfloat16*>(ref_ring.p),
                               static_cast<__nv_bfloat16*>(ref_bk.p),
                               static_cast<__nv_bfloat16*>(d_qidx.p), s);
            k::indexer_score_topk(static_cast<const __nv_bfloat16*>(d_qidx.p),
                                  static_cast<const __nv_bfloat16*>(ref_bk.p),
                                  static_cast<const int32_t*>(d_pos.p), kTotalToks,
                                  kTotalToks / 4, d_idx_ws.p, idx_ws_bytes,
                                  static_cast<int32_t*>(d_sel.p),
                                  static_cast<int32_t*>(d_cnt.p), s);
            k::qsa_attention(ref_kv, static_cast<const __nv_bfloat16*>(d_q.p),
                             static_cast<const __nv_bfloat16*>(d_qkv.p),
                             static_cast<const int32_t*>(d_pos.p),
                             static_cast<const int32_t*>(d_sel.p),
                             static_cast<const int32_t*>(d_cnt.p), kTotalToks,
                             d_attn_ws.p, attn_ws_bytes,
                             static_cast<__nv_bfloat16*>(d_out.p), s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            auto all_out = download<__nv_bfloat16>(d_out.p, std::size_t(kTotalToks) * o_dim);
            ref_last_out[sl].assign(all_out.end() - o_dim, all_out.end());
        }
    }

    // Paged + shared prefix + BatchedDecode test:
    // Shared prefix lives on scrambled physical pages {13, 5}.
    // Slot s gets private suffix pages {2 + 2*s, 3 + 2*s} (non-overlapping, scrambled).
    DeviceBuffer paged_kv_buf(kv_bytes);
    DeviceBuffer paged_bk(blk_bytes);
    DeviceBuffer paged_rings(ring_bytes * kSlots);
    CUDA_CHECK(cudaMemset(paged_kv_buf.p, 0, kv_bytes));
    CUDA_CHECK(cudaMemset(paged_bk.p, 0, blk_bytes));
    CUDA_CHECK(cudaMemset(paged_rings.p, 0, ring_bytes * kSlots));
    k::QsaKvCache paged_kv = k::qsa_kv_cache_view(fmt, paged_kv_buf.p, kCapTokens, tp);

    std::vector<int32_t> h_pt(kSlots * kNumPages, 0);
    const std::array<int32_t, 4> p2_map{11, 2, 14, 7};
    const std::array<int32_t, 4> p3_map{3, 9, 6, 15};
    for (int sl = 0; sl < kSlots; ++sl) {
        h_pt[sl * kNumPages + 0] = 13;  // shared prefix page 0
        h_pt[sl * kNumPages + 1] = 5;   // shared prefix page 1
        h_pt[sl * kNumPages + 2] = p2_map[sl];
        h_pt[sl * kNumPages + 3] = p3_map[sl];
    }
    DeviceBuffer d_pt(h_pt.size() * sizeof(int32_t));
    upload(d_pt, h_pt);
    DeviceBuffer d_single_slot(sizeof(int32_t));
    int32_t zero_slot = 0;
    CUDA_CHECK(cudaMemcpy(d_single_slot.p, &zero_slot, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Prefill shared prefix ONCE using slot 0's page table.
    {
        std::vector<int32_t> h_pos(kPrefixToks);
        std::iota(h_pos.begin(), h_pos.end(), 0);
        upload(d_pos, h_pos);
        upload(d_qkv, h_qkv_pref);
        upload(d_idx, h_idx_pref);

        k::PageTableView pt_pref{static_cast<const int32_t*>(d_pt.p), nullptr,
                                 static_cast<const int32_t*>(d_single_slot.p), kNumPages};
        k::qsa_qk_norm_rope_kv_append(paged_kv, static_cast<const __nv_bfloat16*>(d_qkv.p),
                                      static_cast<const float*>(d_qnorm.p),
                                      static_cast<const float*>(d_knorm.p),
                                      static_cast<const int32_t*>(d_pos.p), kPrefixToks,
                                      static_cast<__nv_bfloat16*>(d_q.p),
                                      static_cast<__nv_bfloat16*>(d_k.p), s, pt_pref);
        k::indexer_prepare(static_cast<const __nv_bfloat16*>(d_idx.p),
                           static_cast<const int32_t*>(d_pos.p), kPrefixToks,
                           static_cast<const float*>(d_iqnorm.p),
                           static_cast<const float*>(d_iknorm.p),
                           static_cast<__nv_bfloat16*>(paged_rings.p),
                           static_cast<__nv_bfloat16*>(paged_bk.p),
                           static_cast<__nv_bfloat16*>(d_qidx.p), s, pt_pref);
        // Replicate slot 0's post-prefix raw-key ring into slots 1..3 (simulating checkpoint restore).
        for (int sl = 1; sl < kSlots; ++sl) {
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<uint8_t*>(paged_rings.p) + std::size_t(sl) * ring_bytes,
                paged_rings.p, ring_bytes, cudaMemcpyDeviceToDevice, s));
        }
    }

    // Now step all 4 slots token-by-token through kSuffixToks using BatchedDecode order {2, 0, 3, 1}.
    const std::vector<int32_t> order{2, 0, 3, 1};
    DeviceBuffer d_sids(kSlots * sizeof(int32_t));
    upload(d_sids, order);
    DeviceBuffer d_bpos(kSlots * sizeof(int32_t));
    DeviceBuffer d_bqkv(std::size_t(kSlots) * qkv_dim * sizeof(__nv_bfloat16));
    DeviceBuffer d_bidx(std::size_t(kSlots) * dims::kIndexerRows * sizeof(__nv_bfloat16));

    k::PageTableView pt_batched{static_cast<const int32_t*>(d_pt.p),
                                static_cast<const int32_t*>(d_sids.p), nullptr, kNumPages};

    for (int32_t step = 0; step < kSuffixToks; ++step) {
        std::vector<int32_t> bpos(kSlots, kPrefixToks + step);
        std::vector<__nv_bfloat16> bqkv(std::size_t(kSlots) * qkv_dim);
        std::vector<__nv_bfloat16> bidx(std::size_t(kSlots) * dims::kIndexerRows);
        for (int b = 0; b < kSlots; ++b) {
            const int sl = order[b];
            std::memcpy(bqkv.data() + std::size_t(b) * qkv_dim,
                        h_qkv_suf[sl].data() + std::size_t(step) * qkv_dim,
                        std::size_t(qkv_dim) * sizeof(__nv_bfloat16));
            std::memcpy(bidx.data() + std::size_t(b) * dims::kIndexerRows,
                        h_idx_suf[sl].data() + std::size_t(step) * dims::kIndexerRows,
                        std::size_t(dims::kIndexerRows) * sizeof(__nv_bfloat16));
        }
        upload(d_bpos, bpos);
        upload(d_bqkv, bqkv);
        upload(d_bidx, bidx);

        k::qsa_qk_norm_rope_kv_append(paged_kv, static_cast<const __nv_bfloat16*>(d_bqkv.p),
                                      static_cast<const float*>(d_qnorm.p),
                                      static_cast<const float*>(d_knorm.p),
                                      static_cast<const int32_t*>(d_bpos.p), kSlots,
                                      static_cast<__nv_bfloat16*>(d_q.p),
                                      static_cast<__nv_bfloat16*>(d_k.p), s, pt_batched);
        k::indexer_prepare_batched(static_cast<const __nv_bfloat16*>(d_bidx.p),
                                   static_cast<const int32_t*>(d_bpos.p), kSlots,
                                   static_cast<const float*>(d_iqnorm.p),
                                   static_cast<const float*>(d_iknorm.p),
                                   static_cast<__nv_bfloat16*>(paged_rings.p),
                                   static_cast<__nv_bfloat16*>(paged_bk.p),
                                   static_cast<__nv_bfloat16*>(d_qidx.p), pt_batched, s);
        k::indexer_score_topk(static_cast<const __nv_bfloat16*>(d_qidx.p),
                              static_cast<const __nv_bfloat16*>(paged_bk.p),
                              static_cast<const int32_t*>(d_bpos.p), kSlots,
                              kCapTokens / 4, d_idx_ws.p, idx_ws_bytes,
                              static_cast<int32_t*>(d_sel.p),
                              static_cast<int32_t*>(d_cnt.p), s, pt_batched);
        k::qsa_attention(paged_kv, static_cast<const __nv_bfloat16*>(d_q.p),
                         static_cast<const __nv_bfloat16*>(d_bqkv.p),
                         static_cast<const int32_t*>(d_bpos.p),
                         static_cast<const int32_t*>(d_sel.p),
                         static_cast<const int32_t*>(d_cnt.p), kSlots,
                         d_attn_ws.p, attn_ws_bytes,
                         static_cast<__nv_bfloat16*>(d_out.p), s, pt_batched);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));

    auto got_last = download<__nv_bfloat16>(d_out.p, std::size_t(kSlots) * o_dim);
    float max_err = 0.0f;
    for (int b = 0; b < kSlots; ++b) {
        const int sl = order[b];
        for (int i = 0; i < o_dim; ++i) {
            const float r = __bfloat162float(ref_last_out[sl][i]);
            const float g = __bfloat162float(got_last[std::size_t(b) * o_dim + i]);
            max_err       = std::max(max_err, std::fabs(r - g));
        }
    }
    // Attention split-K count differs between T=198 (prefill splits=1) and T=4 (decode splits>1),
    // so tiny FP32 accumulation differences (~1e-3 in BF16) are expected; check tight bound.
    std::printf("  max_abs_err = %.6f ", max_err);
    CHECK_TRUE(max_err < 0.01f, "QSA paged+batched error too large");
    std::printf("PASS\n");
}

// ---------------------------------------------------------------------------------------------
// 3. Batched GDN (conv + recurrent) parity vs sequential single-slot decode
void test_gdn_batched(int32_t tp) {
    std::printf("[test] GDN batched decode (TP=%d)...\n", tp);
    std::mt19937 rng(777 + tp * 31);
    cudaStream_t s = nullptr;

    constexpr int32_t kSlots = 4;
    constexpr int32_t kLayer = 3;
    const int32_t qkvz_ld    = k::gdn_dims::kQkvzLd / tp;
    const int32_t conv_ch    = k::gdn_dims::kConvChannels / tp;
    const int32_t v_heads    = k::gdn_dims::kValueHeads / tp;
    const int32_t v_dim      = k::gdn_dims::kValueDim / tp;

    const std::size_t pool_bytes = k::gdn_state_pool_bytes(kSlots, tp);
    DeviceBuffer pool_ref_buf(pool_bytes);
    DeviceBuffer pool_bat_buf(pool_bytes);
    k::GdnStatePool pool_ref = k::gdn_state_pool_bind(pool_ref_buf.p, pool_bytes, kSlots, tp);
    k::GdnStatePool pool_bat = k::gdn_state_pool_bind(pool_bat_buf.p, pool_bytes, kSlots, tp);

    // Initialize both pools identically with random states.
    {
        auto h_init = make_random_vec<float>(pool_bytes / sizeof(float), rng, -0.25f, 0.25f);
        CUDA_CHECK(cudaMemcpy(pool_ref_buf.p, h_init.data(), pool_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(pool_bat_buf.p, h_init.data(), pool_bytes, cudaMemcpyHostToDevice));
    }

    auto h_qkvz  = make_random_vec<__nv_bfloat16>(std::size_t(kSlots) * qkvz_ld, rng);
    auto h_convw = make_random_vec<float>(std::size_t(conv_ch) * 4, rng, -0.5f, 0.5f);
    auto h_g     = make_random_vec<float>(std::size_t(kSlots) * v_heads, rng, -0.5f, -0.01f);
    auto h_beta  = make_random_vec<float>(std::size_t(kSlots) * v_heads, rng, 0.05f, 0.95f);

    DeviceBuffer d_qkvz(h_qkvz.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_convw(h_convw.size() * sizeof(float));
    DeviceBuffer d_g(h_g.size() * sizeof(float));
    DeviceBuffer d_beta(h_beta.size() * sizeof(float));
    upload(d_qkvz, h_qkvz);
    upload(d_convw, h_convw);
    upload(d_g, h_g);
    upload(d_beta, h_beta);

    DeviceBuffer d_conv_ref(std::size_t(kSlots) * conv_ch * sizeof(__nv_bfloat16));
    DeviceBuffer d_conv_bat(std::size_t(kSlots) * conv_ch * sizeof(__nv_bfloat16));
    DeviceBuffer d_core_ref(std::size_t(kSlots) * v_dim * sizeof(__nv_bfloat16));
    DeviceBuffer d_core_bat(std::size_t(kSlots) * v_dim * sizeof(__nv_bfloat16));

    const std::vector<int32_t> order{2, 0, 3, 1};
    DeviceBuffer d_sids(kSlots * sizeof(int32_t));
    upload(d_sids, order);

    // Reference: 4 sequential single-slot calls.
    DeviceBuffer d_ctrl(sizeof(k::GdnStepControl));
    for (int b = 0; b < kSlots; ++b) {
        k::GdnStepControl ctrl{order[b], order[b], 1, 0};
        CUDA_CHECK(cudaMemcpy(d_ctrl.p, &ctrl, sizeof(ctrl), cudaMemcpyHostToDevice));
        k::gdn_conv_decode(static_cast<const __nv_bfloat16*>(d_qkvz.p) + std::size_t(b) * qkvz_ld,
                           static_cast<const float*>(d_convw.p), pool_ref, kLayer,
                           static_cast<const k::GdnStepControl*>(d_ctrl.p),
                           static_cast<__nv_bfloat16*>(d_conv_ref.p) + std::size_t(b) * conv_ch,
                           s);
        k::gdn_recurrent_decode(
            static_cast<const __nv_bfloat16*>(d_conv_ref.p) + std::size_t(b) * conv_ch,
            static_cast<const float*>(d_g.p) + std::size_t(b) * v_heads,
            static_cast<const float*>(d_beta.p) + std::size_t(b) * v_heads, pool_ref, kLayer,
            static_cast<const k::GdnStepControl*>(d_ctrl.p),
            static_cast<__nv_bfloat16*>(d_core_ref.p) + std::size_t(b) * v_dim, s);
    }

    // Batched: 1 call each for conv & recurrent.
    k::gdn_conv_decode_batched(static_cast<const __nv_bfloat16*>(d_qkvz.p),
                               static_cast<const float*>(d_convw.p), pool_bat, kLayer,
                               static_cast<const int32_t*>(d_sids.p), kSlots,
                               static_cast<__nv_bfloat16*>(d_conv_bat.p), s);
    k::gdn_recurrent_decode_batched(static_cast<const __nv_bfloat16*>(d_conv_bat.p),
                                    static_cast<const float*>(d_g.p),
                                    static_cast<const float*>(d_beta.p), pool_bat, kLayer,
                                    static_cast<const int32_t*>(d_sids.p), kSlots,
                                    static_cast<__nv_bfloat16*>(d_core_bat.p), s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    auto ref_conv = download<uint16_t>(d_conv_ref.p, std::size_t(kSlots) * conv_ch);
    auto bat_conv = download<uint16_t>(d_conv_bat.p, std::size_t(kSlots) * conv_ch);
    CHECK_TRUE(ref_conv == bat_conv, "GDN conv_out bit-exact mismatch");

    auto ref_core = download<uint16_t>(d_core_ref.p, std::size_t(kSlots) * v_dim);
    auto bat_core = download<uint16_t>(d_core_bat.p, std::size_t(kSlots) * v_dim);
    CHECK_TRUE(ref_core == bat_core, "GDN core bit-exact mismatch");

    auto ref_pool = download<uint8_t>(pool_ref_buf.p, pool_bytes);
    auto bat_pool = download<uint8_t>(pool_bat_buf.p, pool_bytes);
    CHECK_TRUE(ref_pool == bat_pool, "GDN state pool bit-exact mismatch");
    std::printf("  bit-exact PASS\n");
}

// ---------------------------------------------------------------------------------------------
// 4. Batched PLE mix parity vs sequential single-slot ple_mix
void test_ple_batched() {
    std::printf("[test] PLE batched mix...\n");
    std::mt19937 rng(999);
    cudaStream_t s = nullptr;

    constexpr int32_t kSlots       = 4;
    constexpr std::size_t kStateEl = std::size_t(dims::kPleConvState) * dims::kStreamHidden;

    auto h_X     = make_random_vec<float>(std::size_t(kSlots) * dims::kStreamHidden, rng);
    auto h_K     = make_random_vec<__nv_bfloat16>(std::size_t(kSlots) * dims::kStreamHidden, rng);
    auto h_V     = make_random_vec<__nv_bfloat16>(std::size_t(kSlots) * dims::kHidden, rng);
    auto h_nk    = make_random_vec<float>(dims::kStreamHidden, rng, 0.5f, 1.5f);
    auto h_nq    = make_random_vec<float>(dims::kStreamHidden, rng, 0.5f, 1.5f);
    auto h_nc    = make_random_vec<float>(dims::kStreamHidden, rng, 0.5f, 1.5f);
    auto h_cw    = make_random_vec<float>(std::size_t(dims::kStreamHidden) * 4, rng, -0.5f, 0.5f);
    auto h_state = make_random_vec<__nv_bfloat16>(std::size_t(kSlots) * kStateEl, rng);

    DeviceBuffer d_X_ref(h_X.size() * sizeof(float));
    DeviceBuffer d_X_bat(h_X.size() * sizeof(float));
    DeviceBuffer d_K(h_K.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_V(h_V.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_nk(h_nk.size() * sizeof(float));
    DeviceBuffer d_nq(h_nq.size() * sizeof(float));
    DeviceBuffer d_nc(h_nc.size() * sizeof(float));
    DeviceBuffer d_cw(h_cw.size() * sizeof(float));
    DeviceBuffer d_st_ref(h_state.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_st_bat(h_state.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_crec(std::size_t(kSlots) * dims::kStreamHidden * sizeof(__nv_bfloat16));
    const std::size_t ws_bytes = k::ple_mix_workspace_bytes(kSlots);
    DeviceBuffer d_ws(ws_bytes);

    upload(d_X_ref, h_X);
    upload(d_X_bat, h_X);
    upload(d_K, h_K);
    upload(d_V, h_V);
    upload(d_nk, h_nk);
    upload(d_nq, h_nq);
    upload(d_nc, h_nc);
    upload(d_cw, h_cw);
    upload(d_st_ref, h_state);
    upload(d_st_bat, h_state);

    const k::PleMixWeights w{static_cast<const float*>(d_nk.p),
                             static_cast<const float*>(d_nq.p),
                             static_cast<const float*>(d_nc.p),
                             static_cast<const float*>(d_cw.p)};

    const std::vector<int32_t> order{3, 1, 0, 2};
    DeviceBuffer d_sids(kSlots * sizeof(int32_t));
    upload(d_sids, order);

    for (int b = 0; b < kSlots; ++b) {
        const int sl = order[b];
        k::ple_mix(static_cast<float*>(d_X_ref.p) + std::size_t(b) * dims::kStreamHidden,
                   static_cast<const __nv_bfloat16*>(d_K.p) + std::size_t(b) * dims::kStreamHidden,
                   static_cast<const __nv_bfloat16*>(d_V.p) + std::size_t(b) * dims::kHidden,
                   w, static_cast<__nv_bfloat16*>(d_st_ref.p) + std::size_t(sl) * kStateEl,
                   static_cast<__nv_bfloat16*>(d_crec.p), 1, /*commit_state=*/true,
                   d_ws.p, ws_bytes, s);
    }

    k::ple_mix_batched(static_cast<float*>(d_X_bat.p),
                       static_cast<const __nv_bfloat16*>(d_K.p),
                       static_cast<const __nv_bfloat16*>(d_V.p), w,
                       static_cast<__nv_bfloat16*>(d_st_bat.p),
                       static_cast<const int32_t*>(d_sids.p),
                       static_cast<__nv_bfloat16*>(d_crec.p), kSlots, d_ws.p, ws_bytes, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    auto ref_X  = download<uint32_t>(d_X_ref.p, h_X.size());
    auto bat_X  = download<uint32_t>(d_X_bat.p, h_X.size());
    auto ref_st = download<uint16_t>(d_st_ref.p, h_state.size());
    auto bat_st = download<uint16_t>(d_st_bat.p, h_state.size());
    CHECK_TRUE(ref_X == bat_X, "PLE X bit-exact mismatch");
    CHECK_TRUE(ref_st == bat_st, "PLE conv_state bit-exact mismatch");
    std::printf("  bit-exact PASS\n");
}

// ---------------------------------------------------------------------------------------------
// 5. Batched DFlash2 context KV write parity
void test_dflash_batched() {
    std::printf("[test] DFlash2 context KV write batched...\n");
    std::mt19937 rng(1234);
    cudaStream_t s = nullptr;

    constexpr int32_t kSlots       = 4;
    constexpr int32_t kRingCap     = k::kDflashRingCapacity;
    constexpr std::size_t kLayerEl = std::size_t(kRingCap) * k::kDflashKvDim;
    constexpr std::size_t kSlotStr = std::size_t(k::kDflashLayers) * kLayerEl;

    auto h_kvraw = make_random_vec<__nv_bfloat16>(std::size_t(kSlots) * 512, rng);
    auto h_knorm = make_random_vec<__nv_bfloat16>(k::kDflashHeadDim, rng, 0.5f, 1.5f);

    DeviceBuffer d_kvraw(h_kvraw.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_knorm(h_knorm.size() * sizeof(__nv_bfloat16));
    upload(d_kvraw, h_kvraw);
    upload(d_knorm, h_knorm);

    const std::size_t ring_total_bytes = std::size_t(kSlots) * kSlotStr * sizeof(__nv_bfloat16);
    DeviceBuffer d_k_ref(ring_total_bytes), d_v_ref(ring_total_bytes);
    DeviceBuffer d_k_bat(ring_total_bytes), d_v_bat(ring_total_bytes);
    CUDA_CHECK(cudaMemset(d_k_ref.p, 0, ring_total_bytes));
    CUDA_CHECK(cudaMemset(d_v_ref.p, 0, ring_total_bytes));
    CUDA_CHECK(cudaMemset(d_k_bat.p, 0, ring_total_bytes));
    CUDA_CHECK(cudaMemset(d_v_bat.p, 0, ring_total_bytes));

    const std::vector<int32_t> order{1, 3, 0, 2};
    const std::vector<int32_t> pos{17, 2050, 0, 511};
    DeviceBuffer d_sids(kSlots * sizeof(int32_t));
    DeviceBuffer d_pos(kSlots * sizeof(int32_t));
    upload(d_sids, order);
    upload(d_pos, pos);

    // Reference: 4 sequential single-slot calls on layer 0.
    for (int b = 0; b < kSlots; ++b) {
        const std::size_t off = std::size_t(order[b]) * kSlotStr;
        k::dflash_context_kv_write(
            static_cast<const __nv_bfloat16*>(d_kvraw.p) + std::size_t(b) * 512,
            static_cast<const __nv_bfloat16*>(d_knorm.p), nullptr, nullptr, 1, pos[b],
            kRingCap, 1e-6f, static_cast<__nv_bfloat16*>(d_k_ref.p) + off,
            static_cast<__nv_bfloat16*>(d_v_ref.p) + off, s);
    }

    // Batched call on layer 0.
    k::dflash_context_kv_write_batched(
        static_cast<const __nv_bfloat16*>(d_kvraw.p),
        static_cast<const __nv_bfloat16*>(d_knorm.p), static_cast<const int32_t*>(d_pos.p),
        static_cast<const int32_t*>(d_sids.p), kSlots, kRingCap, kSlotStr, 1e-6f,
        static_cast<__nv_bfloat16*>(d_k_bat.p), static_cast<__nv_bfloat16*>(d_v_bat.p), s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    auto rk = download<uint16_t>(d_k_ref.p, std::size_t(kSlots) * kSlotStr);
    auto bk = download<uint16_t>(d_k_bat.p, std::size_t(kSlots) * kSlotStr);
    auto rv = download<uint16_t>(d_v_ref.p, std::size_t(kSlots) * kSlotStr);
    auto bv = download<uint16_t>(d_v_bat.p, std::size_t(kSlots) * kSlotStr);
    CHECK_TRUE(rk == bk, "DFlash2 k_ring bit-exact mismatch");
    CHECK_TRUE(rv == bv, "DFlash2 v_ring bit-exact mismatch");
    std::printf("  bit-exact PASS\n");
}

// ---------------------------------------------------------------------------------------------
// 6. Batched sampling (sample_batched) with heterogeneous per-slot configs
void test_sample_batched() {
    std::printf("[test] sample_batched (heterogeneous configs)...\n");
    std::mt19937 rng(2026);
    cudaStream_t s = nullptr;

    constexpr int32_t kSlots = 4;
    constexpr int32_t kVocab = dims::kVocab;

    auto h_logits = make_random_vec<float>(std::size_t(kSlots) * kVocab, rng, -5.0f, 5.0f);
    // Boost a few candidate tokens per row so sampling exercises top_k/top_p/min_p/penalties.
    for (int b = 0; b < kSlots; ++b) {
        for (int j = 0; j < 10; ++j) {
            h_logits[std::size_t(b) * kVocab + 100 + j] = 12.0f - 0.3f * float(j);
        }
    }
    DeviceBuffer d_logits(h_logits.size() * sizeof(float));
    upload(d_logits, h_logits);

    DeviceBuffer d_counts_ref(std::size_t(kSlots) * kVocab * sizeof(int32_t));
    DeviceBuffer d_counts_bat(std::size_t(kSlots) * kVocab * sizeof(int32_t));
    CUDA_CHECK(cudaMemset(d_counts_ref.p, 0, std::size_t(kSlots) * kVocab * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_counts_bat.p, 0, std::size_t(kSlots) * kVocab * sizeof(int32_t)));
    // Seed a non-zero count on token 100 for slot 2 to test presence/frequency penalties.
    const int32_t init_cnt = 3;
    CUDA_CHECK(cudaMemcpy(static_cast<int32_t*>(d_counts_ref.p) + std::size_t(2) * kVocab + 100,
                          &init_cnt, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(static_cast<int32_t*>(d_counts_bat.p) + std::size_t(2) * kVocab + 100,
                          &init_cnt, sizeof(int32_t), cudaMemcpyHostToDevice));

    std::array<k::SamplingConfig, kSlots> cfgs_ref{};
    std::array<k::SamplingConfig, kSlots> cfgs_bat{};
    // Slot 0: greedy
    cfgs_ref[0] = {0.0f, 20, 1.0f, 0.0f, 0.0f, 0.0f, 111ULL,
                   static_cast<int32_t*>(d_counts_ref.p)};
    // Slot 1: temp=0.8, top_k=5, top_p=0.9
    cfgs_ref[1] = {0.8f, 5, 0.9f, 0.05f, 0.0f, 0.0f, 222ULL,
                   static_cast<int32_t*>(d_counts_ref.p) + kVocab};
    // Slot 2: temp=0.0 (greedy with heavy presence+frequency penalty that flips argmax off 100!)
    cfgs_ref[2] = {0.0f, 20, 1.0f, 0.0f, 1.5f, 1.0f, 333ULL,
                   static_cast<int32_t*>(d_counts_ref.p) + 2 * kVocab};
    // Slot 3: temp=1.1, top_k=10, top_p=0.95
    cfgs_ref[3] = {1.1f, 10, 0.95f, 0.0f, 0.5f, 0.2f, 444ULL,
                   static_cast<int32_t*>(d_counts_ref.p) + 3 * kVocab};

    for (int sl = 0; sl < kSlots; ++sl) {
        cfgs_bat[sl]              = cfgs_ref[sl];
        cfgs_bat[sl].token_counts = static_cast<int32_t*>(d_counts_bat.p) +
                                    std::size_t(sl) * kVocab;
    }

    DeviceBuffer d_cfgs_ref(sizeof(cfgs_ref));
    DeviceBuffer d_cfgs_bat(sizeof(cfgs_bat));
    CUDA_CHECK(cudaMemcpy(d_cfgs_ref.p, cfgs_ref.data(), sizeof(cfgs_ref), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cfgs_bat.p, cfgs_bat.data(), sizeof(cfgs_bat), cudaMemcpyHostToDevice));

    const std::vector<int32_t> order{2, 0, 3, 1};
    const std::vector<int32_t> pos{45, 12, 88, 300};
    DeviceBuffer d_sids(kSlots * sizeof(int32_t));
    DeviceBuffer d_pos(kSlots * sizeof(int32_t));
    upload(d_sids, order);
    upload(d_pos, pos);

    DeviceBuffer d_out_ref(kSlots * sizeof(int32_t));
    DeviceBuffer d_out_bat(kSlots * sizeof(int32_t));
    const std::size_t ws_bytes = k::sampling_workspace_bytes(kVocab, kSlots);
    DeviceBuffer d_ws(ws_bytes);

    for (int b = 0; b < kSlots; ++b) {
        const int sl = order[b];
        k::sample(static_cast<const float*>(d_logits.p) + std::size_t(b) * kVocab, 1, kVocab,
                  static_cast<const k::SamplingConfig*>(d_cfgs_ref.p) + sl,
                  static_cast<const int32_t*>(d_pos.p) + b, k::kSamplePurposeDecode,
                  static_cast<int32_t*>(d_out_ref.p) + b, d_ws.p, ws_bytes, s);
    }

    k::sample_batched(static_cast<const float*>(d_logits.p), kSlots, kVocab,
                      static_cast<const k::SamplingConfig*>(d_cfgs_bat.p),
                      static_cast<const int32_t*>(d_sids.p),
                      static_cast<const int32_t*>(d_pos.p), k::kSamplePurposeDecode,
                      static_cast<int32_t*>(d_out_bat.p), d_ws.p, ws_bytes, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    auto ref_out = download<int32_t>(d_out_ref.p, kSlots);
    auto bat_out = download<int32_t>(d_out_bat.p, kSlots);
    CHECK_TRUE(ref_out == bat_out, "sample_batched token mismatch");
    // Verify slot 2 (order[0]) did NOT pick penalized token 100.
    CHECK_TRUE(bat_out[0] != 100, "slot 2 penalty should flip argmax off token 100");

    auto ref_cnt = download<int32_t>(d_counts_ref.p, std::size_t(kSlots) * kVocab);
    auto bat_cnt = download<int32_t>(d_counts_bat.p, std::size_t(kSlots) * kVocab);
    CHECK_TRUE(ref_cnt == bat_cnt, "sample_batched token_counts mismatch");
    std::printf("  bit-exact PASS (sampled = [%d, %d, %d, %d])\n", bat_out[0], bat_out[1],
                bat_out[2], bat_out[3]);
}

void test_indexer_wide_verify_rollback() {
    // Regression test for kQsaIndexerRing=32: wide verify T=16 starting at p0=10 (p0%4 == 2)
    // followed by rollback to n=1 (p=11) must preserve committed raw keys at p0-2=8 and p0-1=9
    // so block_keys[2] matches a clean single-pass reference.
    std::printf("[test_indexer_wide_verify_rollback]\n");
    cudaStream_t s = nullptr;
    constexpr int32_t kP0 = 10;
    constexpr int32_t kVerifyT = 16;
    constexpr int32_t kTotalClean = 12;  // positions 0..11 (completes block 2 = pos 8..11)
    constexpr int32_t kCapTokens = 64;

    std::mt19937 rng(7741);
    auto h_idx_clean =
        make_random_vec<__nv_bfloat16>(std::size_t(kTotalClean) * dims::kIndexerRows, rng, -0.5f, 0.5f);
    auto h_idx_spec =
        make_random_vec<__nv_bfloat16>(std::size_t(kVerifyT) * dims::kIndexerRows, rng, -0.5f, 0.5f);
    // Position 10 (token 0 of verify) is the committed token; copy it from clean[10].
    std::copy(h_idx_clean.begin() + std::size_t(kP0) * dims::kIndexerRows,
              h_idx_clean.begin() + std::size_t(kP0 + 1) * dims::kIndexerRows,
              h_idx_spec.begin());
    auto h_qnorm = make_random_vec<float>(dims::kIndexerHeadDim, rng, -0.2f, 0.2f);
    auto h_knorm = make_random_vec<float>(dims::kIndexerHeadDim, rng, -0.2f, 0.2f);
    for (auto& v : h_qnorm) v += 1.0f;
    for (auto& v : h_knorm) v += 1.0f;

    const std::size_t ring_bytes =
        std::size_t(k::kQsaIndexerRing) * dims::kIndexerHeadDim * sizeof(__nv_bfloat16);
    const std::size_t blk_bytes =
        std::size_t(kCapTokens / 4) * dims::kIndexerHeadDim * sizeof(__nv_bfloat16);

    DeviceBuffer d_qnorm(h_qnorm.size() * sizeof(float));
    DeviceBuffer d_knorm(h_knorm.size() * sizeof(float));
    upload(d_qnorm, h_qnorm);
    upload(d_knorm, h_knorm);

    DeviceBuffer d_qidx(std::size_t(kVerifyT) * 4 * dims::kIndexerHeadDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_pos(std::size_t(kVerifyT) * sizeof(int32_t));
    DeviceBuffer d_idx(std::size_t(kVerifyT) * dims::kIndexerRows * sizeof(__nv_bfloat16));

    // Reference: single clean pass over positions 0..11.
    DeviceBuffer ref_ring(ring_bytes), ref_bk(blk_bytes);
    CUDA_CHECK(cudaMemset(ref_ring.p, 0, ring_bytes));
    CUDA_CHECK(cudaMemset(ref_bk.p, 0, blk_bytes));
    {
        std::vector<int32_t> pos(kTotalClean);
        std::iota(pos.begin(), pos.end(), 0);
        upload(d_pos, pos);
        upload(d_idx, h_idx_clean);
        k::indexer_prepare(static_cast<const __nv_bfloat16*>(d_idx.p),
                           static_cast<const int32_t*>(d_pos.p), kTotalClean,
                           static_cast<const float*>(d_qnorm.p),
                           static_cast<const float*>(d_knorm.p),
                           static_cast<__nv_bfloat16*>(ref_ring.p),
                           static_cast<__nv_bfloat16*>(ref_bk.p),
                           static_cast<__nv_bfloat16*>(d_qidx.p), s);
    }

    // Test: prefill 0..9, then wide verify T=16 at 10..25, rollback to n=1 (keep 10), then step at 11.
    DeviceBuffer tst_ring(ring_bytes), tst_bk(blk_bytes);
    CUDA_CHECK(cudaMemset(tst_ring.p, 0, ring_bytes));
    CUDA_CHECK(cudaMemset(tst_bk.p, 0, blk_bytes));
    {
        std::vector<int32_t> pos_pref(kP0);
        std::iota(pos_pref.begin(), pos_pref.end(), 0);
        std::vector<__nv_bfloat16> idx_pref(h_idx_clean.begin(),
                                            h_idx_clean.begin() + std::size_t(kP0) * dims::kIndexerRows);
        upload(d_pos, pos_pref);
        upload(d_idx, idx_pref);
        k::indexer_prepare(static_cast<const __nv_bfloat16*>(d_idx.p),
                           static_cast<const int32_t*>(d_pos.p), kP0,
                           static_cast<const float*>(d_qnorm.p),
                           static_cast<const float*>(d_knorm.p),
                           static_cast<__nv_bfloat16*>(tst_ring.p),
                           static_cast<__nv_bfloat16*>(tst_bk.p),
                           static_cast<__nv_bfloat16*>(d_qidx.p), s);

        // Wide verify T=16 at positions 10..25 (previously overwrote slots 8 and 9 when kRing==16).
        std::vector<int32_t> pos_ver(kVerifyT);
        std::iota(pos_ver.begin(), pos_ver.end(), kP0);
        upload(d_pos, pos_ver);
        upload(d_idx, h_idx_spec);
        k::indexer_prepare(static_cast<const __nv_bfloat16*>(d_idx.p),
                           static_cast<const int32_t*>(d_pos.p), kVerifyT,
                           static_cast<const float*>(d_qnorm.p),
                           static_cast<const float*>(d_knorm.p),
                           static_cast<__nv_bfloat16*>(tst_ring.p),
                           static_cast<__nv_bfloat16*>(tst_bk.p),
                           static_cast<__nv_bfloat16*>(d_qidx.p), s);

        // Rollback to n=1: next token is at position 11, which completes block 2 using ring[8..10].
        std::vector<int32_t> pos_next = {11};
        std::vector<__nv_bfloat16> idx_next(
            h_idx_clean.begin() + std::size_t(11) * dims::kIndexerRows,
            h_idx_clean.begin() + std::size_t(12) * dims::kIndexerRows);
        upload(d_pos, pos_next);
        upload(d_idx, idx_next);
        k::indexer_prepare(static_cast<const __nv_bfloat16*>(d_idx.p),
                           static_cast<const int32_t*>(d_pos.p), 1,
                           static_cast<const float*>(d_qnorm.p),
                           static_cast<const float*>(d_knorm.p),
                           static_cast<__nv_bfloat16*>(tst_ring.p),
                           static_cast<__nv_bfloat16*>(tst_bk.p),
                           static_cast<__nv_bfloat16*>(d_qidx.p), s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));

    auto h_ref_bk = download<uint16_t>(ref_bk.p, 3 * dims::kIndexerHeadDim);
    auto h_tst_bk = download<uint16_t>(tst_bk.p, 3 * dims::kIndexerHeadDim);
    CHECK_TRUE(h_ref_bk == h_tst_bk, "block_keys[0..2] corrupted after T=16 verify rollback");
    std::printf("  bit-exact PASS\n");
}

}  // namespace

int main() {
    test_page_pool();
    test_indexer_wide_verify_rollback();
    test_qsa_paged_and_batched(k::QsaKvFormat::K8V8, 1);
    test_qsa_paged_and_batched(k::QsaKvFormat::K8V4, 1);
    test_qsa_paged_and_batched(k::QsaKvFormat::BF16, 1);
    test_qsa_paged_and_batched(k::QsaKvFormat::K8V8, 2);
    test_qsa_paged_and_batched(k::QsaKvFormat::K8V4, 2);
    test_qsa_paged_and_batched(k::QsaKvFormat::BF16, 2);
    test_gdn_batched(1);
    test_gdn_batched(2);
    test_ple_batched();
    test_dflash_batched();
    test_sample_batched();
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL paged_parallel tests PASSED\n");
    return 0;
}
