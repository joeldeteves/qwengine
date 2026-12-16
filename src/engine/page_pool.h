#pragma once

// Unified 64-token physical page pool + hash-keyed refcounted prefix cache (APC) + coupled
// pinned-host recurrent checkpoints (GDN recurrent+conv, PLE conv, QSA rings, DFlash2 ring).
//
// Each physical page p in [0, num_pages) represents 64 tokens of QSA KV cache and 16 indexer
// block_keys entries across all QSA layers (and all TP ranks in lockstep).
//
// Lifecycle of a page:
//   - Free: uncached, on the free stack (refcount == 0, cached == false).
//   - Active private: allocated to a slot's tail or unhashed range (refcount == 1, cached == false).
//   - Active cached: complete 64-token page registered in prefix_map_ (refcount >= 1, cached == true).
//   - Inactive cached (evictable): refcount == 0, cached == true, sitting on the LRU eviction list.
//     Reusable immediately on a prefix hit, or reclaimed oldest-first when free_ is empty.

#include "core/arena.h"
#include "io/ple_store.h"
#include "kernels/qsa/qsa.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace qwengine::engine {

inline constexpr std::int32_t kPageTokens = kernels::kQsaKvPageTokens;  // 64

// Rolling 64-bit hash of one complete 64-token page chained with parent_hash and an optional
// multimodal page salt (0 for pure-text standard-1D pages).
[[nodiscard]] std::uint64_t hash_page_tokens(std::uint64_t parent_hash,
                                             std::span<const std::int32_t> tokens,
                                             std::uint64_t salt = 0) noexcept;

class PagePool {
public:
    enum class CheckpointKind : std::uint8_t {
        Periodic     = 0,
        PromptEnd    = 1,
        SystemPrefix = 2,
    };

    struct Checkpoint {
        std::uint64_t page_hash      = 0;
        std::int32_t position        = 0;   // multiple of kPageTokens (> 0)
        std::int32_t next_token      = -1;  // token at `position` (validated only in MTP mode)
        std::int32_t mrope_pos_delta = 0;   // multimodal M-RoPE position delta at checkpoint
        CheckpointKind kind          = CheckpointKind::Periodic;
        io::NgramHistory history{};
        std::vector<std::int32_t> pages;    // physical pages [0 .. position/64)
        std::uint64_t last_use = 0;
        std::unique_ptr<PinnedHostBuffer> buffer;
    };

    struct PrefixMatch {
        std::int32_t matched_pages = 0;    // number of complete 64-token pages reused
        std::int32_t position      = 0;    // matched_pages * kPageTokens
        std::uint64_t last_hash    = 0;    // hash of page matched_pages - 1 (0 if none)
        std::vector<std::int32_t> pages;   // physical pages [0 .. matched_pages), NOT yet pinned
        const Checkpoint* checkpoint = nullptr;
    };

    PagePool(std::int32_t num_pages, std::uint32_t checkpoint_slots);

    [[nodiscard]] std::int32_t num_pages() const noexcept { return num_pages_; }
    [[nodiscard]] std::int32_t free_pages() const noexcept {
        return static_cast<std::int32_t>(free_.size());
    }
    [[nodiscard]] std::int32_t evictable_pages() const noexcept {
        return static_cast<std::int32_t>(lru_.size());
    }
    [[nodiscard]] std::int32_t available_pages() const noexcept {
        return free_pages() + evictable_pages();
    }
    [[nodiscard]] std::int32_t active_pages() const noexcept {
        return num_pages_ - available_pages();
    }
    [[nodiscard]] std::uint32_t checkpoint_slots() const noexcept { return checkpoint_slots_; }
    [[nodiscard]] std::uint32_t checkpoints_occupied() const noexcept {
        return static_cast<std::uint32_t>(checkpoints_.size());
    }
    [[nodiscard]] std::uint64_t prefix_hits() const noexcept { return prefix_hits_; }
    [[nodiscard]] std::uint64_t prefix_hit_tokens() const noexcept { return prefix_hit_tokens_; }

    // Finds the longest cached prefix of `tokens` that has a valid live Checkpoint at page boundary
    // p = k * 64 < tokens.size() (strictly below tokens.size() so at least 1 token is prefilled).
    // When `mtp_mode` is true, also requires checkpoint.next_token == tokens[p].
    // `page_salts` optionally supplies a per-page multimodal content+M-RoPE salt (0 if omitted).
    [[nodiscard]] PrefixMatch match_prefix(
        std::span<const std::int32_t> tokens, bool mtp_mode,
        std::span<const std::uint64_t> page_salts = {}) const;

    // Allocates one fresh private page (refcount = 1), evicting an LRU cached page if needed.
    // Returns -1 if no page is available.
    [[nodiscard]] std::int32_t alloc_page();

    // Increments refcounts of `pages` (removing any refcount 0->1 pages from the LRU eviction list).
    void pin_pages(std::span<const std::int32_t> pages);

    // Decrements refcounts of `pages`; unhashed pages return to free_, hashed pages move to LRU.
    void release_pages(std::span<const std::int32_t> pages);

    // Registers a newly completed 64-token private page (`phys_page`, refcount >= 1) under
    // (parent_hash, page_tokens). If an identical verified page already exists in the prefix cache,
    // pins the existing page, releases `phys_page`, and returns the existing page id (dedup!).
    // Otherwise caches `phys_page` and returns `phys_page`.
    std::int32_t register_complete_page(std::uint64_t parent_hash,
                                        std::span<const std::int32_t> page_tokens,
                                        std::int32_t phys_page, std::uint64_t* out_hash,
                                        std::uint64_t salt = 0);

    // Refreshes LRU recency of a checkpoint returned by match_prefix() when it is actually restored.
    void touch_checkpoint(const Checkpoint* ck) noexcept;

    // Stores or refreshes a pinned-RAM recurrent checkpoint at `position` (= prefix_pages.size()*64).
    // `copy_fn(host_ptr)` copies the device snapshot regions into `host_ptr`.
    bool store_checkpoint(std::uint64_t page_hash, std::int32_t position, std::int32_t next_token,
                          const io::NgramHistory& history,
                          std::span<const std::int32_t> prefix_pages,
                          const std::function<void(void*)>& copy_fn, std::size_t bytes,
                          std::int32_t mrope_pos_delta = 0,
                          CheckpointKind kind          = CheckpointKind::Periodic);

    void note_prefix_hit(std::int32_t tokens) noexcept {
        if (tokens > 0) {
            ++prefix_hits_;
            prefix_hit_tokens_ += static_cast<std::uint64_t>(tokens);
        }
    }

    // Clears all cached pages and checkpoints (for testing or reset; requires active_pages() == 0).
    void clear_cache();

private:
    struct PageMeta {
        std::int32_t refcount = 0;
        bool cached           = false;
        std::uint64_t hash    = 0;
        std::uint64_t parent  = 0;
        std::uint64_t salt    = 0;
        std::array<std::int32_t, kPageTokens> tokens{};
        std::list<std::int32_t>::iterator lru_it;
        bool in_lru = false;
    };

    void evict_page_from_cache(std::int32_t phys);
    void invalidate_checkpoints_using(std::int32_t phys);

    std::int32_t num_pages_ = 0;
    std::uint32_t checkpoint_slots_ = 0;
    std::vector<PageMeta> pages_;
    std::vector<std::int32_t> free_;
    std::list<std::int32_t> lru_;  // front = oldest (evict first), back = newest
    // Hash -> candidate physical pages (bucket handles theoretical 64-bit hash collisions).
    std::unordered_map<std::uint64_t, std::vector<std::int32_t>> prefix_map_;

    std::uint64_t ckpt_clock_ = 0;
    std::vector<Checkpoint> checkpoints_;
    std::vector<std::unique_ptr<PinnedHostBuffer>> free_ckpt_bufs_;

    std::uint64_t prefix_hits_       = 0;
    std::uint64_t prefix_hit_tokens_ = 0;
};

} // namespace qwengine::engine
