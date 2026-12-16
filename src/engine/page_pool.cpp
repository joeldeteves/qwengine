#include "engine/page_pool.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace qwengine::engine {
namespace {

constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

bool tokens_equal(const std::array<std::int32_t, kPageTokens>& a,
                  std::span<const std::int32_t> b) noexcept {
    return b.size() == static_cast<std::size_t>(kPageTokens) &&
           std::memcmp(a.data(), b.data(), kPageTokens * sizeof(std::int32_t)) == 0;
}

} // namespace

std::uint64_t hash_page_tokens(std::uint64_t parent_hash,
                               std::span<const std::int32_t> tokens,
                               std::uint64_t salt) noexcept {
    std::uint64_t h = splitmix64(parent_hash ^ 0x517cc1b727220a95ULL);
    for (std::int32_t t : tokens) {
        h = splitmix64(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(t)));
    }
    if (salt != 0) {
        h = splitmix64(h ^ salt);
    }
    return h == 0 ? 1ULL : h;
}

PagePool::PagePool(std::int32_t num_pages, std::uint32_t checkpoint_slots)
    : num_pages_(num_pages),
      checkpoint_slots_(checkpoint_slots),
      pages_(static_cast<std::size_t>(std::max<std::int32_t>(0, num_pages))) {
    if (num_pages <= 0) throw std::invalid_argument("PagePool: num_pages must be positive");
    free_.reserve(static_cast<std::size_t>(num_pages));
    // Push in reverse so page 0 is allocated first (nice deterministic order for tests).
    for (std::int32_t p = num_pages - 1; p >= 0; --p) free_.push_back(p);
}

PagePool::PrefixMatch PagePool::match_prefix(std::span<const std::int32_t> tokens,
                                             bool mtp_mode,
                                             std::span<const std::uint64_t> page_salts) const {
    PrefixMatch best{};
    if (tokens.size() <= static_cast<std::size_t>(kPageTokens) || checkpoints_.empty()) {
        return best;
    }
    // Strictly fewer than tokens.size() so at least 1 token remains to prefill & produce logits.
    const std::int32_t max_pages =
        static_cast<std::int32_t>((tokens.size() - 1) / static_cast<std::size_t>(kPageTokens));
    if (max_pages <= 0) return best;

    std::vector<std::int32_t> matched;
    matched.reserve(static_cast<std::size_t>(max_pages));
    std::uint64_t parent = 0;

    for (std::int32_t pg = 0; pg < max_pages; ++pg) {
        const auto slice = tokens.subspan(static_cast<std::size_t>(pg) * kPageTokens, kPageTokens);
        const std::uint64_t salt =
            static_cast<std::size_t>(pg) < page_salts.size() ? page_salts[std::size_t(pg)] : 0ULL;
        const std::uint64_t h = hash_page_tokens(parent, slice, salt);
        const auto it         = prefix_map_.find(h);
        if (it == prefix_map_.end()) break;

        std::int32_t found = -1;
        for (std::int32_t cand : it->second) {
            const PageMeta& meta = pages_[static_cast<std::size_t>(cand)];
            if (meta.cached && meta.parent == parent && meta.salt == salt &&
                tokens_equal(meta.tokens, slice)) {
                found = cand;
                break;
            }
        }
        if (found < 0) break;
        matched.push_back(found);
        parent = h;

        const std::int32_t pos = (pg + 1) * kPageTokens;
        // Check if we have a valid live checkpoint at this exact page boundary.
        for (const Checkpoint& ck : checkpoints_) {
            if (ck.page_hash != h || ck.position != pos) continue;
            if (mtp_mode && ck.next_token != tokens[static_cast<std::size_t>(pos)]) continue;
            if (ck.pages.size() != matched.size()) continue;
            if (std::equal(ck.pages.begin(), ck.pages.end(), matched.begin())) {
                best.matched_pages = pg + 1;
                best.position      = pos;
                best.last_hash     = h;
                best.pages         = matched;
                best.checkpoint    = &ck;
                break;
            }
        }
    }
    return best;
}

std::int32_t PagePool::alloc_page() {
    if (!free_.empty()) {
        const std::int32_t p = free_.back();
        free_.pop_back();
        PageMeta& m = pages_[static_cast<std::size_t>(p)];
        m.refcount  = 1;
        m.cached    = false;
        m.hash      = 0;
        m.parent    = 0;
        m.salt      = 0;
        m.in_lru    = false;
        return p;
    }
    if (!lru_.empty()) {
        const std::int32_t p = lru_.front();
        evict_page_from_cache(p);
        PageMeta& m = pages_[static_cast<std::size_t>(p)];
        m.refcount  = 1;
        return p;
    }
    return -1;
}

void PagePool::pin_pages(std::span<const std::int32_t> pages) {
    for (std::int32_t p : pages) {
        if (p < 0 || p >= num_pages_) throw std::out_of_range("PagePool::pin_pages: bad page");
        PageMeta& m = pages_[static_cast<std::size_t>(p)];
        if (m.refcount == 0 && m.in_lru) {
            lru_.erase(m.lru_it);
            m.in_lru = false;
        }
        ++m.refcount;
    }
}

void PagePool::release_pages(std::span<const std::int32_t> pages) {
    for (std::int32_t p : pages) {
        if (p < 0 || p >= num_pages_) throw std::out_of_range("PagePool::release_pages: bad page");
        PageMeta& m = pages_[static_cast<std::size_t>(p)];
        if (m.refcount <= 0) throw std::logic_error("PagePool::release_pages: double release");
        --m.refcount;
        if (m.refcount == 0) {
            if (m.cached) {
                lru_.push_back(p);
                m.lru_it = std::prev(lru_.end());
                m.in_lru = true;
            } else {
                free_.push_back(p);
            }
        }
    }
}

std::int32_t PagePool::register_complete_page(std::uint64_t parent_hash,
                                              std::span<const std::int32_t> page_tokens,
                                              std::int32_t phys_page, std::uint64_t* out_hash,
                                              std::uint64_t salt) {
    if (page_tokens.size() != static_cast<std::size_t>(kPageTokens)) {
        throw std::invalid_argument("register_complete_page requires exactly 64 tokens");
    }
    if (phys_page < 0 || phys_page >= num_pages_) {
        throw std::out_of_range("register_complete_page: bad phys_page");
    }
    const std::uint64_t h = hash_page_tokens(parent_hash, page_tokens, salt);
    if (out_hash) *out_hash = h;

    PageMeta& cur = pages_[static_cast<std::size_t>(phys_page)];
    // Already registered with this exact key?
    if (cur.cached && cur.hash == h && cur.parent == parent_hash && cur.salt == salt &&
        tokens_equal(cur.tokens, page_tokens)) {
        return phys_page;
    }

    // Deduplicate against an already-cached identical page (e.g. concurrent identical prompts).
    auto it = prefix_map_.find(h);
    if (it != prefix_map_.end()) {
        for (std::int32_t existing : it->second) {
            const PageMeta& em = pages_[static_cast<std::size_t>(existing)];
            if (em.cached && em.parent == parent_hash && em.salt == salt &&
                tokens_equal(em.tokens, page_tokens)) {
                const std::int32_t arr_pin[1] = {existing};
                const std::int32_t arr_rel[1] = {phys_page};
                pin_pages(arr_pin);
                release_pages(arr_rel);
                return existing;
            }
        }
    }

    // Register `phys_page` in prefix_map_.
    if (cur.cached) {
        // Should not happen on an immutable cached page; evict old mapping cleanly if it ever did.
        evict_page_from_cache(phys_page);
    }
    cur.cached = true;
    cur.hash   = h;
    cur.parent = parent_hash;
    cur.salt   = salt;
    std::memcpy(cur.tokens.data(), page_tokens.data(), kPageTokens * sizeof(std::int32_t));
    prefix_map_[h].push_back(phys_page);
    return phys_page;
}

void PagePool::touch_checkpoint(const Checkpoint* ck) noexcept {
    if (!ck) return;
    for (Checkpoint& entry : checkpoints_) {
        if (&entry == ck) {
            entry.last_use = ++ckpt_clock_;
            return;
        }
    }
}

bool PagePool::store_checkpoint(std::uint64_t page_hash, std::int32_t position,
                                std::int32_t next_token, const io::NgramHistory& history,
                                std::span<const std::int32_t> prefix_pages,
                                const std::function<void(void*)>& copy_fn, std::size_t bytes,
                                std::int32_t mrope_pos_delta, CheckpointKind kind) {
    if (checkpoint_slots_ == 0 || position <= 0 || (position % kPageTokens) != 0) return false;
    if (prefix_pages.size() != static_cast<std::size_t>(position / kPageTokens)) return false;

    Checkpoint* target = nullptr;
    bool updating      = false;
    for (Checkpoint& ck : checkpoints_) {
        if (ck.page_hash == page_hash && ck.position == position &&
            ck.pages.size() == prefix_pages.size() &&
            std::equal(ck.pages.begin(), ck.pages.end(), prefix_pages.begin())) {
            target   = &ck;
            updating = true;
            break;
        }
    }
    if (!target) {
        if (checkpoints_.size() < checkpoint_slots_) {
            std::unique_ptr<PinnedHostBuffer> buf;
            if (!free_ckpt_bufs_.empty() && free_ckpt_bufs_.back()->size() == bytes) {
                buf = std::move(free_ckpt_bufs_.back());
                free_ckpt_bufs_.pop_back();
            } else {
                free_ckpt_bufs_.clear();
                try {
                    buf = std::make_unique<PinnedHostBuffer>(bytes);
                } catch (const std::exception& error) {
                    spdlog::warn("prefix checkpoint buffer allocation failed: {}", error.what());
                    return false;
                }
            }
            checkpoints_.push_back(Checkpoint{.buffer = std::move(buf)});
            target = &checkpoints_.back();
        } else {
            auto pick_victim = [&](CheckpointKind max_kind) -> Checkpoint* {
                Checkpoint* best = nullptr;
                for (Checkpoint& ck : checkpoints_) {
                    if (ck.kind <= max_kind && (!best || ck.last_use < best->last_use)) {
                        best = &ck;
                    }
                }
                return best;
            };
            if (kind == CheckpointKind::Periodic) {
                target = pick_victim(CheckpointKind::Periodic);
                if (!target) return false;
            } else {
                target = pick_victim(CheckpointKind::Periodic);
                if (!target) target = pick_victim(CheckpointKind::PromptEnd);
                if (!target) target = pick_victim(CheckpointKind::SystemPrefix);
            }
            if (!target) return false;
            if (target->buffer->size() != bytes) {
                try {
                    target->buffer = std::make_unique<PinnedHostBuffer>(bytes);
                } catch (const std::exception& error) {
                    spdlog::warn("prefix checkpoint reallocation failed: {}", error.what());
                    return false;
                }
            }
        }
    }

    copy_fn(target->buffer->data());
    target->page_hash       = page_hash;
    target->position        = position;
    target->next_token      = next_token;
    target->mrope_pos_delta = mrope_pos_delta;
    target->kind            = updating ? std::max(target->kind, kind) : kind;
    target->history         = history;
    target->pages.assign(prefix_pages.begin(), prefix_pages.end());
    target->last_use        = ++ckpt_clock_;
    return true;
}

void PagePool::evict_page_from_cache(std::int32_t phys) {
    PageMeta& m = pages_[static_cast<std::size_t>(phys)];
    if (m.in_lru) {
        lru_.erase(m.lru_it);
        m.in_lru = false;
    }
    if (m.cached) {
        auto it = prefix_map_.find(m.hash);
        if (it != prefix_map_.end()) {
            auto& vec = it->second;
            vec.erase(std::remove(vec.begin(), vec.end(), phys), vec.end());
            if (vec.empty()) prefix_map_.erase(it);
        }
        m.cached = false;
        m.hash   = 0;
        m.parent = 0;
        m.salt   = 0;
        invalidate_checkpoints_using(phys);
    }
}

void PagePool::invalidate_checkpoints_using(std::int32_t phys) {
    for (auto it = checkpoints_.begin(); it != checkpoints_.end();) {
        const bool uses =
            std::find(it->pages.begin(), it->pages.end(), phys) != it->pages.end();
        if (uses) {
            free_ckpt_bufs_.push_back(std::move(it->buffer));
            it = checkpoints_.erase(it);
        } else {
            ++it;
        }
    }
}

void PagePool::clear_cache() {
    while (!lru_.empty()) {
        const std::int32_t p = lru_.front();
        evict_page_from_cache(p);
        free_.push_back(p);
    }
    for (auto& ck : checkpoints_) free_ckpt_bufs_.push_back(std::move(ck.buffer));
    checkpoints_.clear();
}

} // namespace qwengine::engine
