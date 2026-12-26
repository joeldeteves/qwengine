#include "io/ple_store.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

#include <sys/mman.h>
#include <unistd.h>

namespace qwengine::io {

namespace {

// Starts the disk reads for every row at once, so rows missing from the page cache are read in
// parallel instead of one page fault at a time. A hint only: the bytes copied are the same.
void announce_rows(const std::vector<const std::uint8_t*>& shard_base, std::uint64_t shard_rows,
                   const std::uint64_t* ids, std::size_t n) {
    static const std::uintptr_t page = static_cast<std::uintptr_t>(::sysconf(_SC_PAGESIZE));
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t shard = ids[i] / shard_rows;
        const std::uint64_t local = ids[i] - shard * shard_rows;
        const auto a = reinterpret_cast<std::uintptr_t>(
            shard_base[static_cast<std::size_t>(shard)] + local * kNgramRowBytes);
        const std::uintptr_t b = a & ~(page - 1);
        ::madvise(reinterpret_cast<void*>(b), a + kNgramRowBytes - b, MADV_WILLNEED);
    }
}

}  // namespace

NgramHistory NgramHistory::advanced(const std::int32_t* tokens, int n, std::int32_t eos) const {
    if (n <= 0) return *this;
    if (n == 1) return NgramHistory{tokens[0], prev1 == eos ? eos : prev1};
    const std::int32_t p1 = tokens[n - 1];
    const std::int32_t p2 = tokens[n - 2];
    return NgramHistory{p1, p2};
}

void ngram_row_ids(const PleParams& p, const std::int32_t* tokens, int T,
                   const NgramHistory& history, std::uint64_t* out) {
    std::int32_t prev1 = history.prev1;
    std::int32_t prev2 = history.prev2;
    const std::int64_t m0 = p.multipliers[0];
    const std::int64_t m1 = p.multipliers[1];
    const std::int64_t m2 = p.multipliers[2];
    for (int t = 0; t < T; ++t) {
        const std::int32_t x0 = tokens[t];
        const std::int32_t h1 = prev1;
        const std::int32_t h2 = (prev1 == p.eos) ? p.eos : prev2;
        const auto mul_wrap = [](std::int32_t tok, std::int64_t m) noexcept -> std::uint64_t {
            return static_cast<std::uint64_t>(static_cast<std::int64_t>(tok)) *
                   static_cast<std::uint64_t>(m);
        };
        const auto emod = [](std::int64_t v, std::int64_t d) noexcept -> std::int64_t {
            const std::int64_t r = v % d;
            return r < 0 ? r + d : r;
        };
        const std::int64_t mixed2 =
            static_cast<std::int64_t>(mul_wrap(x0, m0) ^ mul_wrap(h1, m1));
        const std::int64_t mixed3 = static_cast<std::int64_t>(
            static_cast<std::uint64_t>(mixed2) ^ mul_wrap(h2, m2));
        std::uint64_t* row = out + static_cast<std::size_t>(t) * kNgramHeads;
        for (int h = 0; h < kNgramHeadsPerOrder; ++h) {
            row[h] = static_cast<std::uint64_t>(emod(mixed2, p.head_sizes[h]) + p.head_offsets[h]);
        }
        for (int h = kNgramHeadsPerOrder; h < kNgramHeads; ++h) {
            row[h] = static_cast<std::uint64_t>(emod(mixed3, p.head_sizes[h]) + p.head_offsets[h]);
        }
        prev2 = prev1;
        prev1 = x0;
    }
}

void ngram_row_ids_tree(const PleParams& p, const std::int32_t* tokens, const std::int8_t* parent,
                        int T, const NgramHistory& history, std::uint64_t* out) {
    const std::int64_t m0 = p.multipliers[0];
    const std::int64_t m1 = p.multipliers[1];
    const std::int64_t m2 = p.multipliers[2];
    const auto mul_wrap = [](std::int32_t tok, std::int64_t m) noexcept -> std::uint64_t {
        return static_cast<std::uint64_t>(static_cast<std::int64_t>(tok)) *
               static_cast<std::uint64_t>(m);
    };
    const auto emod = [](std::int64_t v, std::int64_t d) noexcept -> std::int64_t {
        const std::int64_t r = v % d;
        return r < 0 ? r + d : r;
    };
    for (int t = 0; t < T; ++t) {
        const int p1             = static_cast<int>(parent[t]);
        const int p2             = (p1 >= 0) ? static_cast<int>(parent[p1]) : -1;
        const std::int32_t x0    = tokens[t];
        const std::int32_t h1    = (p1 >= 0) ? tokens[p1] : history.prev1;
        const std::int32_t h2raw = (p2 >= 0) ? tokens[p2] : ((p1 >= 0) ? history.prev1 : history.prev2);
        const std::int32_t h2    = (h1 == p.eos) ? p.eos : h2raw;
        const std::int64_t mixed2 =
            static_cast<std::int64_t>(mul_wrap(x0, m0) ^ mul_wrap(h1, m1));
        const std::int64_t mixed3 =
            static_cast<std::int64_t>(static_cast<std::uint64_t>(mixed2) ^ mul_wrap(h2, m2));
        std::uint64_t* row = out + static_cast<std::size_t>(t) * kNgramHeads;
        for (int h = 0; h < kNgramHeadsPerOrder; ++h) {
            row[h] = static_cast<std::uint64_t>(emod(mixed2, p.head_sizes[h]) + p.head_offsets[h]);
        }
        for (int h = kNgramHeadsPerOrder; h < kNgramHeads; ++h) {
            row[h] = static_cast<std::uint64_t>(emod(mixed3, p.head_sizes[h]) + p.head_offsets[h]);
        }
    }
}

PleStore::PleStore(const SafetensorsModel& model, std::int32_t eos) {
    constexpr const char* kPrefix = "model.language_model.layers.1.ple.ple_embedding.";
    params_.eos = eos;

    auto read_i64 = [&](const std::string& name, std::int64_t* dst, std::size_t count) {
        const auto ref = model.at(name);
        if (ref->dtype != "I64" || ref->bytes != count * sizeof(std::int64_t)) {
            throw std::runtime_error("PleStore: unexpected dtype/size for " + name);
        }
        ref.file->read(*ref.tensor, dst);
    };
    read_i64(std::string(kPrefix) + "layer_multipliers", params_.multipliers, 3);
    read_i64(std::string(kPrefix) + "ngram_heads_vocab_sizes", params_.head_sizes, kNgramHeads);
    read_i64(std::string(kPrefix) + "ngram_heads_offsets", params_.head_offsets, kNgramHeads);

    {
        const std::string ws_name = std::string(kPrefix) + "ngram_embedding.weight_scale";
        const auto ref = model.at(ws_name);
        if (ref->dtype == "F32" && ref->bytes == sizeof(float)) {
            ref.file->read(*ref.tensor, &params_.weight_scale);
        } else if (ref->dtype == "BF16" && ref->bytes == sizeof(std::uint16_t)) {
            std::uint16_t bits = 0;
            ref.file->read(*ref.tensor, &bits);
            const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
            std::memcpy(&params_.weight_scale, &u, sizeof(float));
        } else {
            throw std::runtime_error("PleStore: unexpected weight_scale dtype/size (" + ref->dtype +
                                     ")");
        }
    }

    // mmap every unique safetensors shard that holds ngram_embedding.shard_0..127.
    std::unordered_map<const SafetensorsFile*, const std::uint8_t*> file_map;
    shard_base_.resize(kNgramShards, nullptr);
    try {
        for (int s = 0; s < kNgramShards; ++s) {
            const std::string name = std::string(kPrefix) + "ngram_embedding.shard_" +
                                     std::to_string(s) + ".weight";
            const auto ref = model.at(name);
            if (ref->dtype != "F8_E4M3" || ref->shape.size() != 2 ||
                ref->shape[1] != kNgramRowBytes) {
                throw std::runtime_error("PleStore: unexpected shard tensor " + name);
            }
            const auto rows = static_cast<std::uint64_t>(ref->shape[0]);
            if (s == 0) {
                params_.shard_rows = rows;
            } else if (rows != params_.shard_rows) {
                throw std::runtime_error("PleStore: unequal shard row count in " + name);
            }
            auto it = file_map.find(ref.file);
            if (it == file_map.end()) {
                const std::size_t len = static_cast<std::size_t>(ref.file->file_size());
                void* addr = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, ref.file->fd(), 0);
                if (addr == MAP_FAILED) {
                    throw std::runtime_error("PleStore: mmap failed for " +
                                             ref.file->path().string());
                }
                ::madvise(addr, len, MADV_RANDOM);
                mappings_.push_back(MappedFile{addr, len});
                it = file_map.emplace(ref.file, static_cast<const std::uint8_t*>(addr)).first;
            }
            shard_base_[std::size_t(s)] = it->second + ref->offset;
        }
    } catch (...) {
        for (const auto& m : mappings_) {
            if (m.addr && m.addr != MAP_FAILED) ::munmap(m.addr, m.length);
        }
        mappings_.clear();
        throw;
    }

    params_.total_rows = params_.shard_rows * kNgramShards;
    for (int h = 0; h < kNgramHeads; ++h) {
        if (params_.head_sizes[h] <= 0 || params_.head_offsets[h] < 0 ||
            static_cast<std::uint64_t>(params_.head_offsets[h] + params_.head_sizes[h]) >
                params_.total_rows) {
            throw std::runtime_error("PleStore: head range exceeds total PLE rows");
        }
    }
}

PleStore::~PleStore() {
    for (const auto& m : mappings_) {
        if (m.addr && m.addr != MAP_FAILED) ::munmap(m.addr, m.length);
    }
}

void PleStore::gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                             std::uint8_t* staging) {
    if (T <= 0) return;
    constexpr int kStackMaxT = 16;
    std::uint64_t stack_ids[kStackMaxT * kNgramHeads];
    const std::uint8_t* stack_ptrs[kStackMaxT * kNgramHeads];
    std::vector<std::uint64_t> heap_ids;
    std::uint64_t* ids = stack_ids;
    const std::size_t n = static_cast<std::size_t>(T) * kNgramHeads;
    if (T > kStackMaxT) {
        heap_ids.resize(n);
        ids = heap_ids.data();
    }
    ngram_row_ids(params_, tokens, T, history, ids);
    const std::uint64_t sr = params_.shard_rows;
    announce_rows(shard_base_, sr, ids, n);
    if (T <= kStackMaxT) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t row = ids[i];
            const std::uint64_t shard = row / sr;
            const std::uint64_t local = row - shard * sr;
            const std::uint8_t* src =
                shard_base_[static_cast<std::size_t>(shard)] + local * kNgramRowBytes;
            stack_ptrs[i] = src;
            __builtin_prefetch(src, 0, 0);
            __builtin_prefetch(src + 64, 0, 0);
        }
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(staging + i * kNgramRowBytes, stack_ptrs[i], kNgramRowBytes);
        }
    } else {
        auto gather_range = [&](std::size_t begin, std::size_t end) {
            constexpr std::size_t kPrefetchAhead = 16;
            const std::size_t pf_init = std::min(end, begin + kPrefetchAhead);
            for (std::size_t j = begin; j < pf_init; ++j) {
                const std::uint64_t row   = ids[j];
                const std::uint64_t shard = row / sr;
                const std::uint64_t local = row - shard * sr;
                const std::uint8_t* src =
                    shard_base_[static_cast<std::size_t>(shard)] + local * kNgramRowBytes;
                __builtin_prefetch(src, 0, 0);
                __builtin_prefetch(src + 64, 0, 0);
            }
            for (std::size_t i = begin; i < end; ++i) {
                if (i + kPrefetchAhead < end) {
                    const std::uint64_t prow   = ids[i + kPrefetchAhead];
                    const std::uint64_t pshard = prow / sr;
                    const std::uint64_t plocal = prow - pshard * sr;
                    const std::uint8_t* psrc =
                        shard_base_[static_cast<std::size_t>(pshard)] + plocal * kNgramRowBytes;
                    __builtin_prefetch(psrc, 0, 0);
                    __builtin_prefetch(psrc + 64, 0, 0);
                }
                const std::uint64_t row   = ids[i];
                const std::uint64_t shard = row / sr;
                const std::uint64_t local = row - shard * sr;
                std::memcpy(staging + i * kNgramRowBytes,
                            shard_base_[static_cast<std::size_t>(shard)] + local * kNgramRowBytes,
                            kNgramRowBytes);
            }
        };
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const unsigned nthreads = (T >= 256) ? std::min(8u, hw) : 1u;
        if (nthreads <= 1u) {
            gather_range(0, n);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(nthreads - 1);
            const std::size_t chunk = (n + nthreads - 1) / nthreads;
            for (unsigned w = 1; w < nthreads; ++w) {
                const std::size_t b = std::min(n, static_cast<std::size_t>(w) * chunk);
                const std::size_t e = std::min(n, b + chunk);
                if (b < e) workers.emplace_back(gather_range, b, e);
            }
            gather_range(0, std::min(n, chunk));
            for (auto& th : workers) th.join();
        }
    }
    lookups_ += n;
}

void PleStore::gather_tree_tokens(const std::int32_t* tokens, const std::int8_t* parent, int T,
                                  const NgramHistory& history, std::uint8_t* staging) {
    if (T <= 0) return;
    constexpr int kStackMaxT = 16;
    std::uint64_t stack_ids[kStackMaxT * kNgramHeads];
    const std::uint8_t* stack_ptrs[kStackMaxT * kNgramHeads];
    std::vector<std::uint64_t> heap_ids;
    std::uint64_t* ids  = stack_ids;
    const std::size_t n = static_cast<std::size_t>(T) * kNgramHeads;
    if (T > kStackMaxT) {
        heap_ids.resize(n);
        ids = heap_ids.data();
    }
    ngram_row_ids_tree(params_, tokens, parent, T, history, ids);
    const std::uint64_t sr = params_.shard_rows;
    announce_rows(shard_base_, sr, ids, n);
    if (T <= kStackMaxT) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t row   = ids[i];
            const std::uint64_t shard = row / sr;
            const std::uint64_t local = row - shard * sr;
            const std::uint8_t* src =
                shard_base_[static_cast<std::size_t>(shard)] + local * kNgramRowBytes;
            stack_ptrs[i] = src;
            __builtin_prefetch(src, 0, 0);
            __builtin_prefetch(src + 64, 0, 0);
        }
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(staging + i * kNgramRowBytes, stack_ptrs[i], kNgramRowBytes);
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t row   = ids[i];
            const std::uint64_t shard = row / sr;
            const std::uint64_t local = row - shard * sr;
            std::memcpy(staging + i * kNgramRowBytes,
                        shard_base_[static_cast<std::size_t>(shard)] + local * kNgramRowBytes,
                        kNgramRowBytes);
        }
    }
    lookups_ += n;
}

}  // namespace qwengine::io
