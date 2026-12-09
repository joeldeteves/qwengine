// Modified for qwengine from cinference:src/ops/kernel/sampling.cuh @ 383e5db. See NOTICE.
// (Also merges cinference:src/ops/launcher/sampling.cu.)
//
// Two-launch route: 256-thread/2-item partial tiles produce each tile's top candidates, then
// group blocks merge 25 tiles each and the last group to finish per column draws the token.
// qwengine logits are FP32 [T][248320]; all columns share one SamplingConfig.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"

#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

// What sample_drafts() adds to sample(): a row -> token map, a penalty overlay, a position
// offset and a draw counter for the RNG key, the distribution output, and no token_counts
// increment.
struct DraftArgs {
    const std::int32_t* id_map   = nullptr;
    const std::int32_t* overlay  = nullptr;
    std::int32_t overlay_len     = 0;
    std::int32_t position_offset = 0;
    const std::uint32_t* draw    = nullptr;
    DraftDistribution* dist      = nullptr;
    std::int32_t count_tokens    = 1;
};

__launch_bounds__(kSamplerBlock) __global__
    void sampling_partial_topk_kernel(const float* logits, const SamplingConfig* cfg_ptr,
                                      const std::int32_t* slot_ids, std::int32_t token_domain,
                                      std::int32_t physical_rows, SamplingWorkspace workspace,
                                      DraftArgs draft) {
    const int col            = static_cast<int>(blockIdx.y);
    const int partial        = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = slot_ids ? cfg_ptr[slot_ids[col]] : *cfg_ptr;
    if (partial == 0 && threadIdx.x == 0) { workspace.group_done[col] = 0; }

    __shared__ typename SamplingPartialSort::TempStorage sort_storage;
    __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
    unsigned long long keys[kSamplerItemsPerThread];

    const bool greedy       = !(cfg.temperature > 0.0f);
    const bool penalties    = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    const int cap           = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_start    = partial * kSamplerPartialTileItems;
#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int v = tile_start + item * blockDim.x + threadIdx.x;
        if (v < token_domain) {
            const float raw = logits[base + v];
            const float x   = penalties ? sampling_adjusted_logit(raw, draft.id_map ? draft.id_map[v] : v,
                                                                  cfg, draft.overlay, draft.overlay_len)
                                        : raw;
            keys[item]      = sampling_sort_key(x, v);
        } else {
            keys[item] = 0ull;
        }
    }
    if (greedy) {
        unsigned long long best = keys[0];
#pragma unroll
        for (int item = 1; item < kSamplerItemsPerThread; ++item) {
            if (keys[item] > best) { best = keys[item]; }
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            const int off               = sampling_partial_offset(workspace, col, partial, 0);
            workspace.partial_keys[off] = best;
        }
        return;
    }
    SamplingPartialSort(sort_storage).Sort(keys, SamplingKeyGreater{});

#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int rank = threadIdx.x * kSamplerItemsPerThread + item;
        if (rank < cap) {
            const int off               = sampling_partial_offset(workspace, col, partial, rank);
            workspace.partial_keys[off] = keys[item];
        }
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__ void sampling_group_finalize_sample_kernel(
    std::int32_t* out, const SamplingConfig* cfg_ptr, const std::int32_t* slot_ids,
    const std::int32_t* logical_positions, std::int32_t purpose, std::int32_t token_domain,
    std::int32_t partial_blocks, std::int32_t group_count, SamplingWorkspace workspace,
    DraftArgs draft) {
    const int group          = static_cast<int>(blockIdx.x);
    const int col            = static_cast<int>(blockIdx.y);
    const int tid            = threadIdx.x;
    const SamplingConfig cfg = slot_ids ? cfg_ptr[slot_ids[col]] : *cfg_ptr;
    __shared__ typename SamplingGroupSort::TempStorage sort_storage;
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ int is_last;
    __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];
    unsigned long long keys[kSamplerGroupItemsPerThread];

    const bool greedy = !(cfg.temperature > 0.0f);
    const int cap     = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    // The preceding partial launch initializes group_done[col], so caller-owned workspace does
    // not rely on prior contents or a separate memset launch.

    const int group_begin = group * kSamplerPartialsPerGroup;
    int group_partials    = partial_blocks - group_begin;
    if (group_partials < 0) { group_partials = 0; }
    if (group_partials > kSamplerPartialsPerGroup) { group_partials = kSamplerPartialsPerGroup; }

    if (greedy) {
        unsigned long long best = 0ull;
        for (int p = tid; p < group_partials; p += blockDim.x) {
            const int off = sampling_partial_offset(workspace, col, group_begin + p, 0);
            if (workspace.partial_keys[off] > best) { best = workspace.partial_keys[off]; }
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            const int out_off = sampling_partial_offset(workspace, col, partial_blocks + group, 0);
            workspace.partial_keys[out_off] = best;
            __threadfence();
            const int done = atomicAdd(&workspace.group_done[col], 1) + 1;
            is_last        = (done == group_count) ? 1 : 0;
        }
        __syncthreads();
        if (!is_last) { return; }
        __threadfence();

        best = 0ull;
        for (int p = tid; p < group_count; p += blockDim.x) {
            const int off = sampling_partial_offset(workspace, col, partial_blocks + p, 0);
            if (workspace.partial_keys[off] > best) { best = workspace.partial_keys[off]; }
        }
        __syncthreads();
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            const int row    = sampling_key_index(best);
            const int picked = draft.id_map ? draft.id_map[row] : row;
            out[col]         = picked;
            if (draft.count_tokens && cfg.token_counts != nullptr) {
                atomicAdd(&cfg.token_counts[picked], 1);
            }
            if (draft.dist != nullptr) { draft.dist[col].n = 0; }
            workspace.group_done[col] = 0;
        }
        return;
    }

    const int group_n = group_partials * cap;
#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int p = item * blockDim.x + tid;
        if (p < group_n) {
            const int partial = group_begin + p / cap;
            const int j       = p - (p / cap) * cap;
            const int off     = sampling_partial_offset(workspace, col, partial, j);
            keys[item]        = workspace.partial_keys[off];
        } else {
            keys[item] = 0ull;
        }
    }
    SamplingGroupSort(sort_storage).Sort(keys, SamplingKeyGreater{});

#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int rank = tid * kSamplerGroupItemsPerThread + item;
        if (rank < cap) {
            const int out_off =
                sampling_partial_offset(workspace, col, partial_blocks + group, rank);
            workspace.partial_keys[out_off] = keys[item];
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const int done = atomicAdd(&workspace.group_done[col], 1) + 1;
        is_last        = (done == group_count) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) { return; }
    __threadfence();

    const int final_n = group_count * cap;
#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int p = item * blockDim.x + tid;
        if (p < final_n) {
            const int partial = partial_blocks + p / cap;
            const int j       = p - (p / cap) * cap;
            const int off     = sampling_partial_offset(workspace, col, partial, j);
            keys[item]        = workspace.partial_keys[off];
        } else {
            keys[item] = 0ull;
        }
    }
    __syncthreads();
    SamplingGroupSort(sort_storage).Sort(keys, SamplingKeyGreater{});

#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int rank = tid * kSamplerGroupItemsPerThread + item;
        if (rank < cap) {
            cand_val[rank] = sampling_key_float(keys[item]);
            cand_idx[rank] = sampling_key_index(keys[item]);
        }
    }
    __syncthreads();

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);
    if (tid == 0) {
        const int support = n_support;
        const float u     = sampling_uniform(cfg.seed, logical_positions[col] + draft.position_offset,
                                             purpose, draft.draw != nullptr ? *draft.draw : 0u);
        float acc         = 0.0f;
        int row           = cand_idx[support - 1];
        for (int j = 0; j < support; ++j) {
            acc += prob[j];
            if (u < acc) {
                row = cand_idx[j];
                break;
            }
        }
        const int picked = draft.id_map ? draft.id_map[row] : row;
        out[col]         = picked;
        if (draft.count_tokens && cfg.token_counts != nullptr) {
            atomicAdd(&cfg.token_counts[picked], 1);
        }
        if (draft.dist != nullptr) {
            DraftDistribution& q = draft.dist[col];
            q.n                  = support;
            for (int j = 0; j < support; ++j) {
                q.ids[j]   = draft.id_map ? draft.id_map[cand_idx[j]] : cand_idx[j];
                q.probs[j] = prob[j];
            }
        }
        workspace.group_done[col] = 0;
    }
}

__global__ void increment_token_counts_kernel(const std::int32_t* token_ids, std::int32_t count,
                                              std::int32_t* token_counts) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) { atomicAdd(&token_counts[token_ids[index]], 1); }
}

void check_route(std::int32_t token_domain, std::int32_t columns, const char* what) {
    if (token_domain > dims::kVocab || !sampler_route_ok(token_domain, columns)) {
        throw std::invalid_argument(std::string(what) +
                                    ": token_domain must be in (256, 248320] and columns in "
                                    "[1, 16]");
    }
}

} // namespace

std::size_t sampling_workspace_bytes(std::int32_t token_domain, std::int32_t max_columns) {
    check_route(token_domain, max_columns, "sampling_workspace_bytes");
    return make_sampling_workspace_layout(token_domain, max_columns).bytes;
}

namespace {

void launch_sample(const float* logits, std::int32_t T, std::int32_t token_domain,
                   std::int32_t row_stride, const SamplingConfig* config,
                   const std::int32_t* slot_ids, const std::int32_t* positions,
                   std::int32_t purpose, std::int32_t* out, const DraftArgs& draft,
                   void* workspace, std::size_t workspace_bytes, cudaStream_t stream,
                   const char* what) {
    check_route(token_domain, T, what);
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, T);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument(std::string(what) + ": workspace too small");
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t groups         = sampler_group_count(partial_blocks);
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(partial_blocks),
                            static_cast<unsigned int>(T));
    sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        logits, config, slot_ids, token_domain, row_stride, scratch, draft);
    CUDA_CHECK(cudaGetLastError());
    const dim3 group_grid(static_cast<unsigned int>(groups), static_cast<unsigned int>(T));
    sampling_group_finalize_sample_kernel<<<group_grid, kSamplerGroupBlock, 0, stream>>>(
        out, config, slot_ids, positions, purpose, token_domain, partial_blocks, groups, scratch,
        draft);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void sample(const float* logits, std::int32_t T, std::int32_t token_domain,
            const SamplingConfig* config, const std::int32_t* positions, std::int32_t purpose,
            std::int32_t* out, void* workspace, std::size_t workspace_bytes,
            cudaStream_t stream) {
    if (T == 0) { return; }
    launch_sample(logits, T, token_domain, dims::kVocab, config, nullptr, positions, purpose, out,
                  DraftArgs{}, workspace, workspace_bytes, stream, "sample");
}

void sample_batched(const float* logits, std::int32_t B, std::int32_t token_domain,
                    const SamplingConfig* configs, const std::int32_t* slot_ids,
                    const std::int32_t* positions, std::int32_t purpose, std::int32_t* out,
                    void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    if (B == 0) { return; }
    if (slot_ids == nullptr) {
        throw std::invalid_argument("sample_batched: slot_ids must be non-null");
    }
    launch_sample(logits, B, token_domain, dims::kVocab, configs, slot_ids, positions, purpose, out,
                  DraftArgs{}, workspace, workspace_bytes, stream, "sample_batched");
}

void sample_drafts(const float* logits, std::int32_t rows, std::int32_t token_domain,
                   std::int32_t row_stride, const std::int32_t* id_map, const SamplingConfig* config,
                   const std::int32_t* positions, std::int32_t position_offset,
                   const std::uint32_t* draw, const std::int32_t* overlay,
                   std::int32_t overlay_len, std::int32_t* out, DraftDistribution* dist,
                   void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    if (rows == 0) { return; }
    if (row_stride < token_domain || overlay_len < 0 || (overlay_len > 0 && overlay == nullptr)) {
        throw std::invalid_argument("sample_drafts: bad row stride or overlay");
    }
    DraftArgs draft;
    draft.id_map          = id_map;
    draft.overlay         = overlay;
    draft.overlay_len     = overlay_len;
    draft.position_offset = position_offset;
    draft.draw            = draw;
    draft.dist            = dist;
    draft.count_tokens    = 0;
    launch_sample(logits, rows, token_domain, row_stride, config, nullptr, positions,
                  kSamplePurposeDraft, out, draft, workspace, workspace_bytes, stream,
                  "sample_drafts");
}

namespace {

__launch_bounds__(kSamplerBlock) __global__ void shard_partial_topk_kernel(
    const float* __restrict__ logits_shard, const SamplingConfig* __restrict__ configs,
    const std::int32_t* __restrict__ slot_ids, const std::int32_t* __restrict__ drafts_overlay,
    const std::int32_t* __restrict__ current_extent, std::int32_t max_extent,
    std::int32_t shard_vocab, std::int32_t vocab_offset, std::int32_t full_vocab,
    std::int32_t num_tiles, SamplingWorkspace workspace, const TreeSpecDev* __restrict__ tree) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    if (tile == 0 && col == 0 && threadIdx.x == 0) {
        *workspace.speculative_finalize_count = 0;
    }
    if (current_extent != nullptr) {
        int extent = *current_extent;
        extent     = extent < 0 ? 0 : (extent > max_extent ? max_extent : extent);
        if (col > extent) { return; }
    }
    const SamplingConfig cfg = slot_ids ? configs[slot_ids[col]] : *configs;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, full_vocab);

    const std::int64_t base = static_cast<std::int64_t>(col) * shard_vocab;
    const int tile_len      = (shard_vocab + num_tiles - 1) / num_tiles;
    const int t_begin       = tile * tile_len;
    const int t_end         = min(shard_vocab, t_begin + tile_len);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
            const float raw      = logits_shard[base + v];
            const int v_global   = vocab_offset + v;
            const float adjusted =
                penalties
                    ? (drafts_overlay != nullptr
                           ? sampling_adjusted_logit_tree(raw, v_global, cfg, drafts_overlay, col,
                                                          tree)
                           : sampling_adjusted_logit(raw, v_global, cfg, nullptr, 0))
                    : raw;
            const unsigned long long key = sampling_sort_key(adjusted, v_global);
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = best;
        }
        return;
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    unsigned long long top20 = 0ull;
    for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
        const int v            = chunk + lane;
        unsigned long long key = 0ull;
        if (v < t_end) {
            const float raw      = logits_shard[base + v];
            const int v_global   = vocab_offset + v;
            const float adjusted =
                penalties
                    ? (drafts_overlay != nullptr
                           ? sampling_adjusted_logit_tree(raw, v_global, cfg, drafts_overlay, col,
                                                          tree)
                           : sampling_adjusted_logit(raw, v_global, cfg, nullptr, 0))
                    : raw;
            key = sampling_sort_key(adjusted, v_global);
        }
        top20 = spec_warp_merge_top20_from32(top20, key, cap, lane);
    }

    __shared__ unsigned long long smem[kSamplerBlock / 32][kSamplerCandidateCap];
    if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
    __syncthreads();

    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < kSamplerBlock / 32; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
            merged                        = spec_warp_merge_top20(merged, cand, lane);
        }
        if (lane < cap) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane)] = merged;
        }
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__ void shard_merge_push_topk_kernel(
    const SamplingConfig* __restrict__ configs, const std::int32_t* __restrict__ slot_ids,
    const std::int32_t* __restrict__ current_extent, std::int32_t max_extent,
    std::int32_t full_vocab, std::int32_t cols, std::int32_t num_tiles,
    SamplingWorkspace workspace, unsigned long long* __restrict__ peer_topk_dst,
    std::uint32_t* __restrict__ peer_flag, std::uint32_t* __restrict__ local_seq) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    bool active = true;
    if (current_extent != nullptr) {
        int extent = *current_extent;
        extent     = extent < 0 ? 0 : (extent > max_extent ? max_extent : extent);
        active     = (col <= extent);
    }

    if (active) {
        const SamplingConfig cfg = slot_ids ? configs[slot_ids[col]] : *configs;
        const bool greedy        = !(cfg.temperature > 0.0f);
        const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, full_vocab);

        if (greedy) {
            __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];
            unsigned long long best = 0ull;
            for (int t = tid; t < num_tiles; t += kSamplerGroupBlock) {
                const unsigned long long key =
                    workspace.partial_keys[sampling_partial_offset(workspace, col, t, 0)];
                if (key > best) best = key;
            }
            best = sampling_block_max_key(best, greedy_warp_keys);
            if (warp == 0) {
                const unsigned long long best0 = __shfl_sync(0xffffffffu, best, 0);
                if (lane < kSamplerCandidateCap) {
                    peer_topk_dst[col * kSamplerCandidateCap + lane] = (lane == 0) ? best0 : 0ull;
                }
            }
        } else {
            unsigned long long top20 = 0ull;
            for (int t = warp; t < num_tiles; t += (kSamplerGroupBlock / 32)) {
                const unsigned long long cand =
                    (lane < cap)
                        ? workspace.partial_keys[sampling_partial_offset(workspace, col, t, lane)]
                        : 0ull;
                top20 = spec_warp_merge_top20(top20, cand, lane);
            }
            __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
            if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
            __syncthreads();
            if (warp == 0) {
                unsigned long long merged = (lane < kSamplerCandidateCap) ? smem[0][lane] : 0ull;
#pragma unroll
                for (int w = 1; w < kSamplerGroupBlock / 32; ++w) {
                    const unsigned long long cand =
                        (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
                    merged = spec_warp_merge_top20(merged, cand, lane);
                }
                if (lane < kSamplerCandidateCap) {
                    peer_topk_dst[col * kSamplerCandidateCap + lane] = (lane < cap) ? merged : 0ull;
                }
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        // Flush this CTA's peer P2P writes to system scope before signaling completion.
        __threadfence_system();
        const int done = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
        if (done == cols) {
            *workspace.speculative_finalize_count = 0;
            __threadfence_system();
            const std::uint32_t seq = local_seq[0] + 1u;
            local_seq[0]            = seq;
            sampling_st_release_sys(peer_flag, seq);
        }
    }
}

__global__ void wait_peer_topk_kernel(const std::uint32_t* __restrict__ local_flag,
                                      std::uint32_t* __restrict__ local_seq) {
    if (threadIdx.x == 0) {
        const std::uint32_t seq = local_seq[0] + 1u;
        local_seq[0]            = seq;
        while (sampling_ld_acquire_sys(local_flag) < seq) {
        }
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__ void sample_tp2_finalize_kernel(
    std::int32_t* __restrict__ out, const SamplingConfig* __restrict__ configs,
    const std::int32_t* __restrict__ slot_ids, const std::int32_t* __restrict__ logical_positions,
    std::int32_t purpose, std::int32_t full_vocab, std::int32_t num_tiles,
    SamplingWorkspace workspace, const unsigned long long* __restrict__ peer_topk_src) {
    const int col            = static_cast<int>(blockIdx.y);
    const int tid            = static_cast<int>(threadIdx.x);
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const SamplingConfig cfg = slot_ids ? configs[slot_ids[col]] : *configs;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, full_vocab);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];
        unsigned long long best = 0ull;
        for (int t = tid; t < num_tiles; t += kSamplerGroupBlock) {
            const unsigned long long key =
                workspace.partial_keys[sampling_partial_offset(workspace, col, t, 0)];
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            const unsigned long long peer_best = peer_topk_src[col * kSamplerCandidateCap];
            if (peer_best > best) best = peer_best;
            const int picked = sampling_key_index(best);
            out[col]         = picked;
            if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
        }
        return;
    }

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;

    unsigned long long top20 = 0ull;
    for (int t = warp; t < num_tiles; t += (kSamplerGroupBlock / 32)) {
        const unsigned long long cand =
            (lane < cap) ? workspace.partial_keys[sampling_partial_offset(workspace, col, t, lane)]
                         : 0ull;
        top20 = spec_warp_merge_top20(top20, cand, lane);
    }
    __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
    if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
    __syncthreads();

    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < kSamplerGroupBlock / 32; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
            merged                        = spec_warp_merge_top20(merged, cand, lane);
        }
        const unsigned long long peer_cand =
            (lane < cap) ? peer_topk_src[col * kSamplerCandidateCap + lane] : 0ull;
        merged = spec_warp_merge_top20(merged, peer_cand, lane);
        if (lane < cap) {
            cand_val[lane] = sampling_key_float(merged);
            cand_idx[lane] = sampling_key_index(merged);
        }
    }
    __syncthreads();

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);
    if (tid == 0) {
        const int support = n_support;
        const float u     = sampling_uniform(cfg.seed, logical_positions[col], purpose, 0u);
        float acc         = 0.0f;
        int picked        = cand_idx[support - 1];
        for (int j = 0; j < support; ++j) {
            acc += prob[j];
            if (u < acc) {
                picked = cand_idx[j];
                break;
            }
        }
        out[col] = picked;
        if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
    }
}

void launch_sample_tp2(const float* logits_shard, std::int32_t cols, std::int32_t shard_vocab,
                       std::int32_t full_vocab, const SamplingConfig* configs,
                       const std::int32_t* slot_ids, const std::int32_t* positions,
                       std::int32_t purpose, std::int32_t* out, void* workspace,
                       std::size_t workspace_bytes, const unsigned long long* peer_topk_src,
                       const std::uint32_t* local_flag, std::uint32_t* local_seq,
                       cudaStream_t stream, const char* what) {
    check_route(full_vocab, cols, what);
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(full_vocab, cols);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument(std::string(what) + ": workspace too small");
    }
    const std::int32_t num_tiles    = shard_topk_num_tiles(shard_vocab, cols);
    const SamplingWorkspace scratch = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(num_tiles),
                            static_cast<unsigned int>(cols));
    shard_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        logits_shard, configs, slot_ids, nullptr, nullptr, 0, shard_vocab, 0, full_vocab,
        num_tiles, scratch, nullptr);
    CUDA_CHECK(cudaGetLastError());
    wait_peer_topk_kernel<<<1, 32, 0, stream>>>(local_flag, local_seq);
    CUDA_CHECK(cudaGetLastError());
    const dim3 final_grid(1u, static_cast<unsigned int>(cols));
    sample_tp2_finalize_kernel<<<final_grid, kSamplerGroupBlock, 0, stream>>>(
        out, configs, slot_ids, positions, purpose, full_vocab, num_tiles, scratch, peer_topk_src);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void sample_shard_topk_push(const float* logits_shard, std::int32_t cols,
                            std::int32_t shard_vocab, std::int32_t vocab_offset,
                            std::int32_t full_vocab, const SamplingConfig* configs,
                            const std::int32_t* slot_ids, const std::int32_t* drafts_overlay,
                            const std::int32_t* current_extent, std::int32_t max_extent,
                            void* workspace, std::size_t workspace_bytes,
                            unsigned long long* peer_topk_dst, std::uint32_t* peer_flag,
                            std::uint32_t* local_seq, cudaStream_t stream,
                            const TreeSpecDev* tree) {
    if (cols == 0) { return; }
    check_route(full_vocab, cols, "sample_shard_topk_push");
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(full_vocab, cols);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument("sample_shard_topk_push: workspace too small");
    }
    const std::int32_t num_tiles    = shard_topk_num_tiles(shard_vocab, cols);
    const SamplingWorkspace scratch = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(num_tiles),
                            static_cast<unsigned int>(cols));
    shard_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        logits_shard, configs, slot_ids, drafts_overlay, current_extent, max_extent, shard_vocab,
        vocab_offset, full_vocab, num_tiles, scratch, tree);
    CUDA_CHECK(cudaGetLastError());
    const dim3 push_grid(1u, static_cast<unsigned int>(cols));
    shard_merge_push_topk_kernel<<<push_grid, kSamplerGroupBlock, 0, stream>>>(
        configs, slot_ids, current_extent, max_extent, full_vocab, cols, num_tiles, scratch,
        peer_topk_dst, peer_flag, local_seq);
    CUDA_CHECK(cudaGetLastError());
}

void sample_tp2(const float* logits_shard, std::int32_t T, std::int32_t shard_vocab,
                std::int32_t full_vocab, const SamplingConfig* config,
                const std::int32_t* positions, std::int32_t purpose, std::int32_t* out,
                void* workspace, std::size_t workspace_bytes,
                const unsigned long long* peer_topk_src, const std::uint32_t* local_flag,
                std::uint32_t* local_seq, cudaStream_t stream) {
    if (T == 0) { return; }
    launch_sample_tp2(logits_shard, T, shard_vocab, full_vocab, config, nullptr, positions,
                      purpose, out, workspace, workspace_bytes, peer_topk_src, local_flag,
                      local_seq, stream, "sample_tp2");
}

void sample_batched_tp2(const float* logits_shard, std::int32_t B, std::int32_t shard_vocab,
                        std::int32_t full_vocab, const SamplingConfig* configs,
                        const std::int32_t* slot_ids, const std::int32_t* positions,
                        std::int32_t purpose, std::int32_t* out, void* workspace,
                        std::size_t workspace_bytes, const unsigned long long* peer_topk_src,
                        const std::uint32_t* local_flag, std::uint32_t* local_seq,
                        cudaStream_t stream) {
    if (B == 0) { return; }
    if (slot_ids == nullptr) {
        throw std::invalid_argument("sample_batched_tp2: slot_ids must be non-null");
    }
    launch_sample_tp2(logits_shard, B, shard_vocab, full_vocab, configs, slot_ids, positions,
                      purpose, out, workspace, workspace_bytes, peer_topk_src, local_flag,
                      local_seq, stream, "sample_batched_tp2");
}

void increment_token_counts(const std::int32_t* token_ids, std::int32_t count,
                            std::int32_t* token_counts, cudaStream_t stream) {
    if (count <= 0) { return; }
    constexpr int kBlock = 256;
    increment_token_counts_kernel<<<div_up(count, kBlock), kBlock, 0, stream>>>(
        token_ids, count, token_counts);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels
