// Modified for qwengine from cinference:src/ops/kernel/speculative_round.cuh @ 383e5db. See NOTICE.
// (Also merges cinference:src/ops/launcher/speculative_round.cu.)
//
// Single-request chain verification over FP32 logits [k+1][248320]. Trees, sparse proposals,
// KV compaction and batch > 1 are not part of qwengine.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"

#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

__global__ void speculative_prepare_verify_inputs_kernel(const std::int32_t* anchor,
                                                         const std::int32_t* drafts,
                                                         const std::int32_t* base_position,
                                                         const std::int32_t* current_extent,
                                                         std::int32_t* verify_ids,
                                                         std::int32_t* positions, std::int32_t k) {
    const int T = k + 1;
    int extent  = *current_extent;
    extent      = extent < 0 ? 0 : (extent > k ? k : extent);
    for (int j = static_cast<int>(threadIdx.x); j < T; j += blockDim.x) {
        verify_ids[j] = j == 0 ? *anchor : (j <= extent ? drafts[j - 1] : *anchor);
        if (positions != nullptr) { positions[j] = *base_position + (j <= extent ? j : extent); }
    }
}

__device__ __forceinline__ void
speculative_store_accept_result(const std::int32_t* drafts, std::int32_t k,
                                std::int32_t accepted_count, std::int32_t terminal_token,
                                std::int32_t* length, std::int32_t* anchor,
                                std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                                std::int32_t* accepted, const SamplingConfig& config) {
    for (int i = 0; i <= k; ++i) { licensed_tokens[i] = 0; }
    for (int i = 0; i < accepted_count; ++i) { licensed_tokens[i] = drafts[i]; }
    licensed_tokens[accepted_count] = terminal_token;

    const int produced = accepted_count + 1;
    *licensed_count    = produced;
    *accepted          = accepted_count;
    *anchor            = terminal_token;
    *length += produced;
    if (config.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) { atomicAdd(&config.token_counts[licensed_tokens[i]], 1); }
    }
}

__device__ __forceinline__ void
speculative_store_tree_result(const std::int32_t* drafts, std::int32_t k,
                              const std::int8_t* path, std::int32_t accepted_count,
                              std::int32_t terminal_token, std::int32_t* length,
                              std::int32_t* anchor, std::int32_t* licensed_tokens,
                              std::int32_t* licensed_count, std::int32_t* accepted,
                              std::int8_t* winning_path_out, const SamplingConfig& config) {
    for (int i = 0; i <= k; ++i) { licensed_tokens[i] = 0; }
    for (int i = 0; i < accepted_count; ++i) {
        const int node     = static_cast<int>(path[i + 1]);
        licensed_tokens[i] = drafts[node - 1];
    }
    licensed_tokens[accepted_count] = terminal_token;
    if (winning_path_out != nullptr) {
        for (int i = 0; i <= accepted_count; ++i) { winning_path_out[i] = path[i]; }
    }
    const int produced = accepted_count + 1;
    *licensed_count    = produced;
    *accepted          = accepted_count;
    *anchor            = terminal_token;
    *length += produced;
    if (config.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) { atomicAdd(&config.token_counts[licensed_tokens[i]], 1); }
    }
}

// Lossless greedy tree walk: matches target argmax against children of current node.
template <typename TargetFn>
__device__ __forceinline__ void
speculative_tree_walk_greedy(const TreeSpecDev* tree, const std::int32_t* drafts,
                             std::int32_t extent, std::int32_t k, TargetFn&& target_at,
                             std::int32_t* length, std::int32_t* anchor,
                             std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                             std::int32_t* accepted, std::int8_t* winning_path_out,
                             const SamplingConfig& cfg) {
    std::int8_t path[kTreeMaxNodes];
    int cur   = 0;
    int depth = 0;
    int tstar = 0;
    path[0]   = 0;
    while (true) {
        const int target  = target_at(cur);
        int matched_child = -1;
        for (int ch = static_cast<int>(tree->first_child[cur]); ch >= 0;
             ch     = static_cast<int>(tree->next_sibling[ch])) {
            if (ch <= extent && drafts[ch - 1] == target) {
                matched_child = ch;
                break;
            }
        }
        if (matched_child >= 0 && depth + 1 < kTreeMaxNodes) {
            ++depth;
            path[depth] = static_cast<std::int8_t>(matched_child);
            cur         = matched_child;
        } else {
            tstar = target;
            break;
        }
    }
    speculative_store_tree_result(drafts, k, path, depth, tstar, length, anchor, licensed_tokens,
                                  licensed_count, accepted, winning_path_out, cfg);
}

// Lossless stochastic tree verification (SpecInfer / exact sequential sibling residual rejection).
// Preserves exact 0.0 KLD against the target distribution p_cur at every depth.
__device__ __forceinline__ void
speculative_tree_walk_sample(const TreeSpecDev* tree, const std::int32_t* drafts,
                             std::int32_t extent, std::int32_t k,
                             const SamplingWorkspace& workspace, std::int32_t* length,
                             std::int32_t* anchor, std::int32_t* licensed_tokens,
                             std::int32_t* licensed_count, std::int32_t* accepted,
                             std::int8_t* winning_path_out, const SamplingConfig& cfg) {
    const int L = *length;
    std::int8_t path[kTreeMaxNodes];
    int cur   = 0;
    int depth = 0;
    int tstar = 0;
    path[0]   = 0;
    while (true) {
        const int n            = workspace.dist_support[cur];
        const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(cur, 0);
        const float* dist_prob = workspace.dist_prob + sampling_dist_offset(cur, 0);
        float rem_prob[kSamplerCandidateCap];
        for (int j = 0; j < n; ++j) rem_prob[j] = dist_prob[j];
        float rem_mass    = 1.0f;
        int matched_child = -1;
        bool had_children = false;
        for (int ch = static_cast<int>(tree->first_child[cur]); ch >= 0;
             ch     = static_cast<int>(tree->next_sibling[ch])) {
            if (ch > extent) continue;
            had_children = true;
            const int d  = drafts[ch - 1];
            int match_j  = -1;
            float pd     = 0.0f;
            for (int j = 0; j < n; ++j) {
                if (dist_idx[j] == d) {
                    match_j = j;
                    pd      = rem_prob[j];
                    break;
                }
            }
            if (pd > 0.0f) {
                const float u = sampling_uniform(cfg.seed, L + depth + 1,
                                                 kSamplePurposeSpeculativeAccept,
                                                 static_cast<std::uint32_t>(ch));
                if (u * rem_mass < pd) {
                    matched_child = ch;
                    break;
                }
                rem_prob[match_j] = 0.0f;
                rem_mass -= pd;
                if (rem_mass < 0.0f) rem_mass = 0.0f;
            }
        }
        if (matched_child >= 0 && depth + 1 < kTreeMaxNodes) {
            ++depth;
            path[depth] = static_cast<std::int8_t>(matched_child);
            cur         = matched_child;
        } else {
            const float ur = sampling_uniform(
                cfg.seed, L + depth + 1,
                had_children ? kSamplePurposeSpeculativeCorrection : kSamplePurposeSpeculativeBonus,
                0u);
            tstar = sampling_pick_from_support(dist_idx, rem_prob, n, -1, ur);
            break;
        }
    }
    speculative_store_tree_result(drafts, k, path, depth, tstar, length, anchor, licensed_tokens,
                                  licensed_count, accepted, winning_path_out, cfg);
}

// Per (tile, column): threshold-filtered exact warp-bitonic top-`cap` (cap <= 20) over
// penalty-adjusted column logits. Uses <= 64 tiles per column (~8x fewer blocks & zero CUB sort).
__launch_bounds__(kSamplerBlock) __global__ void speculative_sampling_partial_topk_kernel(
    const float* logits, const std::int32_t* drafts, const std::int32_t* current_extent,
    const SamplingConfig* config, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t k, std::int32_t num_tiles, SamplingWorkspace workspace,
    const TreeSpecDev* tree) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    int extent     = *current_extent;
    extent         = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg = *config;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    if (greedy && !penalties) { return; }
    if (tile == 0 && threadIdx.x == 0) {
        workspace.group_done[col] = 0;
        if (col == 0) { *workspace.speculative_finalize_count = 0; }
    }

    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int cap           = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_len      = (token_domain + num_tiles - 1) / num_tiles;
    const int t_begin       = tile * tile_len;
    const int t_end         = min(token_domain, t_begin + tile_len);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
            const float raw      = logits[base + v];
            const float adjusted = sampling_adjusted_logit_tree(raw, v, cfg, drafts, col, tree);
            const unsigned long long key = sampling_sort_key(adjusted, v);
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = best;
        }
        return;
    }

    unsigned long long top20 = 0ull;
    for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
        const int v = chunk + lane;
        unsigned long long key = 0ull;
        if (v < t_end) {
            const float raw = logits[base + v];
            const float adjusted =
                penalties ? sampling_adjusted_logit_tree(raw, v, cfg, drafts, col, tree) : raw;
            key = sampling_sort_key(adjusted, v);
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

// One CTA per column merges all `num_tiles` (<= 64) tile top-20 lists via warp bitonic sort,
// normalizes the truncated target distribution, and the last column to finish runs sequential
// accept/commit.
__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_sampling_group_finalize_kernel(
    const std::int32_t* target_tokens, const std::int32_t* drafts,
    const std::int32_t* current_extent, std::int32_t* length, std::int32_t* anchor,
    std::int32_t* licensed_tokens, std::int32_t* licensed_count, std::int32_t* accepted,
    const SamplingConfig* config, std::int32_t token_domain, std::int32_t k,
    std::int32_t num_tiles, SamplingWorkspace workspace,
    const DraftDistribution* draft_dist, const std::int32_t* draft_kind,
    const TreeSpecDev* tree, std::int8_t* winning_path) {
    const int col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    int extent    = *current_extent;
    extent        = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg = *config;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;

    if (greedy && !penalties) {
        if (tid == 0 && col == 0) {
            if (tree != nullptr && tree->active) {
                speculative_tree_walk_greedy(
                    tree, drafts, extent, k, [&](int node) { return target_tokens[node]; }, length,
                    anchor, licensed_tokens, licensed_count, accepted, winning_path, cfg);
            } else {
                int a = 0;
                while (a < extent && target_tokens[a] == drafts[a]) { ++a; }
                speculative_store_accept_result(drafts, k, a, target_tokens[a], length, anchor,
                                                licensed_tokens, licensed_count, accepted, cfg);
                if (winning_path != nullptr) {
                    for (int i = 0; i <= a; ++i) winning_path[i] = static_cast<std::int8_t>(i);
                }
            }
        }
        return;
    }

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cap  = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);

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
            cand_val[0] = sampling_key_float(best);
            cand_idx[0] = sampling_key_index(best);
        }
        __syncthreads();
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
            if (lane < cap) {
                cand_val[lane] = sampling_key_float(merged);
                cand_idx[lane] = sampling_key_index(merged);
            }
        }
        __syncthreads();
    }

    if (greedy) {
        if (tid == 0) {
            workspace.dist_idx[sampling_dist_offset(col, 0)] = cand_idx[0];
            workspace.group_done[col]                        = 0;
            __threadfence();
            const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
            if (done_cols == extent + 1) {
                __threadfence();
                if (tree != nullptr && tree->active) {
                    speculative_tree_walk_greedy(
                        tree, drafts, extent, k,
                        [&](int node) {
                            return workspace.dist_idx[sampling_dist_offset(node, 0)];
                        },
                        length, anchor, licensed_tokens, licensed_count, accepted, winning_path,
                        cfg);
                } else {
                    int a     = 0;
                    int tstar = 0;
                    for (int i = 0; i <= extent; ++i) {
                        const int selected = workspace.dist_idx[sampling_dist_offset(i, 0)];
                        if (i < extent && selected == drafts[i]) {
                            a = i + 1;
                            continue;
                        }
                        tstar = selected;
                        break;
                    }
                    speculative_store_accept_result(drafts, k, a, tstar, length, anchor,
                                                    licensed_tokens, licensed_count, accepted, cfg);
                    if (winning_path != nullptr) {
                        for (int i = 0; i <= a; ++i) winning_path[i] = static_cast<std::int8_t>(i);
                    }
                }
                *workspace.speculative_finalize_count = 0;
            }
        }
        return;
    }

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);

    if (tid == 0) {
        workspace.dist_support[col] = n_support;
        for (int j = 0; j < n_support; ++j) {
            const int off            = sampling_dist_offset(col, j);
            workspace.dist_idx[off]  = cand_idx[j];
            workspace.dist_prob[off] = prob[j];
        }
        workspace.group_done[col] = 0;
        __threadfence();
        const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
        if (done_cols == extent + 1) {
            __threadfence();
            if (tree != nullptr && tree->active) {
                speculative_tree_walk_sample(tree, drafts, extent, k, workspace, length, anchor,
                                             licensed_tokens, licensed_count, accepted,
                                             winning_path, cfg);
                *workspace.speculative_finalize_count = 0;
                return;
            }
            const int L        = *length;
            const bool coupled = draft_dist != nullptr && draft_kind != nullptr && *draft_kind != 0;
            int a              = 0;
            int tstar          = 0;
            for (int i = 0; i <= extent; ++i) {
                const int n            = workspace.dist_support[i];
                const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(i, 0);
                const float* dist_prob = workspace.dist_prob + sampling_dist_offset(i, 0);
                if (i < extent) {
                    const int d = drafts[i];
                    float pd    = 0.0f;
                    for (int j = 0; j < n; ++j) {
                        if (dist_idx[j] == d) {
                            pd = dist_prob[j];
                            break;
                        }
                    }
                    // q(d) of the distribution the draft was drawn from; one-hot (q(d) = 1) for a
                    // fixed draft, or when the stored distribution does not hold the draft.
                    const DraftDistribution* q = nullptr;
                    float qd                   = 1.0f;
                    if (coupled) {
                        const DraftDistribution& dd = draft_dist[i];
                        const int q_n = dd.n < kDraftSupport ? dd.n : kDraftSupport;
                        for (int j = 0; j < q_n; ++j) {
                            if (dd.ids[j] == d && dd.probs[j] > 0.0f) {
                                q  = &dd;
                                qd = dd.probs[j];
                                break;
                            }
                        }
                    }
                    const float u =
                        sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeAccept, 0u);
                    if (u * qd < pd) {
                        a = i + 1;
                        continue;
                    }
                    const float ur = sampling_uniform(cfg.seed, L + i + 1,
                                                      kSamplePurposeSpeculativeCorrection, 0u);
                    tstar = q != nullptr
                                ? sampling_pick_residual(dist_idx, dist_prob, n, q->ids, q->probs,
                                                         q->n < kDraftSupport ? q->n : kDraftSupport,
                                                         ur)
                                : sampling_pick_from_support(dist_idx, dist_prob, n, d, ur);
                    break;
                }
                const float u =
                    sampling_uniform(cfg.seed, L + extent + 1, kSamplePurposeSpeculativeBonus, 0u);
                tstar = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
            }
            speculative_store_accept_result(drafts, k, a, tstar, length, anchor, licensed_tokens,
                                            licensed_count, accepted, cfg);
            if (winning_path != nullptr) {
                for (int i = 0; i <= a; ++i) winning_path[i] = static_cast<std::int8_t>(i);
            }
            *workspace.speculative_finalize_count = 0;
        }
    }
}

void check_drafts(std::int32_t token_domain, std::int32_t k, const char* what) {
    if (k < 1 || token_domain > dims::kVocab || !sampler_route_ok(token_domain, k + 1)) {
        throw std::invalid_argument(std::string(what) +
                                    ": token_domain must be in (256, 248320] and k in [1, 15]");
    }
}

} // namespace

void speculative_prepare_verify_inputs(const std::int32_t* anchor, const std::int32_t* drafts,
                                       const std::int32_t* base_position,
                                       const std::int32_t* current_extent, std::int32_t k,
                                       std::int32_t* verify_ids, std::int32_t* positions,
                                       cudaStream_t stream) {
    if (k < 1 || k + 1 > 32) {
        throw std::invalid_argument("speculative_prepare_verify_inputs: k must be in [1, 31]");
    }
    speculative_prepare_verify_inputs_kernel<<<1, 32, 0, stream>>>(
        anchor, drafts, base_position, current_extent, verify_ids, positions, k);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t speculative_accept_workspace_bytes(std::int32_t token_domain,
                                               std::int32_t max_drafts) {
    check_drafts(token_domain, max_drafts, "speculative_accept_workspace_bytes");
    return make_sampling_workspace_layout(token_domain, max_drafts + 1).bytes;
}

void speculative_accept(const std::int32_t* target_tokens, const float* logits,
                        const std::int32_t* drafts, const std::int32_t* current_extent,
                        std::int32_t k, std::int32_t token_domain, const SamplingConfig* config,
                        std::int32_t* length, std::int32_t* anchor,
                        std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                        std::int32_t* accepted, void* workspace, std::size_t workspace_bytes,
                        cudaStream_t stream, const DraftDistribution* draft_dist,
                        const std::int32_t* draft_kind, const TreeSpecDev* tree,
                        std::int8_t* winning_path) {
    check_drafts(token_domain, k, "speculative_accept");
    const std::int32_t cols              = k + 1;
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, cols);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument("speculative_accept: workspace too small");
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t num_tiles      = partial_blocks < 64 ? partial_blocks : 64;
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(num_tiles),
                            static_cast<unsigned int>(cols));
    speculative_sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        logits, drafts, current_extent, config, token_domain, dims::kVocab, k, num_tiles, scratch,
        tree);
    CUDA_CHECK(cudaGetLastError());
    const dim3 final_grid(1u, static_cast<unsigned int>(cols));
    speculative_sampling_group_finalize_kernel<<<final_grid, kSamplerGroupBlock, 0, stream>>>(
        target_tokens, drafts, current_extent, length, anchor, licensed_tokens, licensed_count,
        accepted, config, token_domain, k, num_tiles, scratch, draft_dist, draft_kind, tree,
        winning_path);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__launch_bounds__(kSamplerBlock) __global__ void speculative_shard_partial_topk_kernel(
    const float* __restrict__ logits_shard, const std::int32_t* __restrict__ drafts,
    const std::int32_t* __restrict__ current_extent, const SamplingConfig* __restrict__ config,
    std::int32_t shard_vocab, std::int32_t full_vocab, std::int32_t k, std::int32_t num_tiles,
    SamplingWorkspace workspace, const TreeSpecDev* __restrict__ tree) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    if (tile == 0 && threadIdx.x == 0) {
        workspace.group_done[col] = 0;
        if (col == 0) { *workspace.speculative_finalize_count = 0; }
    }
    int extent = *current_extent;
    extent     = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }

    const SamplingConfig cfg = *config;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, full_vocab);
    const std::int64_t base  = static_cast<std::int64_t>(col) * shard_vocab;
    const int tile_len       = (shard_vocab + num_tiles - 1) / num_tiles;
    const int t_begin        = tile * tile_len;
    const int t_end          = min(shard_vocab, t_begin + tile_len);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
            const float raw = logits_shard[base + v];
            const float adjusted =
                penalties ? sampling_adjusted_logit_tree(raw, v, cfg, drafts, col, tree) : raw;
            const unsigned long long key = sampling_sort_key(adjusted, v);
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = best;
        }
        return;
    }

    const int warp           = static_cast<int>(threadIdx.x) >> 5;
    const int lane           = static_cast<int>(threadIdx.x) & 31;
    unsigned long long top20 = 0ull;
    for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
        const int v            = chunk + lane;
        unsigned long long key = 0ull;
        if (v < t_end) {
            const float raw = logits_shard[base + v];
            const float adjusted =
                penalties ? sampling_adjusted_logit_tree(raw, v, cfg, drafts, col, tree) : raw;
            key = sampling_sort_key(adjusted, v);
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

__global__ void spec_wait_peer_topk_kernel(const std::uint32_t* __restrict__ local_flag,
                                           std::uint32_t* __restrict__ local_seq) {
    if (threadIdx.x == 0) {
        const std::uint32_t seq = local_seq[0] + 1u;
        local_seq[0]            = seq;
        while (sampling_ld_acquire_sys(local_flag) < seq) {
        }
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_accept_tp2_finalize_kernel(
    const std::int32_t* __restrict__ drafts, const std::int32_t* __restrict__ current_extent,
    std::int32_t* __restrict__ length, std::int32_t* __restrict__ anchor,
    std::int32_t* __restrict__ licensed_tokens, std::int32_t* __restrict__ licensed_count,
    std::int32_t* __restrict__ accepted, const SamplingConfig* __restrict__ config,
    std::int32_t full_vocab, std::int32_t k, std::int32_t num_tiles, SamplingWorkspace workspace,
    const unsigned long long* __restrict__ peer_topk_src,
    const DraftDistribution* __restrict__ draft_dist,
    const std::int32_t* __restrict__ draft_kind, const TreeSpecDev* __restrict__ tree,
    std::int8_t* __restrict__ winning_path) {
    const int col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    int extent    = *current_extent;
    extent        = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }

    const SamplingConfig cfg = *config;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, full_vocab);

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;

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
            workspace.dist_idx[sampling_dist_offset(col, 0)] = sampling_key_index(best);
            workspace.group_done[col]                        = 0;
            __threadfence();
            const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
            if (done_cols == extent + 1) {
                __threadfence();
                if (tree != nullptr && tree->active) {
                    speculative_tree_walk_greedy(
                        tree, drafts, extent, k,
                        [&](int node) {
                            return workspace.dist_idx[sampling_dist_offset(node, 0)];
                        },
                        length, anchor, licensed_tokens, licensed_count, accepted, winning_path,
                        cfg);
                } else {
                    int a     = 0;
                    int tstar = 0;
                    for (int i = 0; i <= extent; ++i) {
                        const int selected = workspace.dist_idx[sampling_dist_offset(i, 0)];
                        if (i < extent && selected == drafts[i]) {
                            a = i + 1;
                            continue;
                        }
                        tstar = selected;
                        break;
                    }
                    speculative_store_accept_result(drafts, k, a, tstar, length, anchor,
                                                    licensed_tokens, licensed_count, accepted, cfg);
                    if (winning_path != nullptr) {
                        for (int i = 0; i <= a; ++i) winning_path[i] = static_cast<std::int8_t>(i);
                    }
                }
                *workspace.speculative_finalize_count = 0;
            }
        }
        return;
    }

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
        workspace.dist_support[col] = n_support;
        for (int j = 0; j < n_support; ++j) {
            const int off            = sampling_dist_offset(col, j);
            workspace.dist_idx[off]  = cand_idx[j];
            workspace.dist_prob[off] = prob[j];
        }
        workspace.group_done[col] = 0;
        __threadfence();
        const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
        if (done_cols == extent + 1) {
            __threadfence();
            if (tree != nullptr && tree->active) {
                speculative_tree_walk_sample(tree, drafts, extent, k, workspace, length, anchor,
                                             licensed_tokens, licensed_count, accepted,
                                             winning_path, cfg);
                *workspace.speculative_finalize_count = 0;
                return;
            }
            const int L        = *length;
            const bool coupled = draft_dist != nullptr && draft_kind != nullptr && *draft_kind != 0;
            int a              = 0;
            int tstar          = 0;
            for (int i = 0; i <= extent; ++i) {
                const int n            = workspace.dist_support[i];
                const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(i, 0);
                const float* dist_prob = workspace.dist_prob + sampling_dist_offset(i, 0);
                if (i < extent) {
                    const int d = drafts[i];
                    float pd    = 0.0f;
                    for (int j = 0; j < n; ++j) {
                        if (dist_idx[j] == d) {
                            pd = dist_prob[j];
                            break;
                        }
                    }
                    const DraftDistribution* q = nullptr;
                    float qd                   = 1.0f;
                    if (coupled) {
                        const DraftDistribution& dd = draft_dist[i];
                        const int q_n = dd.n < kDraftSupport ? dd.n : kDraftSupport;
                        for (int j = 0; j < q_n; ++j) {
                            if (dd.ids[j] == d && dd.probs[j] > 0.0f) {
                                q  = &dd;
                                qd = dd.probs[j];
                                break;
                            }
                        }
                    }
                    const float u =
                        sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeAccept, 0u);
                    if (u * qd < pd) {
                        a = i + 1;
                        continue;
                    }
                    const float ur = sampling_uniform(cfg.seed, L + i + 1,
                                                      kSamplePurposeSpeculativeCorrection, 0u);
                    tstar = q != nullptr
                                ? sampling_pick_residual(dist_idx, dist_prob, n, q->ids, q->probs,
                                                         q->n < kDraftSupport ? q->n : kDraftSupport,
                                                         ur)
                                : sampling_pick_from_support(dist_idx, dist_prob, n, d, ur);
                    break;
                }
                const float u =
                    sampling_uniform(cfg.seed, L + extent + 1, kSamplePurposeSpeculativeBonus, 0u);
                tstar = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
            }
            speculative_store_accept_result(drafts, k, a, tstar, length, anchor, licensed_tokens,
                                            licensed_count, accepted, cfg);
            if (winning_path != nullptr) {
                for (int i = 0; i <= a; ++i) winning_path[i] = static_cast<std::int8_t>(i);
            }
            *workspace.speculative_finalize_count = 0;
        }
    }
}

} // namespace

void speculative_accept_tp2(const float* logits_shard, const std::int32_t* drafts,
                            const std::int32_t* current_extent, std::int32_t k,
                            std::int32_t shard_vocab, std::int32_t full_vocab,
                            const SamplingConfig* config, std::int32_t* length,
                            std::int32_t* anchor, std::int32_t* licensed_tokens,
                            std::int32_t* licensed_count, std::int32_t* accepted, void* workspace,
                            std::size_t workspace_bytes, const unsigned long long* peer_topk_src,
                            const std::uint32_t* local_flag, std::uint32_t* local_seq,
                            cudaStream_t stream, const DraftDistribution* draft_dist,
                            const std::int32_t* draft_kind, const TreeSpecDev* tree,
                            std::int8_t* winning_path) {
    check_drafts(full_vocab, k, "speculative_accept_tp2");
    const std::int32_t cols              = k + 1;
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(full_vocab, cols);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument("speculative_accept_tp2: workspace too small");
    }
    const std::int32_t num_tiles    = shard_topk_num_tiles(shard_vocab, cols);
    const SamplingWorkspace scratch = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(num_tiles),
                            static_cast<unsigned int>(cols));
    speculative_shard_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        logits_shard, drafts, current_extent, config, shard_vocab, full_vocab, k, num_tiles,
        scratch, tree);
    CUDA_CHECK(cudaGetLastError());
    spec_wait_peer_topk_kernel<<<1, 32, 0, stream>>>(local_flag, local_seq);
    CUDA_CHECK(cudaGetLastError());
    const dim3 final_grid(1u, static_cast<unsigned int>(cols));
    speculative_accept_tp2_finalize_kernel<<<final_grid, kSamplerGroupBlock, 0, stream>>>(
        drafts, current_extent, length, anchor, licensed_tokens, licensed_count, accepted, config,
        full_vocab, k, num_tiles, scratch, peer_topk_src, draft_dist, draft_kind, tree,
        winning_path);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels
