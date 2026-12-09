#pragma once

// Fixed-size, 16-byte-aligned device-resident tree specification for lossless Tree-MTP
// speculative decoding (T <= 16). Node 0 is always the anchor (root):
//   parent[0] = -1, depth[0] = 0, ancestor_mask[0] = 1.
// All nodes are ordered topologically (DFS pre-order): parent[t] < t for all t > 0.
#include <cstdint>

namespace qwengine {

inline constexpr std::int32_t kTreeMaxNodes = 16;

struct alignas(16) TreeSpecDev {
    std::int8_t parent[kTreeMaxNodes];          // parent[0] = -1, parent[t] in [0, t-1]
    std::int8_t depth[kTreeMaxNodes];           // depth[0] = 0, depth[t] = depth[parent[t]] + 1
    std::uint32_t ancestor_mask[kTreeMaxNodes]; // bit i set iff node i is ancestor of t (incl. t)
    std::int8_t ple_taps[kTreeMaxNodes][4];     // -9, -6, -3, 0 hop node idx (<0 => conv_state[9+tap])
    std::int8_t first_child[kTreeMaxNodes];     // child linked list (-1 if none)
    std::int8_t next_sibling[kTreeMaxNodes];    // sibling linked list (-1 if none)
    std::int32_t active;                        // 0 = linear fast path, 1 = tree mode
    std::int32_t num_nodes;                     // live tree size in [1, 16]
    std::int32_t base_pos_offset;               // 0 for target verify; -(d-2)*W for MTP beam step d
    std::int32_t _pad;
};
static_assert(sizeof(TreeSpecDev) % 16 == 0, "TreeSpecDev must be 16-byte aligned");

// Host helper: build a valid TreeSpecDev from parent[0..num_nodes-1] (parent[0] = -1, parent[t] < t).
inline TreeSpecDev make_tree_spec_host(const std::int8_t* parent, std::int32_t num_nodes,
                                       bool active = true) {
    TreeSpecDev spec{};
    spec.active    = active ? 1 : 0;
    spec.num_nodes = num_nodes;
    for (int i = 0; i < kTreeMaxNodes; ++i) {
        spec.parent[i]        = -1;
        spec.depth[i]         = 0;
        spec.ancestor_mask[i] = 0;
        spec.first_child[i]   = -1;
        spec.next_sibling[i]  = -1;
        for (int k = 0; k < 4; ++k) spec.ple_taps[i][k] = -1;
    }
    std::int8_t last_child[kTreeMaxNodes];
    for (int i = 0; i < kTreeMaxNodes; ++i) last_child[i] = -1;
    for (int t = 0; t < num_nodes; ++t) {
        const std::int8_t p = (t == 0) ? static_cast<std::int8_t>(-1) : parent[t];
        spec.parent[t]      = p;
        if (p < 0) {
            spec.depth[t]         = 0;
            spec.ancestor_mask[t] = static_cast<std::uint16_t>(1u << t);
        } else {
            spec.depth[t] = static_cast<std::int8_t>(spec.depth[p] + 1);
            spec.ancestor_mask[t] =
                static_cast<std::uint16_t>(spec.ancestor_mask[p] | (1u << t));
            if (spec.first_child[p] < 0) {
                spec.first_child[p] = static_cast<std::int8_t>(t);
            } else {
                spec.next_sibling[last_child[p]] = static_cast<std::int8_t>(t);
            }
            last_child[p] = static_cast<std::int8_t>(t);
        }
        // Compute PLE dilated taps at hops 0, -3, -6, -9 along ancestor chain.
        // If walking k hops back from t crosses root at remaining step r (1..9), tap = -r
        // meaning conv_state[9 - r] (so 1 step before root is -1 -> conv_state[8], 9 steps is -9 -> conv_state[0]).
        std::int8_t hops[10];
        std::int8_t cur = static_cast<std::int8_t>(t);
        int before_root = 0;
        for (int h = 0; h <= 9; ++h) {
            if (cur >= 0) {
                hops[h] = cur;
                cur     = spec.parent[cur];
            } else {
                ++before_root;
                hops[h] = static_cast<std::int8_t>(-before_root);
            }
        }
        spec.ple_taps[t][0] = hops[9];
        spec.ple_taps[t][1] = hops[6];
        spec.ple_taps[t][2] = hops[3];
        spec.ple_taps[t][3] = hops[0];
    }
    return spec;
}

}  // namespace qwengine
