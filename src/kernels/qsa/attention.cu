// QSA sparse attention over the paged KV cache: selected 4-token blocks plus the tail (or the
// whole causal prefix when the indexer is dense), FP32 online softmax, gated BF16 output.
#include "kernels/qsa/qsa.h"

#include "core/device.h"
#include "kernels/common/math.cuh"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/qsa/fp8_e4m3_row_codec.cuh"
#include "kernels/qsa/hadamard_d256.cuh"
#include "kernels/qsa/nvfp4_group16_codec.cuh"
#include "kernels/qsa/paged_kv_address.cuh"
#include "kernels/qsa/qsa_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kWarps        = 4;
constexpr int kThreads      = kWarps * 32;
constexpr bool kHalfGroup   = qsa::kGroup <= 8;  // 8 query heads/KV head -> only upper 8 MMA rows exist
constexpr int kRows         = kHalfGroup ? 8 : 16;  // stored smem rows for Q, S, P
// 32-key chunks keep the CTA well within 2 CTAs/SM on sm_120's 100 KB smem.
constexpr int kChunkKeys    = 32;
constexpr int kD            = qsa::kHeadDim;
constexpr int kStride       = kD + 8;           // halves per smem row (528 B: conflict-free ldmatrix)
constexpr int kSStride      = kChunkKeys + 4;   // floats per score row
constexpr int kPStride      = kChunkKeys + 8;   // halves per P row
constexpr int kOStride      = kD + 4;           // floats per output row (finalization)
constexpr int kSplitTokenLimit = 16;  // decode/verify widths use split-K + merge
// At most 33 splits: every split of a full 2051-key list gets >= 2 chunks, which measured as fast
// as 1-chunk splits while halving the merge traffic.
constexpr int kMaxSplits    = 33;
constexpr float kScaleLog2  = 0.0625f * 1.4426950408889634f;  // 1/16 * log2(e)

struct SharedLayout {
    static constexpr int q     = 0;
    static constexpr int k     = q + kRows * kStride * 2;
    static constexpr int v     = k + kChunkKeys * kStride * 2;
    static constexpr int s     = v + kChunkKeys * kStride * 2;
    static constexpr int p     = s + kRows * kSStride * 4;
    static constexpr int p_lo  = p + kRows * kPStride * 2;
    static constexpr int pos   = p_lo + kRows * kPStride * 2;
    static constexpr int alpha = pos + kChunkKeys * 4;
    static constexpr int l      = alpha + kRows * 4;
    static constexpr int kscale = l + kRows * 4;
    static constexpr int vscale = kscale + kChunkKeys * 4;
    static constexpr int u_cur  = vscale + kChunkKeys * 4;
    static constexpr int bytes  = u_cur + 4;
};
static_assert(kRows * kOStride * 4 <= kChunkKeys * kStride * 2, "output staging reuses sK");

// K8V4 and K8V8 store Hadamard-rotated K/V and multiply in FP16; BF16 stores K/V as is.
template <QsaKvFormat Format>
inline constexpr bool kRotated = Format != QsaKvFormat::BF16;

template <QsaKvFormat Format>
struct Elem;
template <>
struct Elem<QsaKvFormat::BF16> {
    using type = __nv_bfloat16;
    __device__ static unsigned pack(float lo, float hi) { return pack_bf16x2(lo, hi); }
    __device__ static type from_float(float x) { return __float2bfloat16_rn(x); }
    __device__ static float to_float(type x) { return __bfloat162float(x); }
    __device__ static float2 unpack(unsigned bits) { return bf16x2_bits_to_float2(bits); }
    __device__ static void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
        mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
    }
    __device__ static void mma_half(float (&c)[2], const unsigned (&a)[2], unsigned b0, unsigned b1) {
        float z2 = 0.0f, z3 = 0.0f;
        mma_bf16(c[0], c[1], z2, z3, a[0], 0u, a[1], 0u, b0, b1);
    }
};
template <>
struct Elem<QsaKvFormat::K8V4> {
    using type = __half;
    __device__ static unsigned pack(float lo, float hi) { return pack_f16x2(lo, hi); }
    __device__ static type from_float(float x) { return __float2half_rn(x); }
    __device__ static float to_float(type x) { return __half2float(x); }
    __device__ static float2 unpack(unsigned bits) { return __half22float2(half2_from_bits(bits)); }
    __device__ static void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
        mma_f16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
    }
    __device__ static void mma_half(float (&c)[2], const unsigned (&a)[2], unsigned b0, unsigned b1) {
        float z2 = 0.0f, z3 = 0.0f;
        mma_f16(c[0], c[1], z2, z3, a[0], 0u, a[1], 0u, b0, b1);
    }
};
template <>
struct Elem<QsaKvFormat::K8V8> : Elem<QsaKvFormat::K8V4> {};

struct KvPlanes {
    const void* k;
    const void* v;
    const void* k_scale;
    const void* v_scale;
};

// Attended key list of one query: dense (all of 0..p) or the selected blocks then the tail.
// In tree mode, prefix_keys covers committed prefix [0..p0-1] (dense or selected blocks + committed
// tail [4*nb..p0-1]), and keys [prefix_keys..keys-1] map to intra-tree ancestor KV slots in s_anc[].
struct KeyList {
    int keys;
    int selected_keys;  // 4 * selected blocks (0 when dense)
    int tail_start;
    int prefix_keys;    // committed prefix key count (only used when tree_mode)
    bool dense;
    bool tree_mode;
    __device__ int position(const std::int32_t* __restrict__ sel, const int* s_anc, int i) const {
        if (tree_mode && i >= prefix_keys) return s_anc[i - prefix_keys];
        if (dense) return i;
        if (i < selected_keys) return sel[i >> 2] * qsa::kBlock + (i & 3);
        return tail_start + (i - selected_keys);
    }
};

__device__ __forceinline__ KeyList make_key_list(std::int32_t p, std::int32_t count) {
    const int nb = (p + 1) / qsa::kBlock;
    KeyList list;
    list.tree_mode   = false;
    list.prefix_keys = 0;
    list.dense       = nb <= qsa::kTopBlocks;
    if (list.dense) {
        list.keys          = p + 1;
        list.selected_keys = 0;
        list.tail_start    = 0;
    } else {
        list.selected_keys = count * qsa::kBlock;
        list.tail_start    = nb * qsa::kBlock;
        list.keys          = list.selected_keys + (p + 1 - list.tail_start);
    }
    return list;
}

__device__ __forceinline__ KeyList make_key_list_tree(std::int32_t p0, int token,
                                                      std::int32_t count,
                                                      const TreeSpecDev* tree, int* s_anc,
                                                      int thread) {
    const std::uint32_t mask = tree->ancestor_mask[token];
    const int base_p0        = p0 + tree->base_pos_offset;
    int n_anc = 0;
    if (thread == 0) {
        for (int j = 0; j < 32 && n_anc < kTreeMaxNodes; ++j) {
            if ((mask >> j) & 1u) s_anc[n_anc++] = base_p0 + j;
        }
    }
    n_anc = __popc(static_cast<unsigned>(mask));
    const int nb = base_p0 / qsa::kBlock;
    KeyList list;
    list.tree_mode = true;
    list.dense     = nb <= qsa::kTopBlocks;
    if (list.dense) {
        list.selected_keys = 0;
        list.tail_start    = 0;
        list.prefix_keys   = base_p0;
        list.keys          = base_p0 + n_anc;
    } else {
        list.selected_keys = count * qsa::kBlock;
        list.tail_start    = nb * qsa::kBlock;
        const int tail_len = base_p0 - list.tail_start;
        list.prefix_keys   = list.selected_keys + tail_len;
        list.keys          = list.prefix_keys + n_anc;
    }
    return list;
}

// Gathers one chunk of K and V (kChunkKeys keys, positions in pos[], -1 = padding) into shared
// memory. BF16: copied. K8V4/K8V8: K as its E4M3 codes in FP16 (exact) with the per-key FP16 row
// scale in kscale[] (applied to the FP32 scores). K8V4 V: E2M1 code * E4M3 group scale in FP16
// (exact). K8V8 V: E4M3 codes in FP16 (exact) with the per-key scale in vscale[] (folded into
// the probabilities). Ends with the data visible to the CTA.
template <QsaKvFormat Format, int TP, int Threads = kThreads>
__device__ __forceinline__ void load_chunk(const KvPlanes& cache, int kv_head, const int* pos,
                                           const std::int32_t* pt_row,
                                           typename Elem<Format>::type* sk,
                                           typename Elem<Format>::type* sv, float* kscale,
                                           float* vscale, int thread) {
    using Geometry = qsa::KvGeometry<TP>;
    if constexpr (Format == QsaKvFormat::BF16) {
        const auto* k = static_cast<const __nv_bfloat16*>(cache.k);
        const auto* v = static_cast<const __nv_bfloat16*>(cache.v);
        constexpr int kParts = kD / 8;  // 16-byte parts per row
        static_assert((kChunkKeys * kParts) % Threads == 0);
#pragma unroll
        for (int j = 0; j < kChunkKeys * kParts / Threads; ++j) {
            const int idx  = thread + j * Threads;
            const int key  = idx / kParts;
            const int part = idx % kParts;
            const int p    = pos[key];
            const std::int64_t off =
                p >= 0 ? paged_kv_element_offset<kD, Geometry::KVHeads>(
                             paged_kv_resolve_row(pt_row, p >> kPagedKVPageShift), kv_head,
                             p & kPagedKVPageMask, part * 8)
                       : 0;
            cp_async_zfill<16, Cache::cg>(sk + key * kStride + part * 8, k + off, p >= 0 ? 16 : 0);
            cp_async_zfill<16, Cache::cg>(sv + key * kStride + part * 8, v + off, p >= 0 ? 16 : 0);
        }
        cp_commit();
        cp_wait<0>();
    } else if constexpr (Format == QsaKvFormat::K8V8) {
        constexpr int kParts = kD / 16;  // 16 codes per part
        static_assert((kChunkKeys * kParts) % Threads == 0);
        constexpr int kLoads = kChunkKeys * kParts / Threads;
        const std::uint8_t* planes_codes[2] = {static_cast<const std::uint8_t*>(cache.k),
                                        static_cast<const std::uint8_t*>(cache.v)};
        const __half* planes_scales[2] = {static_cast<const __half*>(cache.k_scale),
                                        static_cast<const __half*>(cache.v_scale)};
        int4 codes[2][kLoads];
        if (thread < kChunkKeys) {
            const int p = pos[thread];
            if (p >= 0) {
                const int page       = paged_kv_resolve_row(pt_row, p >> kPagedKVPageShift);
                const int off        = p & kPagedKVPageMask;
                const std::int64_t si = kv_cache_fp8_scale_index<Geometry>(page, kv_head, off);
                kscale[thread]       = __half2float(planes_scales[0][si]);
                vscale[thread]       = __half2float(planes_scales[1][si]);
            } else {
                kscale[thread] = 0.0f;
                vscale[thread] = 0.0f;
            }
        }
#pragma unroll
        for (int operand = 0; operand < 2; ++operand) {
#pragma unroll
            for (int j = 0; j < kLoads; ++j) {
                const int idx  = thread + j * Threads;
                const int key  = idx / kParts;
                const int part = idx % kParts;
                const int p    = pos[key];
                if (p >= 0) {
                    const int page = paged_kv_resolve_row(pt_row, p >> kPagedKVPageShift);
                    const int off  = p & kPagedKVPageMask;
                    codes[operand][j]  = load_vec<int4>(planes_codes[operand] +
                                                        kv_cache_fp8_code_index<Geometry>(page, kv_head, part * 16, off));
                } else {
                    codes[operand][j]  = make_int4(0, 0, 0, 0);
                }
            }
        }
#pragma unroll
        for (int operand = 0; operand < 2; ++operand) {
#pragma unroll
            for (int j = 0; j < kLoads; ++j) {
                const int idx  = thread + j * Threads;
                const int key  = idx / kParts;
                const int part = idx % kParts;
                const auto* c2 = reinterpret_cast<const std::uint16_t*>(&codes[operand][j]);
                unsigned h[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const __half2 value = kv_cache_fp8_code2_to_half2(c2[i]);
                    h[i]                = load_vec<unsigned>(&value);
                }
                __half* dst = (operand == 0 ? sk : sv) + key * kStride + part * 16;
                store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
                store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
            }
        }
    } else {
        const auto* k_codes  = static_cast<const std::uint8_t*>(cache.k);
        const auto* k_scales = static_cast<const __half*>(cache.k_scale);
        const auto* v_codes  = static_cast<const std::uint8_t*>(cache.v);
        const auto* v_scales = static_cast<const std::uint8_t*>(cache.v_scale);
        constexpr int kKParts = kD / 16;  // 16 codes per part
        constexpr int kVParts = kD / 32;  // 32 codes (two groups) per part
        static_assert((kChunkKeys * kKParts) % Threads == 0);
        static_assert((kChunkKeys * kVParts) % Threads == 0);
        constexpr int kKLoads = kChunkKeys * kKParts / Threads;
        constexpr int kVLoads = kChunkKeys * kVParts / Threads;
        int4 kc[kKLoads];
        int4 vc[kVLoads];
        std::uint16_t vs[kVLoads];
        if (thread < kChunkKeys) {
            const int p = pos[thread];
            if (p >= 0) {
                const int page = paged_kv_resolve_row(pt_row, p >> kPagedKVPageShift);
                const int off  = p & kPagedKVPageMask;
                kscale[thread] = __half2float(k_scales[kv_cache_fp8_scale_index<Geometry>(page, kv_head, off)]);
            } else {
                kscale[thread] = 0.0f;
            }
        }
#pragma unroll
        for (int j = 0; j < kKLoads; ++j) {
            const int idx  = thread + j * Threads;
            const int key  = idx / kKParts;
            const int part = idx % kKParts;
            const int p    = pos[key];
            if (p >= 0) {
                const int page = paged_kv_resolve_row(pt_row, p >> kPagedKVPageShift);
                const int off  = p & kPagedKVPageMask;
                kc[j] = load_vec<int4>(k_codes + kv_cache_fp8_code_index<Geometry>(page, kv_head,
                                                                                   part * 16, off));
            } else {
                kc[j] = make_int4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int j = 0; j < kVLoads; ++j) {
            const int idx  = thread + j * Threads;
            const int key  = idx / kVParts;
            const int part = idx % kVParts;
            const int p    = pos[key];
            if (p >= 0) {
                const int page = paged_kv_resolve_row(pt_row, p >> kPagedKVPageShift);
                const int off  = p & kPagedKVPageMask;
                vc[j] = load_vec<int4>(v_codes + kv_cache_nvfp4_code_index<Geometry>(
                                                     page, kv_head, part * 32, off));
                vs[j] = load_vec<std::uint16_t>(v_scales + kv_cache_nvfp4_scale_index<Geometry>(
                                                               page, kv_head, part * 2, off));
            } else {
                vc[j] = make_int4(0, 0, 0, 0);
                vs[j] = 0;
            }
        }
#pragma unroll
        for (int j = 0; j < kKLoads; ++j) {
            const int idx  = thread + j * Threads;
            const int key  = idx / kKParts;
            const int part = idx % kKParts;
            const auto* codes = reinterpret_cast<const std::uint16_t*>(&kc[j]);
            unsigned h[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half2 value = kv_cache_fp8_code2_to_half2(codes[i]);
                h[i]                = load_vec<unsigned>(&value);
            }
            __half* dst = sk + key * kStride + part * 16;
            store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
            store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
        }
#pragma unroll
        for (int j = 0; j < kVLoads; ++j) {
            const int idx  = thread + j * Threads;
            const int key  = idx / kVParts;
            const int part = idx % kVParts;
            const auto* bytes = reinterpret_cast<const std::uint8_t*>(&vc[j]);
            const auto lo = kv_cache_nvfp4_dequant_f16x16(bytes, static_cast<std::uint8_t>(vs[j] & 0xff));
            const auto hi = kv_cache_nvfp4_dequant_f16x16(bytes + 8, static_cast<std::uint8_t>(vs[j] >> 8));
            __half* dst = sv + key * kStride + part * 32;
            store_vec(dst, lo.lo);
            store_vec(dst + 8, lo.hi);
            store_vec(dst + 16, hi.lo);
            store_vec(dst + 24, hi.hi);
        }
    }
    __syncthreads();
}

// Final output of one query-head row held as values[r] = dim lane + 32 r (already normalized,
// in the cache basis): inverse Hadamard for K8V4/K8V8, gate, BF16 store.
template <QsaKvFormat Format, int TP>
__device__ __forceinline__ void store_output_row(float (&values)[8], int token, int head,
                                                 const __nv_bfloat16* __restrict__ qkv,
                                                 __nv_bfloat16* __restrict__ out, int lane) {
    using G = qsa::KvGeometry<TP>;
    if constexpr (kRotated<Format>) normalized_hadamard_d256_inplace(values, lane);
    const __nv_bfloat16* gate =
        qkv + static_cast<std::int64_t>(token) * G::QkvLd + head * 2 * kD + kD;
    __nv_bfloat16* dst = out + static_cast<std::int64_t>(token) * G::OutLd + head * kD;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        dst[d]      = __float2bfloat16_rn(values[r] * sigmoid(__bfloat162float(gate[d])));
    }
}

template <QsaKvFormat Format, bool Split, int TP>
__global__ __launch_bounds__(kThreads, 2) void qsa_attention_kernel(
    KvPlanes cache, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qkv,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, std::int32_t splits, float* __restrict__ part_o,
    float* __restrict__ part_ml, __nv_bfloat16* __restrict__ out, PageTableView pt,
    const TreeSpecDev* __restrict__ tree) {
    using G = qsa::KvGeometry<TP>;
    using E = Elem<Format>;
    using T = typename E::type;
    extern __shared__ __align__(16) std::uint8_t smem[];
    __shared__ int s_anc[kTreeMaxNodes];
    T* sq        = reinterpret_cast<T*>(smem + SharedLayout::q);
    T* sk        = reinterpret_cast<T*>(smem + SharedLayout::k);
    T* sv        = reinterpret_cast<T*>(smem + SharedLayout::v);
    float* ss    = reinterpret_cast<float*>(smem + SharedLayout::s);
    T* sp        = reinterpret_cast<T*>(smem + SharedLayout::p);
    T* sp_lo     = reinterpret_cast<T*>(smem + SharedLayout::p_lo);
    int* spos    = reinterpret_cast<int*>(smem + SharedLayout::pos);
    float* salpha = reinterpret_cast<float*>(smem + SharedLayout::alpha);
    float* sl    = reinterpret_cast<float*>(smem + SharedLayout::l);
    float* skscale = reinterpret_cast<float*>(smem + SharedLayout::kscale);
    float* svscale = reinterpret_cast<float*>(smem + SharedLayout::vscale);
    float* su_cur  = reinterpret_cast<float*>(smem + SharedLayout::u_cur);

    // Programmatic dependent (pdl.cuh): everything it reads comes from earlier kernels.
    pdl_trigger();
    pdl_wait();
    q        = pdl_coherent(q);
    qkv      = pdl_coherent(qkv);
    selected = pdl_coherent(selected);
    counts   = pdl_coherent(counts);
    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread >> 5;
    const int lane    = thread & 31;
    const int split   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int token   = static_cast<int>(blockIdx.z);
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const std::int32_t* pt_row = paged_kv_slot_row(pt, token);
    const KeyList list = (tree != nullptr && tree->active)
                             ? make_key_list_tree(positions[0], token, counts[token], tree, s_anc,
                                                  thread)
                             : make_key_list(positions[token], counts[token]);
    const std::int32_t* sel = selected + static_cast<std::int64_t>(token) * qsa::kTopBlocks;
    const int chunks        = (list.keys + kChunkKeys - 1) / kChunkKeys;
    const int per_split     = (chunks + splits - 1) / splits;
    const int chunk_begin   = split * per_split;
    const int chunk_end     = min(chunks, chunk_begin + per_split);
    const std::int64_t unit = (static_cast<std::int64_t>(token) * G::KVHeads + kv_head) * splits + split;

    if constexpr (Split) {
        if (chunk_begin >= chunk_end) {  // no keys: publish empty ml; merge skips part_o
            if (thread < qsa::kGroup) {
                part_ml[(unit * qsa::kGroup + thread) * 2]     = -INFINITY;
                part_ml[(unit * qsa::kGroup + thread) * 2 + 1] = 0.0f;
            }
            return;
        }
    }

    // Query tile: rows 0..7 = query heads 8*kv_head + row. K8V4/K8V8: the query is
    // Hadamard-rotated and kept as FP16 hi + lo (staged in sK) so the scores lose nothing to the
    // FP16 rounding of the rotated query.
    T* sq_lo = sk;
    for (int row = warp; row < kRows; row += kWarps) {
        float values[8];
        if (row < qsa::kGroup) {
            const __nv_bfloat16* src =
                q + (static_cast<std::int64_t>(token) * G::Heads + kv_head * qsa::kGroup + row) * kD;
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(src[lane + 32 * r]);
            if constexpr (kRotated<Format>) normalized_hadamard_d256_inplace(values, lane);
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = 0.0f;
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const T hi = E::from_float(values[r]);
            sq[row * kStride + lane + 32 * r] = hi;
            if constexpr (kRotated<Format>) {
                sq_lo[row * kStride + lane + 32 * r] = E::from_float(values[r] - E::to_float(hi));
            }
        }
    }
    __syncthreads();
    constexpr int kQRegs = kHalfGroup ? 2 : 4;
    unsigned qa[kD / 16][kQRegs];
    unsigned ql[kRotated<Format> ? kD / 16 : 1][kQRegs];
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
        if constexpr (kHalfGroup) {
            const int offset = (lane & 7) * kStride + ks * 16 + ((lane >> 3) & 1) * 8;
            ldmatrix_x2(qa[ks][0], qa[ks][1], smem_addr(sq + offset));
            if constexpr (kRotated<Format>) {
                ldmatrix_x2(ql[ks][0], ql[ks][1], smem_addr(sq_lo + offset));
            }
        } else {
            const int offset = (lane & 15) * kStride + ks * 16 + (lane >> 4) * 8;
            ldmatrix_x4(qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], smem_addr(sq + offset));
            if constexpr (kRotated<Format>) {
                ldmatrix_x4(ql[ks][0], ql[ks][1], ql[ks][2], ql[ks][3], smem_addr(sq_lo + offset));
            }
        }
    }

    float o[8][kHalfGroup ? 2 : 4] = {};
    // Softmax row state, owned by the 8 threads of row thread >> 3.
    const int srow = thread >> 3;
    const int ssub = thread & 7;
    float m_run    = -INFINITY;
    float l_run    = 0.0f;
    // K8V8: O is accumulated in units of u_run (V = code * per-key scale; P carries scale / u).
    float u_run    = 1.0f;

    for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
        const int key_base = chunk * kChunkKeys;
        const int valid    = min(kChunkKeys, list.keys - key_base);
        __syncthreads();  // previous chunk's PV reads of sv/sp are done
        if (thread < kChunkKeys) spos[thread] = thread < valid ? list.position(sel, s_anc, key_base + thread) : -1;
        __syncthreads();
        load_chunk<Format, TP>(cache, kv_head, spos, pt_row, sk, sv, skscale, svscale, thread);

        // S = Q K^T for this warp's 8 keys (one n-tile; one x4 ldmatrix covers two k-steps).
        {
            float acc[kHalfGroup ? 2 : 4] = {};
#pragma unroll
            for (int ks = 0; ks < kD / 16; ks += 2) {
                const int key = warp * 8 + (lane & 7);
                const int col = ks * 16 + (lane >> 3) * 8;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + key * kStride + col));
                if constexpr (kHalfGroup) {
                    E::mma_half(acc, qa[ks], b0, b1);
                    E::mma_half(acc, qa[ks + 1], b2, b3);
                    if constexpr (kRotated<Format>) {
                        E::mma_half(acc, ql[ks], b0, b1);
                        E::mma_half(acc, ql[ks + 1], b2, b3);
                    }
                } else {
                    E::mma(acc, qa[ks], b0, b1);
                    E::mma(acc, qa[ks + 1], b2, b3);
                    if constexpr (kRotated<Format>) {
                        E::mma(acc, ql[ks], b0, b1);
                        E::mma(acc, ql[ks + 1], b2, b3);
                    }
                }
            }
            const int key = warp * 8 + 2 * c;
            float scale0 = kScaleLog2, scale1 = kScaleLog2;
            if constexpr (kRotated<Format>) {
                scale0 *= skscale[key];
                scale1 *= skscale[key + 1];
            }
            const float s0 = key < valid ? acc[0] * scale0 : -INFINITY;
            const float s1 = key + 1 < valid ? acc[1] * scale1 : -INFINITY;
            store_vec(ss + g * kSStride + key, make_float2(s0, s1));
            if constexpr (!kHalfGroup) {
                const float s2 = key < valid ? acc[2] * scale0 : -INFINITY;
                const float s3 = key + 1 < valid ? acc[3] * scale1 : -INFINITY;
                store_vec(ss + (g + 8) * kSStride + key, make_float2(s2, s3));
            }
        }
        __syncthreads();

        // Online softmax over the chunk: 8 threads per row, 4 keys each. Warps with srow >= kGroup
        // are padded zero rows and skip all softmax/exp2f/pack work uniformly (no warp divergence).
        if (srow < qsa::kGroup) {
            const float4 a = load_vec<float4>(ss + srow * kSStride + ssub * 4);
            const float s4[4] = {a.x, a.y, a.z, a.w};
            float m_local = fmaxf(fmaxf(s4[0], s4[1]), fmaxf(s4[2], s4[3]));
            m_local = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 1));
            m_local = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 2));
            m_local = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 4));
            const float m_new = fmaxf(m_run, m_local);  // finite: every chunk has a valid key
            const float alpha = exp2f(m_run - m_new);
            float p[4];
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i] = exp2f(s4[i] - m_new);
                sum += p[i];
            }
            sum += __shfl_xor_sync(kFullWarpMask, sum, 1);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 2);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 4);
            l_run = l_run * alpha + sum;
            m_run = m_new;
            // P = hi + lo carries the probabilities to ~2^-17 (bf16) / ~2^-22 (fp16) through the MMA.
            float alpha_out = alpha;
            if constexpr (Format == QsaKvFormat::K8V8) {
                // Fold each key's V scale into its probability, relative to the chunk's largest
                // scale u, so the FP16 halves stay in [0, 1]; rescale O from the old unit to u.
                float u = warp_max(svscale[lane]);
                if (u == 0.0f) u = u_run;  // all-zero V rows: every scaled probability is 0
#pragma unroll
                for (int i = 0; i < 4; ++i) p[i] *= svscale[ssub * 4 + i] / u;
                alpha_out = alpha * (u_run / u);
                u_run     = u;
            }
            const unsigned hi[2] = {E::pack(p[0], p[1]), E::pack(p[2], p[3])};
            const float2 h0      = E::unpack(hi[0]);
            const float2 h1      = E::unpack(hi[1]);
            store_vec(sp + srow * kPStride + ssub * 4, make_uint2(hi[0], hi[1]));
            store_vec(sp_lo + srow * kPStride + ssub * 4,
                      make_uint2(E::pack(p[0] - h0.x, p[1] - h0.y), E::pack(p[2] - h1.x, p[3] - h1.y)));
            if (ssub == 0) salpha[srow] = alpha_out;
            if (thread == 0) *su_cur = u_run;
        }
        __syncthreads();

        // O = alpha * O + P V for this warp's 64 dims.
        {
            const float alpha0 = salpha[g];
            const float alpha1 = !kHalfGroup ? salpha[g + 8] : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= alpha0;
                o[nt][1] *= alpha0;
                if constexpr (!kHalfGroup) {
                    o[nt][2] *= alpha1;
                    o[nt][3] *= alpha1;
                }
            }
#pragma unroll
            for (int kk = 0; kk < kChunkKeys / 16; ++kk) {
                unsigned pa[kQRegs], pl[kQRegs];
                if constexpr (kHalfGroup) {
                    const int offset = (lane & 7) * kPStride + kk * 16 + ((lane >> 3) & 1) * 8;
                    ldmatrix_x2(pa[0], pa[1], smem_addr(sp + offset));
                    ldmatrix_x2(pl[0], pl[1], smem_addr(sp_lo + offset));
                } else {
                    const int offset = (lane & 15) * kPStride + kk * 16 + (lane >> 4) * 8;
                    ldmatrix_x4(pa[0], pa[1], pa[2], pa[3], smem_addr(sp + offset));
                    ldmatrix_x4(pl[0], pl[1], pl[2], pl[3], smem_addr(sp_lo + offset));
                }
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    const int key = kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
                    const int dim = warp * 64 + np * 16 + ((lane >> 4) << 3);
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(sv + key * kStride + dim));
                    if constexpr (kHalfGroup) {
                        E::mma_half(o[2 * np], pa, b0, b1);
                        E::mma_half(o[2 * np + 1], pa, b2, b3);
                        E::mma_half(o[2 * np], pl, b0, b1);
                        E::mma_half(o[2 * np + 1], pl, b2, b3);
                    } else {
                        E::mma(o[2 * np], pa, b0, b1);
                        E::mma(o[2 * np + 1], pa, b2, b3);
                        E::mma(o[2 * np], pl, b0, b1);
                        E::mma(o[2 * np + 1], pl, b2, b3);
                    }
                }
            }
        }
    }

    if constexpr (Split) {
        if (ssub == 0 && srow < qsa::kGroup) {
            part_ml[(unit * qsa::kGroup + srow) * 2]     = m_run;
            part_ml[(unit * qsa::kGroup + srow) * 2 + 1] = l_run;
        }
        float* dst = part_o + unit * qsa::kGroup * kD;
        if constexpr (Format == QsaKvFormat::K8V8) {
            const float u_final = *su_cur;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= u_final;
                o[nt][1] *= u_final;
                if constexpr (!kHalfGroup) {
                    o[nt][2] *= u_final;
                    o[nt][3] *= u_final;
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int dim = warp * 64 + nt * 8 + 2 * c;
            if (g < qsa::kGroup) store_vec(dst + g * kD + dim, make_float2(o[nt][0], o[nt][1]));
            if constexpr (!kHalfGroup) {
                if (g + 8 < qsa::kGroup) store_vec(dst + (g + 8) * kD + dim, make_float2(o[nt][2], o[nt][3]));
            }
        }
    } else {
        if (ssub == 0 && srow < qsa::kGroup) sl[srow] = l_run;
        __syncthreads();  // all PV reads of sk/sv done; sl visible
        float* so = reinterpret_cast<float*>(sk);
        float inv0 = 1.0f / sl[g];
        float inv1 = !kHalfGroup ? (1.0f / sl[g + 8]) : 0.0f;
        if constexpr (Format == QsaKvFormat::K8V8) {
            const float u_final = *su_cur;
            inv0 = u_final / sl[g];
            if constexpr (!kHalfGroup) inv1 = u_final / sl[g + 8];
        }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int dim = warp * 64 + nt * 8 + 2 * c;
            store_vec(so + g * kOStride + dim, make_float2(o[nt][0] * inv0, o[nt][1] * inv0));
            if constexpr (!kHalfGroup) {
                store_vec(so + (g + 8) * kOStride + dim, make_float2(o[nt][2] * inv1, o[nt][3] * inv1));
            }
        }
        __syncthreads();
        for (int row = warp; row < qsa::kGroup; row += kWarps) {
            float values[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = so[row * kOStride + lane + 32 * r];
            store_output_row<Format, TP>(values, token, kv_head * qsa::kGroup + row, qkv, out, lane);
        }
    }
}

// Split-K merge: one CTA per (token, query head); thread d owns output dim d.
constexpr int kMergeThreads = kD;
template <QsaKvFormat Format, int TP>
__global__ __launch_bounds__(kMergeThreads) void qsa_attention_merge_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, std::int32_t splits,
    const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out) {
    using G = qsa::KvGeometry<TP>;
    static_assert(kMaxSplits <= 64, "warp 0 reads two split states per lane");
    __shared__ float weight[kMaxSplits];
    __shared__ float row_values[kD];
    __shared__ float sig_gate[kD];
    __shared__ float inv_total;
    __shared__ int active_end;
    pdl_trigger();
    pdl_wait();
    part_o  = pdl_coherent(part_o);
    part_ml = pdl_coherent(part_ml);
    qkv     = pdl_coherent(qkv);
    const int thread  = static_cast<int>(threadIdx.x);
    const int lane    = thread & 31;
    const int token   = static_cast<int>(blockIdx.x) / G::Heads;
    const int head    = static_cast<int>(blockIdx.x) % G::Heads;
    const int kv_head = head / qsa::kGroup;
    const int row     = head % qsa::kGroup;
    const std::int64_t base = (static_cast<std::int64_t>(token) * G::KVHeads + kv_head) * splits;
    const float* src = part_o + (base * qsa::kGroup + row) * kD + thread;
    const __nv_bfloat16* gate =
        qkv + static_cast<std::int64_t>(token) * G::QkvLd + head * 2 * kD + kD;
    sig_gate[thread] = sigmoid(__bfloat162float(gate[thread]));
    if (thread < 32) {
        float2 ml[2];
        int last_active = -1;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int s = lane + 32 * k;
            ml[k] = s < splits ? load_vec<float2>(part_ml + ((base + s) * qsa::kGroup + row) * 2)
                               : make_float2(-INFINITY, 0.0f);
            if (ml[k].y > 0.0f) last_active = s;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            last_active = max(last_active, __shfl_xor_sync(kFullWarpMask, last_active, o));
        }
        float m_max = -INFINITY;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (ml[k].y > 0.0f) m_max = fmaxf(m_max, ml[k].x);
        }
        m_max       = warp_max(m_max);
        float total = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int s   = lane + 32 * k;
            const float w = ml[k].y > 0.0f ? exp2f(ml[k].x - m_max) : 0.0f;
            if (s < kMaxSplits) weight[s] = w;
            total += w * ml[k].y;
        }
        total = warp_sum(total);
        if (lane == 0) {
            inv_total  = 1.0f / total;
            active_end = last_active + 1;
        }
    }
    __syncthreads();
    const int n_active = active_end;
    constexpr std::int64_t kSplitStride = static_cast<std::int64_t>(qsa::kGroup) * kD;
    float acc = 0.0f;
    int s     = 0;
    for (; s + 4 <= n_active; s += 4) {
        const float p0 = src[s * kSplitStride];
        const float p1 = src[(s + 1) * kSplitStride];
        const float p2 = src[(s + 2) * kSplitStride];
        const float p3 = src[(s + 3) * kSplitStride];
        acc += weight[s] * p0;
        acc += weight[s + 1] * p1;
        acc += weight[s + 2] * p2;
        acc += weight[s + 3] * p3;
    }
    for (; s < n_active; ++s) {
        acc += weight[s] * src[s * kSplitStride];
    }
    row_values[thread] = acc * inv_total;
    __syncthreads();
    if (thread < 32) {
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = row_values[lane + 32 * r];
        if constexpr (kRotated<Format>) normalized_hadamard_d256_inplace(values, lane);
        __nv_bfloat16* dst = out + static_cast<std::int64_t>(token) * G::OutLd + head * kD;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            dst[d]      = __float2bfloat16_rn(values[r] * sig_gate[d]);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Multi-query (BQ=16) FlashAttention-2 prefill kernel (dense + windowed union-bitmask sparse).
// Processes 4 query heads per CTA (2 CTAs per KV head) with 8 warps (2 warps/head) so sQ + sK
// + sV + sP + 16 KB union per-query bitmask (~92 KB total) fits inside sm_86/sm_120's 100 KB
// dynamic shared memory limit. Supports arbitrary context lengths via 32K-token windows.
// ---------------------------------------------------------------------------------------------
constexpr int kPQ           = 16;
constexpr int kPHeads       = 4;
constexpr int kPHeadGroups  = qsa::kGroup / kPHeads;  // 2
constexpr int kPWarps       = 8;
constexpr int kPThreads     = kPWarps * 32;           // 256
constexpr int kWindowBlocks = 8192;                   // 32,768 tokens per sparse union window
constexpr int kBlkBufCap    = kPThreads + 8;          // 264 (<=7 leftover + <=256 newly scanned)
static_assert(qsa::kGroup % kPHeads == 0);
static_assert(kWindowBlocks % 2 == 0);

struct PrefillSmemLayout {
    static constexpr int q           = 0;
    static constexpr int k           = q + kPHeads * kPQ * kStride * 2;          // 33,792
    static constexpr int v           = k + kChunkKeys * kStride * 2;             // 50,688
    static constexpr int p           = v + kChunkKeys * kStride * 2;             // 67,584
    static constexpr int m_half      = p + kPHeads * kPQ * kPStride * 2;         // 72,704
    static constexpr int l_half      = m_half + kPHeads * 2 * kPQ * 4;           // 73,216
    static constexpr int pos         = l_half + kPHeads * 2 * kPQ * 4;           // 73,728
    static constexpr int qpos        = pos + kChunkKeys * 4;                     // 73,856
    static constexpr int kscale      = qpos + kPQ * 4;                           // 73,920
    static constexpr int vscale      = kscale + kChunkKeys * 4;                  // 74,048
    static constexpr int chunk_qmask = vscale + kChunkKeys * 4;                  // 74,176
    static constexpr int qmask       = chunk_qmask + 16;                         // 74,192
    static constexpr int blk_buf     = qmask + kWindowBlocks * 2;                // 90,576
    static constexpr int blk_qmask   = blk_buf + kBlkBufCap * 4;                 // 91,632
    static constexpr int warp_cnt    = blk_qmask + kBlkBufCap * 2;               // 92,160
    static constexpr int warp_off    = warp_cnt + kPWarps * 4;                   // 92,192
    static constexpr int found       = warp_off + kPWarps * 4;                   // 92,224
    static constexpr int bytes       = found + 16;                               // 92,240
};
static_assert(kPHeads * kPQ * kOStride * 4 <= PrefillSmemLayout::p,
              "prefill epilogue output staging aliases sQ+sK+sV");
static_assert(PrefillSmemLayout::bytes <= 98304, "prefill smem must fit 100 KB sm_86/sm_120 limit");
static_assert(PrefillSmemLayout::q % 16 == 0 && PrefillSmemLayout::k % 16 == 0 &&
              PrefillSmemLayout::v % 16 == 0 && PrefillSmemLayout::p % 16 == 0);

template <QsaKvFormat Format, bool Sparse>
__device__ __forceinline__ void prefill_step_chunk(
    const typename Elem<Format>::type* __restrict__ sq,
    const typename Elem<Format>::type* __restrict__ sk,
    const typename Elem<Format>::type* __restrict__ sv,
    typename Elem<Format>::type* __restrict__ sp, float* __restrict__ s_m_half,
    float* __restrict__ s_l_half, const int* __restrict__ s_pos, const int* __restrict__ s_qpos,
    const float* __restrict__ skscale, const float* __restrict__ svscale,
    const std::uint16_t* __restrict__ s_chunk_qmask, float (&o_acc)[16][4], float& m_run0,
    float& m_run1, float& l_run0, float& l_run1, float& u_run, int warp, int lane) {
    using E = Elem<Format>;
    using T = typename E::type;
    const int qh = warp >> 1;
    const int wp = warp & 1;
    const int g  = lane >> 2;
    const int c  = lane & 3;

    // 1. S = Q[qh] @ K^T for this warp's 16 keys (two m16n8 tiles).
    float s_acc[2][4] = {};
    const T* sq_head  = sq + qh * (kPQ * kStride);
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
        unsigned qa[4];
        const int q_row = lane & 15;
        const int q_col = ks * 16 + (lane >> 4) * 8;
        ldmatrix_x4(qa[0], qa[1], qa[2], qa[3], smem_addr(sq_head + q_row * kStride + q_col));

        unsigned b0, b1, b2, b3;
        const int k_row = wp * 16 + (lane >> 4) * 8 + (lane & 7);
        const int k_col = ks * 16 + ((lane >> 3) & 1) * 8;
        ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + k_row * kStride + k_col));

        E::mma(s_acc[0], qa, b0, b1);
        E::mma(s_acc[1], qa, b2, b3);
    }

    // 2. Causal (+ sparse per-query block mask) + scale, then half-row max across 4 lanes.
    const int pq0 = s_qpos[g];
    const int pq1 = s_qpos[g + 8];
    float s0[4], s1[4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col0 = wp * 16 + nt * 8 + 2 * c;
        const int col1 = col0 + 1;
        const int pk0  = s_pos[col0];
        const int pk1  = s_pos[col1];
        float sc0      = kScaleLog2;
        float sc1      = kScaleLog2;
        if constexpr (kRotated<Format>) {
            sc0 *= skscale[col0];
            sc1 *= skscale[col1];
        }
        bool m0 = true;
        bool m1 = true;
        if constexpr (Sparse) {
            const unsigned qm = static_cast<unsigned>(s_chunk_qmask[col0 >> 2]);
            m0                = ((qm >> g) & 1u) != 0u;
            m1                = ((qm >> (g + 8)) & 1u) != 0u;
        }
        const bool v00 = (pk0 >= 0) && (pk0 <= pq0) && m0;
        const bool v01 = (pk1 >= 0) && (pk1 <= pq0) && m0;
        const bool v10 = (pk0 >= 0) && (pk0 <= pq1) && m1;
        const bool v11 = (pk1 >= 0) && (pk1 <= pq1) && m1;
        s0[2 * nt + 0] = v00 ? (s_acc[nt][0] * sc0) : -INFINITY;
        s0[2 * nt + 1] = v01 ? (s_acc[nt][1] * sc1) : -INFINITY;
        s1[2 * nt + 0] = v10 ? (s_acc[nt][2] * sc0) : -INFINITY;
        s1[2 * nt + 1] = v11 ? (s_acc[nt][3] * sc1) : -INFINITY;
    }

    float mh0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3]));
    float mh1 = fmaxf(fmaxf(s1[0], s1[1]), fmaxf(s1[2], s1[3]));
    mh0       = fmaxf(mh0, __shfl_xor_sync(kFullWarpMask, mh0, 1));
    mh0       = fmaxf(mh0, __shfl_xor_sync(kFullWarpMask, mh0, 2));
    mh1       = fmaxf(mh1, __shfl_xor_sync(kFullWarpMask, mh1, 1));
    mh1       = fmaxf(mh1, __shfl_xor_sync(kFullWarpMask, mh1, 2));
    if (c == 0) {
        s_m_half[(qh * 2 + wp) * kPQ + g]     = mh0;
        s_m_half[(qh * 2 + wp) * kPQ + g + 8] = mh1;
    }
    __syncthreads();

    // 3. Full-row online softmax update, optional K8V8 V-scale folding, and P pack to smem.
    const float mc0 =
        fmaxf(s_m_half[(qh * 2 + 0) * kPQ + g], s_m_half[(qh * 2 + 1) * kPQ + g]);
    const float mc1 =
        fmaxf(s_m_half[(qh * 2 + 0) * kPQ + g + 8], s_m_half[(qh * 2 + 1) * kPQ + g + 8]);
    const bool has0    = (mc0 > -INFINITY);
    const bool has1    = (mc1 > -INFINITY);
    const float m_new0 = has0 ? fmaxf(m_run0, mc0) : m_run0;
    const float m_new1 = has1 ? fmaxf(m_run1, mc1) : m_run1;
    const float alpha0 = has0 ? ((m_run0 > -INFINITY) ? exp2f(m_run0 - m_new0) : 0.0f) : 1.0f;
    const float alpha1 = has1 ? ((m_run1 > -INFINITY) ? exp2f(m_run1 - m_new1) : 0.0f) : 1.0f;

    float p0[4], p1[4];
    float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p0[i] = has0 ? exp2f(s0[i] - m_new0) : 0.0f;
        p1[i] = has1 ? exp2f(s1[i] - m_new1) : 0.0f;
        sum0 += p0[i];
        sum1 += p1[i];
    }
    sum0 += __shfl_xor_sync(kFullWarpMask, sum0, 1);
    sum0 += __shfl_xor_sync(kFullWarpMask, sum0, 2);
    sum1 += __shfl_xor_sync(kFullWarpMask, sum1, 1);
    sum1 += __shfl_xor_sync(kFullWarpMask, sum1, 2);
    if (c == 0) {
        s_l_half[(qh * 2 + wp) * kPQ + g]     = sum0;
        s_l_half[(qh * 2 + wp) * kPQ + g + 8] = sum1;
    }
    m_run0 = m_new0;
    m_run1 = m_new1;

    float alpha_out0 = alpha0;
    float alpha_out1 = alpha1;
    if constexpr (Format == QsaKvFormat::K8V8) {
        float u = warp_max(svscale[lane]);
        if (u == 0.0f) u = u_run;
        const float inv_u = 1.0f / u;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0  = wp * 16 + nt * 8 + 2 * c;
            const float vs0 = svscale[col0] * inv_u;
            const float vs1 = svscale[col0 + 1] * inv_u;
            p0[2 * nt + 0] *= vs0;
            p0[2 * nt + 1] *= vs1;
            p1[2 * nt + 0] *= vs0;
            p1[2 * nt + 1] *= vs1;
        }
        const float ratio = u_run * inv_u;
        alpha_out0        = alpha0 * ratio;
        alpha_out1        = alpha1 * ratio;
        u_run             = u;
    }

    T* sp_head = sp + qh * (kPQ * kPStride);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col = wp * 16 + nt * 8 + 2 * c;
        store_vec(sp_head + g * kPStride + col, E::pack(p0[2 * nt + 0], p0[2 * nt + 1]));
        store_vec(sp_head + (g + 8) * kPStride + col, E::pack(p1[2 * nt + 0], p1[2 * nt + 1]));
    }
    __syncthreads();

    const float l_chunk0 =
        s_l_half[(qh * 2 + 0) * kPQ + g] + s_l_half[(qh * 2 + 1) * kPQ + g];
    const float l_chunk1 =
        s_l_half[(qh * 2 + 0) * kPQ + g + 8] + s_l_half[(qh * 2 + 1) * kPQ + g + 8];
    l_run0 = l_run0 * alpha0 + l_chunk0;
    l_run1 = l_run1 * alpha1 + l_chunk1;

    // 4. O = alpha_out * O + P @ V for this warp's 128 output dims.
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] *= alpha_out0;
        o_acc[nt][1] *= alpha_out0;
        o_acc[nt][2] *= alpha_out1;
        o_acc[nt][3] *= alpha_out1;
    }
#pragma unroll
    for (int kk = 0; kk < kChunkKeys / 16; ++kk) {
        unsigned pa[4];
        const int p_row = lane & 15;
        const int p_col = kk * 16 + (lane >> 4) * 8;
        ldmatrix_x4(pa[0], pa[1], pa[2], pa[3], smem_addr(sp_head + p_row * kPStride + p_col));
#pragma unroll
        for (int np = 0; np < 8; ++np) {
            const int key = kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
            const int dim = wp * 128 + np * 16 + ((lane >> 4) << 3);
            unsigned b0, b1, b2, b3;
            ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(sv + key * kStride + dim));
            E::mma(o_acc[2 * np], pa, b0, b1);
            E::mma(o_acc[2 * np + 1], pa, b2, b3);
        }
    }
}

template <QsaKvFormat Format, int TP>
__global__ __launch_bounds__(kPThreads, 1) void qsa_prefill_bq16_kernel(
    KvPlanes cache, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qkv,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, std::int32_t tokens, __nv_bfloat16* __restrict__ out,
    PageTableView pt) {
    using G = qsa::KvGeometry<TP>;
    using E = Elem<Format>;
    using T = typename E::type;
    extern __shared__ __align__(16) std::uint8_t smem[];
    T* sq                      = reinterpret_cast<T*>(smem + PrefillSmemLayout::q);
    T* sk                      = reinterpret_cast<T*>(smem + PrefillSmemLayout::k);
    T* sv                      = reinterpret_cast<T*>(smem + PrefillSmemLayout::v);
    T* sp                      = reinterpret_cast<T*>(smem + PrefillSmemLayout::p);
    float* s_m_half            = reinterpret_cast<float*>(smem + PrefillSmemLayout::m_half);
    float* s_l_half            = reinterpret_cast<float*>(smem + PrefillSmemLayout::l_half);
    int* s_pos                 = reinterpret_cast<int*>(smem + PrefillSmemLayout::pos);
    int* s_qpos                = reinterpret_cast<int*>(smem + PrefillSmemLayout::qpos);
    float* skscale             = reinterpret_cast<float*>(smem + PrefillSmemLayout::kscale);
    float* svscale             = reinterpret_cast<float*>(smem + PrefillSmemLayout::vscale);
    std::uint16_t* s_chk_qmask = reinterpret_cast<std::uint16_t*>(smem + PrefillSmemLayout::chunk_qmask);
    std::uint32_t* s_qmask32   = reinterpret_cast<std::uint32_t*>(smem + PrefillSmemLayout::qmask);
    int* s_blk_buf             = reinterpret_cast<int*>(smem + PrefillSmemLayout::blk_buf);
    std::uint16_t* s_blk_qmask = reinterpret_cast<std::uint16_t*>(smem + PrefillSmemLayout::blk_qmask);
    int* s_warp_cnt            = reinterpret_cast<int*>(smem + PrefillSmemLayout::warp_cnt);
    int* s_warp_off            = reinterpret_cast<int*>(smem + PrefillSmemLayout::warp_off);
    int* s_found               = reinterpret_cast<int*>(smem + PrefillSmemLayout::found);

    pdl_trigger();
    pdl_wait();
    q        = pdl_coherent(q);
    qkv      = pdl_coherent(qkv);
    selected = pdl_coherent(selected);
    counts   = pdl_coherent(counts);

    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread >> 5;
    const int lane    = thread & 31;
    const int q_tile  = static_cast<int>(blockIdx.x);
    const int hg      = static_cast<int>(blockIdx.y);
    const int kv_head = static_cast<int>(blockIdx.z);
    const int t0      = q_tile * kPQ;
    const int nq      = min(kPQ, tokens - t0);
    const int h_base  = kv_head * qsa::kGroup + hg * kPHeads;

    const std::int32_t* pt_row = paged_kv_slot_row(pt, 0);

    if (thread < kPQ) {
        s_qpos[thread] = (thread < nq) ? positions[t0 + thread] : -1;
    }

    // Load 4 query heads x 16 query tokens into sQ (with Hadamard rotation for K8V8).
    for (int row = warp; row < kPHeads * kPQ; row += kPWarps) {
        const int qh = row / kPQ;
        const int qt = row % kPQ;
        float values[8];
        if (qt < nq) {
            const __nv_bfloat16* src =
                q + (static_cast<std::int64_t>(t0 + qt) * G::Heads + h_base + qh) * kD;
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(src[lane + 32 * r]);
            if constexpr (kRotated<Format>) normalized_hadamard_d256_inplace(values, lane);
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = 0.0f;
        }
        T* dst = sq + row * kStride;
#pragma unroll
        for (int r = 0; r < 8; ++r) dst[lane + 32 * r] = E::from_float(values[r]);
    }
    __syncthreads();

    int p_max = s_qpos[0];
#pragma unroll
    for (int i = 1; i < kPQ; ++i) {
        if (s_qpos[i] > p_max) p_max = s_qpos[i];
    }

    float o_acc[16][4] = {};
    float m_run0 = -INFINITY, m_run1 = -INFINITY;
    float l_run0 = 0.0f, l_run1 = 0.0f;
    float u_run  = 1.0f;

    const bool cta_dense = ((p_max + 1) / qsa::kBlock) <= qsa::kTopBlocks;
    if (cta_dense) {
        const int total_keys = p_max + 1;
        const int num_chunks = (total_keys + kChunkKeys - 1) / kChunkKeys;
        for (int chunk = 0; chunk < num_chunks; ++chunk) {
            const int key_base = chunk * kChunkKeys;
            __syncthreads();
            if (thread < kChunkKeys) {
                const int p   = key_base + thread;
                s_pos[thread] = (p <= p_max) ? p : -1;
            }
            __syncthreads();
            load_chunk<Format, TP, kPThreads>(cache, kv_head, s_pos, pt_row, sk, sv, skscale,
                                              svscale, thread);
            prefill_step_chunk<Format, false>(sq, sk, sv, sp, s_m_half, s_l_half, s_pos, s_qpos,
                                              skscale, svscale, s_chk_qmask, o_acc, m_run0, m_run1,
                                              l_run0, l_run1, u_run, warp, lane);
        }
    } else {
        const int max_block = p_max / qsa::kBlock;
        for (int win_start = 0; win_start <= max_block; win_start += kWindowBlocks) {
            const int win_len = min(kWindowBlocks, max_block + 1 - win_start);
            const int win_end = win_start + win_len;
            const int words   = (win_len + 1) >> 1;

            __syncthreads();
            for (int i = thread; i < words; i += kPThreads) s_qmask32[i] = 0u;
            __syncthreads();

            // Build per-block 16-bit query mask (16 threads per query -> coalesced selection reads).
            const int mq  = thread >> 4;
            const int sub = thread & 15;
            if (mq < nq) {
                const int pq       = s_qpos[mq];
                const int nb       = (pq + 1) / qsa::kBlock;
                const unsigned bit = 1u << mq;
                if (nb <= qsa::kTopBlocks) {
                    // Dense query inside a boundary CTA straddling p=2050.
                    const int b_lo = max(0, win_start);
                    const int b_hi = min(nb, win_end);
                    for (int b = b_lo + sub; b < b_hi; b += 16) {
                        const int rel = b - win_start;
                        atomicOr(&s_qmask32[rel >> 1], bit << ((rel & 1) * 16));
                    }
                } else {
                    const int cnt = counts[t0 + mq];
                    const std::int32_t* sel_row =
                        selected + static_cast<std::int64_t>(t0 + mq) * qsa::kTopBlocks;
                    for (int i = sub; i < cnt; i += 16) {
                        const int b = sel_row[i];
                        if (b >= win_start && b < win_end) {
                            const int rel = b - win_start;
                            atomicOr(&s_qmask32[rel >> 1], bit << ((rel & 1) * 16));
                        }
                    }
                }
                if (sub == 0 && (pq & 3) != 3 && nb >= win_start && nb < win_end) {
                    const int rel = nb - win_start;
                    atomicOr(&s_qmask32[rel >> 1], bit << ((rel & 1) * 16));
                }
            }
            __syncthreads();

            int buf_count = 0;
            for (int scan = 0; scan < win_len; scan += kPThreads) {
                const int rel          = scan + thread;
                const std::uint16_t qm =
                    (rel < win_len)
                        ? static_cast<std::uint16_t>((s_qmask32[rel >> 1] >> ((rel & 1) * 16)) & 0xffffu)
                        : static_cast<std::uint16_t>(0);
                const bool active      = (qm != 0);
                const unsigned ballot  = __ballot_sync(kFullWarpMask, active);
                const int wcnt         = __popc(ballot);
                const int woff         = __popc(ballot & ((1u << lane) - 1u));
                if (lane == 0) s_warp_cnt[warp] = wcnt;
                __syncthreads();
                if (warp == 0) {
                    const int v = (lane < kPWarps) ? s_warp_cnt[lane] : 0;
                    int inc     = v;
                    int t1      = __shfl_up_sync(kFullWarpMask, inc, 1);
                    if (lane >= 1) inc += t1;
                    int t2      = __shfl_up_sync(kFullWarpMask, inc, 2);
                    if (lane >= 2) inc += t2;
                    int t4      = __shfl_up_sync(kFullWarpMask, inc, 4);
                    if (lane >= 4) inc += t4;
                    if (lane < kPWarps) s_warp_off[lane] = inc - v;
                    if (lane == kPWarps - 1) *s_found = inc;
                }
                __syncthreads();
                if (active) {
                    const int dst    = buf_count + s_warp_off[warp] + woff;
                    s_blk_buf[dst]   = win_start + rel;
                    s_blk_qmask[dst] = qm;
                }
                buf_count += *s_found;
                __syncthreads();

                int consumed = 0;
                while (buf_count - consumed >= 8) {
                    __syncthreads();
                    if (thread < kChunkKeys) {
                        const int b   = s_blk_buf[consumed + (thread >> 2)];
                        const int p   = b * qsa::kBlock + (thread & 3);
                        s_pos[thread] = (p <= p_max) ? p : -1;
                    }
                    if (thread < 8) {
                        s_chk_qmask[thread] = s_blk_qmask[consumed + thread];
                    }
                    __syncthreads();
                    load_chunk<Format, TP, kPThreads>(cache, kv_head, s_pos, pt_row, sk, sv,
                                                      skscale, svscale, thread);
                    prefill_step_chunk<Format, true>(sq, sk, sv, sp, s_m_half, s_l_half, s_pos,
                                                     s_qpos, skscale, svscale, s_chk_qmask, o_acc,
                                                     m_run0, m_run1, l_run0, l_run1, u_run, warp,
                                                     lane);
                    consumed += 8;
                }
                const int rem = buf_count - consumed;
                if (consumed > 0 && rem > 0) {
                    __syncthreads();
                    if (thread < rem) {
                        s_blk_buf[thread]   = s_blk_buf[consumed + thread];
                        s_blk_qmask[thread] = s_blk_qmask[consumed + thread];
                    }
                    __syncthreads();
                }
                buf_count = rem;
            }
            if (buf_count > 0) {
                __syncthreads();
                if (thread < kChunkKeys) {
                    const int bi = thread >> 2;
                    if (bi < buf_count) {
                        const int p   = s_blk_buf[bi] * qsa::kBlock + (thread & 3);
                        s_pos[thread] = (p <= p_max) ? p : -1;
                    } else {
                        s_pos[thread] = -1;
                    }
                }
                if (thread < 8) {
                    s_chk_qmask[thread] = (thread < buf_count) ? s_blk_qmask[thread] : 0;
                }
                __syncthreads();
                load_chunk<Format, TP, kPThreads>(cache, kv_head, s_pos, pt_row, sk, sv, skscale,
                                                  svscale, thread);
                prefill_step_chunk<Format, true>(sq, sk, sv, sp, s_m_half, s_l_half, s_pos, s_qpos,
                                                 skscale, svscale, s_chk_qmask, o_acc, m_run0,
                                                 m_run1, l_run0, l_run1, u_run, warp, lane);
            }
        }
    }

    // Epilogue: normalize O into smem (aliasing sQ+sK+sV), inverse Hadamard (K8V8), gate, BF16 store.
    __syncthreads();
    float* so        = reinterpret_cast<float*>(smem);
    const int qh     = warp >> 1;
    const int wp     = warp & 1;
    const int g      = lane >> 2;
    const int c      = lane & 3;
    const float u_sc = (Format == QsaKvFormat::K8V8) ? u_run : 1.0f;
    const float inv0 = (l_run0 > 0.0f) ? (u_sc / l_run0) : 0.0f;
    const float inv1 = (l_run1 > 0.0f) ? (u_sc / l_run1) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int dim = wp * 128 + nt * 8 + 2 * c;
        store_vec(so + (qh * kPQ + g) * kOStride + dim,
                  make_float2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0));
        store_vec(so + (qh * kPQ + g + 8) * kOStride + dim,
                  make_float2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1));
    }
    __syncthreads();
    const int total_out_rows = kPHeads * nq;
    for (int r_idx = warp; r_idx < total_out_rows; r_idx += kPWarps) {
        const int oh = r_idx / nq;
        const int qt = r_idx % nq;
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = so[(oh * kPQ + qt) * kOStride + lane + 32 * r];
        store_output_row<Format, TP>(values, t0 + qt, h_base + oh, qkv, out, lane);
    }
}

std::atomic<bool> g_attention_attributes_set[16]{};

void ensure_attention_attributes() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 0 && dev < 16 && g_attention_attributes_set[dev].load(std::memory_order_acquire)) {
        return;
    }
    const void* kernels[] = {
        reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V4, true, 1>),
        reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V4, false, 1>),
        reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V8, true, 1>),
        reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V8, false, 1>),
        reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::BF16, true, 1>),
        reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::BF16, false, 1>),
        reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V4, true, 2>),
        reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V4, false, 2>),
        reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V8, true, 2>),
        reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V8, false, 2>),
        reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::BF16, true, 2>),
        reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::BF16, false, 2>),
    };
    for (const void* kernel : kernels) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        SharedLayout::bytes));
    }
    const void* prefill_kernels[] = {
        reinterpret_cast<const void*>(qsa_prefill_bq16_kernel<QsaKvFormat::BF16, 1>),
        reinterpret_cast<const void*>(qsa_prefill_bq16_kernel<QsaKvFormat::K8V8, 1>),
        reinterpret_cast<const void*>(qsa_prefill_bq16_kernel<QsaKvFormat::BF16, 2>),
        reinterpret_cast<const void*>(qsa_prefill_bq16_kernel<QsaKvFormat::K8V8, 2>),
    };
    for (const void* kernel : prefill_kernels) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        PrefillSmemLayout::bytes));
    }
    if (dev >= 0 && dev < 16) {
        g_attention_attributes_set[dev].store(true, std::memory_order_release);
    }
}

template <QsaKvFormat Format, int TP>
void launch(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
            const int32_t* positions, const int32_t* selected, const int32_t* counts,
            int32_t tokens, int32_t splits, float* part_o, float* part_ml, __nv_bfloat16* out,
            cudaStream_t stream, PageTableView pt, const TreeSpecDev* tree) {
    using G = qsa::KvGeometry<TP>;
    const KvPlanes planes{cache.k, cache.v, cache.k_scale, cache.v_scale};
    if constexpr (Format == QsaKvFormat::BF16 || Format == QsaKvFormat::K8V8) {
        if (splits == 1 && tokens > kSplitTokenLimit && tree == nullptr && pt.slot_ids == nullptr) {
            const unsigned q_tiles = static_cast<unsigned>((tokens + kPQ - 1) / kPQ);
            const dim3 grid(q_tiles, static_cast<unsigned>(kPHeadGroups),
                            static_cast<unsigned>(G::KVHeads));
            CUDA_CHECK(pdl_launch(qsa_prefill_bq16_kernel<Format, TP>, grid, dim3(kPThreads),
                                  PrefillSmemLayout::bytes, stream, planes, q, qkv, positions,
                                  selected, counts, tokens, out, pt));
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    const dim3 grid(static_cast<unsigned>(splits), G::KVHeads, static_cast<unsigned>(tokens));
    if (splits > 1) {
        CUDA_CHECK(pdl_launch(qsa_attention_kernel<Format, true, TP>, grid, dim3(kThreads),
                              SharedLayout::bytes, stream, planes, q, qkv, positions, selected, counts,
                              splits, part_o, part_ml, out, pt, tree));
        CUDA_CHECK(pdl_launch(qsa_attention_merge_kernel<Format, TP>, dim3(tokens * G::Heads),
                              dim3(kMergeThreads), 0, stream, static_cast<const float*>(part_o),
                              static_cast<const float*>(part_ml), splits, qkv, out));
    } else {
        CUDA_CHECK(pdl_launch(qsa_attention_kernel<Format, false, TP>, grid, dim3(kThreads),
                              SharedLayout::bytes, stream, planes, q, qkv, positions, selected, counts,
                              1, static_cast<float*>(nullptr), static_cast<float*>(nullptr), out, pt,
                              tree));
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int TP>
void dispatch_format(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
                     const int32_t* positions, const int32_t* selected, const int32_t* counts,
                     int32_t tokens, int32_t splits, float* part_o, float* part_ml,
                     __nv_bfloat16* out, cudaStream_t stream, PageTableView pt,
                     const TreeSpecDev* tree) {
    if (cache.format == QsaKvFormat::K8V4) {
        launch<QsaKvFormat::K8V4, TP>(cache, q, qkv, positions, selected, counts, tokens, splits,
                                      part_o, part_ml, out, stream, pt, tree);
    } else if (cache.format == QsaKvFormat::K8V8) {
        launch<QsaKvFormat::K8V8, TP>(cache, q, qkv, positions, selected, counts, tokens, splits,
                                      part_o, part_ml, out, stream, pt, tree);
    } else {
        launch<QsaKvFormat::BF16, TP>(cache, q, qkv, positions, selected, counts, tokens, splits,
                                      part_o, part_ml, out, stream, pt, tree);
    }
}

}  // namespace

int32_t qsa_attention_splits(int32_t tokens) {
    if (tokens > kSplitTokenLimit) return 1;
    const int32_t want = (170 + tokens - 1) / tokens;
    return std::clamp(want, 1, kMaxSplits);
}

static std::size_t split_workspace_bytes(int32_t tokens, int32_t splits, int32_t tp) {
    if (splits <= 1) return 0;
    const std::size_t kv_heads = static_cast<std::size_t>(qsa::kKvHeads / tp);
    const std::size_t units    = static_cast<std::size_t>(tokens) * kv_heads * splits * qsa::kGroup;
    return units * (kD + 2) * sizeof(float);
}

size_t qsa_attention_workspace_bytes(int32_t max_tokens, int32_t tp) {
    if (tp != 1 && tp != 2) throw std::invalid_argument("qsa_attention: tp must be 1 or 2");
    std::size_t bytes = 0;
    for (int32_t t = 1; t <= std::min(max_tokens, kSplitTokenLimit); ++t) {
        bytes = std::max(bytes, split_workspace_bytes(t, qsa_attention_splits(t), tp));
    }
    return bytes;
}

void qsa_attention(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
                   const int32_t* positions, const int32_t* selected, const int32_t* counts,
                   int32_t tokens, void* workspace, size_t workspace_bytes, __nv_bfloat16* out,
                   cudaStream_t stream, PageTableView pt, const TreeSpecDev* tree) {
    if (cache.tp != 1 && cache.tp != 2) {
        throw std::invalid_argument("qsa_attention: tp must be 1 or 2");
    }
    if (tokens <= 0) return;
    ensure_attention_attributes();
    const int32_t splits = qsa_attention_splits(tokens);
    float* part_o  = nullptr;
    float* part_ml = nullptr;
    if (splits > 1) {
        if (workspace_bytes < split_workspace_bytes(tokens, splits, cache.tp)) {
            throw std::invalid_argument("qsa_attention: workspace too small");
        }
        const std::size_t kv_heads = static_cast<std::size_t>(qsa::kKvHeads / cache.tp);
        const std::size_t units    = static_cast<std::size_t>(tokens) * kv_heads * splits * qsa::kGroup;
        part_o  = static_cast<float*>(workspace);
        part_ml = part_o + units * kD;
    }
    if (cache.tp == 1) {
        dispatch_format<1>(cache, q, qkv, positions, selected, counts, tokens, splits, part_o,
                           part_ml, out, stream, pt, tree);
    } else {
        dispatch_format<2>(cache, q, qkv, positions, selected, counts, tokens, splits, part_o,
                           part_ml, out, stream, pt, tree);
    }
}

}  // namespace qwengine::kernels
