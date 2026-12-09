// Modified for qwengine from cinference:src/ops/kv_cache/append/k8v4_kernel.cuh @ 383e5db. See NOTICE.
// qwengine: single sequence (identity page table), per-token positions, 2/TP KV heads, V read in
// place from the fused qkv projection, plus a BF16 cache with a plain copy append.
#include "kernels/qsa/qsa.h"

#include "core/device.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/qsa/fp8_e4m3_row_codec.cuh"
#include "kernels/qsa/hadamard_d256.cuh"
#include "kernels/qsa/nvfp4_group16_codec.cuh"
#include "kernels/qsa/paged_kv_address.cuh"
#include "kernels/qsa/qsa_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kWarps = 8;

void require_tp(int32_t tp) {
    if (tp != 1 && tp != 2) throw std::invalid_argument("qsa kv: tp must be 1 or 2");
}

template <int TP>
__device__ __forceinline__ void append_fp8_row(const __nv_bfloat16* __restrict__ row,
                                               std::uint8_t* __restrict__ codes,
                                               __half* __restrict__ scales, int kv_head,
                                               int physical_page, int page_offset, int lane) {
    using Geometry = qsa::KvGeometry<TP>;
    float values[8];
    float local_absmax = 0.0F;
#pragma unroll
    for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(row[lane + 32 * r]);
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (float value : values) local_absmax = fmaxf(local_absmax, fabsf(value));
    const auto quant = kv_cache_fp8_quant_params(warp_max(local_absmax));
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        codes[kv_cache_fp8_code_index<Geometry>(physical_page, kv_head, d, page_offset)] =
            kv_cache_fp8_quant_code(values[r], quant.inverse_scale);
    }
    if (lane == 0) {
        scales[kv_cache_fp8_scale_index<Geometry>(physical_page, kv_head, page_offset)] =
            quant.scale;
    }
}

template <int TP>
__device__ __forceinline__ void append_k8v4_row(const __nv_bfloat16* __restrict__ k_row,
                                                const __nv_bfloat16* __restrict__ v_row,
                                                std::uint8_t* __restrict__ cache_k,
                                                std::uint8_t* __restrict__ cache_v,
                                                __half* __restrict__ scale_k,
                                                std::uint8_t* __restrict__ scale_v, int kv_head,
                                                int physical_page, int page_offset, int lane,
                                                float* scratch) {
    using Geometry = qsa::KvGeometry<TP>;
    append_fp8_row<TP>(k_row, cache_k, scale_k, kv_head, physical_page, page_offset, lane);
    float values[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(v_row[lane + 32 * r]);
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (int r = 0; r < 8; ++r) scratch[lane + 32 * r] = values[r];
    __syncwarp();
    if (lane < kKVCacheNvfp4Groups) {
        const auto quantized = kv_cache_nvfp4_quantize_group16(scratch + lane * kKVCacheNvfp4Group);
        const std::int64_t code_offset = kv_cache_nvfp4_code_index<Geometry>(
            physical_page, kv_head, lane * kKVCacheNvfp4Group, page_offset);
        store_vec(cache_v + code_offset, make_uint2(quantized.codes_lo, quantized.codes_hi));
        scale_v[kv_cache_nvfp4_scale_index<Geometry>(physical_page, kv_head, lane, page_offset)] =
            quantized.scale;
    }
}

template <int TP>
__launch_bounds__(kWarps * 32) __global__
    void qsa_kv_append_k8v4_kernel(const __nv_bfloat16* __restrict__ k,
                                   const __nv_bfloat16* __restrict__ v, std::int64_t v_ld,
                                   const std::int32_t* __restrict__ positions,
                                   std::uint8_t* __restrict__ cache_k,
                                   std::uint8_t* __restrict__ cache_v,
                                   __half* __restrict__ scale_k,
                                   std::uint8_t* __restrict__ scale_v, std::int32_t tokens,
                                   PageTableView pt) {
    using G = qsa::KvGeometry<TP>;
    __shared__ float scratch[kWarps][qsa::kHeadDim];
    pdl_trigger();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int unit = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (unit >= tokens * G::KVHeads) return;
    const int kv_head  = unit % G::KVHeads;
    const int token    = unit / G::KVHeads;
    const int position = positions[token];
    const int page     = paged_kv_resolve(pt, token, position >> kPagedKVPageShift);
    pdl_wait();
    append_k8v4_row<TP>(
        pdl_coherent(k) +
            (static_cast<std::int64_t>(token) * G::KVHeads + kv_head) * qsa::kHeadDim,
        pdl_coherent(v) + static_cast<std::int64_t>(token) * v_ld + kv_head * qsa::kHeadDim,
        cache_k, cache_v, scale_k, scale_v, kv_head, page, position & kPagedKVPageMask, lane,
        scratch[warp]);
}

template <int TP>
__launch_bounds__(kWarps * 32) __global__
    void qsa_kv_append_k8v8_kernel(const __nv_bfloat16* __restrict__ k,
                                   const __nv_bfloat16* __restrict__ v, std::int64_t v_ld,
                                   const std::int32_t* __restrict__ positions,
                                   std::uint8_t* __restrict__ cache_k,
                                   std::uint8_t* __restrict__ cache_v,
                                   __half* __restrict__ scale_k, __half* __restrict__ scale_v,
                                   std::int32_t tokens, PageTableView pt) {
    using G = qsa::KvGeometry<TP>;
    pdl_trigger();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int unit = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (unit >= tokens * G::KVHeads) return;
    const int kv_head  = unit % G::KVHeads;
    const int token    = unit / G::KVHeads;
    const int position = positions[token];
    const int page     = paged_kv_resolve(pt, token, position >> kPagedKVPageShift);
    const int offset   = position & kPagedKVPageMask;
    pdl_wait();
    append_fp8_row<TP>(
        pdl_coherent(k) +
            (static_cast<std::int64_t>(token) * G::KVHeads + kv_head) * qsa::kHeadDim,
        cache_k, scale_k, kv_head, page, offset, lane);
    append_fp8_row<TP>(
        pdl_coherent(v) + static_cast<std::int64_t>(token) * v_ld + kv_head * qsa::kHeadDim,
        cache_v, scale_v, kv_head, page, offset, lane);
}

template <int TP>
__launch_bounds__(kWarps * 32) __global__
    void qsa_kv_append_bf16_kernel(const __nv_bfloat16* __restrict__ k,
                                   const __nv_bfloat16* __restrict__ v, std::int64_t v_ld,
                                   const std::int32_t* __restrict__ positions,
                                   __nv_bfloat16* __restrict__ cache_k,
                                   __nv_bfloat16* __restrict__ cache_v, std::int32_t tokens,
                                   PageTableView pt) {
    using G = qsa::KvGeometry<TP>;
    pdl_trigger();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int unit = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (unit >= tokens * G::KVHeads) return;
    const int kv_head  = unit % G::KVHeads;
    const int token    = unit / G::KVHeads;
    const int position = positions[token];
    const int page     = paged_kv_resolve(pt, token, position >> kPagedKVPageShift);
    const std::int64_t dst = paged_kv_element_offset<qsa::kHeadDim, G::KVHeads>(
        page, kv_head, position & kPagedKVPageMask, lane * 8);
    pdl_wait();
    const __nv_bfloat16* k_row =
        pdl_coherent(k) + (static_cast<std::int64_t>(token) * G::KVHeads + kv_head) * qsa::kHeadDim;
    const __nv_bfloat16* v_row =
        pdl_coherent(v) + static_cast<std::int64_t>(token) * v_ld + kv_head * qsa::kHeadDim;
    store_vec(cache_k + dst, load_vec<int4>(k_row + lane * 8));
    store_vec(cache_v + dst, load_vec<int4>(v_row + lane * 8));
}

constexpr int kFusedHeadPairs   = qsa::kHeadDim / 2;  // 128
constexpr int kFusedRotaryPairs = 16;

template <int TP>
__global__ __launch_bounds__(32, 8) void qsa_qk_norm_rope_kv_append_k8v8_kernel(
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ q_weight,
    const float* __restrict__ k_weight, const std::int32_t* __restrict__ positions,
    __nv_bfloat162* __restrict__ q_out, std::uint8_t* __restrict__ cache_k,
    std::uint8_t* __restrict__ cache_v, __half* __restrict__ scale_k,
    __half* __restrict__ scale_v, PageTableView pt, QsaRopeView rope) {
    using G                           = qsa::KvGeometry<TP>;
    constexpr int kFusedUnitsPerToken = G::Heads + 2 * G::KVHeads;  // 20 (TP1) / 10 (TP2)
    __shared__ __nv_bfloat162 s_k[kFusedHeadPairs];
    pdl_trigger();
    const int lane  = static_cast<int>(threadIdx.x);
    const int unit  = static_cast<int>(blockIdx.x);
    const int token = unit / kFusedUnitsPerToken;
    const int sub   = unit - token * kFusedUnitsPerToken;

    if (sub >= G::Heads + G::KVHeads) {
        const int kv_head  = sub - (G::Heads + G::KVHeads);
        const int position = pdl_load_settled(&positions[token]);
        const int page     = paged_kv_resolve(pt, token, position >> kPagedKVPageShift);
        const int offset   = position & kPagedKVPageMask;
        pdl_wait();
        const __nv_bfloat16* v_row = pdl_coherent(qkv) +
                                     static_cast<std::int64_t>(token) * G::QkvLd + G::ValueCol +
                                     kv_head * qsa::kHeadDim;
        append_fp8_row<TP>(v_row, cache_v, scale_v, kv_head, page, offset, lane);
        return;
    }

    const bool query   = sub < G::Heads;
    const auto* weight = reinterpret_cast<const float2*>(query ? q_weight : k_weight);
    float2 weights[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) weights[step] = weight[lane + step * kWarpSize];
    const std::int32_t position = pdl_load_settled(&positions[token]);
    const int frequency         = 2 * (lane & (kFusedRotaryPairs - 1));
    float s0, c0, s1, c1;
    if (rope.mrope_positions != nullptr) {
        const int3 pos3d = rope.mrope_positions[token];
        qsa_mrope_sincos(pos3d, frequency, &s0, &c0);
        qsa_mrope_sincos(pos3d, frequency + 1, &s1, &c1);
    } else {
        const std::int32_t delta = rope.rope_deltas ? pdl_load_settled(&rope.rope_deltas[token])
                                 : (rope.rope_delta ? pdl_load_settled(rope.rope_delta) : 0);
        const std::int32_t base_p =
            (rope.tree != nullptr && rope.tree->active)
                ? (pdl_load_settled(&positions[0]) + rope.tree->base_pos_offset +
                   static_cast<std::int32_t>(rope.tree->depth[token]))
                : position;
        const std::int32_t rpos  = base_p + delta;
        qsa_rope_sincos(rpos, frequency, &s0, &c0);
        qsa_rope_sincos(rpos, frequency + 1, &s1, &c1);
    }
    pdl_wait();
    const std::int64_t in_offset =
        static_cast<std::int64_t>(token) * G::QkvLd +
        (query ? sub * 2 * qsa::kHeadDim : G::KeyCol + (sub - G::Heads) * qsa::kHeadDim);
    const auto* x = reinterpret_cast<const __nv_bfloat162*>(pdl_coherent(qkv) + in_offset);
    float2 values[4];
    float sum = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int pair = lane + step * kWarpSize;
        values[step]   = __bfloat1622float2(x[pair]);
        sum = __fadd_rn(sum, __fmaf_rn(values[step].x, values[step].x,
                                       __fmul_rn(values[step].y, values[step].y)));
    }
    sum             = warp_sum(sum);
    const float inv = rsqrtf(sum / static_cast<float>(qsa::kHeadDim) + qsa::kEps);

    __nv_bfloat162 out[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        out[step] = __floats2bfloat162_rn(values[step].x * inv * weights[step].x,
                                          values[step].y * inv * weights[step].y);
    }
    const float2 own     = __bfloat1622float2(out[0]);
    const float2 partner = make_float2(__shfl_xor_sync(kFullWarpMask, own.x, kFusedRotaryPairs),
                                       __shfl_xor_sync(kFullWarpMask, own.y, kFusedRotaryPairs));
    const bool first_half = lane < kFusedRotaryPairs;
    const float2 rotated_x =
        rope_rotate_pair(first_half ? own.x : partner.x, first_half ? partner.x : own.x, c0, s0);
    const float2 rotated_y =
        rope_rotate_pair(first_half ? own.y : partner.y, first_half ? partner.y : own.y, c1, s1);
    out[0] = first_half ? __floats2bfloat162_rn(rotated_x.x, rotated_y.x)
                        : __floats2bfloat162_rn(rotated_x.y, rotated_y.y);

    if (query) {
        __nv_bfloat162* dst =
            q_out + (static_cast<std::int64_t>(token) * G::Heads + sub) * kFusedHeadPairs;
#pragma unroll
        for (int step = 0; step < 4; ++step) dst[lane + step * kWarpSize] = out[step];
    } else {
        const int kv_head = sub - G::Heads;
#pragma unroll
        for (int step = 0; step < 4; ++step) s_k[lane + step * kWarpSize] = out[step];
        __syncwarp();
        const int page = paged_kv_resolve(pt, token, position >> kPagedKVPageShift);
        append_fp8_row<TP>(reinterpret_cast<const __nv_bfloat16*>(s_k), cache_k, scale_k, kv_head,
                           page, position & kPagedKVPageMask, lane);
    }
}

std::size_t pages_for(std::int32_t capacity_tokens) {
    if (capacity_tokens < 0) throw std::invalid_argument("qsa kv: negative capacity");
    return static_cast<std::size_t>((capacity_tokens + kQsaKvPageTokens - 1) / kQsaKvPageTokens);
}

template <int TP>
void launch_kv_append(const QsaKvCache& cache, const __nv_bfloat16* k, const __nv_bfloat16* v,
                      int64_t v_ld, const int32_t* positions, int32_t tokens, cudaStream_t stream,
                      PageTableView pt) {
    using G         = qsa::KvGeometry<TP>;
    const int units = tokens * G::KVHeads;
    const int grid  = (units + kWarps - 1) / kWarps;
    if (cache.format == QsaKvFormat::K8V4) {
        CUDA_CHECK(pdl_launch(qsa_kv_append_k8v4_kernel<TP>, dim3(grid), dim3(kWarps * 32), 0,
                              stream, k, v, v_ld, positions, static_cast<std::uint8_t*>(cache.k),
                              static_cast<std::uint8_t*>(cache.v),
                              static_cast<__half*>(cache.k_scale),
                              static_cast<std::uint8_t*>(cache.v_scale), tokens, pt));
    } else if (cache.format == QsaKvFormat::K8V8) {
        CUDA_CHECK(pdl_launch(qsa_kv_append_k8v8_kernel<TP>, dim3(grid), dim3(kWarps * 32), 0,
                              stream, k, v, v_ld, positions, static_cast<std::uint8_t*>(cache.k),
                              static_cast<std::uint8_t*>(cache.v),
                              static_cast<__half*>(cache.k_scale),
                              static_cast<__half*>(cache.v_scale), tokens, pt));
    } else {
        CUDA_CHECK(pdl_launch(qsa_kv_append_bf16_kernel<TP>, dim3(grid), dim3(kWarps * 32), 0,
                              stream, k, v, v_ld, positions, static_cast<__nv_bfloat16*>(cache.k),
                              static_cast<__nv_bfloat16*>(cache.v), tokens, pt));
    }
}

template <int TP>
void launch_fused_qk_kv_append(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                               const float* q_norm, const float* k_norm, const int32_t* positions,
                               int32_t tokens, __nv_bfloat16* q_out, __nv_bfloat16* k_scratch,
                               cudaStream_t stream, PageTableView pt, QsaRopeView rope) {
    using G = qsa::KvGeometry<TP>;
    if (cache.format == QsaKvFormat::K8V8) {
        constexpr int kFusedUnitsPerToken = G::Heads + 2 * G::KVHeads;
        CUDA_CHECK(pdl_launch(qsa_qk_norm_rope_kv_append_k8v8_kernel<TP>,
                              dim3(static_cast<unsigned>(tokens * kFusedUnitsPerToken)), dim3(32),
                              0, stream, qkv, q_norm, k_norm, positions,
                              reinterpret_cast<__nv_bfloat162*>(q_out),
                              static_cast<std::uint8_t*>(cache.k),
                              static_cast<std::uint8_t*>(cache.v),
                              static_cast<__half*>(cache.k_scale),
                              static_cast<__half*>(cache.v_scale), pt, rope));
        return;
    }
    qsa_qk_norm_rope(qkv, q_norm, k_norm, positions, tokens, q_out, k_scratch, stream, TP, rope);
    qsa_kv_append(cache, k_scratch, qkv + G::ValueCol, G::QkvLd, positions, tokens, stream, pt);
}

// In-place conflict-free KV compaction for tree verification.
// One CTA (256 threads, 1 thread per head dim) per local KV head.
// Because winning_path[i] >= i for every i = 0 .. commit-1, sequential compaction
// slot (p0 + winning_path[i]) -> slot (p0 + i) never overwrites an unread source.
template <QsaKvFormat Format, int TP>
__global__ __launch_bounds__(256) void qsa_kv_compact_tree_kernel(
    void* __restrict__ cache_k, void* __restrict__ cache_v, void* __restrict__ scale_k,
    void* __restrict__ scale_v, const std::int32_t* __restrict__ base_pos,
    const std::int8_t* __restrict__ winning_path, const std::int32_t* __restrict__ commit,
    PageTableView pt) {
    using G           = qsa::KvGeometry<TP>;
    const int kv_head = static_cast<int>(blockIdx.x);
    const int d       = static_cast<int>(threadIdx.x);  // 0..255
    const int n       = *commit;
    if (n <= 1) return;  // winning_path[0] == 0 is always already in place
    const int p0              = *base_pos;
    const std::int32_t* pt_row = paged_kv_slot_row(pt, 0);

    for (int i = 0; i < n; ++i) {
        const int src_node = static_cast<int>(winning_path[i]);
        if (src_node == i) continue;
        const int src_p    = p0 + src_node;
        const int dst_p    = p0 + i;
        const int src_page = paged_kv_resolve_row(pt_row, src_p >> kPagedKVPageShift);
        const int dst_page = paged_kv_resolve_row(pt_row, dst_p >> kPagedKVPageShift);
        const int src_off  = src_p & kPagedKVPageMask;
        const int dst_off  = dst_p & kPagedKVPageMask;

        if constexpr (Format == QsaKvFormat::BF16) {
            auto* k = static_cast<__nv_bfloat16*>(cache_k);
            auto* v = static_cast<__nv_bfloat16*>(cache_v);
            const std::int64_t so =
                paged_kv_element_offset<qsa::kHeadDim, G::KVHeads>(src_page, kv_head, src_off, d);
            const std::int64_t doff =
                paged_kv_element_offset<qsa::kHeadDim, G::KVHeads>(dst_page, kv_head, dst_off, d);
            k[doff] = k[so];
            v[doff] = v[so];
        } else if constexpr (Format == QsaKvFormat::K8V8) {
            auto* ck = static_cast<std::uint8_t*>(cache_k);
            auto* cv = static_cast<std::uint8_t*>(cache_v);
            auto* sk = static_cast<__half*>(scale_k);
            auto* sv = static_cast<__half*>(scale_v);
            const std::int64_t so = kv_cache_fp8_code_index<G>(src_page, kv_head, d, src_off);
            const std::int64_t doff = kv_cache_fp8_code_index<G>(dst_page, kv_head, d, dst_off);
            ck[doff] = ck[so];
            cv[doff] = cv[so];
            if (d == 0) {
                const std::int64_t sso = kv_cache_fp8_scale_index<G>(src_page, kv_head, src_off);
                const std::int64_t sdo = kv_cache_fp8_scale_index<G>(dst_page, kv_head, dst_off);
                sk[sdo] = sk[sso];
                sv[sdo] = sv[sso];
            }
        } else {  // K8V4
            auto* ck = static_cast<std::uint8_t*>(cache_k);
            auto* cv = static_cast<std::uint8_t*>(cache_v);
            auto* sk = static_cast<__half*>(scale_k);
            auto* sv = static_cast<std::uint8_t*>(scale_v);
            const std::int64_t sko = kv_cache_fp8_code_index<G>(src_page, kv_head, d, src_off);
            const std::int64_t dko = kv_cache_fp8_code_index<G>(dst_page, kv_head, d, dst_off);
            ck[dko] = ck[sko];
            if (d == 0) {
                sk[kv_cache_fp8_scale_index<G>(dst_page, kv_head, dst_off)] =
                    sk[kv_cache_fp8_scale_index<G>(src_page, kv_head, src_off)];
            }
            if (d < kKVCacheNvfp4Groups) {
                const std::int64_t svo =
                    kv_cache_nvfp4_code_index<G>(src_page, kv_head, d * kKVCacheNvfp4Group, src_off);
                const std::int64_t dvo =
                    kv_cache_nvfp4_code_index<G>(dst_page, kv_head, d * kKVCacheNvfp4Group, dst_off);
                store_vec(cv + dvo, load_vec<uint2>(cv + svo));
                sv[kv_cache_nvfp4_scale_index<G>(dst_page, kv_head, d, dst_off)] =
                    sv[kv_cache_nvfp4_scale_index<G>(src_page, kv_head, d, src_off)];
            }
        }
        __syncthreads();
    }
}

template <int TP>
void launch_kv_compact_tree(const QsaKvCache& cache, const int32_t* base_pos,
                            const int8_t* winning_path, const int32_t* commit, cudaStream_t stream,
                            PageTableView pt) {
    using G = qsa::KvGeometry<TP>;
    if (cache.format == QsaKvFormat::K8V4) {
        qsa_kv_compact_tree_kernel<QsaKvFormat::K8V4, TP>
            <<<dim3(G::KVHeads), dim3(256), 0, stream>>>(
                cache.k, cache.v, cache.k_scale, cache.v_scale, base_pos, winning_path, commit, pt);
    } else if (cache.format == QsaKvFormat::K8V8) {
        qsa_kv_compact_tree_kernel<QsaKvFormat::K8V8, TP>
            <<<dim3(G::KVHeads), dim3(256), 0, stream>>>(
                cache.k, cache.v, cache.k_scale, cache.v_scale, base_pos, winning_path, commit, pt);
    } else {
        qsa_kv_compact_tree_kernel<QsaKvFormat::BF16, TP>
            <<<dim3(G::KVHeads), dim3(256), 0, stream>>>(
                cache.k, cache.v, cache.k_scale, cache.v_scale, base_pos, winning_path, commit, pt);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

size_t qsa_kv_bytes_per_token(QsaKvFormat format, int32_t tp) {
    require_tp(tp);
    const std::size_t kv_heads = static_cast<std::size_t>(qsa::kKvHeads / tp);
    switch (format) {
    case QsaKvFormat::K8V4: return kv_heads * 402u;
    case QsaKvFormat::K8V8: return kv_heads * 516u;
    case QsaKvFormat::BF16: return kv_heads * 2u * 256u * 2u;
    }
    throw std::invalid_argument("qsa kv: unknown format");
}

size_t qsa_kv_layer_bytes(QsaKvFormat format, int32_t capacity_tokens, int32_t tp) {
    return pages_for(capacity_tokens) * kQsaKvPageTokens * qsa_kv_bytes_per_token(format, tp);
}

std::array<QsaKvPlane, 4> qsa_kv_planes(QsaKvFormat format, int32_t capacity_tokens, int32_t tp) {
    require_tp(tp);
    const std::size_t kv_heads     = static_cast<std::size_t>(qsa::kKvHeads / tp);
    const std::size_t heads_tokens = pages_for(capacity_tokens) * kQsaKvPageTokens * kv_heads;
    std::array<std::size_t, 4> unit{};
    if (format == QsaKvFormat::K8V4) unit = {256, 2, 128, 16};
    else if (format == QsaKvFormat::K8V8) unit = {256, 2, 256, 2};
    else unit = {qsa::kHeadDim * 2, qsa::kHeadDim * 2, 0, 0};
    std::array<QsaKvPlane, 4> planes{};
    std::size_t offset = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        planes[i] = {offset, heads_tokens * unit[i]};
        offset += planes[i].bytes;
    }
    return planes;
}

QsaKvCache qsa_kv_cache_view(QsaKvFormat format, void* base, int32_t capacity_tokens, int32_t tp) {
    const auto planes = qsa_kv_planes(format, capacity_tokens, tp);
    auto* bytes       = static_cast<std::uint8_t*>(base);
    QsaKvCache cache;
    cache.format          = format;
    cache.capacity_tokens = static_cast<int32_t>(pages_for(capacity_tokens) * kQsaKvPageTokens);
    cache.tp              = tp;
    cache.k               = bytes + planes[0].offset;
    if (format == QsaKvFormat::BF16) {
        cache.v       = bytes + planes[1].offset;
        cache.k_scale = nullptr;
        cache.v_scale = nullptr;
    } else {
        cache.k_scale = bytes + planes[1].offset;
        cache.v       = bytes + planes[2].offset;
        cache.v_scale = bytes + planes[3].offset;
    }
    return cache;
}

void qsa_kv_append(const QsaKvCache& cache, const __nv_bfloat16* k, const __nv_bfloat16* v,
                   int64_t v_ld, const int32_t* positions, int32_t tokens, cudaStream_t stream,
                   PageTableView pt) {
    require_tp(cache.tp);
    if (tokens <= 0) return;
    if (cache.tp == 1) {
        launch_kv_append<1>(cache, k, v, v_ld, positions, tokens, stream, pt);
    } else {
        launch_kv_append<2>(cache, k, v, v_ld, positions, tokens, stream, pt);
    }
}

void qsa_qk_norm_rope_kv_append(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                                const float* q_norm, const float* k_norm, const int32_t* positions,
                                int32_t tokens, __nv_bfloat16* q_out, __nv_bfloat16* k_scratch,
                                cudaStream_t stream, PageTableView pt, QsaRopeView rope) {
    require_tp(cache.tp);
    if (tokens <= 0) return;
    if (cache.tp == 1) {
        launch_fused_qk_kv_append<1>(cache, qkv, q_norm, k_norm, positions, tokens, q_out,
                                     k_scratch, stream, pt, rope);
    } else {
        launch_fused_qk_kv_append<2>(cache, qkv, q_norm, k_norm, positions, tokens, q_out,
                                     k_scratch, stream, pt, rope);
    }
}

void qsa_kv_compact_tree(const QsaKvCache& cache, const int32_t* base_pos,
                         const int8_t* winning_path, const int32_t* commit, cudaStream_t stream,
                         PageTableView pt) {
    require_tp(cache.tp);
    if (cache.tp == 1) {
        launch_kv_compact_tree<1>(cache, base_pos, winning_path, commit, stream, pt);
    } else {
        launch_kv_compact_tree<2>(cache, base_pos, winning_path, commit, stream, pt);
    }
}

}  // namespace qwengine::kernels
