// GDN prefill recurrence: an FP32-accurate chunked (WY) form over the leading T - T%64 tokens and
// the per-token recurrent kernel for the tail.

#include "kernels/gdn/gdn.h"
#include "kernels/gdn/layout.h"
#include "kernels/gdn/recurrent.cuh"

#include "core/device.h"

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace gdn {

// ---------------------------------------------------------------------------------------------
// Direct per-token form for the prefill tail and short prefills (any width, eager). q/k are the
// raw BF16 columns of the conv output and are L2-normalized in-kernel.

struct DirectParams {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    std::int64_t qk_ld;
    const __nv_bfloat16* v;
    std::int64_t v_ld;
    const float* g;
    const float* beta;
    const float* state_read;
    float* state_write;
    __nv_bfloat16* out;
    std::int32_t width;
};

__device__ __forceinline__ void load_normalized_lane(float (&key)[kQkPerLane],
                                                     const __nv_bfloat16* base,
                                                     std::uint32_t dqk_base, int lane) {
    const RawQkLane raw = load_raw_qk_lane(base, dqk_base);
    const float scale   = head_l2_scale(lane_sumsq(raw.value), lane);
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) { key[c] = raw.value[c] * scale; }
}

template <int TP>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdn_direct_kernel(const __grid_constant__ DirectParams p) {
    using D                        = gdn_dims::Sharded<TP>;
    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const std::uint32_t value_head = blockIdx.x;
    const std::uint32_t qk_head    = value_head / kGroup;
    const std::uint32_t dv_base =
        static_cast<std::uint32_t>(blockIdx.z * kBlockDv + warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset = static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;
    const int owned_row            = (lane >> 3) & (kDvPerWarp - 1);

    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, p.state_read + head_offset, dv_base, dqk_base);

    for (std::int32_t token = 0; token < p.width; ++token) {
        float key[kQkPerLane];
        load_normalized_lane(key, p.k + token * p.qk_ld + qk_head * kStateDim, dqk_base, lane);
        const std::int64_t gate = static_cast<std::int64_t>(token) * D::kValueHeads + value_head;
        const float alpha       = expf(p.g[gate]);
        const float beta        = p.beta[gate];
        const float v_r = __bfloat162float(p.v[token * p.v_ld + value_head * kStateDim + dv_base +
                                               owned_row]);

        float partial[kDvPerWarp];
        row_partials(state, key, partial);
        const float owned_delta = gdn_delta(beta, v_r, alpha, gdn_row_sums(partial, lane));
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
            }
        }

        float query[kQkPerLane];
        load_normalized_lane(query, p.q + token * p.qk_ld + qk_head * kStateDim, dqk_base, lane);
        row_partials(state, query, partial);
        const float attn_val = gdn_row_sums(partial, lane);
        if ((lane & 7) == 0) {
            p.out[static_cast<std::int64_t>(token) * D::kValueDim +
                  static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
                __float2bfloat16(attn_val * kOutputScale);
        }
    }
    store_state_tile(state, p.state_write + head_offset, dv_base, dqk_base);
}

} // namespace gdn

namespace {

constexpr int kBT            = 64;   // chunk tokens
constexpr int kD             = 128;  // head dim
constexpr int kPrepareThreads = 256; // 8 warps for chunk_prepare
constexpr int kScanThreads    = 128; // 4 warps for chunk_scan_tc (32-row V tile, S in registers)
constexpr int kVTile          = 32;  // value rows per scan CTA (4 CTAs/head = 64 CTAs on TP=2)
constexpr std::size_t kAlign  = 256;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("gdn_prefill: ") + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(smem_addr(dst)), "l"(src));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(unsigned& r0, unsigned& r1, unsigned& r2,
                                                  unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Bank-conflict-free XOR swizzles (c8 = column in units of 8 BF16 elements = 16 bytes).
__device__ __forceinline__ int swz128(int r, int c8) { return r * 128 + ((c8 ^ (r & 7)) << 3); }
__device__ __forceinline__ int swz64(int r, int c8) { return r * 64 + ((c8 ^ (r & 7)) << 3); }
__device__ __forceinline__ int swz32(int r, int c8) { return r * 32 + ((c8 ^ (r & 3)) << 3); }

struct ChunkBuffers {
    __nv_bfloat16* qn;   // [Tf][16/TP][128] L2-normalized q
    __nv_bfloat16* kn;   // [Tf][16/TP][128] L2-normalized k
    __nv_bfloat16* U;    // [Tf][32/TP][128]
    __nv_bfloat16* W;    // [Tf][32/TP][128]
    __nv_bfloat16* aqk;  // [C][32/TP][64][64]
    float* eg;           // [Tf][32/TP]  e^{G_t}
    float* ekd;          // [Tf][32/TP]  e^{G_63 - G_t}
    float* dlast;        // [C][32/TP]   e^{G_63}
};

struct PrefillLayout {
    gdn::LayoutRegion qn, kn, U, W, aqk, eg, ekd, dlast;
    std::size_t total = 0;
};

template <int TP>
PrefillLayout plan_prefill_tp(std::int32_t tokens) {
    using D = gdn_dims::Sharded<TP>;
    PrefillLayout layout{};
    const std::size_t full = static_cast<std::size_t>(tokens / D::kChunk * D::kChunk);
    if (full == 0) { return layout; }
    const std::size_t chunks = full / D::kChunk;
    gdn::LayoutBuilder b;
    layout.qn    = b.add(full * D::kKeyDim * sizeof(__nv_bfloat16), kAlign, "GDN normalized q");
    layout.kn    = b.add(full * D::kKeyDim * sizeof(__nv_bfloat16), kAlign, "GDN normalized k");
    layout.U     = b.add(full * D::kValueDim * sizeof(__nv_bfloat16), kAlign, "GDN U");
    layout.W     = b.add(full * D::kValueDim * sizeof(__nv_bfloat16), kAlign, "GDN W");
    layout.aqk   = b.add(chunks * D::kValueHeads * kBT * kBT * sizeof(__nv_bfloat16), kAlign,
                         "GDN Aqk");
    layout.eg    = b.add(full * D::kValueHeads * sizeof(float), kAlign, "GDN e^G");
    layout.ekd   = b.add(full * D::kValueHeads * sizeof(float), kAlign, "GDN key decay");
    layout.dlast = b.add(chunks * D::kValueHeads * sizeof(float), kAlign, "GDN chunk decay");
    layout.total = b.finish(kAlign, "GDN prefill workspace");
    return layout;
}

// One warp per 128-wide head row; rows [0, Tf*kQkHeads) are q heads, rest are k heads.
template <int TP>
__global__ void __launch_bounds__(256)
    l2norm_qk_kernel(const __nv_bfloat16* __restrict__ conv_out, __nv_bfloat16* __restrict__ qn,
                     __nv_bfloat16* __restrict__ kn, std::int64_t head_rows) {
    using D = gdn_dims::Sharded<TP>;
    const int lane         = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * 8 + threadIdx.x / kWarpSize;
    if (row >= 2 * head_rows) { return; }
    const bool is_key     = row >= head_rows;
    const std::int64_t r  = is_key ? row - head_rows : row;
    const std::int64_t t  = r / D::kQkHeads;
    const std::int64_t h  = r - t * D::kQkHeads;
    const std::uint32_t d = static_cast<std::uint32_t>(lane * 4);
    const gdn::RawQkLane raw = gdn::load_raw_qk_lane(
        conv_out + t * D::kConvChannels + (is_key ? D::kKeyDim : 0) + h * D::kHeadDim, d);
    const float scale = gdn::head_l2_scale(gdn::lane_sumsq(raw.value), lane);
    const __nv_bfloat162 lo = __floats2bfloat162_rn(raw.value[0] * scale, raw.value[1] * scale);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(raw.value[2] * scale, raw.value[3] * scale);
    __nv_bfloat16* dst      = (is_key ? kn : qn) + r * D::kHeadDim + d;
    *reinterpret_cast<uint2*>(dst) =
        make_uint2(*reinterpret_cast<const std::uint32_t*>(&lo),
                   *reinterpret_cast<const std::uint32_t*>(&hi));
}

// Stage 1 (Tensor-Core WY prepare), one CTA per (chunk, value head):
//   - Computes K @ K^T and Q @ K^T via mma.sync.aligned.m16n8k16 (FP32 accumulators).
//   - Solves exact FP32 unit lower-triangular (I + L) [U | W] = [beta*V | beta*exp(G)*K].
//   - Fits <= 49 KiB SMEM (2 CTAs/SM on sm_86).
struct PrepareSmem {
    __nv_bfloat16 Ks[kBT * kD];   // 16 KiB (swz128)
    __nv_bfloat16 Qs[kBT * kD];   // 16 KiB (swz128)
    float L[kBT * kBT];           // 16 KiB
    float G[kBT];                 // 256 B
    float Bt[kBT];                // 256 B
    float BtEg[kBT];              // 256 B
};
static_assert(sizeof(PrepareSmem) <= 50176);

template <int TP>
__global__ void __launch_bounds__(kPrepareThreads, 2)
    chunk_prepare_kernel(const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
                         const float* __restrict__ beta, ChunkBuffers ws) {
    using D = gdn_dims::Sharded<TP>;
    extern __shared__ __align__(128) std::uint8_t raw_smem[];
    auto* sm = reinterpret_cast<PrepareSmem*>(raw_smem);

    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int group       = lane >> 2;
    const int tid4        = lane & 3;
    const int chunk       = static_cast<int>(blockIdx.x);
    const int h           = static_cast<int>(blockIdx.y);
    const int qh          = h / (D::kValueHeads / D::kQkHeads);
    const std::int64_t t0 = static_cast<std::int64_t>(chunk) * kBT;

    // 1. Load K[64][128] and Q[64][128] into swizzled BF16 SMEM via cp.async (4 loads/thread each).
    const __nv_bfloat16* kn_base = ws.kn + (t0 * D::kQkHeads + qh) * kD;
    const __nv_bfloat16* qn_base = ws.qn + (t0 * D::kQkHeads + qh) * kD;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * kPrepareThreads;
        const int r   = idx >> 4;
        const int c8  = idx & 15;
        const int off = swz128(r, c8);
        cp_async16(sm->Ks + off, kn_base + static_cast<std::int64_t>(r) * D::kKeyDim + c8 * 8);
        cp_async16(sm->Qs + off, qn_base + static_cast<std::int64_t>(r) * D::kKeyDim + c8 * 8);
    }
    cp_commit();
    if (tid < kBT) {
        sm->Bt[tid] = beta[(t0 + tid) * D::kValueHeads + h];
        sm->G[tid]  = g[(t0 + tid) * D::kValueHeads + h];
    }
    __syncthreads();

    // 2. Warp-0 inclusive prefix sum over G[0..63].
    if (tid < 32) {
        float v0 = sm->G[tid];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float up = __shfl_up_sync(0xffffffffu, v0, off);
            if (tid >= off) v0 += up;
        }
        sm->G[tid]        = v0;
        const float carry = __shfl_sync(0xffffffffu, v0, 31);
        float v1          = sm->G[tid + 32];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float up = __shfl_up_sync(0xffffffffu, v1, off);
            if (tid >= off) v1 += up;
        }
        sm->G[tid + 32] = v1 + carry;
    }
    cp_wait<0>();
    __syncthreads();

    if (tid < kBT) {
        const float eg                          = expf(sm->G[tid]);
        sm->BtEg[tid]                           = sm->Bt[tid] * eg;
        ws.eg[(t0 + tid) * D::kValueHeads + h]  = eg;
        ws.ekd[(t0 + tid) * D::kValueHeads + h] = expf(sm->G[kBT - 1] - sm->G[tid]);
        if (tid == 0) { ws.dlast[chunk * D::kValueHeads + h] = expf(sm->G[kBT - 1]); }
    }

    // 3. Tensor-Core K @ K^T and Q @ K^T: 8 warps = 4 row-tiles (16 rows) x 2 col-tiles (32 cols).
    {
        const int wm = warp >> 1;  // 0..3 -> rows [wm*16 .. wm*16+15]
        const int wn = warp & 1;   // 0..1 -> cols [wn*32 .. wn*32+31]
        float kk[4][4] = {};
        float qk[4][4] = {};
#pragma unroll
        for (int k0 = 0; k0 < kD; k0 += 16) {
            const int c8 = (k0 >> 3) + (lane >> 4);
            unsigned ak[4], aq[4];
            ldmatrix_x4(ak[0], ak[1], ak[2], ak[3],
                        smem_addr(sm->Ks + swz128(wm * 16 + (lane & 15), c8)));
            ldmatrix_x4(aq[0], aq[1], aq[2], aq[3],
                        smem_addr(sm->Qs + swz128(wm * 16 + (lane & 15), c8)));
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                unsigned b00, b10, b01, b11;
                ldmatrix_x4(b00, b10, b01, b11,
                            smem_addr(sm->Ks + swz128(wn * 32 + ni * 16 + (lane & 15), c8)));
                mma_bf16(kk[2 * ni + 0], ak, b00, b01);
                mma_bf16(kk[2 * ni + 1], ak, b10, b11);
                mma_bf16(qk[2 * ni + 0], aq, b00, b01);
                mma_bf16(qk[2 * ni + 1], aq, b10, b11);
            }
        }

        __nv_bfloat16* const aqk =
            ws.aqk + (static_cast<std::int64_t>(chunk) * D::kValueHeads + h) * kBT * kBT;
        const int r0      = wm * 16 + group;
        const int r1      = r0 + 8;
        const float gr0   = sm->G[r0];
        const float gr1   = sm->G[r1];
        const float btr0  = sm->Bt[r0];
        const float btr1  = sm->Bt[r1];
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int c0     = wn * 32 + nj * 8 + 2 * tid4;
            const int c1     = c0 + 1;
            const float gc0  = sm->G[c0];
            const float gc1  = sm->G[c1];
            const float d00  = r0 >= c0 ? expf(gr0 - gc0) : 0.0f;
            const float d01  = r0 >= c1 ? expf(gr0 - gc1) : 0.0f;
            const float d10  = r1 >= c0 ? expf(gr1 - gc0) : 0.0f;
            const float d11  = r1 >= c1 ? expf(gr1 - gc1) : 0.0f;
            sm->L[r0 * kBT + c0] = r0 > c0 ? btr0 * kk[nj][0] * d00 : 0.0f;
            sm->L[r0 * kBT + c1] = r0 > c1 ? btr0 * kk[nj][1] * d01 : 0.0f;
            sm->L[r1 * kBT + c0] = r1 > c0 ? btr1 * kk[nj][2] * d10 : 0.0f;
            sm->L[r1 * kBT + c1] = r1 > c1 ? btr1 * kk[nj][3] * d11 : 0.0f;
            *reinterpret_cast<__nv_bfloat162*>(aqk + r0 * kBT + c0) =
                __floats2bfloat162_rn(r0 >= c0 ? qk[nj][0] * d00 : 0.0f,
                                      r0 >= c1 ? qk[nj][1] * d01 : 0.0f);
            *reinterpret_cast<__nv_bfloat162*>(aqk + r1 * kBT + c0) =
                __floats2bfloat162_rn(r1 >= c0 ? qk[nj][2] * d10 : 0.0f,
                                      r1 >= c1 ? qk[nj][3] * d11 : 0.0f);
        }
    }
    __syncthreads();

    // 4. Exact FP32 unit lower-triangular solve (I + L) [U | W] = [Bt*V | BtEg*K].
    const bool is_u = tid < kD;
    const int col   = tid & (kD - 1);
    const int col8  = col >> 3;
    const int colr  = col & 7;
    const __nv_bfloat16* vcol =
        v + t0 * D::kConvChannels + static_cast<std::int64_t>(h) * kD + col;
    float x[kBT];
#pragma unroll
    for (int i = 0; i < kBT; ++i) {
        float rhs = is_u ? sm->Bt[i] * __bfloat162float(
                                           vcol[static_cast<std::int64_t>(i) * D::kConvChannels])
                         : sm->BtEg[i] * __bfloat162float(sm->Ks[swz128(i, col8) + colr]);
#pragma unroll
        for (int j = 0; j < i; ++j) { rhs = fmaf(-sm->L[i * kBT + j], x[j], rhs); }
        x[i] = rhs;
    }
    __nv_bfloat16* const dst = (is_u ? ws.U : ws.W) + (t0 * D::kValueHeads + h) * kD + col;
#pragma unroll
    for (int i = 0; i < kBT; ++i) {
        dst[static_cast<std::int64_t>(i) * D::kValueDim] = __float2bfloat16_rn(x[i]);
    }
}

// Stage 2 (Tensor-Core Inter-Chunk State Scan), one CTA per (value head, 32-row V tile):
//   - Persistent FP32 state S[32][128] stays in registers across all chunks (32 floats/thread
//     across 4 warps = 128 threads, already in exact mma.m16n8k16 accumulator layout).
//   - Double-buffered cp.async s_buf[2][64][128] overlaps Q/K/next-W prefetch with Tensor-Core
//     Vn = U - W S^T, O = eg*(Q S^T) + Aqk Vn, and S = dl*S + (ekd*Vn)^T K.
//   - SMEM = 56.5 KiB (<= 101,376 B on sm_86).
struct ScanSmem {
    __nv_bfloat16 buf[2][kBT * kD];   // 32 KiB (swz128)
    __nv_bfloat16 S_bf16[kVTile * kD]; //  8 KiB (swz128)
    __nv_bfloat16 Aqk[kBT * kBT];     //  8 KiB (swz64)
    __nv_bfloat16 U[kBT * kVTile];    //  4 KiB (swz32)
    __nv_bfloat16 Vn[kBT * kVTile];   //  4 KiB (swz32)
    float eg[kBT];                    // 256 B
    float ekd[kBT];                   // 256 B
};
static_assert(sizeof(ScanSmem) <= 65536);

template <int TP>
__global__ void __launch_bounds__(kScanThreads, 1)
    chunk_scan_kernel(const float* __restrict__ state_in, float* __restrict__ state_out,
                      __nv_bfloat16* __restrict__ out, ChunkBuffers ws, int chunks) {
    using D = gdn_dims::Sharded<TP>;
    extern __shared__ __align__(128) std::uint8_t raw_smem[];
    auto* sm = reinterpret_cast<ScanSmem*>(raw_smem);

    const int tid                 = static_cast<int>(threadIdx.x);
    const int warp                = tid >> 5;
    const int lane                = tid & 31;
    const int group               = lane >> 2;
    const int tid4                = lane & 3;
    const int h                   = static_cast<int>(blockIdx.x);
    const int qh                  = h / (D::kValueHeads / D::kQkHeads);
    const int v0                  = static_cast<int>(blockIdx.y) * kVTile;
    const std::int64_t state_base = (static_cast<std::int64_t>(h) * kD + v0) * kD;

    // Each of the 4 warps owns a 16x64 FP32 sub-tile of S[32][128]:
    //   v_half = warp >> 1 (0..1), k_half = warp & 1 (0..1), 8 N=8 MMA tiles -> 32 floats/lane.
    const int v_half = warp >> 1;
    const int k_half = warp & 1;
    const int sr0    = v_half * 16 + group;
    const int sr1    = sr0 + 8;
    float s_reg[8][4];

    auto sync_S_to_smem = [&]() {
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int col = k_half * 64 + ki * 8 + 2 * tid4;
            const int c8  = col >> 3;
            const int cr  = col & 7;
            *reinterpret_cast<__nv_bfloat162*>(sm->S_bf16 + swz128(sr0, c8) + cr) =
                __floats2bfloat162_rn(s_reg[ki][0], s_reg[ki][1]);
            *reinterpret_cast<__nv_bfloat162*>(sm->S_bf16 + swz128(sr1, c8) + cr) =
                __floats2bfloat162_rn(s_reg[ki][2], s_reg[ki][3]);
        }
    };

#pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
        const int col   = k_half * 64 + ki * 8 + 2 * tid4;
        const float2 p0 = *reinterpret_cast<const float2*>(state_in + state_base + sr0 * kD + col);
        const float2 p1 = *reinterpret_cast<const float2*>(state_in + state_base + sr1 * kD + col);
        s_reg[ki][0]    = p0.x;
        s_reg[ki][1]    = p0.y;
        s_reg[ki][2]    = p1.x;
        s_reg[ki][3]    = p1.y;
    }
    sync_S_to_smem();

    auto issue_128 = [&](__nv_bfloat16* dst, const __nv_bfloat16* src_base, std::int64_t row_ld) {
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * kScanThreads;
            const int r   = idx >> 4;
            const int c8  = idx & 15;
            cp_async16(dst + swz128(r, c8), src_base + static_cast<std::int64_t>(r) * row_ld + c8 * 8);
        }
    };
    auto issue_U = [&](std::int64_t t0) {
        const __nv_bfloat16* u_base = ws.U + (t0 * D::kValueHeads + h) * kD + v0;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * kScanThreads;
            const int r   = idx >> 2;
            const int c8  = idx & 3;
            cp_async16(sm->U + swz32(r, c8),
                       u_base + static_cast<std::int64_t>(r) * D::kValueDim + c8 * 8);
        }
    };
    auto issue_Aqk = [&](int c) {
        const __nv_bfloat16* a_base =
            ws.aqk + (static_cast<std::int64_t>(c) * D::kValueHeads + h) * kBT * kBT;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * kScanThreads;
            const int r   = idx >> 3;
            const int c8  = idx & 7;
            cp_async16(sm->Aqk + swz64(r, c8), a_base + r * kBT + c8 * 8);
        }
    };

    // Prologue: prefetch chunk 0's W and U into slot 0.
    int cur = 0;
    issue_128(sm->buf[cur], ws.W + static_cast<std::int64_t>(h) * kD, D::kValueDim);
    issue_U(0);
    cp_commit();

    const int wr0 = warp * 16 + group;
    const int wr1 = wr0 + 8;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const std::int64_t t0 = static_cast<std::int64_t>(chunk) * kBT;
        const int nxt         = cur ^ 1;

        if (tid < kBT) {
            sm->eg[tid]  = ws.eg[(t0 + tid) * D::kValueHeads + h];
            sm->ekd[tid] = ws.ekd[(t0 + tid) * D::kValueHeads + h];
        }
        const float dl = ws.dlast[chunk * D::kValueHeads + h];

        // Prefetch chunk's Q into buf[nxt] and Aqk into sm->Aqk while waiting on W & U.
        issue_128(sm->buf[nxt], ws.qn + (t0 * D::kQkHeads + qh) * kD, D::kKeyDim);
        issue_Aqk(chunk);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        // Step 1: Vn = U - W @ S^T  ([64x128] x [128x32] -> [64x32])
        {
            float ws_acc[4][4] = {};
#pragma unroll
            for (int k0 = 0; k0 < kD; k0 += 16) {
                const int c8 = (k0 >> 3) + (lane >> 4);
                unsigned aw[4];
                ldmatrix_x4(aw[0], aw[1], aw[2], aw[3],
                            smem_addr(sm->buf[cur] + swz128(warp * 16 + (lane & 15), c8)));
#pragma unroll
                for (int vi = 0; vi < 2; ++vi) {
                    unsigned b00, b10, b01, b11;
                    ldmatrix_x4(b00, b10, b01, b11,
                                smem_addr(sm->S_bf16 + swz128(vi * 16 + (lane & 15), c8)));
                    mma_bf16(ws_acc[2 * vi + 0], aw, b00, b01);
                    mma_bf16(ws_acc[2 * vi + 1], aw, b10, b11);
                }
            }
#pragma unroll
            for (int vi = 0; vi < 4; ++vi) {
                const int cr  = 2 * tid4;
                const int o0  = swz32(wr0, vi) + cr;
                const int o1  = swz32(wr1, vi) + cr;
                const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sm->U + o0));
                const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sm->U + o1));
                *reinterpret_cast<__nv_bfloat162*>(sm->Vn + o0) =
                    __floats2bfloat162_rn(u0.x - ws_acc[vi][0], u0.y - ws_acc[vi][1]);
                *reinterpret_cast<__nv_bfloat162*>(sm->Vn + o1) =
                    __floats2bfloat162_rn(u1.x - ws_acc[vi][2], u1.y - ws_acc[vi][3]);
            }
        }
        __syncthreads();

        // Prefetch chunk's K into buf[cur] while waiting on Q & Aqk.
        issue_128(sm->buf[cur], ws.kn + (t0 * D::kQkHeads + qh) * kD, D::kKeyDim);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        // Step 2: O = (eg * (Q @ S^T) + Aqk @ Vn) * kOutputScale  ([64x32])
        {
            float o_acc[4][4] = {};
#pragma unroll
            for (int k0 = 0; k0 < kD; k0 += 16) {
                const int c8 = (k0 >> 3) + (lane >> 4);
                unsigned aq[4];
                ldmatrix_x4(aq[0], aq[1], aq[2], aq[3],
                            smem_addr(sm->buf[nxt] + swz128(warp * 16 + (lane & 15), c8)));
#pragma unroll
                for (int vi = 0; vi < 2; ++vi) {
                    unsigned b00, b10, b01, b11;
                    ldmatrix_x4(b00, b10, b01, b11,
                                smem_addr(sm->S_bf16 + swz128(vi * 16 + (lane & 15), c8)));
                    mma_bf16(o_acc[2 * vi + 0], aq, b00, b01);
                    mma_bf16(o_acc[2 * vi + 1], aq, b10, b11);
                }
            }
            const float eg0 = sm->eg[wr0];
            const float eg1 = sm->eg[wr1];
#pragma unroll
            for (int vi = 0; vi < 4; ++vi) {
                o_acc[vi][0] *= eg0;
                o_acc[vi][1] *= eg0;
                o_acc[vi][2] *= eg1;
                o_acc[vi][3] *= eg1;
            }
#pragma unroll
            for (int t_k = 0; t_k < kBT; t_k += 16) {
                unsigned aa[4];
                ldmatrix_x4(aa[0], aa[1], aa[2], aa[3],
                            smem_addr(sm->Aqk + swz64(warp * 16 + (lane & 15),
                                                      (t_k >> 3) + (lane >> 4))));
#pragma unroll
                for (int vi = 0; vi < 2; ++vi) {
                    unsigned b00, b01, b10, b11;
                    ldmatrix_x4_trans(
                        b00, b01, b10, b11,
                        smem_addr(sm->Vn + swz32(t_k + (lane & 15), vi * 2 + (lane >> 4))));
                    mma_bf16(o_acc[2 * vi + 0], aa, b00, b01);
                    mma_bf16(o_acc[2 * vi + 1], aa, b10, b11);
                }
            }
            const std::int64_t out_row0 =
                (t0 + wr0) * D::kValueDim + static_cast<std::int64_t>(h) * kD + v0;
            const std::int64_t out_row1 =
                (t0 + wr1) * D::kValueDim + static_cast<std::int64_t>(h) * kD + v0;
#pragma unroll
            for (int vi = 0; vi < 4; ++vi) {
                const int col = vi * 8 + 2 * tid4;
                *reinterpret_cast<__nv_bfloat162*>(out + out_row0 + col) =
                    __floats2bfloat162_rn(o_acc[vi][0] * gdn::kOutputScale,
                                          o_acc[vi][1] * gdn::kOutputScale);
                *reinterpret_cast<__nv_bfloat162*>(out + out_row1 + col) =
                    __floats2bfloat162_rn(o_acc[vi][2] * gdn::kOutputScale,
                                          o_acc[vi][3] * gdn::kOutputScale);
            }
        }
        __syncthreads();

        // Scale Vn in-place by ekd[t] (2048 BF16s = 8 bf16x2 pairs/thread -> 4x less work than K).
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int p   = tid + it * kScanThreads;  // 0..1023 bf16x2 pairs
            const int r   = p >> 4;                   // 0..63
            const int c2  = p & 15;                   // 0..15 pairs
            const int off = swz32(r, c2 >> 2) + ((c2 & 3) << 1);
            const float s = sm->ekd[r];
            const float2 f =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sm->Vn + off));
            *reinterpret_cast<__nv_bfloat162*>(sm->Vn + off) =
                __floats2bfloat162_rn(f.x * s, f.y * s);
        }

        // Prefetch next chunk's W into buf[nxt] and U into sm->U while updating S.
        if (chunk + 1 < chunks) {
            const std::int64_t t1 = t0 + kBT;
            issue_128(sm->buf[nxt], ws.W + (t1 * D::kValueHeads + h) * kD, D::kValueDim);
            issue_U(t1);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        // Step 3: S = dl * S + (ekd * Vn)^T @ K  ([32x64] x [64x128] -> [32x128], FP32 state)
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            s_reg[ki][0] *= dl;
            s_reg[ki][1] *= dl;
            s_reg[ki][2] *= dl;
            s_reg[ki][3] *= dl;
        }
#pragma unroll
        for (int t_k = 0; t_k < kBT; t_k += 16) {
            unsigned av[4];
            ldmatrix_x4_trans(
                av[0], av[1], av[2], av[3],
                smem_addr(sm->Vn + swz32(t_k + ((lane >> 4) << 3) + (lane & 7),
                                         v_half * 2 + ((lane >> 3) & 1))));
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                unsigned b00, b01, b10, b11;
                ldmatrix_x4_trans(
                    b00, b01, b10, b11,
                    smem_addr(sm->buf[cur] +
                              swz128(t_k + (lane & 15), k_half * 8 + ki * 2 + (lane >> 4))));
                mma_bf16(s_reg[2 * ki + 0], av, b00, b01);
                mma_bf16(s_reg[2 * ki + 1], av, b10, b11);
            }
        }

        if (chunk + 1 < chunks) {
            sync_S_to_smem();
            cur = nxt;
            __syncthreads();
        }
    }

    // Store final persistent FP32 state directly from registers.
#pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
        const int col = k_half * 64 + ki * 8 + 2 * tid4;
        *reinterpret_cast<float2*>(state_out + state_base + sr0 * kD + col) =
            make_float2(s_reg[ki][0], s_reg[ki][1]);
        *reinterpret_cast<float2*>(state_out + state_base + sr1 * kD + col) =
            make_float2(s_reg[ki][2], s_reg[ki][3]);
    }
}

template <int TP>
void launch_prefill(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                    const float* state_in, float* state_out, __nv_bfloat16* core,
                    std::int32_t tokens, void* workspace, std::size_t workspace_bytes,
                    cudaStream_t stream) {
    using D                    = gdn_dims::Sharded<TP>;
    const PrefillLayout layout = plan_prefill_tp<TP>(tokens);
    const std::int32_t full    = tokens / D::kChunk * D::kChunk;
    const std::int32_t tail    = tokens - full;

    if (full > 0) {
        require(workspace_bytes >= layout.total, "workspace too small");
        ChunkBuffers ws{};
        ws.qn    = static_cast<__nv_bfloat16*>(layout.qn.bind(workspace, workspace_bytes));
        ws.kn    = static_cast<__nv_bfloat16*>(layout.kn.bind(workspace, workspace_bytes));
        ws.U     = static_cast<__nv_bfloat16*>(layout.U.bind(workspace, workspace_bytes));
        ws.W     = static_cast<__nv_bfloat16*>(layout.W.bind(workspace, workspace_bytes));
        ws.aqk   = static_cast<__nv_bfloat16*>(layout.aqk.bind(workspace, workspace_bytes));
        ws.eg    = static_cast<float*>(layout.eg.bind(workspace, workspace_bytes));
        ws.ekd   = static_cast<float*>(layout.ekd.bind(workspace, workspace_bytes));
        ws.dlast = static_cast<float*>(layout.dlast.bind(workspace, workspace_bytes));
        const int chunks = full / D::kChunk;

        const std::int64_t head_rows = static_cast<std::int64_t>(full) * D::kQkHeads;
        l2norm_qk_kernel<TP><<<static_cast<unsigned>((2 * head_rows + 7) / 8), 256, 0, stream>>>(
            conv_out, ws.qn, ws.kn, head_rows);
        CUDA_CHECK(cudaGetLastError());

        constexpr int prepare_smem = static_cast<int>(sizeof(PrepareSmem));
        constexpr int scan_smem    = static_cast<int>(sizeof(ScanSmem));
        static std::atomic<bool> attr_set[16]{};
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        if (dev < 0 || dev >= 16 || !attr_set[dev].load(std::memory_order_acquire)) {
            CUDA_CHECK(cudaFuncSetAttribute(
                chunk_prepare_kernel<TP>, cudaFuncAttributeMaxDynamicSharedMemorySize, prepare_smem));
            CUDA_CHECK(cudaFuncSetAttribute(chunk_prepare_kernel<TP>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutMaxShared));
            CUDA_CHECK(cudaFuncSetAttribute(
                chunk_scan_kernel<TP>, cudaFuncAttributeMaxDynamicSharedMemorySize, scan_smem));
            CUDA_CHECK(cudaFuncSetAttribute(chunk_scan_kernel<TP>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutMaxShared));
            if (dev >= 0 && dev < 16) attr_set[dev].store(true, std::memory_order_release);
        }
        chunk_prepare_kernel<TP>
            <<<dim3(chunks, D::kValueHeads), kPrepareThreads, prepare_smem, stream>>>(
                conv_out + 2 * D::kKeyDim, g, beta, ws);
        CUDA_CHECK(cudaGetLastError());

        chunk_scan_kernel<TP>
            <<<dim3(D::kValueHeads, D::kHeadDim / kVTile), kScanThreads, scan_smem, stream>>>(
                state_in, state_out, core, ws, chunks);
        CUDA_CHECK(cudaGetLastError());
    }

    if (tail > 0) {
        gdn::DirectParams p{};
        const __nv_bfloat16* rows = conv_out + static_cast<std::int64_t>(full) * D::kConvChannels;
        p.q           = rows;
        p.k           = rows + D::kKeyDim;
        p.qk_ld       = D::kConvChannels;
        p.v           = rows + 2 * D::kKeyDim;
        p.v_ld        = D::kConvChannels;
        p.g           = g + static_cast<std::int64_t>(full) * D::kValueHeads;
        p.beta        = beta + static_cast<std::int64_t>(full) * D::kValueHeads;
        p.state_read  = full > 0 ? state_out : state_in;
        p.state_write = state_out;
        p.out         = core + static_cast<std::int64_t>(full) * D::kValueDim;
        p.width       = tail;
        gdn::gdn_direct_kernel<TP><<<dim3(D::kValueHeads, 1, D::kHeadDim / gdn::kBlockDv),
                                     dim3(kWarpSize, gdn::kNumWarps), 0, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

std::size_t gdn_prefill_workspace_bytes(std::int32_t tokens, std::int32_t tp) {
    require(tp == 1 || tp == 2, "tp must be 1 or 2");
    require(tokens >= 1, "tokens must be positive");
    return tp == 1 ? plan_prefill_tp<1>(tokens).total : plan_prefill_tp<2>(tokens).total;
}

void gdn_prefill(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                 const float* state_in, float* state_out, __nv_bfloat16* core,
                 std::int32_t tokens, void* workspace, std::size_t workspace_bytes,
                 cudaStream_t stream, std::int32_t tp) {
    require(tp == 1 || tp == 2, "tp must be 1 or 2");
    require(tokens >= 1, "tokens must be positive");
    require(aligned(conv_out, 16) && aligned(g, 4) && aligned(beta, 4) && aligned(state_in, 16) &&
                aligned(state_out, 16) && aligned(core, 16),
            "invalid tensor pointer");
    if (tp == 1) {
        launch_prefill<1>(conv_out, g, beta, state_in, state_out, core, tokens, workspace,
                          workspace_bytes, stream);
    } else {
        launch_prefill<2>(conv_out, g, beta, state_in, state_out, core, tokens, workspace,
                          workspace_bytes, stream);
    }
}

} // namespace qwengine::kernels
