// GPU-resident INT4/INT5 (compressed-tensors pack-quantized) MoE decode/verify kernels for
// Qwen4-35B-A3B (H=2048, I=512, E=256, TOPK=8, M=1..16, TP=1/TP=2).
//
// Weight format (produced on GPU at startup by repack_ct_int_experts):
//   w_lo4:   [E][N][K/2]   low 4 bits in Marlin nibble order [e0,e2,e4,e6, e1,e3,e5,e7]
//   w_hi1:   [E][N][K/32]  high 5th bit (INT5 only; low16 = even elements, high16 = odd)
//   w_scale: [E][N][K/G]   BF16 group scale
//   w_zp:    [E][N][K/G]   u8 unsigned zero-point in [0..31]
//
// Arithmetic:
//   - Integer (u - zp_u) in [-31, +31] is decoded bit-exact via magic bias + single hsub2:
//       Ampere (sm_80/86): FP16 bias 0x6400 (1024.0h) -> mma.f32.f16.f16.f32
//       Hopper/Blackwell (sm_90+): BF16 bias 0x4300 (128.0bf) -> mma.f32.bf16.bf16.f32
//   - Because all 4 lanes in a warp iteration belong to the same quantization group (128 cols for
//     g128, 64 cols for g64), BF16 scale is hoisted out of the MMA loop and applied once in FP32.

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace qwengine::kernels {
namespace {

constexpr int H      = dims::kHidden;          // 2048
constexpr int I_FULL = dims::kExpertInter;     // 512
constexpr int E      = dims::kExperts;         // 256
constexpr int TOPK   = dims::kTopK;            // 8
constexpr int MAXM   = dims::kMaxStepTokens;   // 16
constexpr int TILE   = 16;                     // weight rows per block
constexpr int UP_WARPS = 4;
constexpr int DOWN_PAR = 4;

static_assert(H == 2048 && I_FULL == 512 && E == 256 && TOPK == 8 && MAXM == 16);

constexpr l2::Evict WEIGHT_L2 = l2::Evict::first;

__device__ __forceinline__ uint4 ld_stream_u4(const void* p, std::uint64_t pol) {
    uint4 v;
    if constexpr (l2::hinted<WEIGHT_L2>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
    }
    return v;
}

__device__ __forceinline__ uint2 ld_stream_u2(const void* p, std::uint64_t pol) {
    uint2 v;
    if constexpr (l2::hinted<WEIGHT_L2>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(p));
    }
    return v;
}

__device__ __forceinline__ std::uint32_t ld_stream_u32(const void* p, std::uint64_t pol) {
    std::uint32_t v;
    if constexpr (l2::hinted<WEIGHT_L2>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                     : "=r"(v)
                     : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    }
    return v;
}

__device__ __forceinline__ float ld_bf16_f32(const __nv_bfloat16* p) {
    std::uint16_t bits;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(bits) : "l"(p));
    return __uint_as_float(static_cast<std::uint32_t>(bits) << 16);
}

__device__ __forceinline__ std::uint32_t ld_u8(const std::uint8_t* p) {
    std::uint16_t v;
    asm volatile("ld.global.nc.u8 %0, [%1];" : "=h"(v) : "l"(p));
    return static_cast<std::uint32_t>(v);
}

__device__ __forceinline__ uint4 ld_dep(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ int ld_dep(const int* p) {
    int v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float ld_dep(const float* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ std::uint64_t slot_mask(int e, int lo, int hi) {
    const std::uint32_t m0 = __ballot_sync(0xffffffffu, lo == e);
    const std::uint32_t m1 = __ballot_sync(0xffffffffu, hi == e);
    return std::uint64_t(m0) | (std::uint64_t(m1) << 32);
}

__device__ __forceinline__ void mma_int16(float (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                          std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                          std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ std::uint32_t make_zp_bias(std::uint32_t zp_u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    return 0x64006400u + zp_u * 0x00010001u;  // (1024.0h + zp, 1024.0h + zp)
#else
    return 0x43004300u + zp_u * 0x00010001u;  // (128.0bf + zp, 128.0bf + zp)
#endif
}

// Decodes pair (2*p, 2*p+1) from Marlin-ordered lo4 word (shifted by 4*k) and optional hi1 bit.
template <int Bits>
__device__ __forceinline__ std::uint32_t decode_int_pair(std::uint32_t lo4_shifted,
                                                         std::uint32_t hi1, int p,
                                                         std::uint32_t zp_bias) {
    std::uint32_t u = lo4_shifted & 0x000F000Fu;
    if constexpr (Bits == 5) {
        u |= ((hi1 >> p) & 0x00010001u) << 4;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    const std::uint32_t biased = u | 0x64006400u;
    const __half2 diff =
        __hsub2(*reinterpret_cast<const __half2*>(&biased),
                *reinterpret_cast<const __half2*>(&zp_bias));
    return *reinterpret_cast<const std::uint32_t*>(&diff);
#else
    const std::uint32_t biased = u | 0x43004300u;
    const __nv_bfloat162 diff =
        __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&biased),
                *reinterpret_cast<const __nv_bfloat162*>(&zp_bias));
    return *reinterpret_cast<const std::uint32_t*>(&diff);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
__device__ __forceinline__ std::uint32_t bf16x2_to_f16x2_clamped(std::uint32_t u) {
    const float f0 = fminf(fmaxf(__uint_as_float(u << 16), -65504.0f), 65504.0f);
    const float f1 = fminf(fmaxf(__uint_as_float(u & 0xffff0000u), -65504.0f), 65504.0f);
    const __half2 h = __float22half2_rn(make_float2(f0, f1));
    return *reinterpret_cast<const std::uint32_t*>(&h);
}
#endif

// Chunk for one lane: GroupSize=128 -> 32 weights/lane (4 u32 words); GroupSize=64 -> 16 weights/lane (2 u32 words).
template <int Bits, int GroupSize>
struct IntChunk {
    static constexpr int kWords = GroupSize / 32;  // 4 for g128, 2 for g64
    std::uint32_t q[kWords];
    std::uint32_t hi1;
    float s;
    std::uint32_t zp_bias;
};

template <int Bits, int GroupSize>
__device__ __forceinline__ IntChunk<Bits, GroupSize> load_int_chunk(
    const std::uint8_t* lo4_row, const std::uint32_t* hi1_row, const __nv_bfloat16* s_row,
    const std::uint8_t* zp_row, int grp, int t, std::uint64_t pol) {
    IntChunk<Bits, GroupSize> ch;
    const int sub_c = 4 * grp + t;
    if constexpr (GroupSize == 128) {
        const uint4 v = ld_stream_u4(lo4_row + 16 * sub_c, pol);
        ch.q[0] = v.x;
        ch.q[1] = v.y;
        ch.q[2] = v.z;
        ch.q[3] = v.w;
        if constexpr (Bits == 5) {
            ch.hi1 = ld_stream_u32(hi1_row + sub_c, pol);
        } else {
            ch.hi1 = 0u;
        }
    } else {
        // GroupSize == 64 (INT4 only): 16 weights = 8 bytes per lane, 4 lanes = 64 weights = 1 group.
        const uint2 v = ld_stream_u2(lo4_row + 8 * sub_c, pol);
        ch.q[0] = v.x;
        ch.q[1] = v.y;
        ch.hi1  = 0u;
    }
    ch.s       = ld_bf16_f32(s_row + grp);
    ch.zp_bias = make_zp_bias(ld_u8(zp_row + grp));
    return ch;
}

template <int GroupSize, bool ConvertBf16ToFp16>
__device__ __forceinline__ void load_x_int(std::uint32_t (&x)[GroupSize / 8],
                                           const __nv_bfloat16* xrow, int grp, int t) {
    constexpr int kElems = GroupSize / 4;       // 32 for g128, 16 for g64
    constexpr int kVec4  = kElems / 8;          // 4 for g128, 2 for g64
    const int sub_c      = 4 * grp + t;
    if (xrow != nullptr) {
        const std::uint8_t* xp = reinterpret_cast<const std::uint8_t*>(xrow + kElems * sub_c);
#pragma unroll
        for (int v = 0; v < kVec4; ++v) {
            const uint4 q = ld_dep(xp + 16 * v);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
            if constexpr (ConvertBf16ToFp16) {
                x[4 * v + 0] = bf16x2_to_f16x2_clamped(q.x);
                x[4 * v + 1] = bf16x2_to_f16x2_clamped(q.y);
                x[4 * v + 2] = bf16x2_to_f16x2_clamped(q.z);
                x[4 * v + 3] = bf16x2_to_f16x2_clamped(q.w);
            } else {
                x[4 * v + 0] = q.x;
                x[4 * v + 1] = q.y;
                x[4 * v + 2] = q.z;
                x[4 * v + 3] = q.w;
            }
#else
            (void)ConvertBf16ToFp16;
            x[4 * v + 0] = q.x;
            x[4 * v + 1] = q.y;
            x[4 * v + 2] = q.z;
            x[4 * v + 3] = q.w;
#endif
        }
    } else {
#pragma unroll
        for (int v = 0; v < GroupSize / 8; ++v) x[v] = 0u;
    }
}

template <int Bits, int GroupSize>
__device__ __forceinline__ void mma_int_frag(const IntChunk<Bits, GroupSize>& r0,
                                             const IntChunk<Bits, GroupSize>& r1,
                                             const std::uint32_t (&x)[GroupSize / 8],
                                             float (&d)[4]) {
    constexpr int kWords = GroupSize / 32;  // 4 for g128, 2 for g64
    float dt[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < kWords; ++w) {
        const std::uint32_t q0 = r0.q[w];
        const std::uint32_t q1 = r1.q[w];
        {
            const std::uint32_t a0 = decode_int_pair<Bits>(q0, r0.hi1, 4 * w + 0, r0.zp_bias);
            const std::uint32_t a1 = decode_int_pair<Bits>(q1, r1.hi1, 4 * w + 0, r1.zp_bias);
            const std::uint32_t a2 = decode_int_pair<Bits>(q0 >> 4, r0.hi1, 4 * w + 1, r0.zp_bias);
            const std::uint32_t a3 = decode_int_pair<Bits>(q1 >> 4, r1.hi1, 4 * w + 1, r1.zp_bias);
            mma_int16(dt, a0, a1, a2, a3, x[4 * w + 0], x[4 * w + 1]);
        }
        {
            const std::uint32_t a0 = decode_int_pair<Bits>(q0 >> 8, r0.hi1, 4 * w + 2, r0.zp_bias);
            const std::uint32_t a1 = decode_int_pair<Bits>(q1 >> 8, r1.hi1, 4 * w + 2, r1.zp_bias);
            const std::uint32_t a2 = decode_int_pair<Bits>(q0 >> 12, r0.hi1, 4 * w + 3, r0.zp_bias);
            const std::uint32_t a3 = decode_int_pair<Bits>(q1 >> 12, r1.hi1, 4 * w + 3, r1.zp_bias);
            mma_int16(dt, a0, a1, a2, a3, x[4 * w + 2], x[4 * w + 3]);
        }
    }
    d[0] = fmaf(dt[0], r0.s, d[0]);
    d[1] = fmaf(dt[1], r0.s, d[1]);
    d[2] = fmaf(dt[2], r1.s, d[2]);
    d[3] = fmaf(dt[3], r1.s, d[3]);
}

template <int Bits, int GroupSize>
__device__ __forceinline__ void mma_int_frag_pair(const IntChunk<Bits, GroupSize>& r0,
                                                  const IntChunk<Bits, GroupSize>& r1,
                                                  const std::uint32_t (&x0)[GroupSize / 8],
                                                  const std::uint32_t (&x1)[GroupSize / 8],
                                                  float (&d0)[4], float (&d1)[4]) {
    constexpr int kWords = GroupSize / 32;
    float dt0[4] = {0.f, 0.f, 0.f, 0.f};
    float dt1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < kWords; ++w) {
        const std::uint32_t q0 = r0.q[w];
        const std::uint32_t q1 = r1.q[w];
        {
            const std::uint32_t a0 = decode_int_pair<Bits>(q0, r0.hi1, 4 * w + 0, r0.zp_bias);
            const std::uint32_t a1 = decode_int_pair<Bits>(q1, r1.hi1, 4 * w + 0, r1.zp_bias);
            const std::uint32_t a2 = decode_int_pair<Bits>(q0 >> 4, r0.hi1, 4 * w + 1, r0.zp_bias);
            const std::uint32_t a3 = decode_int_pair<Bits>(q1 >> 4, r1.hi1, 4 * w + 1, r1.zp_bias);
            mma_int16(dt0, a0, a1, a2, a3, x0[4 * w + 0], x0[4 * w + 1]);
            mma_int16(dt1, a0, a1, a2, a3, x1[4 * w + 0], x1[4 * w + 1]);
        }
        {
            const std::uint32_t a0 = decode_int_pair<Bits>(q0 >> 8, r0.hi1, 4 * w + 2, r0.zp_bias);
            const std::uint32_t a1 = decode_int_pair<Bits>(q1 >> 8, r1.hi1, 4 * w + 2, r1.zp_bias);
            const std::uint32_t a2 = decode_int_pair<Bits>(q0 >> 12, r0.hi1, 4 * w + 3, r0.zp_bias);
            const std::uint32_t a3 = decode_int_pair<Bits>(q1 >> 12, r1.hi1, 4 * w + 3, r1.zp_bias);
            mma_int16(dt0, a0, a1, a2, a3, x0[4 * w + 2], x0[4 * w + 3]);
            mma_int16(dt1, a0, a1, a2, a3, x1[4 * w + 2], x1[4 * w + 3]);
        }
    }
    d0[0] = fmaf(dt0[0], r0.s, d0[0]);
    d0[1] = fmaf(dt0[1], r0.s, d0[1]);
    d0[2] = fmaf(dt0[2], r1.s, d0[2]);
    d0[3] = fmaf(dt0[3], r1.s, d0[3]);
    d1[0] = fmaf(dt1[0], r0.s, d1[0]);
    d1[1] = fmaf(dt1[1], r0.s, d1[1]);
    d1[2] = fmaf(dt1[2], r1.s, d1[2]);
    d1[3] = fmaf(dt1[3], r1.s, d1[3]);
}

__device__ __forceinline__ __nv_bfloat16 pack_act_int(float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    const __half h = __float2half_rn(fminf(fmaxf(val, -65504.0f), 65504.0f));
    return *reinterpret_cast<const __nv_bfloat16*>(&h);
#else
    return __float2bfloat16_rn(val);
#endif
}

// --------------------------------------------------------------------------------------- moe_up

template <int I, int Bits, int GroupSize>
__global__ void __launch_bounds__(UP_WARPS * 32, 4)
moe_int_up_decode_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ idx,
                         const std::uint8_t* __restrict__ w_lo4,
                         const std::uint32_t* __restrict__ w_hi1,
                         const __nv_bfloat16* __restrict__ w_scale,
                         const std::uint8_t* __restrict__ w_zp, int M,
                         __nv_bfloat16* __restrict__ out,
                         const std::int32_t* __restrict__ active_count) {
    constexpr int K        = H;
    constexpr int R        = 2 * I;
    constexpr int CB       = K / 2;
    constexpr int HB       = K / 32;
    constexpr int GB       = K / GroupSize;
    constexpr int UP_ITERS = GB / UP_WARPS;
    __shared__ float red[UP_WARPS][32][4];

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int tile   = blockIdx.x;
    const int slot   = blockIdx.y;
    const int nslots = M * TOPK;

    pdl_wait();
    pdl_trigger();
    if (active_count != nullptr && pdl_load_settled(active_count) == 0) return;
    const int lo = lane < nslots ? ld_dep(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? ld_dep(idx + lane + 32) : -1;
    const int e  = ld_dep(idx + slot);
    if (e < 0) return;
    const std::uint64_t mask = slot_mask(e, lo, hi);
    if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;

    const std::size_t row = static_cast<std::size_t>(e) * R + tile * TILE + g;
    const bool on         = g < M && ((mask >> (8 * g)) & 0xffu);
    const __nv_bfloat16* xrow = on ? x + static_cast<std::size_t>(g) * K : nullptr;

    const std::uint64_t wpol      = l2::policy<WEIGHT_L2>();
    const std::uint8_t* lo4_r0    = w_lo4 + row * CB;
    const std::uint8_t* lo4_r1    = lo4_r0 + 8 * CB;
    const std::uint32_t* hi1_r0   = (Bits == 5) ? (w_hi1 + row * HB) : nullptr;
    const std::uint32_t* hi1_r1   = (Bits == 5) ? (hi1_r0 + 8 * HB) : nullptr;
    const __nv_bfloat16* s_r0     = w_scale + row * GB;
    const __nv_bfloat16* s_r1     = s_r0 + 8 * GB;
    const std::uint8_t* zp_r0     = w_zp + row * GB;
    const std::uint8_t* zp_r1     = zp_r0 + 8 * GB;

    IntChunk<Bits, GroupSize> nr0 = load_int_chunk<Bits, GroupSize>(lo4_r0, hi1_r0, s_r0, zp_r0, warp, t, wpol);
    IntChunk<Bits, GroupSize> nr1 = load_int_chunk<Bits, GroupSize>(lo4_r1, hi1_r1, s_r1, zp_r1, warp, t, wpol);
    std::uint32_t nx[GroupSize / 8];
    load_x_int<GroupSize, true>(nx, xrow, warp, t);

    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int it = 0; it < UP_ITERS; ++it) {
        const IntChunk<Bits, GroupSize> cr0 = nr0;
        const IntChunk<Bits, GroupSize> cr1 = nr1;
        std::uint32_t cx[GroupSize / 8];
#pragma unroll
        for (int v = 0; v < GroupSize / 8; ++v) cx[v] = nx[v];
        if (it + 1 < UP_ITERS) {
            const int grp_n = warp + (it + 1) * UP_WARPS;
            nr0 = load_int_chunk<Bits, GroupSize>(lo4_r0, hi1_r0, s_r0, zp_r0, grp_n, t, wpol);
            nr1 = load_int_chunk<Bits, GroupSize>(lo4_r1, hi1_r1, s_r1, zp_r1, grp_n, t, wpol);
            load_x_int<GroupSize, true>(nx, xrow, grp_n, t);
        }
        mma_int_frag<Bits, GroupSize>(cr0, cr1, cx, d);
    }

#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();
    if (warp == 0) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ww = 0; ww < UP_WARPS; ++ww)
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
        const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
        const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
        const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
        const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
        if ((g & 1) == 0) {
            const int p0 = tile * (TILE / 2) + (g >> 1);
            const int p1 = p0 + 4;
            const int n0 = 2 * t;
            const int n1 = 2 * t + 1;
            std::uint32_t km0 = n0 < M ? std::uint32_t(mask >> (8 * n0)) & 0xffu : 0u;
            if (km0) {
                const __nv_bfloat16 a0 = pack_act_int((s[0] / (1.f + expf(-s[0]))) * u0);
                const __nv_bfloat16 a2 = pack_act_int((s[2] / (1.f + expf(-s[2]))) * u2);
                while (km0) {
                    const int k            = __ffs(km0) - 1;
                    km0                   &= km0 - 1;
                    const std::size_t base = (static_cast<std::size_t>(n0) * TOPK + k) * I;
                    out[base + p0]         = a0;
                    out[base + p1]         = a2;
                }
            }
            std::uint32_t km1 = n1 < M ? std::uint32_t(mask >> (8 * n1)) & 0xffu : 0u;
            if (km1) {
                const __nv_bfloat16 a1 = pack_act_int((s[1] / (1.f + expf(-s[1]))) * u1);
                const __nv_bfloat16 a3 = pack_act_int((s[3] / (1.f + expf(-s[3]))) * u3);
                while (km1) {
                    const int k            = __ffs(km1) - 1;
                    km1                   &= km1 - 1;
                    const std::size_t base = (static_cast<std::size_t>(n1) * TOPK + k) * I;
                    out[base + p0]         = a1;
                    out[base + p1]         = a3;
                }
            }
        }
    }
}

template <int I, int Bits, int GroupSize>
__global__ void __launch_bounds__(UP_WARPS * 32, 3)
moe_int_up_decode_kernel_16(const __nv_bfloat16* __restrict__ x, const int* __restrict__ idx,
                            const std::uint8_t* __restrict__ w_lo4,
                            const std::uint32_t* __restrict__ w_hi1,
                            const __nv_bfloat16* __restrict__ w_scale,
                            const std::uint8_t* __restrict__ w_zp, int M,
                            __nv_bfloat16* __restrict__ out,
                            const std::int32_t* __restrict__ active_count) {
    constexpr int K        = H;
    constexpr int R        = 2 * I;
    constexpr int CB       = K / 2;
    constexpr int HB       = K / 32;
    constexpr int GB       = K / GroupSize;
    constexpr int UP_ITERS = GB / UP_WARPS;
    __shared__ float red[UP_WARPS][32][8];

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int tile   = blockIdx.x;
    const int slot   = blockIdx.y;
    const int nslots = M * TOPK;

    pdl_wait();
    pdl_trigger();
    if (active_count != nullptr && pdl_load_settled(active_count) == 0) return;
    const int i0 = lane < nslots ? ld_dep(idx + lane) : -1;
    const int i1 = lane + 32 < nslots ? ld_dep(idx + lane + 32) : -1;
    const int i2 = lane + 64 < nslots ? ld_dep(idx + lane + 64) : -1;
    const int i3 = lane + 96 < nslots ? ld_dep(idx + lane + 96) : -1;
    const int e  = ld_dep(idx + slot);
    if (e < 0) return;
    const std::uint64_t mask_lo = slot_mask(e, i0, i1);
    const std::uint64_t mask_hi = slot_mask(e, i2, i3);
    const int first_slot = mask_lo ? (__ffsll(static_cast<long long>(mask_lo)) - 1)
                                   : (64 + __ffsll(static_cast<long long>(mask_hi)) - 1);
    if (first_slot != slot) return;

    const std::size_t row = static_cast<std::size_t>(e) * R + tile * TILE + g;
    const bool has_lo     = (mask_lo != 0);
    const bool has_hi     = (mask_hi != 0);
    const bool on_lo      = ((mask_lo >> (8 * g)) & 0xffu) != 0;
    const bool on_hi      = (g + 8 < M) && (((mask_hi >> (8 * g)) & 0xffu) != 0);
    const __nv_bfloat16* xrow_lo = on_lo ? x + static_cast<std::size_t>(g) * K : nullptr;
    const __nv_bfloat16* xrow_hi = on_hi ? x + static_cast<std::size_t>(g + 8) * K : nullptr;

    const std::uint64_t wpol      = l2::policy<WEIGHT_L2>();
    const std::uint8_t* lo4_r0    = w_lo4 + row * CB;
    const std::uint8_t* lo4_r1    = lo4_r0 + 8 * CB;
    const std::uint32_t* hi1_r0   = (Bits == 5) ? (w_hi1 + row * HB) : nullptr;
    const std::uint32_t* hi1_r1   = (Bits == 5) ? (hi1_r0 + 8 * HB) : nullptr;
    const __nv_bfloat16* s_r0     = w_scale + row * GB;
    const __nv_bfloat16* s_r1     = s_r0 + 8 * GB;
    const std::uint8_t* zp_r0     = w_zp + row * GB;
    const std::uint8_t* zp_r1     = zp_r0 + 8 * GB;

    IntChunk<Bits, GroupSize> nr0 = load_int_chunk<Bits, GroupSize>(lo4_r0, hi1_r0, s_r0, zp_r0, warp, t, wpol);
    IntChunk<Bits, GroupSize> nr1 = load_int_chunk<Bits, GroupSize>(lo4_r1, hi1_r1, s_r1, zp_r1, warp, t, wpol);

    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int it = 0; it < UP_ITERS; ++it) {
        const int grp                       = warp + it * UP_WARPS;
        const IntChunk<Bits, GroupSize> cr0 = nr0;
        const IntChunk<Bits, GroupSize> cr1 = nr1;
        if (it + 1 < UP_ITERS) {
            const int grp_n = warp + (it + 1) * UP_WARPS;
            nr0 = load_int_chunk<Bits, GroupSize>(lo4_r0, hi1_r0, s_r0, zp_r0, grp_n, t, wpol);
            nr1 = load_int_chunk<Bits, GroupSize>(lo4_r1, hi1_r1, s_r1, zp_r1, grp_n, t, wpol);
        }
        if (has_lo && has_hi) {
            std::uint32_t x0[GroupSize / 8], x1[GroupSize / 8];
            load_x_int<GroupSize, true>(x0, xrow_lo, grp, t);
            load_x_int<GroupSize, true>(x1, xrow_hi, grp, t);
            mma_int_frag_pair<Bits, GroupSize>(cr0, cr1, x0, x1, d0, d1);
        } else if (has_lo) {
            std::uint32_t x0[GroupSize / 8];
            load_x_int<GroupSize, true>(x0, xrow_lo, grp, t);
            mma_int_frag<Bits, GroupSize>(cr0, cr1, x0, d0);
        } else {
            std::uint32_t x1[GroupSize / 8];
            load_x_int<GroupSize, true>(x1, xrow_hi, grp, t);
            mma_int_frag<Bits, GroupSize>(cr0, cr1, x1, d1);
        }
    }

#pragma unroll
    for (int v = 0; v < 4; ++v) {
        red[warp][lane][v]     = d0[v];
        red[warp][lane][v + 4] = d1[v];
    }
    __syncthreads();
    if (warp == 0) {
        auto emit_half = [&](int half_off, std::uint64_t m, int tok_base) {
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ww = 0; ww < UP_WARPS; ++ww)
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][half_off + v];
            const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
            const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
            const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
            const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
            if ((g & 1) == 0) {
                const int p0 = tile * (TILE / 2) + (g >> 1);
                const int p1 = p0 + 4;
                const int n0 = tok_base + 2 * t;
                const int n1 = tok_base + 2 * t + 1;
                std::uint32_t km0 = n0 < M ? std::uint32_t(m >> (8 * (2 * t))) & 0xffu : 0u;
                if (km0) {
                    const __nv_bfloat16 a0 = pack_act_int((s[0] / (1.f + expf(-s[0]))) * u0);
                    const __nv_bfloat16 a2 = pack_act_int((s[2] / (1.f + expf(-s[2]))) * u2);
                    while (km0) {
                        const int k            = __ffs(km0) - 1;
                        km0                   &= km0 - 1;
                        const std::size_t base = (static_cast<std::size_t>(n0) * TOPK + k) * I;
                        out[base + p0]         = a0;
                        out[base + p1]         = a2;
                    }
                }
                std::uint32_t km1 = n1 < M ? std::uint32_t(m >> (8 * (2 * t + 1))) & 0xffu : 0u;
                if (km1) {
                    const __nv_bfloat16 a1 = pack_act_int((s[1] / (1.f + expf(-s[1]))) * u1);
                    const __nv_bfloat16 a3 = pack_act_int((s[3] / (1.f + expf(-s[3]))) * u3);
                    while (km1) {
                        const int k            = __ffs(km1) - 1;
                        km1                   &= km1 - 1;
                        const std::size_t base = (static_cast<std::size_t>(n1) * TOPK + k) * I;
                        out[base + p0]         = a1;
                        out[base + p1]         = a3;
                    }
                }
            }
        };
        if (has_lo) emit_half(0, mask_lo, 0);
        if (has_hi) emit_half(4, mask_hi, 8);
    }
}

// ------------------------------------------------------------------------------------- moe_down

template <int I, int MaxM, bool kPartialOut, typename TPartial, int Bits, int GroupSize>
__global__ void __launch_bounds__((I / 128) * DOWN_PAR * 32)
moe_int_down_combine_decode_kernel(const __nv_bfloat16* __restrict__ act,
                                   const int* __restrict__ idx, const float* __restrict__ wts,
                                   const std::uint8_t* __restrict__ w_lo4,
                                   const std::uint32_t* __restrict__ w_hi1,
                                   const __nv_bfloat16* __restrict__ w_scale,
                                   const std::uint8_t* __restrict__ w_zp, int M,
                                   const float* __restrict__ y_shared,
                                   const float* __restrict__ inj, float* __restrict__ X,
                                   TPartial* __restrict__ y_partial,
                                   const std::int32_t* __restrict__ active_count) {
    if (active_count != nullptr && pdl_load_settled(active_count) == 0) {
        pdl_wait();
        pdl_trigger();
        return;
    }
    constexpr int K           = I;
    constexpr int R           = H;
    constexpr int DOWN_GROUPS = I / 128;          // 4 (TP1) or 2 (TP2)
    constexpr int SUB_ITERS   = 128 / GroupSize;  // 1 (g128) or 2 (g64)
    constexpr int DOWN_WARPS  = DOWN_GROUPS * DOWN_PAR;
    constexpr int CB          = K / 2;
    constexpr int HB          = K / 32;
    constexpr int GB          = K / GroupSize;
    constexpr int kPartStages = 2;
    constexpr int kYbufStride = TILE + 2;
    __shared__ float part[kPartStages][DOWN_WARPS][32][4];
    __shared__ float ybuf[MaxM][TOPK][kYbufStride];
    __shared__ int uexp[TOPK * MaxM];
    __shared__ unsigned long long umask[TOPK * MaxM];
    __shared__ int nuniq;

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int tile   = blockIdx.x;
    const int nslots = M * TOPK;

    if (warp == 0) {
        const int lo = lane < nslots ? pdl_load_settled(idx + lane) : -1;
        const int hi = (MaxM > 4 && lane + 32 < nslots) ? pdl_load_settled(idx + lane + 32) : -1;
        std::uint64_t remaining = nslots == 64 ? ~0ull : ((1ull << nslots) - 1);
        int u = 0;
        for (; remaining; ) {
            const int s = __ffsll(static_cast<long long>(remaining)) - 1;
            const int e = __shfl_sync(0xffffffffu, s < 32 ? lo : hi, s & 31);
            const std::uint64_t mask = slot_mask(e, lo, hi);
            remaining &= ~mask;
            if (e < 0) continue;
            if (lane == 0) uexp[u] = e, umask[u] = mask;
            ++u;
        }
        if (lane == 0) nuniq = u;
    }
    __syncthreads();

    const int U        = nuniq;
    const int p        = warp / DOWN_GROUPS;
    const int grp_base = (warp % DOWN_GROUPS) * SUB_ITERS;
    auto xrow = [&](int u) -> const __nv_bfloat16* {
        const std::uint32_t kmask = g < M ? std::uint32_t(umask[u] >> (8 * g)) & 0xffu : 0u;
        return kmask ? act + (static_cast<std::size_t>(g) * TOPK + (__ffs(kmask) - 1)) * K
                     : nullptr;
    };
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();

    auto load_w_sub = [&](int u, int sub, IntChunk<Bits, GroupSize>& r0,
                          IntChunk<Bits, GroupSize>& r1) {
        const int e = uexp[u];
        const std::size_t row = static_cast<std::size_t>(e) * R + tile * TILE + g;
        const std::uint8_t* lo4_r0  = w_lo4 + row * CB;
        const std::uint32_t* hi1_r0 = (Bits == 5) ? (w_hi1 + row * HB) : nullptr;
        const __nv_bfloat16* s_r0   = w_scale + row * GB;
        const std::uint8_t* zp_r0   = w_zp + row * GB;
        const int grp               = grp_base + sub;
        r0 = load_int_chunk<Bits, GroupSize>(lo4_r0, hi1_r0, s_r0, zp_r0, grp, t, wpol);
        r1 = load_int_chunk<Bits, GroupSize>(lo4_r0 + 8 * CB,
                                             (Bits == 5) ? (hi1_r0 + 8 * HB) : nullptr,
                                             s_r0 + 8 * GB, zp_r0 + 8 * GB, grp, t, wpol);
    };

    IntChunk<Bits, GroupSize> nr0{}, nr1{};
    if (p < U) load_w_sub(p, 0, nr0, nr1);
    pdl_wait();
    pdl_trigger();

    float pre_ys = 0.f, pre_i0 = 0.f, pre_i1 = 0.f, pre_i2 = 0.f, pre_i3 = 0.f;
    float pre_x0 = 0.f, pre_x1 = 0.f, pre_x2 = 0.f, pre_x3 = 0.f;
    if (threadIdx.x < TILE * M) {
        const int r  = threadIdx.x & (TILE - 1);
        const int n  = threadIdx.x / TILE;
        const int ch = tile * TILE + r;
        if (y_shared != nullptr) {
            pre_ys = ld_dep(y_shared + static_cast<std::size_t>(n) * H + ch);
        }
        if constexpr (!kPartialOut) {
            const float* injp = inj + static_cast<std::size_t>(n) * 4;
            pre_i0 = ld_dep(injp + 0);
            pre_i1 = ld_dep(injp + 1);
            pre_i2 = ld_dep(injp + 2);
            pre_i3 = ld_dep(injp + 3);
            const float* xbase =
                pdl_coherent(X) + static_cast<std::size_t>(n) * dims::kStreamHidden + ch;
            pre_x0 = xbase[0 * H];
            pre_x1 = xbase[1 * H];
            pre_x2 = xbase[2 * H];
            pre_x3 = xbase[3 * H];
        }
    }

    int stage = 0;
#pragma unroll 1
    for (int base = 0; base < U; base += DOWN_PAR) {
        const int st = kPartStages > 1 ? stage : 0;
        const int u  = base + p;
        IntChunk<Bits, GroupSize> cr0 = nr0, cr1 = nr1;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        if (u < U) {
            const __nv_bfloat16* xr = xrow(u);
            if constexpr (SUB_ITERS == 1) {
                if (u + DOWN_PAR < U) load_w_sub(u + DOWN_PAR, 0, nr0, nr1);
                std::uint32_t cx[GroupSize / 8];
                load_x_int<GroupSize, false>(cx, xr, grp_base, t);
                mma_int_frag<Bits, GroupSize>(cr0, cr1, cx, d);
            } else {
                // g64: 2 sub-groups per 128-col warp slice.
                IntChunk<Bits, GroupSize> sr0{}, sr1{};
                load_w_sub(u, 1, sr0, sr1);
                std::uint32_t cx0[GroupSize / 8];
                load_x_int<GroupSize, false>(cx0, xr, grp_base + 0, t);
                mma_int_frag<Bits, GroupSize>(cr0, cr1, cx0, d);
                if (u + DOWN_PAR < U) load_w_sub(u + DOWN_PAR, 0, nr0, nr1);
                std::uint32_t cx1[GroupSize / 8];
                load_x_int<GroupSize, false>(cx1, xr, grp_base + 1, t);
                mma_int_frag<Bits, GroupSize>(sr0, sr1, cx1, d);
            }
        }
#pragma unroll
        for (int v = 0; v < 4; ++v) part[st][warp][lane][v] = d[v];
        __syncthreads();
        if (threadIdx.x < DOWN_PAR * 32 && base + (threadIdx.x >> 5) < U) {
            const int pp            = threadIdx.x >> 5;
            const int uu            = base + pp;
            const std::uint64_t um  = umask[uu];
            float s[4]              = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < DOWN_GROUPS; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[st][pp * DOWN_GROUPS + j][lane][v];
            const int n0 = 2 * t;
            const int n1 = 2 * t + 1;
            if (n0 < MaxM) {
                std::uint32_t km0 = std::uint32_t(um >> (8 * n0)) & 0xffu;
                while (km0) {
                    const int k        = __ffs(km0) - 1;
                    km0               &= km0 - 1;
                    ybuf[n0][k][g]     = s[0];
                    ybuf[n0][k][g + 8] = s[2];
                }
            }
            if (n1 < MaxM) {
                std::uint32_t km1 = std::uint32_t(um >> (8 * n1)) & 0xffu;
                while (km1) {
                    const int k        = __ffs(km1) - 1;
                    km1               &= km1 - 1;
                    ybuf[n1][k][g]     = s[1];
                    ybuf[n1][k][g + 8] = s[3];
                }
            }
        }
        stage ^= 1;
    }
    __syncthreads();

    if (threadIdx.x < TILE * M) {
        const int r  = threadIdx.x & (TILE - 1);
        const int n  = threadIdx.x / TILE;
        const int ch = tile * TILE + r;
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const int sl = n * TOPK + k;
            const float wk = ld_dep(wts + sl);
            if (wk != 0.f) acc = fmaf(wk, ybuf[n][k][r], acc);
        }
        if (y_shared != nullptr) acc += pre_ys;
        if constexpr (kPartialOut) {
            if constexpr (std::is_same_v<TPartial, float>) {
                y_partial[static_cast<std::size_t>(n) * H + ch] = acc;
            } else {
                y_partial[static_cast<std::size_t>(n) * H + ch] = __float2bfloat16_rn(acc);
            }
        } else {
            float* xbase = X + static_cast<std::size_t>(n) * dims::kStreamHidden + ch;
            xbase[0 * H] = fmaf(pre_i0, acc, pre_x0);
            xbase[1 * H] = fmaf(pre_i1, acc, pre_x1);
            xbase[2 * H] = fmaf(pre_i2, acc, pre_x2);
            xbase[3 * H] = fmaf(pre_i3, acc, pre_x3);
        }
    }
}

template <int I, bool kPartialOut, typename TPartial, int Bits, int GroupSize>
__global__ void __launch_bounds__((I / 128) * DOWN_PAR * 32)
moe_int_down_combine_decode_kernel_16(const __nv_bfloat16* __restrict__ act,
                                      const int* __restrict__ idx, const float* __restrict__ wts,
                                      const std::uint8_t* __restrict__ w_lo4,
                                      const std::uint32_t* __restrict__ w_hi1,
                                      const __nv_bfloat16* __restrict__ w_scale,
                                      const std::uint8_t* __restrict__ w_zp, int M,
                                      const float* __restrict__ y_shared,
                                      const float* __restrict__ inj, float* __restrict__ X,
                                      TPartial* __restrict__ y_partial,
                                      const std::int32_t* __restrict__ active_count) {
    if (active_count != nullptr && pdl_load_settled(active_count) == 0) {
        pdl_wait();
        pdl_trigger();
        return;
    }
    constexpr int K           = I;
    constexpr int R           = H;
    constexpr int DOWN_GROUPS = I / 128;
    constexpr int SUB_ITERS   = 128 / GroupSize;
    constexpr int DOWN_WARPS  = DOWN_GROUPS * DOWN_PAR;
    constexpr int CB          = K / 2;
    constexpr int HB          = K / 32;
    constexpr int GB          = K / GroupSize;
    constexpr int kPartStages = (I == 512) ? 1 : 2;
    constexpr int kYbufStride = TILE + 2;
    __shared__ float part[kPartStages][DOWN_WARPS][32][8];
    __shared__ float ybuf[16][TOPK][kYbufStride];
    __shared__ int uexp[TOPK * 16];
    __shared__ unsigned long long umask_lo[TOPK * 16];
    __shared__ unsigned long long umask_hi[TOPK * 16];
    __shared__ int nuniq;

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int tile   = blockIdx.x;
    const int nslots = M * TOPK;

    if (warp == 0) {
        const int i0 = lane < nslots ? pdl_load_settled(idx + lane) : -1;
        const int i1 = lane + 32 < nslots ? pdl_load_settled(idx + lane + 32) : -1;
        const int i2 = lane + 64 < nslots ? pdl_load_settled(idx + lane + 64) : -1;
        const int i3 = lane + 96 < nslots ? pdl_load_settled(idx + lane + 96) : -1;
        std::uint64_t rem_lo = ~0ull;
        std::uint64_t rem_hi = (nslots == 128) ? ~0ull : ((1ull << (nslots - 64)) - 1);
        int u = 0;
        for (; rem_lo || rem_hi; ) {
            int s, e;
            if (rem_lo) {
                s = __ffsll(static_cast<long long>(rem_lo)) - 1;
                e = __shfl_sync(0xffffffffu, s < 32 ? i0 : i1, s & 31);
            } else {
                s = __ffsll(static_cast<long long>(rem_hi)) - 1;
                e = __shfl_sync(0xffffffffu, s < 32 ? i2 : i3, s & 31);
            }
            const std::uint64_t mlo = slot_mask(e, i0, i1);
            const std::uint64_t mhi = slot_mask(e, i2, i3);
            rem_lo &= ~mlo;
            rem_hi &= ~mhi;
            if (e < 0) continue;
            if (lane == 0) uexp[u] = e, umask_lo[u] = mlo, umask_hi[u] = mhi;
            ++u;
        }
        if (lane == 0) nuniq = u;
    }
    __syncthreads();

    const int U        = nuniq;
    const int p        = warp / DOWN_GROUPS;
    const int grp_base = (warp % DOWN_GROUPS) * SUB_ITERS;
    auto xrow_lo = [&](int u) -> const __nv_bfloat16* {
        const std::uint32_t kmask = std::uint32_t(umask_lo[u] >> (8 * g)) & 0xffu;
        return kmask ? act + (static_cast<std::size_t>(g) * TOPK + (__ffs(kmask) - 1)) * K
                     : nullptr;
    };
    auto xrow_hi = [&](int u) -> const __nv_bfloat16* {
        const std::uint32_t kmask =
            (g + 8 < M) ? (std::uint32_t(umask_hi[u] >> (8 * g)) & 0xffu) : 0u;
        return kmask ? act + (static_cast<std::size_t>(g + 8) * TOPK + (__ffs(kmask) - 1)) * K
                     : nullptr;
    };
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();

    auto load_w_sub = [&](int u, int sub, IntChunk<Bits, GroupSize>& r0,
                          IntChunk<Bits, GroupSize>& r1) {
        const int e = uexp[u];
        const std::size_t row = static_cast<std::size_t>(e) * R + tile * TILE + g;
        const std::uint8_t* lo4_r0  = w_lo4 + row * CB;
        const std::uint32_t* hi1_r0 = (Bits == 5) ? (w_hi1 + row * HB) : nullptr;
        const __nv_bfloat16* s_r0   = w_scale + row * GB;
        const std::uint8_t* zp_r0   = w_zp + row * GB;
        const int grp               = grp_base + sub;
        r0 = load_int_chunk<Bits, GroupSize>(lo4_r0, hi1_r0, s_r0, zp_r0, grp, t, wpol);
        r1 = load_int_chunk<Bits, GroupSize>(lo4_r0 + 8 * CB,
                                             (Bits == 5) ? (hi1_r0 + 8 * HB) : nullptr,
                                             s_r0 + 8 * GB, zp_r0 + 8 * GB, grp, t, wpol);
    };

    IntChunk<Bits, GroupSize> nr0{}, nr1{};
    if (p < U) load_w_sub(p, 0, nr0, nr1);
    pdl_wait();
    pdl_trigger();

    float pre_ys = 0.f, pre_i0 = 0.f, pre_i1 = 0.f, pre_i2 = 0.f, pre_i3 = 0.f;
    float pre_x0 = 0.f, pre_x1 = 0.f, pre_x2 = 0.f, pre_x3 = 0.f;
    if (threadIdx.x < TILE * M) {
        const int r  = threadIdx.x & (TILE - 1);
        const int n  = threadIdx.x / TILE;
        const int ch = tile * TILE + r;
        if (y_shared != nullptr) {
            pre_ys = ld_dep(y_shared + static_cast<std::size_t>(n) * H + ch);
        }
        if constexpr (!kPartialOut) {
            const float* injp = inj + static_cast<std::size_t>(n) * 4;
            pre_i0 = ld_dep(injp + 0);
            pre_i1 = ld_dep(injp + 1);
            pre_i2 = ld_dep(injp + 2);
            pre_i3 = ld_dep(injp + 3);
            const float* xbase =
                pdl_coherent(X) + static_cast<std::size_t>(n) * dims::kStreamHidden + ch;
            pre_x0 = xbase[0 * H];
            pre_x1 = xbase[1 * H];
            pre_x2 = xbase[2 * H];
            pre_x3 = xbase[3 * H];
        }
    }

    int stage = 0;
#pragma unroll 1
    for (int base = 0; base < U; base += DOWN_PAR) {
        const int st = kPartStages > 1 ? stage : 0;
        const int u  = base + p;
        IntChunk<Bits, GroupSize> cr0 = nr0, cr1 = nr1;
        float d0[4] = {0.f, 0.f, 0.f, 0.f};
        float d1[4] = {0.f, 0.f, 0.f, 0.f};
        if (u < U) {
            const bool has_lo = (umask_lo[u] != 0);
            const bool has_hi = (umask_hi[u] != 0);
            const __nv_bfloat16* xlo = has_lo ? xrow_lo(u) : nullptr;
            const __nv_bfloat16* xhi = has_hi ? xrow_hi(u) : nullptr;
            auto run_sub = [&](const IntChunk<Bits, GroupSize>& a0,
                               const IntChunk<Bits, GroupSize>& a1, int grp) {
                if (has_lo && has_hi) {
                    std::uint32_t x0[GroupSize / 8], x1[GroupSize / 8];
                    load_x_int<GroupSize, false>(x0, xlo, grp, t);
                    load_x_int<GroupSize, false>(x1, xhi, grp, t);
                    mma_int_frag_pair<Bits, GroupSize>(a0, a1, x0, x1, d0, d1);
                } else if (has_lo) {
                    std::uint32_t x0[GroupSize / 8];
                    load_x_int<GroupSize, false>(x0, xlo, grp, t);
                    mma_int_frag<Bits, GroupSize>(a0, a1, x0, d0);
                } else {
                    std::uint32_t x1[GroupSize / 8];
                    load_x_int<GroupSize, false>(x1, xhi, grp, t);
                    mma_int_frag<Bits, GroupSize>(a0, a1, x1, d1);
                }
            };
            if constexpr (SUB_ITERS == 1) {
                if (u + DOWN_PAR < U) load_w_sub(u + DOWN_PAR, 0, nr0, nr1);
                run_sub(cr0, cr1, grp_base);
            } else {
                IntChunk<Bits, GroupSize> sr0{}, sr1{};
                load_w_sub(u, 1, sr0, sr1);
                run_sub(cr0, cr1, grp_base + 0);
                if (u + DOWN_PAR < U) load_w_sub(u + DOWN_PAR, 0, nr0, nr1);
                run_sub(sr0, sr1, grp_base + 1);
            }
        }
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            part[st][warp][lane][v]     = d0[v];
            part[st][warp][lane][v + 4] = d1[v];
        }
        __syncthreads();
        if (threadIdx.x < DOWN_PAR * 32 && base + (threadIdx.x >> 5) < U) {
            const int pp = threadIdx.x >> 5;
            const int uu = base + pp;
            auto scatter_half = [&](int half_off, std::uint64_t um, int tok_base) {
                if (!um) return;
                float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int j = 0; j < DOWN_GROUPS; ++j)
#pragma unroll
                    for (int v = 0; v < 4; ++v)
                        s[v] += part[st][pp * DOWN_GROUPS + j][lane][half_off + v];
                const int n0 = tok_base + 2 * t;
                const int n1 = tok_base + 2 * t + 1;
                if (n0 < M) {
                    std::uint32_t km0 = std::uint32_t(um >> (8 * (2 * t))) & 0xffu;
                    while (km0) {
                        const int k        = __ffs(km0) - 1;
                        km0               &= km0 - 1;
                        ybuf[n0][k][g]     = s[0];
                        ybuf[n0][k][g + 8] = s[2];
                    }
                }
                if (n1 < M) {
                    std::uint32_t km1 = std::uint32_t(um >> (8 * (2 * t + 1))) & 0xffu;
                    while (km1) {
                        const int k        = __ffs(km1) - 1;
                        km1               &= km1 - 1;
                        ybuf[n1][k][g]     = s[1];
                        ybuf[n1][k][g + 8] = s[3];
                    }
                }
            };
            scatter_half(0, umask_lo[uu], 0);
            scatter_half(4, umask_hi[uu], 8);
        }
        if constexpr (kPartStages == 1) {
            __syncthreads();
        } else {
            stage ^= 1;
        }
    }
    __syncthreads();

    if (threadIdx.x < TILE * M) {
        const int r  = threadIdx.x & (TILE - 1);
        const int n  = threadIdx.x / TILE;
        const int ch = tile * TILE + r;
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const int sl = n * TOPK + k;
            const float wk = ld_dep(wts + sl);
            if (wk != 0.f) acc = fmaf(wk, ybuf[n][k][r], acc);
        }
        if (y_shared != nullptr) acc += pre_ys;
        if constexpr (kPartialOut) {
            if constexpr (std::is_same_v<TPartial, float>) {
                y_partial[static_cast<std::size_t>(n) * H + ch] = acc;
            } else {
                y_partial[static_cast<std::size_t>(n) * H + ch] = __float2bfloat16_rn(acc);
            }
        } else {
            float* xbase = X + static_cast<std::size_t>(n) * dims::kStreamHidden + ch;
            xbase[0 * H] = fmaf(pre_i0, acc, pre_x0);
            xbase[1 * H] = fmaf(pre_i1, acc, pre_x1);
            xbase[2 * H] = fmaf(pre_i2, acc, pre_x2);
            xbase[3 * H] = fmaf(pre_i3, acc, pre_x3);
        }
    }
}

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("moe_int: ") + what);
}

template <typename... Params, typename... Args>
void launch_pdl(void (*kernel)(Params...), dim3 grid, int threads, bool pdl, cudaStream_t stream,
                Args... args) {
#if defined(QWENGINE_MIN_ARCH) && QWENGINE_MIN_ARCH < 90
    (void)pdl;
    kernel<<<grid, threads, 0, stream>>>(static_cast<Params>(args)...);
    CUDA_CHECK(cudaGetLastError());
#else
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim            = grid;
    cfg.blockDim           = dim3(threads);
    cfg.stream             = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id                                          = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed  = 1;
    cfg.attrs                                           = attr;
    cfg.numAttrs                                        = pdl ? 1 : 0;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...));
#endif
}

template <int Bits, int GroupSize>
void dispatch_int_up(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                     const IntExperts& e, __nv_bfloat16* act, bool pdl, cudaStream_t stream,
                     std::int32_t tp, const std::int32_t* active_count) {
    const int li = I_FULL / tp;
    const dim3 grid((2 * li) / TILE, M * TOPK);
    if (tp == 1) {
        if (M <= 8) {
            launch_pdl(moe_int_up_decode_kernel<I_FULL, Bits, GroupSize>, grid, UP_WARPS * 32, pdl,
                       stream, x, idx, e.w13_lo4, e.w13_hi1, e.w13_scale, e.w13_zp, M, act,
                       active_count);
        } else {
            launch_pdl(moe_int_up_decode_kernel_16<I_FULL, Bits, GroupSize>, grid, UP_WARPS * 32,
                       pdl, stream, x, idx, e.w13_lo4, e.w13_hi1, e.w13_scale, e.w13_zp, M, act,
                       active_count);
        }
    } else {
        constexpr int I_TP2 = I_FULL / 2;
        if (M <= 8) {
            launch_pdl(moe_int_up_decode_kernel<I_TP2, Bits, GroupSize>, grid, UP_WARPS * 32, pdl,
                       stream, x, idx, e.w13_lo4, e.w13_hi1, e.w13_scale, e.w13_zp, M, act,
                       active_count);
        } else {
            launch_pdl(moe_int_up_decode_kernel_16<I_TP2, Bits, GroupSize>, grid, UP_WARPS * 32,
                       pdl, stream, x, idx, e.w13_lo4, e.w13_hi1, e.w13_scale, e.w13_zp, M, act,
                       active_count);
        }
    }
}

template <bool kPartialOut, typename TPartial, int Bits, int GroupSize>
void dispatch_int_down(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                       const float* wts, const IntExperts& e, const float* y_shared,
                       const float* inj, float* X, TPartial* y_partial, bool pdl,
                       cudaStream_t stream, std::int32_t tp, const std::int32_t* active_count) {
    const dim3 grid(H / TILE);
    const int threads = ((I_FULL / tp) / 128) * DOWN_PAR * 32;
    if (tp == 1) {
        if (M <= 4) {
            launch_pdl(moe_int_down_combine_decode_kernel<I_FULL, 4, kPartialOut, TPartial, Bits,
                                                          GroupSize>,
                       grid, threads, pdl, stream, act, idx, wts, e.w2_lo4, e.w2_hi1, e.w2_scale,
                       e.w2_zp, M, y_shared, inj, X, y_partial, active_count);
        } else if (M <= 8) {
            launch_pdl(moe_int_down_combine_decode_kernel<I_FULL, 8, kPartialOut, TPartial, Bits,
                                                          GroupSize>,
                       grid, threads, pdl, stream, act, idx, wts, e.w2_lo4, e.w2_hi1, e.w2_scale,
                       e.w2_zp, M, y_shared, inj, X, y_partial, active_count);
        } else {
            launch_pdl(moe_int_down_combine_decode_kernel_16<I_FULL, kPartialOut, TPartial, Bits,
                                                             GroupSize>,
                       grid, threads, pdl, stream, act, idx, wts, e.w2_lo4, e.w2_hi1, e.w2_scale,
                       e.w2_zp, M, y_shared, inj, X, y_partial, active_count);
        }
    } else {
        constexpr int I_TP2 = I_FULL / 2;
        if (M <= 4) {
            launch_pdl(moe_int_down_combine_decode_kernel<I_TP2, 4, kPartialOut, TPartial, Bits,
                                                          GroupSize>,
                       grid, threads, pdl, stream, act, idx, wts, e.w2_lo4, e.w2_hi1, e.w2_scale,
                       e.w2_zp, M, y_shared, inj, X, y_partial, active_count);
        } else if (M <= 8) {
            launch_pdl(moe_int_down_combine_decode_kernel<I_TP2, 8, kPartialOut, TPartial, Bits,
                                                          GroupSize>,
                       grid, threads, pdl, stream, act, idx, wts, e.w2_lo4, e.w2_hi1, e.w2_scale,
                       e.w2_zp, M, y_shared, inj, X, y_partial, active_count);
        } else {
            launch_pdl(moe_int_down_combine_decode_kernel_16<I_TP2, kPartialOut, TPartial, Bits,
                                                             GroupSize>,
                       grid, threads, pdl, stream, act, idx, wts, e.w2_lo4, e.w2_hi1, e.w2_scale,
                       e.w2_zp, M, y_shared, inj, X, y_partial, active_count);
        }
    }
}

}  // namespace

void moe_up_decode(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                   const ExpertWeights& experts, __nv_bfloat16* act, bool pdl, cudaStream_t stream,
                   std::int32_t tp, const std::int32_t* active_count) {
    if (experts.quant == ExpertQuant::Nvfp4) {
        moe_up_decode(x, M, idx, experts.nvfp4, act, pdl, stream, tp, active_count);
        return;
    }
    require(M >= 1 && M <= MAXM, "M out of range 1..16");
    require(tp == 1 || tp == 2, "tp must be 1 or 2");
    switch (experts.quant) {
    case ExpertQuant::Int4G64:
        dispatch_int_up<4, 64>(x, M, idx, experts.intq, act, pdl, stream, tp, active_count);
        break;
    case ExpertQuant::Int4G128:
        dispatch_int_up<4, 128>(x, M, idx, experts.intq, act, pdl, stream, tp, active_count);
        break;
    case ExpertQuant::Int5G128:
        dispatch_int_up<5, 128>(x, M, idx, experts.intq, act, pdl, stream, tp, active_count);
        break;
    default:
        require(false, "unsupported ExpertQuant");
    }
}

void moe_down_combine_decode(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const ExpertWeights& experts, const float* y_shared,
                             const float* inj, float* X, bool pdl, cudaStream_t stream,
                             std::int32_t tp) {
    if (experts.quant == ExpertQuant::Nvfp4) {
        moe_down_combine_decode(act, M, idx, wts, experts.nvfp4, y_shared, inj, X, pdl, stream, tp);
        return;
    }
    require(M >= 1 && M <= MAXM, "M out of range 1..16");
    require(tp == 1 || tp == 2, "tp must be 1 or 2");
    switch (experts.quant) {
    case ExpertQuant::Int4G64:
        dispatch_int_down<false, float, 4, 64>(act, M, idx, wts, experts.intq, y_shared, inj, X,
                                               nullptr, pdl, stream, tp, nullptr);
        break;
    case ExpertQuant::Int4G128:
        dispatch_int_down<false, float, 4, 128>(act, M, idx, wts, experts.intq, y_shared, inj, X,
                                                nullptr, pdl, stream, tp, nullptr);
        break;
    case ExpertQuant::Int5G128:
        dispatch_int_down<false, float, 5, 128>(act, M, idx, wts, experts.intq, y_shared, inj, X,
                                                nullptr, pdl, stream, tp, nullptr);
        break;
    default:
        require(false, "unsupported ExpertQuant");
    }
}

void moe_down_partial_decode_bf16(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                                  const float* wts, const ExpertWeights& experts,
                                  const float* y_shared, __nv_bfloat16* y_out, bool pdl,
                                  cudaStream_t stream, std::int32_t tp,
                                  const std::int32_t* active_count) {
    if (experts.quant == ExpertQuant::Nvfp4) {
        moe_down_partial_decode_bf16(act, M, idx, wts, experts.nvfp4, y_shared, y_out, pdl, stream,
                                     tp, active_count);
        return;
    }
    require(M >= 1 && M <= MAXM, "M out of range 1..16");
    require(tp == 1 || tp == 2, "tp must be 1 or 2");
    switch (experts.quant) {
    case ExpertQuant::Int4G64:
        dispatch_int_down<true, __nv_bfloat16, 4, 64>(act, M, idx, wts, experts.intq, y_shared,
                                                      nullptr, nullptr, y_out, pdl, stream, tp,
                                                      active_count);
        break;
    case ExpertQuant::Int4G128:
        dispatch_int_down<true, __nv_bfloat16, 4, 128>(act, M, idx, wts, experts.intq, y_shared,
                                                       nullptr, nullptr, y_out, pdl, stream, tp,
                                                       active_count);
        break;
    case ExpertQuant::Int5G128:
        dispatch_int_down<true, __nv_bfloat16, 5, 128>(act, M, idx, wts, experts.intq, y_shared,
                                                       nullptr, nullptr, y_out, pdl, stream, tp,
                                                       active_count);
        break;
    default:
        require(false, "unsupported ExpertQuant");
    }
}

void moe_down_partial_decode_f32(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                                 const float* wts, const ExpertWeights& experts,
                                 const float* y_shared, float* y_out, bool pdl,
                                 cudaStream_t stream, std::int32_t tp,
                                 const std::int32_t* active_count) {
    if (experts.quant == ExpertQuant::Nvfp4) {
        moe_down_partial_decode_f32(act, M, idx, wts, experts.nvfp4, y_shared, y_out, pdl, stream,
                                    tp, active_count);
        return;
    }
    require(M >= 1 && M <= MAXM, "M out of range 1..16");
    require(tp == 1 || tp == 2, "tp must be 1 or 2");
    switch (experts.quant) {
    case ExpertQuant::Int4G64:
        dispatch_int_down<true, float, 4, 64>(act, M, idx, wts, experts.intq, y_shared, nullptr,
                                              nullptr, y_out, pdl, stream, tp, active_count);
        break;
    case ExpertQuant::Int4G128:
        dispatch_int_down<true, float, 4, 128>(act, M, idx, wts, experts.intq, y_shared, nullptr,
                                               nullptr, y_out, pdl, stream, tp, active_count);
        break;
    case ExpertQuant::Int5G128:
        dispatch_int_down<true, float, 5, 128>(act, M, idx, wts, experts.intq, y_shared, nullptr,
                                               nullptr, y_out, pdl, stream, tp, active_count);
        break;
    default:
        require(false, "unsupported ExpertQuant");
    }
}

}  // namespace qwengine::kernels
