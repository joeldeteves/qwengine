// Prefill grouped INT4/INT5 MoE kernels for Qwen4-35B-A3B (H=2048, I=512, E=256, TOPK=8).
// Shares routing and 4-stream GR combine stages with moe_prefill.cu and runs on-the-fly
// split 4+1 bit-plane INT4/INT5 decoding with FP32 group-scale hoisting into Tensor Core MMAs:
//   - Ampere (sm_80/86): FP16 MMA (magic bias 0x6400 + hsub2, A converted BF16->FP16 in smem load)
//   - Hopper/Blackwell (sm_90+): native BF16 MMA (magic bias 0x4300 + hsub2, zero A conversion)

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/math.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kHidden = dims::kHidden;       // 2048
constexpr int kInter  = dims::kExpertInter;  // 512

enum class Mode { Up, Down };

constexpr int TN  = 128;
constexpr int BK  = 64;
constexpr int AS  = 3;
constexpr int NT  = 256;
constexpr int KCH = BK / 8;

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_int16(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                          unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src,
                                           int src_bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups));
}

__device__ __forceinline__ std::uint16_t f2bf_bits(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
    return std::uint32_t(f2bf_bits(lo)) | (std::uint32_t(f2bf_bits(hi)) << 16);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
__device__ __forceinline__ std::uint16_t f2f16_clamped_bits(float x) {
    const float clamped = fminf(fmaxf(x, -65504.0f), 65504.0f);
    return __half_as_ushort(__float2half_rn(clamped));
}
#endif

__device__ __forceinline__ std::uint32_t make_zp_bias(std::uint32_t zp_u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    return 0x64006400u + zp_u * 0x00010001u;
#else
    return 0x43004300u + zp_u * 0x00010001u;
#endif
}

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

template <int Chunks>
__device__ __forceinline__ int swz(int row, int chunk) {
    return row * (Chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

template <int K, int TM, int Bits, int GroupSize>
struct CfgInt {
    static constexpr int CODE_ROW   = K / 2;
    static constexpr int HI1_ROW    = K / 32;  // uint32 words per row
    static constexpr int GROUP_ROW  = K / GroupSize;
    static constexpr int WK         = 128;
    static constexpr int R          = WK / BK;  // 2
    static constexpr int KC         = K / WK;   // 16 (Up) or 4 / 2 (Down)
    static constexpr int WS         = TM <= 32 ? 6 : 3;
    static_assert(R * (WS - 1) >= AS);
    static constexpr int WCODE      = WK / 2;         // 64 bytes
    static constexpr int WSTRIDE    = WCODE + 16;     // 80 bytes
    static constexpr int W_BYTES    = TN * WSTRIDE;   // 10240 bytes
    static constexpr int HCODE      = WK / 8;         // 16 bytes = 4 uint32s
    static constexpr int H_BYTES    = (Bits == 5) ? (TN * HCODE) : 0;
    static constexpr int A_BYTES    = TM * BK * 2;
    static constexpr int SC_BYTES   = TN * GROUP_ROW * 2;  // BF16 scales
    static constexpr int ZP_BYTES   = TN * GROUP_ROW;      // u8 zero-points
    static constexpr int OFF_W      = AS * A_BYTES;
    static constexpr int OFF_H      = OFF_W + WS * W_BYTES;
    static constexpr int OFF_SC     = OFF_H + WS * H_BYTES;
    static constexpr int OFF_ZP     = OFF_SC + SC_BYTES;
    static constexpr int SMEM       = (OFF_ZP + ZP_BYTES + 15) / 16 * 16;
    static_assert(K % WK == 0 && SMEM <= 101376);
};

struct IntGemmArgs {
    const std::uint8_t* lo4     = nullptr;
    const std::uint32_t* hi1    = nullptr;
    const __nv_bfloat16* scales = nullptr;
    const std::uint8_t* zps     = nullptr;
    const std::uint16_t* a      = nullptr;
    MoePrefillWorkspace w;
    std::uint16_t* out          = nullptr;
};

template <int MT, int TM, class After>
__device__ __forceinline__ void mma_step(float (&acc)[TM / 16][2][4], const std::uint16_t* A,
                                         const unsigned (&b)[BK / 16][2][2], int lane,
                                         After&& after) {
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
        unsigned a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        smem_addr(A + swz<KCH>(mt * 16 + (lane & 15), kk * 2 + (lane >> 4))));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            mma_int16(acc[mt][0], a[mt], b[kk][0][0], b[kk][0][1]);
            mma_int16(acc[mt][1], a[mt], b[kk][1][0], b[kk][1][1]);
        }
        after(kk);
    }
}

template <Mode MODE, int K, int TM, int Inter, int Bits, int GroupSize>
__global__ void __launch_bounds__(NT, 1) wgemm_int_kernel(const IntGemmArgs g) {
    constexpr int KS = K / BK;
    constexpr int NE = MODE == Mode::Up ? 2 * Inter : kHidden;
    using C          = CfgInt<K, TM, Bits, GroupSize>;
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem   = smem;
    unsigned char* w_smem   = smem + C::OFF_W;
    unsigned char* h_smem   = smem + C::OFF_H;
    std::uint16_t* sc_smem  = reinterpret_cast<std::uint16_t*>(smem + C::OFF_SC);
    std::uint8_t* zp_smem   = smem + C::OFF_ZP;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    constexpr int NTILES_N = NE / TN;
    const int tile_idx     = static_cast<int>(blockIdx.x) / NTILES_N;
    if (tile_idx >= *g.w.tiles_n) return;
    const int4 tile = g.w.tiles[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;
    const int n0 = (static_cast<int>(blockIdx.x) % NTILES_N) * TN;

    const std::int64_t row_base = static_cast<std::int64_t>(e) * NE + n0;
    const std::uint8_t* lo4_tile   = g.lo4 + row_base * C::CODE_ROW;
    const std::uint32_t* hi1_tile  = (Bits == 5) ? (g.hi1 + row_base * C::HI1_ROW) : nullptr;
    const __nv_bfloat16* sc_tile   = g.scales + row_base * C::GROUP_ROW;
    const std::uint8_t* zp_tile    = g.zps + row_base * C::GROUP_ROW;

    const std::uint16_t* arow[TM / 32];
#pragma unroll
    for (int i = 0; i < TM / 32; ++i) {
        const int r  = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        if constexpr (MODE == Mode::Up) {
            arow[i] = g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * K;
        } else {
            arow[i] = g.a + static_cast<std::size_t>(pb + rr) * K;
        }
    }

    auto load_a = [&](int ks) {
        std::uint16_t* A = reinterpret_cast<std::uint16_t*>(a_smem + (ks % AS) * C::A_BYTES);
#pragma unroll
        for (int i = 0; i < TM / 32; ++i) {
            const int r = (tid >> 3) + 32 * i;
            const int c = tid & 7;
            cp_async16(A + swz<KCH>(r, c), arow[i] + ks * BK + c * 8, r < n ? 16 : 0);
        }
    };
    auto load_w = [&](int chunk) {
        unsigned char* ws = w_smem + (chunk % C::WS) * C::W_BYTES;
        constexpr int CPR = C::WCODE / 16;  // 4
#pragma unroll
        for (int i = 0; i < TN * CPR / NT; ++i) {
            const int id = tid + i * NT, row = id / CPR, ch = id % CPR;
            cp_async16(ws + row * C::WSTRIDE + ch * 16,
                       lo4_tile + static_cast<std::int64_t>(row) * C::CODE_ROW + chunk * C::WCODE +
                           ch * 16);
        }
        if constexpr (Bits == 5) {
            unsigned char* hs = h_smem + (chunk % C::WS) * C::H_BYTES;
            if (tid < TN) {
                cp_async16(hs + tid * C::HCODE,
                           hi1_tile + static_cast<std::int64_t>(tid) * C::HI1_ROW + chunk * 4);
            }
        }
    };
    auto issue = [&](int j) {
        if (j < KS) load_a(j);
        cp_commit();
    };

    // Load BF16 scales and u8 zero-points for this 128-row N-tile into smem.
    for (int id = tid; id < TN * C::GROUP_ROW; id += NT) {
        const int row = id / C::GROUP_ROW;
        const int grp = id % C::GROUP_ROW;
        sc_smem[id]   = __bfloat16_as_ushort(
            sc_tile[static_cast<std::int64_t>(row) * C::GROUP_ROW + grp]);
        zp_smem[id] = zp_tile[static_cast<std::int64_t>(row) * C::GROUP_ROW + grp];
    }
#pragma unroll
    for (int j = 0; j < C::WS - 1; ++j)
        if (j < C::KC) load_w(j);
#pragma unroll
    for (int j = 0; j < AS - 1; ++j) issue(j);

    const int c    = lane & 3;
    const int mact = min((n + 15) / 16, TM / 16);
    float acc[TM / 16][2][4];
#pragma unroll
    for (int a = 0; a < TM / 16; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
            acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;

    auto decode = [&](int ks, int kk, unsigned (&b)[BK / 16][2][2]) {
        const unsigned char* ws = w_smem + ((ks / C::R) % C::WS) * C::W_BYTES;
        const unsigned char* hs =
            (Bits == 5) ? (h_smem + ((ks / C::R) % C::WS) * C::H_BYTES) : nullptr;
        const int kc       = (ks % C::R) * BK + kk * 16;
        const int grp      = (ks * BK) / GroupSize;
        const int hi_word  = kc >> 5;        // 0..3 inside WK=128
        const int kk_in_32 = (kc >> 4) & 1;  // 0 or 1
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            const std::uint32_t zp_bias =
                make_zp_bias(static_cast<std::uint32_t>(zp_smem[row * C::GROUP_ROW + grp]));
            const uint2 wd = *reinterpret_cast<const uint2*>(ws + row * C::WSTRIDE + kc / 2);
            const std::uint32_t hi1 =
                (Bits == 5)
                    ? reinterpret_cast<const std::uint32_t*>(hs + row * C::HCODE)[hi_word]
                    : 0u;
            const int p0 = kk_in_32 * 8 + c;
            const int p1 = kk_in_32 * 8 + 4 + c;
            b[kk][nt][0] = decode_int_pair<Bits>(wd.x >> (4 * c), hi1, p0, zp_bias);
            b[kk][nt][1] = decode_int_pair<Bits>(wd.y >> (4 * c), hi1, p1, zp_bias);
            asm volatile("" : "+r"(b[kk][nt][0]), "+r"(b[kk][nt][1]));
        }
    };

    constexpr int kStepsPerGroup = GroupSize / BK;  // 1 for g64, 2 for g128
    float dt[TM / 16][2][4];
    unsigned bcur[BK / 16][2][2], bnext[BK / 16][2][2];
#pragma unroll 1
    for (int ks = 0; ks < KS; ++ks) {
        cp_wait<AS - 2>();
        __syncthreads();
        const int chunk = ks / C::R;
        if (ks % C::R == 0 && chunk + C::WS - 1 < C::KC) load_w(chunk + C::WS - 1);
        issue(ks + AS - 1);
        if (ks == 0) {
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk) decode(0, kk, bcur);
        }
        const std::uint16_t* A =
            reinterpret_cast<const std::uint16_t*>(a_smem + (ks % AS) * C::A_BYTES);
        const bool more = ks + 1 < KS;
        auto after = [&](int kk) {
            if (more) decode(ks + 1, kk, bnext);
        };

        // Zero group accumulator only at the start of each quantization group (hoisted for g128).
        if (kStepsPerGroup == 1 || (ks % kStepsPerGroup) == 0) {
#pragma unroll
            for (int mt = 0; mt < TM / 16; ++mt)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
                    dt[mt][nt][0] = dt[mt][nt][1] = dt[mt][nt][2] = dt[mt][nt][3] = 0.f;
        }

        switch (mact) {
        case 1: if constexpr (1 <= TM / 16) mma_step<1, TM>(dt, A, bcur, lane, after); break;
        case 2: if constexpr (2 <= TM / 16) mma_step<2, TM>(dt, A, bcur, lane, after); break;
        case 3: if constexpr (3 <= TM / 16) mma_step<3, TM>(dt, A, bcur, lane, after); break;
        case 4: if constexpr (4 <= TM / 16) mma_step<4, TM>(dt, A, bcur, lane, after); break;
        case 5: if constexpr (5 <= TM / 16) mma_step<5, TM>(dt, A, bcur, lane, after); break;
        case 6: if constexpr (6 <= TM / 16) mma_step<6, TM>(dt, A, bcur, lane, after); break;
        case 7: if constexpr (7 <= TM / 16) mma_step<7, TM>(dt, A, bcur, lane, after); break;
        default: mma_step<TM / 16, TM>(dt, A, bcur, lane, after); break;
        }

        // Apply group scale once per full quantization group (saves 50% scale FMAs on g128).
        if (kStepsPerGroup == 1 || (ks % kStepsPerGroup) == (kStepsPerGroup - 1)) {
            const int grp = (ks * BK) / GroupSize;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = warp * 16 + nt * 8 + c * 2;
                const float s0 = __uint_as_float(
                    static_cast<std::uint32_t>(sc_smem[cl * C::GROUP_ROW + grp]) << 16);
                const float s1 = __uint_as_float(
                    static_cast<std::uint32_t>(sc_smem[(cl + 1) * C::GROUP_ROW + grp]) << 16);
#pragma unroll
                for (int mt = 0; mt < TM / 16; ++mt) {
                    if (mt < mact) {
                        acc[mt][nt][0] = fmaf(dt[mt][nt][0], s0, acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(dt[mt][nt][1], s1, acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(dt[mt][nt][2], s0, acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(dt[mt][nt][3], s1, acc[mt][nt][3]);
                    }
                }
            }
        }

#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                bcur[kk][nt][0] = bnext[kk][nt][0];
                bcur[kk][nt][1] = bnext[kk][nt][1];
            }
    }
    cp_wait<0>();

#pragma unroll
    for (int mt = 0; mt < TM / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl   = warp * 16 + nt * 8 + c * 2;
                const float c0 = acc[mt][nt][2 * half];
                const float c1 = acc[mt][nt][2 * half + 1];
                if constexpr (MODE == Mode::Up) {
                    const float v = (c0 / (1.f + expf(-c0))) * c1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
                    g.out[static_cast<std::size_t>(pb + row) * Inter + (n0 + cl) / 2] =
                        f2f16_clamped_bits(v);
#else
                    g.out[static_cast<std::size_t>(pb + row) * Inter + (n0 + cl) / 2] =
                        f2bf_bits(v);
#endif
                } else {
                    const int dst = g.w.pair_dst[pb + row];
                    *reinterpret_cast<std::uint32_t*>(
                        g.out + static_cast<std::size_t>(dst) * kHidden + n0 + cl) =
                        pack_bf16x2(c0, c1);
                }
            }
        }
    }
}

template <Mode MODE, int K, int TM, int Inter, int Bits, int GroupSize>
void launch_wgemm_int(const IntGemmArgs& g, int grid, cudaStream_t stream) {
    constexpr int SMEM = CfgInt<K, TM, Bits, GroupSize>::SMEM;
    int dev            = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    static std::atomic<bool> attr_set[16]{};
    if (dev < 0 || dev >= 16 || !attr_set[dev].load(std::memory_order_acquire)) {
        const cudaError_t attr = cudaFuncSetAttribute(
            wgemm_int_kernel<MODE, K, TM, Inter, Bits, GroupSize>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        if (attr != cudaSuccess) {
            throw std::runtime_error("moe_int_prefill: shared memory attribute failed");
        }
        if (dev >= 0 && dev < 16) attr_set[dev].store(true, std::memory_order_release);
    }
    wgemm_int_kernel<MODE, K, TM, Inter, Bits, GroupSize><<<grid, NT, SMEM, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

template <int Bits, int GroupSize>
void dispatch_int_prefill(const std::uint16_t* up_a, int tm, int max_tiles, const IntExperts& e,
                          const MoePrefillWorkspace& ws, std::int32_t tp, cudaStream_t stream) {
    IntGemmArgs up_args;
    up_args.lo4    = e.w13_lo4;
    up_args.hi1    = e.w13_hi1;
    up_args.scales = e.w13_scale;
    up_args.zps    = e.w13_zp;
    up_args.a      = up_a;
    up_args.w      = ws;
    up_args.out    = reinterpret_cast<std::uint16_t*>(ws.act);

    IntGemmArgs dn_args;
    dn_args.lo4    = e.w2_lo4;
    dn_args.hi1    = e.w2_hi1;
    dn_args.scales = e.w2_scale;
    dn_args.zps    = e.w2_zp;
    dn_args.a      = reinterpret_cast<const std::uint16_t*>(ws.act);
    dn_args.w      = ws;
    dn_args.out    = reinterpret_cast<std::uint16_t*>(ws.down);

    if (tp == 1) {
        if (tm == 32) {
            launch_wgemm_int<Mode::Up, kHidden, 32, kInter, Bits, GroupSize>(
                up_args, (2 * kInter / TN) * max_tiles, stream);
            launch_wgemm_int<Mode::Down, kInter, 32, kInter, Bits, GroupSize>(
                dn_args, (kHidden / TN) * max_tiles, stream);
        } else {
            launch_wgemm_int<Mode::Up, kHidden, 128, kInter, Bits, GroupSize>(
                up_args, (2 * kInter / TN) * max_tiles, stream);
            launch_wgemm_int<Mode::Down, kInter, 128, kInter, Bits, GroupSize>(
                dn_args, (kHidden / TN) * max_tiles, stream);
        }
    } else {
        constexpr int kInterTp2 = kInter / 2;
        if (tm == 32) {
            launch_wgemm_int<Mode::Up, kHidden, 32, kInterTp2, Bits, GroupSize>(
                up_args, (2 * kInterTp2 / TN) * max_tiles, stream);
            launch_wgemm_int<Mode::Down, kInterTp2, 32, kInterTp2, Bits, GroupSize>(
                dn_args, (kHidden / TN) * max_tiles, stream);
        } else {
            launch_wgemm_int<Mode::Up, kHidden, 128, kInterTp2, Bits, GroupSize>(
                up_args, (2 * kInterTp2 / TN) * max_tiles, stream);
            launch_wgemm_int<Mode::Down, kInterTp2, 128, kInterTp2, Bits, GroupSize>(
                dn_args, (kHidden / TN) * max_tiles, stream);
        }
    }
}

}  // namespace

void moe_prefill(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                 std::int32_t T, const ExpertWeights& experts, const float* y_shared,
                 const float* inj, float* X, const MoePrefillWorkspace& ws, cudaStream_t stream,
                 std::int32_t tp, float* y_partial_out, __nv_bfloat16* y_partial_bf16) {
    if (experts.quant == ExpertQuant::Nvfp4) {
        moe_prefill(x, router_logits, router_ld, T, experts.nvfp4, y_shared, inj, X, ws, stream, tp,
                    y_partial_out, y_partial_bf16);
        return;
    }
    if (T <= 0) return;
    if (tp != 1 && tp != 2) throw std::invalid_argument("moe_prefill: tp must be 1 or 2");
    int tm = 32;
    const int max_tiles =
        detail::moe_prefill_route_stage(router_logits, router_ld, T, ws, stream, &tm);
    const std::uint16_t* up_a = detail::moe_prefill_prepare_a(x, T, ws, stream);
    switch (experts.quant) {
    case ExpertQuant::Int4G64:
        dispatch_int_prefill<4, 64>(up_a, tm, max_tiles, experts.intq, ws, tp, stream);
        break;
    case ExpertQuant::Int4G128:
        dispatch_int_prefill<4, 128>(up_a, tm, max_tiles, experts.intq, ws, tp, stream);
        break;
    case ExpertQuant::Int5G128:
        dispatch_int_prefill<5, 128>(up_a, tm, max_tiles, experts.intq, ws, tp, stream);
        break;
    default:
        throw std::invalid_argument("moe_prefill: unsupported ExpertQuant");
    }
    detail::moe_prefill_combine_stage(T, y_shared, inj, X, ws, y_partial_out, stream,
                                      y_partial_bf16);
}

}  // namespace qwengine::kernels
