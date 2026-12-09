// Modified for qwengine from cinference:src/ops/kernel/rope.cuh @ 383e5db. See NOTICE.
// Only the text 1-D rotation is kept; the frequency table is HF's float32 table (rope_freq.h).
#pragma once

#include "kernels/qsa/qsa.h"
#include "kernels/qsa/rope_freq.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace qwengine::kernels {

namespace qsa {

inline constexpr int kHeads       = 16;
inline constexpr int kKvHeads     = 2;
inline constexpr int kGroup       = kHeads / kKvHeads;  // 8 query heads per KV head
inline constexpr int kHeadDim     = 256;
inline constexpr int kQkvLd       = 9216;
inline constexpr int kKeyCol      = 8192;
inline constexpr int kValueCol    = 8704;
inline constexpr int kOutLd       = kHeads * kHeadDim;  // 4096
inline constexpr int kIdxHeads    = 4;
inline constexpr int kIdxDim      = 128;
inline constexpr int kIdxLd       = (kIdxHeads + 1) * kIdxDim;  // 640
inline constexpr int kBlock       = 4;
inline constexpr int kTopBlocks   = 512;
inline constexpr int kRing        = kQsaIndexerRing;
inline constexpr int kMaxKeys     = kTopBlocks * kBlock + kBlock - 1;  // 2051
inline constexpr float kEps       = 1e-6f;

// Geometry tag for the ported cinference KV codecs (Geometry::KVHeads).
template <int TP = 1>
struct KvGeometry {
    static_assert(TP == 1 || TP == 2, "QSA supports TP in {1, 2}");
    static constexpr int kTp       = TP;
    static constexpr int Heads     = kHeads / TP;
    static constexpr int KVHeads   = kKvHeads / TP;
    static constexpr int Group     = Heads / KVHeads;  // 8 for both TP=1 and TP=2
    static constexpr int QkvLd     = kQkvLd / TP;      // 9216 (TP1) / 4608 (TP2)
    static constexpr int KeyCol    = kKeyCol / TP;     // 8192 (TP1) / 4096 (TP2)
    static constexpr int ValueCol  = kValueCol / TP;   // 8704 (TP1) / 4352 (TP2)
    static constexpr int OutLd     = Heads * kHeadDim; // 4096 (TP1) / 2048 (TP2)
};

}  // namespace qsa

static __device__ __constant__ std::uint32_t kQsaRopeInvFreqDevice[kQsaRopePairs] = {
    kQsaRopeInvFreqBits[0],  kQsaRopeInvFreqBits[1],  kQsaRopeInvFreqBits[2],
    kQsaRopeInvFreqBits[3],  kQsaRopeInvFreqBits[4],  kQsaRopeInvFreqBits[5],
    kQsaRopeInvFreqBits[6],  kQsaRopeInvFreqBits[7],  kQsaRopeInvFreqBits[8],
    kQsaRopeInvFreqBits[9],  kQsaRopeInvFreqBits[10], kQsaRopeInvFreqBits[11],
    kQsaRopeInvFreqBits[12], kQsaRopeInvFreqBits[13], kQsaRopeInvFreqBits[14],
    kQsaRopeInvFreqBits[15], kQsaRopeInvFreqBits[16], kQsaRopeInvFreqBits[17],
    kQsaRopeInvFreqBits[18], kQsaRopeInvFreqBits[19], kQsaRopeInvFreqBits[20],
    kQsaRopeInvFreqBits[21], kQsaRopeInvFreqBits[22], kQsaRopeInvFreqBits[23],
    kQsaRopeInvFreqBits[24], kQsaRopeInvFreqBits[25], kQsaRopeInvFreqBits[26],
    kQsaRopeInvFreqBits[27], kQsaRopeInvFreqBits[28], kQsaRopeInvFreqBits[29],
    kQsaRopeInvFreqBits[30], kQsaRopeInvFreqBits[31],
};

// HF angle: float(position) * inv_freq rounded once to float, then exact-rounded sin/cos.
__device__ __forceinline__ void qsa_rope_sincos(std::int32_t position, int frequency, float* sine,
                                                float* cosine) {
    const float angle =
        __fmul_rn(static_cast<float>(position), __uint_as_float(kQsaRopeInvFreqDevice[frequency]));
    sincosf(angle, sine, cosine);
}

// Qwen4 interleaved 3D M-RoPE (mrope_section = [11, 11, 10], rotary_dim = 64 -> 32 pairs):
// pair f % 3 == 0 -> T (x), 1 -> H (y), 2 -> W (z).
__device__ __forceinline__ void qsa_mrope_sincos(int3 pos3d, int frequency, float* sine,
                                                 float* cosine) {
    const int axis         = frequency % 3;
    const std::int32_t pos = (axis == 0) ? pos3d.x : ((axis == 1) ? pos3d.y : pos3d.z);
    qsa_rope_sincos(pos, frequency, sine, cosine);
}

// The rotation is pinned to one contraction so every kernel that rotates a pair agrees bit for bit:
// products with the first-half value are fused, products with the second-half value rounded.
__device__ __forceinline__ float2 rope_rotate_pair(float first, float second, float cosine,
                                                   float sine) {
    return make_float2(__fmaf_rn(first, cosine, -__fmul_rn(second, sine)),
                       __fmaf_rn(first, sine, __fmul_rn(second, cosine)));
}

}  // namespace qwengine::kernels
