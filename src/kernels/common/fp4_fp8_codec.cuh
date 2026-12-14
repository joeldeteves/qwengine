#pragma once

// Architecture-dispatched FP8 (E4M3FN) and NVFP4 (E2M1) codecs.
// - SM_100+ / SM_120+ (Blackwell): native hardware cvt.rn.bf16x2.e2m1x2 / cvt.rn.satfinite.e2m1x2.f32
// - SM_89+ (Ada/Hopper/Blackwell): native hardware cvt.rn.f16x2.e4m3x2
// - SM_80 / SM_86 (Ampere): exact branchless bit-manipulation codecs avoiding CUDA's slow generic
//   software fallbacks and avoiding emulated SM_80/86 bf16x2 __hmul2.

#include "kernels/common/math.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>

namespace qwengine::kernels {

// Exact finite E4M3FN x2 -> FP16 x2 bits (all 254 finite E4M3FN values, incl. subnormals & +-0.0).
__device__ __forceinline__ std::uint32_t fp8_e4m3x2_to_half2_bits(std::uint16_t storage) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    std::uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(storage));
    return r;
#else
    // Finite E4M3FN (bias 7, 3 mant bits) placed into FP16 (bias 15, 10 mant bits) represents
    // exact_value * 2^-8 for both normals (exp 1..15) and subnormals (exp 0). One native HMUL2
    // by 256.0h (0x5C00) restores the exact FP16 value with zero rounding error.
    const std::uint32_t u        = static_cast<std::uint32_t>(storage);
    const std::uint32_t s        = ((u & 0x0080u) << 8) | ((u & 0x8000u) << 16);
    const std::uint32_t em       = ((u & 0x007Fu) << 7) | ((u & 0x7F00u) << 15);
    const std::uint32_t raw      = s | em;
    constexpr std::uint32_t k256 = 0x5C005C00u;
    const __half2 out = __hmul2(*reinterpret_cast<const __half2*>(&raw),
                                *reinterpret_cast<const __half2*>(&k256));
    return *reinterpret_cast<const std::uint32_t*>(&out);
#endif
}

__device__ __forceinline__ __half2 fp8_e4m3x2_to_half2(std::uint16_t storage) {
    const std::uint32_t bits = fp8_e4m3x2_to_half2_bits(storage);
    return *reinterpret_cast<const __half2*>(&bits);
}

// Exact finite E4M3FN x2 -> FP16 x2 * 2^7 (max 448 * 128 = 57344 <= 65504, zero rounding error).
// Used with 2^7 scale hoisting on Ampere: raw E2M1 at FP16 [11:9] (exact * 2^-14) times
// (scale * 2^7) yields exact_weight * 2^-7 in one HMUL2; epilogue multiplies by 128.0f.
__device__ __forceinline__ std::uint32_t fp8_e4m3x2_to_half2_p7_bits(std::uint16_t storage) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    std::uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(storage));
    constexpr std::uint32_t k128 = 0x58005800u;
    const __half2 out = __hmul2(*reinterpret_cast<const __half2*>(&r),
                                *reinterpret_cast<const __half2*>(&k128));
    return *reinterpret_cast<const std::uint32_t*>(&out);
#else
    // Raw shifted E4M3FN in FP16 represents exact_value * 2^-8 for both normals and subnormals.
    // A single HMUL2 by 2^15 = 32768.0h (0x7800) produces exact_value * 2^7 directly.
    const std::uint32_t u        = static_cast<std::uint32_t>(storage);
    const std::uint32_t s        = ((u & 0x0080u) << 8) | ((u & 0x8000u) << 16);
    const std::uint32_t em       = ((u & 0x007Fu) << 7) | ((u & 0x7F00u) << 15);
    const std::uint32_t raw      = s | em;
    constexpr std::uint32_t k32k = 0x78007800u;
    const __half2 out = __hmul2(*reinterpret_cast<const __half2*>(&raw),
                                *reinterpret_cast<const __half2*>(&k32k));
    return *reinterpret_cast<const std::uint32_t*>(&out);
#endif
}

// Normal-only fastpath: valid iff every scale byte is in [0x08..0x7E] (positive normal E4M3FN).
// Maps e4m3 (bias 7) -> fp16 * 2^7 (exp_fp16 = exp_e4m3 + 15 in [16..30]) with zero FP ops.
__device__ __forceinline__ std::uint32_t
fp8_e4m3x2_to_half2_p7_normal_bits(std::uint16_t storage) {
    const std::uint32_t wide = __byte_perm(static_cast<std::uint32_t>(storage), 0u, 0x4140u);
    return ((wide & 0x007F007Fu) << 7) + 0x3C003C00u;
}

template <bool AllNormalScales>
__device__ __forceinline__ __half2 fp8_e4m3x2_to_half2_p7(std::uint16_t storage) {
    const std::uint32_t bits = AllNormalScales ? fp8_e4m3x2_to_half2_p7_normal_bits(storage)
                                               : fp8_e4m3x2_to_half2_p7_bits(storage);
    return *reinterpret_cast<const __half2*>(&bits);
}

// Raw unscaled E2M1 x2 placed into FP16 bits [11:9] (exact_value * 2^-14 for all 16 codes).
__device__ __forceinline__ __half2 e2m1x2_raw_half2(std::uint32_t byte_val) {
    const std::uint32_t s   = ((byte_val & 0x08u) << 12) | ((byte_val & 0x80u) << 24);
    const std::uint32_t em  = ((byte_val & 0x07u) << 9) | ((byte_val & 0x70u) << 21);
    const std::uint32_t raw = s | em;
    return *reinterpret_cast<const __half2*>(&raw);
}

__device__ __forceinline__ std::uint32_t e2m1x2_raw_scaled_f16_bits(std::uint32_t byte_val,
                                                                    __half2 sc_p7) {
    const __half2 prod = __hmul2(e2m1x2_raw_half2(byte_val), sc_p7);
    return *reinterpret_cast<const std::uint32_t*>(&prod);
}

__device__ __forceinline__ std::uint32_t e2m1x2_raw_scaled_bf16_bits(std::uint32_t byte_val,
                                                                     __half2 sc_p7) {
    const __half2 prod = __hmul2(e2m1x2_raw_half2(byte_val), sc_p7);
    const float2 f     = __half22float2(prod);
    return pack_bf16x2(f.x, f.y);
}

__device__ __forceinline__ __half2 fp8_e4m3_splat_half2(std::uint8_t storage) {
    const std::uint16_t dup =
        static_cast<std::uint16_t>(storage) | (static_cast<std::uint16_t>(storage) << 8);
    return fp8_e4m3x2_to_half2(dup);
}

__device__ __forceinline__ float2 fp8_e4m3x2_to_float2(std::uint16_t storage) {
    return __half22float2(fp8_e4m3x2_to_half2(storage));
}

__device__ __forceinline__ std::uint32_t fp8_e4m3x2_to_bf16x2_bits_fast(std::uint16_t storage) {
    const float2 f = fp8_e4m3x2_to_float2(storage);
    return pack_bf16x2(f.x, f.y);
}

// Exact E2M1 x2 (1 byte, low nibble = lo, high nibble = hi) -> FP16 x2.
__device__ __forceinline__ __half2 e2m1x2_to_half2(std::uint8_t byte_val) {
    // E2M1 (bias 1, 1 mant bit) placed into FP16 bits [11:9] gives exact_value * 2^-14 for all 16
    // codes (0, +-0.5 subnormal, +-1..6 normals). Multiply by 2^14 = 16384.0h (0x7400).
    const std::uint32_t u        = static_cast<std::uint32_t>(byte_val);
    const std::uint32_t s        = ((u & 0x08u) << 12) | ((u & 0x80u) << 24);
    const std::uint32_t em       = ((u & 0x07u) << 9) | ((u & 0x70u) << 21);
    const std::uint32_t raw      = s | em;
    constexpr std::uint32_t k16k = 0x74007400u;
    return __hmul2(*reinterpret_cast<const __half2*>(&raw),
                   *reinterpret_cast<const __half2*>(&k16k));
}

// Exact E2M1 x2 * finite E4M3 scale (splatted in FP16x2) -> BF16x2.
// Every finite E2M1 (<=6, 2 sig bits) * finite E4M3 (<=448, 4 sig bits) is 100% exact in normal
// FP16 (range [2^-10, 2688], <=6 sig bits <= 11 FP16 sig bits), then rounded to BF16x2 matching
// Blackwell's cvt.rn.bf16x2.e2m1x2 + hmul2.bf16 bit-for-bit without SM_80/86 bf16x2 emulation.
__device__ __forceinline__ std::uint32_t
e2m1x2_to_bf16x2_scaled_h2(std::uint32_t byte_val, __half2 scale_h2) {
    const __half2 prod = __hmul2(e2m1x2_to_half2(static_cast<std::uint8_t>(byte_val)), scale_h2);
    const float2 f     = __half22float2(prod);
    return pack_bf16x2(f.x, f.y);
}

// Exact round-to-nearest-even saturated FP32 -> E2M1 (4-bit) conversion.
__device__ __forceinline__ std::uint8_t e2m1_quant_nibble(float x) {
    const std::uint32_t sign = (__float_as_uint(x) >> 28) & 0x8u;
    const float a            = fabsf(x);
    // Representable magnitudes: 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0.
    // Midpoints with ties-to-even (even codes are 0, 2, 4, 6):
    std::uint32_t mag = 0u;
    mag += (a > 0.25f);
    mag += (a >= 0.75f);
    mag += (a > 1.25f);
    mag += (a >= 1.75f);
    mag += (a > 2.5f);
    mag += (a >= 3.5f);
    mag += (a > 5.0f);
    return static_cast<std::uint8_t>(sign | mag);
}

__device__ __forceinline__ std::uint8_t e2m1_quant_pair(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    std::uint32_t packed;
    asm("{\n"
        ".reg .b8 b;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\n"
        "cvt.u32.u8 %0, b;\n"
        "}"
        : "=r"(packed)
        : "f"(lo), "f"(hi));
    return static_cast<std::uint8_t>(packed & 0xffu);
#else
    return static_cast<std::uint8_t>(e2m1_quant_nibble(lo) | (e2m1_quant_nibble(hi) << 4));
#endif
}

} // namespace qwengine::kernels
