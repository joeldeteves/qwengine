#pragma once

// GPU-resident NVFP4 Mixture-of-Experts kernels for Qwen4-35B-A3B:
//   256 routed experts, top-8 softmax-renormalized routing, hidden=2048, inter=512.
//
// Model semantics (per token t, MoE input x = mix bf16 [T][2048]):
//   p_e  = softmax(router_logits[t][0..255])          (FP32, stride 257: col 256 is shared gate)
//   top-8 over router_logits[t][0..255]               (ties -> lower expert id)
//   w_k  = p_{e_k} / sum_{j=0..7} p_{e_j}             (norm_topk_prob = true, FP32)
//   y[t] = sum_k w_k * down_{e_k}(silu(gate_{e_k} x) * (up_{e_k} x)) + y_shared[t]
//   X[t][s] += inj[t][s] * y[t]                       (4-stream GR residual write)
//
// NVFP4 expert weight storage (per layer, 100% GPU-resident):
//   w13           u8   [256][1024][1024]  interleaved: row 2i = gate i, row 2i+1 = up i (E2M1x2)
//   w13_scale     u8   [256][1024][128]   E4M3 block scales per 16 elements
//   w13_gate_fac  f32  [256]              gate_proj.weight_scale_2 per expert
//   w13_up_fac    f32  [256]              up_proj.weight_scale_2 per expert
//   w2            u8   [256][2048][256]   down_proj packed E2M1x2
//   w2_scale      u8   [256][2048][32]    E4M3 block scales per 16 elements
//   w2_fac        f32  [256]              down_proj.weight_scale_2 per expert

#include "core/model_dims.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

enum class ExpertQuant : std::uint8_t {
    Nvfp4    = 0,  // E2M1 + group-16 E4M3 scales + F32 weight_scale_2
    Int4G64  = 1,  // Asymmetric/symmetric INT4, group_size=64, BF16 scales, u8 zps
    Int4G128 = 2,  // Asymmetric/symmetric INT4, group_size=128, BF16 scales, u8 zps
    Int5G128 = 3,  // Asymmetric/symmetric INT5 (split 4+1 plane), group_size=128, BF16 scales, u8 zps
};

struct Nvfp4Experts {
    const std::uint8_t* w13           = nullptr;  // [256][1024/tp][1024]
    const std::uint8_t* w13_scale     = nullptr;  // [256][1024/tp][128]
    const float* w13_gate_factor      = nullptr;  // [256]
    const float* w13_up_factor        = nullptr;  // [256]
    const std::uint8_t* w2            = nullptr;  // [256][2048][256/tp]
    const std::uint8_t* w2_scale      = nullptr;  // [256][2048][32/tp]
    const float* w2_factor            = nullptr;  // [256]
    // True iff every scale byte in the tensor is a normal positive E4M3FN value in [0x08..0x7E].
    // Validated at load time on raw safetensors (zero repacking) to unlock a branchless SIMD
    // FP8-scale -> FP16*2^7 fastpath on Ampere (sm_80/sm_86).
    bool w13_all_normal_scales        = false;
    bool w2_all_normal_scales         = false;
};

// GPU-resident INT4/INT5 expert storage (split 4+1 bit-plane, Marlin nibble order):
//   w13_lo4    u8    [256][1024/tp][1024]  low 4 bits in Marlin nibble order (16 B / 32 weights)
//   w13_hi1    u32   [256][1024/tp][64]    high 5th bit (INT5 only; nullptr for INT4)
//   w13_scale  bf16  [256][1024/tp][2048/G]
//   w13_zp     u8    [256][1024/tp][2048/G] unsigned zp_u in [0..31]
//   w2_lo4     u8    [256][2048][256/tp]   low 4 bits in Marlin nibble order
//   w2_hi1     u32   [256][2048][16/tp]    high 5th bit (INT5 only; nullptr for INT4)
//   w2_scale   bf16  [256][2048][512/(tp*G)]
//   w2_zp      u8    [256][2048][512/(tp*G)] unsigned zp_u in [0..31]
struct IntExperts {
    const std::uint8_t* w13_lo4    = nullptr;
    const std::uint32_t* w13_hi1   = nullptr;
    const __nv_bfloat16* w13_scale = nullptr;
    const std::uint8_t* w13_zp     = nullptr;
    const std::uint8_t* w2_lo4     = nullptr;
    const std::uint32_t* w2_hi1    = nullptr;
    const __nv_bfloat16* w2_scale  = nullptr;
    const std::uint8_t* w2_zp      = nullptr;
};

inline constexpr int expert_quant_bits(ExpertQuant q) noexcept {
    switch (q) {
    case ExpertQuant::Int4G64:
    case ExpertQuant::Int4G128: return 4;
    case ExpertQuant::Int5G128: return 5;
    case ExpertQuant::Nvfp4: return 4;
    }
    return 0;
}

inline constexpr int expert_quant_group_size(ExpertQuant q) noexcept {
    switch (q) {
    case ExpertQuant::Nvfp4: return 16;
    case ExpertQuant::Int4G64: return 64;
    case ExpertQuant::Int4G128:
    case ExpertQuant::Int5G128: return 128;
    }
    return 0;
}

inline constexpr const char* expert_quant_name(ExpertQuant q) noexcept {
    switch (q) {
    case ExpertQuant::Nvfp4: return "nvfp4";
    case ExpertQuant::Int4G64: return "int4_g64";
    case ExpertQuant::Int4G128: return "int4_g128";
    case ExpertQuant::Int5G128: return "int5_g128";
    }
    return "unknown";
}

struct ExpertWeights {
    ExpertQuant quant = ExpertQuant::Nvfp4;
    Nvfp4Experts nvfp4{};
    IntExperts intq{};

    static ExpertWeights from_nvfp4(const Nvfp4Experts& e) noexcept {
        ExpertWeights w{};
        w.quant = ExpertQuant::Nvfp4;
        w.nvfp4 = e;
        return w;
    }

    static ExpertWeights from_int(ExpertQuant q, const IntExperts& e) noexcept {
        ExpertWeights w{};
        w.quant = q;
        w.intq  = e;
        return w;
    }

    [[nodiscard]] bool loaded() const noexcept {
        return quant == ExpertQuant::Nvfp4 ? (nvfp4.w13 != nullptr) : (intq.w13_lo4 != nullptr);
    }
};

// Repacks a batch of compressed-tensors pack-quantized I32 experts on GPU into qwengine's
// split 4+1 bit-plane Marlin nibble layout + unpacked u8 zero-points, interleaving gate|up
// rows and slicing intermediate_size for TP when requested.
//   src_packed: [batch, n_out, k_in * num_bits / 32] (u32, packed along K)
//   src_scale:  [batch, n_out, k_in / group_size]    (bf16)
//   src_zp:     [batch, n_out * num_bits / 32, k_in / group_size] (u32, packed along N) or nullptr
void repack_ct_int_experts(const std::uint32_t* src_packed, const __nv_bfloat16* src_scale,
                           const std::uint32_t* src_zp, std::int32_t batch_experts,
                           std::int32_t n_out, std::int32_t k_in, std::int32_t num_bits,
                           std::int32_t group_size, bool is_gate_up, std::int32_t tp_size,
                           std::int32_t tp_rank, std::uint8_t* dst_lo4, std::uint32_t* dst_hi1,
                           __nv_bfloat16* dst_scale, std::uint8_t* dst_zp, cudaStream_t stream);

// ------------------------------------------------------------------------------------- decode
// Decode/verify (1 <= M <= 16, CUDA-graph capturable, deterministic, PDL-capable).

struct MoeDecodeWorkspace {
    std::int32_t* idx   = nullptr;  // [8][8]
    float* wts          = nullptr;  // [8][8]
    __nv_bfloat16* act  = nullptr;  // [8][8][512]
};

std::size_t moe_decode_workspace_bytes();
MoeDecodeWorkspace make_moe_decode_workspace(void* base);  // 256-byte aligned

// Softmax + top-8 + renormalize over router_logits [M][router_ld] (router_ld = 257).
void moe_route_decode(const float* router_logits, std::int32_t router_ld, std::int32_t M,
                      std::int32_t* idx, float* wts, cudaStream_t stream);

// Routed expert gate/up + SwiGLU: x bf16 [M][2048] -> act bf16 [M][8][512 / tp].
// Optional `active_count` device pointer: when non-null and *active_count == 0, kernels early-exit.
// Inactive token slots may carry idx == -1 (skipped without reading expert weights).
void moe_up_decode(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                   const Nvfp4Experts& experts, __nv_bfloat16* act, bool pdl, cudaStream_t stream,
                   std::int32_t tp = 1, const std::int32_t* active_count = nullptr);
void moe_up_decode(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                   const ExpertWeights& experts, __nv_bfloat16* act, bool pdl, cudaStream_t stream,
                   std::int32_t tp = 1, const std::int32_t* active_count = nullptr);

// Routed expert down + weighted sum + y_shared + 4-stream GR write into X FP32 [M][4][2048].
void moe_down_combine_decode(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const Nvfp4Experts& experts, const float* y_shared,
                             const float* inj, float* X, bool pdl, cudaStream_t stream,
                             std::int32_t tp = 1);
void moe_down_combine_decode(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const ExpertWeights& experts, const float* y_shared,
                             const float* inj, float* X, bool pdl, cudaStream_t stream,
                             std::int32_t tp = 1);

// Partial-output variant: computes routed down + optional y_shared into BF16 or FP32 [M][2048]
// (without writing X), ready for fused P2P all-reduce or custom epilogue (e.g. HC-Cascade Hop-2).
void moe_down_partial_decode_bf16(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                                  const float* wts, const Nvfp4Experts& experts,
                                  const float* y_shared, __nv_bfloat16* y_out, bool pdl,
                                  cudaStream_t stream, std::int32_t tp = 2,
                                  const std::int32_t* active_count = nullptr);
void moe_down_partial_decode_bf16(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                                  const float* wts, const ExpertWeights& experts,
                                  const float* y_shared, __nv_bfloat16* y_out, bool pdl,
                                  cudaStream_t stream, std::int32_t tp = 2,
                                  const std::int32_t* active_count = nullptr);
void moe_down_partial_decode_f32(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                                 const float* wts, const Nvfp4Experts& experts,
                                 const float* y_shared, float* y_out, bool pdl,
                                 cudaStream_t stream, std::int32_t tp = 2,
                                 const std::int32_t* active_count = nullptr);
void moe_down_partial_decode_f32(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                                 const float* wts, const ExpertWeights& experts,
                                 const float* y_shared, float* y_out, bool pdl,
                                 cudaStream_t stream, std::int32_t tp = 2,
                                 const std::int32_t* active_count = nullptr);

// ------------------------------------------------------------------------------------- prefill
// Prefill (eager, any T >= 1): expert-grouped BF16 tensor-core GEMMs over on-the-fly decoded NVFP4.

struct MoePrefillWorkspace {
    std::int32_t* idx        = nullptr;  // [T * 8]
    float* wts               = nullptr;  // [T * 8]
    std::int32_t* counts     = nullptr;  // [256]
    std::int32_t* tiles_n    = nullptr;  // [1]
    int4* tiles              = nullptr;  // [max_tiles]: {expert, pair_begin, count, 0}
    std::int32_t* pair_token = nullptr;  // [T * 8]
    std::int32_t* pair_dst   = nullptr;  // [T * 8]
    __nv_bfloat16* act       = nullptr;  // [T * 8][512] (stored as FP16 on sm_80/86)
    __nv_bfloat16* down      = nullptr;  // [T * 8][2048]
    std::uint16_t* x_f16     = nullptr;  // [T][2048] FP16 input scratch for sm_80/86 Direct-FP16 MMA
};

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens);
MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens);

// When `y_partial_out != nullptr` or `y_partial_bf16 != nullptr` (TP2 mode), writes the local
// rank's combined [T][2048] partial sum (FP32 or BF16) instead of updating `X`.
void moe_prefill(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                 std::int32_t T, const Nvfp4Experts& experts, const float* y_shared,
                 const float* inj, float* X, const MoePrefillWorkspace& ws, cudaStream_t stream,
                 std::int32_t tp = 1, float* y_partial_out = nullptr,
                 __nv_bfloat16* y_partial_bf16 = nullptr);
void moe_prefill(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                 std::int32_t T, const ExpertWeights& experts, const float* y_shared,
                 const float* inj, float* X, const MoePrefillWorkspace& ws, cudaStream_t stream,
                 std::int32_t tp = 1, float* y_partial_out = nullptr,
                 __nv_bfloat16* y_partial_bf16 = nullptr);

// Shared prefill routing, Direct-FP16 A conversion, and combine stages used by both NVFP4 and INT4/INT5.
namespace detail {
int moe_prefill_route_stage(const float* router_logits, std::int32_t router_ld, std::int32_t T,
                            const MoePrefillWorkspace& ws, cudaStream_t stream, int* out_tm);
const std::uint16_t* moe_prefill_prepare_a(const __nv_bfloat16* x, std::int32_t T,
                                           const MoePrefillWorkspace& ws, cudaStream_t stream);
void moe_prefill_combine_stage(std::int32_t T, const float* y_shared, const float* inj, float* X,
                               const MoePrefillWorkspace& ws, float* y_partial_out,
                               cudaStream_t stream, __nv_bfloat16* y_partial_bf16 = nullptr);
}  // namespace detail

}  // namespace qwengine::kernels
