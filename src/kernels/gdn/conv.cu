// Modified for qwengine from cinference:src/ops/launcher/causal_conv1d.cu @ 383e5db. See NOTICE.

#include "kernels/gdn/causal_conv1d.cuh"
#include "kernels/gdn/gdn.h"

#include "core/device.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace qwengine::kernels {
namespace {

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_common(const __nv_bfloat16* qkvz, const float* conv_w, const __nv_bfloat16* conv_out,
                    const char* op) {
    require(aligned(qkvz, 4) && aligned(conv_w, 16) && aligned(conv_out, 4), op,
            "invalid tensor pointer");
}

void require_pool(const GdnStatePool& pool, std::int32_t layer, const GdnStepControl* control,
                  const char* op) {
    require(pool.tp == 1 || pool.tp == 2, op, "tp must be 1 or 2");
    require(aligned(pool.conv, 4) && pool.slots > 0 && pool.layers > 0, op, "invalid state pool");
    require(layer >= 0 && layer < pool.layers, op, "layer out of range");
    require(aligned(control, 16), op, "invalid control pointer");
}

constexpr int kThreads       = 256;
constexpr int kDecodeThreads = 64;

template <int TP>
void launch_conv_decode(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                        std::int32_t layer, const GdnStepControl* control, __nv_bfloat16* conv_out,
                        cudaStream_t stream) {
    using D = gdn_dims::Sharded<TP>;
    CUDA_CHECK(pdl_launch(gdn::conv_decode_kernel<TP>, dim3(D::kConvChannels / kDecodeThreads),
                          dim3(kDecodeThreads), 0, stream, qkvz, conv_w, pool.conv, layer,
                          pool.layers, control, conv_out));
}

template <int TP>
void launch_conv_decode_batched(const __nv_bfloat16* qkvz, const float* conv_w,
                                const GdnStatePool& pool, std::int32_t layer,
                                const std::int32_t* slot_ids, std::int32_t tokens,
                                __nv_bfloat16* conv_out, cudaStream_t stream) {
    using D = gdn_dims::Sharded<TP>;
    CUDA_CHECK(pdl_launch(gdn::conv_decode_batched_kernel<TP>,
                          dim3(D::kConvChannels / kDecodeThreads, static_cast<unsigned>(tokens)),
                          dim3(kDecodeThreads), 0, stream, qkvz, conv_w, pool.conv, layer,
                          pool.layers, slot_ids, conv_out));
}

template <int TP>
void launch_conv_record(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                        std::int32_t layer, const GdnStepControl* control,
                        const GdnRecords& records, std::int32_t tokens, __nv_bfloat16* conv_out,
                        cudaStream_t stream) {
    using D = gdn_dims::Sharded<TP>;
    const dim3 grid(D::kConvChannels / kDecodeThreads);
    const dim3 block(kDecodeThreads);
    auto launch = [&](auto tag) {
        constexpr int ExactT = decltype(tag)::value;
        CUDA_CHECK(pdl_launch(gdn::conv_record_kernel<TP, ExactT>, grid, block, 0, stream, qkvz,
                              conv_w, pool.conv, layer, pool.layers, control, records.conv,
                              conv_out, tokens));
    };
    switch (tokens) {
    case 1: launch(std::integral_constant<int, 1>{}); break;
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 3: launch(std::integral_constant<int, 3>{}); break;
    case 4: launch(std::integral_constant<int, 4>{}); break;
    case 5: launch(std::integral_constant<int, 5>{}); break;
    case 6: launch(std::integral_constant<int, 6>{}); break;
    case 7: launch(std::integral_constant<int, 7>{}); break;
    case 8: launch(std::integral_constant<int, 8>{}); break;
    default: launch(std::integral_constant<int, 0>{}); break;
    }
}

template <int TP>
void launch_conv_prefill(const __nv_bfloat16* qkvz, const float* conv_w,
                         const __nv_bfloat16* state_in, __nv_bfloat16* state_out,
                         __nv_bfloat16* conv_out, std::int32_t tokens, cudaStream_t stream) {
    using D = gdn_dims::Sharded<TP>;
    if (tokens >= 32) {
        constexpr int kTiledThreads = 128;
        constexpr int kTiledBT      = 32;
        constexpr unsigned kChanBlocks =
            static_cast<unsigned>(D::kConvChannels / (kTiledThreads * 4));
        const unsigned t_blocks = static_cast<unsigned>((tokens + kTiledBT - 1) / kTiledBT);
        gdn::conv_prefill_tiled_kernel<TP>
            <<<dim3(kChanBlocks, t_blocks), kTiledThreads, 0, stream>>>(qkvz, conv_w, state_in,
                                                                        conv_out, tokens);
    } else {
        constexpr std::int64_t pair_blocks = (D::kConvChannels / 2 + kThreads - 1) / kThreads;
        const std::int64_t blocks          = pair_blocks * tokens;
        require(blocks <= 0x7fffffff, "gdn_conv_prefill", "grid too large");
        gdn::conv_prefill_kernel<TP><<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
            qkvz, conv_w, state_in, conv_out, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
    gdn::conv_prefill_state_kernel<TP><<<D::kConvChannels / kThreads, kThreads, 0, stream>>>(
        qkvz, state_in, state_out, tokens);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void gdn_conv_decode(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control, __nv_bfloat16* conv_out,
                     cudaStream_t stream) {
    constexpr const char* kOp = "gdn_conv_decode";
    require_common(qkvz, conv_w, conv_out, kOp);
    require_pool(pool, layer, control, kOp);
    if (pool.tp == 1) {
        launch_conv_decode<1>(qkvz, conv_w, pool, layer, control, conv_out, stream);
    } else {
        launch_conv_decode<2>(qkvz, conv_w, pool, layer, control, conv_out, stream);
    }
}

void gdn_conv_decode_batched(const __nv_bfloat16* qkvz, const float* conv_w,
                             const GdnStatePool& pool, std::int32_t layer,
                             const std::int32_t* slot_ids, std::int32_t tokens,
                             __nv_bfloat16* conv_out, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_conv_decode_batched";
    if (tokens <= 0) return;
    require_common(qkvz, conv_w, conv_out, kOp);
    require(pool.tp == 1 || pool.tp == 2, kOp, "tp must be 1 or 2");
    require(aligned(pool.conv, 4) && pool.slots > 0 && pool.layers > 0, kOp, "invalid state pool");
    require(layer >= 0 && layer < pool.layers, kOp, "layer out of range");
    require(slot_ids != nullptr, kOp, "invalid slot_ids pointer");
    if (pool.tp == 1) {
        launch_conv_decode_batched<1>(qkvz, conv_w, pool, layer, slot_ids, tokens, conv_out, stream);
    } else {
        launch_conv_decode_batched<2>(qkvz, conv_w, pool, layer, slot_ids, tokens, conv_out, stream);
    }
}

void gdn_conv_record(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control, const GdnRecords& records,
                     std::int32_t tokens, __nv_bfloat16* conv_out, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_conv_record";
    require_common(qkvz, conv_w, conv_out, kOp);
    require_pool(pool, layer, control, kOp);
    require(records.tp == pool.tp && records.layers == pool.layers, kOp, "records geometry mismatch");
    require(aligned(records.conv, 4), kOp, "invalid conv record");
    require(tokens >= 1 && tokens <= gdn_dims::kMaxRecordWidth, kOp, "tokens must be 1..16");
    if (pool.tp == 1) {
        launch_conv_record<1>(qkvz, conv_w, pool, layer, control, records, tokens, conv_out, stream);
    } else {
        launch_conv_record<2>(qkvz, conv_w, pool, layer, control, records, tokens, conv_out, stream);
    }
}

void gdn_conv_record_tree(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                          std::int32_t layer, const GdnStepControl* control,
                          const TreeSpecDev* tree, const GdnRecords& records, std::int32_t tokens,
                          __nv_bfloat16* conv_out, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_conv_record_tree";
    require_common(qkvz, conv_w, conv_out, kOp);
    require_pool(pool, layer, control, kOp);
    require(aligned(tree, 16), kOp, "invalid tree spec pointer");
    require(records.tp == pool.tp && records.layers == pool.layers, kOp, "records geometry mismatch");
    require(aligned(records.conv, 4), kOp, "invalid conv record");
    require(tokens >= 1 && tokens <= gdn_dims::kMaxRecordWidth, kOp, "tokens must be 1..16");
    if (pool.tp == 1) {
        using D = gdn_dims::Sharded<1>;
        CUDA_CHECK(pdl_launch(gdn::conv_record_tree_kernel<1>, dim3(D::kConvChannels / kDecodeThreads),
                              dim3(kDecodeThreads), 0, stream, qkvz, conv_w, pool.conv, layer,
                              pool.layers, control, tree, records.conv, conv_out, tokens));
    } else {
        using D = gdn_dims::Sharded<2>;
        CUDA_CHECK(pdl_launch(gdn::conv_record_tree_kernel<2>, dim3(D::kConvChannels / kDecodeThreads),
                              dim3(kDecodeThreads), 0, stream, qkvz, conv_w, pool.conv, layer,
                              pool.layers, control, tree, records.conv, conv_out, tokens));
    }
}

void gdn_conv_prefill(const __nv_bfloat16* qkvz, const float* conv_w,
                      const __nv_bfloat16* state_in, __nv_bfloat16* state_out,
                      __nv_bfloat16* conv_out, std::int32_t tokens, cudaStream_t stream,
                      std::int32_t tp) {
    constexpr const char* kOp = "gdn_conv_prefill";
    require(tp == 1 || tp == 2, kOp, "tp must be 1 or 2");
    require_common(qkvz, conv_w, conv_out, kOp);
    require(aligned(state_in, 4) && aligned(state_out, 4), kOp, "invalid state pointer");
    require(tokens >= 1, kOp, "tokens must be positive");
    if (tp == 1) {
        launch_conv_prefill<1>(qkvz, conv_w, state_in, state_out, conv_out, tokens, stream);
    } else {
        launch_conv_prefill<2>(qkvz, conv_w, state_in, state_out, conv_out, tokens, stream);
    }
}

} // namespace qwengine::kernels
