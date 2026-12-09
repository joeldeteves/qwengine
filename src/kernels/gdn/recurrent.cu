// Modified for qwengine from cinference:src/ops/linear_attention/gated_delta_net/recurrent.cu and
// cinference:src/ops/linear_attention/gated_delta_net/replay.cpp @ 383e5db. See NOTICE.

#include "kernels/gdn/gdn.h"
#include "kernels/gdn/recurrent.cuh"

#include "core/device.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

using gdn::StagedMode;
using gdn::StagedParams;

constexpr dim3 kBlock(kWarpSize, gdn::kNumWarps, 1);

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_pool(const GdnStatePool& pool, std::int32_t layer, const GdnStepControl* control,
                  const char* op) {
    require(pool.tp == 1 || pool.tp == 2, op, "tp must be 1 or 2");
    require(aligned(pool.recurrent, 16) && pool.slots > 0 && pool.layers > 0, op,
            "invalid state pool");
    require(layer >= 0 && layer < pool.layers, op, "layer out of range");
    require(aligned(control, 16), op, "control must be a 16-byte aligned device pointer");
}

void require_records(const GdnRecords& records, std::int32_t tp, std::int32_t layers,
                     const char* op) {
    require(records.tp == tp && records.layers == layers, op, "records geometry mismatch");
    require(aligned(records.conv, 16) && aligned(records.key, 16) && aligned(records.value, 16) &&
                aligned(records.gate, 16),
            op, "invalid record storage");
}

template <int TP>
StagedParams source_params(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                           const GdnStatePool& pool, std::int32_t layer,
                           const GdnStepControl* control, __nv_bfloat16* core,
                           std::int32_t width, const char* op) {
    using D = gdn_dims::Sharded<TP>;
    require_pool(pool, layer, control, op);
    require(aligned(conv_out, 16) && aligned(g, 4) && aligned(beta, 4) && aligned(core, 2), op,
            "invalid tensor pointer");
    StagedParams p{};
    p.q         = conv_out;
    p.k         = conv_out + D::kKeyDim;
    p.v         = conv_out + 2 * D::kKeyDim;
    p.qkv_ld    = D::kConvChannels;
    p.g         = g;
    p.beta      = beta;
    p.recurrent = pool.recurrent;
    p.control   = control;
    p.out        = core;
    p.layer      = layer;
    p.num_layers = pool.layers;
    p.width      = width;
    return p;
}

template <int TP>
void launch_decode(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                   const GdnStatePool& pool, std::int32_t layer, const GdnStepControl* control,
                   __nv_bfloat16* core, cudaStream_t stream) {
    using D = gdn_dims::Sharded<TP>;
    const StagedParams p =
        source_params<TP>(conv_out, g, beta, pool, layer, control, core, 1, "gdn_recurrent_decode");
    const dim3 grid(D::kValueHeads, 1, gdn::kStateTiles);
    CUDA_CHECK(pdl_launch(gdn::gdn_staged_kernel<StagedMode::Decode, TP>, grid, kBlock, 0, stream, p));
}

template <int TP>
void launch_decode_batched(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                           const GdnStatePool& pool, std::int32_t layer,
                           const std::int32_t* slot_ids, std::int32_t tokens, __nv_bfloat16* core,
                           cudaStream_t stream) {
    using D = gdn_dims::Sharded<TP>;
    StagedParams p{};
    p.q         = conv_out;
    p.k         = conv_out + D::kKeyDim;
    p.v         = conv_out + 2 * D::kKeyDim;
    p.qkv_ld    = D::kConvChannels;
    p.g         = g;
    p.beta      = beta;
    p.recurrent = pool.recurrent;
    p.slot_ids  = slot_ids;
    p.out        = core;
    p.layer      = layer;
    p.num_layers = pool.layers;
    p.width      = tokens;
    const dim3 grid(D::kValueHeads, static_cast<unsigned>(tokens), gdn::kStateTiles);
    CUDA_CHECK(pdl_launch(gdn::gdn_staged_kernel<StagedMode::BatchedDecode, TP>, grid, kBlock, 0,
                          stream, p));
}

template <int TP>
void launch_record(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                   const GdnStatePool& pool, std::int32_t layer, const GdnStepControl* control,
                   const GdnRecords& records, std::int32_t tokens, __nv_bfloat16* core,
                   cudaStream_t stream) {
    using D = gdn_dims::Sharded<TP>;
    StagedParams p = source_params<TP>(conv_out, g, beta, pool, layer, control, core, tokens,
                                       "gdn_recurrent_record");
    p.key_record   = records.key;
    p.value_record = records.value;
    p.gate_record  = reinterpret_cast<uint2*>(records.gate);
    const dim3 grid(D::kValueHeads, 1, gdn::kStateTiles);
    CUDA_CHECK(pdl_launch(gdn::gdn_staged_kernel<StagedMode::Record, TP>, grid, kBlock, 0, stream, p));
}

template <int TP>
void launch_record_tree(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                        const GdnStatePool& pool, std::int32_t layer,
                        const GdnStepControl* control, const TreeSpecDev* tree,
                        const GdnRecords& records, std::int32_t tokens, __nv_bfloat16* core,
                        cudaStream_t stream) {
    using D = gdn_dims::Sharded<TP>;
    StagedParams p = source_params<TP>(conv_out, g, beta, pool, layer, control, core, tokens,
                                       "gdn_recurrent_record_tree");
    p.key_record   = records.key;
    p.value_record = records.value;
    p.gate_record  = reinterpret_cast<uint2*>(records.gate);
    p.tree         = tree;
    const dim3 grid(D::kValueHeads, 1, gdn::kStateTiles);
    CUDA_CHECK(pdl_launch(gdn::gdn_staged_kernel<StagedMode::RecordTree, TP>, grid, kBlock, 0,
                          stream, p));
}

template <int TP>
void launch_fold(const GdnStatePool& pool, const GdnRecords& records, const GdnStepControl* control,
                 std::int32_t width, cudaStream_t stream, std::int32_t ctas,
                 std::int32_t fold_layers, const std::int8_t* winning_path) {
    using D = gdn_dims::Sharded<TP>;
    const std::int32_t active = fold_layers > 0 ? fold_layers : pool.layers;
    StagedParams p{};
    p.key_record   = records.key;
    p.value_record = records.value;
    p.gate_record  = reinterpret_cast<uint2*>(records.gate);
    p.conv_record  = records.conv;
    p.recurrent    = pool.recurrent;
    p.conv_state   = pool.conv;
    p.control      = control;
    p.num_layers   = pool.layers;
    p.fold_layers  = active;
    p.width        = width;
    p.winning_path = winning_path;
    const dim3 grid =
        ctas > 0 ? dim3(ctas) : dim3(D::kValueHeads, 1, active * gdn::kStateTiles);
    CUDA_CHECK(pdl_launch(gdn::gdn_staged_kernel<StagedMode::Fold, TP>, grid, kBlock, 0, stream, p));
}

__global__ void gdn_swap_slots_kernel(GdnStepControl* control) {
    const std::int32_t source = control->source_slot;
    control->source_slot      = control->destination_slot;
    control->destination_slot = source;
}

} // namespace

void gdn_recurrent_decode(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, __nv_bfloat16* core,
                          cudaStream_t stream) {
    require_pool(pool, layer, control, "gdn_recurrent_decode");
    if (pool.tp == 1) {
        launch_decode<1>(conv_out, g, beta, pool, layer, control, core, stream);
    } else {
        launch_decode<2>(conv_out, g, beta, pool, layer, control, core, stream);
    }
}

void gdn_recurrent_decode_batched(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                                  const GdnStatePool& pool, std::int32_t layer,
                                  const std::int32_t* slot_ids, std::int32_t tokens,
                                  __nv_bfloat16* core, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_recurrent_decode_batched";
    if (tokens <= 0) return;
    require(pool.tp == 1 || pool.tp == 2, kOp, "tp must be 1 or 2");
    require(aligned(pool.recurrent, 16) && pool.slots > 0 && pool.layers > 0, kOp,
            "invalid state pool");
    require(layer >= 0 && layer < pool.layers, kOp, "layer out of range");
    require(slot_ids != nullptr, kOp, "invalid slot_ids pointer");
    require(aligned(conv_out, 16) && aligned(g, 4) && aligned(beta, 4) && aligned(core, 2), kOp,
            "invalid tensor pointer");
    if (pool.tp == 1) {
        launch_decode_batched<1>(conv_out, g, beta, pool, layer, slot_ids, tokens, core, stream);
    } else {
        launch_decode_batched<2>(conv_out, g, beta, pool, layer, slot_ids, tokens, core, stream);
    }
}

void gdn_recurrent_record(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, const GdnRecords& records,
                          std::int32_t tokens, __nv_bfloat16* core, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_recurrent_record";
    require(tokens >= 1 && tokens <= gdn_dims::kMaxRecordWidth, kOp, "tokens must be 1..16");
    require_pool(pool, layer, control, kOp);
    require_records(records, pool.tp, pool.layers, kOp);
    if (pool.tp == 1) {
        launch_record<1>(conv_out, g, beta, pool, layer, control, records, tokens, core, stream);
    } else {
        launch_record<2>(conv_out, g, beta, pool, layer, control, records, tokens, core, stream);
    }
}

void gdn_recurrent_record_tree(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                               const GdnStatePool& pool, std::int32_t layer,
                               const GdnStepControl* control, const TreeSpecDev* tree,
                               const GdnRecords& records, std::int32_t tokens, __nv_bfloat16* core,
                               cudaStream_t stream) {
    constexpr const char* kOp = "gdn_recurrent_record_tree";
    require(tokens >= 1 && tokens <= gdn_dims::kMaxRecordWidth, kOp, "tokens must be 1..16");
    require(aligned(tree, 16), kOp, "invalid tree spec pointer");
    require_pool(pool, layer, control, kOp);
    require_records(records, pool.tp, pool.layers, kOp);
    if (pool.tp == 1) {
        launch_record_tree<1>(conv_out, g, beta, pool, layer, control, tree, records, tokens, core,
                              stream);
    } else {
        launch_record_tree<2>(conv_out, g, beta, pool, layer, control, tree, records, tokens, core,
                              stream);
    }
}

void gdn_fold(const GdnStatePool& pool, const GdnRecords& records, const GdnStepControl* control,
              std::int32_t width, cudaStream_t stream, std::int32_t ctas,
              std::int32_t fold_layers, const std::int8_t* winning_path) {
    constexpr const char* kOp = "gdn_fold";
    require_pool(pool, 0, control, kOp);
    require(aligned(pool.conv, 16), kOp, "invalid conv state pool");
    require_records(records, pool.tp, pool.layers, kOp);
    require(width >= 1 && width <= gdn_dims::kMaxRecordWidth, kOp, "width must be 1..16");
    require(ctas >= 0, kOp, "ctas must be non-negative");
    require(fold_layers >= 0 && fold_layers <= pool.layers, kOp, "fold_layers out of range");
    if (pool.tp == 1) {
        launch_fold<1>(pool, records, control, width, stream, ctas, fold_layers, winning_path);
    } else {
        launch_fold<2>(pool, records, control, width, stream, ctas, fold_layers, winning_path);
    }
}

void gdn_swap_slots(GdnStepControl* control, cudaStream_t stream) {
    require(aligned(control, 16), "gdn_swap_slots", "invalid control pointer");
    gdn_swap_slots_kernel<<<1, 1, 0, stream>>>(control);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace qwengine::kernels
