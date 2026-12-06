// Modified for qwengine from cinference:src/core/linear_attention_state.cpp and
// cinference:src/core/gdn_replay_records.cpp @ 383e5db. See NOTICE.
//
// qwengine keeps one fixed base geometry (30 layers, 32 value heads, 8192 conv channels, record
// width 16, a single sequence), sharded across TP in {1, 2}.

#include "kernels/gdn/gdn.h"
#include "kernels/gdn/layout.h"

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr std::size_t kAlign = 256;

void require_tp(std::int32_t tp) {
    if (tp != 1 && tp != 2) { throw std::invalid_argument("GDN: tp must be 1 or 2"); }
}

void require_layers(std::int32_t layers) {
    if (layers <= 0) { throw std::invalid_argument("GDN: layer count must be positive"); }
}

struct PoolLayout {
    gdn::LayoutRegion recurrent;
    gdn::LayoutRegion conv;
    std::size_t total = 0;
};

PoolLayout plan_pool(std::int32_t slots, std::int32_t tp, std::int32_t layers) {
    require_tp(tp);
    require_layers(layers);
    if (slots <= 0) { throw std::invalid_argument("GDN state pool: slot count must be positive"); }
    gdn::LayoutBuilder builder;
    PoolLayout layout;
    layout.recurrent = builder.add(
        static_cast<std::size_t>(slots) * gdn_state_slot_recurrent_bytes(tp, layers), kAlign,
        "GDN recurrent state");
    layout.conv = builder.add(
        static_cast<std::size_t>(slots) * gdn_state_slot_conv_bytes(tp, layers), kAlign,
        "GDN conv state");
    layout.total = builder.finish(kAlign, "GDN state pool");
    return layout;
}

struct RecordLayout {
    gdn::LayoutRegion conv;
    gdn::LayoutRegion key;
    gdn::LayoutRegion value;
    gdn::LayoutRegion gate;
    std::size_t total = 0;
};

template <int TP>
RecordLayout plan_records_tp(std::int32_t layers) {
    using D                    = gdn_dims::Sharded<TP>;
    const std::size_t columns  = static_cast<std::size_t>(layers) * D::kMaxRecordWidth;
    gdn::LayoutBuilder builder;
    RecordLayout layout;
    layout.conv  = builder.add(columns * D::kConvChannels * sizeof(__nv_bfloat16), kAlign,
                               "GDN conv records");
    layout.key   = builder.add(columns * D::kKeyDim * sizeof(__nv_bfloat16), kAlign, "GDN key records");
    layout.value = builder.add(columns * D::kValueDim * sizeof(__nv_bfloat16), kAlign,
                               "GDN value records");
    layout.gate =
        builder.add(columns * D::kValueHeads * 2 * sizeof(float), kAlign, "GDN gate records");
    layout.total = builder.finish(kAlign, "GDN records");
    return layout;
}

RecordLayout plan_records(std::int32_t tp, std::int32_t layers) {
    require_tp(tp);
    require_layers(layers);
    return tp == 1 ? plan_records_tp<1>(layers) : plan_records_tp<2>(layers);
}

void require_slot_layer(const GdnStatePool& pool, std::int32_t slot, std::int32_t layer) {
    require_tp(pool.tp);
    require_layers(pool.layers);
    if (slot < 0 || slot >= pool.slots) { throw std::out_of_range("GDN state slot out of range"); }
    if (layer < 0 || layer >= pool.layers) {
        throw std::out_of_range("GDN layer out of range");
    }
}

} // namespace

std::size_t gdn_state_slot_recurrent_bytes(std::int32_t tp, std::int32_t layers) {
    require_tp(tp);
    require_layers(layers);
    const std::size_t elems = tp == 1 ? gdn_dims::Sharded<1>::kRecurrentLayerElems
                                      : gdn_dims::Sharded<2>::kRecurrentLayerElems;
    return static_cast<std::size_t>(layers) * elems * sizeof(float);
}

std::size_t gdn_state_slot_conv_bytes(std::int32_t tp, std::int32_t layers) {
    require_tp(tp);
    require_layers(layers);
    const std::size_t elems =
        tp == 1 ? gdn_dims::Sharded<1>::kConvLayerElems : gdn_dims::Sharded<2>::kConvLayerElems;
    return static_cast<std::size_t>(layers) * elems * sizeof(__nv_bfloat16);
}

std::size_t gdn_state_pool_bytes(std::int32_t slots, std::int32_t tp, std::int32_t layers) {
    return plan_pool(slots, tp, layers).total;
}

GdnStatePool gdn_state_pool_bind(void* backing, std::size_t backing_bytes, std::int32_t slots,
                                 std::int32_t tp, std::int32_t layers) {
    const PoolLayout layout = plan_pool(slots, tp, layers);
    GdnStatePool pool;
    pool.recurrent = static_cast<float*>(layout.recurrent.bind(backing, backing_bytes));
    pool.conv      = static_cast<__nv_bfloat16*>(layout.conv.bind(backing, backing_bytes));
    pool.slots     = slots;
    pool.tp        = tp;
    pool.layers    = layers;
    return pool;
}

float* gdn_recurrent_state(const GdnStatePool& pool, std::int32_t slot, std::int32_t layer) {
    require_slot_layer(pool, slot, layer);
    const std::size_t elems = pool.tp == 1 ? gdn_dims::Sharded<1>::kRecurrentLayerElems
                                           : gdn_dims::Sharded<2>::kRecurrentLayerElems;
    return pool.recurrent +
           (static_cast<std::size_t>(slot) * static_cast<std::size_t>(pool.layers) +
            static_cast<std::size_t>(layer)) *
               elems;
}

__nv_bfloat16* gdn_conv_state(const GdnStatePool& pool, std::int32_t slot, std::int32_t layer) {
    require_slot_layer(pool, slot, layer);
    const std::size_t elems = pool.tp == 1 ? gdn_dims::Sharded<1>::kConvLayerElems
                                           : gdn_dims::Sharded<2>::kConvLayerElems;
    return pool.conv +
           (static_cast<std::size_t>(slot) * static_cast<std::size_t>(pool.layers) +
            static_cast<std::size_t>(layer)) *
               elems;
}

std::size_t gdn_records_bytes(std::int32_t tp, std::int32_t layers) {
    return plan_records(tp, layers).total;
}

GdnRecords gdn_records_bind(void* backing, std::size_t backing_bytes, std::int32_t tp,
                            std::int32_t layers) {
    const RecordLayout layout = plan_records(tp, layers);
    GdnRecords records;
    records.conv   = static_cast<__nv_bfloat16*>(layout.conv.bind(backing, backing_bytes));
    records.key    = static_cast<__nv_bfloat16*>(layout.key.bind(backing, backing_bytes));
    records.value  = static_cast<__nv_bfloat16*>(layout.value.bind(backing, backing_bytes));
    records.gate   = static_cast<float*>(layout.gate.bind(backing, backing_bytes));
    records.tp     = tp;
    records.layers = layers;
    return records;
}

} // namespace qwengine::kernels
