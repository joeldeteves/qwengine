#include "model/state.h"

#include "core/device.h"
#include "core/model_dims.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
constexpr std::size_t kQsaRingSlotElems = 16 * 128;
constexpr std::size_t kQsaRingSlotBytes = kQsaRingSlotElems * sizeof(__nv_bfloat16);
constexpr std::size_t kMropeRingSlotElems = 16;
constexpr std::size_t kMropeRingSlotBytes = kMropeRingSlotElems * sizeof(int3);
constexpr std::size_t kPleSlotElems =
    static_cast<std::size_t>(dims::kPleConvState) * dims::kStreamHidden;
constexpr std::size_t kPleSlotBytes = kPleSlotElems * sizeof(__nv_bfloat16);

int32_t round_capacity(int32_t tokens) {
  if (tokens <= 0) throw std::invalid_argument("max_context must be positive");
  const int32_t page = kernels::kQsaKvPageTokens;
  if (tokens > std::numeric_limits<int32_t>::max() - (page - 1))
    throw std::invalid_argument("max_context exceeds the page-aligned position range");
  return (tokens + page - 1) / page * page;
}

int32_t validate_parallel(int32_t max_parallel) {
  if (max_parallel < 1 || max_parallel > dims::kMaxStepTokens) {
    throw std::invalid_argument("max_parallel must be in [1, 8]");
  }
  return max_parallel;
}

struct Layout {
  std::size_t gdn_pool = 0, gdn_records = 0, gdn_control = 0;
  int32_t num_qsa = kQsaCaches;
  int32_t max_parallel = 1;
  int32_t num_pages = 0;
  std::array<std::size_t, kQsaCaches> kv{}, ring{}, block_keys{};
  std::size_t mrope_ring = 0, ple = 0, page_table = 0, dflash_ring = 0, dflash_slot_bytes = 0,
              total = 0;
  std::size_t gdn_pool_bytes = 0, kv_bytes = 0, ring_bytes = 0, block_keys_bytes = 0;
};

Layout layout(const StateOptions& o) {
  const int32_t cap = round_capacity(o.max_context);
  const int32_t slots = validate_parallel(o.max_parallel);
  Layout l;
  l.num_qsa = o.has_mtp ? kQsaCaches : kMtpCache;
  l.max_parallel = slots;
  l.num_pages = cap / kernels::kQsaKvPageTokens;
  std::size_t off = 0;
  l.gdn_pool_bytes = kernels::gdn_state_pool_bytes(slots, o.tp);
  l.gdn_pool = off;    off = align_up(off + l.gdn_pool_bytes);
  l.gdn_records = off; off = align_up(off + kernels::gdn_records_bytes(o.tp));
  l.gdn_control = off; off = align_up(off + sizeof(kernels::GdnStepControl));
  l.kv_bytes = kernels::qsa_kv_layer_bytes(o.kv_format, cap, o.tp);
  l.ring_bytes = align_up(static_cast<std::size_t>(slots) * kQsaRingSlotBytes);
  l.block_keys_bytes = static_cast<std::size_t>(cap / 4) * 128 * sizeof(__nv_bfloat16);
  for (int i = 0; i < l.num_qsa; ++i) {
    l.kv[std::size_t(i)] = off;         off = align_up(off + l.kv_bytes);
    l.ring[std::size_t(i)] = off;       off = align_up(off + l.ring_bytes);
    l.block_keys[std::size_t(i)] = off; off = align_up(off + l.block_keys_bytes);
  }
  l.mrope_ring = off;
  off = align_up(off + static_cast<std::size_t>(slots) * kMropeRingSlotBytes);
  l.ple = off; off = align_up(off + static_cast<std::size_t>(slots) * kPleSlotBytes);
  l.page_table = off;
  off = align_up(off + static_cast<std::size_t>(slots) * static_cast<std::size_t>(l.num_pages) *
                           sizeof(int32_t));
  if (o.has_dflash) {
    const std::size_t kv_dim = std::size_t(kernels::kDflashKvDim / o.tp);
    const std::size_t layer_kv_bytes =
        std::size_t(kernels::kDflashRingCapacity) * kv_dim * sizeof(__nv_bfloat16);
    l.dflash_slot_bytes = std::size_t(kernels::kDflashLayers) * 2 * layer_kv_bytes;
    l.dflash_ring = off;
    off = align_up(off + static_cast<std::size_t>(slots) * l.dflash_slot_bytes);
  }
  l.total = off;
  return l;
}

}  // namespace

std::size_t ModelState::device_bytes(const StateOptions& options) { return layout(options).total; }

std::vector<PositionRegion> ModelState::position_regions(const StateOptions& options) {
  const Layout l = layout(options);
  const int32_t cap = round_capacity(options.max_context);
  const auto planes = kernels::qsa_kv_planes(options.kv_format, cap, options.tp);
  std::vector<PositionRegion> regions;
  for (int i = 0; i < l.num_qsa; ++i) {
    for (const auto& p : planes)
      if (p.bytes)
        regions.push_back(
            {l.kv[std::size_t(i)] + p.offset, p.bytes, p.bytes / std::size_t(cap)});
    regions.push_back(
        {l.block_keys[std::size_t(i)], l.block_keys_bytes, l.block_keys_bytes / std::size_t(cap)});
  }
  return regions;
}

ModelState::ModelState(const StateOptions& options, void* memory)
    : options_(options),
      capacity_(round_capacity(options.max_context)),
      max_parallel_(validate_parallel(options.max_parallel)) {
  const Layout l = layout(options);
  bytes_ = l.total;
  if (memory) {
    base_ = static_cast<unsigned char*>(memory);
  } else {
    buffer_ = DeviceBuffer(l.total);
    buffer_.fill(0);
    base_ = static_cast<unsigned char*>(buffer_.p);
  }
  auto* base = base_;
  gdn_pool_bytes_ = l.gdn_pool_bytes;
  gdn_pool_ =
      kernels::gdn_state_pool_bind(base + l.gdn_pool, l.gdn_pool_bytes, max_parallel_, options.tp);
  gdn_records_ = kernels::gdn_records_bind(base + l.gdn_records,
                                           kernels::gdn_records_bytes(options.tp), options.tp);
  gdn_control_ = reinterpret_cast<kernels::GdnStepControl*>(base + l.gdn_control);
  num_qsa_caches_ = l.num_qsa;
  for (int i = 0; i < l.num_qsa; ++i) {
    QsaLayerState& q = qsa_[std::size_t(i)];
    q.kv = kernels::qsa_kv_cache_view(options.kv_format, base + l.kv[std::size_t(i)], capacity_,
                                      options.tp);
    q.ring = reinterpret_cast<__nv_bfloat16*>(base + l.ring[std::size_t(i)]);
    q.block_keys = reinterpret_cast<__nv_bfloat16*>(base + l.block_keys[std::size_t(i)]);
  }
  mrope_ring_ = reinterpret_cast<int3*>(base + l.mrope_ring);
  ple_state_ = reinterpret_cast<__nv_bfloat16*>(base + l.ple);
  page_table_ = reinterpret_cast<int32_t*>(base + l.page_table);
  if (options.has_dflash) {
    dflash_ring_base_ = base + l.dflash_ring;
    dflash_slot_bytes_ = l.dflash_slot_bytes;
    dflash_slot_stride_elems_ = dflash_slot_bytes_ / sizeof(__nv_bfloat16);
    const std::size_t elems =
        std::size_t(kernels::kDflashRingCapacity) * std::size_t(kernels::kDflashKvDim / options.tp);
    auto* p = reinterpret_cast<__nv_bfloat16*>(dflash_ring_base_);
    for (int i = 0; i < kernels::kDflashLayers; ++i) {
      dflash_k_[std::size_t(i)] = p;
      p += elems;
      dflash_v_[std::size_t(i)] = p;
      p += elems;
    }
  }
  // Default slot 0 to identity page table so callers that never program page_table work seamlessly.
  std::vector<int32_t> ident(static_cast<std::size_t>(num_pages()));
  std::iota(ident.begin(), ident.end(), 0);
  CUDA_CHECK(cudaMemcpy(page_table_, ident.data(), ident.size() * sizeof(int32_t),
                        cudaMemcpyHostToDevice));
}

void ModelState::reset(cudaStream_t stream) {
  std::size_t at = 0;
  for (const PositionRegion& r : position_regions(options_)) {
    if (r.offset > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, r.offset - at, stream));
    at = std::max(at, r.offset + r.bytes);
  }
  if (bytes_ > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, bytes_ - at, stream));
  const kernels::GdnStepControl control{0, 0, 0, 0};
  CUDA_CHECK(
      cudaMemcpyAsync(gdn_control_, &control, sizeof(control), cudaMemcpyHostToDevice, stream));
  std::vector<int32_t> ident(static_cast<std::size_t>(num_pages()));
  std::iota(ident.begin(), ident.end(), 0);
  CUDA_CHECK(cudaMemcpyAsync(page_table_, ident.data(), ident.size() * sizeof(int32_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void ModelState::reset_slot(int32_t slot, cudaStream_t stream) {
  if (slot < 0 || slot >= max_parallel_) throw std::out_of_range("slot out of range");
  for (const Region& reg : snapshot_regions(slot)) {
    CUDA_CHECK(cudaMemsetAsync(reg.data, 0, reg.bytes, stream));
  }
}

float* ModelState::gdn_recurrent(int32_t gdn_layer, int32_t slot) const {
  return kernels::gdn_recurrent_state(gdn_pool_, slot, gdn_layer);
}

__nv_bfloat16* ModelState::gdn_conv(int32_t gdn_layer, int32_t slot) const {
  return kernels::gdn_conv_state(gdn_pool_, slot, gdn_layer);
}

__nv_bfloat16* ModelState::qsa_ring(int32_t cache, int32_t slot) const {
  if (slot < 0 || slot >= max_parallel_) throw std::out_of_range("slot out of range");
  return qsa_.at(std::size_t(cache)).ring + static_cast<std::size_t>(slot) * kQsaRingSlotElems;
}

int3* ModelState::mrope_ring(int32_t slot) const {
  if (slot < 0 || slot >= max_parallel_) throw std::out_of_range("slot out of range");
  return mrope_ring_ + static_cast<std::size_t>(slot) * kMropeRingSlotElems;
}

__nv_bfloat16* ModelState::ple_conv_state(int32_t slot) const {
  if (slot < 0 || slot >= max_parallel_) throw std::out_of_range("slot out of range");
  return ple_state_ + static_cast<std::size_t>(slot) * kPleSlotElems;
}

int32_t* ModelState::page_table_row(int32_t slot) const {
  if (slot < 0 || slot >= max_parallel_) throw std::out_of_range("slot out of range");
  return page_table_ + static_cast<std::size_t>(slot) * static_cast<std::size_t>(num_pages());
}

void ModelState::set_page_table(int32_t slot, const int32_t* host_pages, int32_t count,
                                cudaStream_t stream) {
  if (slot < 0 || slot >= max_parallel_) throw std::out_of_range("slot out of range");
  if (count < 0 || count > num_pages()) throw std::out_of_range("page_table count out of range");
  if (count == 0) return;
  CUDA_CHECK(cudaMemcpyAsync(page_table_row(slot), host_pages,
                             static_cast<std::size_t>(count) * sizeof(int32_t),
                             cudaMemcpyHostToDevice, stream));
}

__nv_bfloat16* ModelState::dflash_k_ring(int32_t layer, int32_t slot) const {
  if (slot < 0 || slot >= max_parallel_) throw std::out_of_range("slot out of range");
  return dflash_k_.at(std::size_t(layer)) +
         static_cast<std::size_t>(slot) * dflash_slot_stride_elems_;
}

__nv_bfloat16* ModelState::dflash_v_ring(int32_t layer, int32_t slot) const {
  if (slot < 0 || slot >= max_parallel_) throw std::out_of_range("slot out of range");
  return dflash_v_.at(std::size_t(layer)) +
         static_cast<std::size_t>(slot) * dflash_slot_stride_elems_;
}

std::vector<ModelState::Region> ModelState::snapshot_regions(int32_t slot) const {
  if (slot < 0 || slot >= max_parallel_) throw std::out_of_range("slot out of range");
  std::vector<Region> r;
  r.reserve(std::size_t(4 + num_qsa_caches_ + (options_.has_dflash ? 1 : 0)));
  const std::size_t gdn_rec_bytes = kernels::gdn_state_slot_recurrent_bytes(options_.tp);
  const std::size_t gdn_conv_bytes = kernels::gdn_state_slot_conv_bytes(options_.tp);
  r.push_back({reinterpret_cast<unsigned char*>(gdn_pool_.recurrent) +
                   static_cast<std::size_t>(slot) * gdn_rec_bytes,
               gdn_rec_bytes});
  r.push_back({reinterpret_cast<unsigned char*>(gdn_pool_.conv) +
                   static_cast<std::size_t>(slot) * gdn_conv_bytes,
               gdn_conv_bytes});
  r.push_back({ple_conv_state(slot), kPleSlotBytes});
  for (int i = 0; i < num_qsa_caches_; ++i) {
    r.push_back({qsa_ring(i, slot), kQsaRingSlotBytes});
  }
  r.push_back({mrope_ring(slot), kMropeRingSlotBytes});
  if (options_.has_dflash && dflash_slot_bytes_ > 0) {
    r.push_back({dflash_ring_base_ + static_cast<std::size_t>(slot) * dflash_slot_bytes_,
                 dflash_slot_bytes_});
  }
  return r;
}

}  // namespace qwengine::model
