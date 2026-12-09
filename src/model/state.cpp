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
constexpr std::size_t kQsaRingSlotElems =
    static_cast<std::size_t>(kernels::kQsaIndexerRing) * 128;
constexpr std::size_t kQsaRingSlotBytes = kQsaRingSlotElems * sizeof(__nv_bfloat16);
constexpr std::size_t kMropeRingSlotElems = static_cast<std::size_t>(kernels::kQsaIndexerRing);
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
  if (max_parallel < 1 || max_parallel > dims::kMaxParallel) {
    throw std::invalid_argument("max_parallel must be in [1, 8]");
  }
  return max_parallel;
}

struct CoreCounts {
  int32_t passes = 1;
  int32_t core_gdn_base = 0;
  int32_t core_gdn_count = 0;
  int32_t core_qsa_base = 0;
  int32_t core_qsa_count = 0;
  int32_t num_gdn = dims::kGdnLayers;
  int32_t num_main_qsa = dims::kQsaLayers;
};

CoreCounts compute_core_counts(const StateOptions& o) {
  if (o.loop4hc_passes < 1 || o.loop4hc_passes > 4) {
    throw std::invalid_argument("loop4hc_passes must be in [1, 4]");
  }
  CoreCounts c;
  c.passes = o.loop4hc_passes;
  if (o.loop4hc_passes == 1) return c;
  if (o.core_start < 0 || o.core_end <= o.core_start || o.core_end > dims::kLayers) {
    throw std::invalid_argument("invalid Loop4-HC core layer range");
  }
  bool first_gdn = true;
  bool first_qsa = true;
  for (int32_t l = o.core_start; l < o.core_end; ++l) {
    if (dims::is_qsa_layer(l)) {
      if (first_qsa) {
        c.core_qsa_base = dims::qsa_index(l);
        first_qsa = false;
      }
      ++c.core_qsa_count;
    } else {
      if (first_gdn) {
        c.core_gdn_base = dims::gdn_index(l);
        first_gdn = false;
      }
      ++c.core_gdn_count;
    }
  }
  c.num_gdn = dims::kGdnLayers + (o.loop4hc_passes - 1) * c.core_gdn_count;
  c.num_main_qsa = dims::kQsaLayers + (o.loop4hc_passes - 1) * c.core_qsa_count;
  return c;
}

struct Layout {
  std::size_t gdn_pool = 0, gdn_records = 0, gdn_control = 0;
  CoreCounts core{};
  int32_t num_qsa = kQsaCaches;
  int32_t max_parallel = 1;
  int32_t num_pages = 0;
  std::vector<std::size_t> kv, ring, block_keys;
  std::size_t mrope_ring = 0, ple = 0, page_table = 0, dflash_ring = 0, dflash_slot_bytes = 0,
              total = 0;
  std::size_t gdn_pool_bytes = 0, kv_bytes = 0, ring_bytes = 0, block_keys_bytes = 0;
};

Layout layout(const StateOptions& o) {
  const int32_t cap = round_capacity(o.max_context);
  const int32_t slots = validate_parallel(o.max_parallel);
  Layout l;
  l.core = compute_core_counts(o);
  l.num_qsa = l.core.num_main_qsa + (o.has_mtp ? 1 : 0);
  l.max_parallel = slots;
  l.num_pages = cap / kernels::kQsaKvPageTokens;
  l.kv.resize(std::size_t(l.num_qsa));
  l.ring.resize(std::size_t(l.num_qsa));
  l.block_keys.resize(std::size_t(l.num_qsa));
  std::size_t off = 0;
  l.gdn_pool_bytes = kernels::gdn_state_pool_bytes(slots, o.tp, l.core.num_gdn);
  l.gdn_pool = off;    off = align_up(off + l.gdn_pool_bytes);
  l.gdn_records = off; off = align_up(off + kernels::gdn_records_bytes(o.tp, l.core.num_gdn));
  l.gdn_control = off; off = align_up(off + sizeof(kernels::GdnStepControl));
  l.kv_bytes = kernels::qsa_kv_layer_bytes(o.kv_format, cap, o.tp);
  const int32_t eff_mtp_tp = (o.mtp_tp > 0) ? o.mtp_tp : o.tp;
  const std::size_t mtp_kv_bytes = kernels::qsa_kv_layer_bytes(o.kv_format, cap, eff_mtp_tp);
  l.ring_bytes = align_up(static_cast<std::size_t>(slots) * kQsaRingSlotBytes);
  l.block_keys_bytes = static_cast<std::size_t>(cap / 4) * 128 * sizeof(__nv_bfloat16);
  for (int i = 0; i < l.num_qsa; ++i) {
    const std::size_t kv_sz = (i == l.core.num_main_qsa) ? mtp_kv_bytes : l.kv_bytes;
    l.kv[std::size_t(i)] = off;         off = align_up(off + kv_sz);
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
  const int32_t eff_mtp_tp = (options.mtp_tp > 0) ? options.mtp_tp : options.tp;
  const auto mtp_planes = kernels::qsa_kv_planes(options.kv_format, cap, eff_mtp_tp);
  std::vector<PositionRegion> regions;
  for (int i = 0; i < l.num_qsa; ++i) {
    const auto& pl = (i == l.core.num_main_qsa) ? mtp_planes : planes;
    for (const auto& p : pl)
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
  num_gdn_layers_ = l.core.num_gdn;
  num_main_qsa_ = l.core.num_main_qsa;
  core_gdn_base_ = l.core.core_gdn_base;
  core_gdn_count_ = l.core.core_gdn_count;
  core_qsa_base_ = l.core.core_qsa_base;
  core_qsa_count_ = l.core.core_qsa_count;
  gdn_pool_bytes_ = l.gdn_pool_bytes;
  gdn_pool_ = kernels::gdn_state_pool_bind(base + l.gdn_pool, l.gdn_pool_bytes, max_parallel_,
                                           options.tp, num_gdn_layers_);
  gdn_records_ = kernels::gdn_records_bind(
      base + l.gdn_records, kernels::gdn_records_bytes(options.tp, num_gdn_layers_), options.tp,
      num_gdn_layers_);
  gdn_control_ = reinterpret_cast<kernels::GdnStepControl*>(base + l.gdn_control);
  num_qsa_caches_ = l.num_qsa;
  qsa_.resize(std::size_t(l.num_qsa));
  qsa_kv_offsets_ = l.kv;
  const int32_t eff_mtp_tp = (options.mtp_tp > 0) ? options.mtp_tp : options.tp;
  for (int i = 0; i < l.num_qsa; ++i) {
    QsaLayerState& q = qsa_[std::size_t(i)];
    const int32_t qtp = (i == l.core.num_main_qsa) ? eff_mtp_tp : options.tp;
    q.kv = kernels::qsa_kv_cache_view(options.kv_format, base + l.kv[std::size_t(i)], capacity_,
                                      qtp);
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

int32_t ModelState::virtual_gdn_layer(int32_t layer, int32_t pass) const {
  if (layer < 0 || layer >= dims::kLayers || dims::is_qsa_layer(layer)) {
    throw std::out_of_range("virtual_gdn_layer: not a GDN layer");
  }
  const int32_t base_gi = dims::gdn_index(layer);
  if (pass == 0) return base_gi;
  if (pass < 0 || pass >= options_.loop4hc_passes || layer < options_.core_start ||
      layer >= options_.core_end) {
    throw std::out_of_range("virtual_gdn_layer: pass/layer out of core range");
  }
  return dims::kGdnLayers + (pass - 1) * core_gdn_count_ + (base_gi - core_gdn_base_);
}

int32_t ModelState::virtual_qsa_cache(int32_t layer, int32_t pass) const {
  if (layer < 0 || layer >= dims::kLayers || !dims::is_qsa_layer(layer)) {
    throw std::out_of_range("virtual_qsa_cache: not a QSA layer");
  }
  const int32_t base_qi = dims::qsa_index(layer);
  if (pass == 0) return base_qi;
  if (pass < 0 || pass >= options_.loop4hc_passes || layer < options_.core_start ||
      layer >= options_.core_end) {
    throw std::out_of_range("virtual_qsa_cache: pass/layer out of core range");
  }
  return dims::kQsaLayers + (pass - 1) * core_qsa_count_ + (base_qi - core_qsa_base_);
}

void ModelState::fork_core_pass0_to_extra_passes(int32_t slot, int32_t pos0, int32_t T,
                                                 const int32_t* host_page_table,
                                                 int32_t page_table_len,
                                                 cudaStream_t stream) const {
  if (options_.loop4hc_passes <= 1 || T <= 0) return;
  if (slot < 0 || slot >= max_parallel_) throw std::out_of_range("slot out of range");

  // 1. Copy GDN recurrent & conv state for all core GDN layers from pass 0 to passes 1..P-1.
  const std::size_t rec_layer_bytes =
      (options_.tp == 1 ? kernels::gdn_dims::Sharded<1>::kRecurrentLayerElems
                        : kernels::gdn_dims::Sharded<2>::kRecurrentLayerElems) *
      sizeof(float);
  const std::size_t conv_layer_bytes =
      (options_.tp == 1 ? kernels::gdn_dims::Sharded<1>::kConvLayerElems
                        : kernels::gdn_dims::Sharded<2>::kConvLayerElems) *
      sizeof(__nv_bfloat16);
  for (int32_t p = 1; p < options_.loop4hc_passes; ++p) {
    const int32_t dst_gdn_base = dims::kGdnLayers + (p - 1) * core_gdn_count_;
    CUDA_CHECK(cudaMemcpyAsync(gdn_recurrent(dst_gdn_base, slot),
                               gdn_recurrent(core_gdn_base_, slot),
                               static_cast<std::size_t>(core_gdn_count_) * rec_layer_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(gdn_conv(dst_gdn_base, slot), gdn_conv(core_gdn_base_, slot),
                               static_cast<std::size_t>(core_gdn_count_) * conv_layer_bytes,
                               cudaMemcpyDeviceToDevice, stream));
  }

  // 2. Copy QSA raw-key rings, KV pages, and indexer block_keys for touched pages [pos0, pos0+T).
  const int32_t first_lp = pos0 / kernels::kQsaKvPageTokens;
  const int32_t last_lp = (pos0 + T - 1) / kernels::kQsaKvPageTokens;
  const auto planes = kernels::qsa_kv_planes(options_.kv_format, capacity_, options_.tp);
  const int32_t total_pages = num_pages();
  const std::size_t bk_page_bytes =
      static_cast<std::size_t>(kernels::kQsaKvPageTokens / 4) * 128 * sizeof(__nv_bfloat16);

  for (int32_t i = 0; i < core_qsa_count_; ++i) {
    const int32_t src_qi = core_qsa_base_ + i;
    const unsigned char* src_kv_base = base_ + qsa_kv_offsets_[std::size_t(src_qi)];
    const unsigned char* src_bk =
        reinterpret_cast<const unsigned char*>(qsa_[std::size_t(src_qi)].block_keys);

    for (int32_t p = 1; p < options_.loop4hc_passes; ++p) {
      const int32_t dst_qi = dims::kQsaLayers + (p - 1) * core_qsa_count_ + i;
      unsigned char* dst_kv_base = base_ + qsa_kv_offsets_[std::size_t(dst_qi)];
      unsigned char* dst_bk =
          reinterpret_cast<unsigned char*>(qsa_[std::size_t(dst_qi)].block_keys);

      CUDA_CHECK(cudaMemcpyAsync(qsa_ring(dst_qi, slot), qsa_ring(src_qi, slot), kQsaRingSlotBytes,
                                 cudaMemcpyDeviceToDevice, stream));

      if (host_page_table == nullptr) {
        const std::size_t page_count = static_cast<std::size_t>(last_lp - first_lp + 1);
        for (const auto& pl : planes) {
          if (pl.bytes == 0) continue;
          const std::size_t page_bytes = pl.bytes / static_cast<std::size_t>(total_pages);
          const std::size_t off = pl.offset + static_cast<std::size_t>(first_lp) * page_bytes;
          CUDA_CHECK(cudaMemcpyAsync(dst_kv_base + off, src_kv_base + off,
                                     page_count * page_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        const std::size_t bk_off = static_cast<std::size_t>(first_lp) * bk_page_bytes;
        CUDA_CHECK(cudaMemcpyAsync(dst_bk + bk_off, src_bk + bk_off, page_count * bk_page_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
      } else {
        for (int32_t lp = first_lp; lp <= last_lp; ++lp) {
          if (lp < 0 || lp >= page_table_len) {
            throw std::out_of_range("fork_core_pass0_to_extra_passes: logical page out of range");
          }
          const int32_t phys = host_page_table[lp];
          for (const auto& pl : planes) {
            if (pl.bytes == 0) continue;
            const std::size_t page_bytes = pl.bytes / static_cast<std::size_t>(total_pages);
            const std::size_t off = pl.offset + static_cast<std::size_t>(phys) * page_bytes;
            CUDA_CHECK(cudaMemcpyAsync(dst_kv_base + off, src_kv_base + off, page_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
          }
          const std::size_t bk_off = static_cast<std::size_t>(phys) * bk_page_bytes;
          CUDA_CHECK(cudaMemcpyAsync(dst_bk + bk_off, src_bk + bk_off, bk_page_bytes,
                                     cudaMemcpyDeviceToDevice, stream));
        }
      }
    }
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
  if (host_page_tables_.size() < static_cast<std::size_t>(max_parallel_)) {
    host_page_tables_.resize(static_cast<std::size_t>(max_parallel_));
  }
  host_page_tables_[static_cast<std::size_t>(slot)].assign(host_pages, host_pages + count);
  if (count == 0) return;
  CUDA_CHECK(cudaMemcpyAsync(page_table_row(slot), host_pages,
                             static_cast<std::size_t>(count) * sizeof(int32_t),
                             cudaMemcpyHostToDevice, stream));
}

void ModelState::fork_core_pass0_to_extra_passes(int32_t slot, int32_t pos0, int32_t T, bool paged,
                                                 cudaStream_t stream) const {
  if (!paged) {
    fork_core_pass0_to_extra_passes(slot, pos0, T, nullptr, 0, stream);
    return;
  }
  if (slot < 0 || slot >= static_cast<int32_t>(host_page_tables_.size())) {
    throw std::out_of_range("fork_core_pass0_to_extra_passes: host page table not set for slot");
  }
  const auto& pt = host_page_tables_[static_cast<std::size_t>(slot)];
  fork_core_pass0_to_extra_passes(slot, pos0, T, pt.data(), static_cast<int32_t>(pt.size()),
                                  stream);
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
  const std::size_t gdn_rec_bytes =
      kernels::gdn_state_slot_recurrent_bytes(options_.tp, num_gdn_layers_);
  const std::size_t gdn_conv_bytes =
      kernels::gdn_state_slot_conv_bytes(options_.tp, num_gdn_layers_);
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
