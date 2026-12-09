#pragma once

// Persistent device state for up to `max_parallel` concurrent sequence slots backed by a unified
// paged QSA KV + indexer pool: GDN recurrent/conv state pool and verify records, unified paged QSA
// KV caches and block-key arrays (10 main layers + optional MTP layer), per-slot QSA raw-key rings,
// per-slot PLE conv state, per-slot DFlash2 sliding-window KV rings, and device page tables.
#include "core/arena.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwengine::model {

// Base QSA cache counts (pass 0 main QSA layers 0..9, MTP = 10 when loop4hc_passes == 1).
inline constexpr int32_t kQsaCaches = 11;
inline constexpr int32_t kMtpCache = 10;

struct StateOptions {
  int32_t max_context = 131072;  // total KV pool tokens (rounded up to whole 64-token pages)
  kernels::QsaKvFormat kv_format = kernels::QsaKvFormat::K8V8;
  bool has_mtp = true;
  bool has_dflash = false;
  int32_t tp = 1;
  int32_t mtp_tp = 0;  // 0 => same as tp; 1 => rank-0 unsharded MTP KV cache
  int32_t max_parallel = 1;  // concurrent sequence slots (1..8)
  // Loop4-HC recurrent core geometry (loop4hc_passes == 1 => stock 30 GDN / 10 QSA layout).
  int32_t loop4hc_passes = 1;
  int32_t core_start = 12;
  int32_t core_end = 28;
};

struct QsaLayerState {
  kernels::QsaKvCache kv;
  __nv_bfloat16* ring = nullptr;        // [max_parallel][16][128]
  __nv_bfloat16* block_keys = nullptr;  // [num_pages * 16][128]
};

// A position-major plane of the state: tokens < n occupy its first
// ceil(n / 64) * 64 * bytes_per_token bytes.
struct PositionRegion {
  std::size_t offset = 0;  // from the start of the state allocation
  std::size_t bytes = 0;
  std::size_t bytes_per_token = 0;
};

class ModelState {
 public:
  static std::size_t device_bytes(const StateOptions& options);
  // Every KV plane and indexer block-key array (address order).
  static std::vector<PositionRegion> position_regions(const StateOptions& options);

  // `memory`: device_bytes(options) zero-filled, 256-byte aligned device bytes owned by the caller;
  // null allocates them.
  explicit ModelState(const StateOptions& options, void* memory = nullptr);
  ModelState(const ModelState&) = delete;
  ModelState& operator=(const ModelState&) = delete;

  // Reset all slots: zeroes everything outside position_regions, resets GDN step control to slot 0,
  // and initializes page_table_[0] to the identity mapping 0..num_pages()-1.
  void reset(cudaStream_t stream);

  // Reset one slot's recurrent/ring state (GDN recurrent+conv, PLE conv, QSA rings, DFlash2 ring).
  void reset_slot(int32_t slot, cudaStream_t stream);

  [[nodiscard]] int32_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] int32_t num_pages() const noexcept { return capacity_ / kernels::kQsaKvPageTokens; }
  [[nodiscard]] int32_t max_blocks() const noexcept { return capacity_ / 4; }
  [[nodiscard]] int32_t max_parallel() const noexcept { return max_parallel_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] kernels::QsaKvFormat kv_format() const noexcept { return options_.kv_format; }

  // GDN: `max_parallel` state slots (the verify fold commits in place, source == destination).
  [[nodiscard]] const kernels::GdnStatePool& gdn_pool() const noexcept { return gdn_pool_; }
  [[nodiscard]] const kernels::GdnRecords& gdn_records() const noexcept { return gdn_records_; }
  [[nodiscard]] kernels::GdnStepControl* gdn_control() const noexcept { return gdn_control_; }
  [[nodiscard]] float* gdn_recurrent(int32_t gdn_layer, int32_t slot = 0) const;
  [[nodiscard]] __nv_bfloat16* gdn_conv(int32_t gdn_layer, int32_t slot = 0) const;

  [[nodiscard]] int32_t loop4hc_passes() const noexcept { return options_.loop4hc_passes; }
  [[nodiscard]] int32_t num_gdn_layers() const noexcept { return num_gdn_layers_; }
  [[nodiscard]] int32_t num_main_qsa_caches() const noexcept { return num_main_qsa_; }
  [[nodiscard]] int32_t num_qsa_caches() const noexcept { return num_qsa_caches_; }
  [[nodiscard]] int32_t mtp_cache_index() const noexcept { return num_main_qsa_; }

  // Virtual state indices for decoder layer `l` (0..39) on Loop4-HC pass `pass` (0..passes-1).
  [[nodiscard]] int32_t virtual_gdn_layer(int32_t layer, int32_t pass = 0) const;
  [[nodiscard]] int32_t virtual_qsa_cache(int32_t layer, int32_t pass = 0) const;

  // Prompt-Split helper: copies core pass-0 QSA KV/block_keys (for pages covering [pos0, pos0+T)),
  // QSA raw-key rings, and GDN recurrent/conv states for `slot` into extra passes 1..passes-1.
  // When `host_page_table` is nullptr, logical pages map identically to physical pages.
  void fork_core_pass0_to_extra_passes(int32_t slot, int32_t pos0, int32_t T,
                                       const int32_t* host_page_table, int32_t page_table_len,
                                       cudaStream_t stream) const;
  void fork_core_pass0_to_extra_passes(int32_t slot, int32_t pos0, int32_t T, bool paged,
                                       cudaStream_t stream) const;

  [[nodiscard]] const QsaLayerState& qsa(int32_t cache) const { return qsa_.at(std::size_t(cache)); }
  [[nodiscard]] __nv_bfloat16* qsa_ring(int32_t cache, int32_t slot = 0) const;
  [[nodiscard]] int3* mrope_ring_base() const noexcept { return mrope_ring_; }
  [[nodiscard]] int3* mrope_ring(int32_t slot = 0) const;

  // PLE conv state bf16 [max_parallel][9][8192] (oldest first per slot).
  [[nodiscard]] __nv_bfloat16* ple_conv_state_base() const noexcept { return ple_state_; }
  [[nodiscard]] __nv_bfloat16* ple_conv_state(int32_t slot = 0) const;

  // Device page table: int32 [max_parallel][num_pages()].
  [[nodiscard]] int32_t* page_table_base() const noexcept { return page_table_; }
  [[nodiscard]] int32_t* page_table_row(int32_t slot) const;
  void set_page_table(int32_t slot, const int32_t* host_pages, int32_t count, cudaStream_t stream);

  // DFlash2 sliding-window KV ring buffers: slot-major [max_parallel][5][2][ring_cap][256].
  [[nodiscard]] bool has_dflash() const noexcept { return options_.has_dflash; }
  [[nodiscard]] std::size_t dflash_slot_stride_elems() const noexcept {
    return dflash_slot_stride_elems_;
  }
  [[nodiscard]] __nv_bfloat16* dflash_k_ring(int32_t layer, int32_t slot = 0) const;
  [[nodiscard]] __nv_bfloat16* dflash_v_ring(int32_t layer, int32_t slot = 0) const;

  // Raw device regions for session/prefix snapshots of `slot`: (pointer, bytes) of everything not
  // position-addressed (GDN slot image, PLE slot state, indexer rings, DFlash2 slot KV ring).
  struct Region {
    void* data;
    std::size_t bytes;
  };
  [[nodiscard]] std::vector<Region> snapshot_regions(int32_t slot = 0) const;

 private:
  StateOptions options_;
  int32_t capacity_ = 0;
  int32_t max_parallel_ = 1;
  int32_t num_gdn_layers_ = kernels::gdn_dims::kLayers;
  int32_t num_main_qsa_ = kMtpCache;
  int32_t num_qsa_caches_ = kQsaCaches;
  int32_t core_gdn_base_ = 0;
  int32_t core_gdn_count_ = 0;
  int32_t core_qsa_base_ = 0;
  int32_t core_qsa_count_ = 0;
  DeviceBuffer buffer_;  // when the state owns its memory
  unsigned char* base_ = nullptr;
  std::size_t bytes_ = 0;
  kernels::GdnStatePool gdn_pool_{};
  kernels::GdnRecords gdn_records_{};
  kernels::GdnStepControl* gdn_control_ = nullptr;
  std::vector<QsaLayerState> qsa_;
  std::vector<std::size_t> qsa_kv_offsets_;
  int3* mrope_ring_ = nullptr;
  __nv_bfloat16* ple_state_ = nullptr;
  int32_t* page_table_ = nullptr;
  std::vector<std::vector<int32_t>> host_page_tables_;
  std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_k_{};
  std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_v_{};
  unsigned char* dflash_ring_base_ = nullptr;
  std::size_t dflash_slot_bytes_ = 0;
  std::size_t dflash_slot_stride_elems_ = 0;
  std::size_t gdn_pool_bytes_ = 0;
};

}  // namespace qwengine::model
