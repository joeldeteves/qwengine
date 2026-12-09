#pragma once

// Decode/verify steps. One CUDA graph per (width T = 1..8, greedy) per TP rank runs single-slot
// speculative decode/verify for any sequence slot, and one CUDA graph per width B = 2..max_parallel
// per TP rank runs true batched decode across B independent sequence slots.
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/host_memory.h"
#include "kernels/head/head.h"
#include "model/runtime.h"
#include "model/step_kernels.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>

namespace qwengine::model {

struct StepResult {
  int32_t licensed[kStepMaxTokens] = {};
  int32_t count = 0;     // licensed tokens (accepted + 1)
  int32_t accepted = 0;  // accepted drafts
  int32_t mtp_drafts[kStepMaxTokens] = {};
  int32_t mtp_count = 0;  // valid drafts; zero when drafting would exceed the context
  TreeSpecDev next_tree{};  // populated when mtp_tree is active
  float target_gap[kStepMaxTokens] = {};  // populated only with logit diagnostics enabled
  double seconds = 0;    // launch -> outputs available
  [[nodiscard]] std::span<const int32_t> tokens() const { return {licensed, std::size_t(count)}; }
};

struct BatchedSlotInput {
  int32_t slot = 0;
  int32_t token = 0;
};

struct BatchedStepResult {
  int32_t sampled[kStepMaxParallel] = {};
  int32_t count = 0;
  double seconds = 0;
};

class StepRunner {
 public:
  StepRunner(ModelRuntime& rt, bool use_graphs, bool mtp, bool logit_diagnostics = false,
             bool dflash = false);
  StepRunner(const StepRunner&) = delete;
  StepRunner& operator=(const StepRunner&) = delete;

  [[nodiscard]] bool mtp() const noexcept { return mtp_; }
  [[nodiscard]] bool dflash() const noexcept { return dflash_; }

  // Sampling parameters for `slot`; resets that slot's generated-token counts (penalties).
  void set_sampling(const kernels::SamplingConfig& config, int32_t slot = 0);

  // After a prefill on `slot`: logits of the last prefilled row, sample the first generated token,
  // and (MTP/DFlash2) draft. `length` = committed tokens (= prompt length).
  StepResult first_token(int32_t length, int32_t slot = 0);

  // One decode (k = 0) or verify step on `slot`: tokens [anchor, drafts[0..k)] at positions
  // rt.position(slot) .. +k. Commits the licensed tokens into the runtime (position/history).
  // When `loop4hc_active` is false (e.g. post-</think> in thinking-only mode), runs 1 core pass.
  StepResult step(int32_t anchor, std::span<const int32_t> drafts, bool mtp_drafts = false,
                  int32_t slot = 0, bool loop4hc_active = true, const TreeSpecDev* tree = nullptr);

  // True batched decode step across B = batch.size() independent sequence slots (1 token per slot).
  // Commits each slot's input token into the runtime and returns the B sampled next tokens.
  BatchedStepResult step_batched(std::span<const BatchedSlotInput> batch,
                                 bool loop4hc_active = true);

  // Drops captured graphs (e.g. after KV/state reallocation or paged-mode change).
  void reset_graphs();

 private:
  void check_slot(int32_t slot) const;
  void ensure_paged_mode_graphs();
  void enqueue_step_rank0(int32_t T, cudaStream_t s, bool draft, bool raw_greedy,
                          bool loop4hc_active);
  void enqueue_step_rank1(int32_t T, cudaStream_t s, bool draft, bool raw_greedy,
                          bool loop4hc_active);
  void enqueue_step_tp2_eager(int32_t T, bool draft, bool raw_greedy, bool loop4hc_active);
  void enqueue_batched_rank0(int32_t B, cudaStream_t s, bool loop4hc_active);
  void enqueue_batched_rank1(int32_t B, cudaStream_t s, bool loop4hc_active);
  void enqueue_batched_tp2_eager(int32_t B, bool loop4hc_active);
  void enqueue_mtp_rank0(int32_t T, const float* x_src, cudaStream_t s, bool transition_done,
                         bool raw_greedy);
  void enqueue_mtp_tree_rank0(int32_t T, const float* x_src, cudaStream_t s);
  void enqueue_mtp_rank1(int32_t T, const float* x_src, cudaStream_t s);
  void draft_tokens(int32_t rows, const int32_t* positions, int32_t overlay_len,
                    kernels::DraftDistribution* dist, cudaStream_t s);
  void draft_and_advance(const int32_t* position, int32_t slot, kernels::DraftDistribution* dist,
                         const float* src_hidden, float* dst_hidden, cudaStream_t s,
                         bool raw_greedy);
  StepResult finish(double seconds, bool draft, int32_t slot);

  ModelRuntime& rt_;
  bool use_graphs_;
  bool mtp_;
  bool mtp_tree_;
  bool dflash_;
  bool logit_diagnostics_;
  int32_t max_parallel_ = 1;
  bool captured_paged_mode_ = false;
  std::array<bool, kStepMaxParallel> slot_raw_greedy_{};
  std::array<DeviceBuffer, 2> dev_{};
  MappedHostBuffer host_;  // StepInDev, StepOutDev, BatchedStepInDev, BatchedStepOutDev
  std::array<StepInDev*, 2> in_dev_{nullptr, nullptr};
  std::array<StepOutDev*, 2> out_dev_{nullptr, nullptr};
  std::array<BatchedStepInDev*, 2> batched_in_dev_{nullptr, nullptr};
  std::array<BatchedStepOutDev*, 2> batched_out_dev_{nullptr, nullptr};
  std::array<StepScratch*, 2> scratch_{nullptr, nullptr};
  StepDraftDists* dists_ = nullptr;
  StepDraftDists* slot_dists_ = nullptr;
  std::array<kernels::SamplingConfig*, 2> config_dev_{nullptr, nullptr};
  std::array<kernels::SamplingConfig*, 2> configs_dev_{nullptr, nullptr};
  std::array<int32_t*, 2> token_counts_{nullptr, nullptr};
  std::array<float*, 2> x_ar_{nullptr, nullptr};
  StepInDev* in_host_ = nullptr;
  StepOutDev* out_host_ = nullptr;
  BatchedStepInDev* batched_in_host_ = nullptr;
  BatchedStepOutDev* batched_out_host_ = nullptr;
  const StepInDev* in_mapped_ = nullptr;  // device aliases of host buffers
  StepOutDev* out_mapped_ = nullptr;
  const BatchedStepInDev* batched_in_mapped_ = nullptr;
  BatchedStepOutDev* batched_out_mapped_ = nullptr;
  std::array<std::array<int32_t, kStepMaxTokens>, kStepMaxParallel> last_mtp_{};
  std::array<int32_t, kStepMaxParallel> last_mtp_count_{};
  // Single-slot graphs: [rank][loop_mode (0=1-pass, 1=loop4hc)][raw_greedy ? 1 : 0][T]
  std::array<
      std::array<std::array<std::array<std::unique_ptr<DecodeGraphExecutable>, kStepMaxTokens + 1>,
                            2>,
                 2>,
      2>
      graphs_{};
  // Batched decode graphs: [rank][loop_mode (0=1-pass, 1=loop4hc)][B]
  std::array<std::array<std::array<std::unique_ptr<DecodeGraphExecutable>, kStepMaxParallel + 1>, 2>,
             2>
      batched_graphs_{};
};

}  // namespace qwengine::model
