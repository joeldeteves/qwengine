#pragma once

// Decode/verify steps. One CUDA graph per width T (1..8) per TP rank runs: input refresh,
// embedding, the 40 layers (decode or verify pass), final mixer + lm_head, sampling or speculative
// acceptance, the GDN/PLE folds, and (when MTP/DFlash2 is enabled) drafting, then stores the step
// outputs in device-mapped host memory.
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
  float target_gap[kStepMaxTokens] = {};  // populated only with logit diagnostics enabled
  double seconds = 0;    // launch -> outputs available
  [[nodiscard]] std::span<const int32_t> tokens() const { return {licensed, std::size_t(count)}; }
};

class StepRunner {
 public:
  StepRunner(ModelRuntime& rt, bool use_graphs, bool mtp, bool logit_diagnostics = false,
             bool dflash = false);
  StepRunner(const StepRunner&) = delete;
  StepRunner& operator=(const StepRunner&) = delete;

  [[nodiscard]] bool mtp() const noexcept { return mtp_; }
  [[nodiscard]] bool dflash() const noexcept { return dflash_; }

  // Sampling parameters for the request; resets the generated-token counts (penalties).
  void set_sampling(const kernels::SamplingConfig& config);

  // After a prefill: logits of the last prefilled row, sample the first generated token, and
  // (MTP/DFlash2) draft. `length` = committed tokens (= prompt length).
  StepResult first_token(int32_t length);

  // One decode (k = 0) or verify step: tokens [anchor, drafts[0..k)] at positions
  // rt.position() .. +k. Commits the licensed tokens into the runtime (position/history).
  StepResult step(int32_t anchor, std::span<const int32_t> drafts, bool mtp_drafts = false);

  // Drops captured graphs (e.g. after the KV/state buffers were reallocated).
  void reset_graphs();

 private:
  void enqueue_step_rank0(int32_t T, cudaStream_t s, bool draft);
  void enqueue_step_rank1(int32_t T, cudaStream_t s, bool draft);
  void enqueue_step_tp2_eager(int32_t T, bool draft);
  void enqueue_mtp_rank0(int32_t T, const float* x_src, cudaStream_t s, bool transition_done);
  void enqueue_mtp_rank1(int32_t T, const float* x_src, cudaStream_t s);
  void draft_tokens(int32_t rows, const int32_t* positions, int32_t overlay_len,
                    kernels::DraftDistribution* dist, cudaStream_t s);
  void draft_and_advance(const int32_t* position, int32_t slot, kernels::DraftDistribution* dist,
                         const float* src_hidden, float* dst_hidden, cudaStream_t s);
  StepResult finish(double seconds, bool draft);

  ModelRuntime& rt_;
  bool use_graphs_;
  bool mtp_;
  bool dflash_;
  bool logit_diagnostics_;
  bool raw_greedy_ = true;
  std::array<DeviceBuffer, 2> dev_{};
  MappedHostBuffer host_;  // StepInDev, then StepOutDev
  std::array<StepInDev*, 2> in_dev_{nullptr, nullptr};
  std::array<StepOutDev*, 2> out_dev_{nullptr, nullptr};
  std::array<StepScratch*, 2> scratch_{nullptr, nullptr};
  StepDraftDists* dists_ = nullptr;
  kernels::SamplingConfig* config_dev_ = nullptr;
  int32_t* token_counts_ = nullptr;
  std::array<float*, 2> x_ar_{nullptr, nullptr};
  StepInDev* in_host_ = nullptr;
  StepOutDev* out_host_ = nullptr;
  const StepInDev* in_mapped_ = nullptr;  // device aliases of in_host_ / out_host_
  StepOutDev* out_mapped_ = nullptr;
  std::array<int32_t, kStepMaxTokens> last_mtp_{};  // drafts of the previous result (dists_->next)
  int32_t last_mtp_count_ = 0;
  std::array<std::array<std::unique_ptr<DecodeGraphExecutable>, kStepMaxTokens + 1>, 2> graphs_{};
};

}  // namespace qwengine::model
