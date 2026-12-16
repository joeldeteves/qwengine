#pragma once

// Single-process 2-GPU CUDA Peer-to-Peer communicator for TP2.
// Owns symmetric peer-mapped partial buffers and monotonic ping-pong barrier flags so that
// dual-stream CUDA Graph replay executes all 80 per-step all-reduces + 4-stream GR writes
// with zero NCCL, zero multi-process IPC, and zero host synchronization between layers.

#include "core/model_dims.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

class P2pComm {
public:
    static constexpr int kMaxCtas = 16;
    static constexpr int kSlots   = 2;

    P2pComm(std::array<int, 2> devices, std::int32_t max_tokens);
    ~P2pComm();
    P2pComm(const P2pComm&)            = delete;
    P2pComm& operator=(const P2pComm&) = delete;

    [[nodiscard]] int device(int rank) const noexcept { return devices_[rank]; }
    [[nodiscard]] std::int32_t max_tokens() const noexcept { return max_tokens_; }
    [[nodiscard]] std::size_t per_gpu_bytes() const noexcept { return per_gpu_bytes_; }

    // Scratch partial buffer for rank `rank` and ping-pong slot `slot` (0 or 1).
    // FP32 and BF16 views alias the same peer-accessible allocation ([max_tokens][kHidden]).
    [[nodiscard]] float* partial_f32(int rank, int slot) const noexcept {
        return partial_[rank][slot];
    }
    [[nodiscard]] __nv_bfloat16* partial_bf16(int rank, int slot) const noexcept {
        return reinterpret_cast<__nv_bfloat16*>(partial_[rank][slot]);
    }

    // Fused one-shot P2P AllReduce + 4-stream GR residual write:
    //   y = partial[0][slot] + partial[1][slot]  (fixed 0 + 1 order -> bit-identical on both GPUs)
    //   X[t][s][d] += inj[t][s] * y[t][d]
    // Must be launched on BOTH rank 0 and rank 1 streams with the same `slot` and `T`.
    void allreduce_gr_write_bf16(int rank, int slot, std::int32_t T, const float* inj, float* X,
                                 cudaStream_t stream) const;
    void allreduce_gr_write_f32(int rank, int slot, std::int32_t T, const float* inj, float* X,
                                cudaStream_t stream) const;

    // Pipelined Hardware Copy-Engine DMA BF16 AllReduce for large prefill chunks (T > 64):
    // Enqueue one or more contiguous row slices of `partial_bf16(rank, slot)` onto the dedicated
    // copy stream while compute continues on `stream`, then call `finish_allreduce_gr_write_bf16`
    // once the final slice (`is_last = true`) has been enqueued.
    void enqueue_dma_slice_bf16(int rank, int slot, std::int32_t row_offset, std::int32_t rows,
                                cudaStream_t stream, bool is_last) const;
    void finish_allreduce_gr_write_bf16(int rank, int slot, std::int32_t T, const float* inj,
                                        float* X, cudaStream_t stream) const;

    // Fused one-shot P2P AllReduce writing into a contiguous FP32 [T][kHidden] output buffer
    // (used when ablation or custom epilogue needs the reduced delta before adding into X).
    // When `active_count` is non-null and `*active_count == 0` (must be bit-identical on both
    // ranks), the kernel early-exits before touching P2P flags or sequence counters.
    void allreduce_sum_f32(int rank, int slot, std::int32_t T, float* out,
                           cudaStream_t stream,
                           const std::int32_t* active_count = nullptr) const;
    void allreduce_sum_bf16(int rank, int slot, std::int32_t T, __nv_bfloat16* out,
                            cudaStream_t stream) const;

    // Gathers rank 1's upper-half logits [rows][hi_vocab] into rank 0's full [rows][full_vocab]
    // buffer at column offset `lo_vocab`, synchronized via P2P flag so rank 0 can sample inside
    // its CUDA Graph without host sync.
    // Call on rank 1 with `local_src = ws1.logits_shard` and `rank0_full = ws0.logits`.
    // Call on rank 0 with `local_src = (rows > 1 ? ws0.logits_shard : nullptr)` and
    // `rank0_full = ws0.logits` to scatter rank 0's lower half (when rows > 1) and wait for rank 1.
    void gather_logits_hi_f32(int rank, std::int32_t rows, std::int32_t lo_vocab,
                              std::int32_t hi_vocab, std::int32_t full_vocab,
                              const float* local_src, float* rank0_full,
                              cudaStream_t stream) const;

    // Copies `bytes` (multiple of 4) from rank 0's `src_rank0` to rank 1's `dst_rank1` via P2P
    // and signals rank 1's control flag (CUDA-graph capturable, zero host sync).
    // Must be called on BOTH rank 0 and rank 1 streams.
    void send_bytes_from_rank0(int rank, const void* src_rank0, void* dst_rank1,
                               std::size_t bytes, cudaStream_t stream) const;

    // Lightweight 1-CTA P2P barrier between rank 0 and rank 1 on `slot`.
    void barrier(int rank, int slot, cudaStream_t stream) const;

    // Distributed TP2 logit argmax / top-20 reduction buffers (peer-accessible [16][20] u64 keys
    // plus dedicated single-CTA release/acquire flag and sequence counters).
    static constexpr int kLogitTopK    = 20;
    static constexpr int kLogitMaxCols = 16;
    [[nodiscard]] unsigned long long* logit_topk_recv(int rank) const noexcept {
        return topk_recv_[rank];
    }
    [[nodiscard]] std::uint32_t* logit_topk_flag(int rank) const noexcept {
        return topk_flag_[rank];
    }
    [[nodiscard]] std::uint32_t* logit_topk_seq(int rank) const noexcept {
        return topk_seq_[rank];
    }
    void wait_logit_topk_rank0(cudaStream_t stream) const;

    // Returns total bytes allocated per GPU for planning / reporting.
    static std::size_t estimate_per_gpu_bytes(std::int32_t max_tokens) noexcept;

private:
    std::array<int, 2> devices_{0, 1};
    std::int32_t max_tokens_   = 0;
    std::size_t per_gpu_bytes_ = 0;

    void* base_[2]               = {nullptr, nullptr};
    float* partial_[2][kSlots]          = {{nullptr, nullptr}, {nullptr, nullptr}};
    float* recv_[2][kSlots]             = {{nullptr, nullptr}, {nullptr, nullptr}};
    __nv_bfloat16* dma_recv_[2][kSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    std::uint32_t* dma_flag_[2][kSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    std::uint32_t* dma_sig_seq_[2][kSlots]  = {{nullptr, nullptr}, {nullptr, nullptr}};
    std::uint32_t* dma_wait_seq_[2][kSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaStream_t copy_stream_[2]        = {nullptr, nullptr};
    cudaEvent_t dma_ready_ev_[2][2]     = {{nullptr, nullptr}, {nullptr, nullptr}};
    mutable std::uint32_t dma_parity_[2]    = {0u, 0u};
    mutable std::uint32_t dma_ev_toggle_[2] = {0u, 0u};
    std::uint32_t* ar_flags_[2]  = {nullptr, nullptr};
    std::uint32_t* ar_seq_[2]    = {nullptr, nullptr};
    std::uint32_t* ar_arrive_[2] = {nullptr, nullptr};
    std::uint32_t* flags_[2][kSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    std::uint32_t* seq_[2][kSlots]   = {{nullptr, nullptr}, {nullptr, nullptr}};
    std::uint32_t* logit_flag_[2]    = {nullptr, nullptr};
    std::uint32_t* logit_seq_[2]     = {nullptr, nullptr};
    std::uint32_t* ctrl_flag_[2]     = {nullptr, nullptr};
    std::uint32_t* ctrl_seq_[2]      = {nullptr, nullptr};
    unsigned long long* topk_recv_[2] = {nullptr, nullptr};
    std::uint32_t* topk_flag_[2]      = {nullptr, nullptr};
    std::uint32_t* topk_seq_[2]       = {nullptr, nullptr};
};

}  // namespace qwengine::kernels
