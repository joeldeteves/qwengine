// qwengine::Engine: public API over ModelRuntime + StepRunner + text::Frontend.
//
// Threading: one engine thread constructs and owns the runtime and performs every runtime call.
// submit() enqueues into a FIFO (max_pending_requests waiting, one active); GenerationHandle::wait()
// pumps the request's events (start, progress, timing, deltas) to the caller's OutputSink on the
// caller thread. Cancellation (handle destruction, CancellationView, sink failure) is honoured
// between prefill chunks and decode steps. Prompt rendering/tokenization runs on the caller thread
// (the frontend is immutable).
#include "qwengine/engine.h"

#include "core/model_dims.h"
#include "engine/page_pool.h"
#include "engine/session.h"
#include "engine/speculation.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/prompt_lookup.h"
#include "vision/image_processor.h"
#include "vision/media_acquire.h"
#include "vision/prompt_expander.h"
#include "vision/video_decoder.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <filesystem>
#include <future>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

namespace qwengine {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

std::uint64_t ns_between(Clock::time_point a, Clock::time_point b) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

constexpr int kMaxLookupDrafts  = engine::SpeculationController::kMaxLookupDrafts;
constexpr int kMaxPositionStats = kMaxLookupDrafts;

struct Event {
    enum class Kind : std::uint8_t { Start, Progress, Timing, Delta } kind = Kind::Delta;
    GenerationStart start;
    PromptProgress progress;
    GenerationTimingObservation timing;
    OutputDelta delta;
};

// Thrown from the prefill hook to abort a cancelled prompt at a chunk boundary.
struct PrefillCancelled {
    std::int32_t position = 0;
};

engine::SpeculationMode to_mode(SpeculativeBackend backend) {
    switch (backend) {
    case SpeculativeBackend::None:
        return engine::SpeculationMode::None;
    case SpeculativeBackend::Mtp:
        return engine::SpeculationMode::Mtp;
    case SpeculativeBackend::MtpTree:
        return engine::SpeculationMode::DFlash;
    case SpeculativeBackend::DFlash:
        return engine::SpeculationMode::DFlash;
    case SpeculativeBackend::Lookup:
        return engine::SpeculationMode::Lookup;
    case SpeculativeBackend::Auto:
        return engine::SpeculationMode::Auto;
    }
    return engine::SpeculationMode::Auto;
}

std::filesystem::path resolve_tokenizer_dir(const std::filesystem::path& model_dir) {
    if (std::filesystem::exists(model_dir / "tokenizer-compat" / "tokenizer.json")) {
        return model_dir / "tokenizer-compat";
    }
    if (std::filesystem::exists(model_dir / "tokenizer" / "tokenizer.json")) {
        return model_dir / "tokenizer";
    }
    return model_dir;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Request state shared by the engine thread and the handle.

struct PreparedVisionPayload {
    bool active = false;
    std::vector<vision::PreprocessedMedia> media;
    std::vector<vision::ExpandedMediaSpan> media_spans;
    std::vector<int3> mrope_positions;
    std::int32_t mrope_pos_delta = 0;
    std::vector<std::uint64_t> page_salts;
    std::vector<std::uint64_t> token_tags;
};

struct SlotVisionState {
    bool active                  = false;
    std::int32_t mrope_pos_delta = 0;
    std::vector<std::int32_t> vis_token_pos;
    std::vector<__nv_bfloat16> vis_embeds;
    std::vector<std::uint64_t> page_salts;

    void clear() {
        active          = false;
        mrope_pos_delta = 0;
        vis_token_pos.clear();
        vis_embeds.clear();
        page_salts.clear();
    }

    void release_embeds() {
        vis_token_pos.clear();
        vis_token_pos.shrink_to_fit();
        vis_embeds.clear();
        vis_embeds.shrink_to_fit();
    }
};

struct RequestState {
    text::PreparedText prompt;
    PreparedVisionPayload vision;
    PromptSummary summary;
    PromptPreparationStats preparation;
    RequestOptions options;
    ResolvedSamplingParameters sampling;
    OutputConsumerMode mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
    Clock::time_point submitted;
    Clock::time_point deadline = Clock::time_point::max();
    std::atomic<bool> cancelled{false};

    std::mutex mu;
    std::condition_variable cv;
    std::deque<Event> events;
    bool done = false;
    GenerationResult result;
    std::exception_ptr error;

    [[nodiscard]] bool streaming() const noexcept { return mode == OutputConsumerMode::Streaming; }

    void push(Event event) {
        {
            std::lock_guard lock(mu);
            events.push_back(std::move(event));
        }
        cv.notify_all();
    }

    void finish(GenerationResult value) {
        {
            std::lock_guard lock(mu);
            result = std::move(value);
            done   = true;
        }
        cv.notify_all();
    }

    void fail(std::exception_ptr exception) {
        {
            std::lock_guard lock(mu);
            error = std::move(exception);
            done  = true;
        }
        cv.notify_all();
    }
};

// ---------------------------------------------------------------------------------------------
// PreparedPrompt

class PreparedPrompt::Impl {
public:
    text::PreparedText text;
    PreparedVisionPayload vision;
    PromptSummary summary;
};

PreparedPrompt::PreparedPrompt() noexcept = default;
PreparedPrompt::~PreparedPrompt()         = default;
PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty{};
    return impl_ ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty{};
    return impl_ ? impl_->text.stats : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

// ---------------------------------------------------------------------------------------------
// Engine::Impl

class Engine::Impl {
public:
    explicit Impl(EngineOptions engine_options);
    ~Impl();

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    void enqueue(const std::shared_ptr<RequestState>& request);

    EngineOptions options;
    text::Frontend frontend;
    model::VisionConfig vision_config;
    bool vision_ready = false;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<RequestState>> queue;
    bool stopping              = false;
    bool active                = false;
    std::uint32_t active_count = 0;
    bool available             = false;
    std::shared_ptr<RequestState> current;
    std::vector<std::shared_ptr<RequestState>> active_requests_vec;
    RuntimeStats stats;
    LoadSummary load;
    MemorySummary memory;
    std::mt19937_64 seed_rng{std::random_device{}()};

private:
    void run(std::promise<void>* ready);
    void start_runtime();
    void process(RequestState& request);
    void publish_stats();
    // Continuous-batching multi-slot scheduler (used when options.max_parallel > 1).
    struct ActiveSlot {
        enum class Phase : std::uint8_t { Free, Prefilling, Decoding };
        std::int32_t slot_id = 0;
        Phase phase          = Phase::Free;
        std::shared_ptr<RequestState> rq;
        GenerationResult result;
        text::OutputSession session;
        text::OutputDecision decision;
        Clock::time_point t_begin{};
        Clock::time_point t_prefill{};
        Clock::time_point t_first{};
        Clock::time_point t_decode{};
        std::uint32_t effective       = 0;
        FinishReason limit_reason     = FinishReason::OutputLimit;
        std::int32_t prompt_len       = 0;
        std::int32_t reused           = 0;
        std::int32_t prefill_pos      = 0;
        bool prefix_leader            = false;
        std::int32_t registered_pages = 0;
        std::uint64_t last_page_hash  = 0;
        std::vector<std::int32_t> pages;
        std::vector<TokenId> seq;
        std::vector<TokenId> generated;
        SlotVisionState vis;
        TokenId anchor = 0;
        std::array<std::int32_t, model::kStepMaxTokens> mtp_drafts{};
        TreeSpecDev mtp_tree{};
        int mtp_available = 0;
        text::PromptLookup lookup;
        struct {
            int width      = 0;
            double seconds = 0.0;
        } timed;

        void clear_request() {
            phase            = Phase::Free;
            rq.reset();
            result           = {};
            session          = text::OutputSession{};
            decision         = {};
            effective        = 0;
            limit_reason     = FinishReason::OutputLimit;
            prompt_len       = 0;
            reused           = 0;
            prefill_pos      = 0;
            prefix_leader    = false;
            registered_pages = 0;
            last_page_hash   = 0;
            pages.clear();
            seq.clear();
            generated.clear();
            vis.clear();
            anchor        = 0;
            mtp_drafts    = {};
            mtp_tree      = {};
            mtp_available = 0;
            lookup        = text::PromptLookup{};
            timed         = {};
        }
    };

    void run_parallel();
    void release_slot(ActiveSlot& s);
    bool ensure_slot_pages(ActiveSlot& s, std::int32_t needed_pages);
    void register_completed_pages(ActiveSlot& s, std::int32_t committed_pos);
    void maybe_save_checkpoint(
        ActiveSlot& s, std::int32_t pos, std::int32_t next_token,
        engine::PagePool::CheckpointKind kind = engine::PagePool::CheckpointKind::Periodic);
    void push_slot_progress(ActiveSlot& s, std::int32_t position);
    void publish_slot_output(ActiveSlot& s, text::PublishedOutput output);
    void push_slot_timing(ActiveSlot& s);
    text::OutputDecision feed_slot(ActiveSlot& s, std::span<const TokenId> tokens);
    void finalize_slot(ActiveSlot& s);
    void admit_waiting_slots();
    void step_prefill_slot(ActiveSlot& s);
    void apply_slot_control(ActiveSlot& s);
    void step_decode_batched(std::vector<ActiveSlot*>& ready);
    void step_decode_single(ActiveSlot& s);
    void encode_uncached_vision(const PreparedVisionPayload& payload, std::int32_t reused,
                                SlotVisionState& out);
    std::thread worker_;

    // Engine-thread state.
    std::unique_ptr<model::ModelRuntime> rt_;
    std::unique_ptr<model::StepRunner> runner_;
    std::unique_ptr<engine::SpeculationController> controller_;
    std::unique_ptr<engine::SessionStore> sessions_;
    std::unique_ptr<engine::PagePool> pool_;
    std::vector<ActiveSlot> slots_;
    bool dflash_enabled_ = false;
    bool mtp_enabled_      = false;
    bool mtp_tree_enabled_ = false;
    text::PromptLookup lookup_;
    std::vector<std::int32_t> seq_;
    std::vector<std::uint64_t> seq_tags_;
    RuntimeStats local_;
};

Engine::Impl::Impl(EngineOptions engine_options)
    : options(std::move(engine_options)),
      frontend([&] {
          if (options.model_dir.empty()) {
              throw std::invalid_argument("EngineOptions.model_dir is empty");
          }
          if (options.max_context == 0) throw std::invalid_argument("max_context must be positive");
          if (options.max_parallel < 1 || options.max_parallel > 8) {
              throw std::invalid_argument("max_parallel must be in [1,8]");
          }
          if (options.batch_min != 0 && (options.batch_min < 2 || options.batch_min > 8)) {
              throw std::invalid_argument("batch_min must be 0 or in [2,8]");
          }
          if (options.max_context >
              std::uint32_t(std::numeric_limits<std::int32_t>::max() -
                            (kernels::kQsaKvPageTokens - 1))) {
              throw std::invalid_argument("max_context exceeds the page-aligned position range");
          }
          try {
              return text::Frontend::load(
                  resolve_tokenizer_dir(options.model_dir),
                  text::FrontendOptions{options.chat_template_path, options.max_context});
          } catch (const std::exception& error) {
              throw StartupError(std::string("cannot load the model tokenizer: ") + error.what());
          }
      }()) {
    std::promise<void> ready;
    auto started = ready.get_future();
    worker_      = std::thread([this, &ready] { run(&ready); });
    try {
        started.get();
    } catch (...) {
        worker_.join();
        throw;
    }
}

Engine::Impl::~Impl() {
    {
        std::lock_guard lock(mu);
        stopping = true;
        if (current) current->cancelled.store(true);
        for (const auto& rq : active_requests_vec) {
            if (rq) rq->cancelled.store(true);
        }
    }
    cv.notify_all();
    if (worker_.joinable()) worker_.join();
}

void Engine::Impl::enqueue(const std::shared_ptr<RequestState>& request) {
    {
        std::lock_guard lock(mu);
        if (!available || stopping) {
            throw RequestError(RequestErrorKind::Unavailable, "engine is not available");
        }
        if (queue.size() >= options.max_pending_requests) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
        }
        queue.push_back(request);
    }
    cv.notify_all();
}

void Engine::Impl::start_runtime() {
    const auto t0 = Clock::now();
    if (options.tp_size != 1 && options.tp_size != 2) {
        throw StartupError("unsupported tp_size: " + std::to_string(options.tp_size) +
                           " (expected 1 or 2)");
    }
    const int primary_dev = options.tp_size == 2 ? options.devices[0] : options.device;
    if (options.tp_size == 2 && options.devices[0] == options.devices[1]) {
        throw StartupError("--tp 2 requires two distinct CUDA devices");
    }
    if (cudaSetDevice(primary_dev) != cudaSuccess) {
        throw StartupError("cannot select CUDA device " + std::to_string(primary_dev));
    }
    if (options.tp_size == 2) {
        if (cudaSetDevice(options.devices[1]) != cudaSuccess) {
            throw StartupError("cannot select CUDA device " + std::to_string(options.devices[1]));
        }
        cudaSetDevice(primary_dev);
    }
    std::size_t free_before = 0, total = 0;
    cudaMemGetInfo(&free_before, &total);

    std::filesystem::path dflash_dir = options.dflash_dir;
    if (dflash_dir.empty() && options.speculative.backend == SpeculativeBackend::DFlash) {
        if (std::filesystem::exists(options.model_dir / "dflash2" / "config.json")) {
            dflash_dir = options.model_dir / "dflash2";
        } else {
            throw StartupError("--spec dflash requires --dflash-dir PATH");
        }
    }
    const bool dflash = !dflash_dir.empty() &&
                        (options.speculative.backend == SpeculativeBackend::Auto ||
                         options.speculative.backend == SpeculativeBackend::DFlash);
    const bool mtp_tree = !dflash && options.speculative.backend == SpeculativeBackend::MtpTree;
    const bool mtp = !dflash && (options.speculative.backend == SpeculativeBackend::Auto ||
                                 options.speculative.backend == SpeculativeBackend::Mtp ||
                                 mtp_tree);
    model::RuntimeOptions ro;
    ro.model_dir             = options.model_dir;
    ro.experts_dir           = options.experts_dir;
    ro.dflash_dir            = dflash ? dflash_dir : std::filesystem::path{};
    ro.dflash_use_draft_head = options.dflash_use_draft_head;
    ro.loop4hc_sidecar       = options.loop4hc_sidecar;
    ro.loop4hc_passes        = options.loop4hc_passes != 0
                                   ? static_cast<std::int32_t>(options.loop4hc_passes)
                                   : (!options.loop4hc_sidecar.empty() ? 3 : 1);
    ro.loop4hc_prompt_split     = options.loop4hc_prompt_split;
    ro.dflash_hops              = static_cast<std::int32_t>(options.dflash_hops);
    ro.mtp_drafts               = static_cast<std::int32_t>(options.mtp_drafts);
    ro.mtp_tree                 = mtp_tree;
    ro.mtp_tree_width           = static_cast<std::int32_t>(options.mtp_tree_width);
    ro.mtp_tree_depth           = static_cast<std::int32_t>(options.mtp_tree_depth);
    ro.mtp_tree_budget          = static_cast<std::int32_t>(options.mtp_tree_budget);
    ro.loop4hc_thinking_only    = options.loop4hc_thinking_only;
    ro.loop4hc_dflash_tap_pass0 = options.loop4hc_dflash_tap_pass0;
    ro.loop4hc_cd_omega         = options.loop4hc_cd_omega;
    ro.hccascade_sidecar        = options.hccascade_sidecar;
    ro.hccascade_coda_scale     = options.hccascade_coda_scale;
    ro.hccascade_hop2_scale     = options.hccascade_hop2_scale;
    ro.hccascade_u_thresh       = options.hccascade_u_thresh;
    ro.hccascade_no_hop2        = options.hccascade_no_hop2;
    ro.hccascade_all_tokens     = options.hccascade_all_tokens;
    ro.tp2_ar_bf16              = options.tp2_ar_bf16;
    ro.max_context           = static_cast<std::int32_t>(options.max_context);
    ro.prefill_chunk         = static_cast<std::int32_t>(options.prefill_chunk);
    switch (options.kv_cache) {
    case KvCacheStorage::K8V8:
        ro.kv = kernels::QsaKvFormat::K8V8;
        break;
    case KvCacheStorage::K8V4:
        ro.kv = kernels::QsaKvFormat::K8V4;
        break;
    case KvCacheStorage::BF16:
        ro.kv = kernels::QsaKvFormat::BF16;
        break;
    }
    ro.dense_bf16   = options.dense_bf16;
    ro.mtp          = mtp;
    ro.read_threads = options.read_threads;
    ro.tp_size      = options.tp_size;
    ro.devices      = options.tp_size == 2 ? options.devices
                                           : std::array<int, 2>{options.device, options.device};
    ro.max_parallel = static_cast<std::int32_t>(options.max_parallel);
    ro.load_vision  = options.vision.enabled;

    dflash_enabled_   = dflash;
    mtp_enabled_      = mtp;
    mtp_tree_enabled_ = mtp_tree;
    rt_             = std::make_unique<model::ModelRuntime>(ro);
    vision_config   = rt_->config().vision;
    vision_ready    = rt_->has_vision();
    if (options.max_parallel > 1) {
        rt_->set_paged_mode(true);
    }
    runner_ = std::make_unique<model::StepRunner>(*rt_, options.use_cuda_graph, mtp,
                                                  /*logit_diagnostics=*/false, dflash);
    const int source_cap =
        dflash ? (static_cast<int>(options.dflash_hops) *
                  engine::SpeculationController::kMaxDflashHopDrafts)
               : (mtp_tree ? static_cast<int>(options.mtp_tree_budget) - 1
                           : static_cast<int>(options.mtp_drafts));
    const int max_mtp = options.speculative.max_mtp_drafts == 0
                            ? source_cap
                            : static_cast<int>(std::min<std::uint32_t>(
                                  options.speculative.max_mtp_drafts,
                                  static_cast<std::uint32_t>(source_cap)));
    const int max_look = options.speculative.max_lookup_drafts == 0
                             ? engine::SpeculationController::kMaxLookupDrafts
                             : static_cast<int>(std::min<std::uint32_t>(
                                   options.speculative.max_lookup_drafts,
                                   engine::SpeculationController::kMaxLookupDrafts));
    controller_ = std::make_unique<engine::SpeculationController>(
        to_mode(options.speculative.backend), max_mtp, max_look);
    if (options.max_parallel > 1) {
        pool_ = std::make_unique<engine::PagePool>(rt_->state().num_pages(), options.snapshots);
        slots_.resize(options.max_parallel);
        for (std::uint32_t i = 0; i < options.max_parallel; ++i) {
            slots_[i].slot_id = static_cast<std::int32_t>(i);
        }
    } else {
        sessions_ = std::make_unique<engine::SessionStore>(options.snapshots);
    }

    const auto& ws = rt_->weights().stats();
    std::lock_guard lock(mu);
    load.architecture         = "qwen4_moe";
    load.model_name           = "Qwen4-35B-A3B";
    load.model_dir            = options.model_dir;
    load.load_seconds         = seconds_between(t0, Clock::now());
    load.bytes_read           = ws.bytes_read;
    load.host_to_device_bytes = ws.h2d_bytes;

    memory.device               = primary_dev;
    memory.tp_size              = options.tp_size;
    memory.max_parallel         = options.max_parallel;
    memory.max_context          = options.max_context;
    memory.kv_pages_total       = static_cast<std::uint32_t>(rt_->state().num_pages());
    memory.kv_pages_active      = 0;
    memory.kv_cache             = options.kv_cache;
    memory.device_total_bytes   = total;
    memory.device_free_at_start = free_before;
    memory.dense_weight_bytes   =
        rt_->weights().dense_vram_bytes() + rt_->dflash_weights().vram_bytes() +
        (rt_->has_vision() ? rt_->vision_encoder()->weights().vram_bytes() : 0ULL);
    memory.expert_weight_bytes  = rt_->weights().experts_vram_bytes();
    memory.state_bytes          = rt_->state().bytes();
    memory.workspace_bytes      = rt_->workspace_buffer().bytes();
    memory.host_embed_bytes     = rt_->weights().host_bytes();
    memory.ple_table_bytes      = rt_->ple_store().table_bytes();
    memory.host_pinned_bytes    = rt_->host_pinned_bytes();
    memory.snapshot_slots       = options.snapshots;
    available                   = true;
}

void Engine::Impl::run(std::promise<void>* ready) {
    try {
        start_runtime();
    } catch (...) {
        runner_.reset();
        rt_.reset();
        ready->set_exception(std::current_exception());
        return;
    }
    ready->set_value();

    if (options.max_parallel > 1) {
        run_parallel();
    } else {
        for (;;) {
            std::shared_ptr<RequestState> request;
            {
                std::unique_lock lock(mu);
                cv.wait(lock, [this] { return stopping || !queue.empty(); });
                if (stopping) break;
                request = std::move(queue.front());
                queue.pop_front();
                active       = true;
                active_count = 1;
                current      = request;
            }
            try {
                process(*request);
            } catch (...) {
                request->fail(std::current_exception());
            }
            publish_stats();
            std::lock_guard lock(mu);
            active       = false;
            active_count = 0;
            current.reset();
        }
    }

    std::deque<std::shared_ptr<RequestState>> abandoned;
    {
        std::lock_guard lock(mu);
        available = false;
        abandoned.swap(queue);
    }
    for (auto& request : abandoned) {
        request->fail(std::make_exception_ptr(
            RequestError(RequestErrorKind::Unavailable, "engine is shutting down")));
    }
    runner_.reset();
    rt_.reset();
}

void Engine::Impl::publish_stats() {
    local_.ple_lookups = rt_->ple_store().lookups();
    local_.accepted_tokens_per_round_mtp =
        local_.mtp_rounds ? static_cast<double>(local_.mtp_accepted_tokens) /
                                static_cast<double>(local_.mtp_rounds)
                          : 0.0;
    local_.accepted_tokens_per_round_lookup =
        local_.lookup_rounds ? static_cast<double>(local_.lookup_accepted_tokens) /
                                   static_cast<double>(local_.lookup_rounds)
                             : 0.0;
    if (pool_) {
        local_.prefix_cache_hits = pool_->prefix_hits();
    }
    std::lock_guard lock(mu);
    const std::uint32_t waiting = stats.waiting_requests;
    const std::uint32_t act_cnt = active_count;
    stats                       = local_;
    stats.waiting_requests      = waiting;
    stats.active_requests       = act_cnt;
    stats.active_request        = act_cnt > 0;
    if (pool_) {
        memory.snapshot_occupied = pool_->checkpoints_occupied();
        memory.kv_pages_active   = static_cast<std::uint32_t>(pool_->active_pages());
        memory.host_pinned_bytes =
            rt_->host_pinned_bytes() +
            static_cast<std::size_t>(pool_->checkpoints_occupied()) * rt_->snapshot_bytes();
    } else if (sessions_) {
        memory.snapshot_occupied = sessions_->occupied();
        memory.host_pinned_bytes = rt_->host_pinned_bytes() + sessions_->pinned_bytes();
    }
}

// ---------------------------------------------------------------------------------------------
// Continuous-batching multi-slot scheduler (options.max_parallel > 1)

namespace {
constexpr std::int32_t kDecodeReservePages = 16;  // 1024 tokens decode headroom per admission
}  // namespace

void Engine::Impl::release_slot(ActiveSlot& s) {
    if (!s.pages.empty() && pool_) {
        pool_->release_pages(s.pages);
    }
    if (s.rq) {
        std::lock_guard lock(mu);
        const auto it = std::find(active_requests_vec.begin(), active_requests_vec.end(), s.rq);
        if (it != active_requests_vec.end()) active_requests_vec.erase(it);
        active_count = static_cast<std::uint32_t>(active_requests_vec.size());
        active       = active_count > 0;
    }
    s.clear_request();
}

bool Engine::Impl::ensure_slot_pages(ActiveSlot& s, std::int32_t needed_pages) {
    if (needed_pages <= static_cast<std::int32_t>(s.pages.size())) return true;
    while (static_cast<std::int32_t>(s.pages.size()) < needed_pages) {
        const std::int32_t phys = pool_->alloc_page();
        if (phys < 0) return false;
        s.pages.push_back(phys);
    }
    rt_->set_slot_page_table(s.slot_id, s.pages);
    return true;
}

void Engine::Impl::encode_uncached_vision(const PreparedVisionPayload& payload, std::int32_t reused,
                                          SlotVisionState& out) {
    out.clear();
    if (!payload.active) return;
    out.active          = true;
    out.mrope_pos_delta = payload.mrope_pos_delta;
    out.page_salts      = payload.page_salts;

    std::vector<std::size_t> to_encode;
    std::size_t total_patches = 0;
    const std::size_t patch_dim =
        static_cast<std::size_t>(vision_config.in_channels) *
        static_cast<std::size_t>(vision_config.temporal_patch) *
        static_cast<std::size_t>(vision_config.patch_size) *
        static_cast<std::size_t>(vision_config.patch_size);
    for (std::size_t s_idx = 0; s_idx < payload.media_spans.size(); ++s_idx) {
        const auto& span = payload.media_spans[s_idx];
        if (span.vis_token_indices.empty() || span.vis_token_indices.back() < reused) {
            continue;  // 100% covered by APC prefix hit — skip ViT!
        }
        to_encode.push_back(s_idx);
        total_patches += static_cast<std::size_t>(payload.media[span.media_index].num_patches());
    }
    if (to_encode.empty()) {
        spdlog::debug("vision: all {} media item(s) skipped via prefix cache (reused={})",
                      payload.media_spans.size(), reused);
        return;
    }
    if (!rt_->has_vision()) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "vision encoder is not loaded on this runtime");
    }

    std::vector<__nv_bfloat16> packed_patches;
    packed_patches.reserve(total_patches * patch_dim);
    std::vector<model::GridThw> grids;
    grids.reserve(to_encode.size());
    for (std::size_t s_idx : to_encode) {
        const auto& m = payload.media[payload.media_spans[s_idx].media_index];
        grids.push_back(model::GridThw{m.grid_thw[0], m.grid_thw[1], m.grid_thw[2]});
        const std::size_t prev = packed_patches.size();
        packed_patches.resize(prev + m.patches_bf16.size());
        std::memcpy(packed_patches.data() + prev, m.patches_bf16.data(),
                    m.patches_bf16.size() * sizeof(std::uint16_t));
    }

    const std::vector<__nv_bfloat16> encoded =
        rt_->vision_encoder()->encode(packed_patches, grids);
    const std::size_t hidden = static_cast<std::size_t>(vision_config.out_hidden_size);

    std::size_t row_cursor = 0;
    for (std::size_t s_idx : to_encode) {
        const auto& span = payload.media_spans[s_idx];
        for (std::int32_t tok_pos : span.vis_token_indices) {
            if (tok_pos >= reused) {
                out.vis_token_pos.push_back(tok_pos);
                const std::size_t dst_off = out.vis_embeds.size();
                out.vis_embeds.resize(dst_off + hidden);
                std::memcpy(out.vis_embeds.data() + dst_off, encoded.data() + row_cursor * hidden,
                            hidden * sizeof(__nv_bfloat16));
            }
            ++row_cursor;
        }
    }
}

void Engine::Impl::register_completed_pages(ActiveSlot& s, std::int32_t committed_pos) {
    const std::int32_t completed = committed_pos / engine::kPageTokens;
    if (completed <= s.registered_pages) return;
    if (rt_->loop4hc_needs_sync(s.slot_id)) {
        rt_->sync_loop4hc_extra_passes(s.slot_id);
    }
    bool pt_dirty = false;
    for (std::int32_t lp = s.registered_pages; lp < completed; ++lp) {
        const std::size_t off = std::size_t(lp) * std::size_t(engine::kPageTokens);
        if (off + std::size_t(engine::kPageTokens) > s.seq.size() ||
            lp >= static_cast<std::int32_t>(s.pages.size())) {
            break;
        }
        std::uint64_t salt = 0ULL;
        if (s.vis.active) {
            if (static_cast<std::size_t>(lp) < s.vis.page_salts.size()) {
                salt = s.vis.page_salts[std::size_t(lp)];
            } else {
                salt = vision::compute_decode_page_salt(lp, s.vis.mrope_pos_delta,
                                                        engine::kPageTokens);
            }
        }
        std::uint64_t h = 0;
        const std::int32_t canon = pool_->register_complete_page(
            s.last_page_hash,
            std::span<const std::int32_t>(s.seq).subspan(off, std::size_t(engine::kPageTokens)),
            s.pages[std::size_t(lp)], &h, salt);
        if (canon != s.pages[std::size_t(lp)]) {
            s.pages[std::size_t(lp)] = canon;
            pt_dirty                 = true;
        }
        s.last_page_hash = h;
    }
    s.registered_pages = completed;
    if (pt_dirty) rt_->set_slot_page_table(s.slot_id, s.pages);
}

constexpr std::int32_t kParallelPeriodicSnapshotInterval = 32768;
constexpr std::int32_t kMinSysCheckpointTokens           = 256;

std::int32_t aligned_sys_checkpoint(const RequestState& rq) noexcept {
    const auto n = static_cast<std::int32_t>(rq.prompt.token_ids.size());
    const std::int32_t sys_ckpt =
        (static_cast<std::int32_t>(rq.prompt.system_prefix_tokens) / engine::kPageTokens) *
        engine::kPageTokens;
    return (sys_ckpt >= kMinSysCheckpointTokens && sys_ckpt < n) ? sys_ckpt : 0;
}

void Engine::Impl::maybe_save_checkpoint(ActiveSlot& s, std::int32_t pos, std::int32_t next_token,
                                         engine::PagePool::CheckpointKind kind) {
    if (!pool_ || pos <= 0 || (pos % engine::kPageTokens) != 0) return;
    const std::int32_t num_p = pos / engine::kPageTokens;
    if (s.registered_pages < num_p || static_cast<std::int32_t>(s.pages.size()) < num_p) return;
    const std::size_t snap_bytes = rt_->snapshot_bytes();
    pool_->store_checkpoint(
        s.last_page_hash, pos, next_token, rt_->ngram_history(s.slot_id),
        std::span<const std::int32_t>(s.pages).subspan(0, std::size_t(num_p)),
        [this, slot = s.slot_id](void* dst) { rt_->snapshot_to(dst, slot); }, snap_bytes,
        s.vis.active ? s.vis.mrope_pos_delta : 0, kind);
}

void Engine::Impl::push_slot_progress(ActiveSlot& s, std::int32_t position) {
    if (!s.rq->streaming() || !s.rq->observation.prompt_progress) return;
    Event e;
    e.kind     = Event::Kind::Progress;
    e.progress = PromptProgress{static_cast<std::uint32_t>(s.prompt_len),
                                static_cast<std::uint32_t>(s.reused),
                                static_cast<std::uint32_t>(position),
                                ns_between(s.t_begin, Clock::now())};
    s.rq->push(std::move(e));
}

void Engine::Impl::publish_slot_output(ActiveSlot& s, text::PublishedOutput output) {
    for (OutputDelta& delta : output) {
        if (delta.text.empty()) continue;
        (delta.channel == OutputChannel::Reasoning ? s.result.reasoning : s.result.content) +=
            delta.text;
        if (s.rq->streaming()) {
            Event e;
            e.kind  = Event::Kind::Delta;
            e.delta = std::move(delta);
            s.rq->push(std::move(e));
        }
    }
}

void Engine::Impl::push_slot_timing(ActiveSlot& s) {
    if (!s.rq->streaming() || !s.rq->observation.live_timings || s.generated.empty()) return;
    Event e;
    e.kind   = Event::Kind::Timing;
    e.timing = GenerationTimingObservation{static_cast<std::uint32_t>(s.generated.size()),
                                           ns_between(s.t_begin, s.t_first),
                                           ns_between(s.t_first, Clock::now())};
    s.rq->push(std::move(e));
}

text::OutputDecision Engine::Impl::feed_slot(ActiveSlot& s, std::span<const TokenId> tokens) {
    const auto remaining          = static_cast<std::uint32_t>(s.effective - s.generated.size());
    text::OutputDecision decision = s.session.preview_model(tokens, remaining, s.limit_reason);
    s.generated.insert(s.generated.end(), tokens.begin(),
                       tokens.begin() + static_cast<std::ptrdiff_t>(decision.accepted_tokens));
    push_slot_timing(s);
    publish_slot_output(s, s.session.commit_preview());
    return decision;
}

void Engine::Impl::finalize_slot(ActiveSlot& s) {
    if (s.timed.width > 0) {
        controller_->record_step(s.timed.width, s.timed.seconds, 0.0);
        s.timed.width = 0;
    }
    const auto t_end = Clock::now();
    if (s.phase == ActiveSlot::Phase::Decoding) {
        s.result.timings.decode_seconds          = seconds_between(s.t_decode, t_end);
        s.result.timings.generation_wall_seconds = seconds_between(s.t_first, t_end);
        local_.decode_seconds += s.result.timings.decode_seconds;
    }
    s.result.generated_token_ids = std::move(s.generated);
    s.result.finish_reason       = s.decision.finish_reason;
    s.result.matched_stop_string = s.session.matched_stop_string();
    s.result.tool_calls          = s.session.take_tool_calls();
    s.result.tool_call_parse     = s.session.tool_call_parse_diagnostics();
    s.result.reasoning_tokens    = s.session.reasoning_tokens();
    s.result.thinking            = s.session.thinking_stats();
    s.result.timings.total_seconds =
        s.rq->preparation.seconds + seconds_between(s.rq->submitted, t_end);
    auto rq     = s.rq;
    auto result = std::move(s.result);
    release_slot(s);
    publish_stats();
    rq->finish(std::move(result));
}

void Engine::Impl::admit_waiting_slots() {
    const std::int32_t capacity = rt_->options().max_context;
    for (auto& sl : slots_) sl.prefix_leader = false;

    std::size_t scan_idx        = 0;
    bool front_page_blocked     = false;
    bool front_waited_long      = false;
    constexpr double kHolStarveSeconds          = 5.0;
    constexpr std::int32_t kHolBypassMaxPages   = 64;

    for (;;) {
        // Find a free slot.
        ActiveSlot* free_slot = nullptr;
        std::uint32_t busy    = 0;
        for (auto& sl : slots_) {
            if (sl.phase == ActiveSlot::Phase::Free) {
                if (!free_slot) free_slot = &sl;
            } else {
                ++busy;
            }
        }
        if (!free_slot) break;

        // Peek candidate at scan_idx under lock.
        std::shared_ptr<RequestState> front;
        {
            std::lock_guard lock(mu);
            if (stopping || scan_idx >= queue.size()) break;
            front = queue[scan_idx];
        }

        const auto t_begin = Clock::now();
        // Fast-path reject cancelled or expired queued requests without consuming a slot.
        if (front->cancelled.load()) {
            {
                std::lock_guard lock(mu);
                if (scan_idx < queue.size() && queue[scan_idx] == front) {
                    queue.erase(queue.begin() + static_cast<std::ptrdiff_t>(scan_idx));
                }
            }
            GenerationResult res;
            res.prompt                     = front->summary;
            res.thinking.configured_budget = front->options.execution.thinking.budget;
            res.speculative.backend        = options.speculative.backend;
            res.timings.prepare_seconds    = front->preparation.seconds;
            res.finish_reason              = FinishReason::Cancelled;
            front->finish(std::move(res));
            continue;
        }
        if (t_begin > front->deadline) {
            {
                std::lock_guard lock(mu);
                if (scan_idx < queue.size() && queue[scan_idx] == front) {
                    queue.erase(queue.begin() + static_cast<std::ptrdiff_t>(scan_idx));
                }
            }
            front->fail(std::make_exception_ptr(
                RequestError(RequestErrorKind::QueueTimeout,
                             "inference request expired while waiting in the queue")));
            continue;
        }

        const auto& prompt = front->prompt.token_ids;
        const auto n       = static_cast<std::int32_t>(prompt.size());
        const bool reuse_ok = n > 0 && n < capacity && front->prompt.allow_prefix_reuse &&
                              front->options.execution.allow_prefix_reuse;
        // Check prefix cache match before deciding whether page budget permits admission.
        engine::PagePool::PrefixMatch match;
        if (reuse_ok) {
            match = pool_->match_prefix(prompt, mtp_enabled_, front->vision.page_salts);
        }

        // Cold shared-prefix leader deferral: if an active Prefilling slot is currently warming
        // the exact same system+tools prefix and hasn't reached sys_ckpt yet, defer this follower
        // until the leader saves the SystemPrefix checkpoint so we don't prefill it redundantly.
        const std::int32_t sys_ckpt = reuse_ok ? aligned_sys_checkpoint(*front) : 0;
        if (sys_ckpt > 0 && match.position < sys_ckpt &&
            t_begin + std::chrono::seconds(2) < front->deadline) {
            bool deferred = false;
            const std::size_t sys_pages = static_cast<std::size_t>(sys_ckpt / engine::kPageTokens);
            for (auto& sl : slots_) {
                if (sl.phase != ActiveSlot::Phase::Prefilling || !sl.rq) continue;
                if (sl.prefill_pos >= sys_ckpt) continue;
                if (!sl.rq->prompt.allow_prefix_reuse ||
                    !sl.rq->options.execution.allow_prefix_reuse) {
                    continue;
                }
                if (aligned_sys_checkpoint(*sl.rq) != sys_ckpt) continue;
                if (sl.rq->prompt.token_ids.size() < static_cast<std::size_t>(sys_ckpt)) continue;
                if (!std::equal(prompt.begin(), prompt.begin() + sys_ckpt,
                                sl.rq->prompt.token_ids.begin())) {
                    continue;
                }
                if (front->vision.active || sl.rq->vision.active) {
                    bool salts_match = true;
                    for (std::size_t pg = 0; pg < sys_pages; ++pg) {
                        const std::uint64_t sa =
                            pg < front->vision.page_salts.size() ? front->vision.page_salts[pg] : 0ULL;
                        const std::uint64_t sb =
                            pg < sl.rq->vision.page_salts.size() ? sl.rq->vision.page_salts[pg] : 0ULL;
                        if (sa != sb) {
                            salts_match = false;
                            break;
                        }
                    }
                    if (!salts_match) continue;
                }
                sl.prefix_leader = true;
                deferred         = true;
                break;
            }
            if (deferred) {
                ++scan_idx;
                continue;
            }
        }

        const std::int32_t total_prompt_pages =
            (n + engine::kPageTokens - 1) / engine::kPageTokens;
        const std::int32_t uncached_pages =
            std::max<std::int32_t>(0, total_prompt_pages - match.matched_pages);
        if (busy > 0 && pool_->available_pages() < uncached_pages + kDecodeReservePages) {
            if (scan_idx == 0) {
                front_page_blocked = true;
                front_waited_long =
                    seconds_between(front->submitted, t_begin) >= kHolStarveSeconds;
            }
            ++scan_idx;
            continue;
        }
        if (scan_idx > 0 && front_page_blocked && front_waited_long &&
            uncached_pages > kHolBypassMaxPages) {
            ++scan_idx;
            continue;
        }

        // Remove from queue and register as active.
        {
            std::lock_guard lock(mu);
            if (stopping || scan_idx >= queue.size() || queue[scan_idx] != front) break;
            queue.erase(queue.begin() + static_cast<std::ptrdiff_t>(scan_idx));
            active_requests_vec.push_back(front);
            active_count = static_cast<std::uint32_t>(active_requests_vec.size());
            active       = true;
        }

        ActiveSlot& s = *free_slot;
        s.clear_request();
        s.rq                              = front;
        s.t_begin                         = t_begin;
        s.result.prompt                   = front->summary;
        s.result.thinking.configured_budget = front->options.execution.thinking.budget;
        s.result.speculative.backend      = options.speculative.backend;
        s.result.timings.prepare_seconds  = front->preparation.seconds;
        s.result.speculative.accepted_per_position.assign(kMaxPositionStats, 0);

        try {
            if (n == 0) throw RequestError(RequestErrorKind::InvalidRequest, "prompt is empty");
            if (n >= capacity) {
                throw RequestError(RequestErrorKind::ContextLengthExceeded,
                                   "prompt of " + std::to_string(n) +
                                       " tokens leaves no room in context " +
                                       std::to_string(capacity));
            }
            const std::uint32_t requested = front->options.execution.requested_output_tokens;
            const auto room               = static_cast<std::uint32_t>(capacity - n);
            s.effective                   = std::min(requested, room);
            s.limit_reason =
                requested <= room ? FinishReason::OutputLimit : FinishReason::ContextCapacity;
            s.prompt_len = n;

            s.session = frontend.make_output_session(
                front->prompt, front->options.stop, front->options.output,
                front->options.execution.thinking);
            try {
                s.session.validate_generation_capacity(s.effective);
            } catch (const std::invalid_argument& error) {
                throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                                   error.what());
            }

            kernels::SamplingConfig sampling;
            sampling.temperature       = front->sampling.temperature;
            sampling.top_k             = front->sampling.top_k;
            sampling.top_p             = front->sampling.top_p;
            sampling.min_p             = front->sampling.min_p;
            sampling.presence_penalty  = front->sampling.presence_penalty;
            sampling.frequency_penalty = front->sampling.frequency_penalty;
            sampling.seed              = front->sampling.seed;
            runner_->set_sampling(sampling, s.slot_id);

            if (match.matched_pages > 0 && match.checkpoint != nullptr) {
                pool_->touch_checkpoint(match.checkpoint);
                pool_->pin_pages(match.pages);
                s.pages            = match.pages;
                s.registered_pages = match.matched_pages;
                s.last_page_hash   = match.last_hash;
                s.reused           = match.position;
                s.prefill_pos      = match.position;
                rt_->restore_from(match.checkpoint->buffer->data(), match.position,
                                  match.checkpoint->history, s.slot_id);
                rt_->set_slot_page_table(s.slot_id, s.pages);
                rt_->reset_dflash_supplement(
                    std::span<const std::int32_t>(prompt).subspan(0, std::size_t(s.reused)),
                    s.slot_id);
                pool_->note_prefix_hit(s.reused);
                ++local_.snapshot_restores;
                spdlog::info("slot {} reused {} tokens from prefix cache", s.slot_id, s.reused);
            } else {
                rt_->reset_slot(s.slot_id);
                s.reused           = 0;
                s.prefill_pos      = 0;
                s.registered_pages = 0;
                s.last_page_hash   = 0;
            }

            encode_uncached_vision(front->vision, s.reused, s.vis);
            rt_->set_mrope_pos_delta(s.slot_id,
                                     front->vision.active ? front->vision.mrope_pos_delta : 0);

            s.seq.assign(prompt.begin(), prompt.end());
            s.result.reused_prompt_tokens = static_cast<std::uint32_t>(s.reused);
            ++local_.requests;
            local_.reused_prompt_tokens += static_cast<std::uint64_t>(s.reused);

            if (front->streaming()) {
                Event start;
                start.kind  = Event::Kind::Start;
                start.start = GenerationStart{front->summary, static_cast<std::uint32_t>(s.reused)};
                front->push(std::move(start));
            }
            push_slot_progress(s, s.reused);
            s.t_prefill = Clock::now();
            s.phase     = ActiveSlot::Phase::Prefilling;
        } catch (...) {
            auto rq = s.rq;
            release_slot(s);
            rq->fail(std::current_exception());
        }
    }
}

void Engine::Impl::step_prefill_slot(ActiveSlot& s) {
    try {
        if (s.rq->cancelled.load()) {
            s.result.finish_reason = FinishReason::Cancelled;
            s.result.timings.prefill_seconds = seconds_between(s.t_prefill, Clock::now());
            s.result.timings.total_seconds =
                s.rq->preparation.seconds + seconds_between(s.rq->submitted, Clock::now());
            auto rq     = s.rq;
            auto result = std::move(s.result);
            release_slot(s);
            publish_stats();
            rq->finish(std::move(result));
            return;
        }

        const auto& prompt        = s.rq->prompt.token_ids;
        const std::int32_t n      = s.prompt_len;
        const std::int32_t max_ch = rt_->options().prefill_chunk;
        bool any_decoding         = false;
        for (const auto& sl : slots_) {
            if (&sl != &s && sl.phase == ActiveSlot::Phase::Decoding) {
                any_decoding = true;
                break;
            }
        }
        // Cap prefill chunk when another slot is actively streaming decode to bound TPOT stalls.
        constexpr std::int32_t kConcurrentDecodeChunkCap = 512;
        std::int32_t eff_chunk = max_ch;
        if (any_decoding) {
            const std::int32_t capped = std::min(max_ch, kConcurrentDecodeChunkCap);
            const std::int32_t aligned_cap =
                (capped / engine::kPageTokens) * engine::kPageTokens;
            eff_chunk = aligned_cap > 0 ? aligned_cap : capped;
        }
        const std::int32_t sys_ckpt = aligned_sys_checkpoint(*s.rq);
        const bool want_sys_ckpt    = (sys_ckpt > 0) && (s.prefill_pos < sys_ckpt);
        const std::int32_t rem = n - s.prefill_pos;
        const auto run_chunk = [&](std::int32_t p0, std::int32_t p1) -> bool {
            const std::int32_t needed_pages =
                (p1 + engine::kPageTokens - 1) / engine::kPageTokens;
            if (!ensure_slot_pages(s, needed_pages)) {
                throw RequestError(RequestErrorKind::ContextLengthExceeded,
                                   "paged KV pool exhausted during prefill");
            }
            std::optional<std::int32_t> next_tok;
            if (p1 < n) next_tok = prompt[std::size_t(p1)];
            model::ChunkVisionData cvd{};
            std::vector<std::int32_t> local_vis_rows;
            const model::ChunkVisionData* cvd_ptr = nullptr;
            if (s.rq->vision.active) {
                cvd.mrope_positions = s.rq->vision.mrope_positions.data() + p0;
                const auto it0 = std::lower_bound(s.vis.vis_token_pos.begin(),
                                                  s.vis.vis_token_pos.end(), p0);
                const auto it1 = std::lower_bound(it0, s.vis.vis_token_pos.end(), p1);
                if (it1 > it0) {
                    const auto idx0  = static_cast<std::size_t>(it0 - s.vis.vis_token_pos.begin());
                    const auto count = static_cast<std::size_t>(it1 - it0);
                    local_vis_rows.resize(count);
                    for (std::size_t k = 0; k < count; ++k) {
                        local_vis_rows[k] = s.vis.vis_token_pos[idx0 + k] - p0;
                    }
                    cvd.vis_count       = static_cast<std::int32_t>(count);
                    cvd.vis_rows        = local_vis_rows.data();
                    cvd.vis_embeds_host = s.vis.vis_embeds.data() +
                                          idx0 * static_cast<std::size_t>(vision_config.out_hidden_size);
                }
                cvd_ptr = &cvd;
            }
            rt_->prefill_one_chunk(
                std::span<const std::int32_t>(prompt).subspan(std::size_t(p0),
                                                              std::size_t(p1 - p0)),
                next_tok, nullptr, s.slot_id, cvd_ptr);
            s.prefill_pos = p1;
            local_.computed_prefill_tokens += std::uint64_t(p1 - p0);
            register_completed_pages(s, p1);
            push_slot_progress(s, p1);
            return true;
        };

        if (rem > eff_chunk) {
            // Intermediate chunk: align chunk end down to a 64-token page boundary when possible,
            // and split at the system+tools prefix boundary if this chunk would cross it.
            std::int32_t p1 = s.prefill_pos + eff_chunk;
            const std::int32_t aligned = (p1 / engine::kPageTokens) * engine::kPageTokens;
            if (aligned > s.prefill_pos) p1 = aligned;
            if (want_sys_ckpt && sys_ckpt < p1) p1 = sys_ckpt;
            run_chunk(s.prefill_pos, p1);
            publish_stats();
            if (want_sys_ckpt && p1 == sys_ckpt) {
                maybe_save_checkpoint(s, p1, prompt[std::size_t(p1)],
                                      engine::PagePool::CheckpointKind::SystemPrefix);
            } else if (p1 % kParallelPeriodicSnapshotInterval == 0) {
                maybe_save_checkpoint(s, p1, prompt[std::size_t(p1)],
                                      engine::PagePool::CheckpointKind::Periodic);
            }
            return;
        }

        // Split at the system+tools prefix boundary before the final tail so divergent user turns
        // immediately hit the prefix cache on the shared system+tools block.
        if (want_sys_ckpt) {
            run_chunk(s.prefill_pos, sys_ckpt);
            maybe_save_checkpoint(s, sys_ckpt, prompt[std::size_t(sys_ckpt)],
                                  engine::PagePool::CheckpointKind::SystemPrefix);
            if (s.rq->cancelled.load()) {
                s.result.finish_reason           = FinishReason::Cancelled;
                s.result.timings.prefill_seconds = seconds_between(s.t_prefill, Clock::now());
                s.result.timings.total_seconds =
                    s.rq->preparation.seconds + seconds_between(s.rq->submitted, Clock::now());
                auto rq     = s.rq;
                auto result = std::move(s.result);
                release_slot(s);
                publish_stats();
                rq->finish(std::move(result));
                return;
            }
        }

        // Final chunk of this prompt: if crossing the last strict page boundary
        // align_end = ((n - 1) / 64) * 64, split so a coupled checkpoint is saved at align_end
        // (enabling prefix reuse for both identical concurrent prompts and longer follow-up turns).
        const std::int32_t align_end = ((n - 1) / engine::kPageTokens) * engine::kPageTokens;
        if (align_end > s.prefill_pos) {
            run_chunk(s.prefill_pos, align_end);
            maybe_save_checkpoint(s, align_end, prompt[std::size_t(align_end)],
                                  engine::PagePool::CheckpointKind::PromptEnd);
            if (s.rq->cancelled.load()) {
                s.result.finish_reason           = FinishReason::Cancelled;
                s.result.timings.prefill_seconds = seconds_between(s.t_prefill, Clock::now());
                s.result.timings.total_seconds =
                    s.rq->preparation.seconds + seconds_between(s.rq->submitted, Clock::now());
                auto rq     = s.rq;
                auto result = std::move(s.result);
                release_slot(s);
                publish_stats();
                rq->finish(std::move(result));
                return;
            }
        }

        run_chunk(s.prefill_pos, n);
        if (n % engine::kPageTokens == 0 && !mtp_enabled_) {
            // Save exact end-of-prompt checkpoint for longer follow-up turns.
            maybe_save_checkpoint(s, n, -1, engine::PagePool::CheckpointKind::PromptEnd);
        }

        s.vis.release_embeds();
        // Ensure physical pages cover MTP drafting spillover (up to n + mtp_extra - 1) before first_token.
        const int mtp_extra =
            mtp_tree_enabled_
                ? static_cast<int>(options.mtp_tree_width * options.mtp_tree_depth)
                : (mtp_enabled_ ? static_cast<int>(options.mtp_drafts) : 0);
        if (mtp_extra > 0) {
            const int max_written_pos =
                std::min(static_cast<int>(rt_->options().max_context) - 1, n + mtp_extra - 1);
            const std::int32_t needed_pages = max_written_pos / engine::kPageTokens + 1;
            (void)ensure_slot_pages(s, needed_pages);
        }
        // Prompt complete: sample first token immediately while ws.X holds the last prefilled row.
        model::StepResult step = runner_->first_token(n, s.slot_id);
        s.t_first              = Clock::now();
        s.t_decode             = s.t_first;
        s.result.timings.prefill_seconds     = seconds_between(s.t_prefill, s.t_first);
        s.result.timings.prompt_wall_seconds = seconds_between(s.t_begin, s.t_first);
        s.result.timings.first_token_seconds =
            s.rq->preparation.seconds + seconds_between(s.rq->submitted, s.t_first);
        local_.prefill_seconds += s.result.timings.prefill_seconds;

        s.anchor = step.licensed[0];
        s.seq.push_back(s.anchor);
        std::copy(std::begin(step.mtp_drafts), std::end(step.mtp_drafts), s.mtp_drafts.begin());
        s.mtp_tree      = step.next_tree;
        s.mtp_available = step.mtp_count;
        s.decision      = feed_slot(s, std::span<const TokenId>(&s.anchor, 1));
        s.phase         = ActiveSlot::Phase::Decoding;
        if (s.decision.finished()) {
            finalize_slot(s);
        }
    } catch (...) {
        auto rq = s.rq;
        release_slot(s);
        rq->fail(std::current_exception());
    }
}

void Engine::Impl::apply_slot_control(ActiveSlot& s) {
    try {
        if (s.timed.width > 0) {
            controller_->record_step(s.timed.width, s.timed.seconds, 0.0);
            s.timed.width = 0;
        }
        const std::int32_t capacity = rt_->options().max_context;
        const auto control_span     = s.session.pending_control_tokens();
        const std::vector<TokenId> control(control_span.begin(), control_span.end());
        std::vector<TokenId> forced{s.anchor};
        forced.insert(forced.end(), control.begin(), control.end() - 1);
        for (const TokenId token : forced) {
            const std::int32_t pos = rt_->position(s.slot_id);
            if (pos + 1 > capacity) break;
            const std::int32_t needed_pages = (pos / engine::kPageTokens) + 1;
            if (!ensure_slot_pages(s, needed_pages)) {
                s.decision = s.session.preview_terminal(FinishReason::ContextCapacity);
                publish_slot_output(s, s.session.commit_preview());
                finalize_slot(s);
                return;
            }
            const bool loop4hc_active =
                rt_->has_hccascade()
                    ? (rt_->options().hccascade_all_tokens || s.session.in_reasoning())
                    : (!rt_->options().loop4hc_thinking_only || s.session.in_reasoning());
            const model::StepResult r =
                runner_->step(token, {}, false, s.slot_id, loop4hc_active);
            ++local_.decode_steps;
            controller_->record_step(1, r.seconds, 0.0);
        }
        s.seq.insert(s.seq.end(), control.begin(), control.end());
        register_completed_pages(s, rt_->position(s.slot_id));
        const auto remaining = static_cast<std::uint32_t>(s.effective - s.generated.size());
        s.decision           = s.session.preview_control(control, remaining);
        s.generated.insert(s.generated.end(), control.begin(), control.end());
        push_slot_timing(s);
        publish_slot_output(s, s.session.commit_preview());
        s.anchor        = control.back();
        s.mtp_available = 0;
        if (s.decision.finished()) finalize_slot(s);
    } catch (...) {
        auto rq = s.rq;
        release_slot(s);
        rq->fail(std::current_exception());
    }
}

void Engine::Impl::step_decode_batched(std::vector<ActiveSlot*>& ready) {
    const std::int32_t capacity = rt_->options().max_context;
    std::vector<ActiveSlot*> batch_slots;
    batch_slots.reserve(ready.size());
    std::array<model::BatchedSlotInput, model::kStepMaxParallel> inputs{};

    for (ActiveSlot* sp : ready) {
        ActiveSlot& s          = *sp;
        const std::int32_t pos = rt_->position(s.slot_id);
        const auto remaining   = static_cast<std::uint32_t>(s.effective - s.generated.size());
        const std::uint32_t model_remaining = s.session.model_token_budget_remaining(remaining);
        if (model_remaining == 0 || pos + 1 > capacity) {
            s.decision = s.session.preview_terminal(FinishReason::ContextCapacity);
            publish_slot_output(s, s.session.commit_preview());
            finalize_slot(s);
            continue;
        }
        const std::int32_t needed_pages = (pos / engine::kPageTokens) + 1;
        if (!ensure_slot_pages(s, needed_pages)) {
            s.decision = s.session.preview_terminal(FinishReason::ContextCapacity);
            publish_slot_output(s, s.session.commit_preview());
            finalize_slot(s);
            continue;
        }
        if (s.timed.width > 0) {
            controller_->record_step(s.timed.width, s.timed.seconds, 0.0);
            s.timed.width = 0;
        }
        const std::size_t idx = batch_slots.size();
        inputs[idx]           = {s.slot_id, s.anchor};
        batch_slots.push_back(sp);
    }
    if (batch_slots.empty()) return;

    if (batch_slots.size() == 1) {
        step_decode_single(*batch_slots[0]);
        return;
    }

    const std::size_t B = batch_slots.size();
    bool loop4hc_active = rt_->has_hccascade() ? rt_->options().hccascade_all_tokens
                                               : !rt_->options().loop4hc_thinking_only;
    if (!loop4hc_active) {
        for (const ActiveSlot* sp : batch_slots) {
            if (sp->session.in_reasoning()) {
                loop4hc_active = true;
                break;
            }
        }
    }
    model::BatchedStepResult res;
    try {
        res = runner_->step_batched(std::span<const model::BatchedSlotInput>(inputs.data(), B),
                                    loop4hc_active);
    } catch (...) {
        const auto ex = std::current_exception();
        for (ActiveSlot* sp : batch_slots) {
            auto rq = sp->rq;
            release_slot(*sp);
            rq->fail(ex);
        }
        return;
    }

    ++local_.decode_steps;
    ++local_.batched_decode_steps;
    local_.committed_decode_tokens += static_cast<std::uint64_t>(B);

    for (std::size_t b = 0; b < B; ++b) {
        ActiveSlot& s = *batch_slots[b];
        try {
            const TokenId sampled = res.sampled[b];
            ++s.result.speculative.rounds;
            ++s.result.speculative.plain_steps;
            s.seq.push_back(sampled);
            s.anchor        = sampled;
            s.mtp_available = 0;
            const std::int32_t new_pos = rt_->position(s.slot_id);
            register_completed_pages(s, new_pos);
            if (new_pos > 0 && (new_pos % kParallelPeriodicSnapshotInterval) == 0 &&
                !s.session.in_reasoning()) {
                maybe_save_checkpoint(s, new_pos, sampled,
                                      engine::PagePool::CheckpointKind::Periodic);
            }
            s.decision = feed_slot(s, std::span<const TokenId>(&sampled, 1));
            if (s.decision.finished()) finalize_slot(s);
        } catch (...) {
            auto rq = s.rq;
            release_slot(s);
            rq->fail(std::current_exception());
        }
    }
    if (local_.decode_steps % 32 == 0) publish_stats();
}

void Engine::Impl::step_decode_single(ActiveSlot& s) {
    try {
        const std::int32_t capacity         = rt_->options().max_context;
        const std::int32_t pos              = rt_->position(s.slot_id);
        const auto remaining                = static_cast<std::uint32_t>(s.effective - s.generated.size());
        const std::uint32_t model_remaining = s.session.model_token_budget_remaining(remaining);
        if (model_remaining == 0 || pos + 1 > capacity) {
            s.decision = s.session.preview_terminal(FinishReason::ContextCapacity);
            publish_slot_output(s, s.session.commit_preview());
            finalize_slot(s);
            return;
        }
        const int kmax = std::max(
            0, std::min({kMaxLookupDrafts, static_cast<int>(model_remaining) - 1,
                         capacity - pos - 1}));

        const bool lookup_enabled = options.speculative.backend == SpeculativeBackend::Auto ||
                                    options.speculative.backend == SpeculativeBackend::Lookup;
        std::array<TokenId, kMaxLookupDrafts> look{};
        int look_n   = 0;
        float look_p = 0.0F;
        if (lookup_enabled && kmax > 0) {
            look_n = static_cast<int>(
                s.lookup.propose(s.seq, std::span<TokenId>(look.data(), std::size_t(kmax))));
            if (look_n > 0) look_p = std::exp(s.lookup.log_probability());
        }
        const engine::SpecDecision choice =
            controller_->decide(std::min(s.mtp_available, kmax), look_n, look_p);
        if (s.timed.width > 0) {
            controller_->record_step(s.timed.width, s.timed.seconds, 0.0);
            s.timed.width = 0;
        }
        std::span<const std::int32_t> drafts;
        if (choice.source == engine::SpecSource::Mtp) {
            drafts = std::span<const std::int32_t>(s.mtp_drafts.data(), std::size_t(choice.k));
        } else if (choice.source == engine::SpecSource::Lookup) {
            drafts = std::span<const std::int32_t>(look.data(), std::size_t(choice.k));
        }

        // Ensure physical pages cover every token that this verify/decode step + MTP beam can write.
        const int mtp_extra =
            mtp_tree_enabled_
                ? static_cast<int>(options.mtp_tree_width * options.mtp_tree_depth)
                : (mtp_enabled_ ? static_cast<int>(options.mtp_drafts) : 0);
        const int max_ctx_pos = static_cast<int>(rt_->options().max_context) - 1;
        const int width       = 1 + static_cast<int>(drafts.size());
        const int max_pos     = std::min(max_ctx_pos, pos + width + mtp_extra - 1);
        const std::int32_t needed_pages = max_pos / engine::kPageTokens + 1;
        bool allow_mtp_draft  = true;
        if (!ensure_slot_pages(s, needed_pages)) {
            // Fall back to width=1 (and no MTP spillover if needed) if spillover pages couldn't be allocated.
            drafts = {};
            const int fallback_pos = std::min(max_ctx_pos, pos + mtp_extra);
            if (!ensure_slot_pages(s, fallback_pos / engine::kPageTokens + 1)) {
                allow_mtp_draft = false;
                const std::int32_t min_pages = (pos / engine::kPageTokens) + 1;
                if (!ensure_slot_pages(s, min_pages)) {
                    s.decision = s.session.preview_terminal(FinishReason::ContextCapacity);
                    publish_slot_output(s, s.session.commit_preview());
                    finalize_slot(s);
                    return;
                }
            }
        }

        const int used_k = static_cast<int>(drafts.size());
        const bool loop4hc_active =
            rt_->has_hccascade()
                ? (rt_->options().hccascade_all_tokens || s.session.in_reasoning())
                : (!rt_->options().loop4hc_thinking_only || s.session.in_reasoning());
        TreeSpecDev sub_tree{};
        const TreeSpecDev* step_tree = nullptr;
        if (mtp_tree_enabled_ && used_k > 0 && choice.source == engine::SpecSource::Mtp &&
            s.mtp_tree.active) {
            if (s.mtp_tree.num_nodes == used_k + 1) {
                step_tree = &s.mtp_tree;
            } else {
                sub_tree  = make_tree_spec_host(s.mtp_tree.parent, used_k + 1);
                step_tree = &sub_tree;
            }
        }
        const model::StepResult r = runner_->step(
            s.anchor, drafts, allow_mtp_draft && used_k > 0 && choice.source == engine::SpecSource::Mtp,
            s.slot_id, loop4hc_active, step_tree);
        ++local_.decode_steps;
        local_.committed_decode_tokens += static_cast<std::uint64_t>(r.count);
        s.timed = {1 + used_k, r.seconds};
        if (look_n > 0) s.lookup.observe(r.tokens());
        ++s.result.speculative.rounds;
        const engine::SpecSource used_src = used_k > 0 ? choice.source : engine::SpecSource::None;
        switch (used_src) {
        case engine::SpecSource::Mtp:
            controller_->record_mtp_outcome(used_k, r.accepted);
            ++s.result.speculative.mtp_rounds;
            s.result.speculative.mtp_drafted += std::uint64_t(used_k);
            s.result.speculative.mtp_accepted += std::uint64_t(r.accepted);
            ++local_.mtp_rounds;
            local_.mtp_drafted_tokens += std::uint64_t(used_k);
            local_.mtp_accepted_tokens += std::uint64_t(r.accepted);
            break;
        case engine::SpecSource::Lookup:
            controller_->record_lookup_outcome(0, used_k, r.accepted);
            ++s.result.speculative.lookup_rounds;
            s.result.speculative.lookup_drafted += std::uint64_t(used_k);
            s.result.speculative.lookup_accepted += std::uint64_t(r.accepted);
            ++local_.lookup_rounds;
            local_.lookup_drafted_tokens += std::uint64_t(used_k);
            local_.lookup_accepted_tokens += std::uint64_t(r.accepted);
            break;
        case engine::SpecSource::None:
            controller_->record_plain_round();
            ++s.result.speculative.plain_steps;
            break;
        }
        s.result.speculative.drafted_tokens += std::uint64_t(used_k);
        s.result.speculative.accepted_tokens += std::uint64_t(r.accepted);
        for (int i = 0; i < std::min(r.accepted, kMaxPositionStats); ++i) {
            ++s.result.speculative.accepted_per_position[std::size_t(i)];
        }

        const auto licensed = r.tokens();
        s.seq.insert(s.seq.end(), licensed.begin(), licensed.end());
        s.anchor = licensed.back();
        std::copy(std::begin(r.mtp_drafts), std::end(r.mtp_drafts), s.mtp_drafts.begin());
        s.mtp_tree      = r.next_tree;
        s.mtp_available = r.mtp_count;

        const std::int32_t new_pos = rt_->position(s.slot_id);
        register_completed_pages(s, new_pos);
        if (new_pos > 0 && (new_pos % kParallelPeriodicSnapshotInterval) == 0 &&
            !s.session.in_reasoning()) {
            maybe_save_checkpoint(s, new_pos, s.anchor,
                                  engine::PagePool::CheckpointKind::Periodic);
        }

        s.decision = feed_slot(s, licensed);
        if (s.decision.finished()) finalize_slot(s);
        if (local_.decode_steps % 32 == 0) publish_stats();
    } catch (...) {
        auto rq = s.rq;
        release_slot(s);
        rq->fail(std::current_exception());
    }
}

void Engine::Impl::run_parallel() {
    // With MTP or DFlash2 active, interleaved B=1 speculative decode outperforms plain B=2
    // batched decode on both aggregate and per-stream throughput; enter batched decode at B>=3.
    const int auto_batch_min = (mtp_enabled_ || dflash_enabled_) ? 3 : 2;
    const int eff_batch_min =
        options.batch_min > 0 ? static_cast<int>(options.batch_min) : auto_batch_min;
    std::size_t rr_decode = 0;

    for (;;) {
        admit_waiting_slots();

        bool any_active = false;
        for (const auto& sl : slots_) {
            if (sl.phase != ActiveSlot::Phase::Free) {
                any_active = true;
                break;
            }
        }
        if (!any_active) {
            std::unique_lock lock(mu);
            cv.wait(lock, [this] { return stopping || !queue.empty(); });
            if (stopping) break;
            continue;
        }
        if (stopping) break;

        // 1. Handle cancellations and thinking-budget control tokens on decoding slots.
        for (auto& sl : slots_) {
            if (sl.phase != ActiveSlot::Phase::Decoding) continue;
            if (sl.rq->cancelled.load()) {
                sl.decision = sl.session.preview_terminal(FinishReason::Cancelled);
                publish_slot_output(sl, sl.session.commit_preview());
                finalize_slot(sl);
                continue;
            }
            if (sl.decision.continuation == text::ContinuationAction::ApplyTargetControl) {
                apply_slot_control(sl);
            }
        }

        // 2. Chunked prefill: prioritize any cold shared-prefix leader, otherwise pick the
        //    Prefilling slot with the fewest remaining tokens (SRPF) to minimize TTFT.
        const std::size_t n_slots = slots_.size();
        ActiveSlot* prefill_slot  = nullptr;
        for (auto& sl : slots_) {
            if (sl.phase != ActiveSlot::Phase::Prefilling) continue;
            if (!prefill_slot) {
                prefill_slot = &sl;
                continue;
            }
            if (sl.prefix_leader != prefill_slot->prefix_leader) {
                if (sl.prefix_leader) prefill_slot = &sl;
                continue;
            }
            const std::int32_t rem_cand = sl.prompt_len - sl.prefill_pos;
            const std::int32_t rem_best = prefill_slot->prompt_len - prefill_slot->prefill_pos;
            if (rem_cand < rem_best || (rem_cand == rem_best && sl.t_begin < prefill_slot->t_begin)) {
                prefill_slot = &sl;
            }
        }

        bool did_prefill    = false;
        double prefill_secs = 0.0;
        if (prefill_slot) {
            const auto t_p0 = Clock::now();
            step_prefill_slot(*prefill_slot);
            prefill_secs = seconds_between(t_p0, Clock::now());
            did_prefill  = true;
        }

        // 3. Balanced 50/50 decode phase: when a prefill chunk ran, grant decoding slots an equal
        //    time slice (clamped to [15ms, 250ms]) so concurrent prefills cannot stall streaming.
        const double decode_budget =
            did_prefill ? std::clamp(prefill_secs, 0.015, 0.250) : 0.0;
        const auto t_dec0 = Clock::now();
        std::vector<ActiveSlot*> decoding;
        decoding.reserve(n_slots);

        for (;;) {
            if (stopping) break;
            decoding.clear();
            for (auto& sl : slots_) {
                if (sl.phase == ActiveSlot::Phase::Decoding) {
                    if (sl.rq->cancelled.load()) {
                        sl.decision = sl.session.preview_terminal(FinishReason::Cancelled);
                        publish_slot_output(sl, sl.session.commit_preview());
                        finalize_slot(sl);
                        continue;
                    }
                    if (sl.decision.continuation == text::ContinuationAction::ApplyTargetControl) {
                        apply_slot_control(sl);
                        continue;
                    }
                    decoding.push_back(&sl);
                }
            }

            if (decoding.empty()) break;
            const std::size_t active_before = decoding.size();
            if (static_cast<int>(decoding.size()) >= eff_batch_min) {
                step_decode_batched(decoding);
            } else {
                // Interleaved B=1 DFlash2/MTP speculative decode (round-robin across decoding slots).
                ActiveSlot* chosen = nullptr;
                for (std::size_t i = 0; i < n_slots; ++i) {
                    const std::size_t idx = (rr_decode + i) % n_slots;
                    if (slots_[idx].phase == ActiveSlot::Phase::Decoding) {
                        chosen    = &slots_[idx];
                        rr_decode = (idx + 1) % n_slots;
                        break;
                    }
                }
                if (chosen) step_decode_single(*chosen);
            }

            if (!did_prefill) break;

            // If a decoding slot just completed and requests are waiting, return to admission.
            std::size_t active_after = 0;
            for (const auto& sl : slots_) {
                if (sl.phase == ActiveSlot::Phase::Decoding) ++active_after;
            }
            if (active_after < active_before) {
                std::lock_guard lock(mu);
                if (!queue.empty()) break;
            }
            if (seconds_between(t_dec0, Clock::now()) >= decode_budget) break;
        }
    }

    // Release any remaining active slots on shutdown.
    for (auto& sl : slots_) {
        if (sl.phase != ActiveSlot::Phase::Free) {
            auto rq = sl.rq;
            release_slot(sl);
            if (rq) {
                rq->fail(std::make_exception_ptr(
                    RequestError(RequestErrorKind::Unavailable, "engine is shutting down")));
            }
        }
    }
}

void Engine::Impl::process(RequestState& rq) {
    const auto t_begin = Clock::now();
    GenerationResult result;
    result.prompt                     = rq.summary;
    result.thinking.configured_budget = rq.options.execution.thinking.budget;
    result.speculative.backend        = options.speculative.backend;
    result.timings.prepare_seconds    = rq.preparation.seconds;

    if (rq.cancelled.load()) {
        result.finish_reason = FinishReason::Cancelled;
        rq.finish(std::move(result));
        return;
    }
    if (t_begin > rq.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "inference request expired while waiting in the queue");
    }

    const std::vector<std::int32_t>& prompt = rq.prompt.token_ids;
    const auto n                            = static_cast<std::int32_t>(prompt.size());
    const std::int32_t capacity             = rt_->options().max_context;
    if (n == 0) throw RequestError(RequestErrorKind::InvalidRequest, "prompt is empty");
    if (n >= capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prompt of " + std::to_string(n) + " tokens leaves no room in context " +
                               std::to_string(capacity));
    }
    const std::uint32_t requested   = rq.options.execution.requested_output_tokens;
    const auto room                 = static_cast<std::uint32_t>(capacity - n);
    const std::uint32_t effective   = std::min(requested, room);
    const FinishReason limit_reason =
        requested <= room ? FinishReason::OutputLimit : FinishReason::ContextCapacity;

    text::OutputSession session = frontend.make_output_session(
        rq.prompt, rq.options.stop, rq.options.output, rq.options.execution.thinking);
    try {
        session.validate_generation_capacity(effective);
    } catch (const std::invalid_argument& error) {
        throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient, error.what());
    }

    kernels::SamplingConfig sampling;
    sampling.temperature       = rq.sampling.temperature;
    sampling.top_k             = rq.sampling.top_k;
    sampling.top_p             = rq.sampling.top_p;
    sampling.min_p             = rq.sampling.min_p;
    sampling.presence_penalty  = rq.sampling.presence_penalty;
    sampling.frequency_penalty = rq.sampling.frequency_penalty;
    sampling.seed              = rq.sampling.seed;
    runner_->set_sampling(sampling);

    // Session reuse (token + multimodal tag equality so distinct same-size images never collide).
    std::int32_t reused = 0;
    try {
        if (rq.prompt.allow_prefix_reuse && rq.options.execution.allow_prefix_reuse) {
            std::size_t lcp       = engine::common_prefix(seq_, prompt);
            const auto& p_tags    = rq.vision.token_tags;
            const std::size_t cap = std::min(lcp, seq_tags_.size());
            std::size_t v_lcp     = 0;
            while (v_lcp < cap) {
                const std::uint64_t p_tag =
                    v_lcp < p_tags.size() ? p_tags[v_lcp] : 0ULL;
                if (seq_tags_[v_lcp] != p_tag) break;
                ++v_lcp;
            }
            lcp    = v_lcp;
            reused = sessions_->restore_best(*rt_, lcp, prompt.size());
        }
        if (reused == 0) {
            rt_->reset_sequence();
            sessions_->clear();
        } else {
            ++local_.snapshot_restores;
            sessions_->drop_above(reused);
            rt_->reset_dflash_supplement(
                std::span<const std::int32_t>(prompt).subspan(0, std::size_t(reused)));
            spdlog::info("reused {} tokens", reused);
        }
    } catch (...) {
        seq_.clear();
        seq_tags_.clear();
        sessions_->clear();
        throw;
    }
    SlotVisionState slot_vis;
    encode_uncached_vision(rq.vision, reused, slot_vis);
    const std::int32_t mrope_delta = rq.vision.active ? rq.vision.mrope_pos_delta : 0;
    rt_->set_mrope_pos_delta(0, mrope_delta);

    seq_.assign(prompt.begin(), prompt.end());
    seq_tags_.resize(prompt.size(), 0ULL);
    for (std::size_t i = 0; i < std::min(prompt.size(), rq.vision.token_tags.size()); ++i) {
        seq_tags_[i] = rq.vision.token_tags[i];
    }
    const auto push_decode_tag = [&](std::size_t count) {
        for (std::size_t k = 0; k < count; ++k) {
            const auto idx = static_cast<std::int32_t>(seq_tags_.size());
            seq_tags_.push_back(vision::compute_text_token_tag(idx, idx + mrope_delta));
        }
    };
    result.reused_prompt_tokens = static_cast<std::uint32_t>(reused);
    ++local_.requests;
    local_.reused_prompt_tokens += static_cast<std::uint64_t>(reused);

    if (rq.streaming()) {
        Event start;
        start.kind  = Event::Kind::Start;
        start.start = GenerationStart{rq.summary, static_cast<std::uint32_t>(reused)};
        rq.push(std::move(start));
    }
    const auto push_progress = [&](std::int32_t position) {
        if (!rq.streaming() || !rq.observation.prompt_progress) return;
        Event e;
        e.kind     = Event::Kind::Progress;
        e.progress = PromptProgress{static_cast<std::uint32_t>(n),
                                    static_cast<std::uint32_t>(reused),
                                    static_cast<std::uint32_t>(position),
                                    ns_between(t_begin, Clock::now())};
        rq.push(std::move(e));
    };
    push_progress(reused);

    std::vector<TokenId> generated;
    const auto publish = [&](text::PublishedOutput output) {
        for (OutputDelta& delta : output) {
            if (delta.text.empty()) continue;
            (delta.channel == OutputChannel::Reasoning ? result.reasoning : result.content) +=
                delta.text;
            if (rq.streaming()) {
                Event e;
                e.kind  = Event::Kind::Delta;
                e.delta = std::move(delta);
                rq.push(std::move(e));
            }
        }
    };
    Clock::time_point t_first{};
    const auto push_timing = [&] {
        if (!rq.streaming() || !rq.observation.live_timings || generated.empty()) return;
        Event e;
        e.kind   = Event::Kind::Timing;
        e.timing = GenerationTimingObservation{static_cast<std::uint32_t>(generated.size()),
                                               ns_between(t_begin, t_first),
                                               ns_between(t_first, Clock::now())};
        rq.push(std::move(e));
    };
    const auto feed = [&](std::span<const TokenId> tokens) {
        const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
        text::OutputDecision decision = session.preview_model(tokens, remaining, limit_reason);
        generated.insert(generated.end(), tokens.begin(),
                         tokens.begin() + static_cast<std::ptrdiff_t>(decision.accepted_tokens));
        push_timing();
        publish(session.commit_preview());
        return decision;
    };

    text::OutputDecision decision;
    try {
        // Prefill.
        const auto t_prefill = Clock::now();
        model::PrefillHooks hooks;
        hooks.after_chunk = [&](std::int32_t position) {
            if (position < n && position % engine::kSnapshotInterval == 0) {
                sessions_->take(*rt_);
            }
            push_progress(position);
            if (rq.cancelled.load() && position < n) throw PrefillCancelled{position};
        };
        try {
            if (!rq.vision.active) {
                constexpr std::int32_t kMinSysCheckpointTokens = 256;
                const std::int32_t sys_ckpt =
                    (static_cast<std::int32_t>(rq.prompt.system_prefix_tokens) /
                     engine::kPageTokens) *
                    engine::kPageTokens;
                std::int32_t cur = reused;
                if (sys_ckpt >= kMinSysCheckpointTokens && sys_ckpt > cur && sys_ckpt < n) {
                    rt_->prefill(std::span<const std::int32_t>(prompt).subspan(
                                     std::size_t(cur), std::size_t(sys_ckpt - cur)),
                                 &hooks, prompt[std::size_t(sys_ckpt)]);
                    if (sys_ckpt % engine::kSnapshotInterval != 0) {
                        sessions_->take(*rt_);
                    }
                    cur = sys_ckpt;
                }
                rt_->prefill(std::span<const std::int32_t>(prompt).subspan(std::size_t(cur)),
                             &hooks);
            } else {
                const std::int32_t max_ch = rt_->options().prefill_chunk;
                std::int32_t p0           = reused;
                while (p0 < n) {
                    const std::int32_t p1 = std::min(n, p0 + max_ch);
                    std::optional<std::int32_t> next_tok;
                    if (p1 < n) next_tok = prompt[std::size_t(p1)];
                    model::ChunkVisionData cvd{};
                    cvd.mrope_positions = rq.vision.mrope_positions.data() + p0;
                    std::vector<std::int32_t> local_vis_rows;
                    const auto it0 = std::lower_bound(slot_vis.vis_token_pos.begin(),
                                                      slot_vis.vis_token_pos.end(), p0);
                    const auto it1 = std::lower_bound(it0, slot_vis.vis_token_pos.end(), p1);
                    if (it1 > it0) {
                        const auto idx0 =
                            static_cast<std::size_t>(it0 - slot_vis.vis_token_pos.begin());
                        const auto count = static_cast<std::size_t>(it1 - it0);
                        local_vis_rows.resize(count);
                        for (std::size_t k = 0; k < count; ++k) {
                            local_vis_rows[k] = slot_vis.vis_token_pos[idx0 + k] - p0;
                        }
                        cvd.vis_count       = static_cast<std::int32_t>(count);
                        cvd.vis_rows        = local_vis_rows.data();
                        cvd.vis_embeds_host = slot_vis.vis_embeds.data() +
                                              idx0 * static_cast<std::size_t>(
                                                         vision_config.out_hidden_size);
                    }
                    rt_->prefill_one_chunk(
                        std::span<const std::int32_t>(prompt).subspan(std::size_t(p0),
                                                                      std::size_t(p1 - p0)),
                        next_tok, &hooks, 0, &cvd);
                    p0 = p1;
                }
            }
        } catch (const PrefillCancelled& cancelled) {
            seq_.resize(std::size_t(cancelled.position) + 1);
            if (seq_tags_.size() > seq_.size()) seq_tags_.resize(seq_.size());
            sessions_->drop_above(cancelled.position);
            local_.computed_prefill_tokens += std::uint64_t(cancelled.position - reused);
            result.finish_reason           = FinishReason::Cancelled;
            result.timings.prefill_seconds = seconds_between(t_prefill, Clock::now());
            result.timings.total_seconds =
                rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
            rq.finish(std::move(result));
            return;
        }
        local_.computed_prefill_tokens += std::uint64_t(n - reused);
        sessions_->take(*rt_);  // prompt end

        model::StepResult step         = runner_->first_token(n);
        t_first                        = Clock::now();
        result.timings.prefill_seconds = seconds_between(t_prefill, t_first);
        result.timings.prompt_wall_seconds = seconds_between(t_begin, t_first);
        result.timings.first_token_seconds =
            rq.preparation.seconds + seconds_between(rq.submitted, t_first);
        local_.prefill_seconds += result.timings.prefill_seconds;

        slot_vis.release_embeds();
        TokenId anchor = step.licensed[0];
        seq_.push_back(anchor);
        push_decode_tag(1);
        std::array<std::int32_t, model::kStepMaxTokens> mtp_drafts{};
        std::copy(std::begin(step.mtp_drafts), std::end(step.mtp_drafts), mtp_drafts.begin());
        TreeSpecDev mtp_tree = step.next_tree;
        int mtp_available    = step.mtp_count;
        decision          = feed(std::span<const TokenId>(&anchor, 1));

        const bool lookup_enabled = options.speculative.backend == SpeculativeBackend::Auto ||
                                    options.speculative.backend == SpeculativeBackend::Lookup;
        result.speculative.accepted_per_position.assign(kMaxPositionStats, 0);
        const auto t_decode = Clock::now();
        struct {
            int width      = 0;
            double seconds = 0.0;
        } timed;
        const auto record_timed = [&] {
            if (timed.width > 0) {
                controller_->record_step(timed.width, timed.seconds, 0.0);
            }
            timed.width = 0;
        };
        while (!decision.finished()) {
            if (decision.continuation == text::ContinuationAction::ApplyTargetControl) {
                record_timed();
                const auto control_span = session.pending_control_tokens();
                const std::vector<TokenId> control(control_span.begin(), control_span.end());
                std::vector<TokenId> forced{anchor};
                forced.insert(forced.end(), control.begin(), control.end() - 1);
                for (const TokenId token : forced) {
                    if (rt_->position() + 1 > capacity) break;
                    const bool loop4hc_active =
                        rt_->has_hccascade()
                            ? (rt_->options().hccascade_all_tokens || session.in_reasoning())
                            : (!rt_->options().loop4hc_thinking_only || session.in_reasoning());
                    const model::StepResult r =
                        runner_->step(token, {}, false, 0, loop4hc_active);
                    ++local_.decode_steps;
                    controller_->record_step(1, r.seconds, 0.0);
                }
                seq_.insert(seq_.end(), control.begin(), control.end());
                push_decode_tag(control.size());
                const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
                decision             = session.preview_control(control, remaining);
                generated.insert(generated.end(), control.begin(), control.end());
                push_timing();
                publish(session.commit_preview());
                anchor        = control.back();
                mtp_available = 0;
                continue;
            }
            if (rq.cancelled.load()) {
                decision = session.preview_terminal(FinishReason::Cancelled);
                publish(session.commit_preview());
                break;
            }
            const std::int32_t pos = rt_->position();
            const auto remaining   = static_cast<std::uint32_t>(effective - generated.size());
            const std::uint32_t model_remaining = session.model_token_budget_remaining(remaining);
            if (model_remaining == 0 || pos + 1 > capacity) {
                decision = session.preview_terminal(FinishReason::ContextCapacity);
                publish(session.commit_preview());
                break;
            }
            const int kmax = std::max(
                0, std::min({kMaxLookupDrafts, static_cast<int>(model_remaining) - 1,
                             capacity - pos - 1}));

            std::array<TokenId, kMaxLookupDrafts> look{};
            int look_n   = 0;
            float look_p = 0.0F;
            if (lookup_enabled && kmax > 0) {
                look_n = static_cast<int>(lookup_.propose(
                    seq_, std::span<TokenId>(look.data(), std::size_t(kmax))));
                if (look_n > 0) look_p = std::exp(lookup_.log_probability());
            }
            const engine::SpecDecision choice =
                controller_->decide(std::min(mtp_available, kmax), look_n, look_p);
            record_timed();
            std::span<const std::int32_t> drafts;
            if (choice.source == engine::SpecSource::Mtp) {
                drafts = std::span<const std::int32_t>(mtp_drafts.data(), std::size_t(choice.k));
            } else if (choice.source == engine::SpecSource::Lookup) {
                drafts = std::span<const std::int32_t>(look.data(), std::size_t(choice.k));
            }

            const bool loop4hc_active =
                rt_->has_hccascade()
                    ? (rt_->options().hccascade_all_tokens || session.in_reasoning())
                    : (!rt_->options().loop4hc_thinking_only || session.in_reasoning());
            TreeSpecDev sub_tree{};
            const TreeSpecDev* step_tree = nullptr;
            if (mtp_tree_enabled_ && choice.k > 0 && choice.source == engine::SpecSource::Mtp &&
                mtp_tree.active) {
                if (mtp_tree.num_nodes == choice.k + 1) {
                    step_tree = &mtp_tree;
                } else {
                    sub_tree  = make_tree_spec_host(mtp_tree.parent, choice.k + 1);
                    step_tree = &sub_tree;
                }
            }
            const model::StepResult r = runner_->step(
                anchor, drafts, choice.source == engine::SpecSource::Mtp, 0, loop4hc_active,
                step_tree);
            const int width = 1 + choice.k;
            ++local_.decode_steps;
            local_.committed_decode_tokens += static_cast<std::uint64_t>(r.count);
            timed = {width, r.seconds};
            if (look_n > 0) lookup_.observe(r.tokens());
            ++result.speculative.rounds;
            switch (choice.source) {
            case engine::SpecSource::Mtp:
                controller_->record_mtp_outcome(choice.k, r.accepted);
                ++result.speculative.mtp_rounds;
                result.speculative.mtp_drafted += std::uint64_t(choice.k);
                result.speculative.mtp_accepted += std::uint64_t(r.accepted);
                ++local_.mtp_rounds;
                local_.mtp_drafted_tokens += std::uint64_t(choice.k);
                local_.mtp_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::Lookup:
                controller_->record_lookup_outcome(0, choice.k, r.accepted);
                ++result.speculative.lookup_rounds;
                result.speculative.lookup_drafted += std::uint64_t(choice.k);
                result.speculative.lookup_accepted += std::uint64_t(r.accepted);
                ++local_.lookup_rounds;
                local_.lookup_drafted_tokens += std::uint64_t(choice.k);
                local_.lookup_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::None:
                controller_->record_plain_round();
                ++result.speculative.plain_steps;
                break;
            }
            result.speculative.drafted_tokens += std::uint64_t(choice.k);
            result.speculative.accepted_tokens += std::uint64_t(r.accepted);
            for (int i = 0; i < std::min(r.accepted, kMaxPositionStats); ++i) {
                ++result.speculative.accepted_per_position[std::size_t(i)];
            }

            const auto licensed = r.tokens();
            seq_.insert(seq_.end(), licensed.begin(), licensed.end());
            push_decode_tag(licensed.size());
            anchor = licensed.back();
            std::copy(std::begin(r.mtp_drafts), std::end(r.mtp_drafts), mtp_drafts.begin());
            mtp_tree      = r.next_tree;
            mtp_available = r.mtp_count;
            decision      = feed(licensed);
            if (local_.decode_steps % 32 == 0) publish_stats();
        }
        record_timed();
        const auto t_end                       = Clock::now();
        result.timings.decode_seconds          = seconds_between(t_decode, t_end);
        result.timings.generation_wall_seconds = seconds_between(t_first, t_end);
        local_.decode_seconds += result.timings.decode_seconds;
        sessions_->take(*rt_);  // generation end
    } catch (...) {
        seq_.clear();
        seq_tags_.clear();
        sessions_->clear();
        throw;
    }

    result.generated_token_ids = std::move(generated);
    result.finish_reason       = decision.finish_reason;
    result.matched_stop_string = session.matched_stop_string();
    result.tool_calls          = session.take_tool_calls();
    result.tool_call_parse     = session.tool_call_parse_diagnostics();
    result.reasoning_tokens    = session.reasoning_tokens();
    result.thinking            = session.thinking_stats();
    result.timings.total_seconds =
        rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
    publish_stats();
    rq.finish(std::move(result));
}

// ---------------------------------------------------------------------------------------------
// GenerationHandle

class GenerationHandle::Impl {
public:
    Impl(std::shared_ptr<const void> engine_impl, std::shared_ptr<RequestState> request_state)
        : engine(std::move(engine_impl)), state(std::move(request_state)) {}

    ~Impl() {
        if (!consumed) state->cancelled.store(true);
    }

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    std::shared_ptr<const void> engine;
    std::shared_ptr<RequestState> state;
    bool consumed = false;
};

GenerationHandle::GenerationHandle() noexcept = default;
GenerationHandle::~GenerationHandle()         = default;
GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr && !impl_->consumed; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty{};
    return impl_ ? impl_->state->sampling : empty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (!impl_ || impl_->consumed) throw std::logic_error("generation handle is empty or consumed");
    RequestState& st = *impl_->state;
    if (st.streaming() != (sink != nullptr)) {
        throw std::invalid_argument("GenerationHandle wait sink does not match its consumer mode");
    }
    impl_->consumed = true;
    try {
        std::unique_lock lock(st.mu);
        for (;;) {
            while (!st.events.empty()) {
                Event event = std::move(st.events.front());
                st.events.pop_front();
                lock.unlock();
                switch (event.kind) {
                case Event::Kind::Start:
                    sink->start(event.start);
                    break;
                case Event::Kind::Progress:
                    sink->progress(event.progress);
                    break;
                case Event::Kind::Timing:
                    sink->timing(event.timing);
                    break;
                case Event::Kind::Delta:
                    sink->publish(std::move(event.delta));
                    break;
                }
                lock.lock();
            }
            if (st.done) break;
            st.cv.wait_for(lock, std::chrono::milliseconds(20));
            if (!st.done && st.events.empty()) {
                lock.unlock();
                if (cancellation.requested()) st.cancelled.store(true);
                lock.lock();
            }
        }
        if (st.error) std::rethrow_exception(st.error);
        return std::move(st.result);
    } catch (...) {
        st.cancelled.store(true);
        throw;
    }
}

// ---------------------------------------------------------------------------------------------
// Engine

Engine::Engine(EngineOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}
Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    auto impl = std::make_unique<PreparedPrompt::Impl>();

    // Collect multimodal parts in reading order before moving PromptInput into text::Frontend.
    std::vector<ChatContentPart> media_parts;
    for (const ChatMessage& msg : input.messages) {
        for (const ChatContentPart& part : msg.parts) {
            if (part.kind != ChatContentPartKind::Text) {
                media_parts.push_back(part);
            }
        }
    }

    const auto t_prep0 = Clock::now();
    impl->text         = impl_->frontend.prepare(std::move(input), control);

    if (!media_parts.empty()) {
        if (!impl_->vision_ready) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "vision input is disabled or unavailable for this model");
        }
        const auto check_ctrl = [&](std::string_view stage) {
            if (control.cancellation.requested()) {
                throw RequestError(RequestErrorKind::Cancelled,
                                   "inference request was cancelled during " + std::string(stage));
            }
            if (control.deadline != std::chrono::steady_clock::time_point{} &&
                std::chrono::steady_clock::now() >= control.deadline) {
                throw RequestError(RequestErrorKind::QueueTimeout,
                                   "inference request expired during " + std::string(stage));
            }
        };

        const auto& vopt = impl_->options.vision;
        const auto& vcfg = impl_->vision_config;

        vision::MediaAcquireConfig acq;
        acq.allow_remote_media       = vopt.allow_remote_media;
        acq.allow_private_media_urls = vopt.allow_private_media_urls;
        acq.max_media_bytes          = vopt.max_media_bytes;

        vision::ImagePreprocessConfig img_cfg;
        img_cfg.patch_size          = vcfg.patch_size;
        img_cfg.temporal_patch_size = vcfg.temporal_patch;
        img_cfg.spatial_merge_size  = vcfg.spatial_merge;
        img_cfg.min_pixels          = vopt.min_pixels;
        img_cfg.max_pixels          = vopt.max_pixels;
        img_cfg.mean                = vcfg.image_mean;
        img_cfg.std_dev             = vcfg.image_std;

        vision::VideoDecodeConfig vid_cfg;
        vid_cfg.target_fps          = vopt.video_fps;
        vid_cfg.min_frames          = vopt.min_frames;
        vid_cfg.max_frames          = vopt.max_frames;
        vid_cfg.patch_size          = vcfg.patch_size;
        vid_cfg.temporal_patch_size = vcfg.temporal_patch;
        vid_cfg.spatial_merge_size  = vcfg.spatial_merge;
        vid_cfg.frame_min_pixels    = vopt.video_min_pixels;
        vid_cfg.frame_max_pixels    = vopt.video_max_pixels;
        vid_cfg.mean                = vcfg.image_mean;
        vid_cfg.std_dev             = vcfg.image_std;

        std::vector<vision::PreprocessedMedia> media;
        media.reserve(media_parts.size());
        for (const ChatContentPart& mp : media_parts) {
            check_ctrl("vision media preprocessing");
            if (mp.kind == ChatContentPartKind::Image) {
                const vision::AcquiredMedia raw = vision::acquire_media(mp.url, acq);
                media.push_back(vision::preprocess_image_bytes(raw.bytes, img_cfg));
            } else if (mp.kind == ChatContentPartKind::Video) {
                if (!mp.video_frames.empty()) {
                    media.push_back(vision::preprocess_video_frames(mp.video_frames, acq, vid_cfg,
                                                                    mp.video_fps));
                } else {
                    const vision::AcquiredMedia raw = vision::acquire_media(mp.url, acq);
                    media.push_back(
                        vision::preprocess_video_container(raw.bytes, vid_cfg, mp.video_fps));
                }
            }
        }
        check_ctrl("vision prompt expansion");

        vision::VisionSpecialTokens special;
        special.vision_start_id = vcfg.vision_start_id;
        special.vision_end_id   = vcfg.vision_end_id;
        special.image_token_id  = vcfg.image_token_id;
        special.video_token_id  = vcfg.video_token_id;
        special.spatial_merge   = vcfg.spatial_merge;

        vision::ExpandedPrompt exp = vision::expand_multimodal_prompt(
            impl->text.token_ids, media,
            [&](std::string_view sv) { return impl_->frontend.tokenize_text(sv); }, special,
            engine::kPageTokens);

        if (exp.token_ids.size() > impl_->options.max_context) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               "multimodal prompt of " + std::to_string(exp.token_ids.size()) +
                                   " tokens exceeds max_context " +
                                   std::to_string(impl_->options.max_context));
        }

        impl->text.token_ids            = std::move(exp.token_ids);
        impl->vision.active             = true;
        impl->vision.media              = std::move(media);
        impl->vision.media_spans        = std::move(exp.media_spans);
        impl->vision.mrope_pos_delta    = exp.mrope_pos_delta;
        impl->vision.page_salts         = std::move(exp.page_salts);
        impl->vision.token_tags         = std::move(exp.token_tags);
        impl->vision.mrope_positions.resize(exp.mrope_positions.size());
        for (std::size_t i = 0; i < exp.mrope_positions.size(); ++i) {
            const auto& p = exp.mrope_positions[i];
            impl->vision.mrope_positions[i] = make_int3(p.t, p.h, p.w);
        }
        impl->text.stats.seconds = seconds_between(t_prep0, Clock::now());
    }

    impl->summary = PromptSummary{impl->text.starts_in_reasoning,
                                  static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_reuse) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare_tokens(std::move(token_ids), allow_prefix_reuse);
    impl->summary = PromptSummary{false, static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    return impl_->frontend.tokenize_text(text);
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    return impl_->frontend.count_tokens(std::move(input), control);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    return impl_->frontend.sampling_defaults();
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (!prompt) throw std::invalid_argument("prepared prompt is empty");
    auto state         = std::make_shared<RequestState>();
    state->submitted   = Clock::now();
    state->prompt      = std::move(prompt.impl_->text);
    state->vision      = std::move(prompt.impl_->vision);
    state->summary     = prompt.impl_->summary;
    state->preparation = state->prompt.stats;
    state->mode        = consumer_mode;
    state->observation = observation;
    state->deadline =
        pending_deadline != std::chrono::steady_clock::time_point{}
            ? pending_deadline
            : state->submitted + std::chrono::milliseconds(impl_->options.pending_timeout_ms);
    std::uint64_t seed = 0;
    if (impl_->options.seed) {
        seed = *impl_->options.seed;
    } else {
        std::lock_guard lock(impl_->mu);
        seed = impl_->seed_rng();
    }
    state->sampling = impl_->frontend.resolve_sampling(options.execution.sampling,
                                                       state->summary.starts_in_reasoning, seed);
    state->options  = std::move(options);
    prompt.impl_.reset();

    if (state->options.execution.requested_output_tokens == 0) {
        GenerationResult result;
        result.prompt                     = state->summary;
        result.finish_reason              = FinishReason::OutputLimit;
        result.thinking.configured_budget = state->options.execution.thinking.budget;
        result.timings.prepare_seconds    = state->preparation.seconds;
        result.timings.total_seconds      = state->preparation.seconds;
        if (state->streaming()) {
            Event start;
            start.kind  = Event::Kind::Start;
            start.start = GenerationStart{state->summary, 0};
            state->push(std::move(start));
        }
        state->finish(std::move(result));
    } else {
        impl_->enqueue(state);
    }
    return GenerationHandle(std::make_unique<GenerationHandle::Impl>(impl_, std::move(state)));
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    GenerationHandle handle =
        submit(std::move(prompt), std::move(options),
               sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate);
    return handle.wait(sink, cancellation);
}

const EngineOptions& Engine::options() const { return impl_->options; }

LoadSummary Engine::load_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->load;
}

MemorySummary Engine::memory_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->memory;
}

RuntimeStats Engine::runtime_stats() const {
    std::lock_guard lock(impl_->mu);
    RuntimeStats stats     = impl_->stats;
    stats.waiting_requests = static_cast<std::uint32_t>(impl_->queue.size());
    stats.active_requests  = impl_->active_count;
    stats.active_request   = impl_->active_count > 0;
    return stats;
}

bool Engine::is_available() const {
    std::lock_guard lock(impl_->mu);
    return impl_->available;
}

void Engine::reset_memory_peaks() noexcept {}

}  // namespace qwengine
