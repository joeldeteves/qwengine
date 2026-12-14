// Modified for qwengine from cinference:src/serve/http_server.cpp @ 383e5db. See NOTICE.
// qwengine changes: Chat Completions/models/health routes only; spdlog request and stats lines.
#include "serve/http_server.h"

#include "serve/openai_common.h"
#include "serve/request_validation.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qwengine::serve {
namespace {

void write_internal_error(httplib::Response& res, const std::string& message) {
    ApiError error;
    error.status  = 500;
    error.type    = "internal_error";
    error.message = message;
    write_openai_error(res, error);
}

} // namespace

HttpServer::HttpServer(ServeOptions options, std::shared_ptr<spdlog::logger> logger)
    : options_(std::move(options)), logger_(std::move(logger)) {
    // Active parallel slots plus the FIFO; one extra worker answers health/models while busy.
    const std::size_t queued_requests =
        static_cast<std::size_t>(options_.engine.max_parallel) +
        options_.engine.max_pending_requests;
    const std::size_t worker_count    = queued_requests + 1;
    server_.new_task_queue            = [queued_requests, worker_count] {
        return new httplib::ThreadPool(worker_count, worker_count, queued_requests);
    };
    server_.set_socket_options(configure_http_server_socket);
    server_.set_payload_max_length(options_.max_request_bytes);
    register_routes();
}

HttpServer::RequestLifecycle::RequestLifecycle(HttpServer& owner, std::uint64_t id,
                                               std::string summary)
    : owner_(&owner), id_(id), started_(std::chrono::steady_clock::now()) {
    owner_->logger_->info("request {} start {}", id_, summary);
}

void HttpServer::RequestLifecycle::done(const GenerationOutcome& outcome) {
    if (finished_.exchange(true)) return;
    const auto& m = outcome.metrics;
    if (std::isfinite(m.ttft_seconds) && m.ttft_seconds > 0.0) {
        owner_->ttft_us_sum_.fetch_add(static_cast<std::uint64_t>(m.ttft_seconds * 1.0e6),
                                       std::memory_order_relaxed);
        owner_->ttft_count_.fetch_add(1, std::memory_order_relaxed);
    }
    if (outcome.completion_tokens > 1 && std::isfinite(m.generation_wall_seconds) &&
        m.generation_wall_seconds > 0.0) {
        owner_->tpot_us_sum_.fetch_add(
            static_cast<std::uint64_t>(m.generation_wall_seconds * 1.0e6),
            std::memory_order_relaxed);
        owner_->tpot_intervals_.fetch_add(
            static_cast<std::uint64_t>(outcome.completion_tokens - 1),
            std::memory_order_relaxed);
    }
    const double decode_rate =
        m.generation_wall_seconds > 0.0 && outcome.completion_tokens > 1
            ? (outcome.completion_tokens - 1) / m.generation_wall_seconds
            : 0.0;
    owner_->logger_->info(
        "request {} done prompt={} reused={} completion={} reasoning={} tool_calls={} "
        "ttft={:.3f}s prefill={:.3f}s decode={:.1f} tok/s spec={}/{} total={:.3f}s",
        id_, outcome.prompt_tokens, m.reused_prompt_tokens, outcome.completion_tokens,
        outcome.reasoning_tokens, outcome.tool_calls.size(), m.ttft_seconds, m.prefill_seconds,
        decode_rate, m.speculative_accepted_tokens, m.speculative_draft_tokens,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count());
}

void HttpServer::RequestLifecycle::failure(const std::string& reason) {
    if (finished_.exchange(true)) return;
    owner_->logger_->warn("request {} failed: {}", id_, reason);
}

void HttpServer::RequestLifecycle::response_failure(const std::string& reason) {
    owner_->logger_->warn("request {} response failed: {}", id_, reason);
}

void HttpServer::run_stats_reporter() {
    using Clock                       = std::chrono::steady_clock;
    qwengine::RuntimeStats previous     = service_->runtime_stats();
    Clock::time_point previous_time   = Clock::now();
    const auto interval               = std::chrono::milliseconds(options_.log_stats_interval_ms);
    for (;;) {
        {
            std::unique_lock lock(stats_mutex_);
            if (stats_cv_.wait_for(lock, interval, [this] { return stats_stopping_; })) break;
        }
        const qwengine::RuntimeStats current = service_->runtime_stats();
        const Clock::time_point now        = Clock::now();
        const double seconds = std::chrono::duration<double>(now - previous_time).count();
        const auto prefill   = current.computed_prefill_tokens - previous.computed_prefill_tokens;
        const auto decode    = current.committed_decode_tokens - previous.committed_decode_tokens;
        if ((prefill != 0 || decode != 0) && seconds > 0.0) {
            logger_->info(
                "stats prefill {:.1f} tok/s decode {:.1f} tok/s active {} waiting {} ple-lookups {}",
                prefill / seconds, decode / seconds, current.active_requests,
                current.waiting_requests, current.ple_lookups);
        }
        previous      = current;
        previous_time = now;
    }
}

void HttpServer::stop_stats_reporter() {
    if (!stats_thread_.joinable()) { return; }
    {
        std::lock_guard lock(stats_mutex_);
        stats_stopping_ = true;
    }
    stats_cv_.notify_one();
    stats_thread_.join();
}

void HttpServer::register_routes() {
    server_.set_error_handler([this](const httplib::Request& request, httplib::Response& response) {
        return handle_unrendered_http_error(options_.max_request_bytes, request, response);
    });
    if (options_.enable_cors) {
        server_.set_default_headers(
            {{"Access-Control-Allow-Origin", "*"},
             {"Access-Control-Expose-Headers", "x-request-id"},
             {"Access-Control-Allow-Headers", "Authorization, Content-Type"},
             {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"}});
        // CORS preflight carries no credentials; answer it without auth.
        server_.Options(R"(.*)",
                        [](const httplib::Request&, httplib::Response& res) { res.status = 204; });
    }

    server_.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        ensure_openai_request_id(req, res);
        if (options_.api_key.empty() || req.path == "/health" || req.method == "OPTIONS") {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        if (!matches_bearer_credential(req.get_header_value("Authorization"), options_.api_key)) {
            ApiError error;
            error.status  = 401;
            error.type    = "invalid_request_error";
            error.code    = "invalid_api_key";
            error.message = "missing or invalid API key";
            write_openai_error(res, error);
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    server_.set_exception_handler(
        [this](const httplib::Request& req, httplib::Response& res, std::exception_ptr ep) {
            ensure_openai_request_id(req, res);
            try {
                std::rethrow_exception(ep);
            } catch (const ApiException& e) {
                if (e.error().status >= 500) {
                    logger_->error("{} {}: {}", req.method, req.path, e.error().message);
                }
                write_openai_error(res, e.error());
            } catch (const std::exception& e) {
                logger_->error("{} {}: {}", req.method, req.path, e.what());
                write_internal_error(res, e.what());
            } catch (...) {
                logger_->error("{} {}: unknown error", req.method, req.path);
                write_internal_error(res, "unknown error");
            }
        });

    server_.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        const bool available = service_ != nullptr && service_->is_available();
        res.status           = available ? 200 : 503;
        res.set_content(nlohmann::json{{"status", available ? "ok" : "unavailable"}}.dump(),
                        "application/json");
    });
    server_.Get("/metrics", [this](const httplib::Request& req, httplib::Response& res) {
        handle_metrics(req, res);
    });
    server_.Get("/get_server_info", [this](const httplib::Request& req, httplib::Response& res) {
        handle_server_info(req, res);
    });
    server_.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models(req, res);
    });
    server_.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
        handle_model(req, res);
    });
    server_.Post("/v1/chat/completions",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_chat_completions(req, res);
                 });
    server_.Post("/v1/completions",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_completions(req, res);
                 });
}

void HttpServer::handle_models(const httplib::Request&, httplib::Response& res) const {
    res.set_content(make_models_list(options_.model_id, unix_time_now(),
                                     options_.engine.max_context,
                                     options_.enable_thinking.value_or(true)),
                    "application/json");
}

void HttpServer::handle_model(const httplib::Request& req, httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    if (id != options_.model_id) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "model_not_found";
        error.message = "model '" + id + "' not found";
        write_openai_error(res, error);
        return;
    }
    res.set_content(make_model_object(options_.model_id, unix_time_now(),
                                      options_.engine.max_context,
                                      options_.enable_thinking.value_or(true)),
                    "application/json");
}

void HttpServer::handle_metrics(const httplib::Request&, httplib::Response& res) const {
    if (service_ == nullptr || !service_->is_available()) {
        res.status = 503;
        res.set_content("# engine unavailable\n", "text/plain; version=0.0.4; charset=utf-8");
        return;
    }
    const qwengine::RuntimeStats stats = service_->runtime_stats();
    const qwengine::MemorySummary mem  = service_->memory_summary();
    const std::uint64_t total_prompt   = stats.computed_prefill_tokens + stats.reused_prompt_tokens;
    const double cache_hit_ratio =
        total_prompt > 0
            ? static_cast<double>(stats.reused_prompt_tokens) / static_cast<double>(total_prompt)
            : 0.0;
    const double kv_usage_ratio =
        mem.kv_pages_total > 0
            ? static_cast<double>(mem.kv_pages_active) / static_cast<double>(mem.kv_pages_total)
            : 0.0;
    const double ttft_sum =
        static_cast<double>(ttft_us_sum_.load(std::memory_order_relaxed)) * 1.0e-6;
    const std::uint64_t ttft_cnt = ttft_count_.load(std::memory_order_relaxed);
    const double tpot_sum =
        static_cast<double>(tpot_us_sum_.load(std::memory_order_relaxed)) * 1.0e-6;
    const std::uint64_t tpot_cnt = tpot_intervals_.load(std::memory_order_relaxed);

    std::ostringstream os;
    os << std::fixed << std::setprecision(6);
    os << "# HELP qwengine_requests_active Number of currently running inference requests.\n"
       << "# TYPE qwengine_requests_active gauge\n"
       << "qwengine_requests_active " << stats.active_requests << "\n"
       << "# HELP qwengine_requests_waiting Number of queued inference requests.\n"
       << "# TYPE qwengine_requests_waiting gauge\n"
       << "qwengine_requests_waiting " << stats.waiting_requests << "\n"
       << "# HELP qwengine_requests_total Cumulative admitted inference requests.\n"
       << "# TYPE qwengine_requests_total counter\n"
       << "qwengine_requests_total " << stats.requests << "\n"
       << "# HELP qwengine_prompt_tokens_computed_total Cumulative prefilled prompt tokens.\n"
       << "# TYPE qwengine_prompt_tokens_computed_total counter\n"
       << "qwengine_prompt_tokens_computed_total " << stats.computed_prefill_tokens << "\n"
       << "# HELP qwengine_prompt_tokens_reused_total Cumulative prefix-cached prompt tokens.\n"
       << "# TYPE qwengine_prompt_tokens_reused_total counter\n"
       << "qwengine_prompt_tokens_reused_total " << stats.reused_prompt_tokens << "\n"
       << "# HELP qwengine_generation_tokens_total Cumulative generated tokens.\n"
       << "# TYPE qwengine_generation_tokens_total counter\n"
       << "qwengine_generation_tokens_total " << stats.committed_decode_tokens << "\n"
       << "# HELP qwengine_decode_steps_total Cumulative decode/verify steps.\n"
       << "# TYPE qwengine_decode_steps_total counter\n"
       << "qwengine_decode_steps_total " << stats.decode_steps << "\n"
       << "# HELP qwengine_batched_decode_steps_total Cumulative multi-slot batched decode steps.\n"
       << "# TYPE qwengine_batched_decode_steps_total counter\n"
       << "qwengine_batched_decode_steps_total " << stats.batched_decode_steps << "\n"
       << "# HELP qwengine_prefill_seconds_total Cumulative prefill wall seconds.\n"
       << "# TYPE qwengine_prefill_seconds_total counter\n"
       << "qwengine_prefill_seconds_total " << stats.prefill_seconds << "\n"
       << "# HELP qwengine_decode_seconds_total Cumulative decode wall seconds.\n"
       << "# TYPE qwengine_decode_seconds_total counter\n"
       << "qwengine_decode_seconds_total " << stats.decode_seconds << "\n"
       << "# HELP qwengine_prefix_cache_hits_total Cumulative prefix cache hit events.\n"
       << "# TYPE qwengine_prefix_cache_hits_total counter\n"
       << "qwengine_prefix_cache_hits_total " << stats.prefix_cache_hits << "\n"
       << "# HELP qwengine_prefix_cache_hit_ratio Fraction of prompt tokens served from prefix cache.\n"
       << "# TYPE qwengine_prefix_cache_hit_ratio gauge\n"
       << "qwengine_prefix_cache_hit_ratio " << cache_hit_ratio << "\n"
       << "# HELP qwengine_kv_pages_total Total paged KV cache pages.\n"
       << "# TYPE qwengine_kv_pages_total gauge\n"
       << "qwengine_kv_pages_total " << mem.kv_pages_total << "\n"
       << "# HELP qwengine_kv_pages_active Active paged KV cache pages.\n"
       << "# TYPE qwengine_kv_pages_active gauge\n"
       << "qwengine_kv_pages_active " << mem.kv_pages_active << "\n"
       << "# HELP qwengine_kv_cache_usage_ratio Fraction of KV cache pages currently active.\n"
       << "# TYPE qwengine_kv_cache_usage_ratio gauge\n"
       << "qwengine_kv_cache_usage_ratio " << kv_usage_ratio << "\n"
       << "# HELP qwengine_checkpoint_slots_total Total recurrent prefix checkpoint slots.\n"
       << "# TYPE qwengine_checkpoint_slots_total gauge\n"
       << "qwengine_checkpoint_slots_total " << mem.snapshot_slots << "\n"
       << "# HELP qwengine_checkpoint_slots_occupied Occupied recurrent prefix checkpoint slots.\n"
       << "# TYPE qwengine_checkpoint_slots_occupied gauge\n"
       << "qwengine_checkpoint_slots_occupied " << mem.snapshot_occupied << "\n"
       << "# HELP qwengine_ttft_seconds_sum Cumulative time-to-first-token seconds.\n"
       << "# TYPE qwengine_ttft_seconds_sum counter\n"
       << "qwengine_ttft_seconds_sum " << ttft_sum << "\n"
       << "# HELP qwengine_ttft_seconds_count Number of completed requests with TTFT.\n"
       << "# TYPE qwengine_ttft_seconds_count counter\n"
       << "qwengine_ttft_seconds_count " << ttft_cnt << "\n"
       << "# HELP qwengine_tpot_seconds_sum Cumulative inter-token decode wall seconds.\n"
       << "# TYPE qwengine_tpot_seconds_sum counter\n"
       << "qwengine_tpot_seconds_sum " << tpot_sum << "\n"
       << "# HELP qwengine_tpot_intervals_total Cumulative inter-token intervals measured.\n"
       << "# TYPE qwengine_tpot_intervals_total counter\n"
       << "qwengine_tpot_intervals_total " << tpot_cnt << "\n"
       << "# HELP qwengine_speculative_mtp_rounds_total Cumulative MTP/DFlash speculative rounds.\n"
       << "# TYPE qwengine_speculative_mtp_rounds_total counter\n"
       << "qwengine_speculative_mtp_rounds_total " << stats.mtp_rounds << "\n"
       << "# HELP qwengine_speculative_mtp_accepted_tokens_total Cumulative accepted MTP/DFlash tokens.\n"
       << "# TYPE qwengine_speculative_mtp_accepted_tokens_total counter\n"
       << "qwengine_speculative_mtp_accepted_tokens_total " << stats.mtp_accepted_tokens << "\n"
       << "# HELP qwengine_ple_lookups_total Cumulative PLE n-gram table lookups.\n"
       << "# TYPE qwengine_ple_lookups_total counter\n"
       << "qwengine_ple_lookups_total " << stats.ple_lookups << "\n";
    res.set_content(os.str(), "text/plain; version=0.0.4; charset=utf-8");
}

void HttpServer::handle_server_info(const httplib::Request&, httplib::Response& res) const {
    if (service_ == nullptr || !service_->is_available()) {
        res.status = 503;
        res.set_content(nlohmann::json{{"status", "unavailable"}}.dump(), "application/json");
        return;
    }
    const auto& eo    = service_->engine_options();
    const auto load   = service_->load_summary();
    const auto mem    = service_->memory_summary();
    const auto stats  = service_->runtime_stats();
    nlohmann::json payload{
        {"model_id", options_.model_id},
        {"model_name", load.model_name},
        {"architecture", load.architecture},
        {"model_path", eo.model_dir.string()},
        {"tp_size", eo.tp_size},
        {"max_parallel", eo.max_parallel},
        {"max_context", eo.max_context},
        {"prefill_chunk", eo.prefill_chunk},
        {"kv_cache", std::string(qwengine::kv_cache_storage_name(eo.kv_cache))},
        {"dense_quant", eo.dense_bf16 ? "bf16" : "fp8"},
        {"moe_quant", "nvfp4"},
        {"speculative_backend",
         std::string(qwengine::speculative_backend_name(eo.speculative.backend))},
        {"cuda_graph", eo.use_cuda_graph},
        {"vision_enabled", eo.vision.enabled},
        {"load_seconds", load.load_seconds},
        {"page_pool",
         {{"pages_total", mem.kv_pages_total},
          {"pages_active", mem.kv_pages_active},
          {"page_tokens", 64},
          {"checkpoint_slots", mem.snapshot_slots},
          {"checkpoints_occupied", mem.snapshot_occupied}}},
        {"runtime_stats",
         {{"active_requests", stats.active_requests},
          {"waiting_requests", stats.waiting_requests},
          {"requests_total", stats.requests},
          {"computed_prefill_tokens", stats.computed_prefill_tokens},
          {"reused_prompt_tokens", stats.reused_prompt_tokens},
          {"committed_decode_tokens", stats.committed_decode_tokens},
          {"prefix_cache_hits", stats.prefix_cache_hits}}},
    };
    res.set_content(payload.dump(), "application/json");
}

void HttpServer::handle_completions(const httplib::Request& req, httplib::Response& res) {
    struct ParsedCompletion {
        std::string model;
        RawCompletionRequest raw;
        bool stream        = false;
        bool include_usage = false;
    };

    const auto finish_reason_str = [](qwengine::FinishReason reason) -> const char* {
        switch (reason) {
        case qwengine::FinishReason::OutputLimit:
        case qwengine::FinishReason::ContextCapacity:
            return "length";
        case qwengine::FinishReason::None:
        case qwengine::FinishReason::StopToken:
        case qwengine::FinishReason::StopString:
        case qwengine::FinishReason::Cancelled:
            return "stop";
        }
        return "stop";
    };

    const auto usage_json = [](const GenerationOutcome& outcome) -> nlohmann::json {
        const int cached = std::clamp(static_cast<int>(outcome.metrics.reused_prompt_tokens), 0,
                                      outcome.prompt_tokens);
        return nlohmann::json{
            {"prompt_tokens", outcome.prompt_tokens},
            {"prompt_tokens_details", nlohmann::json{{"cached_tokens", cached}}},
            {"completion_tokens", outcome.completion_tokens},
            {"total_tokens", outcome.prompt_tokens + outcome.completion_tokens},
        };
    };

    ParsedCompletion parsed;
    try {
        const RequestJson body = parse_json_body(req);
        if (!body.is_object()) { bad_request("request body must be a JSON object"); }
        if (!body.contains("model") || !body.at("model").is_string()) {
            bad_request("model must be a string", "model");
        }
        parsed.model = body.at("model").get<std::string>();
        validate_openai_model(parsed.model, options_.model_id);

        if (!body.contains("prompt") || body.at("prompt").is_null()) {
            bad_request("prompt is required", "prompt");
        }
        const RequestJson& prompt = body.at("prompt");
        if (prompt.is_string()) {
            parsed.raw.prompt_text = prompt.get<std::string>();
            if (parsed.raw.prompt_text.empty()) {
                bad_request("prompt must not be empty", "prompt");
            }
        } else if (prompt.is_array()) {
            if (prompt.empty()) { bad_request("prompt array must not be empty", "prompt"); }
            if (prompt[0].is_string()) {
                if (prompt.size() > 1) {
                    bad_request("only a single prompt is supported", "prompt");
                }
                parsed.raw.prompt_text = prompt[0].get<std::string>();
                if (parsed.raw.prompt_text.empty()) {
                    bad_request("prompt must not be empty", "prompt");
                }
            } else if (prompt[0].is_number_integer()) {
                parsed.raw.prompt_tokens.reserve(prompt.size());
                for (const auto& elem : prompt) {
                    if (!elem.is_number_integer() || elem.is_boolean()) {
                        bad_request("token prompt elements must be integers", "prompt");
                    }
                    const std::int64_t val = elem.get<std::int64_t>();
                    if (val < 0 || val > std::numeric_limits<std::int32_t>::max()) {
                        bad_request("token id out of range", "prompt");
                    }
                    parsed.raw.prompt_tokens.push_back(static_cast<qwengine::TokenId>(val));
                }
            } else {
                bad_request("prompt must be a string or an array of token integers", "prompt");
            }
        } else {
            bad_request("prompt must be a string or an array of token integers", "prompt");
        }

        if (const auto n_opt = optional_int(body, "n"); n_opt && *n_opt != 1) {
            bad_request("only n=1 is supported", "n");
        }
        const auto max_tok = optional_int(body, "max_tokens");
        if (max_tok && *max_tok < 0) { bad_request("max_tokens must be >= 0", "max_tokens"); }
        parsed.raw.max_tokens = max_tok.value_or(options_.default_max_tokens);
        parsed.raw.echo       = optional_bool(body, "echo", false);
        if (parsed.raw.echo && parsed.raw.prompt_text.empty()) {
            bad_request("echo=true is only supported for string prompts", "echo");
        }
        parsed.stream = optional_bool(body, "stream", false);
        if (body.contains("stream_options") && !body.at("stream_options").is_null()) {
            const auto& so = body.at("stream_options");
            if (!so.is_object()) { bad_request("stream_options must be an object", "stream_options"); }
            parsed.include_usage = optional_bool(so, "include_usage", false);
        }

        parsed.raw.sampling.temperature       = optional_number(body, "temperature");
        parsed.raw.sampling.top_p             = optional_number(body, "top_p");
        parsed.raw.sampling.min_p             = optional_number(body, "min_p");
        parsed.raw.sampling.top_k             = optional_int(body, "top_k");
        parsed.raw.sampling.presence_penalty  = optional_number(body, "presence_penalty");
        parsed.raw.sampling.frequency_penalty = optional_number(body, "frequency_penalty");
        if (body.contains("seed") && !body.at("seed").is_null()) {
            const auto& sv = body.at("seed");
            if (!sv.is_number_integer() || sv.is_boolean()) {
                bad_request("seed must be an integer", "seed");
            }
            parsed.raw.sampling.seed = sv.is_number_unsigned()
                                           ? sv.get<std::uint64_t>()
                                           : static_cast<std::uint64_t>(sv.get<std::int64_t>());
        }
        if (body.contains("stop") && !body.at("stop").is_null()) {
            const auto& st = body.at("stop");
            if (st.is_string()) {
                const std::string s = st.get<std::string>();
                if (s.empty()) { bad_request("stop string must not be empty", "stop"); }
                parsed.raw.stop_strings.push_back(s);
            } else if (st.is_array()) {
                if (st.size() > 4) { bad_request("at most 4 stop strings are supported", "stop"); }
                for (const auto& elem : st) {
                    if (!elem.is_string()) {
                        bad_request("stop array elements must be strings", "stop");
                    }
                    const std::string s = elem.get<std::string>();
                    if (s.empty()) { bad_request("stop string must not be empty", "stop"); }
                    parsed.raw.stop_strings.push_back(s);
                }
            } else {
                bad_request("stop must be a string or array of strings", "stop");
            }
        }
    } catch (const ApiException& exception) {
        write_openai_error(res, exception.error());
        return;
    }

    const std::uint64_t req_id = ++request_seq_;
    PreparedRequest prepared;
    try {
        prepared = service_->prepare_raw_completion(
            parsed.raw,
            parsed.stream ? GenerationConsumerMode::Streaming : GenerationConsumerMode::Aggregate,
            qwengine::GenerationObservationOptions{.phase_timings = true},
            [&req] { return client_disconnected(req); });
    } catch (const ApiException& exception) {
        logger_->info("request {} rejected: {} ({})", req_id, exception.error().message,
                      exception.error().status);
        write_openai_error(res, exception.error());
        return;
    } catch (const std::exception& exception) {
        logger_->error("request {} rejected: {}", req_id, exception.what());
        write_internal_error(res, exception.what());
        return;
    }

    const std::string cmpl_id   = new_openai_completion_id();
    const std::int64_t created  = unix_time_now();
    const std::string summary =
        "completions stream=" + std::string(parsed.stream ? "true" : "false") +
        " prompt_tokens=" + std::to_string(prepared.prompt_tokens) +
        " max_tokens=" + std::to_string(parsed.raw.max_tokens);
    auto lifecycle = std::make_shared<RequestLifecycle>(*this, req_id, summary);

    if (!parsed.stream) {
        GenerationOutcome outcome;
        try {
            outcome = service_->run(prepared, nullptr, [&req] { return client_disconnected(req); });
        } catch (const ApiException& exception) {
            lifecycle->failure(exception.error().message);
            write_openai_error(res, exception.error());
            return;
        } catch (const std::exception& exception) {
            lifecycle->failure(exception.what());
            write_internal_error(res, exception.what());
            return;
        }
        lifecycle->done(outcome);
        const std::string text =
            parsed.raw.echo ? (parsed.raw.prompt_text + outcome.text) : outcome.text;
        nlohmann::json payload{
            {"id", cmpl_id},
            {"object", "text_completion"},
            {"created", created},
            {"model", parsed.model},
            {"choices",
             nlohmann::json::array({nlohmann::json{
                 {"text", text},
                 {"index", 0},
                 {"logprobs", nullptr},
                 {"finish_reason", finish_reason_str(outcome.finish_reason)},
             }})},
            {"usage", usage_json(outcome)},
        };
        set_owned_json_content(res, payload.dump(), prepared.lifetime);
        return;
    }

    auto stream       = std::make_shared<HttpGenerationStream>(std::move(prepared));
    const bool echo   = parsed.raw.echo;
    const bool inc_u  = parsed.include_usage;
    std::string ptext = std::move(parsed.raw.prompt_text);
    std::string model = std::move(parsed.model);

    prepare_sse_response(res);
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, stream, lifecycle, cmpl_id, created, model, echo, inc_u, ptext, finish_reason_str,
         usage_json](std::size_t, httplib::DataSink& sink) -> bool {
            if (stream->started.exchange(true, std::memory_order_acq_rel)) {
                sink.done();
                return true;
            }
            SseTransport transport(sink, stream->cancelled);
            const auto make_chunk = [&](const std::string& text, nlohmann::json fr) {
                nlohmann::json payload{
                    {"id", cmpl_id},
                    {"object", "text_completion"},
                    {"created", created},
                    {"model", model},
                    {"choices",
                     nlohmann::json::array({nlohmann::json{
                         {"text", text},
                         {"index", 0},
                         {"logprobs", nullptr},
                         {"finish_reason", std::move(fr)},
                     }})},
                };
                if (inc_u) { payload["usage"] = nullptr; }
                return "data: " + payload.dump() + "\n\n";
            };
            const auto send_err = [&](const ApiError& err) {
                try {
                    render_and_write(transport,
                                     [&] { return "data: " + make_error_body(err) + "\n\n"; });
                    sink.done();
                    return true;
                } catch (...) { return false; }
            };

            std::string streamed;
            GenerationOutcome outcome;
            try {
                if (echo && !ptext.empty()) {
                    render_and_write(transport, [&] { return make_chunk(ptext, nullptr); });
                }
                StreamSink output;
                output.on_content = [&](const std::string& delta) {
                    streamed += delta;
                    render_and_write(transport, [&] { return make_chunk(delta, nullptr); });
                };
                output.is_cancelled = [&] { return transport.poll(); };
                outcome             = service_->run(stream->prepared, &output);
            } catch (const ClientDisconnected&) {
                lifecycle->failure("client disconnected");
                return false;
            } catch (const ApiException& exception) {
                lifecycle->failure(exception.error().message);
                return send_err(exception.error());
            } catch (const std::exception& exception) {
                lifecycle->failure(exception.what());
                ApiError err;
                err.status  = 500;
                err.type    = "internal_error";
                err.message = exception.what();
                return send_err(err);
            }

            lifecycle->done(outcome);
            try {
                const std::string tail =
                    outcome.text.size() > streamed.size() ? outcome.text.substr(streamed.size())
                                                          : std::string();
                render_and_write(transport, [&] {
                    return make_chunk(tail, finish_reason_str(outcome.finish_reason));
                });
                if (inc_u) {
                    nlohmann::json upayload{
                        {"id", cmpl_id},
                        {"object", "text_completion"},
                        {"created", created},
                        {"model", model},
                        {"choices", nlohmann::json::array()},
                        {"usage", usage_json(outcome)},
                    };
                    render_and_write(transport,
                                     [&] { return "data: " + upayload.dump() + "\n\n"; });
                }
                render_and_write(transport, [] { return std::string("data: [DONE]\n\n"); });
                sink.done();
                return true;
            } catch (const ClientDisconnected&) {
                lifecycle->response_failure("client disconnected");
                return false;
            }
        },
        [stream, lifecycle](bool successful) {
            stream->cancelled.store(true, std::memory_order_release);
            if (!successful || !stream->started.load(std::memory_order_acquire)) {
                lifecycle->failure("client disconnected");
            }
        });
}
bool HttpServer::bind() { return server_.bind_to_port(options_.host, options_.port); }

void HttpServer::attach(GenerationService& service) {
    if (service_ != nullptr) {
        throw std::logic_error("HTTP generation service is already attached");
    }
    service_ = &service;
}

bool HttpServer::listen() {
    if (service_ == nullptr) { throw std::logic_error("HTTP generation service is not attached"); }
    logger_->info("serving {} on http://{}:{}/v1", options_.model_id, options_.host,
                  options_.port);
    if (options_.log_stats_interval_ms != 0) {
        stats_stopping_ = false;
        stats_thread_   = std::thread([this] { run_stats_reporter(); });
    }
    try {
        const bool result = server_.listen_after_bind();
        stop_stats_reporter();
        return result;
    } catch (...) {
        stop_stats_reporter();
        throw;
    }
}

void HttpServer::stop() { server_.stop(); }

} // namespace qwengine::serve
