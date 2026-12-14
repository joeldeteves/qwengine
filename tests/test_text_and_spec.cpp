// Host unit tests for Qwen4 frontend (chat template, tokenizer, reasoning/tool-call output
// session), speculation controller widths, and CLI option parsing.
#include "engine/speculation.h"
#include "qwengine/types.h"
#include "serve/cli_common.h"
#include "serve/openai_common.h"
#include "serve/translate.h"
#include "text/chat_template.h"
#include "text/frontend.h"
#include "text/output_session.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwengine;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_reasoning_effort_and_cli() {
    require(parse_reasoning_effort("xhigh") == ReasoningEffort::XHigh, "parse xhigh");
    require(parse_reasoning_effort("high") == ReasoningEffort::High, "parse high");
    require(parse_reasoning_effort("medium") == ReasoningEffort::Medium, "parse medium");
    require(parse_reasoning_effort("low") == ReasoningEffort::Low, "parse low");
    require(parse_reasoning_effort("off") == ReasoningEffort::None, "parse off");
    require(parse_reasoning_effort("none") == ReasoningEffort::None, "parse none");
    require(reasoning_effort_name(ReasoningEffort::None) == "off", "name off");

    // Chat template rewrites medium -> low for both typed options and chat_template_kwargs.
    auto tpl = text::CompiledChatTemplate::resolve(
        "Reasoning effort is set to {{ reasoning_effort }}.");
    const std::vector<ChatMessage> msgs = {{ChatRole::User, "hi"}};
    {
        text::ChatRenderOptions opt;
        opt.reasoning_effort = ReasoningEffort::Medium;
        auto rendered        = tpl.render(msgs, opt);
        require(rendered.text == "Reasoning effort is set to low.",
                "typed medium effort should render as low");
    }
    {
        text::ChatRenderOptions opt;
        opt.chat_template_kwargs_json = R"({"reasoning_effort":"medium"})";
        auto rendered                 = tpl.render(msgs, opt);
        require(rendered.text == "Reasoning effort is set to low.",
                "kwargs medium effort should render as low");
    }
    {
        text::ChatRenderOptions opt;
        opt.reasoning_effort          = ReasoningEffort::Medium;
        opt.chat_template_kwargs_json = R"({"reasoning_effort":"low"})";
        auto rendered                 = tpl.render(msgs, opt);
        require(rendered.text == "Reasoning effort is set to low.",
                "typed medium + kwargs low should not conflict");
    }
    {
        serve::ServeOptions server;
        serve::GenerationRequest req;
        req.reasoning_effort = ReasoningEffort::Medium;
        auto sem             = serve::resolve_prompt_semantics(req, server);
        require(sem.reasoning_effort == ReasoningEffort::Low,
                "serve resolve_prompt_semantics should map medium -> low");
        require(sem.enable_thinking == true, "medium effort should enable thinking");
    }
    {
        serve::ServeOptions server;
        serve::GenerationRequest req;
        req.chat_template_kwargs_json = R"({"reasoning_effort":"medium"})";
        auto sem                      = serve::resolve_prompt_semantics(req, server);
        require(sem.reasoning_effort == ReasoningEffort::Low,
                "serve kwargs medium should map -> low");
    }

    // /v1/models and /v1/models/:id advertise native Qwen4 reasoning levels (no medium).
    {
        const auto expected_efforts =
            nlohmann::json::array({"off", "low", "high", "xhigh"});
        const auto list = nlohmann::json::parse(
            serve::make_models_list("qwen4-35b-a3b", 1700000000, 524288));
        require(list.at("object") == "list" && list.at("data").size() == 1,
                "models list shape");
        const auto& m = list.at("data").at(0);
        require(m.at("id") == "qwen4-35b-a3b" && m.at("owned_by") == "qwengine" &&
                    m.at("max_model_len") == 524288,
                "models list base fields");
        require(m.at("reasoning").at("default_enabled") == true &&
                    m.at("reasoning").at("default_effort") == "high" &&
                    m.at("reasoning").at("supported_efforts") == expected_efforts,
                "models list default reasoning metadata");

        const auto obj = nlohmann::json::parse(
            serve::make_model_object("qwen4-35b-a3b", 1700000000, 524288, false));
        require(obj.at("id") == "qwen4-35b-a3b" && obj.at("object") == "model" &&
                    obj.at("max_model_len") == 524288,
                "model object base fields");
        require(obj.at("reasoning").at("default_enabled") == false &&
                    obj.at("reasoning").at("default_effort") == "off" &&
                    obj.at("reasoning").at("supported_efforts") == expected_efforts,
                "model object --no-thinking reasoning metadata");
    }

    EngineOptions opts;
    const char* argv[] = {"--model-dir", "/tmp/fake", "--prefill-chunk", "512", "--ctx", "8192",
                          "--loop4hc-thinking-only", "--tp2-ar", "bf16",
                          "--loop4hc-dflash-tap", "pass0", "--dflash-hops", "2"};
    int i = 0;
    while (i < 13) {
        std::string_view arg = argv[i++];
        auto val = [&](const char*) { return argv[i++]; };
        require(serve::parse_engine_flag(arg, val, opts), "parse_engine_flag");
    }
    serve::validate_engine_options(opts);
    require(opts.model_dir == "/tmp/fake" && opts.prefill_chunk == 512 && opts.max_context == 8192 &&
                opts.loop4hc_thinking_only && opts.tp2_ar_bf16 && opts.loop4hc_dflash_tap_pass0 &&
                opts.dflash_hops == 2,
            "parsed EngineOptions");
    std::cout << "  reasoning_effort & cli_common ok\n";
}

void test_speculation_controller() {
    static_assert(engine::SpeculationController::kMaxWidth == 16);
    static_assert(engine::SpeculationController::kMaxLookupDrafts == 15);
    static_assert(engine::SpeculationController::kMaxDflashDrafts == 14);
    engine::SpeculationController ctrl(engine::SpeculationMode::Auto);
    ctrl.record_step(1, 0.0040, 0.0);
    ctrl.record_step(4, 0.0045, 0.0);
    auto d = ctrl.decide(3, 7, 0.2f);
    require(d.width() >= 1 && d.width() <= 16, "speculation width within 1..16");
    require(d.source == engine::SpecSource::Mtp, "expected MTP when lookup prob is low");

    // High-confidence 15-token prompt lookup should pick T > 8 (up to T=16).
    engine::SpeculationController ctrl_wide(engine::SpeculationMode::Auto, 7, 15);
    ctrl_wide.record_step(1, 0.0110, 0.0);
    ctrl_wide.record_step(8, 0.0135, 0.0);
    ctrl_wide.record_step(16, 0.0155, 0.0);
    auto d_wide = ctrl_wide.decide(7, 15, 0.96f, 8);
    require(d_wide.source == engine::SpecSource::Lookup && d_wide.k > 7 && d_wide.width() <= 16,
            "expected wide lookup (T=9..16) when lookup prob is high");

    // 2-hop DFlash2 (14 drafts) should evaluate both k=7 and k=14.
    engine::SpeculationController ctrl_df2(engine::SpeculationMode::Auto, 14, 15);
    ctrl_df2.record_step(8, 0.0135, 0.0);
    ctrl_df2.record_step(15, 0.0150, 0.0);
    auto d_df2 = ctrl_df2.decide(14, 0, 0.0f);
    require(d_df2.source == engine::SpecSource::Mtp && (d_df2.k == 7 || d_df2.k == 14),
            "expected 1-hop or 2-hop DFlash2 decision");
    std::cout << "  speculation_controller ok\n";
}

void test_qwen4_frontend_if_present() {
    const std::filesystem::path tok_dir = "/mnt/data/qwen4/nvfp4/tokenizer-compat";
    if (!std::filesystem::exists(tok_dir / "tokenizer.json")) {
        std::cout << "  qwen4 frontend skipped (model dir not present)\n";
        return;
    }
    auto fe = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 8192});

    // 1. Default (high) reasoning starts in reasoning.
    PromptInput in_high;
    in_high.messages.push_back({ChatRole::User, "Hello!"});
    auto p_high = fe.prepare(in_high);
    require(p_high.starts_in_reasoning, "default reasoning_effort=high should start in reasoning");
    require(p_high.rendered.find("Reasoning effort is set to high.") != std::string::npos,
            "default system prompt should state effort=high");

    // 2. reasoning_effort=off disables thinking.
    PromptInput in_off;
    in_off.messages.push_back({ChatRole::User, "Hello!"});
    in_off.options.reasoning_effort = ReasoningEffort::None;
    auto p_off = fe.prepare(in_off);
    require(!p_off.starts_in_reasoning, "effort=off should not start in reasoning");
    require(p_off.rendered.find("Reasoning effort is set to off.") != std::string::npos,
            "effort=off system prompt mismatch");

    // 3. OutputSession splits </think> and parses <tool_call> even though both are special=true.
    PromptInput in_tool;
    in_tool.messages.push_back({ChatRole::User, "What is the weather in NYC?"});
    in_tool.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})");
    auto p_tool = fe.prepare(in_tool);
    require(p_tool.starts_in_reasoning, "tool prompt starts in reasoning");

    auto sess_off =
        fe.make_output_session(p_off, StopPolicy{}, OutputOptions{}, ThinkingControlOptions{});
    require(!sess_off.in_reasoning(), "effort=off session must not start in_reasoning");

    auto sess = fe.make_output_session(p_tool, StopPolicy{}, OutputOptions{}, ThinkingControlOptions{});
    require(sess.in_reasoning(), "tool session must start in_reasoning");
    const std::string sim =
        "Let me check.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call><|im_end|>";
    auto ids = fe.tokenize_text(sim);
    std::string reasoning, content;
    bool saw_reasoning_true = false;
    bool saw_reasoning_false = false;
    for (TokenId id : ids) {
        auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 64, FinishReason::OutputLimit);
        for (const auto& delta : sess.commit_preview()) {
            (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
        }
        if (sess.in_reasoning()) saw_reasoning_true = true;
        else saw_reasoning_false = true;
        if (dec.finished()) break;
    }
    require(saw_reasoning_true && saw_reasoning_false && !sess.in_reasoning(),
            "in_reasoning should flip from true to false after </think>");
    auto calls = sess.take_tool_calls();
    require(reasoning == "Let me check.", "reasoning channel mismatch");
    require(calls.size() == 1 && calls[0].name == "get_weather", "tool call parse failed");
    require(calls[0].arguments_json.find("NYC") != std::string::npos, "tool call args mismatch");
    std::cout << "  qwen4 frontend + reasoning + tool-call parsing ok\n";
}

void test_output_session_in_reasoning() {
    // Minimal synthetic Frontend directory containing </think> and <|im_end|> so this runs
    // unconditionally without a model directory on disk.
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "qwengine_test_output_session_tok";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);
    auto write_file = [&](const char* name, std::string_view content) {
        std::ofstream out(tmp / name, std::ios::binary);
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
    };
    // Build minimal byte-level BPE vocab covering printable ASCII, space (U+0120), newline (U+010A),
    // plus <|im_end|>, <|endoftext|>, </think>, "think", and "answer".
    std::string vocab = "\"\\u0120\": 5, \"\\u010a\": 6";
    int next_id = 7;
    for (int ch = 33; ch <= 126; ++ch) {
        vocab += ", \"";
        if (ch == '"' || ch == '\\') vocab.push_back('\\');
        vocab.push_back(static_cast<char>(ch));
        vocab += "\": " + std::to_string(next_id++);
    }
    const auto mk_added = [](int id, const char* content, bool special) {
        return "{\"id\":" + std::to_string(id) + ",\"content\":\"" + content +
               "\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,"
               "\"special\":" + (special ? "true" : "false") + "}";
    };
    write_file("tokenizer.json",
               "{\"version\":\"1.0\",\"added_tokens\":[" +
                   mk_added(0, "<|im_end|>", true) + "," + mk_added(1, "</think>", true) + "," +
                   mk_added(2, "think", false) + "," + mk_added(3, "answer", false) + "," +
                   mk_added(4, "<|endoftext|>", true) + "],\"model\":{\"type\":\"BPE\",\"vocab\":{" +
                   vocab + "},\"merges\":[]}}");
    write_file("tokenizer_config.json",
               R"({"add_bos_token": false, "add_prefix_space": false, "pad_token": "<|endoftext|>", "eos_token": "<|im_end|>", "added_tokens_decoder": {}})");
    write_file("generation_config.json", R"({"eos_token_id": [0]})");
    write_file("chat_template.jinja", "{{ messages[0].content }}<think>\n");

    auto fe = text::Frontend::load(tmp);
    fs::remove_all(tmp, ec);

    text::PreparedText p_think;
    p_think.starts_in_reasoning = true;
    text::PreparedText p_no_think;
    p_no_think.starts_in_reasoning = false;

    const std::vector<TokenId> seq = {2, 1, 3, 0};  // think </think> answer <|im_end|>

    // 1. Default split_reasoning=true, NO thinking budget: must start in_reasoning and flip on </think>.
    {
        auto sess = fe.make_output_session(p_think, StopPolicy{}, OutputOptions{},
                                           ThinkingControlOptions{});
        require(sess.in_reasoning(), "unlimited split_reasoning session must start in_reasoning");
        (void)sess.preview_model(std::span<const TokenId>(&seq[0], 1), 16, FinishReason::OutputLimit);
        (void)sess.commit_preview();
        require(sess.in_reasoning(),
                "unlimited split_reasoning session must stay in_reasoning before </think>");
        (void)sess.preview_model(std::span<const TokenId>(&seq[1], 1), 16, FinishReason::OutputLimit);
        (void)sess.commit_preview();
        require(!sess.in_reasoning(),
                "unlimited split_reasoning session must exit in_reasoning after </think>");
    }

    // 2. output.raw=true, NO thinking budget: must still track </think> without throwing budget errors.
    {
        auto sess = fe.make_output_session(p_think, StopPolicy{}, OutputOptions{.raw = true},
                                           ThinkingControlOptions{});
        require(sess.in_reasoning(), "raw unlimited session must start in_reasoning");
        (void)sess.preview_model(std::span<const TokenId>(&seq[0], 1), 16, FinishReason::OutputLimit);
        (void)sess.commit_preview();
        require(sess.in_reasoning(),
                "raw unlimited session must stay in_reasoning before </think>");
        (void)sess.preview_model(std::span<const TokenId>(&seq[1], 1), 16, FinishReason::OutputLimit);
        (void)sess.commit_preview();
        require(!sess.in_reasoning(),
                "raw unlimited session must exit in_reasoning after </think>");
    }

    // 3. Explicit thinking budget: tracks reasoning and flips on </think>.
    {
        ThinkingControlOptions tc;
        tc.budget = 4;
        auto sess = fe.make_output_session(p_think, StopPolicy{}, OutputOptions{}, tc);
        require(sess.in_reasoning(), "budgeted session must start in_reasoning");
        (void)sess.preview_model(std::span<const TokenId>(&seq[0], 1), 16, FinishReason::OutputLimit);
        (void)sess.commit_preview();
        require(sess.in_reasoning(), "budgeted session must stay in_reasoning before </think>");
        (void)sess.preview_model(std::span<const TokenId>(&seq[1], 1), 16, FinishReason::OutputLimit);
        (void)sess.commit_preview();
        require(!sess.in_reasoning(), "budgeted session must exit in_reasoning after </think>");
    }

    // 4. starts_in_reasoning=false: never in_reasoning.
    {
        auto sess = fe.make_output_session(p_no_think, StopPolicy{}, OutputOptions{},
                                           ThinkingControlOptions{});
        require(!sess.in_reasoning(), "non-reasoning session must not start in_reasoning");
    }
    std::cout << "  output_session in_reasoning (unlimited, raw, budgeted, off) ok\n";
}

void test_system_prefix_boundary_and_completion_id() {
    // 1. CompiledChatTemplate::render() tracks consecutive leading closed System/Developer blocks.
    const char* kChatmlTpl =
        "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}"
        "<|im_start|>assistant\n";
    auto tpl = text::CompiledChatTemplate::resolve(kChatmlTpl);
    {
        const std::vector<ChatMessage> msgs = {
            ChatMessage{.role = ChatRole::System,
                        .content = "You are helpful.\n<tools>\n{\"name\":\"bash\"}\n</tools>"},
            ChatMessage{.role = ChatRole::User, .content = "Run ls"},
        };
        auto rendered = tpl.render(msgs, text::ChatRenderOptions{});
        const std::size_t expected_end =
            rendered.text.find("<|im_start|>user\n");
        require(expected_end != std::string::npos, "expected user block in rendered prompt");
        require(rendered.system_prefix_end_byte > 0 &&
                    rendered.system_prefix_end_byte <= expected_end,
                "system_prefix_end_byte should mark end of leading system+tools block");
        require(rendered.text.substr(0, rendered.system_prefix_end_byte)
                    .find("<tools>") != std::string::npos,
                "system prefix slice must include <tools> block");
        require(rendered.text.substr(0, rendered.system_prefix_end_byte)
                    .find("Run ls") == std::string::npos,
                "system prefix slice must exclude user turn");
    }
    {
        // Leading User message -> system_prefix_end_byte must be 0.
        const std::vector<ChatMessage> msgs = {
            ChatMessage{.role = ChatRole::User, .content = "Hello"},
        };
        auto rendered = tpl.render(msgs, text::ChatRenderOptions{});
        require(rendered.system_prefix_end_byte == 0,
                "prompt without leading system message must have system_prefix_end_byte == 0");
    }

    // 2. Frontend::prepare() maps system_prefix_end_byte to exact token frontier shared across turns.
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "qwengine_test_sys_prefix_tok";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);
    auto write_file = [&](const char* name, std::string_view content) {
        std::ofstream out(tmp / name, std::ios::binary);
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
    };
    std::string vocab = "\"\\u0120\": 5, \"\\u010a\": 6";
    int next_id = 7;
    for (int ch = 33; ch <= 126; ++ch) {
        vocab += ", \"";
        if (ch == '"' || ch == '\\') vocab.push_back('\\');
        vocab.push_back(static_cast<char>(ch));
        vocab += "\": " + std::to_string(next_id++);
    }
    const auto mk_added = [](int id, const char* content, bool special) {
        return "{\"id\":" + std::to_string(id) + ",\"content\":\"" + content +
               "\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,"
               "\"special\":" + (special ? "true" : "false") + "}";
    };
    write_file("tokenizer.json",
               "{\"version\":\"1.0\",\"added_tokens\":[" +
                   mk_added(0, "<|im_end|>", true) + "," + mk_added(1, "<|im_start|>", true) + "," +
                   mk_added(2, "</think>", true) + "," + mk_added(4, "<|endoftext|>", true) +
                   "],\"model\":{\"type\":\"BPE\",\"vocab\":{" + vocab + "},\"merges\":[]}}");
    write_file("tokenizer_config.json",
               R"({"add_bos_token": false, "add_prefix_space": false, "pad_token": "<|endoftext|>", "eos_token": "<|im_end|>", "added_tokens_decoder": {}})");
    write_file("generation_config.json", R"({"eos_token_id": [0]})");
    write_file("chat_template.jinja", kChatmlTpl);

    auto fe = text::Frontend::load(tmp);
    fs::remove_all(tmp, ec);

    PromptInput req_a;
    req_a.messages.push_back(
        ChatMessage{.role = ChatRole::System, .content = "System instructions + <tools>schema</tools>"});
    req_a.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "First user question"});
    PromptInput req_b;
    req_b.messages.push_back(
        ChatMessage{.role = ChatRole::System, .content = "System instructions + <tools>schema</tools>"});
    req_b.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "Different user prompt"});

    auto pa = fe.prepare(req_a);
    auto pb = fe.prepare(req_b);
    require(pa.system_prefix_tokens > 0 && pa.system_prefix_tokens < pa.token_ids.size(),
            "system_prefix_tokens must be strictly within prompt token range");
    require(pa.system_prefix_tokens == pb.system_prefix_tokens,
            "identical system+tools prefix must yield identical system_prefix_tokens");
    for (std::uint32_t i = 0; i < pa.system_prefix_tokens; ++i) {
        require(pa.token_ids[i] == pb.token_ids[i],
                "token_ids up to system_prefix_tokens must match across divergent user turns");
    }

    // 3. OpenAI legacy /v1/completions ID helper.
    const std::string id1 = serve::new_openai_completion_id();
    const std::string id2 = serve::new_openai_completion_id();
    require(id1.rfind("cmpl-", 0) == 0 && id2.rfind("cmpl-", 0) == 0,
            "completion id must have cmpl- prefix");
    require(id1 != id2, "completion ids must be unique");
    std::cout << "  system_prefix boundary & completion id ok\n";
}

}  // namespace

int main() {
    std::cout << "[test_text_and_spec]\n";
    test_reasoning_effort_and_cli();
    test_speculation_controller();
    test_output_session_in_reasoning();
    test_system_prefix_boundary_and_completion_id();
    test_qwen4_frontend_if_present();
    std::cout << "PASS\n";
    return 0;
}
