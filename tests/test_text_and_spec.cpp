// Host unit tests for Qwen4 frontend (chat template, tokenizer, reasoning/tool-call output
// session), speculation controller widths, and CLI option parsing.
#include "engine/speculation.h"
#include "qwengine/types.h"
#include "serve/cli_common.h"
#include "serve/translate.h"
#include "text/chat_template.h"
#include "text/frontend.h"
#include "text/output_session.h"

#include <filesystem>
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

}  // namespace

int main() {
    std::cout << "[test_text_and_spec]\n";
    test_reasoning_effort_and_cli();
    test_speculation_controller();
    test_qwen4_frontend_if_present();
    std::cout << "PASS\n";
    return 0;
}
