// Layer-by-layer CUDA event micro-profiler for Qwen4-35B-A3B decode/verify steps.
// Breaks down exact GPU microseconds per stage (GR, GDN, QSA, MoE, lm_head, MTP) on RTX 5090.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "model/runtime.h"
#include "model/step_graph.h"

#include <cuda_runtime.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::model;
namespace k = qwengine::kernels;

struct Timer {
    cudaEvent_t a = nullptr, b = nullptr;
    Timer() {
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
    }
    ~Timer() {
        if (a) cudaEventDestroy(a);
        if (b) cudaEventDestroy(b);
    }
    template <class Fn>
    double measure_us(cudaStream_t s, Fn&& fn) {
        CUDA_CHECK(cudaEventRecord(a, s));
        fn();
        CUDA_CHECK(cudaEventRecord(b, s));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return double(ms) * 1000.0;
    }
};

void profile_step_breakdown(ModelRuntime& rt, int32_t T, int iters) {
    const int tp    = rt.tp_size();
    CUDA_CHECK(cudaSetDevice(rt.device(0)));
    cudaStream_t s  = rt.stream(0);
    Workspace& ws   = rt.ws(0);
    ModelState& st  = rt.state(0);
    Forward& fwd    = rt.forward(0);
    const auto& wts = rt.weights(0);

    // Prepare T dummy tokens at current position
    std::vector<int32_t> h_toks(T, 100);
    std::vector<int32_t> h_pos(T);
    for (int32_t i = 0; i < T; ++i) h_pos[i] = rt.position() + i;
    CUDA_CHECK(cudaMemcpy(ws.tokens, h_toks.data(), sizeof(int32_t) * T, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws.positions, h_pos.data(), sizeof(int32_t) * T, cudaMemcpyHostToDevice));
    rt.ple_store().gather_tokens(h_toks.data(), T, rt.ngram_history(), rt.ple_staging_host());

    StepIo io;
    io.T         = T;
    io.tokens    = ws.tokens;
    io.positions = ws.positions;
    io.pass      = T == 1 ? Pass::Decode : Pass::Verify;

    Timer timer;
    std::map<std::string, double> us;

    // Warmup 2 full passes on single GPU (TP2 was already warmed by CUDA-graph runs)
    if (tp == 1) {
        for (int w = 0; w < 2; ++w) {
            fwd.embed(io, s);
            for (int32_t l = 0; l < dims::kLayers; ++l) fwd.layer(l, io, s);
            fwd.final_mixer(wts.mixer(), ws.X, T, ws.mix, s);
            fwd.lm_head(ws.mix, T, ws.logits, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
        }
    }

    auto fp8 = [](const Fp8Weight& w) -> k::Fp8RowWeight { return {w.codes, w.scales, w.n, w.k}; };
    auto bf16 = [](const Bf16Weight& w) -> k::Bf16Weight { return {w.data, w.n, w.k}; };
    auto dense_fp8_t = [&](const __nv_bfloat16* x, int32_t rows, const Fp8Weight& w,
                           const k::LinearEpilogueParams& ep) {
        if (rt.options().dense_bf16) {
            k::linear_bf16(x, rows, {w.bf16, w.n, w.k}, ep, fwd.context().cublas, ws.linear_ws,
                           ws.linear_ws_bytes, s);
        } else {
            k::linear_fp8(x, rows, fp8(w), ep, ws.linear_ws, ws.linear_ws_bytes, s,
                          rt.options().fp8_path);
        }
    };
    auto dense_fp8 = [&](const __nv_bfloat16* x, const Fp8Weight& w, const k::LinearEpilogueParams& ep) {
        dense_fp8_t(x, T, w, ep);
    };
    auto dense_bf16 = [&](const __nv_bfloat16* x, const Bf16Weight& w, const k::LinearEpilogueParams& ep) {
        k::linear_bf16(x, T, bf16(w), ep, fwd.context().cublas, ws.linear_ws, ws.linear_ws_bytes, s);
    };

    for (int it = 0; it < iters; ++it) {
        us["01_embed"] += timer.measure_us(s, [&] { fwd.embed(io, s); });

        for (int32_t l = 0; l < dims::kLayers; ++l) {
            const LayerWeights& L = wts.layer(l);
            if (l == dims::kPleLayer) {
                us["02_ple_L1"] += timer.measure_us(s, [&] {
                    const PleWeights& pw = wts.ple();
                    k::ple_dequant(rt.ple_staging_device(), T, rt.ple_store().weight_scale(), ws.E, s);
                    dense_fp8(ws.E, pw.key, k::linear_store_bf16(ws.K));
                    dense_fp8(ws.E, pw.value, k::linear_store_bf16(ws.V));
                    const k::PleMixWeights mw{pw.norm_key.data, pw.norm_query.data, pw.norm_conv.data, pw.conv.data};
                    k::ple_mix(ws.X, ws.K, ws.V, mw, st.ple_conv_state(), ws.c_record, T,
                               io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s);
                });
            }

            // Attention GR read (split into gr_norm_down vs gr_up)
            us["03a_attn_gr_down_x40"] += timer.measure_us(s, [&] {
                if (rt.options().dense_bf16) {
                    k::gr_norm(ws.X, T, L.attn_gr.hc_norm.data, L.attn_gr.inject.data, ws.Xn, ws.inj, s);
                    dense_fp8(ws.Xn, L.attn_gr.down, k::linear_silu_quarter(ws.r));
                } else {
                    k::gr_norm_down(ws.X, T, L.attn_gr.hc_norm.data, L.attn_gr.inject.data,
                                    L.attn_gr.down.codes, L.attn_gr.down.scales, ws.Xn, ws.inj, ws.r, s);
                }
            });
            us["03b_attn_gr_up_x40"] += timer.measure_us(s, [&] {
                dense_fp8(ws.r, L.attn_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));
            });

            if (L.qsa) {
                const QsaWeights& qw = L.attn;
                const QsaLayerState& qst = st.qsa(dims::qsa_index(l));
                us["06_qsa_qkv_idx_x10"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.mix, qw.qkv, k::linear_store_bf16(ws.qkv));
                    dense_bf16(ws.mix, qw.idx_qk, k::linear_store_bf16(ws.idx));
                });
                us["07_qsa_rope_kv_idxprep_x10"] += timer.measure_us(s, [&] {
                    k::qsa_qk_norm_rope_kv_append(qst.kv, ws.qkv, qw.q_norm.data, qw.k_norm.data,
                                                  io.positions, T, ws.q, ws.k, s);
                    k::indexer_prepare(ws.idx, io.positions, T, qw.idx_q_norm.data, qw.idx_k_norm.data,
                                       qst.ring, qst.block_keys, ws.q_idx, s);
                });
                us["08_qsa_score_attn_x10"] += timer.measure_us(s, [&] {
                    k::indexer_score_topk(ws.q_idx, qst.block_keys, io.positions, T, st.max_blocks(),
                                          ws.score_ws, ws.score_ws_bytes, ws.selected, ws.counts, s);
                    k::qsa_attention(qst.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T,
                                     ws.attn_ws, ws.attn_ws_bytes, ws.attn, s);
                });
                us["09_qsa_oproj_x10"] += timer.measure_us(s, [&] {
                    if (tp == 2) {
                        dense_fp8(ws.attn, qw.o, k::linear_store_f32(rt.comm()->partial_f32(0, 0)));
                    } else {
                        dense_fp8(ws.attn, qw.o, k::linear_gr_write(ws.X, ws.inj));
                    }
                });
            } else {
                const GdnWeights& gw = L.gdn;
                const int32_t gi = dims::gdn_index(l);
                us["04a_gdn_qkvz_x30"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.mix, gw.qkvz, k::linear_store_bf16(ws.qkvz));
                });
                us["04b_gdn_ab_x30"] += timer.measure_us(s, [&] {
                    dense_bf16(ws.mix, gw.ab, k::linear_store_f32(ws.ab));
                });
                us["05_gdn_conv_rec_norm_x30"] += timer.measure_us(s, [&] {
                    if (T == 1) {
                        k::gdn_conv_decode(ws.qkvz, gw.conv.data, st.gdn_pool(), gi, st.gdn_control(), ws.conv_out, s);
                        k::gdn_gating(ws.ab, gw.A_log.data, gw.dt_bias.data, ws.g, ws.beta, T, s, tp);
                        k::gdn_recurrent_decode(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(), ws.core, s);
                    } else {
                        k::gdn_conv_record(ws.qkvz, gw.conv.data, st.gdn_pool(), gi, st.gdn_control(), st.gdn_records(), T, ws.conv_out, s);
                        k::gdn_gating(ws.ab, gw.A_log.data, gw.dt_bias.data, ws.g, ws.beta, T, s, tp);
                        k::gdn_recurrent_record(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(), st.gdn_records(), T, ws.core, s);
                    }
                    k::gdn_out_norm(ws.core, ws.qkvz + dims::kGdnConvChannels / tp, dims::kGdnQkvzRows / tp, gw.norm.data, ws.normed, T, s, tp);
                });
                us["05b_gdn_outproj_x30"] += timer.measure_us(s, [&] {
                    if (tp == 2) {
                        dense_fp8(ws.normed, gw.out, k::linear_store_f32(rt.comm()->partial_f32(0, 0)));
                    } else {
                        dense_fp8(ws.normed, gw.out, k::linear_gr_write(ws.X, ws.inj));
                    }
                });
            }

            // MLP GR read (split into gr_norm_down vs gr_up)
            us["10a_mlp_gr_down_x40"] += timer.measure_us(s, [&] {
                if (rt.options().dense_bf16) {
                    k::gr_norm(ws.X, T, L.mlp_gr.hc_norm.data, L.mlp_gr.inject.data, ws.Xn, ws.inj, s);
                    dense_fp8(ws.Xn, L.mlp_gr.down, k::linear_silu_quarter(ws.r));
                } else {
                    k::gr_norm_down(ws.X, T, L.mlp_gr.hc_norm.data, L.mlp_gr.inject.data,
                                    L.mlp_gr.down.codes, L.mlp_gr.down.scales, ws.Xn, ws.inj, ws.r, s);
                }
            });
            us["10b_mlp_gr_up_x40"] += timer.measure_us(s, [&] {
                dense_fp8(ws.r, L.mlp_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));
            });

            // MoE breakdown
            us["11a_router_gemv_x40"] += timer.measure_us(s, [&] {
                dense_bf16(ws.mix, L.moe.router, k::linear_store_f32(ws.router));
            });
            us["11b_moe_route_x40"] += timer.measure_us(s, [&] {
                k::moe_route_decode(ws.router, dims::kRouterRows, T, ws.moe_decode.idx, ws.moe_decode.wts, s);
            });
            us["12_moe_shared_x40"] += timer.measure_us(s, [&] {
                dense_fp8(ws.mix, L.moe.shared_gate_up, k::linear_swiglu(ws.shared_h));
                dense_fp8(ws.shared_h, L.moe.shared_down,
                          k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterRows));
            });
            us["13_moe_up_x40"] += timer.measure_us(s, [&] {
                k::moe_up_decode(ws.mix, T, ws.moe_decode.idx, L.experts, ws.moe_decode.act, false, s, tp);
            });
            us["14_moe_down_x40"] += timer.measure_us(s, [&] {
                if (tp == 2) {
                    k::moe_down_partial_decode_f32(ws.moe_decode.act, T, ws.moe_decode.idx,
                                                   ws.moe_decode.wts, L.experts, ws.y_shared,
                                                   rt.comm()->partial_f32(0, 1), false, s, tp);
                } else {
                    k::moe_down_combine_decode(ws.moe_decode.act, T, ws.moe_decode.idx, ws.moe_decode.wts,
                                               L.experts, ws.y_shared, ws.inj, ws.X, false, s);
                }
            });
        }

        us["15_final_mixer"] += timer.measure_us(s, [&] {
            fwd.final_mixer(wts.mixer(), ws.X, T, ws.mix, s);
        });
        us["16_lm_head"] += timer.measure_us(s, [&] {
            fwd.lm_head(ws.mix, T, tp == 2 && T > 1 ? ws.logits_shard : ws.logits, s);
        });
        if (wts.draft_head().codes) {
            us["17_draft_head_x3"] += timer.measure_us(s, [&] {
                fwd.draft_head(ws.mix, 1, ws.logits, s);
                fwd.draft_head(ws.mix, 1, ws.logits, s);
                fwd.draft_head(ws.mix, 1, ws.logits, s);
            });
        } else if (rt.options().mtp) {
            us["17_mtp_lm_head_x3"] += timer.measure_us(s, [&] {
                fwd.lm_head(ws.mix, T, ws.logits, s);
                fwd.lm_head(ws.mix, 1, ws.logits, s);
                fwd.lm_head(ws.mix, 1, ws.logits, s);
            });
        }
        if (rt.has_dflash()) {
            const auto& df  = rt.dflash_weights();
            const auto& cfg = df.config();
            constexpr int32_t B = k::kDflashBlockSize;
            constexpr int32_t S = k::kDflashDraftSlots;
            us["19_df_ctx_mat"] += timer.measure_us(s, [&] {
                fwd.dflash_context_materialize(T, nullptr, nullptr, rt.position(), s);
            });
            // Measure individual DFlash2 block stages
            int32_t h_anc = 100, h_fr = rt.position() + T;
            CUDA_CHECK(cudaMemcpy(ws.tokens, &h_anc, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ws.positions, &h_fr, 4, cudaMemcpyHostToDevice));
            us["20_df_embed"] += timer.measure_us(s, [&] {
                k::dflash_embed_block(wts.embedding().device, ws.tokens, cfg.mask_token_id,
                                      df.layer(0).input_layernorm, B, cfg.rms_norm_eps, ws.dflash_x,
                                      ws.dflash_n, ws.positions, nullptr, ws.dflash_frontier, s);
            });
            for (int32_t l = 0; l < k::kDflashLayers; ++l) {
                const auto& L = df.layer(l);
                us["21_df_conv_prep_x10"] += timer.measure_us(s, [&] {
                    dense_fp8_t(ws.dflash_n, B, L.attention_conv.kernel_projection,
                                k::linear_store_bf16(ws.dflash_conv_proj));
                    k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj,
                                           L.attention_conv.base_kernel, B, ws.dflash_conv_in, s);
                });
                us["22_df_qkv_rope_x5"] += timer.measure_us(s, [&] {
                    dense_fp8_t(ws.dflash_conv_in, B, L.qkv_proj,
                                k::linear_store_bf16(ws.dflash_qkv));
                    k::dflash_qk_norm_rope(ws.dflash_qkv, L.q_norm, L.k_norm, ws.dflash_frontier, B,
                                           cfg.rms_norm_eps, ws.dflash_q, ws.dflash_k, ws.dflash_v,
                                           s, rt.tp_size());
                });
                us["23_df_swa_attn_x5"] += timer.measure_us(s, [&] {
                    k::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v,
                                            st.dflash_k_ring(l), st.dflash_v_ring(l),
                                            ws.dflash_frontier, B, cfg.sliding_window,
                                            k::kDflashRingCapacity, cfg.is_causal,
                                            ws.dflash_attn_out, ws.dflash_attn_ws, s, nullptr, 0,
                                            rt.tp_size());
                });
                us["24_df_oproj_fin_x5"] += timer.measure_us(s, [&] {
                    dense_fp8_t(ws.dflash_attn_out, B, L.o_proj,
                                k::linear_store_bf16(ws.dflash_sub_out));
                    k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                                      L.attention_conv.base_kernel, ws.dflash_x,
                                                      L.post_attention_layernorm, B, 0,
                                                      cfg.rms_norm_eps, ws.dflash_n, s);
                });
                us["21_df_conv_prep_x10"] += timer.measure_us(s, [&] {
                    dense_fp8_t(ws.dflash_n, B, L.mlp_conv.kernel_projection,
                                k::linear_store_bf16(ws.dflash_conv_proj));
                    k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.mlp_conv.base_kernel,
                                           B, ws.dflash_conv_in, s);
                });
                us["25_df_mlp_x5"] += timer.measure_us(s, [&] {
                    dense_fp8_t(ws.dflash_conv_in, B, L.gate_up_proj,
                                k::linear_swiglu(ws.dflash_mlp_h));
                    dense_fp8_t(ws.dflash_mlp_h, B, L.down_proj,
                                k::linear_store_bf16(ws.dflash_sub_out));
                    const bool last = (l + 1 == k::kDflashLayers);
                    k::dflash_conv_finish_add_rmsnorm(
                        ws.dflash_sub_out, ws.dflash_conv_proj, L.mlp_conv.base_kernel, ws.dflash_x,
                        last ? df.norm() : df.layer(l + 1).input_layernorm, B, last ? 1 : 0,
                        cfg.rms_norm_eps, ws.dflash_n, s);
                });
            }
            const bool use_short = rt.options().dflash_use_draft_head && wts.draft_head().codes;
            const int32_t vocab  = use_short ? wts.draft_head().n : wts.lm_head().n;
            float* df_logits     = (rt.tp_size() == 2) ? ws.logits_shard : ws.logits;
            us["26_df_head_x7"] += timer.measure_us(s, [&] {
                if (use_short) fwd.draft_head(ws.dflash_n, S, df_logits, s);
                else fwd.lm_head(ws.dflash_n, S, df_logits, s);
            });
            us["27_df_topk16_sel"] += timer.measure_us(s, [&] {
                k::dflash_topk16(df_logits, S, vocab, use_short ? wts.draft_vocab() : nullptr,
                                 ws.dflash_topk_ws, ws.dflash_topk_vals, ws.dflash_topk_ids, s);
                k::linear_bf16(ws.dflash_n, S, bf16(df.selector().hidden_projection),
                               k::linear_store_f32(ws.dflash_g), fwd.context().cublas, ws.linear_ws,
                               ws.linear_ws_bytes, s);
            });
        }
        if (rt.options().mtp && tp == 1) {
            us["18_mtp_layer_x3"] += timer.measure_us(s, [&] {
                StepIo mio = io;
                fwd.mtp_layer(ws.X, mio, s);
                StepIo aio = io;
                aio.T = 1;
                aio.pass = Pass::Decode;
                fwd.mtp_layer(ws.X, aio, s);
                fwd.mtp_layer(ws.X, aio, s);
            });
        }
    }

    double total = 0.0;
    for (auto& [name, val] : us) {
        val /= double(iters);
        total += val;
    }
    std::cout << "\n=== Serialized Stage Breakdown (T=" << T << ", pos=" << rt.position()
              << ", avg over " << iters << " iters) ===\n";
    for (const auto& [name, val] : us) {
        std::cout << "  " << std::left << std::setw(28) << name
                  << std::right << std::fixed << std::setprecision(1) << std::setw(8) << val << " us"
                  << " (" << std::setw(5) << (100.0 * val / total) << "%)\n";
    }
    std::cout << "  " << std::left << std::setw(28) << "SUM (serialized)"
              << std::right << std::setw(8) << total << " us ("
              << std::setprecision(1) << (1e6 / total) << " steps/s)\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        auto sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        spdlog::set_default_logger(std::make_shared<spdlog::logger>("profile", std::move(sink)));

        RuntimeOptions opt;
        opt.model_dir = "/mnt/data/qwen4/nvfp4";
        opt.max_context = 16384;
        opt.prefill_chunk = 2048;
        int32_t ctx_pos = 256;
        int iters = 10;
        for (int i = 1; i < argc; ++i) {
            std::string_view a = argv[i];
            if (a == "--model-dir" && i + 1 < argc) opt.model_dir = argv[++i];
            else if (a == "--experts-dir" && i + 1 < argc) opt.experts_dir = argv[++i];
            else if (a == "--dflash-dir" && i + 1 < argc) opt.dflash_dir = argv[++i];
            else if (a == "--dflash-draft-head") opt.dflash_use_draft_head = true;
            else if (a == "--dflash-full-head") opt.dflash_use_draft_head = false;
            else if (a == "--dflash-hops" && i + 1 < argc) opt.dflash_hops = std::stoi(argv[++i]);
            else if (a == "--loop4hc-sidecar" && i + 1 < argc) {
                opt.loop4hc_sidecar = argv[++i];
                if (opt.loop4hc_passes <= 1) opt.loop4hc_passes = 3;
            } else if (a == "--loop4hc-passes" && i + 1 < argc) {
                opt.loop4hc_passes = std::stoi(argv[++i]);
            } else if (a == "--loop4hc-prompt-split") {
                opt.loop4hc_prompt_split = true;
            } else if (a == "--loop4hc-thinking-only") {
                opt.loop4hc_thinking_only = true;
            } else if (a == "--loop4hc-cd-omega" && i + 1 < argc) {
                opt.loop4hc_cd_omega = std::stof(argv[++i]);
            } else if (a == "--loop4hc-dflash-tap" && i + 1 < argc) {
                std::string_view tap(argv[++i]);
                if (tap == "final") opt.loop4hc_dflash_tap_pass0 = false;
                else if (tap == "pass0") opt.loop4hc_dflash_tap_pass0 = true;
                else throw std::invalid_argument("unknown --loop4hc-dflash-tap: " + std::string(tap));
            } else if (a == "--tp2-ar" && i + 1 < argc) {
                std::string_view ar(argv[++i]);
                if (ar == "fp32") opt.tp2_ar_bf16 = false;
                else if (ar == "bf16") opt.tp2_ar_bf16 = true;
                else throw std::invalid_argument("unknown --tp2-ar: " + std::string(ar));
            }
            else if (a == "--pos" && i + 1 < argc) ctx_pos = std::stoi(argv[++i]);
            else if (a == "--ctx" && i + 1 < argc) opt.max_context = std::stoi(argv[++i]);
            else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
            else if (a == "--no-mtp") opt.mtp = false;
            else if (a == "--tp" && i + 1 < argc) opt.tp_size = std::stoi(argv[++i]);
            else if (a == "--devices" && i + 1 < argc) {
                std::string_view spec(argv[++i]);
                auto c = spec.find(',');
                if (c == std::string_view::npos) throw std::invalid_argument("--devices expects D0,D1");
                opt.devices[0] = std::stoi(std::string(spec.substr(0, c)));
                opt.devices[1] = std::stoi(std::string(spec.substr(c + 1)));
            } else if (a == "--kv" && i + 1 < argc) {
                std::string_view kv(argv[++i]);
                if (kv == "k8v8") opt.kv = k::QsaKvFormat::K8V8;
                else if (kv == "k8v4") opt.kv = k::QsaKvFormat::K8V4;
                else if (kv == "bf16") opt.kv = k::QsaKvFormat::BF16;
                else throw std::invalid_argument("unknown --kv: " + std::string(kv));
            } else if (a == "--dense" && i + 1 < argc) {
                std::string_view d(argv[++i]);
                if (d == "fp8") opt.dense_bf16 = false;
                else if (d == "bf16") opt.dense_bf16 = true;
                else throw std::invalid_argument("unknown --dense: " + std::string(d));
            } else if (a == "--parallel" && i + 1 < argc) {
                opt.max_parallel = std::stoi(argv[++i]);
            } else throw std::invalid_argument("unknown arg: " + std::string(a));
        }

        ModelRuntime rt(opt);
        StepRunner runner(rt, /*use_graphs=*/true, rt.options().mtp, false, rt.has_dflash());

        // Prefill `ctx_pos` tokens
        std::vector<int32_t> prompt(std::size_t(ctx_pos), 100);
        rt.reset_sequence();
        rt.prefill(prompt);

        // 1. Measure actual CUDA-graphed T=1 and T=4 wall-clock step time
        auto r0 = runner.first_token(ctx_pos);
        int32_t anchor = r0.licensed[0];
        // Warmup graphs so GPU settles at steady-state P0 clocks
        for (int i = 0; i < 30; ++i) {
            auto r = runner.step(anchor, {}, false);
            anchor = r.licensed[r.count - 1];
        }
        double sum_t1 = 0.0;
        for (int i = 0; i < 40; ++i) {
            auto r = runner.step(anchor, {}, false);
            sum_t1 += r.seconds;
            anchor = r.licensed[r.count - 1];
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "CUDA-graph T=1 decode: " << (sum_t1 / 40.0 * 1e6) << " us/step ("
                  << (40.0 / sum_t1) << " tok/s)\n";

        if (rt.options().mtp || rt.has_dflash()) {
            const char* tag = rt.has_dflash() ? "DFlash2" : "MTP";
            auto measure_width = [&](int drafts) {
                std::vector<int32_t> d(std::size_t(drafts), 100);
                for (int i = 0; i < 8; ++i) {
                    auto r = runner.step(anchor, d, false);
                    anchor = r.licensed[r.count - 1];
                }
                double sum = 0.0;
                for (int i = 0; i < 40; ++i) {
                    auto r = runner.step(anchor, d, false);
                    sum += r.seconds;
                    anchor = r.licensed[r.count - 1];
                }
                std::cout << "CUDA-graph T=" << (drafts + 1) << " verify+" << tag << ": "
                          << (sum / 40.0 * 1e6) << " us/step (" << (40.0 / sum) << " steps/s)\n";
            };
            measure_width(1);
            measure_width(2);
            measure_width(3);
            measure_width(4);
            if (rt.has_dflash()) {
                measure_width(5);
                measure_width(6);
                measure_width(7);
                measure_width(11);
                measure_width(14);
                measure_width(15);
            }
        }

        if (opt.max_parallel >= 2) {
            rt.set_paged_mode(true);
            const int32_t pages_per_slot = (ctx_pos + 128 + 63) / 64;
            std::vector<int32_t> b_sizes;
            for (int32_t b : {2, 4, 8}) {
                if (b <= opt.max_parallel) b_sizes.push_back(b);
            }
            for (int32_t B : b_sizes) {
                std::vector<BatchedSlotInput> batch(static_cast<std::size_t>(B));
                for (int32_t s_id = 0; s_id < B; ++s_id) {
                    std::vector<int32_t> pt(static_cast<std::size_t>(pages_per_slot));
                    for (int32_t p = 0; p < pages_per_slot; ++p) pt[std::size_t(p)] = s_id * pages_per_slot + p;
                    rt.set_slot_page_table(s_id, pt);
                    rt.reset_slot(s_id);
                    rt.prefill(prompt, nullptr, std::nullopt, s_id);
                    batch[std::size_t(s_id)] = {s_id, 100};
                }
                for (int w = 0; w < 8; ++w) {
                    auto br = runner.step_batched(batch);
                    for (int32_t s_id = 0; s_id < B; ++s_id) batch[std::size_t(s_id)].token = br.sampled[std::size_t(s_id)];
                }
                double sum_b = 0.0;
                for (int i = 0; i < 40; ++i) {
                    auto br = runner.step_batched(batch);
                    sum_b += br.seconds;
                    for (int32_t s_id = 0; s_id < B; ++s_id) batch[std::size_t(s_id)].token = br.sampled[std::size_t(s_id)];
                }
                const double us_step = sum_b / 40.0 * 1e6;
                const double agg_tps = (40.0 * double(B)) / sum_b;
                std::cout << "CUDA-graph batched B=" << B << " decode: " << us_step
                          << " us/step (" << agg_tps << " agg tok/s, " << (agg_tps / double(B))
                          << " tok/s/user)\n";
            }
            rt.set_paged_mode(false);
            runner.reset_graphs();
        }

        // 2. Stage-by-stage breakdown (both TP=1 and TP=2, including P2P all-reduce & logit gather)
        auto run_breakdown = [&](int32_t T_bd) {
            rt.reset_sequence();
            rt.prefill(prompt);
            profile_step_breakdown(rt, T_bd, iters);
            if (rt.tp_size() == 2) {
                cudaStream_t s0 = rt.stream(0);
                cudaStream_t s1 = rt.stream(1);
                Workspace& ws0  = rt.ws(0);
                Workspace& ws1  = rt.ws(1);
                constexpr int kReps = 40;
                // Warmup + measure 80x P2P allreduce_gr_write_f32 back-to-back on both GPUs
                CUDA_CHECK(cudaSetDevice(rt.device(0)));
                rt.comm()->barrier(0, 0, s0);
                CUDA_CHECK(cudaSetDevice(rt.device(1)));
                rt.comm()->barrier(1, 0, s1);
                CUDA_CHECK(cudaSetDevice(rt.device(0)));
                Timer p2p_timer;
                for (int w = 0; w < 4; ++w) {
                    CUDA_CHECK(cudaSetDevice(rt.device(0)));
                    rt.comm()->allreduce_gr_write_f32(0, w & 1, T_bd, ws0.inj, ws0.X, s0);
                    CUDA_CHECK(cudaSetDevice(rt.device(1)));
                    rt.comm()->allreduce_gr_write_f32(1, w & 1, T_bd, ws1.inj, ws1.X, s1);
                }
                CUDA_CHECK(cudaSetDevice(rt.device(0)));
                CUDA_CHECK(cudaStreamSynchronize(s0));
                CUDA_CHECK(cudaSetDevice(rt.device(1)));
                CUDA_CHECK(cudaStreamSynchronize(s1));

                CUDA_CHECK(cudaSetDevice(rt.device(0)));
                CUDA_CHECK(cudaEventRecord(p2p_timer.a, s0));
                for (int r = 0; r < kReps; ++r) {
                    CUDA_CHECK(cudaSetDevice(rt.device(0)));
                    rt.comm()->allreduce_gr_write_f32(0, r & 1, T_bd, ws0.inj, ws0.X, s0);
                    CUDA_CHECK(cudaSetDevice(rt.device(1)));
                    rt.comm()->allreduce_gr_write_f32(1, r & 1, T_bd, ws1.inj, ws1.X, s1);
                }
                CUDA_CHECK(cudaSetDevice(rt.device(0)));
                CUDA_CHECK(cudaEventRecord(p2p_timer.b, s0));
                CUDA_CHECK(cudaEventSynchronize(p2p_timer.b));
                CUDA_CHECK(cudaSetDevice(rt.device(1)));
                CUDA_CHECK(cudaStreamSynchronize(s1));
                float ar_ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ar_ms, p2p_timer.a, p2p_timer.b));
                const double ar_one_us = (double(ar_ms) * 1000.0) / double(kReps);

                // Measure P2P gather_logits_hi_f32
                const int32_t half = dims::kVocab / 2;
                CUDA_CHECK(cudaSetDevice(rt.device(0)));
                CUDA_CHECK(cudaEventRecord(p2p_timer.a, s0));
                for (int r = 0; r < kReps; ++r) {
                    CUDA_CHECK(cudaSetDevice(rt.device(1)));
                    rt.comm()->gather_logits_hi_f32(1, T_bd, half, half, dims::kVocab,
                                                    ws1.logits_shard, ws0.logits, s1);
                    CUDA_CHECK(cudaSetDevice(rt.device(0)));
                    rt.comm()->gather_logits_hi_f32(0, T_bd, half, half, dims::kVocab,
                                                    T_bd == 1 ? nullptr : ws0.logits_shard,
                                                    ws0.logits, s0);
                }
                CUDA_CHECK(cudaSetDevice(rt.device(0)));
                CUDA_CHECK(cudaEventRecord(p2p_timer.b, s0));
                CUDA_CHECK(cudaEventSynchronize(p2p_timer.b));
                CUDA_CHECK(cudaSetDevice(rt.device(1)));
                CUDA_CHECK(cudaStreamSynchronize(s1));
                float gl_ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&gl_ms, p2p_timer.a, p2p_timer.b));
                const double gl_one_us = (double(gl_ms) * 1000.0) / double(kReps);

                // Also measure BF16 AR for direct comparison
                CUDA_CHECK(cudaSetDevice(rt.device(0)));
                CUDA_CHECK(cudaEventRecord(p2p_timer.a, s0));
                for (int r = 0; r < kReps; ++r) {
                    CUDA_CHECK(cudaSetDevice(rt.device(0)));
                    rt.comm()->allreduce_gr_write_bf16(0, r & 1, T_bd, ws0.inj, ws0.X, s0);
                    CUDA_CHECK(cudaSetDevice(rt.device(1)));
                    rt.comm()->allreduce_gr_write_bf16(1, r & 1, T_bd, ws1.inj, ws1.X, s1);
                }
                CUDA_CHECK(cudaSetDevice(rt.device(0)));
                CUDA_CHECK(cudaEventRecord(p2p_timer.b, s0));
                CUDA_CHECK(cudaEventSynchronize(p2p_timer.b));
                CUDA_CHECK(cudaSetDevice(rt.device(1)));
                CUDA_CHECK(cudaStreamSynchronize(s1));
                float ar16_ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ar16_ms, p2p_timer.a, p2p_timer.b));
                const double ar16_one_us = (double(ar16_ms) * 1000.0) / double(kReps);
                CUDA_CHECK(cudaSetDevice(rt.device(0)));

                std::cout << "  --- TP2 P2P Comm (T=" << T_bd << ", avg over " << kReps << " reps) ---\n"
                          << "  p2p_ar_f32 (x80)            " << std::setw(8) << (ar_one_us * 80.0)
                          << " us (" << ar_one_us << " us/AR)\n"
                          << "  p2p_ar_bf16 (x80 ref)       " << std::setw(8) << (ar16_one_us * 80.0)
                          << " us (" << ar16_one_us << " us/AR)\n"
                          << "  p2p_gather_logits_f32 (x1)  " << std::setw(8) << gl_one_us << " us\n";
            }
        };
        if (rt.tp_size() == 1) {
            run_breakdown(rt.has_dflash() ? 8 : 1);
            if (!rt.has_dflash()) run_breakdown(4);
        } else {
            run_breakdown(1);
            run_breakdown(4);
            run_breakdown(5);
            run_breakdown(8);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
