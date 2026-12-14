#include "model/weights.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.h"
#include "kernels/linear/linear.h"
#include "model/step_kernels.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace qwengine::model {
namespace {

using namespace qwengine::dims;

constexpr std::uint64_t kAlign = 256;
constexpr std::uint64_t align_up_u64(std::uint64_t v) { return (v + kAlign - 1) & ~(kAlign - 1); }

float bf16_to_f32(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Per-layer NVFP4 expert byte sizes (256 experts, H=2048, local_inter = 512 / tp).
struct ExpertLayerLayout {
    std::int32_t local_inter = kExpertInter;
    std::uint64_t w13_codes  = 0;
    std::uint64_t w13_scales = 0;
    std::uint64_t w2_codes   = 0;
    std::uint64_t w2_scales  = 0;
    std::uint64_t factors    = 0;
    std::uint64_t off_w13_codes  = 0;
    std::uint64_t off_w13_scales = 0;
    std::uint64_t off_w13_gate_f = 0;
    std::uint64_t off_w13_up_f   = 0;
    std::uint64_t off_w2_codes   = 0;
    std::uint64_t off_w2_scales  = 0;
    std::uint64_t off_w2_f       = 0;
    std::uint64_t total          = 0;

    static ExpertLayerLayout make(int tp) {
        ExpertLayerLayout L;
        L.local_inter    = kExpertInter / tp;
        L.w13_codes      = std::uint64_t(kExperts) * std::uint64_t(2 * L.local_inter) * (kHidden / 2);
        L.w13_scales     = std::uint64_t(kExperts) * std::uint64_t(2 * L.local_inter) * (kHidden / 16);
        L.w2_codes       = std::uint64_t(kExperts) * kHidden * std::uint64_t(L.local_inter / 2);
        L.w2_scales      = std::uint64_t(kExperts) * kHidden * std::uint64_t(L.local_inter / 16);
        L.factors        = align_up_u64(std::uint64_t(kExperts) * sizeof(float));
        L.off_w13_codes  = 0;
        L.off_w13_scales = align_up_u64(L.off_w13_codes + L.w13_codes);
        L.off_w13_gate_f = align_up_u64(L.off_w13_scales + L.w13_scales);
        L.off_w13_up_f   = align_up_u64(L.off_w13_gate_f + L.factors);
        L.off_w2_codes   = align_up_u64(L.off_w13_up_f + L.factors);
        L.off_w2_scales  = align_up_u64(L.off_w2_codes + L.w2_codes);
        L.off_w2_f       = align_up_u64(L.off_w2_scales + L.w2_scales);
        L.total          = align_up_u64(L.off_w2_f + L.factors);
        return L;
    }
};

kernels::Nvfp4Experts bind_experts(std::uint8_t* base, const ExpertLayerLayout& L) {
    kernels::Nvfp4Experts e{};
    e.w13             = base + L.off_w13_codes;
    e.w13_scale       = base + L.off_w13_scales;
    e.w13_gate_factor = reinterpret_cast<const float*>(base + L.off_w13_gate_f);
    e.w13_up_factor   = reinterpret_cast<const float*>(base + L.off_w13_up_f);
    e.w2              = base + L.off_w2_codes;
    e.w2_scale        = base + L.off_w2_scales;
    e.w2_factor       = reinterpret_cast<const float*>(base + L.off_w2_f);
    return e;
}

// Per-layer compressed-tensors INT4/INT5 expert byte sizes (256 experts, H=2048, local_inter=512/tp).
struct IntExpertLayerLayout {
    kernels::ExpertQuant quant  = kernels::ExpertQuant::Int4G64;
    int bits                    = 4;
    int group_size              = 64;
    std::int32_t local_inter    = kExpertInter;
    std::uint64_t w13_lo4       = 0;
    std::uint64_t w13_hi1       = 0;
    std::uint64_t w13_scale     = 0;
    std::uint64_t w13_zp        = 0;
    std::uint64_t w2_lo4        = 0;
    std::uint64_t w2_hi1        = 0;
    std::uint64_t w2_scale      = 0;
    std::uint64_t w2_zp         = 0;
    std::uint64_t off_w13_lo4   = 0;
    std::uint64_t off_w13_hi1   = 0;
    std::uint64_t off_w13_scale = 0;
    std::uint64_t off_w13_zp    = 0;
    std::uint64_t off_w2_lo4    = 0;
    std::uint64_t off_w2_hi1    = 0;
    std::uint64_t off_w2_scale  = 0;
    std::uint64_t off_w2_zp     = 0;
    std::uint64_t total         = 0;

    static IntExpertLayerLayout make(kernels::ExpertQuant q, int tp) {
        IntExpertLayerLayout L;
        L.quant       = q;
        L.bits        = kernels::expert_quant_bits(q);
        L.group_size  = kernels::expert_quant_group_size(q);
        L.local_inter = kExpertInter / tp;
        const std::uint64_t e   = kExperts;
        const std::uint64_t n13 = std::uint64_t(2 * L.local_inter);
        const std::uint64_t h   = kHidden;
        const std::uint64_t li  = std::uint64_t(L.local_inter);

        L.w13_lo4   = e * n13 * (h / 2);
        L.w13_hi1   = (L.bits == 5) ? (e * n13 * (h / 8)) : 0;
        L.w13_scale = e * n13 * (h / std::uint64_t(L.group_size)) * sizeof(__nv_bfloat16);
        L.w13_zp    = e * n13 * (h / std::uint64_t(L.group_size));

        L.w2_lo4   = e * h * (li / 2);
        L.w2_hi1   = (L.bits == 5) ? (e * h * (li / 8)) : 0;
        L.w2_scale = e * h * (li / std::uint64_t(L.group_size)) * sizeof(__nv_bfloat16);
        L.w2_zp    = e * h * (li / std::uint64_t(L.group_size));

        L.off_w13_lo4   = 0;
        L.off_w13_hi1   = align_up_u64(L.off_w13_lo4 + L.w13_lo4);
        L.off_w13_scale = align_up_u64(L.off_w13_hi1 + L.w13_hi1);
        L.off_w13_zp    = align_up_u64(L.off_w13_scale + L.w13_scale);
        L.off_w2_lo4    = align_up_u64(L.off_w13_zp + L.w13_zp);
        L.off_w2_hi1    = align_up_u64(L.off_w2_lo4 + L.w2_lo4);
        L.off_w2_scale  = align_up_u64(L.off_w2_hi1 + L.w2_hi1);
        L.off_w2_zp     = align_up_u64(L.off_w2_scale + L.w2_scale);
        L.total         = align_up_u64(L.off_w2_zp + L.w2_zp);
        return L;
    }
};

kernels::IntExperts bind_int_experts(std::uint8_t* base, const IntExpertLayerLayout& L) {
    kernels::IntExperts e{};
    e.w13_lo4   = base + L.off_w13_lo4;
    e.w13_hi1   = (L.bits == 5) ? reinterpret_cast<const std::uint32_t*>(base + L.off_w13_hi1) : nullptr;
    e.w13_scale = reinterpret_cast<const __nv_bfloat16*>(base + L.off_w13_scale);
    e.w13_zp    = base + L.off_w13_zp;
    e.w2_lo4    = base + L.off_w2_lo4;
    e.w2_hi1    = (L.bits == 5) ? reinterpret_cast<const std::uint32_t*>(base + L.off_w2_hi1) : nullptr;
    e.w2_scale  = reinterpret_cast<const __nv_bfloat16*>(base + L.off_w2_scale);
    e.w2_zp     = base + L.off_w2_zp;
    return e;
}

kernels::ExpertQuant detect_layer_expert_quant(const SafetensorsModel& exp_model,
                                               const std::string& lpfx) {
    const std::string gup_name = lpfx + "gate_up_proj_packed";
    if (!exp_model.contains(gup_name)) return kernels::ExpertQuant::Nvfp4;

    const auto gup_p  = exp_model.at(gup_name);
    const auto gup_s  = exp_model.at(lpfx + "gate_up_proj_scale");
    const auto gup_zp = exp_model.at(lpfx + "gate_up_proj_zero_point");
    const auto dn_p   = exp_model.at(lpfx + "down_proj_packed");
    const auto dn_s   = exp_model.at(lpfx + "down_proj_scale");
    const auto dn_zp  = exp_model.at(lpfx + "down_proj_zero_point");

    if (gup_p->dtype != "I32" || gup_s->dtype != "BF16" || gup_zp->dtype != "I32" ||
        dn_p->dtype != "I32" || dn_s->dtype != "BF16" || dn_zp->dtype != "I32") {
        throw std::runtime_error("weights: compressed-tensors expert dtype mismatch at " + lpfx);
    }
    if (gup_p->shape.size() != 3 || gup_s->shape.size() != 3 || gup_zp->shape.size() != 3 ||
        dn_p->shape.size() != 3 || dn_s->shape.size() != 3 || dn_zp->shape.size() != 3) {
        throw std::runtime_error("weights: compressed-tensors expert rank mismatch at " + lpfx);
    }
    if (gup_p->shape[0] != kExperts || gup_p->shape[1] != 2 * kExpertInter ||
        dn_p->shape[0] != kExperts || dn_p->shape[1] != kHidden) {
        throw std::runtime_error("weights: compressed-tensors expert dim mismatch at " + lpfx);
    }

    const std::int64_t k_packed_up = gup_p->shape[2];
    const std::int64_t g_up        = gup_s->shape[2];
    const int bits                 = static_cast<int>((k_packed_up * 32) / kHidden);
    const int group_size           = static_cast<int>(kHidden / g_up);

    const std::int64_t exp_k_packed_up = (std::int64_t(kHidden) * bits) / 32;
    const std::int64_t exp_k_packed_dn = (std::int64_t(kExpertInter) * bits) / 32;
    const std::int64_t exp_n_zp_up     = (std::int64_t(2 * kExpertInter) * bits + 31) / 32;
    const std::int64_t exp_n_zp_dn     = (std::int64_t(kHidden) * bits + 31) / 32;
    const std::int64_t exp_g_dn        = kExpertInter / group_size;

    if (k_packed_up != exp_k_packed_up || dn_p->shape[2] != exp_k_packed_dn ||
        gup_s->shape[0] != kExperts || gup_s->shape[1] != 2 * kExpertInter ||
        gup_zp->shape[0] != kExperts || gup_zp->shape[1] != exp_n_zp_up ||
        gup_zp->shape[2] != g_up || dn_s->shape[0] != kExperts || dn_s->shape[1] != kHidden ||
        dn_s->shape[2] != exp_g_dn || dn_zp->shape[0] != kExperts ||
        dn_zp->shape[1] != exp_n_zp_dn || dn_zp->shape[2] != exp_g_dn) {
        throw std::runtime_error("weights: compressed-tensors expert shape mismatch at " + lpfx);
    }

    if (bits == 4 && group_size == 64) return kernels::ExpertQuant::Int4G64;
    if (bits == 4 && group_size == 128) return kernels::ExpertQuant::Int4G128;
    if (bits == 5 && group_size == 128) return kernels::ExpertQuant::Int5G128;
    throw std::runtime_error("weights: unsupported compressed-tensors (bits=" +
                             std::to_string(bits) + ", group_size=" + std::to_string(group_size) +
                             ") at " + lpfx);
}

void read_tensor_parallel(const SafetensorsRef& ref, void* dst, int nthreads,
                          std::uint64_t& bytes_read) {
    const std::uint64_t total = ref->bytes;
    if (total == 0) return;
    if (nthreads <= 1 || total < (8ull << 20)) {
        ref.file->read_range(ref->offset, total, dst);
        bytes_read += total;
        return;
    }
    const int nt              = std::min(nthreads, 8);
    const std::uint64_t chunk = (total + std::uint64_t(nt) - 1) / std::uint64_t(nt);
    std::vector<std::thread> pool;
    pool.reserve(std::size_t(nt));
    std::exception_ptr err;
    std::mutex err_mu;
    for (int t = 0; t < nt; ++t) {
        const std::uint64_t off = std::uint64_t(t) * chunk;
        if (off >= total) break;
        const std::uint64_t len = std::min(chunk, total - off);
        pool.emplace_back([&, off, len] {
            try {
                ref.file->read_range(ref->offset + off, len,
                                     static_cast<std::uint8_t*>(dst) + off);
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!err) err = std::current_exception();
            }
        });
    }
    for (auto& th : pool) th.join();
    if (err) std::rethrow_exception(err);
    bytes_read += total;
}

// Tracks two linear arenas during layout (pass 1: size, pass 2: bind & upload).
struct DenseBuilder {
    std::uint64_t dense_cur = 0;
    std::uint64_t bf16_cur  = 0;
    bool dense_bf16         = false;

    std::uint64_t alloc_dense(std::uint64_t bytes) {
        const std::uint64_t off = align_up_u64(dense_cur);
        dense_cur               = off + bytes;
        return off;
    }
    std::uint64_t alloc_bf16(std::uint64_t bytes) {
        const std::uint64_t off = align_up_u64(bf16_cur);
        bf16_cur                = off + bytes;
        return off;
    }
};

enum class DenseKind { Fp8Row, Bf16, F32, F32OnePlus };

// Describes either a whole safetensors BF16 tensor (full_k == 0) or a 2D [rows, cols] slice
// starting at (row_off, col_off) inside a row-major [*, full_k] tensor.
struct DenseSrc {
    std::string name;
    std::int32_t row_off = 0;
    std::int32_t rows    = 0;
    std::int32_t col_off = 0;
    std::int32_t cols    = 0;
    std::int32_t full_k  = 0;

    static DenseSrc whole(std::string n) { return DenseSrc{std::move(n), 0, 0, 0, 0, 0}; }
    static DenseSrc row_slice(std::string n, std::int32_t r0, std::int32_t nr, std::int32_t fk) {
        return DenseSrc{std::move(n), r0, nr, 0, fk, fk};
    }
    static DenseSrc col_slice(std::string n, std::int32_t nr, std::int32_t c0, std::int32_t nc,
                              std::int32_t fk) {
        return DenseSrc{std::move(n), 0, nr, c0, nc, fk};
    }
};

struct DensePlanItem {
    DenseKind kind;
    std::int32_t n = 0;
    std::int32_t k = 0;  // 1 for 1D F32
    std::vector<DenseSrc> srcs;
    bool grup_permute       = false;
    std::uint64_t data_off  = 0;
    std::uint64_t scale_off = 0;
    std::uint64_t bf16_off  = 0;
    void* target_ptr        = nullptr;  // Fp8Weight*, Bf16Weight*, or F32Weight*
};

void read_bf16_concat(const SafetensorsModel& model, const std::vector<DenseSrc>& srcs,
                      std::int64_t expect_elems, std::uint16_t* dst, std::uint64_t& bytes_read) {
    std::int64_t done = 0;
    std::vector<std::uint16_t> scratch;
    for (const auto& s : srcs) {
        const auto ref = model.at(s.name);
        if (ref->dtype != "BF16") {
            throw std::runtime_error("weights: expected BF16 for " + s.name + ", got " +
                                     ref->dtype);
        }
        if (s.full_k == 0) {
            const std::int64_t elems = ref->numel();
            if (done + elems > expect_elems) {
                throw std::runtime_error("weights: size overflow reading " + s.name);
            }
            ref.file->read(*ref.tensor, dst + done);
            bytes_read += ref->bytes;
            done += elems;
        } else if (s.col_off == 0 && s.cols == s.full_k) {
            // Contiguous row slice: read directly from file without touching other shards.
            const std::int64_t elems = std::int64_t(s.rows) * s.full_k;
            const std::uint64_t off_bytes =
                std::uint64_t(s.row_off) * std::uint64_t(s.full_k) * sizeof(std::uint16_t);
            const std::uint64_t nb = std::uint64_t(elems) * sizeof(std::uint16_t);
            if (off_bytes + nb > ref->bytes || done + elems > expect_elems) {
                throw std::runtime_error("weights: row slice out of bounds for " + s.name);
            }
            ref.file->read_range(ref->offset + off_bytes, nb, dst + done);
            bytes_read += nb;
            done += elems;
        } else {
            // Column slice: read rows [row_off .. row_off + rows) and extract [col_off .. +cols).
            const std::int64_t read_elems = std::int64_t(s.rows) * s.full_k;
            const std::uint64_t off_bytes =
                std::uint64_t(s.row_off) * std::uint64_t(s.full_k) * sizeof(std::uint16_t);
            const std::uint64_t read_nb = std::uint64_t(read_elems) * sizeof(std::uint16_t);
            const std::int64_t out_elems = std::int64_t(s.rows) * s.cols;
            if (off_bytes + read_nb > ref->bytes || s.col_off + s.cols > s.full_k ||
                done + out_elems > expect_elems) {
                throw std::runtime_error("weights: col slice out of bounds for " + s.name);
            }
            scratch.resize(std::size_t(read_elems));
            ref.file->read_range(ref->offset + off_bytes, read_nb, scratch.data());
            bytes_read += read_nb;
            for (std::int32_t r = 0; r < s.rows; ++r) {
                std::memcpy(dst + done + std::int64_t(r) * s.cols,
                            scratch.data() + std::int64_t(r) * s.full_k + s.col_off,
                            std::size_t(s.cols) * sizeof(std::uint16_t));
            }
            done += out_elems;
        }
    }
    if (done != expect_elems) {
        throw std::runtime_error("weights: element count mismatch for " + srcs.front().name +
                                 " (got " + std::to_string(done) + ", expected " +
                                 std::to_string(expect_elems) + ")");
    }
}

void read_u8_range(const SafetensorsModel& model, const std::string& name,
                   std::uint64_t expect_total_bytes, std::uint64_t byte_off, std::uint64_t nb,
                   std::uint8_t* dst, std::uint64_t& bytes_read) {
    const auto ref = model.at(name);
    if (ref->bytes != expect_total_bytes || byte_off + nb > ref->bytes) {
        throw std::runtime_error("weights: " + name + " has " + std::to_string(ref->bytes) +
                                 " B, expected " + std::to_string(expect_total_bytes));
    }
    ref.file->read_range(ref->offset + byte_off, nb, dst);
    bytes_read += nb;
}

float read_scalar_f32(const SafetensorsModel& model, const std::string& name,
                      std::uint64_t& bytes_read) {
    const auto ref = model.at(name);
    if (ref->dtype != "F32" || ref->bytes != sizeof(float)) {
        throw std::runtime_error("weights: expected scalar F32 for " + name);
    }
    float v = 0.0f;
    ref.file->read(*ref.tensor, &v);
    bytes_read += sizeof(float);
    return v;
}

}  // namespace

ModelWeights ModelWeights::load(const SafetensorsModel& model, cudaStream_t stream,
                                const WeightsOptions& options) {
    if (options.tp_size != 1 && options.tp_size != 2) {
        throw std::invalid_argument("weights: tp_size must be 1 or 2");
    }
    if (options.tp_rank < 0 || options.tp_rank >= options.tp_size) {
        throw std::invalid_argument("weights: tp_rank out of range");
    }
    const int tp   = options.tp_size;
    const int rank = options.tp_rank;

    const auto t0 = std::chrono::steady_clock::now();
    ModelWeights w;
    w.tp_size_ = tp;
    w.tp_rank_ = rank;
    std::vector<DensePlanItem> plan;
    DenseBuilder b;
    b.dense_bf16 = options.dense_bf16;

    auto add_fp8 = [&](Fp8Weight* dst, std::int32_t n, std::int32_t k,
                       std::vector<DenseSrc> srcs, bool grup = false) {
        DensePlanItem it;
        it.kind         = DenseKind::Fp8Row;
        it.n            = n;
        it.k            = k;
        it.srcs         = std::move(srcs);
        it.grup_permute = grup;
        if (options.dense_bf16) {
            it.bf16_off = b.alloc_bf16(std::uint64_t(n) * std::uint64_t(k) * sizeof(__nv_bfloat16));
        } else {
            it.data_off  = b.alloc_dense(std::uint64_t(n) * std::uint64_t(k));
            it.scale_off = b.alloc_dense(std::uint64_t(n) * sizeof(__nv_bfloat16));
        }
        it.target_ptr = dst;
        plan.push_back(std::move(it));
    };
    auto add_bf16 = [&](Bf16Weight* dst, std::int32_t n, std::int32_t k,
                        std::vector<DenseSrc> srcs) {
        DensePlanItem it;
        it.kind       = DenseKind::Bf16;
        it.n          = n;
        it.k          = k;
        it.srcs       = std::move(srcs);
        it.data_off   = b.alloc_dense(std::uint64_t(n) * std::uint64_t(k) * sizeof(__nv_bfloat16));
        it.target_ptr = dst;
        plan.push_back(std::move(it));
    };
    auto add_f32 = [&](F32Weight* dst, std::int32_t count, std::vector<DenseSrc> srcs, bool onepw) {
        DensePlanItem it;
        it.kind       = onepw ? DenseKind::F32OnePlus : DenseKind::F32;
        it.n          = count;
        it.k          = 1;
        it.srcs       = std::move(srcs);
        it.data_off   = b.alloc_dense(std::uint64_t(count) * sizeof(float));
        it.target_ptr = dst;
        plan.push_back(std::move(it));
    };

    const std::string hfp = "model.language_model.";
    auto add_gr = [&](GrWeights& g, const std::string& pfx) {
        add_f32(&g.hc_norm, kStreamHidden, {DenseSrc::whole(pfx + ".hc_norm.weight")}, true);
        add_fp8(&g.down, kGrLowRank, kStreamHidden,
                {DenseSrc::whole(pfx + ".input_mix_weight_down.weight")});
        add_fp8(&g.up, kStreamHidden, kGrLowRankPadded,
                {DenseSrc::whole(pfx + ".input_mix_weight_up.weight")}, true);
        add_bf16(&g.inject, kStreams, kStreamHidden,
                 {DenseSrc::whole(pfx + ".block_inject_weight.weight")});
    };
    auto add_mixer = [&](MixerWeights& m, const std::string& pfx) {
        add_f32(&m.hc_norm, kStreamHidden, {DenseSrc::whole(pfx + ".hc_norm.weight")}, true);
        add_fp8(&m.down, kGrLowRank, kStreamHidden,
                {DenseSrc::whole(pfx + ".input_mix_weight_down.weight")});
        add_fp8(&m.up, kStreamHidden, kGrLowRankPadded,
                {DenseSrc::whole(pfx + ".input_mix_weight_up.weight")}, true);
    };
    auto add_qsa = [&](QsaWeights& q, const std::string& pfx, int ltp, int lrank) {
        const std::int32_t q_rows  = (2 * kQsaHeads * kQsaHeadDim) / ltp;  // 8192 or 4096
        const std::int32_t kv_rows = (kQsaKvHeads * kQsaHeadDim) / ltp;    // 512 or 256
        const std::int32_t o_cols  = kQsaAttnOut / ltp;                    // 4096 or 2048
        if (ltp == 1) {
            add_fp8(&q.qkv, kQsaQkvRows, kHidden,
                    {DenseSrc::whole(pfx + ".q_proj.weight"),
                     DenseSrc::whole(pfx + ".k_proj.weight"),
                     DenseSrc::whole(pfx + ".v_proj.weight")});
            add_fp8(&q.o, kHidden, kQsaAttnOut, {DenseSrc::whole(pfx + ".o_proj.weight")});
        } else {
            add_fp8(&q.qkv, kQsaQkvRows / ltp, kHidden,
                    {DenseSrc::row_slice(pfx + ".q_proj.weight", lrank * q_rows, q_rows, kHidden),
                     DenseSrc::row_slice(pfx + ".k_proj.weight", lrank * kv_rows, kv_rows, kHidden),
                     DenseSrc::row_slice(pfx + ".v_proj.weight", lrank * kv_rows, kv_rows, kHidden)});
            add_fp8(&q.o, kHidden, o_cols,
                    {DenseSrc::col_slice(pfx + ".o_proj.weight", kHidden, lrank * o_cols, o_cols,
                                         kQsaAttnOut)});
        }
        add_f32(&q.q_norm, kQsaHeadDim, {DenseSrc::whole(pfx + ".q_norm.weight")}, true);
        add_f32(&q.k_norm, kQsaHeadDim, {DenseSrc::whole(pfx + ".k_norm.weight")}, true);
        add_bf16(&q.idx_qk, kIndexerRows, kHidden,
                 {DenseSrc::whole(pfx + ".indexer.index_qk_proj.weight")});
        add_f32(&q.idx_q_norm, kIndexerHeadDim,
                {DenseSrc::whole(pfx + ".indexer.q_layernorm.weight")}, true);
        add_f32(&q.idx_k_norm, kIndexerHeadDim,
                {DenseSrc::whole(pfx + ".indexer.k_layernorm.weight")}, true);
    };
    auto add_moe = [&](MoeWeights& m, const std::string& pfx, int ltp, int lrank) {
        add_bf16(&m.router, kRouterRows, kHidden,
                 {DenseSrc::whole(pfx + ".gate.weight"),
                  DenseSrc::whole(pfx + ".shared_expert_gate.weight")});
        const std::int32_t si = kSharedInter / ltp;  // 512 or 256
        if (ltp == 1) {
            add_fp8(&m.shared_gate_up, 2 * kSharedInter, kHidden,
                    {DenseSrc::whole(pfx + ".shared_expert.gate_proj.weight"),
                     DenseSrc::whole(pfx + ".shared_expert.up_proj.weight")});
            add_fp8(&m.shared_down, kHidden, kSharedInter,
                    {DenseSrc::whole(pfx + ".shared_expert.down_proj.weight")});
        } else {
            add_fp8(&m.shared_gate_up, 2 * si, kHidden,
                    {DenseSrc::row_slice(pfx + ".shared_expert.gate_proj.weight", lrank * si, si,
                                         kHidden),
                     DenseSrc::row_slice(pfx + ".shared_expert.up_proj.weight", lrank * si, si,
                                         kHidden)});
            add_fp8(&m.shared_down, kHidden, si,
                    {DenseSrc::col_slice(pfx + ".shared_expert.down_proj.weight", kHidden,
                                         lrank * si, si, kSharedInter)});
        }
    };

    // Main model dense weights.
    {
        const std::int32_t lm_rows = kVocab / tp;
        add_fp8(&w.lm_head_, lm_rows, kHidden,
                {tp == 1 ? DenseSrc::whole("lm_head.weight")
                         : DenseSrc::row_slice("lm_head.weight", rank * lm_rows, lm_rows, kHidden)});
    }
    add_mixer(w.mixer_, hfp + "hyper_connection_mixer");
    for (int i = 0; i < kLayers; ++i) {
        LayerWeights& L       = w.layers_[std::size_t(i)];
        L.qsa                 = is_qsa_layer(i);
        const std::string pfx = hfp + "layers." + std::to_string(i);
        add_gr(L.attn_gr, pfx + ".attn_hyper_connection");
        add_gr(L.mlp_gr, pfx + ".mlp_hyper_connection");
        if (L.qsa) {
            add_qsa(L.attn, pfx + ".self_attn", tp, rank);
        } else {
            const std::string a = pfx + ".linear_attn";
            if (tp == 1) {
                add_fp8(&L.gdn.qkvz, kGdnQkvzRows, kHidden,
                        {DenseSrc::whole(a + ".in_proj_qkv.weight"),
                         DenseSrc::whole(a + ".in_proj_z.weight")});
                add_bf16(&L.gdn.ab, 2 * kGdnValueHeads, kHidden,
                         {DenseSrc::whole(a + ".in_proj_a.weight"),
                          DenseSrc::whole(a + ".in_proj_b.weight")});
                add_f32(&L.gdn.conv, kGdnConvChannels * kGdnConvWidth,
                        {DenseSrc::whole(a + ".conv1d.weight")}, false);
                add_f32(&L.gdn.A_log, kGdnValueHeads, {DenseSrc::whole(a + ".A_log")}, false);
                add_f32(&L.gdn.dt_bias, kGdnValueHeads, {DenseSrc::whole(a + ".dt_bias")}, false);
                add_fp8(&L.gdn.out, kHidden, kGdnValueDim,
                        {DenseSrc::whole(a + ".out_proj.weight")});
            } else {
                const std::int32_t kd = kGdnKeyDim / tp;     // 1024
                const std::int32_t vd = kGdnValueDim / tp;   // 2048
                const std::int32_t vh = kGdnValueHeads / tp; // 16
                // in_proj_qkv.weight layout: [Q(2048) | K(2048) | V(4096)] x 2048.
                add_fp8(&L.gdn.qkvz, kGdnQkvzRows / tp, kHidden,
                        {DenseSrc::row_slice(a + ".in_proj_qkv.weight", rank * kd, kd, kHidden),
                         DenseSrc::row_slice(a + ".in_proj_qkv.weight", kGdnKeyDim + rank * kd, kd,
                                             kHidden),
                         DenseSrc::row_slice(a + ".in_proj_qkv.weight", 2 * kGdnKeyDim + rank * vd,
                                             vd, kHidden),
                         DenseSrc::row_slice(a + ".in_proj_z.weight", rank * vd, vd, kHidden)});
                add_bf16(&L.gdn.ab, 2 * vh, kHidden,
                         {DenseSrc::row_slice(a + ".in_proj_a.weight", rank * vh, vh, kHidden),
                          DenseSrc::row_slice(a + ".in_proj_b.weight", rank * vh, vh, kHidden)});
                add_f32(&L.gdn.conv, (kGdnConvChannels / tp) * kGdnConvWidth,
                        {DenseSrc::row_slice(a + ".conv1d.weight", rank * kd, kd, kGdnConvWidth),
                         DenseSrc::row_slice(a + ".conv1d.weight", kGdnKeyDim + rank * kd, kd,
                                             kGdnConvWidth),
                         DenseSrc::row_slice(a + ".conv1d.weight", 2 * kGdnKeyDim + rank * vd, vd,
                                             kGdnConvWidth)},
                        false);
                add_f32(&L.gdn.A_log, vh,
                        {DenseSrc::row_slice(a + ".A_log", rank * vh, vh, 1)}, false);
                add_f32(&L.gdn.dt_bias, vh,
                        {DenseSrc::row_slice(a + ".dt_bias", rank * vh, vh, 1)}, false);
                add_fp8(&L.gdn.out, kHidden, vd,
                        {DenseSrc::col_slice(a + ".out_proj.weight", kHidden, rank * vd, vd,
                                             kGdnValueDim)});
            }
            add_f32(&L.gdn.norm, kGdnHeadDim, {DenseSrc::whole(a + ".norm.weight")}, false);
        }
        add_moe(L.moe, pfx + ".mlp", tp, rank);
        if (i == kPleLayer) {
            const std::string p = pfx + ".ple";
            add_fp8(&w.ple_.key, kStreamHidden, kHidden, {DenseSrc::whole(p + ".key_proj.weight")});
            add_fp8(&w.ple_.value, kHidden, kHidden, {DenseSrc::whole(p + ".value_proj.weight")});
            add_f32(&w.ple_.norm_key, kStreamHidden, {DenseSrc::whole(p + ".norm_key.weight")},
                    true);
            add_f32(&w.ple_.norm_query, kStreamHidden, {DenseSrc::whole(p + ".norm_query.weight")},
                    true);
            add_f32(&w.ple_.norm_conv, kStreamHidden, {DenseSrc::whole(p + ".norm_conv.weight")},
                    true);
            add_f32(&w.ple_.conv, kStreamHidden * kPleConvTaps,
                    {DenseSrc::whole(p + ".conv1d.weight")}, false);
        }
    }

    // MTP dense weights (unsharded on rank 0 when options.mtp_unsharded is set).
    const bool has_mtp = options.load_mtp_experts && model.contains("mtp.fc_embedding.weight");
    const int mtp_tp   = options.mtp_unsharded ? 1 : tp;
    const int mtp_rank = options.mtp_unsharded ? 0 : rank;
    if (has_mtp) {
        add_fp8(&w.mtp_.fc_embedding, kHidden, kHidden,
                {DenseSrc::whole("mtp.fc_embedding.weight")});
        add_fp8(&w.mtp_.fc_hidden, kHidden, kHidden, {DenseSrc::whole("mtp.fc_hidden.weight")});
        add_f32(&w.mtp_.pre_fc_norm_embedding, kHidden,
                {DenseSrc::whole("mtp.pre_fc_norm_embedding.weight")}, true);
        add_f32(&w.mtp_.pre_fc_norm_hidden, kStreamHidden,
                {DenseSrc::whole("mtp.pre_fc_norm_hidden.weight")}, true);
        add_gr(w.mtp_.attn_gr, "mtp.layers.0.attn_hyper_connection");
        add_gr(w.mtp_.mlp_gr, "mtp.layers.0.mlp_hyper_connection");
        add_qsa(w.mtp_.attn, "mtp.layers.0.self_attn", mtp_tp, mtp_rank);
        add_moe(w.mtp_.moe, "mtp.layers.0.mlp", mtp_tp, mtp_rank);
        add_mixer(w.mtp_.mixer, "mtp.hyper_connection_mixer");
    }

    // Detect per-layer routed expert format (NVFP4 or compressed-tensors INT4/INT5).
    const SafetensorsModel& exp_model =
        options.experts_model != nullptr ? *options.experts_model : model;
    const ExpertLayerLayout EL = ExpertLayerLayout::make(tp);
    std::array<kernels::ExpertQuant, kLayers> layer_quant{};
    std::array<std::uint64_t, kLayers> layer_off{};
    std::uint64_t cur_exp_off = 0;
    bool has_nvfp4_layers     = false;
    bool has_int_layers       = false;
    std::uint64_t max_ct_stage = 0;
    for (int l = 0; l < kLayers; ++l) {
        const std::string lpfx = hfp + "layers." + std::to_string(l) + ".mlp.experts.";
        layer_quant[std::size_t(l)] = detect_layer_expert_quant(exp_model, lpfx);
        layer_off[std::size_t(l)]   = cur_exp_off;
        if (layer_quant[std::size_t(l)] == kernels::ExpertQuant::Nvfp4) {
            has_nvfp4_layers = true;
            cur_exp_off += EL.total;
        } else {
            has_int_layers = true;
            const IntExpertLayerLayout IL =
                IntExpertLayerLayout::make(layer_quant[std::size_t(l)], tp);
            cur_exp_off += IL.total;
            const auto gp = exp_model.at(lpfx + "gate_up_proj_packed");
            const auto gs = exp_model.at(lpfx + "gate_up_proj_scale");
            const auto gz = exp_model.at(lpfx + "gate_up_proj_zero_point");
            const auto dp = exp_model.at(lpfx + "down_proj_packed");
            const auto ds = exp_model.at(lpfx + "down_proj_scale");
            const auto dz = exp_model.at(lpfx + "down_proj_zero_point");
            const std::uint64_t up_stage =
                align_up_u64(gp->bytes) + align_up_u64(gs->bytes) + align_up_u64(gz->bytes);
            const std::uint64_t dn_stage =
                align_up_u64(dp->bytes) + align_up_u64(ds->bytes) + align_up_u64(dz->bytes);
            max_ct_stage = std::max(max_ct_stage, std::max(up_stage, dn_stage));
        }
    }
    const ExpertLayerLayout MEL             = ExpertLayerLayout::make(mtp_tp);
    const std::uint64_t main_experts_bytes  = cur_exp_off;
    const std::uint64_t mtp_experts_off     = main_experts_bytes;
    const std::uint64_t total_experts_bytes = main_experts_bytes + (has_mtp ? MEL.total : 0u);

    // Allocate device buffers for dense weights and routed experts.
    w.dense_ = DeviceBuffer(align_up_u64(b.dense_cur));
    if (options.dense_bf16 && b.bf16_cur > 0) {
        w.bf16_ = DeviceBuffer(align_up_u64(b.bf16_cur));
    }
    w.experts_ = DeviceBuffer(total_experts_bytes);

    auto* d_base   = static_cast<std::uint8_t*>(w.dense_.p);
    auto* d16_base = static_cast<std::uint8_t*>(w.bf16_.p);

    // 1. Upload + quantize dense weights (chunked staging <= 160 MiB peak temp VRAM).
    constexpr std::int32_t kMaxChunkRows = 32768;
    constexpr std::size_t kStageElems =
        std::size_t(kMaxChunkRows) * std::size_t(kHidden);  // 128 MiB BF16
    DeviceBuffer d_stage;
    if (!options.dense_bf16) d_stage = DeviceBuffer(kStageElems * sizeof(__nv_bfloat16));
    PinnedHostBuffer h_stage(kStageElems * sizeof(__nv_bfloat16));
    std::vector<std::uint16_t> tmp_host;
    std::vector<float> tmp_f32;

    std::uint64_t bytes_read = 0;
    std::uint64_t h2d_bytes  = 0;

    for (const auto& it : plan) {
        if (it.kind == DenseKind::Fp8Row) {
            auto* dst   = static_cast<Fp8Weight*>(it.target_ptr);
            dst->codes  = options.dense_bf16 ? nullptr : (d_base + it.data_off);
            dst->scales = options.dense_bf16
                              ? nullptr
                              : reinterpret_cast<const __nv_bfloat16*>(d_base + it.scale_off);
            dst->bf16   = options.dense_bf16
                              ? reinterpret_cast<const __nv_bfloat16*>(d16_base + it.bf16_off)
                              : nullptr;
            dst->n = it.n;
            dst->k = it.k;

            const std::int64_t total_elems = std::int64_t(it.n) * it.k;
            tmp_host.resize(std::size_t(total_elems));
            read_bf16_concat(model, it.srcs, total_elems, tmp_host.data(), bytes_read);

            if (it.grup_permute) {
                // [4, H, 256] -> permute(1, 0, 2) -> [H, 4, 256] = [8192, 256]
                std::vector<std::uint16_t> perm(tmp_host.size());
                for (int s = 0; s < kStreams; ++s) {
                    for (int d = 0; d < kHidden; ++d) {
                        const std::size_t src_row = std::size_t(s) * kHidden + std::size_t(d);
                        const std::size_t dst_row = std::size_t(d) * kStreams + std::size_t(s);
                        std::memcpy(perm.data() + dst_row * kGrLowRank,
                                    tmp_host.data() + src_row * kGrLowRank,
                                    std::size_t(kGrLowRank) * sizeof(std::uint16_t));
                    }
                }
                tmp_host.swap(perm);
            }

            const std::int32_t chunk_rows =
                std::max<std::int32_t>(1, static_cast<std::int32_t>(kStageElems / std::size_t(it.k)));
            for (std::int32_t r0 = 0; r0 < it.n; r0 += chunk_rows) {
                const std::int32_t rows = std::min(chunk_rows, it.n - r0);
                const std::size_t nb =
                    std::size_t(rows) * std::size_t(it.k) * sizeof(std::uint16_t);
                std::memcpy(h_stage.data(), tmp_host.data() + std::size_t(r0) * std::size_t(it.k),
                            nb);
                if (options.dense_bf16) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        d16_base + it.bf16_off + std::size_t(r0) * std::size_t(it.k) * 2,
                        h_stage.data(), nb, cudaMemcpyHostToDevice, stream));
                    h2d_bytes += nb;
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(d_stage.p, h_stage.data(), nb,
                                               cudaMemcpyHostToDevice, stream));
                    h2d_bytes += nb;
                    kernels::quantize_bf16_to_fp8_row(
                        static_cast<const __nv_bfloat16*>(d_stage.p), rows, it.k,
                        d_base + it.data_off + std::size_t(r0) * std::size_t(it.k),
                        reinterpret_cast<__nv_bfloat16*>(d_base + it.scale_off) + r0, stream);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        } else if (it.kind == DenseKind::Bf16) {
            auto* dst = static_cast<Bf16Weight*>(it.target_ptr);
            dst->data = reinterpret_cast<const __nv_bfloat16*>(d_base + it.data_off);
            dst->n    = it.n;
            dst->k    = it.k;
            const std::int64_t elems = std::int64_t(it.n) * it.k;
            const std::size_t nb     = std::size_t(elems) * sizeof(std::uint16_t);
            tmp_host.resize(std::size_t(elems));
            read_bf16_concat(model, it.srcs, elems, tmp_host.data(), bytes_read);
            CUDA_CHECK(cudaMemcpyAsync(d_base + it.data_off, tmp_host.data(), nb,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            h2d_bytes += nb;
        } else {
            auto* dst  = static_cast<F32Weight*>(it.target_ptr);
            dst->data  = reinterpret_cast<const float*>(d_base + it.data_off);
            dst->count = it.n;
            tmp_host.resize(std::size_t(it.n));
            read_bf16_concat(model, it.srcs, it.n, tmp_host.data(), bytes_read);
            tmp_f32.resize(std::size_t(it.n));
            const float bias = (it.kind == DenseKind::F32OnePlus) ? 1.0f : 0.0f;
            for (std::int32_t i = 0; i < it.n; ++i) {
                tmp_f32[std::size_t(i)] = bias + bf16_to_f32(tmp_host[std::size_t(i)]);
            }
            const std::size_t nb = std::size_t(it.n) * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(d_base + it.data_off, tmp_f32.data(), nb,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            h2d_bytes += nb;
        }
    }
    tmp_host.clear();
    tmp_host.shrink_to_fit();
    tmp_f32.clear();
    tmp_f32.shrink_to_fit();

    // 2. Token embedding: place in VRAM when >= 4 GiB headroom remains after dense + experts
    // (eliminates 4x/step PCIe gather latency on >= 32 GiB GPUs), else host-mapped pinned memory.
    {
        const auto ref = model.at(hfp + "embed_tokens.weight");
        const std::size_t expect_bytes =
            std::size_t(kVocab) * std::size_t(kHidden) * sizeof(__nv_bfloat16);
        if (ref->dtype != "BF16" || ref->bytes != expect_bytes) {
            throw std::runtime_error("weights: embed_tokens.weight shape/dtype mismatch");
        }
        std::size_t free_vram = 0, total_vram = 0;
        const bool can_vram = (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) &&
                              (free_vram >= expect_bytes + (4ull << 30));
        if (can_vram) {
            w.embed_dev_ = DeviceBuffer(expect_bytes);
            auto* d_emb  = static_cast<std::uint8_t*>(w.embed_dev_.p);
            const std::size_t chunk_bytes = kStageElems * sizeof(__nv_bfloat16);
            for (std::size_t off = 0; off < expect_bytes; off += chunk_bytes) {
                const std::size_t nb = std::min(chunk_bytes, expect_bytes - off);
                ref.file->read_range(ref->offset + off, nb, h_stage.data());
                CUDA_CHECK(cudaMemcpyAsync(d_emb + off, h_stage.data(), nb,
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                h2d_bytes += nb;
            }
            w.embedding_.host   = nullptr;
            w.embedding_.device = static_cast<const __nv_bfloat16*>(w.embed_dev_.p);
        } else {
            w.embed_ = HostRegion(expect_bytes);
            ref.file->read(*ref.tensor, w.embed_.data());
            if (!w.embed_.register_with_cuda()) {
                throw std::runtime_error("failed to register host embedding table with CUDA");
            }
            w.embedding_.host   = reinterpret_cast<const __nv_bfloat16*>(w.embed_.data());
            w.embedding_.device = static_cast<const __nv_bfloat16*>(w.embed_.device_ptr());
        }
        w.embedding_.rows = kVocab;
        w.embedding_.cols = kHidden;
        bytes_read += expect_bytes;
    }

    // 3. Load 40 main layers' routed experts (NVFP4 or compressed-tensors INT4/INT5,
    //    sharding intermediate dimension by `tp` across ranks).
    {
        std::optional<PinnedHostBuffer> layer_host;
        if (has_nvfp4_layers) layer_host.emplace(EL.total);
        auto* h_layer = layer_host ? static_cast<std::uint8_t*>(layer_host->data()) : nullptr;
        std::optional<PinnedHostBuffer> ct_host;
        std::optional<DeviceBuffer> ct_dev;
        if (has_int_layers) {
            ct_host.emplace(max_ct_stage);
            ct_dev.emplace(max_ct_stage);
        }
        auto* h_ct_stage = ct_host ? static_cast<std::uint8_t*>(ct_host->data()) : nullptr;
        auto* d_ct_stage = ct_dev ? static_cast<std::uint8_t*>(ct_dev->p) : nullptr;
        auto* d_exps       = static_cast<std::uint8_t*>(w.experts_.p);
        const int nthreads = std::clamp(options.read_threads, 1, 16);

        const std::int32_t li                 = EL.local_inter;  // 512 or 256
        constexpr std::uint64_t kGateCodeRow  = kHidden / 2;     // 1024 B
        constexpr std::uint64_t kGateScaleRow = kHidden / 16;    // 128 B
        const std::uint64_t full_gate_c       = std::uint64_t(kExpertInter) * kGateCodeRow;
        const std::uint64_t full_gate_s       = std::uint64_t(kExpertInter) * kGateScaleRow;
        const std::uint64_t loc_gate_c        = std::uint64_t(li) * kGateCodeRow;
        const std::uint64_t loc_gate_s        = std::uint64_t(li) * kGateScaleRow;
        const std::uint64_t w13_code_exp      = 2 * loc_gate_c;
        const std::uint64_t w13_scale_exp     = 2 * loc_gate_s;

        const std::uint64_t full_w2_c_row = kExpertInter / 2;   // 256 B
        const std::uint64_t full_w2_s_row = kExpertInter / 16;  // 32 B
        const std::uint64_t loc_w2_c_row  = std::uint64_t(li / 2);
        const std::uint64_t loc_w2_s_row  = std::uint64_t(li / 16);
        const std::uint64_t full_w2_c     = std::uint64_t(kHidden) * full_w2_c_row;
        const std::uint64_t full_w2_s     = std::uint64_t(kHidden) * full_w2_s_row;
        const std::uint64_t loc_w2_c      = std::uint64_t(kHidden) * loc_w2_c_row;
        const std::uint64_t loc_w2_s      = std::uint64_t(kHidden) * loc_w2_s_row;

        for (int l = 0; l < kLayers; ++l) {
            const std::string lpfx    = hfp + "layers." + std::to_string(l) + ".mlp.experts.";
            const auto q              = layer_quant[std::size_t(l)];
            std::uint8_t* d_layer     = d_exps + layer_off[std::size_t(l)];

            if (q != kernels::ExpertQuant::Nvfp4) {
                const IntExpertLayerLayout IL = IntExpertLayerLayout::make(q, tp);
                auto load_and_repack = [&](const std::string& stem, std::int32_t N_full,
                                           std::int32_t K_full, bool is_gate_up,
                                           std::uint8_t* dst_lo4, std::uint32_t* dst_hi1,
                                           __nv_bfloat16* dst_scale, std::uint8_t* dst_zp) {
                    const auto r_p = exp_model.at(lpfx + stem + "_packed");
                    const auto r_s = exp_model.at(lpfx + stem + "_scale");
                    const auto r_z = exp_model.at(lpfx + stem + "_zero_point");
                    const std::uint64_t off_p = 0;
                    const std::uint64_t off_s = align_up_u64(r_p->bytes);
                    const std::uint64_t off_z = off_s + align_up_u64(r_s->bytes);
                    const std::uint64_t total = off_z + r_z->bytes;

                    read_tensor_parallel(r_p, h_ct_stage + off_p, nthreads, bytes_read);
                    read_tensor_parallel(r_s, h_ct_stage + off_s, nthreads, bytes_read);
                    read_tensor_parallel(r_z, h_ct_stage + off_z, nthreads, bytes_read);
                    CUDA_CHECK(cudaMemcpyAsync(d_ct_stage, h_ct_stage, total,
                                               cudaMemcpyHostToDevice, stream));
                    h2d_bytes += total;

                    kernels::repack_ct_int_experts(
                        reinterpret_cast<const std::uint32_t*>(d_ct_stage + off_p),
                        reinterpret_cast<const __nv_bfloat16*>(d_ct_stage + off_s),
                        reinterpret_cast<const std::uint32_t*>(d_ct_stage + off_z),
                        kExperts, N_full, K_full, IL.bits, IL.group_size, is_gate_up, tp, rank,
                        dst_lo4, dst_hi1, dst_scale, dst_zp, stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                };

                // w13: [E, 2*512, 2048] -> TP rank takes gate/up rows [rank*li .. (rank+1)*li)
                load_and_repack(
                    "gate_up_proj", 2 * kExpertInter, kHidden, /*is_gate_up=*/true,
                    d_layer + IL.off_w13_lo4,
                    IL.bits == 5 ? reinterpret_cast<std::uint32_t*>(d_layer + IL.off_w13_hi1)
                                 : nullptr,
                    reinterpret_cast<__nv_bfloat16*>(d_layer + IL.off_w13_scale),
                    d_layer + IL.off_w13_zp);

                // w2: [E, 2048, 512] -> TP rank takes K columns [rank*li .. (rank+1)*li)
                load_and_repack(
                    "down_proj", kHidden, kExpertInter, /*is_gate_up=*/false,
                    d_layer + IL.off_w2_lo4,
                    IL.bits == 5 ? reinterpret_cast<std::uint32_t*>(d_layer + IL.off_w2_hi1)
                                 : nullptr,
                    reinterpret_cast<__nv_bfloat16*>(d_layer + IL.off_w2_scale),
                    d_layer + IL.off_w2_zp);

                w.layers_[std::size_t(l)].experts =
                    kernels::ExpertWeights::from_int(q, bind_int_experts(d_layer, IL));
                continue;
            }

            std::atomic<int> next_e{0};
            std::atomic<std::uint64_t> layer_read{0};
            std::atomic<bool> w13_all_normal{true};
            std::atomic<bool> w2_all_normal{true};
            std::exception_ptr err;
            std::mutex err_mu;

            auto scan_normal_e4m3 = [](const std::uint8_t* data, std::uint64_t n) -> bool {
                for (std::uint64_t i = 0; i < n; ++i) {
                    const std::uint8_t b = data[i];
                    if (b < 0x08u || b > 0x7Eu) return false;
                }
                return true;
            };

            auto* h_w13_c  = h_layer + EL.off_w13_codes;
            auto* h_w13_s  = h_layer + EL.off_w13_scales;
            auto* h_w13_gf = reinterpret_cast<float*>(h_layer + EL.off_w13_gate_f);
            auto* h_w13_uf = reinterpret_cast<float*>(h_layer + EL.off_w13_up_f);
            auto* h_w2_c   = h_layer + EL.off_w2_codes;
            auto* h_w2_s   = h_layer + EL.off_w2_scales;
            auto* h_w2_f   = reinterpret_cast<float*>(h_layer + EL.off_w2_f);

            auto worker = [&] {
                std::vector<std::uint8_t> gc(loc_gate_c), uc(loc_gate_c);
                std::vector<std::uint8_t> gs(loc_gate_s), us(loc_gate_s);
                std::vector<std::uint8_t> w2c_full(tp > 1 ? full_w2_c : 0);
                std::vector<std::uint8_t> w2s_full(tp > 1 ? full_w2_s : 0);
                std::uint64_t local_bytes = 0;
                try {
                    while (true) {
                        const int e = next_e.fetch_add(1, std::memory_order_relaxed);
                        if (e >= kExperts) break;
                        const std::string ep = lpfx + std::to_string(e) + ".";
                        read_u8_range(exp_model, ep + "gate_proj.weight", full_gate_c,
                                      std::uint64_t(rank) * loc_gate_c, loc_gate_c, gc.data(),
                                      local_bytes);
                        read_u8_range(exp_model, ep + "up_proj.weight", full_gate_c,
                                      std::uint64_t(rank) * loc_gate_c, loc_gate_c, uc.data(),
                                      local_bytes);
                        read_u8_range(exp_model, ep + "gate_proj.weight_scale", full_gate_s,
                                      std::uint64_t(rank) * loc_gate_s, loc_gate_s, gs.data(),
                                      local_bytes);
                        read_u8_range(exp_model, ep + "up_proj.weight_scale", full_gate_s,
                                      std::uint64_t(rank) * loc_gate_s, loc_gate_s, us.data(),
                                      local_bytes);
                        h_w13_gf[e] =
                            read_scalar_f32(exp_model, ep + "gate_proj.weight_scale_2", local_bytes);
                        h_w13_uf[e] =
                            read_scalar_f32(exp_model, ep + "up_proj.weight_scale_2", local_bytes);

                        // Interleave gate row i -> 2i, up row i -> 2i+1.
                        std::uint8_t* c_dst = h_w13_c + std::uint64_t(e) * w13_code_exp;
                        if (w13_all_normal.load(std::memory_order_relaxed)) {
                            if (!scan_normal_e4m3(gs.data(), loc_gate_s) ||
                                !scan_normal_e4m3(us.data(), loc_gate_s)) {
                                w13_all_normal.store(false, std::memory_order_relaxed);
                            }
                        }
                        std::uint8_t* s_dst = h_w13_s + std::uint64_t(e) * w13_scale_exp;
                        for (int r = 0; r < li; ++r) {
                            std::memcpy(c_dst + std::uint64_t(2 * r) * kGateCodeRow,
                                        gc.data() + std::uint64_t(r) * kGateCodeRow, kGateCodeRow);
                            std::memcpy(c_dst + std::uint64_t(2 * r + 1) * kGateCodeRow,
                                        uc.data() + std::uint64_t(r) * kGateCodeRow, kGateCodeRow);
                            std::memcpy(s_dst + std::uint64_t(2 * r) * kGateScaleRow,
                                        gs.data() + std::uint64_t(r) * kGateScaleRow,
                                        kGateScaleRow);
                            std::memcpy(s_dst + std::uint64_t(2 * r + 1) * kGateScaleRow,
                                        us.data() + std::uint64_t(r) * kGateScaleRow,
                                        kGateScaleRow);
                        }

                        if (tp == 1) {
                            read_u8_range(exp_model, ep + "down_proj.weight", full_w2_c, 0,
                                          full_w2_c, h_w2_c + std::uint64_t(e) * loc_w2_c,
                                          local_bytes);
                            read_u8_range(exp_model, ep + "down_proj.weight_scale", full_w2_s, 0,
                                          full_w2_s, h_w2_s + std::uint64_t(e) * loc_w2_s,
                                          local_bytes);
                        } else {
                            read_u8_range(exp_model, ep + "down_proj.weight", full_w2_c, 0,
                                          full_w2_c, w2c_full.data(), local_bytes);
                            read_u8_range(exp_model, ep + "down_proj.weight_scale", full_w2_s, 0,
                                          full_w2_s, w2s_full.data(), local_bytes);
                            std::uint8_t* dc = h_w2_c + std::uint64_t(e) * loc_w2_c;
                            std::uint8_t* ds = h_w2_s + std::uint64_t(e) * loc_w2_s;
                            for (int row = 0; row < kHidden; ++row) {
                                std::memcpy(dc + std::uint64_t(row) * loc_w2_c_row,
                                            w2c_full.data() + std::uint64_t(row) * full_w2_c_row +
                                                std::uint64_t(rank) * loc_w2_c_row,
                                            loc_w2_c_row);
                                std::memcpy(ds + std::uint64_t(row) * loc_w2_s_row,
                                            w2s_full.data() + std::uint64_t(row) * full_w2_s_row +
                                                std::uint64_t(rank) * loc_w2_s_row,
                                            loc_w2_s_row);
                            }
                        }
                        if (w2_all_normal.load(std::memory_order_relaxed)) {
                            if (!scan_normal_e4m3(h_w2_s + std::uint64_t(e) * loc_w2_s, loc_w2_s)) {
                                w2_all_normal.store(false, std::memory_order_relaxed);
                            }
                        }
                        h_w2_f[e] =
                            read_scalar_f32(exp_model, ep + "down_proj.weight_scale_2", local_bytes);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!err) err = std::current_exception();
                }
                layer_read.fetch_add(local_bytes, std::memory_order_relaxed);
            };
            std::vector<std::thread> pool;
            pool.reserve(std::size_t(nthreads));
            for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker);
            for (auto& th : pool) th.join();
            if (err) std::rethrow_exception(err);

            CUDA_CHECK(
                cudaMemcpyAsync(d_layer, h_layer, EL.total, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            auto bound = bind_experts(d_layer, EL);
            bound.w13_all_normal_scales = w13_all_normal.load(std::memory_order_relaxed);
            bound.w2_all_normal_scales  = w2_all_normal.load(std::memory_order_relaxed);
            w.layers_[std::size_t(l)].experts = kernels::ExpertWeights::from_nvfp4(bound);
            bytes_read += layer_read.load();
            h2d_bytes += EL.total;
        }
    }

    // 4. Quantize MTP's 256 experts to NVFP4 on GPU (supports both fused BF16 gate_up_proj/down_proj
    // and per-expert FP8-E4M3 block-128 weight + weight_scale_inv checkpoints, for TP1 and TP2).
    if (has_mtp) {
        if (d_stage.p == nullptr) d_stage = DeviceBuffer(kStageElems * sizeof(__nv_bfloat16));
        auto* d_mtp = static_cast<std::uint8_t*>(w.experts_.p) + mtp_experts_off;
        const std::int32_t li = MEL.local_inter;
        if (model.contains("mtp.layers.0.mlp.experts.gate_up_proj")) {
            constexpr int kBatch = 32;
            {
                const auto ref = model.at("mtp.layers.0.mlp.experts.gate_up_proj");
                const std::uint64_t full_exp_bytes =
                    std::uint64_t(2 * kExpertInter) * kHidden * sizeof(__nv_bfloat16);
                const std::uint64_t loc_exp_bytes =
                    std::uint64_t(2 * li) * kHidden * sizeof(__nv_bfloat16);
                if (ref->dtype != "BF16" || ref->bytes != std::uint64_t(kExperts) * full_exp_bytes) {
                    throw std::runtime_error("weights: mtp gate_up_proj shape/dtype mismatch");
                }
                std::vector<std::uint8_t> tmp_batch(mtp_tp > 1 ? std::size_t(kBatch) * full_exp_bytes
                                                               : 0);
                for (int e0 = 0; e0 < kExperts; e0 += kBatch) {
                    const int cnt           = std::min(kBatch, kExperts - e0);
                    const std::uint64_t rnb = std::uint64_t(cnt) * full_exp_bytes;
                    const std::uint64_t wnb = std::uint64_t(cnt) * loc_exp_bytes;
                    if (mtp_tp == 1) {
                        ref.file->read_range(ref->offset + std::uint64_t(e0) * full_exp_bytes, rnb,
                                             h_stage.data());
                    } else {
                        ref.file->read_range(ref->offset + std::uint64_t(e0) * full_exp_bytes, rnb,
                                             tmp_batch.data());
                        const std::uint64_t half_gate =
                            std::uint64_t(li) * kHidden * sizeof(__nv_bfloat16);
                        const std::uint64_t full_gate =
                            std::uint64_t(kExpertInter) * kHidden * sizeof(__nv_bfloat16);
                        auto* dst = static_cast<std::uint8_t*>(h_stage.data());
                        for (int i = 0; i < cnt; ++i) {
                            const std::uint8_t* src =
                                tmp_batch.data() + std::uint64_t(i) * full_exp_bytes;
                            std::uint8_t* out = dst + std::uint64_t(i) * loc_exp_bytes;
                            std::memcpy(out, src + std::uint64_t(mtp_rank) * half_gate, half_gate);
                            std::memcpy(out + half_gate,
                                        src + full_gate + std::uint64_t(mtp_rank) * half_gate,
                                        half_gate);
                        }
                    }
                    CUDA_CHECK(cudaMemcpyAsync(d_stage.p, h_stage.data(), wnb,
                                               cudaMemcpyHostToDevice, stream));
                    kernels::quantize_bf16_to_nvfp4_experts(
                        static_cast<const __nv_bfloat16*>(d_stage.p), cnt, 2 * li, kHidden,
                        /*interleave_gate_up=*/true,
                        d_mtp + MEL.off_w13_codes +
                            std::uint64_t(e0) * std::uint64_t(2 * li) * (kHidden / 2),
                        d_mtp + MEL.off_w13_scales +
                            std::uint64_t(e0) * std::uint64_t(2 * li) * (kHidden / 16),
                        reinterpret_cast<float*>(d_mtp + MEL.off_w13_gate_f) + e0, stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    bytes_read += rnb;
                    h2d_bytes += wnb;
                }
                CUDA_CHECK(cudaMemcpyAsync(d_mtp + MEL.off_w13_up_f, d_mtp + MEL.off_w13_gate_f,
                                           std::size_t(kExperts) * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
            }
            {
                const auto ref = model.at("mtp.layers.0.mlp.experts.down_proj");
                const std::uint64_t full_exp_bytes =
                    std::uint64_t(kHidden) * kExpertInter * sizeof(__nv_bfloat16);
                const std::uint64_t loc_exp_bytes =
                    std::uint64_t(kHidden) * std::uint64_t(li) * sizeof(__nv_bfloat16);
                if (ref->dtype != "BF16" || ref->bytes != std::uint64_t(kExperts) * full_exp_bytes) {
                    throw std::runtime_error("weights: mtp down_proj shape/dtype mismatch");
                }
                std::vector<std::uint8_t> tmp_batch(mtp_tp > 1 ? std::size_t(kBatch) * full_exp_bytes
                                                               : 0);
                for (int e0 = 0; e0 < kExperts; e0 += kBatch) {
                    const int cnt           = std::min(kBatch, kExperts - e0);
                    const std::uint64_t rnb = std::uint64_t(cnt) * full_exp_bytes;
                    const std::uint64_t wnb = std::uint64_t(cnt) * loc_exp_bytes;
                    if (mtp_tp == 1) {
                        ref.file->read_range(ref->offset + std::uint64_t(e0) * full_exp_bytes, rnb,
                                             h_stage.data());
                    } else {
                        ref.file->read_range(ref->offset + std::uint64_t(e0) * full_exp_bytes, rnb,
                                             tmp_batch.data());
                        const std::uint64_t full_row = kExpertInter * sizeof(__nv_bfloat16);
                        const std::uint64_t loc_row  = std::uint64_t(li) * sizeof(__nv_bfloat16);
                        auto* dst                    = static_cast<std::uint8_t*>(h_stage.data());
                        for (int i = 0; i < cnt; ++i) {
                            const std::uint8_t* src =
                                tmp_batch.data() + std::uint64_t(i) * full_exp_bytes;
                            std::uint8_t* out = dst + std::uint64_t(i) * loc_exp_bytes;
                            for (int row = 0; row < kHidden; ++row) {
                                std::memcpy(out + std::uint64_t(row) * loc_row,
                                            src + std::uint64_t(row) * full_row +
                                                std::uint64_t(mtp_rank) * loc_row,
                                            loc_row);
                            }
                        }
                    }
                    CUDA_CHECK(cudaMemcpyAsync(d_stage.p, h_stage.data(), wnb,
                                               cudaMemcpyHostToDevice, stream));
                    kernels::quantize_bf16_to_nvfp4_experts(
                        static_cast<const __nv_bfloat16*>(d_stage.p), cnt, kHidden, li,
                        /*interleave_gate_up=*/false,
                        d_mtp + MEL.off_w2_codes +
                            std::uint64_t(e0) * kHidden * std::uint64_t(li / 2),
                        d_mtp + MEL.off_w2_scales +
                            std::uint64_t(e0) * kHidden * std::uint64_t(li / 16),
                        reinterpret_cast<float*>(d_mtp + MEL.off_w2_f) + e0, stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    bytes_read += rnb;
                    h2d_bytes += wnb;
                }
            }
        } else if (model.contains("mtp.layers.0.mlp.experts.0.gate_proj.weight")) {
            const int nthreads = std::clamp(options.read_threads, 1, 16);
            auto quant_mtp_fp8 = [&](const char* proj, std::int32_t full_n, std::int32_t full_k,
                                     bool shard_rows, std::int32_t dst_stride, std::int32_t dst_off,
                                     std::uint8_t* dst_codes, std::uint8_t* dst_scales,
                                     float* dst_factors) {
                constexpr int kBatch              = 64;
                const std::int32_t n              = shard_rows ? full_n / mtp_tp : full_n;
                const std::int32_t k              = shard_rows ? full_k : full_k / mtp_tp;
                const std::uint64_t full_code_exp = std::uint64_t(full_n) * std::uint64_t(full_k);
                const std::uint64_t loc_code_exp  = std::uint64_t(n) * std::uint64_t(k);
                const std::uint64_t full_sn       = std::uint64_t(full_n / 128);
                const std::uint64_t full_sk       = std::uint64_t(full_k / 128);
                const std::uint64_t loc_sn        = std::uint64_t(n / 128);
                const std::uint64_t loc_sk        = std::uint64_t(k / 128);
                const std::uint64_t full_scale_exp = full_sn * full_sk * sizeof(float);
                const std::uint64_t loc_scale_exp  = loc_sn * loc_sk * sizeof(float);
                const std::uint64_t dst_n         = std::uint64_t(n) * std::uint64_t(dst_stride);
                const std::uint64_t dst_code_exp  = dst_n * std::uint64_t(k / 2);
                const std::uint64_t dst_scale_exp = dst_n * std::uint64_t(k / 16);
                auto* h_base                      = static_cast<std::uint8_t*>(h_stage.data());
                auto* d_base_stg                  = static_cast<std::uint8_t*>(d_stage.p);

                for (int e0 = 0; e0 < kExperts; e0 += kBatch) {
                    const int cnt                 = std::min(kBatch, kExperts - e0);
                    const std::uint64_t codes_nb  = std::uint64_t(cnt) * loc_code_exp;
                    const std::uint64_t scale_off = align_up_u64(codes_nb);
                    const std::uint64_t total_nb  = scale_off + std::uint64_t(cnt) * loc_scale_exp;

                    std::atomic<int> next_i{0};
                    std::atomic<std::uint64_t> batch_read{0};
                    std::exception_ptr err;
                    std::mutex err_mu;
                    auto worker = [&] {
                        std::vector<std::uint8_t> tmp_c(mtp_tp > 1 && !shard_rows ? full_code_exp : 0);
                        std::vector<float> tmp_s(mtp_tp > 1 && !shard_rows ? full_sn * full_sk : 0);
                        std::uint64_t local_bytes = 0;
                        try {
                            while (true) {
                                const int i = next_i.fetch_add(1, std::memory_order_relaxed);
                                if (i >= cnt) break;
                                const std::string pfx = "mtp.layers.0.mlp.experts." +
                                                        std::to_string(e0 + i) + "." + proj + ".";
                                const auto wref = model.at(pfx + "weight");
                                if (wref->dtype != "F8_E4M3" || wref->bytes != full_code_exp) {
                                    throw std::runtime_error("weights: unexpected MTP FP8 tensor " +
                                                             pfx + "weight");
                                }
                                const auto sref = model.at(pfx + "weight_scale_inv");
                                if (sref->dtype != "F32" || sref->bytes != full_scale_exp) {
                                    throw std::runtime_error("weights: unexpected MTP FP8 scale " +
                                                             pfx + "weight_scale_inv");
                                }
                                std::uint8_t* cdst = h_base + std::uint64_t(i) * loc_code_exp;
                                auto* sdst         = reinterpret_cast<float*>(
                                    h_base + scale_off + std::uint64_t(i) * loc_scale_exp);
                                if (mtp_tp == 1) {
                                    wref.file->read(*wref.tensor, cdst);
                                    sref.file->read(*sref.tensor, sdst);
                                    local_bytes += wref->bytes + sref->bytes;
                                } else if (shard_rows) {
                                    wref.file->read_range(
                                        wref->offset + std::uint64_t(mtp_rank) * loc_code_exp,
                                        loc_code_exp, cdst);
                                    sref.file->read_range(
                                        sref->offset + std::uint64_t(mtp_rank) * loc_scale_exp,
                                        loc_scale_exp, sdst);
                                    local_bytes += loc_code_exp + loc_scale_exp;
                                } else {
                                    wref.file->read(*wref.tensor, tmp_c.data());
                                    sref.file->read(*sref.tensor, tmp_s.data());
                                    local_bytes += wref->bytes + sref->bytes;
                                    for (std::int32_t r = 0; r < full_n; ++r) {
                                        std::memcpy(cdst + std::uint64_t(r) * std::uint64_t(k),
                                                    tmp_c.data() +
                                                        std::uint64_t(r) * std::uint64_t(full_k) +
                                                        std::uint64_t(mtp_rank) * std::uint64_t(k),
                                                    std::size_t(k));
                                    }
                                    for (std::uint64_t sr = 0; sr < full_sn; ++sr) {
                                        std::memcpy(sdst + sr * loc_sk,
                                                    tmp_s.data() + sr * full_sk +
                                                        std::uint64_t(mtp_rank) * loc_sk,
                                                    loc_sk * sizeof(float));
                                    }
                                }
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            if (!err) err = std::current_exception();
                        }
                        batch_read.fetch_add(local_bytes, std::memory_order_relaxed);
                    };
                    std::vector<std::thread> pool;
                    pool.reserve(std::size_t(nthreads));
                    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker);
                    for (auto& th : pool) th.join();
                    if (err) std::rethrow_exception(err);

                    CUDA_CHECK(cudaMemcpyAsync(d_base_stg, h_base, total_nb, cudaMemcpyHostToDevice,
                                               stream));
                    kernels::quantize_fp8_block128_to_nvfp4_experts(
                        d_base_stg, reinterpret_cast<const float*>(d_base_stg + scale_off), cnt, n,
                        k, dst_stride, dst_off, dst_codes + std::uint64_t(e0) * dst_code_exp,
                        dst_scales + std::uint64_t(e0) * dst_scale_exp, dst_factors + e0, stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    bytes_read += batch_read.load();
                    h2d_bytes += total_nb;
                }
            };
            quant_mtp_fp8("gate_proj", kExpertInter, kHidden, /*shard_rows=*/true, 2, 0,
                          d_mtp + MEL.off_w13_codes, d_mtp + MEL.off_w13_scales,
                          reinterpret_cast<float*>(d_mtp + MEL.off_w13_gate_f));
            quant_mtp_fp8("up_proj", kExpertInter, kHidden, /*shard_rows=*/true, 2, 1,
                          d_mtp + MEL.off_w13_codes, d_mtp + MEL.off_w13_scales,
                          reinterpret_cast<float*>(d_mtp + MEL.off_w13_up_f));
            quant_mtp_fp8("down_proj", kHidden, kExpertInter, /*shard_rows=*/false, 1, 0,
                          d_mtp + MEL.off_w2_codes, d_mtp + MEL.off_w2_scales,
                          reinterpret_cast<float*>(d_mtp + MEL.off_w2_f));
        } else {
            throw std::runtime_error(
                "weights: unsupported MTP expert layout (expected fused BF16 or per-expert FP8)");
        }
        w.mtp_.experts = kernels::ExpertWeights::from_nvfp4(bind_experts(d_mtp, MEL));
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    w.stats_.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    w.stats_.bytes_read   = bytes_read;
    w.stats_.h2d_bytes    = h2d_bytes;
    w.stats_.dense_vram   = w.dense_.bytes + w.bf16_.bytes;
    w.stats_.experts_vram = main_experts_bytes;
    w.stats_.mtp_vram     = has_mtp ? MEL.total : 0;

    spdlog::info(
        "loaded Qwen4-35B-A3B (tp={} rank={}) in {:.2f}s: dense {:.2f} GiB, experts {:.2f} GiB, "
        "mtp {:.2f} GiB, embed {:.2f} GiB ({})",
        tp, rank, w.stats_.load_seconds, double(w.stats_.dense_vram) / double(1ull << 30),
        double(w.stats_.experts_vram) / double(1ull << 30),
        double(w.stats_.mtp_vram) / double(1ull << 30),
        double(w.embed_dev_.bytes ? w.embed_dev_.bytes : w.embed_.size()) / double(1ull << 30),
        w.embed_dev_.bytes ? "vram" : "host");
    return w;
}

void ModelWeights::build_draft_head(const std::vector<std::int32_t>& vocab, cudaStream_t stream,
                                    const Fp8Weight* lm_head_peer, bool peer_is_lo) {
    if (vocab.empty()) return;
    const std::int32_t rows = static_cast<std::int32_t>(vocab.size());
    const Fp8Weight* lo     = (lm_head_peer && peer_is_lo) ? lm_head_peer : &lm_head_;
    const Fp8Weight* hi     = (lm_head_peer && peer_is_lo) ? &lm_head_ : lm_head_peer;
    const bool has_fp8      = lo->codes != nullptr && (!hi || hi->codes != nullptr);
    const bool has_bf16     = lo->bf16 != nullptr && (!hi || hi->bf16 != nullptr);
    const std::uint64_t cb  = has_fp8 ? align_up_u64(std::uint64_t(rows) * std::uint64_t(kHidden)) : 0;
    const std::uint64_t sb  = has_fp8 ? align_up_u64(std::uint64_t(rows) * sizeof(__nv_bfloat16)) : 0;
    const std::uint64_t vb  = align_up_u64(std::uint64_t(rows) * sizeof(std::int32_t));
    const std::uint64_t bb =
        has_bf16 ? align_up_u64(std::uint64_t(rows) * std::uint64_t(kHidden) * sizeof(__nv_bfloat16))
                 : 0;
    draft_       = DeviceBuffer(cb + sb + vb + bb);
    auto* base   = static_cast<std::uint8_t*>(draft_.p);
    auto* codes  = has_fp8 ? base : nullptr;
    auto* scales = has_fp8 ? reinterpret_cast<__nv_bfloat16*>(base + cb) : nullptr;
    auto* d_voc  = reinterpret_cast<std::int32_t*>(base + cb + sb);
    auto* bf16_p = has_bf16 ? reinterpret_cast<__nv_bfloat16*>(base + cb + sb + vb) : nullptr;
    CUDA_CHECK(cudaMemcpyAsync(d_voc, vocab.data(), std::size_t(rows) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
    if (has_fp8) {
        gather_fp8_rows(lo->codes, lo->scales, d_voc, rows, kHidden, codes, scales, stream,
                        hi ? hi->codes : nullptr, hi ? hi->scales : nullptr, lo->n);
    }
    if (has_bf16) {
        gather_bf16_rows(lo->bf16, d_voc, rows, kHidden, bf16_p, stream, hi ? hi->bf16 : nullptr,
                         lo->n);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    draft_head_  = {codes, scales, bf16_p, rows, kHidden};
    draft_vocab_ = d_voc;
}

}  // namespace qwengine::model
