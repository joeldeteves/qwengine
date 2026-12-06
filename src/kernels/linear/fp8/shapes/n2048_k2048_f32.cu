// [2048,2048] FP32-store projection (TP2 gdn.out / qsa.o partial output before P2P AR+GR).
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<2048, 2048>;
constexpr auto kKind = LinearEpilogue::StoreF32;
using Gemv           = Fp8GemvSchedule<2, 4, 16, 1, Fp8CodeCache::Streaming, 2, 4, 2>;
using C2             = Fp8SimtSchedule<2, 4, 16, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                                       Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 2>;
using C4             = Fp8SimtSchedule<2, 4, 16, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                                       Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 2>;
using C8             = Fp8SimtSchedule<2, 4, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                                       Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 2>;
using Tile16         = Fp8A16KSplitSchedule<8, 16, 2>;

void launch_a16_tile(const Fp8Call& call) {
    if (call.tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv>(call);
    if (call.tokens <= 2) return launch_fp8_simt<Geometry, kKind, 2, C2>(call);
    if (call.tokens <= 4) return launch_fp8_simt<Geometry, kKind, 4, C4>(call);
#if defined(QWENGINE_MIN_ARCH) && QWENGINE_MIN_ARCH < 90
    if (call.tokens <= 8) return launch_fp8_reg_mma<Geometry, kKind, 8, 4>(call);
    return launch_fp8_reg_mma<Geometry, kKind, 16, 4>(call);
#else
    if (call.tokens <= 8) return launch_fp8_simt<Geometry, kKind, 8, C8>(call);
    return launch_fp8_ksplit<Geometry, kKind, 16, Tile16>(call);
#endif
}
} // namespace

const Fp8ShapeEntry kFp8N2048K2048F32{
    2048, 2048, kKind, launch_fp8_a16_narrow<Geometry, kKind, launch_a16_tile>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 128, Fp8A8DefaultSchedule>,
    kFp8AutoNeverA8};
} // namespace qwengine::kernels::detail
