// [1280,2048] BF16-store projection (TP2 DFlash2 fused qkv_proj).
#include "kernels/linear/fp8/shapes/k2048_store.cuh"
namespace qwengine::kernels::detail {
const Fp8ShapeEntry kFp8N1280K2048{1280, 2048, k2048_store::kKind, k2048_store::launch_a16<1280, true>,
                                   k2048_store::launch_a8<1280, 128>, kFp8AutoNeverA8};
} // namespace qwengine::kernels::detail
