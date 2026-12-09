add_library(qwengine_kernels_moe STATIC
  moe_decode.cu
  moe_prefill.cu
  moe_int_repack.cu
  moe_int_decode.cu
  moe_int_prefill.cu
)
qwengine_cuda_target(qwengine_kernels_moe)
qwengine_internal_includes(qwengine_kernels_moe)
target_link_libraries(qwengine_kernels_moe PUBLIC qwengine_core)
