# Gated-residual stream norm + inject (see gr.h).
add_library(qwengine_kernels_gr STATIC gr.cu)
qwengine_cuda_target(qwengine_kernels_gr)
qwengine_internal_includes(qwengine_kernels_gr)
target_link_libraries(qwengine_kernels_gr PUBLIC qwengine_core qwengine_kernels_linear)
