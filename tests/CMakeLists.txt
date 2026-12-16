add_executable(test_nvfp4_moe test_nvfp4_moe.cu)
qwengine_internal_includes(test_nvfp4_moe)
target_link_libraries(test_nvfp4_moe PRIVATE
  qwengine_kernels_moe
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)
add_test(NAME nvfp4_moe COMMAND test_nvfp4_moe)

add_executable(test_int_moe test_int_moe.cu)
qwengine_internal_includes(test_int_moe)
target_link_libraries(test_int_moe PRIVATE
  qwengine_kernels_moe
  qwengine_core
  CUDA::cudart)
add_test(NAME int_moe COMMAND test_int_moe)

add_executable(test_ple_and_kernels test_ple_and_kernels.cu)
qwengine_internal_includes(test_ple_and_kernels)
target_link_libraries(test_ple_and_kernels PRIVATE
  qwengine_kernels_ple
  qwengine_kernels_gr
  qwengine_kernels_linear
  qwengine_io
  qwengine_core
  CUDA::cudart)
add_test(NAME ple_and_kernels COMMAND test_ple_and_kernels)

add_executable(test_text_and_spec test_text_and_spec.cpp)
qwengine_internal_includes(test_text_and_spec)
target_link_libraries(test_text_and_spec PRIVATE
  qwengine_text
  qwengine_speculation
  qwengine_serve_protocol)
add_test(NAME text_and_spec COMMAND test_text_and_spec)

add_executable(test_dflash2 test_dflash2.cu)
qwengine_internal_includes(test_dflash2)
target_link_libraries(test_dflash2 PRIVATE
  qwengine_kernels_dflash
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)
add_test(NAME dflash2 COMMAND test_dflash2)

add_executable(test_tp2 test_tp2.cu)
qwengine_internal_includes(test_tp2)
target_link_libraries(test_tp2 PRIVATE
  qwengine_model
  qwengine_kernels_comm
  qwengine_kernels_head
  qwengine_kernels_moe
  qwengine_kernels_gdn
  qwengine_kernels_qsa
  qwengine_core
  CUDA::cudart)
add_test(NAME tp2 COMMAND test_tp2)

add_executable(test_paged_parallel test_paged_parallel.cu)
qwengine_internal_includes(test_paged_parallel)
target_link_libraries(test_paged_parallel PRIVATE
  qwengine_engine
  qwengine_kernels_qsa
  qwengine_kernels_gdn
  qwengine_kernels_ple
  qwengine_kernels_dflash
  qwengine_kernels_head
  qwengine_core
  CUDA::cudart)
add_test(NAME paged_parallel COMMAND test_paged_parallel)

add_executable(test_vision test_vision.cu)
qwengine_internal_includes(test_vision)
target_link_libraries(test_vision PRIVATE
  qwengine_engine
  qwengine_model
  qwengine_vision_io
  qwengine_serve_protocol
  qwengine_kernels_vision
  qwengine_kernels_qsa
  qwengine_kernels_head
  qwengine_core
  CUDA::cudart
  CUDA::cublas)
add_test(NAME vision COMMAND test_vision)

add_executable(test_loop4hc test_loop4hc.cu)
qwengine_internal_includes(test_loop4hc)
target_link_libraries(test_loop4hc PRIVATE
  qwengine_model
  qwengine_kernels_loop4hc
  qwengine_kernels_gdn
  qwengine_kernels_qsa
  qwengine_core
  CUDA::cudart
  CUDA::cublas)
add_test(NAME loop4hc COMMAND test_loop4hc)

add_executable(test_hccascade test_hccascade.cu)
qwengine_internal_includes(test_hccascade)
target_link_libraries(test_hccascade PRIVATE
  qwengine_model
  qwengine_kernels_hccascade
  qwengine_core
  CUDA::cudart)
add_test(NAME hccascade COMMAND test_hccascade)

add_executable(test_tree_mtp test_tree_mtp.cu)
qwengine_internal_includes(test_tree_mtp)
target_link_libraries(test_tree_mtp PRIVATE
  qwengine_kernels_gdn
  qwengine_kernels_ple
  qwengine_kernels_qsa
  qwengine_kernels_head
  qwengine_core
  CUDA::cudart)
add_test(NAME tree_mtp COMMAND test_tree_mtp)

add_executable(test_ampere_prefill test_ampere_prefill.cu)
qwengine_internal_includes(test_ampere_prefill)
target_link_libraries(test_ampere_prefill PRIVATE
  qwengine_kernels_gdn
  qwengine_kernels_qsa
  qwengine_core
  CUDA::cudart)
add_test(NAME ampere_prefill COMMAND test_ampere_prefill)
