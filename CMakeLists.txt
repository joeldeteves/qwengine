# Modified for qwengine from cinference:CMakeLists.txt @ 383e5db. See NOTICE.
cmake_minimum_required(VERSION 3.28)

# Default to sm_120a (RTX 5090), but also support Ampere (80, 86), Ada (89), and Hopper (90a).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120a CACHE STRING "CUDA architectures to build")
endif()
set(_qwengine_min_arch 999)
foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
  if(NOT _arch MATCHES "^(80|86|89|90|90a|100|100a|120|120a)$")
    message(FATAL_ERROR
      "qwengine supports CMAKE_CUDA_ARCHITECTURES in {80,86,89,90,90a,100,100a,120,120a}; got "
      "'${_arch}'")
  endif()
  string(REGEX REPLACE "[^0-9]" "" _arch_num "${_arch}")
  if(_arch_num LESS _qwengine_min_arch)
    set(_qwengine_min_arch "${_arch_num}")
  endif()
endforeach()
set(QWENGINE_MIN_ARCH "${_qwengine_min_arch}" CACHE INTERNAL "Minimum target CUDA SM architecture")
add_compile_definitions(QWENGINE_MIN_ARCH=${QWENGINE_MIN_ARCH})

project(qwengine LANGUAGES C CXX CUDA)

option(QWENGINE_BUILD_TESTS "Build qwengine tests" OFF)
option(QWENGINE_BUILD_BENCH "Build qwengine-bench" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS qwengine_link=1)
  set(CMAKE_JOB_POOL_LINK qwengine_link)
endif()

include(cmake/Dependencies.cmake)

add_subdirectory(src)
add_subdirectory(apps)
if(QWENGINE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
