find_package(CURL QUIET)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(WEBP QUIET libwebp)
endif()

add_library(qwengine_vision_io STATIC
  media_acquire.cpp
  image_processor.cpp
  video_decoder.cpp
  prompt_expander.cpp
)
qwengine_internal_includes(qwengine_vision_io)
target_include_directories(qwengine_vision_io PUBLIC
  ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(qwengine_vision_io PUBLIC
  qwengine::json
  spdlog::spdlog
  Threads::Threads
)
if(CURL_FOUND)
  target_link_libraries(qwengine_vision_io PRIVATE CURL::libcurl)
  target_compile_definitions(qwengine_vision_io PRIVATE QWENGINE_HAVE_CURL=1)
endif()
if(WEBP_FOUND)
  target_include_directories(qwengine_vision_io PRIVATE ${WEBP_INCLUDE_DIRS})
  target_link_libraries(qwengine_vision_io PRIVATE ${WEBP_LIBRARIES})
  target_compile_definitions(qwengine_vision_io PRIVATE QWENGINE_HAVE_WEBP=1)
endif()
