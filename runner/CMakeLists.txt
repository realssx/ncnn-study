cmake_minimum_required(VERSION 3.15)
project(nninsight_runner LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Defaults match the local ncnn source/build layout; override with -D on other machines.
set(NCNN_ROOT "D:/tools/ncnn-src" CACHE PATH "ncnn source root")
set(NCNN_BUILD_DIR "${NCNN_ROOT}/build-vulkan" CACHE PATH "ncnn Vulkan-enabled build directory")

find_package(OpenMP REQUIRED)

add_executable(nninsight_runner nninsight_runner.cpp)
target_compile_definitions(nninsight_runner PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
target_include_directories(nninsight_runner PRIVATE
    "${NCNN_ROOT}/src"
    "${NCNN_BUILD_DIR}/src"
    "${NCNN_BUILD_DIR}/benchmark"
)
target_link_libraries(nninsight_runner PRIVATE
    "${NCNN_BUILD_DIR}/src/ncnn.lib"
    "${NCNN_BUILD_DIR}/glslang/SPIRV/SPIRV.lib"
    "${NCNN_BUILD_DIR}/glslang/glslang/glslang.lib"
    OpenMP::OpenMP_CXX
)
if(WIN32)
    target_compile_options(nninsight_runner PRIVATE /openmp)
endif()
