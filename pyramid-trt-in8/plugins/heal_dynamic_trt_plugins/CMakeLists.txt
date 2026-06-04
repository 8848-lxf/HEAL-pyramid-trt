cmake_minimum_required(VERSION 3.18)

project(heal_dynamic_trt_plugins LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED TRT_ROOT)
    if(DEFINED ENV{TRT_ROOT})
        set(TRT_ROOT $ENV{TRT_ROOT})
    else()
        set(TRT_ROOT "/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118")
    endif()
endif()

if(NOT CMAKE_CUDA_ARCHITECTURES)
    if(DEFINED ENV{CMAKE_CUDA_ARCHITECTURES})
        set(CMAKE_CUDA_ARCHITECTURES $ENV{CMAKE_CUDA_ARCHITECTURES})
    elseif(DEFINED ENV{CUDA_ARCHS})
        set(CMAKE_CUDA_ARCHITECTURES $ENV{CUDA_ARCHS})
    else()
        set(CMAKE_CUDA_ARCHITECTURES "89;90")
    endif()
endif()

find_package(CUDAToolkit REQUIRED)

find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS ${TRT_ROOT}/include
    REQUIRED)
find_library(TENSORRT_LIB nvinfer
    HINTS ${TRT_ROOT}/lib ${TRT_ROOT}/lib64 ${TRT_ROOT}/targets/x86_64-linux-gnu/lib
    REQUIRED)
find_library(TENSORRT_PLUGIN_LIB nvinfer_plugin
    HINTS ${TRT_ROOT}/lib ${TRT_ROOT}/lib64 ${TRT_ROOT}/targets/x86_64-linux-gnu/lib
    REQUIRED)

add_library(heal_dynamic_trt_plugins SHARED
    inverse3x3_plugin.cpp
    se3_inverse_plugin.cpp
    bev_pool_dynamic_plugin.cpp
    bev_pool_dynamic_kernel.cu
    bev_warp_dynamic_plugin.cpp
    bev_warp_dynamic_kernel.cu
    plugin_shared_entry.cpp)

target_include_directories(heal_dynamic_trt_plugins PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${TENSORRT_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS})

target_link_libraries(heal_dynamic_trt_plugins PRIVATE
    ${TENSORRT_LIB}
    ${TENSORRT_PLUGIN_LIB}
    CUDA::cudart)

target_compile_options(heal_dynamic_trt_plugins PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-deprecated-declarations>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math>)

set_target_properties(heal_dynamic_trt_plugins PROPERTIES
    OUTPUT_NAME "heal_dynamic_trt_plugins"
    CUDA_SEPARABLE_COMPILATION ON
    BUILD_RPATH "${TRT_ROOT}/lib;${TRT_ROOT}/targets/x86_64-linux-gnu/lib")
