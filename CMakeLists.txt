# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

cmake_minimum_required(VERSION 3.25)
project(mscclpp LANGUAGES CXX)

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" MSCCLPP_VERSION_CONTENT)
if(MSCCLPP_VERSION_CONTENT MATCHES "^([0-9]+)\\.([0-9]+)\\.([0-9]+)")
    set(MSCCLPP_MAJOR "${CMAKE_MATCH_1}")
    set(MSCCLPP_MINOR "${CMAKE_MATCH_2}")
    set(MSCCLPP_PATCH "${CMAKE_MATCH_3}")
else()
    message(FATAL_ERROR "VERSION file must be in the format MAJOR.MINOR.PATCH")
endif()

set(MSCCLPP_SOVERSION ${MSCCLPP_MAJOR})
set(MSCCLPP_VERSION "${MSCCLPP_MAJOR}.${MSCCLPP_MINOR}.${MSCCLPP_PATCH}")

# Set output directories for all targets
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

find_package(Git)
set(GIT_HASH "UNKNOWN")
if(Git_FOUND)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse --short=12 HEAD
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        OUTPUT_VARIABLE _git_out
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT _git_out STREQUAL "")
        set(GIT_HASH "${_git_out}")
    endif()
else()
    message(WARNING "Git not found, setting GIT_HASH to 'UNKNOWN'")
endif()

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/include/mscclpp/version.hpp.in"
    "${CMAKE_CURRENT_BINARY_DIR}/include/mscclpp/version.hpp"
    @ONLY
)

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

# Options
option(MSCCLPP_ENABLE_TRACE "Enable tracing" OFF)
option(MSCCLPP_BUILD_TESTS "Build tests" OFF)
option(MSCCLPP_BUILD_PYTHON_BINDINGS "Build Python bindings" ON)
option(MSCCLPP_BUILD_EXT_NCCL "Build NCCL interfaces" ON)
option(MSCCLPP_BUILD_EXT_COLLECTIVES "Build collective algorithms" ON)
option(MSCCLPP_BUILD_EXT_EP "Build Expert-Parallel (MoE dispatch/combine) extension" ON)
option(MSCCLPP_USE_CUDA "Use NVIDIA/CUDA." OFF)
option(MSCCLPP_USE_ROCM "Use AMD/ROCm." OFF)
option(MSCCLPP_USE_IB "Use InfiniBand." ON)
option(MSCCLPP_USE_MRC "Enable native MRC support (requires the MRC SDK and InfiniBand)." OFF)
option(MSCCLPP_BYPASS_GPU_CHECK "Bypass GPU check." OFF)
option(MSCCLPP_NPKIT_FLAGS "Set NPKIT flags" OFF)
option(MSCCLPP_ENABLE_COVERAGE "Enable code coverage" OFF)
option(MSCCLPP_DISABLE_NB_LEAK_WARNINGS "Disable Nanobind leak warnings" ON)
option(MSCCLPP_ROCM_USE_FNUZ_FP8 "Use ROCm FNUZ native FP8 types." ON)
set(MSCCLPP_GPU_ARCHS "" CACHE STRING "Specify GPU architectures with delimiters (comma, space, or semicolon).")

if(MSCCLPP_BYPASS_GPU_CHECK)
    if(MSCCLPP_USE_CUDA)
        message(STATUS "Bypassing GPU check: using NVIDIA/CUDA.")
        find_package(CUDAToolkit REQUIRED)
    elseif(MSCCLPP_USE_ROCM)
        message(STATUS "Bypassing GPU check: using AMD/ROCm.")
        # Temporal fix for rocm5.6
        set(CMAKE_PREFIX_PATH "/opt/rocm;${CMAKE_PREFIX_PATH}")
        find_package(hip REQUIRED)
    else()
        message(FATAL_ERROR "Bypassing GPU check: neither NVIDIA/CUDA nor AMD/ROCm is specified.")
    endif()
else()
    # Detect GPUs
    include(CheckNvidiaGpu)
    include(CheckAmdGpu)
    if(NVIDIA_FOUND AND AMD_FOUND)
        message(STATUS "Detected NVIDIA/CUDA and AMD/ROCm: prioritizing NVIDIA/CUDA.")
        set(MSCCLPP_USE_CUDA ON)
        set(MSCCLPP_USE_ROCM OFF)
    elseif(NVIDIA_FOUND)
        message(STATUS "Detected NVIDIA/CUDA.")
        set(MSCCLPP_USE_CUDA ON)
        set(MSCCLPP_USE_ROCM OFF)
    elseif(AMD_FOUND)
        message(STATUS "Detected AMD/ROCm.")
        set(MSCCLPP_USE_CUDA OFF)
        set(MSCCLPP_USE_ROCM ON)
    elseif(CUDAToolkit_FOUND)
        message(WARNING "CUDAToolkit found but no compatible GPU detected. Defaulting to CUDA.")
        set(MSCCLPP_USE_CUDA ON)
        set(MSCCLPP_USE_ROCM OFF)
    elseif(hip_FOUND)
        message(WARNING "HIP found but no compatible GPU detected. Defaulting to ROCm.")
        set(MSCCLPP_USE_CUDA OFF)
        set(MSCCLPP_USE_ROCM ON)
    else()
        message(FATAL_ERROR "No compatible GPU found. Set MSCCLPP_USE_CUDA or MSCCLPP_USE_ROCM to ON.")
    endif()
endif()

# Code coverage setup
if(MSCCLPP_ENABLE_COVERAGE)
    if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
        message(WARNING "Code coverage results with an optimized (non-Debug) build may be misleading")
    endif()
    
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(STATUS "Code coverage enabled")
        
        # Add coverage flags to C++ targets only (not CUDA). For ROCm, keep
        # coverage on the host compilation so HIP device linking does not look
        # for gcov runtime symbols.
        if(MSCCLPP_USE_ROCM)
            add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Xarch_host>)
            add_compile_options($<$<COMPILE_LANGUAGE:CXX>:--coverage>)
            add_link_options($<$<LINK_LANGUAGE:CXX>:-Xarch_host>)
            add_link_options($<$<LINK_LANGUAGE:CXX>:--coverage>)
        else()
            add_compile_options($<$<COMPILE_LANGUAGE:CXX>:--coverage>)
            add_link_options($<$<LINK_LANGUAGE:CXX>:--coverage>)
        endif()
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-O0>)
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-g>)
        
        # Find lcov
        find_program(LCOV_PATH lcov)
        
        if(NOT LCOV_PATH)
            message(WARNING "lcov not found. Install lcov to generate coverage reports.")
        endif()
        
        if(LCOV_PATH)
            # Add coverage target
            add_custom_target(coverage
                COMMAND ${CMAKE_COMMAND} -E echo "Removing old coverage data..."
                COMMAND ${LCOV_PATH} --directory . --zerocounters
                
                COMMAND ${CMAKE_COMMAND} -E echo "Running tests..."
                COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
                
                COMMAND ${CMAKE_COMMAND} -E echo "Collecting coverage data..."
                COMMAND ${LCOV_PATH} --directory . --capture --output-file coverage.info
                
                COMMAND ${CMAKE_COMMAND} -E echo "Filtering coverage data..."
                COMMAND ${LCOV_PATH} --remove coverage.info '/usr/*' '*/test/*' '*/build/*' --output-file coverage.info
                
                COMMAND ${CMAKE_COMMAND} -E echo "Coverage report generated in coverage.info"
                
                WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
                COMMENT "Generating code coverage report"
            )
            
            # Add coverage clean target
            add_custom_target(coverage-clean
                COMMAND ${CMAKE_COMMAND} -E remove coverage.info
                COMMAND ${LCOV_PATH} --directory . --zerocounters
                WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
                COMMENT "Cleaning coverage data"
            )
        endif()
    else()
        message(WARNING "Code coverage is only supported with GCC or Clang compilers")
    endif()
endif()
if(MSCCLPP_GPU_ARCHS)
    string(STRIP "${MSCCLPP_GPU_ARCHS}" MSCCLPP_GPU_ARCHS)
    string(REPLACE " " ";" MSCCLPP_GPU_ARCHS "${MSCCLPP_GPU_ARCHS}")
    string(REPLACE "," ";" MSCCLPP_GPU_ARCHS "${MSCCLPP_GPU_ARCHS}")
    if(NOT MSCCLPP_GPU_ARCHS)
        message(FATAL_ERROR "MSCCLPP_GPU_ARCHS is empty. Specify GPU architectures or leave unset.")
    endif()
elseif(MSCCLPP_USE_CUDA)
    if(NVIDIA_FOUND)
        set(MSCCLPP_GPU_ARCHS "native")
    else()
	    if(CUDAToolkit_VERSION VERSION_LESS "12.0")
	        message(FATAL_ERROR "CUDA 12.0 or higher required (C++20 build), found ${CUDAToolkit_VERSION}")
	    endif()
	    set(MSCCLPP_GPU_ARCHS 80)
	    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.0")
	        list(APPEND MSCCLPP_GPU_ARCHS 90)
	    endif()
	    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
	        list(APPEND MSCCLPP_GPU_ARCHS 100)
	    endif()
	    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.9")
	        list(APPEND MSCCLPP_GPU_ARCHS 120)
	    endif()
    endif()
elseif(MSCCLPP_USE_ROCM)
    set(MSCCLPP_GPU_ARCHS gfx90a gfx942)
endif()

message(STATUS "GPU architectures: ${MSCCLPP_GPU_ARCHS}")

if(MSCCLPP_USE_ROCM)
    if(MSCCLPP_ROCM_USE_FNUZ_FP8)
        add_compile_definitions(MSCCLPP_ROCM_FP8_FNUZ)
        message(STATUS "ROCm native FP8 aliases: FNUZ (MSCCLPP_ROCM_USE_FNUZ_FP8=ON)")
    else()
        message(STATUS "ROCm native FP8 aliases: OCP (MSCCLPP_ROCM_USE_FNUZ_FP8=OFF)")
    endif()
endif()

# Declare project
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra")
if(MSCCLPP_USE_CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler -Wall,-Wextra")
    enable_language(CUDA)

    set(CMAKE_CUDA_ARCHITECTURES ${MSCCLPP_GPU_ARCHS})

    set(GPU_INCLUDE_DIRS ${CUDAToolkit_INCLUDE_DIRS})

    find_package(CCCL PATHS ${CUDAToolkit_LIBRARY_DIR}/cmake/cccl)
    if (CCCL_FOUND AND CUDAToolkit_VERSION_MAJOR GREATER 12)
        set(GPU_LIBRARIES CUDA::cudart CUDA::cuda_driver CCCL::CCCL)
    else()
        set(GPU_LIBRARIES CUDA::cudart CUDA::cuda_driver)
    endif()
    if(NOT TARGET CUDA::nvml)
        message(FATAL_ERROR "CUDA NVML target CUDA::nvml is required for MSCCLPP CUDA builds.")
    endif()
    list(APPEND GPU_LIBRARIES CUDA::nvml)
else()
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Wall -Wextra")

    set(CMAKE_HIP_ARCHITECTURES ${MSCCLPP_GPU_ARCHS})

    # Compiling HIP sources as C++ requires a HIP capable C++ compiler (hipcc or Clang).
    # With any other C++ compiler, compile them with CMake's HIP language support.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(MSCCLPP_HIP_LANGUAGE CXX)
        set(GPU_LIBRARIES hip::device)
    else()
        if(MSCCLPP_ENABLE_COVERAGE)
            message(FATAL_ERROR "Code coverage on ROCm requires hipcc or Clang as C++ compiler")
        endif()
        set(MSCCLPP_HIP_LANGUAGE HIP)
        enable_language(HIP)
        set(GPU_LIBRARIES hip::host)
    endif()
    set(GPU_INCLUDE_DIRS ${hip_INCLUDE_DIRS})
endif()

function(mscclpp_configure_rocm_sources)
    cmake_parse_arguments(ARG "" "" "ALL;CU" ${ARGN})
    if(NOT MSCCLPP_USE_ROCM)
        return()
    endif()
    if(MSCCLPP_HIP_LANGUAGE STREQUAL "HIP")
        set_source_files_properties(${ARG_ALL} PROPERTIES LANGUAGE HIP)
    elseif(ARG_CU)
        set_source_files_properties(${ARG_CU} PROPERTIES LANGUAGE CXX)
    endif()
endfunction()

function(mscclpp_add_rocm_offload_arch target)
    if(MSCCLPP_USE_ROCM AND MSCCLPP_HIP_LANGUAGE STREQUAL "CXX")
        foreach(arch ${MSCCLPP_GPU_ARCHS})
            target_compile_options(${target} PRIVATE --offload-arch=${arch})
        endforeach()
    endif()
endfunction()

message(STATUS "C++ standard: C++${CMAKE_CXX_STANDARD}")
if(MSCCLPP_USE_CUDA)
    message(STATUS "CUDA toolkit version: ${CUDAToolkit_VERSION}")
    message(STATUS "CUDA language standard: C++${CMAKE_CUDA_STANDARD}")
else()
    message(STATUS "HIP language standard: C++${CMAKE_HIP_STANDARD}")
    message(STATUS "HIP sources compiled as: ${MSCCLPP_HIP_LANGUAGE}")
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    add_compile_definitions(DEBUG_BUILD)
endif()

if(MSCCLPP_USE_MRC AND NOT MSCCLPP_USE_IB)
    message(FATAL_ERROR "Native MRC requires MSCCLPP_USE_IB=ON for verbs device/PD/memory registration.")
endif()

if(MSCCLPP_USE_IB)
    find_package(IBVerbs)
    if(NOT IBVERBS_FOUND)
        message(FATAL_ERROR "IBVerbs not found. Install libibverbs-dev or rdma-core-devel. If you want to disable InfiniBand, add `-DMSCCLPP_USE_IB=OFF` in your cmake command.")
    endif()
    find_package(MLX5)
    if(MLX5_FOUND)
        message(STATUS "MLX5 Direct Verbs found: ${MLX5_LIBRARIES}")
    else()
        message(STATUS "MLX5 Direct Verbs not found, mlx5dv optimizations disabled")
    endif()
endif()
if(MSCCLPP_USE_MRC)
    find_path(MRC_INCLUDE_DIR NAMES mrc.h HINTS ${MRC_ROOT_DIR}/include /opt/mellanox/doca/include REQUIRED)
    find_library(MRC_LIBRARY NAMES nv_mrc HINTS ${MRC_ROOT_DIR}/lib
        /opt/mellanox/doca/lib/${CMAKE_LIBRARY_ARCHITECTURE} /opt/mellanox/doca/lib REQUIRED)
    message(STATUS "Native MRC found: ${MRC_LIBRARY}")
endif()
find_package(NUMA REQUIRED)
find_package(Threads REQUIRED)

option(MSCCLPP_USE_GDRCOPY "Use GDRCopy for direct GPU memory access from host." ON)
if(MSCCLPP_USE_ROCM)
    set(MSCCLPP_USE_GDRCOPY OFF)
endif()
if(MSCCLPP_USE_GDRCOPY)
    find_package(GDRCopy)
    if(NOT GDRCOPY_FOUND)
        message(STATUS "GDRCopy not found, disabling GDRCopy support")
        set(MSCCLPP_USE_GDRCOPY OFF)
    else()
        message(STATUS "GDRCopy found: ${GDRCOPY_LIBRARIES}")
    endif()
endif()

include(FetchContent)
FetchContent_Declare(json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.12.0
)
FetchContent_MakeAvailable(json)

if(MSCCLPP_USE_IB AND MSCCLPP_USE_CUDA AND NOT MSCCLPP_USE_ROCM)
    include(GpuNetIo)
endif()

if("${INSTALL_PREFIX}" STREQUAL "")
    set(INSTALL_PREFIX "./")
endif()

add_subdirectory(src)
add_subdirectory(include)

# Tests
if(MSCCLPP_BUILD_TESTS)
    enable_testing() # Called here to allow ctest from the build directory
    add_subdirectory(test)
endif()

# Python bindings
if(MSCCLPP_BUILD_PYTHON_BINDINGS)
    add_subdirectory(python)
endif()
