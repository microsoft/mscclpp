# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
#
# Fetches and builds the third-party DOCA GPUNetIO (GDAKI) sources used by the GPU-initiated IB endpoint mode
# (EndpointConfig::Ib::Mode::Device). See docs/guide/gpunetio.md.
#
# Defines:
#   mscclpp_gpunetio_headers  INTERFACE target with the GPUNetIO include directories.
#   mscclpp_gpunetio          SHARED library (libmscclpp_gpunetio.so) with the GPUNetIO host sources, built with relaxed
#                             warnings. libmscclpp does not link it; it is loaded at runtime with dlopen(RTLD_LOCAL)
#                             (see src/core/gpunetio_wrapper.cc), so its symbols never enter the global symbol scope.

if(MSCCLPP_GPUNETIO_SDK)
    if(NOT MLX5_FOUND)
        message(FATAL_ERROR "MSCCLPP_GPUNETIO_SDK=ON requires MLX5 Direct Verbs (libmlx5 / mlx5dv.h)")
    endif()
    if(CUDAToolkit_VERSION VERSION_LESS "12.8")
        message(FATAL_ERROR "MSCCLPP_GPUNETIO_SDK=ON requires CUDA Toolkit >= 12.8 (found ${CUDAToolkit_VERSION})")
    endif()
    set(MSCCLPP_DOCA_SDK_ROOT "/opt/mellanox/doca" CACHE PATH "Matching DOCA SDK headers and libraries")
    find_path(MSCCLPP_DOCA_SDK_INCLUDE doca_verbs_mp.h HINTS ${MSCCLPP_DOCA_SDK_ROOT}/include REQUIRED)
    add_library(mscclpp_gpunetio_headers INTERFACE)
    target_include_directories(mscclpp_gpunetio_headers SYSTEM INTERFACE ${MSCCLPP_DOCA_SDK_INCLUDE})
    target_compile_definitions(mscclpp_gpunetio_headers INTERFACE MSCCLPP_GPUNETIO_SDK DOCA_ALLOW_EXPERIMENTAL_API)
    set(MSCCLPP_DOCA_SDK_LIBRARIES "")
    foreach(component gpunetio verbs common)
        find_library(MSCCLPP_DOCA_${component} NAMES doca_${component}
            HINTS ${MSCCLPP_DOCA_SDK_ROOT}/lib/${CMAKE_LIBRARY_ARCHITECTURE}
                  ${MSCCLPP_DOCA_SDK_ROOT}/lib64 ${MSCCLPP_DOCA_SDK_ROOT}/lib REQUIRED)
        list(APPEND MSCCLPP_DOCA_SDK_LIBRARIES ${MSCCLPP_DOCA_${component}})
    endforeach()
    return()
endif()

include(FetchContent)
FetchContent_Declare(gpunetio
    GIT_REPOSITORY https://github.com/NVIDIA-DOCA/gpunetio.git
    GIT_TAG c5d97fd52346763bcfeaff593dd1d84215156218
    GIT_SUBMODULES ""
)
FetchContent_MakeAvailable(gpunetio)
set(GPUNETIO_HOME ${gpunetio_SOURCE_DIR})

add_library(mscclpp_gpunetio_headers INTERFACE)
target_include_directories(mscclpp_gpunetio_headers SYSTEM INTERFACE
    $<BUILD_INTERFACE:${GPUNETIO_HOME}/include>
    $<BUILD_INTERFACE:${GPUNETIO_HOME}/include/host>)

add_library(mscclpp_gpunetio SHARED
    ${GPUNETIO_HOME}/src/doca_verbs_dev.cpp
    ${GPUNETIO_HOME}/src/doca_verbs_qp.cpp
    ${GPUNETIO_HOME}/src/doca_verbs_cq.cpp
    ${GPUNETIO_HOME}/src/doca_verbs_device_attr.cpp
    ${GPUNETIO_HOME}/src/doca_verbs_umem.cpp
    ${GPUNETIO_HOME}/src/doca_verbs_srq.cpp
    ${GPUNETIO_HOME}/src/doca_verbs_uar.cpp
    ${GPUNETIO_HOME}/src/doca_gpunetio.cpp
    ${GPUNETIO_HOME}/src/doca_gpunetio_cuda_wrapper.cpp
    ${GPUNETIO_HOME}/src/doca_gpunetio_log.cpp
    ${GPUNETIO_HOME}/src/doca_gpunetio_high_level.cpp
    ${GPUNETIO_HOME}/src/doca_gpunetio_signal_map.cpp
    ${GPUNETIO_HOME}/src/doca_verbs_utils.cpp
    ${GPUNETIO_HOME}/src/doca_verbs_mlx5dv_wrapper.cpp
    ${GPUNETIO_HOME}/src/doca_verbs_ibv_wrapper.cpp
    ${GPUNETIO_HOME}/src/doca_gpunetio_gdrcopy.cpp
    ${GPUNETIO_HOME}/src/doca_gpunetio_sdk_wrapper.cpp
    ${GPUNETIO_HOME}/src/doca_verbs_dev_sdk_wrapper.cpp
    ${GPUNETIO_HOME}/src/doca_verbs_umem_sdk_wrapper.cpp
    ${GPUNETIO_HOME}/src/doca_verbs_uar_sdk_wrapper.cpp
    ${GPUNETIO_HOME}/src/doca_verbs_cq_sdk_wrapper.cpp
    ${GPUNETIO_HOME}/src/doca_verbs_qp_sdk_wrapper.cpp
)
target_link_libraries(mscclpp_gpunetio PUBLIC mscclpp_gpunetio_headers)
target_link_libraries(mscclpp_gpunetio PRIVATE CUDA::cudart dl Threads::Threads)
target_include_directories(mscclpp_gpunetio PRIVATE ${GPUNETIO_HOME}/src)
target_include_directories(mscclpp_gpunetio SYSTEM PRIVATE ${GPU_INCLUDE_DIRS} ${IBVERBS_INCLUDE_DIRS})
if(MLX5_FOUND)
    target_include_directories(mscclpp_gpunetio SYSTEM PRIVATE ${MLX5_INCLUDE_DIRS})
endif()
# Third-party code: do not enforce MSCCL++ warning flags.
target_compile_options(mscclpp_gpunetio PRIVATE -w)
# Select the dlopen-based ibverbs/mlx5dv and CUDA driver wrappers. Without DOCA_GPUNETIO_USE_CUDA_WRAPPER the CUDA
# wrapper sources define the CUDA driver entry points themselves (e.g. cuCtxGetCurrent), shadowing libcuda.
target_compile_definitions(mscclpp_gpunetio PRIVATE DOCA_VERBS_USE_NET_WRAPPER DOCA_GPUNETIO_USE_CUDA_WRAPPER)
set_target_properties(mscclpp_gpunetio PROPERTIES
    LINKER_LANGUAGE CXX
    POSITION_INDEPENDENT_CODE 1
    VERSION ${MSCCLPP_VERSION}
    SOVERSION ${MSCCLPP_SOVERSION})

# Export only the DOCA GPUNetIO/Verbs host functions listed in cmake/gpunetio_symbols.txt (the single source of truth
# used both for the linker version script and to generate MSCCLPP_GPUNETIO_FUNCS for gpunetio_wrapper.hpp). Everything
# else, including the internal ibverbs/mlx5dv/CUDA/DOCA SDK wrappers, stays local, and -Bsymbolic binds the library's
# own references to its own definitions, so the vendored copy can neither interpose nor be interposed by another DOCA
# library loaded in the same process (e.g. the DOCA SDK or MRC's libdoca_verbs.so). --no-undefined-version makes the
# linker fail if any listed function is not defined.
set(_gpunetio_symbols_file ${PROJECT_SOURCE_DIR}/cmake/gpunetio_symbols.txt)
file(STRINGS "${_gpunetio_symbols_file}" _gpunetio_raw_lines)
set(_gpunetio_api_symbols "")
foreach(_line ${_gpunetio_raw_lines})
    string(STRIP "${_line}" _line)
    if(_line STREQUAL "")
        continue()
    endif()
    string(SUBSTRING "${_line}" 0 1 _first_char)
    if(_first_char STREQUAL "#")
        continue()
    endif()
    list(APPEND _gpunetio_api_symbols "${_line}")
endforeach()
list(LENGTH _gpunetio_api_symbols _gpunetio_api_count)
if(_gpunetio_api_count EQUAL 0)
    message(FATAL_ERROR "No symbols found in ${_gpunetio_symbols_file}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_gpunetio_symbols_file}")

list(JOIN _gpunetio_api_symbols ";\n    " _gpunetio_api_list)
set(_gpunetio_version_script ${CMAKE_CURRENT_BINARY_DIR}/mscclpp_gpunetio.map)
file(CONFIGURE OUTPUT ${_gpunetio_version_script} CONTENT "{\n  global:\n    ${_gpunetio_api_list};\n  local:\n    *;\n};\n")

set(_gpunetio_macro_entries "")
foreach(_symbol ${_gpunetio_api_symbols})
    list(APPEND _gpunetio_macro_entries "  X(${_symbol})")
endforeach()
list(JOIN _gpunetio_macro_entries " \\\n" MSCCLPP_GPUNETIO_FUNCS_MACRO_BODY)
set(_gpunetio_generated_dir ${CMAKE_CURRENT_BINARY_DIR}/gpunetio_generated)
configure_file(
    "${PROJECT_SOURCE_DIR}/src/core/include/gpunetio_funcs.hpp.in"
    "${_gpunetio_generated_dir}/gpunetio_funcs.hpp"
    @ONLY
)
target_include_directories(mscclpp_gpunetio_headers INTERFACE
    $<BUILD_INTERFACE:${_gpunetio_generated_dir}>)

include(CheckLinkerFlag)
check_linker_flag(CXX "-Wl,--no-undefined-version" MSCCLPP_LINKER_SUPPORTS_NO_UNDEFINED_VERSION)
target_link_options(mscclpp_gpunetio PRIVATE
    "-Wl,--version-script=${_gpunetio_version_script}"
    "-Wl,-Bsymbolic"
    "-Wl,--no-undefined"
    $<$<BOOL:${MSCCLPP_LINKER_SUPPORTS_NO_UNDEFINED_VERSION}>:-Wl,--no-undefined-version>)
set_property(TARGET mscclpp_gpunetio APPEND PROPERTY LINK_DEPENDS ${_gpunetio_version_script})

install(DIRECTORY ${GPUNETIO_HOME}/include/ DESTINATION include)
install(FILES ${GPUNETIO_HOME}/LICENSE.txt DESTINATION share/licenses/mscclpp/gpunetio)
