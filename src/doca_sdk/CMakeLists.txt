# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

if(NOT MSCCLPP_USE_CUDA OR NOT MSCCLPP_USE_IB OR MSCCLPP_USE_ROCM OR NOT MLX5_FOUND)
    message(FATAL_ERROR "SDK RCX resources require CUDA, InfiniBand and mlx5 Direct Verbs.")
endif()
if(MSCCLPP_USE_MRC)
    message(FATAL_ERROR "SDK RCX qualification does not use the legacy MRC shim.")
endif()

set(MSCCLPP_DOCA_ROOT "/opt/mellanox/doca" CACHE PATH "DOCA SDK prefix")
find_path(DOCA_GPUNETIO_INCLUDE_DIR doca_gpunetio.h HINTS "${MSCCLPP_DOCA_ROOT}/include" REQUIRED)
find_path(DOCA_VERBS_INCLUDE_DIR doca_verbs_mp.h
    HINTS "${MSCCLPP_DOCA_ROOT}/include" /opt/mellanox/doca/include REQUIRED)
foreach(component gpunetio verbs common)
    string(TOUPPER "${component}" upper_component)
    find_library(DOCA_${upper_component}_LIBRARY NAMES doca_${component}
        HINTS "${MSCCLPP_DOCA_ROOT}/lib/${CMAKE_LIBRARY_ARCHITECTURE}"
              "${MSCCLPP_DOCA_ROOT}/lib64"
              "/opt/mellanox/doca/lib/${CMAKE_LIBRARY_ARCHITECTURE}" REQUIRED)
endforeach()

# The public SDK variant excludes OSS objects entirely.
set(resource_type STATIC)
if(MSCCLPP_USE_DOCA_RCX)
    set(resource_type OBJECT)
endif()
add_library(mscclpp_doca_rcx ${resource_type} doca_rcx.cc doca_rcx_init.cu)
set_target_properties(mscclpp_doca_rcx PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(mscclpp_doca_rcx PUBLIC
    "${PROJECT_SOURCE_DIR}/src/include" "${PROJECT_SOURCE_DIR}/include")
target_include_directories(mscclpp_doca_rcx SYSTEM PRIVATE
    "${DOCA_GPUNETIO_INCLUDE_DIR}" "${DOCA_VERBS_INCLUDE_DIR}" ${IBVERBS_INCLUDE_DIRS} ${MLX5_INCLUDE_DIRS})
target_compile_definitions(mscclpp_doca_rcx PRIVATE DOCA_ALLOW_EXPERIMENTAL_API)
target_link_libraries(mscclpp_doca_rcx PRIVATE
    "${DOCA_GPUNETIO_LIBRARY}" "${DOCA_VERBS_LIBRARY}" "${DOCA_COMMON_LIBRARY}"
    CUDA::cudart CUDA::cuda_driver ${IBVERBS_LIBRARIES} ${MLX5_LIBRARIES})
