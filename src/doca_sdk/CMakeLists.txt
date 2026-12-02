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
if(MSCCLPP_USE_DOCA_MRC)
    set(resource_type OBJECT)
endif()
# Standalone SDK consumers need core diagnostics, but must not link the OSS backend.
# The integrated library supplies these same symbols from its existing core objects.
add_library(mscclpp_doca_rcx_support STATIC ../core/errors.cc ../core/env.cpp ../core/logger.cc)
set_target_properties(mscclpp_doca_rcx_support PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(mscclpp_doca_rcx_support PRIVATE
    "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/src/core/include")
target_link_libraries(mscclpp_doca_rcx_support PRIVATE CUDA::cudart CUDA::cuda_driver Threads::Threads)

add_library(mscclpp_doca_rcx ${resource_type} doca_rcx.cc doca_rcx_init.cu)
set_target_properties(mscclpp_doca_rcx PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(mscclpp_doca_rcx PUBLIC
    "${PROJECT_SOURCE_DIR}/src/include" "${PROJECT_SOURCE_DIR}/include" "${PROJECT_BINARY_DIR}/include")
target_include_directories(mscclpp_doca_rcx PRIVATE "${PROJECT_SOURCE_DIR}/src/core/include")
target_include_directories(mscclpp_doca_rcx SYSTEM PRIVATE
    "${DOCA_GPUNETIO_INCLUDE_DIR}" "${DOCA_VERBS_INCLUDE_DIR}" ${IBVERBS_INCLUDE_DIRS} ${MLX5_INCLUDE_DIRS})
target_compile_definitions(mscclpp_doca_rcx PRIVATE DOCA_ALLOW_EXPERIMENTAL_API)
if(MSCCLPP_DOCA_MRC_NATIVE_EXPORT)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "Native-MRC QP capture requires Linux ELF symbol interposition.")
    endif()
    find_path(DOCA_NATIVE_MRC_INCLUDE_DIR mrc.h
        HINTS "${MSCCLPP_DOCA_ROOT}/include" /opt/mellanox/doca/include REQUIRED)
    find_library(DOCA_NATIVE_MRC_LIBRARY NAMES nv_mrc
        HINTS "${MSCCLPP_DOCA_ROOT}/lib/${CMAKE_LIBRARY_ARCHITECTURE}"
              "${MSCCLPP_DOCA_ROOT}/lib64"
              "/opt/mellanox/doca/lib/${CMAKE_LIBRARY_ARCHITECTURE}" REQUIRED)
    add_library(mscclpp_doca_mrc_capture SHARED doca_mrc_capture.cc)
    target_include_directories(mscclpp_doca_mrc_capture PRIVATE "${PROJECT_SOURCE_DIR}/src/include")
    target_include_directories(mscclpp_doca_mrc_capture SYSTEM PRIVATE "${DOCA_VERBS_INCLUDE_DIR}")
    target_compile_definitions(mscclpp_doca_mrc_capture PRIVATE DOCA_ALLOW_EXPERIMENTAL_API)
    target_link_libraries(mscclpp_doca_mrc_capture PRIVATE "${DOCA_VERBS_LIBRARY}" ${CMAKE_DL_LIBS})
    target_link_options(mscclpp_doca_mrc_capture PRIVATE
        "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/doca_mrc_capture.map")
    set_target_properties(mscclpp_doca_mrc_capture PROPERTIES
        VERSION ${MSCCLPP_VERSION} SOVERSION ${MSCCLPP_SOVERSION}
        LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/doca_mrc_capture.map")
    install(TARGETS mscclpp_doca_mrc_capture LIBRARY DESTINATION ${INSTALL_PREFIX}/lib)
    target_sources(mscclpp_doca_rcx PRIVATE doca_mrc_qp.cc)
    target_include_directories(mscclpp_doca_rcx SYSTEM PRIVATE "${DOCA_NATIVE_MRC_INCLUDE_DIR}")
    target_compile_definitions(mscclpp_doca_rcx PRIVATE MSCCLPP_DOCA_MRC_NATIVE_EXPORT)
    # Capture must precede SDK verbs in ELF lookup order; never use the legacy MRC shim.
    target_link_libraries(mscclpp_doca_rcx PRIVATE mscclpp_doca_mrc_capture "${DOCA_NATIVE_MRC_LIBRARY}")
endif()
target_link_libraries(mscclpp_doca_rcx PRIVATE
    "${DOCA_GPUNETIO_LIBRARY}" "${DOCA_VERBS_LIBRARY}" "${DOCA_COMMON_LIBRARY}"
    mscclpp_doca_rcx_support CUDA::cudart CUDA::cuda_driver ${IBVERBS_LIBRARIES} ${MLX5_LIBRARIES})
