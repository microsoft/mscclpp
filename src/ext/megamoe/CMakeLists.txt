# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

if(NOT MSCCLPP_USE_CUDA OR MSCCLPP_USE_ROCM)
    message(FATAL_ERROR "Native MegaMoE requires NVIDIA CUDA; ROCm is not supported.")
endif()
if(CUDAToolkit_VERSION VERSION_LESS "13.0")
    message(FATAL_ERROR "Native MegaMoE requires CUDA 13.0 or newer.")
endif()
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "13.0")
    message(FATAL_ERROR "Native MegaMoE requires CUDA nvcc/ptxas >=13.0.")
endif()

if(NOT TARGET scal::scal)
    add_subdirectory("${PROJECT_SOURCE_DIR}/third_party/scal" "${CMAKE_CURRENT_BINARY_DIR}/scal" EXCLUDE_FROM_ALL)
endif()

add_library(mscclpp_megamoe SHARED
    runtime.cc
    kernels/sm100/megamoe_w8a16.cu
    kernels/sm100/megamoe_w4a8.cu
    megamoe_launch.cu
)
target_include_directories(mscclpp_megamoe PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
)
target_include_directories(mscclpp_megamoe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(mscclpp_megamoe PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--expt-extended-lambda>
)
target_link_libraries(mscclpp_megamoe PUBLIC mscclpp PRIVATE scal::scal ${GPU_LIBRARIES} ${CMAKE_DL_LIBS})
target_compile_definitions(mscclpp_megamoe PRIVATE MSCCLPP_USE_CUDA)
option(MSCCLPP_MEGAMOE_INTER_RACK "Enable experimental GPUNetIO rails in MegaMoE" OFF)
if(MSCCLPP_MEGAMOE_INTER_RACK)
    if(NOT MSCCLPP_USE_IB OR NOT TARGET mscclpp_gpunetio_headers)
        message(FATAL_ERROR "Inter-rack MegaMoE requires the CUDA GPUNetIO backend (MSCCLPP_USE_IB=ON).")
    endif()
    target_compile_definitions(mscclpp_megamoe PRIVATE MSCCLPP_MEGAMOE_INTER_RACK=1)
endif()
set_target_properties(mscclpp_megamoe PROPERTIES
    CUDA_ARCHITECTURES "100f-real"
    POSITION_INDEPENDENT_CODE ON
    VERSION ${MSCCLPP_VERSION}
    SOVERSION ${MSCCLPP_SOVERSION}
    INSTALL_RPATH "$ORIGIN"
)
install(TARGETS mscclpp_megamoe LIBRARY DESTINATION ${INSTALL_PREFIX}/lib)

set(MEGAMOE_JIT_INSTALL_DIR "${INSTALL_PREFIX}/share/mscclpp/megamoe")
install(FILES megamoe_launch.cu megamoe_jit.cu "${PROJECT_SOURCE_DIR}/LICENSE"
    DESTINATION "${MEGAMOE_JIT_INSTALL_DIR}")
install(FILES
    hal/arch.cuh
    hal/math.cuh
    hal/pipeline.cuh
    hal/primitives.cuh
    hal/quantization.cuh
    hal/scal_compat.cuh
    hal/tcgen05.cuh
    hal/tma.cuh
    DESTINATION "${MEGAMOE_JIT_INSTALL_DIR}/hal")
install(DIRECTORY "${PROJECT_SOURCE_DIR}/third_party/scal/include/scal"
    DESTINATION "${MEGAMOE_JIT_INSTALL_DIR}/include")
install(FILES
    kernels/sm100/collective.cuh
    kernels/sm100/megamoe_w4a8.cu
    kernels/sm100/megamoe_w8a16.cu
    kernels/sm100/w4a8_mainloop.cuh
    kernels/sm100/w4a8_roles.cuh
    kernels/sm100/w8a16_mainloop.cuh
    kernels/sm100/w8a16_roles.cuh
    DESTINATION "${MEGAMOE_JIT_INSTALL_DIR}/kernels/sm100")
install(FILES
    include/megamoe_combine.cuh
    include/megamoe_device.cuh
    include/megamoe_dispatch.cuh
    include/megamoe_epilogue.cuh
    include/megamoe_jit.hpp
    include/megamoe_kernel.hpp
    include/megamoe_mma.cuh
    include/megamoe_net.hpp
    include/megamoe_net.cuh
    include/megamoe_routing.cuh
    include/megamoe_specialization.hpp
    include/megamoe_split.cuh
    include/megamoe_tasks.cuh
    include/megamoe_trace.cuh
    DESTINATION "${MEGAMOE_JIT_INSTALL_DIR}/include")
