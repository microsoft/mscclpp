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

set(MSCCLPP_MEGAMOE_CUTLASS_ROOT "" CACHE PATH "CUTLASS source directory for native MegaMoE")
if(NOT MSCCLPP_MEGAMOE_CUTLASS_ROOT)
    include(FetchContent)
    FetchContent_Declare(megamoe_cutlass
        GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git
        GIT_TAG 147295a3d4b75f3aeff247c25b8927cea9a7006a
    )
    FetchContent_GetProperties(megamoe_cutlass)
    if(NOT megamoe_cutlass_POPULATED)
        FetchContent_Populate(megamoe_cutlass)
    endif()
    set(MSCCLPP_MEGAMOE_CUTLASS_ROOT "${megamoe_cutlass_SOURCE_DIR}")
endif()
if(NOT EXISTS "${MSCCLPP_MEGAMOE_CUTLASS_ROOT}/include/cutlass/gemm/collective/sm100_blockscaled_mma_warpspecialized.hpp" OR
   NOT EXISTS "${MSCCLPP_MEGAMOE_CUTLASS_ROOT}/include/cutlass/gemm/collective/sm100_mma_warpspecialized_mixed_input.hpp")
    message(FATAL_ERROR "MegaMoE needs CUTLASS with the SM100 block-scaled and mixed-input collectives. Set MSCCLPP_MEGAMOE_CUTLASS_ROOT.")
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
target_include_directories(mscclpp_megamoe SYSTEM PRIVATE "${MSCCLPP_MEGAMOE_CUTLASS_ROOT}/include")
target_compile_options(mscclpp_megamoe PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--expt-extended-lambda>
)
target_link_libraries(mscclpp_megamoe PUBLIC mscclpp PRIVATE ${GPU_LIBRARIES} ${CMAKE_DL_LIBS})
target_compile_definitions(mscclpp_megamoe PRIVATE MSCCLPP_USE_CUDA)
set_target_properties(mscclpp_megamoe PROPERTIES
    CUDA_ARCHITECTURES "100f-real"
    POSITION_INDEPENDENT_CODE ON
    VERSION ${MSCCLPP_VERSION}
    SOVERSION ${MSCCLPP_SOVERSION}
    INSTALL_RPATH "$ORIGIN"
)
install(TARGETS mscclpp_megamoe LIBRARY DESTINATION ${INSTALL_PREFIX}/lib)
install(FILES LICENSE.cutlass DESTINATION ${INSTALL_PREFIX}/licenses/mscclpp_megamoe)

set(MEGAMOE_JIT_INSTALL_DIR "${INSTALL_PREFIX}/share/mscclpp/megamoe")
install(FILES megamoe_launch.cu megamoe_jit.cu LICENSE.cutlass "${PROJECT_SOURCE_DIR}/LICENSE"
    DESTINATION "${MEGAMOE_JIT_INSTALL_DIR}")
install(FILES
    hal/arch.cuh
    hal/math.cuh
    hal/primitives.cuh
    hal/quantization.cuh
    hal/tcgen05.cuh
    DESTINATION "${MEGAMOE_JIT_INSTALL_DIR}/hal")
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
    include/megamoe_routing.cuh
    include/megamoe_net.hpp
    include/megamoe_net.cuh
    include/megamoe_specialization.hpp
    include/megamoe_tasks.cuh
    include/megamoe_trace.cuh
    DESTINATION "${MEGAMOE_JIT_INSTALL_DIR}/include")
