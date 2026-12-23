# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS *.cc *.cpp *.cu)

# Handle ROCm specific source property
if(MSCCLPP_USE_ROCM)
    file(GLOB_RECURSE CU_SOURCES *.cu)
    mscclpp_configure_rocm_sources(ALL ${SOURCES} CU ${CU_SOURCES})
endif()


add_library(mscclpp_obj OBJECT ${SOURCES})

target_include_directories(mscclpp_obj
    SYSTEM PRIVATE
    ${GPU_INCLUDE_DIRS}
    ${NUMA_INCLUDE_DIRS})

target_include_directories(mscclpp_obj PRIVATE 
    include
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(mscclpp_obj PRIVATE ${GPU_LIBRARIES} ${NUMA_LIBRARIES} nlohmann_json::nlohmann_json Threads::Threads dl)

if(MSCCLPP_USE_IB)
    target_include_directories(mscclpp_obj SYSTEM PRIVATE ${IBVERBS_INCLUDE_DIRS})
    target_link_libraries(mscclpp_obj PRIVATE ${IBVERBS_LIBRARIES})
    target_compile_definitions(mscclpp_obj PUBLIC USE_IBVERBS PRIVATE MSCCLPP_USE_IB)
    if(MLX5_FOUND)
        target_include_directories(mscclpp_obj SYSTEM PRIVATE ${MLX5_INCLUDE_DIRS})
        target_compile_definitions(mscclpp_obj PRIVATE MSCCLPP_USE_MLX5DV)
    endif()
    if(MSCCLPP_USE_CUDA)
        # Only the GPUNetIO headers are used at build time; libmscclpp_gpunetio is dlopen'ed at runtime.
        target_link_libraries(mscclpp_obj PUBLIC mscclpp_gpunetio_headers)
        if(MSCCLPP_GPUNETIO_SDK)
            target_link_libraries(mscclpp_obj PRIVATE ${MSCCLPP_DOCA_SDK_LIBRARIES})
        else()
            target_compile_definitions(mscclpp_obj PRIVATE
                MSCCLPP_GPUNETIO_LIB_NAME="$<TARGET_SONAME_FILE_NAME:mscclpp_gpunetio>")
        endif()
    endif()
endif()

if(MSCCLPP_USE_GDRCOPY)
    target_include_directories(mscclpp_obj SYSTEM PRIVATE ${GDRCOPY_INCLUDE_DIRS})
    target_link_libraries(mscclpp_obj PRIVATE ${GDRCOPY_LIBRARIES})
    target_compile_definitions(mscclpp_obj PRIVATE MSCCLPP_USE_GDRCOPY)
endif()

set_target_properties(mscclpp_obj PROPERTIES LINKER_LANGUAGE CXX POSITION_INDEPENDENT_CODE 1 VERSION ${MSCCLPP_VERSION} SOVERSION ${MSCCLPP_SOVERSION})

if(MSCCLPP_USE_CUDA)
    target_compile_definitions(mscclpp_obj PRIVATE MSCCLPP_USE_CUDA)
elseif(MSCCLPP_USE_ROCM)
    target_compile_definitions(mscclpp_obj PRIVATE MSCCLPP_USE_ROCM)
    mscclpp_add_rocm_offload_arch(mscclpp_obj)
endif()

if(MSCCLPP_ENABLE_TRACE)
    target_compile_definitions(mscclpp_obj PRIVATE MSCCLPP_ENABLE_TRACE)
endif()

if(MSCCLPP_NPKIT_FLAGS)
    target_compile_definitions(mscclpp_obj PRIVATE ${MSCCLPP_NPKIT_FLAGS})
endif()

if(MSCCLPP_USE_MRC)
	target_compile_definitions(mscclpp_obj PRIVATE MSCCLPP_USE_MRC)
endif()

# libmscclpp
add_library(mscclpp SHARED)
target_link_libraries(mscclpp PUBLIC mscclpp_obj)
if(MSCCLPP_USE_IB AND MSCCLPP_USE_CUDA AND NOT MSCCLPP_GPUNETIO_SDK)
    add_dependencies(mscclpp mscclpp_gpunetio)
endif()
set_target_properties(mscclpp PROPERTIES VERSION ${MSCCLPP_VERSION} SOVERSION ${MSCCLPP_SOVERSION})
if(MSCCLPP_GPUNETIO_SDK)
    set_target_properties(mscclpp PROPERTIES INSTALL_RPATH_USE_LINK_PATH ON)
endif()

add_library(mscclpp_static STATIC)
target_link_libraries(mscclpp_static PUBLIC mscclpp_obj)
if(MSCCLPP_USE_IB AND MSCCLPP_USE_CUDA AND NOT MSCCLPP_GPUNETIO_SDK)
    add_dependencies(mscclpp_static mscclpp_gpunetio)
    # With the static library, libmscclpp_gpunetio is looked up next to the consumer binary rather than next to
    # libmscclpp. Add the build-tree directory to the consumer's runtime search path so that dlopen() finds it.
    target_link_options(mscclpp_static INTERFACE
        "$<BUILD_INTERFACE:LINKER:-rpath,$<TARGET_FILE_DIR:mscclpp_gpunetio>>")
endif()
set_target_properties(mscclpp_static PROPERTIES VERSION ${MSCCLPP_VERSION} SOVERSION ${MSCCLPP_SOVERSION})

install(TARGETS mscclpp
    LIBRARY DESTINATION ${INSTALL_PREFIX}/lib)
if(MSCCLPP_USE_IB AND MSCCLPP_USE_CUDA AND NOT MSCCLPP_GPUNETIO_SDK)
    # Installed next to libmscclpp, where the runtime loader looks for it first.
    install(TARGETS mscclpp_gpunetio
        LIBRARY DESTINATION ${INSTALL_PREFIX}/lib)
endif()
install(TARGETS mscclpp_static
    ARCHIVE DESTINATION ${INSTALL_PREFIX}/lib)
