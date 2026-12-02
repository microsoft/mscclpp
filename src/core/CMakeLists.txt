# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS *.cc *.cpp *.cu)
if(MSCCLPP_USE_DOCA_MRC)
    list(FILTER SOURCES EXCLUDE REGEX "/gpunetio\\.cc$")
endif()

# Handle ROCm specific source property
if(MSCCLPP_USE_ROCM)
    file(GLOB_RECURSE CU_SOURCES *.cu)
    set_source_files_properties(${CU_SOURCES} PROPERTIES LANGUAGE CXX)
endif()


add_library(mscclpp_obj OBJECT ${SOURCES})

target_include_directories(mscclpp_obj
    SYSTEM PRIVATE
    ${GPU_INCLUDE_DIRS}
    ${NUMA_INCLUDE_DIRS})

target_include_directories(mscclpp_obj PRIVATE 
    include
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src/include
)

target_link_libraries(mscclpp_obj PRIVATE ${GPU_LIBRARIES} ${NUMA_LIBRARIES} nlohmann_json::nlohmann_json Threads::Threads dl)

if(MSCCLPP_USE_IB)
    target_include_directories(mscclpp_obj SYSTEM PRIVATE ${IBVERBS_INCLUDE_DIRS})
    target_link_libraries(mscclpp_obj PRIVATE ${IBVERBS_LIBRARIES})
    target_compile_definitions(mscclpp_obj PUBLIC USE_IBVERBS)
    if(MLX5_FOUND)
        target_include_directories(mscclpp_obj SYSTEM PRIVATE ${MLX5_INCLUDE_DIRS})
        target_compile_definitions(mscclpp_obj PRIVATE MSCCLPP_USE_MLX5DV)
    endif()
    if(MSCCLPP_USE_DOCA_MRC)
        target_link_libraries(mscclpp_obj PRIVATE mscclpp_doca_rcx)
        target_compile_definitions(mscclpp_obj PUBLIC MSCCLPP_USE_DOCA_MRC)
        target_include_directories(mscclpp_obj SYSTEM PUBLIC
            "${DOCA_GPUNETIO_INCLUDE_DIR}" "${DOCA_VERBS_INCLUDE_DIR}")
    elseif(MSCCLPP_USE_CUDA)
        target_link_libraries(mscclpp_obj PUBLIC mscclpp_gpunetio_headers)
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
    foreach(arch ${MSCCLPP_GPU_ARCHS})
        target_compile_options(mscclpp_obj PRIVATE --offload-arch=${arch})
    endforeach()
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
if(MSCCLPP_USE_DOCA_MRC)
    target_link_libraries(mscclpp PRIVATE mscclpp_doca_rcx)
endif()
if(MSCCLPP_USE_IB AND MSCCLPP_USE_CUDA AND NOT MSCCLPP_USE_DOCA_MRC)
    target_sources(mscclpp PRIVATE $<TARGET_OBJECTS:mscclpp_gpunetio_obj>)
endif()
set_target_properties(mscclpp PROPERTIES VERSION ${MSCCLPP_VERSION} SOVERSION ${MSCCLPP_SOVERSION})
if(MSCCLPP_DOCA_MRC_NATIVE_EXPORT)
    set_property(TARGET mscclpp APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
endif()

add_library(mscclpp_static STATIC)
target_link_libraries(mscclpp_static PUBLIC mscclpp_obj)
if(MSCCLPP_USE_DOCA_MRC)
    target_link_libraries(mscclpp_static PRIVATE mscclpp_doca_rcx)
endif()
if(MSCCLPP_USE_IB AND MSCCLPP_USE_CUDA AND NOT MSCCLPP_USE_DOCA_MRC)
    target_sources(mscclpp_static PRIVATE $<TARGET_OBJECTS:mscclpp_gpunetio_obj>)
endif()
set_target_properties(mscclpp_static PROPERTIES VERSION ${MSCCLPP_VERSION} SOVERSION ${MSCCLPP_SOVERSION})

install(TARGETS mscclpp
    LIBRARY DESTINATION ${INSTALL_PREFIX}/lib)
install(TARGETS mscclpp_static
    ARCHIVE DESTINATION ${INSTALL_PREFIX}/lib)
