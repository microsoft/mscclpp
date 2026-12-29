# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
include(FetchContent)
FetchContent_Declare(nanobind GIT_REPOSITORY https://github.com/wjakob/nanobind.git GIT_TAG v1.9.2)
FetchContent_MakeAvailable(nanobind)

FetchContent_Declare(dlpack
    GIT_REPOSITORY https://github.com/dmlc/dlpack.git
    GIT_TAG 5c210da409e7f1e51ddf445134a4376fdbd70d7d
)

FetchContent_GetProperties(dlpack)
if(NOT dlpack_POPULATED)
    FetchContent_Populate(dlpack)
    # Add dlpack subdirectory but exclude it from installation
    add_subdirectory(${dlpack_SOURCE_DIR} ${dlpack_BINARY_DIR} EXCLUDE_FROM_ALL)
endif()

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS *.cpp)
nanobind_add_module(mscclpp_py ${SOURCES})
mscclpp_configure_rocm_sources(ALL ${SOURCES})
if(MSCCLPP_HIP_LANGUAGE STREQUAL "HIP")
    # nanobind only hides the symbols of C++ sources
    set_target_properties(mscclpp_py PROPERTIES HIP_VISIBILITY_PRESET hidden)
endif()
set_target_properties(mscclpp_py PROPERTIES OUTPUT_NAME _mscclpp)
set_target_properties(mscclpp_py PROPERTIES INSTALL_RPATH "\$ORIGIN/lib")
target_link_libraries(mscclpp_py PRIVATE dlpack mscclpp mscclpp_collectives ${GPU_LIBRARIES})
target_include_directories(mscclpp_py SYSTEM PRIVATE ${GPU_INCLUDE_DIRS})
if(MSCCLPP_BUILD_EXT_MEGAMOE)
    target_link_libraries(mscclpp_py PRIVATE mscclpp_megamoe)
    target_compile_definitions(mscclpp_py PRIVATE MSCCLPP_BUILD_EXT_MEGAMOE)
endif()
if(MSCCLPP_USE_ROCM)
    target_compile_definitions(mscclpp_py PRIVATE MSCCLPP_USE_ROCM)
endif()
install(TARGETS mscclpp_py LIBRARY DESTINATION .)

if(TARGET mscclpp_ep)
    nanobind_add_module(mscclpp_ep_cpp ${PROJECT_SOURCE_DIR}/src/ext/ep/bindings.cpp)
    target_link_libraries(mscclpp_ep_cpp PRIVATE mscclpp_ep)
    target_include_directories(mscclpp_ep_cpp SYSTEM PRIVATE ${GPU_INCLUDE_DIRS})
    target_compile_definitions(mscclpp_ep_cpp PRIVATE
        $<$<BOOL:${MSCCLPP_DISABLE_NB_LEAK_WARNINGS}>:MSCCLPP_DISABLE_NB_LEAK_WARNINGS>
    )
    set_target_properties(mscclpp_ep_cpp PROPERTIES INSTALL_RPATH "\$ORIGIN/lib")
    install(TARGETS mscclpp_ep_cpp LIBRARY DESTINATION .)
endif()
