# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

find_package(MPI REQUIRED)

set(TEST_LIBS_COMMON mscclpp ${GPU_LIBRARIES} ${NUMA_LIBRARIES} Threads::Threads)
if(MSCCLPP_USE_IB)
    list(APPEND TEST_LIBS_COMMON ${IBVERBS_LIBRARIES})
endif()
set(TEST_INC_COMMON PRIVATE ${PROJECT_SOURCE_DIR}/include SYSTEM PRIVATE ${GPU_INCLUDE_DIRS})
set(TEST_INC_INTERNAL PRIVATE ${PROJECT_SOURCE_DIR}/src/core/include)

if(MSCCLPP_USE_ROCM)
    file(GLOB_RECURSE CU_SOURCES CONFIGURE_DEPENDS *.cu)
    set_source_files_properties(${CU_SOURCES} PROPERTIES LANGUAGE CXX)
    foreach(arch ${MSCCLPP_GPU_ARCHS})
        add_compile_options(--offload-arch=${arch})
    endforeach()
    add_compile_definitions(__HIP_PLATFORM_AMD__)
endif()

function(add_test_executable name sources)
    add_executable(${name} ${sources})
    target_link_libraries(${name} ${TEST_LIBS_COMMON} MPI::MPI_CXX)
    if(MSCCLPP_USE_IB)
        target_compile_definitions(${name} PRIVATE USE_IBVERBS)
    endif()
    target_include_directories(${name} ${TEST_INC_COMMON} ${TEST_INC_INTERNAL})
    target_compile_definitions(${name} PRIVATE MSCCLPP_USE_MPI_FOR_TESTS)
    add_test(NAME ${name} COMMAND ${CMAKE_CURRENT_BINARY_DIR}/run_mpi_test.sh ${name} 2)
endfunction()

add_test_executable(allgather_test_cpp allgather_test_cpp.cu)
add_test_executable(allgather_test_host_offloading allgather_test_host_offloading.cu)
add_test_executable(nvls_test nvls_test.cu)
add_test_executable(executor_test executor_test.cc)

configure_file(run_mpi_test.sh.in run_mpi_test.sh)

include(CTest)

add_test(NAME doca_mrc_options_tests
    COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${PROJECT_SOURCE_DIR}
            -DTEST_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}/doca_mrc_options
            -P ${CMAKE_CURRENT_SOURCE_DIR}/doca_mrc_options_tests.cmake)

# Build test framework library
add_library(test_framework STATIC framework.cc)
target_include_directories(test_framework PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${TEST_INC_COMMON})
target_link_libraries(test_framework PUBLIC MPI::MPI_CXX)

add_executable(framework_cli_tests framework_cli_tests.cc)
target_link_libraries(framework_cli_tests PRIVATE test_framework ${GPU_LIBRARIES})
target_include_directories(framework_cli_tests ${TEST_INC_COMMON})
add_test(NAME framework_cli_tests
    COMMAND ${CMAKE_COMMAND} -DTEST_EXECUTABLE=$<TARGET_FILE:framework_cli_tests>
            -P ${CMAKE_CURRENT_SOURCE_DIR}/framework_cli_tests.cmake)
set_tests_properties(framework_cli_tests PROPERTIES
    ENVIRONMENT "OMPI_MCA_pml=ob1;OMPI_MCA_btl=self,tcp;OMPI_MCA_coll=^hcoll,ucc")

# Unit tests
add_executable(unit_tests)
target_link_libraries(unit_tests ${TEST_LIBS_COMMON} test_framework)
target_include_directories(unit_tests ${TEST_INC_COMMON} ${TEST_INC_INTERNAL})
add_subdirectory(unit)
add_test(NAME unit_tests COMMAND unit_tests)

# Multi-process unit tests
add_executable(mp_unit_tests)
target_link_libraries(mp_unit_tests ${TEST_LIBS_COMMON} test_framework MPI::MPI_CXX)
target_include_directories(mp_unit_tests ${TEST_INC_COMMON} ${TEST_INC_INTERNAL})
add_subdirectory(mp_unit)
add_test(NAME mp_unit_tests COMMAND ${CMAKE_CURRENT_BINARY_DIR}/run_mpi_test.sh mp_unit_tests 2)

if(MSCCLPP_BUILD_DOCA_MRC OR MSCCLPP_USE_DOCA_MRC)
    # SDK and OSS GPUNetIO descriptors and exported symbols are incompatible.
    add_executable(doca_rcx_tests doca_rcx_tests.cc doca_rcx_test_kernels.cu)
    target_include_directories(doca_rcx_tests ${TEST_INC_COMMON})
    target_include_directories(doca_rcx_tests SYSTEM PRIVATE
        "${DOCA_GPUNETIO_INCLUDE_DIR}" "${DOCA_VERBS_INCLUDE_DIR}")
    target_link_libraries(doca_rcx_tests PRIVATE mscclpp_doca_rcx test_framework
        ${GPU_LIBRARIES} ${IBVERBS_LIBRARIES} MPI::MPI_CXX)
    if(MSCCLPP_DOCA_MRC_NATIVE_EXPORT)
        target_compile_definitions(doca_rcx_tests PRIVATE MSCCLPP_DOCA_MRC_NATIVE_EXPORT)
    endif()
    add_executable(doca_rcx_error_tests doca_rcx_error_tests.cc)
    target_include_directories(doca_rcx_error_tests ${TEST_INC_COMMON} ${TEST_INC_INTERNAL})
    target_include_directories(doca_rcx_error_tests PRIVATE "${PROJECT_SOURCE_DIR}/src/include")
    target_include_directories(doca_rcx_error_tests SYSTEM PRIVATE "${DOCA_VERBS_INCLUDE_DIR}")
    target_link_libraries(doca_rcx_error_tests PRIVATE mscclpp_doca_rcx_support test_framework ${GPU_LIBRARIES})
    add_test(NAME doca_rcx_error_tests COMMAND doca_rcx_error_tests)
endif()

# mscclpp-test
if(MSCCLPP_USE_DOCA_MRC)
    add_executable(doca_mrc_port_channel_tests doca_mrc_port_channel_tests.cu)
    target_include_directories(doca_mrc_port_channel_tests ${TEST_INC_COMMON})
    target_link_libraries(doca_mrc_port_channel_tests PRIVATE ${TEST_LIBS_COMMON} test_framework MPI::MPI_CXX)
endif()

add_subdirectory(mscclpp-test)
