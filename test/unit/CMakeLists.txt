# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

target_sources(unit_tests PRIVATE
    unit_tests_main.cc
    core_tests.cc
    gdr_tests.cu
    gpu_utils_tests.cc
    errors_tests.cc
    fifo_tests.cu
    fifo_perf_tests.cu
    numa_tests.cc
    socket_tests.cc
    utils_tests.cc
    utils_internal_tests.cc
    compile_tests.cu
    copy_device_tests.cu
    gpu_data_types_tests.cu
    local_channel_tests.cu
    proxy_service_tests.cu
    semaphore_tests.cc
    gpu_ipc_mem_tests.cc
    bulk_tests.cu
)

if(TARGET mscclpp_ep)
    target_sources(unit_tests PRIVATE ep_quantization_tests.cu)
    target_include_directories(unit_tests PRIVATE ${PROJECT_SOURCE_DIR}/src/ext/ep ${PROJECT_SOURCE_DIR}/src/ext/ep/include)
endif()

# Device failures poison the GPU context, so each case runs in a separate process.
foreach(mode release debug)
    set(target assert_device_${mode}_tests)
    add_executable(${target} assert_device_tests.cu)
    target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/include ${GPU_INCLUDE_DIRS})
    target_link_libraries(${target} PRIVATE ${GPU_LIBRARIES})
    if(mode STREQUAL "debug")
        target_compile_definitions(${target} PRIVATE DEBUG_BUILD)
    else()
        target_compile_options(${target} PRIVATE -UDEBUG_BUILD)
    endif()
    foreach(case pass fail poll or_poll)
        add_test(NAME assert_device_${mode}_${case} COMMAND ${target} ${case})
        set_tests_properties(assert_device_${mode}_${case} PROPERTIES TIMEOUT 30)
    endforeach()
endforeach()
