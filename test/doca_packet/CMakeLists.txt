# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

if(NOT MSCCLPP_USE_CUDA OR NOT MSCCLPP_USE_IB)
    message(FATAL_ERROR "The DOCA packet test requires CUDA and mlx5 verbs")
endif()
add_compile_definitions(MSCCLPP_DOCA_PACKET_FACTORY)
include_directories(${PROJECT_SOURCE_DIR}/src/core/include)

set(MSCCLPP_DOCA_PACKET_ROOT "/opt/mellanox/doca" CACHE PATH "DOCA SDK prefix for the isolated packet test")
find_path(DOCA_PACKET_INCLUDE doca_verbs_mp.h HINTS ${MSCCLPP_DOCA_PACKET_ROOT}/include REQUIRED)
foreach(component gpunetio verbs common)
    find_library(DOCA_PACKET_${component} NAMES doca_${component}
        HINTS ${MSCCLPP_DOCA_PACKET_ROOT}/lib/${CMAKE_LIBRARY_ARCHITECTURE}
              ${MSCCLPP_DOCA_PACKET_ROOT}/lib64 ${MSCCLPP_DOCA_PACKET_ROOT}/lib
              /opt/mellanox/doca/lib/${CMAKE_LIBRARY_ARCHITECTURE} REQUIRED)
    list(APPEND DOCA_PACKET_LIBRARIES ${DOCA_PACKET_${component}})
endforeach()
find_library(DOCA_PACKET_IBVERBS NAMES ibverbs REQUIRED)
find_library(DOCA_PACKET_MLX5 NAMES mlx5 REQUIRED)

# Do not link mscclpp: its open-source GPUNetIO host ABI differs from the SDK ABI.
add_executable(doca_packet_ping_pong ${PROJECT_SOURCE_DIR}/src/core/sdk_queue_pair.cc packet_ping_pong.cu)
target_include_directories(doca_packet_ping_pong PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_include_directories(doca_packet_ping_pong SYSTEM PRIVATE ${DOCA_PACKET_INCLUDE})
target_compile_definitions(doca_packet_ping_pong PRIVATE DOCA_ALLOW_EXPERIMENTAL_API)
target_link_libraries(doca_packet_ping_pong PRIVATE MPI::MPI_CXX CUDA::cudart CUDA::cuda_driver
    ${DOCA_PACKET_LIBRARIES} ${DOCA_PACKET_IBVERBS} ${DOCA_PACKET_MLX5})
add_test(NAME doca_packet_cli_help COMMAND doca_packet_ping_pong --help)

add_executable(doca_ping_pong ${PROJECT_SOURCE_DIR}/src/core/sdk_queue_pair.cc packet_ping_pong.cu)
target_include_directories(doca_ping_pong PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_include_directories(doca_ping_pong SYSTEM PRIVATE ${DOCA_PACKET_INCLUDE})
target_compile_definitions(doca_ping_pong PRIVATE DOCA_ALLOW_EXPERIMENTAL_API MSCCLPP_SEQUENCE_PING_PONG)
target_link_libraries(doca_ping_pong PRIVATE MPI::MPI_CXX CUDA::cudart CUDA::cuda_driver
    ${DOCA_PACKET_LIBRARIES} ${DOCA_PACKET_IBVERBS} ${DOCA_PACKET_MLX5})
add_test(NAME doca_ping_pong_cli_help COMMAND doca_ping_pong --help)

add_executable(doca_immediate_ping_pong ${PROJECT_SOURCE_DIR}/src/core/sdk_queue_pair.cc packet_ping_pong.cu)
target_include_directories(doca_immediate_ping_pong PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_include_directories(doca_immediate_ping_pong SYSTEM PRIVATE ${DOCA_PACKET_INCLUDE})
target_compile_definitions(doca_immediate_ping_pong PRIVATE DOCA_ALLOW_EXPERIMENTAL_API
    MSCCLPP_SEQUENCE_PING_PONG MSCCLPP_IMMEDIATE_PING_PONG)
target_link_libraries(doca_immediate_ping_pong PRIVATE MPI::MPI_CXX CUDA::cudart CUDA::cuda_driver
    ${DOCA_PACKET_LIBRARIES} ${DOCA_PACKET_IBVERBS} ${DOCA_PACKET_MLX5})
add_test(NAME doca_immediate_cli_help COMMAND doca_immediate_ping_pong --help)
add_test(NAME doca_immediate_cli_invalid_visibility COMMAND doca_immediate_ping_pong --visibility invalid)
set_tests_properties(doca_immediate_cli_invalid_visibility PROPERTIES WILL_FAIL TRUE)

add_executable(mp_unit_doca_ping_pong_tests ${PROJECT_SOURCE_DIR}/src/core/sdk_queue_pair.cc ping_pong_tests.cu ../framework.cc)
target_include_directories(mp_unit_doca_ping_pong_tests PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_include_directories(mp_unit_doca_ping_pong_tests SYSTEM PRIVATE ${DOCA_PACKET_INCLUDE})
target_compile_definitions(mp_unit_doca_ping_pong_tests PRIVATE DOCA_ALLOW_EXPERIMENTAL_API)
target_link_libraries(mp_unit_doca_ping_pong_tests PRIVATE MPI::MPI_CXX CUDA::cudart CUDA::cuda_driver
    ${DOCA_PACKET_LIBRARIES} ${DOCA_PACKET_IBVERBS} ${DOCA_PACKET_MLX5})
add_test(NAME doca_stock_cli_help COMMAND mp_unit_doca_ping_pong_tests --help)
add_test(NAME doca_stock_cli_invalid_visibility COMMAND ${CMAKE_COMMAND} -E env
    MSCCLPP_DOCA_STOCK_VISIBILITY=invalid $<TARGET_FILE:mp_unit_doca_ping_pong_tests> --only-perf-tests)
set_tests_properties(doca_stock_cli_invalid_visibility PROPERTIES WILL_FAIL TRUE)

option(MSCCLPP_BUILD_DOCA_STOCK_EXPERIMENTS "Build independent opt-in stock DOCA latency experiments" OFF)
if(MSCCLPP_BUILD_DOCA_STOCK_EXPERIMENTS)
    foreach(experiment native4 parameters owner_local receive64 send16 cold_paths write4)
        set(target mp_unit_doca_stock_${experiment}_tests)
        string(TOUPPER "${experiment}" experiment_define)
        add_executable(${target} ${PROJECT_SOURCE_DIR}/src/core/sdk_queue_pair.cc ping_pong_tests.cu ../framework.cc)
        target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/include)
        target_include_directories(${target} SYSTEM PRIVATE ${DOCA_PACKET_INCLUDE})
        target_compile_definitions(${target} PRIVATE DOCA_ALLOW_EXPERIMENTAL_API MSCCLPP_DOCA_STOCK_${experiment_define})
        target_link_libraries(${target} PRIVATE MPI::MPI_CXX CUDA::cudart CUDA::cuda_driver
            ${DOCA_PACKET_LIBRARIES} ${DOCA_PACKET_IBVERBS} ${DOCA_PACKET_MLX5})
        add_test(NAME doca_stock_${experiment}_cli_help COMMAND ${target} --help)
    endforeach()
endif()

option(MSCCLPP_BUILD_DOCA_STOCK_PROFILE "Build the separately instrumented stock DOCA channel profiler" OFF)
if(MSCCLPP_BUILD_DOCA_STOCK_PROFILE)
    add_executable(mp_unit_doca_stock_profile_tests ${PROJECT_SOURCE_DIR}/src/core/sdk_queue_pair.cc ping_pong_tests.cu ../framework.cc)
    target_include_directories(mp_unit_doca_stock_profile_tests PRIVATE ${PROJECT_SOURCE_DIR}/include)
    target_include_directories(mp_unit_doca_stock_profile_tests SYSTEM PRIVATE ${DOCA_PACKET_INCLUDE})
    target_compile_definitions(mp_unit_doca_stock_profile_tests PRIVATE DOCA_ALLOW_EXPERIMENTAL_API MSCCLPP_DOCA_STOCK_PROFILE)
    target_link_libraries(mp_unit_doca_stock_profile_tests PRIVATE MPI::MPI_CXX CUDA::cudart CUDA::cuda_driver
        ${DOCA_PACKET_LIBRARIES} ${DOCA_PACKET_IBVERBS} ${DOCA_PACKET_MLX5})
    add_test(NAME doca_stock_profile_cli_help COMMAND mp_unit_doca_stock_profile_tests --help)
endif()

option(MSCCLPP_BUILD_DOCA_STOCK_FOLLOWUPS "Build independent stock DOCA CQ, BF-overlap and WQE-template experiments" OFF)
if(MSCCLPP_BUILD_PATH_PROFILE)
    add_executable(mp_unit_doca_path_profile_tests ${PROJECT_SOURCE_DIR}/src/core/sdk_queue_pair.cc ping_pong_tests.cu ../framework.cc)
    target_include_directories(mp_unit_doca_path_profile_tests PRIVATE ${PROJECT_SOURCE_DIR}/include)
    target_include_directories(mp_unit_doca_path_profile_tests SYSTEM PRIVATE ${DOCA_PACKET_INCLUDE})
    target_compile_definitions(mp_unit_doca_path_profile_tests PRIVATE DOCA_ALLOW_EXPERIMENTAL_API
        MSCCLPP_DOCA_STOCK_PROFILE MSCCLPP_PATH_PROFILE)
    target_link_libraries(mp_unit_doca_path_profile_tests PRIVATE MPI::MPI_CXX CUDA::cudart CUDA::cuda_driver
        ${DOCA_PACKET_LIBRARIES} ${DOCA_PACKET_IBVERBS} ${DOCA_PACKET_MLX5})
    add_test(NAME doca_path_profile_cli_help COMMAND mp_unit_doca_path_profile_tests --help)
    add_test(NAME doca_path_profile_cli_invalid_level COMMAND ${CMAKE_COMMAND} -E env
        MSCCLPP_PATH_PROFILE_LEVEL=invalid $<TARGET_FILE:mp_unit_doca_path_profile_tests> --only-perf-tests)
    set_tests_properties(doca_path_profile_cli_invalid_level PROPERTIES WILL_FAIL TRUE)
endif()
if(MSCCLPP_BUILD_DOCA_STOCK_FOLLOWUPS)
    foreach(experiment cqfast bf_overlap wqe_template)
        set(target mp_unit_doca_stock_${experiment}_tests)
        string(TOUPPER "${experiment}" experiment_define)
        add_executable(${target} ${PROJECT_SOURCE_DIR}/src/core/sdk_queue_pair.cc ping_pong_tests.cu ../framework.cc)
        target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/include)
        target_include_directories(${target} SYSTEM PRIVATE ${DOCA_PACKET_INCLUDE})
        target_compile_definitions(${target} PRIVATE DOCA_ALLOW_EXPERIMENTAL_API MSCCLPP_DOCA_STOCK_${experiment_define})
        target_link_libraries(${target} PRIVATE MPI::MPI_CXX CUDA::cudart CUDA::cuda_driver
            ${DOCA_PACKET_LIBRARIES} ${DOCA_PACKET_IBVERBS} ${DOCA_PACKET_MLX5})
        add_test(NAME doca_stock_${experiment}_cli_help COMMAND ${target} --help)
    endforeach()
endif()
