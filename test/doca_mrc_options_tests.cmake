# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

function(check_renamed_option old_name new_name)
    foreach(value IN ITEMS ON OFF)
        execute_process(
            COMMAND "${CMAKE_COMMAND}" -S "${SOURCE_DIR}" -B "${TEST_BINARY_DIR}/${old_name}-${value}"
                    "-D${old_name}=${value}"
            RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 30)
        if("${result}" STREQUAL "0" OR NOT error MATCHES "${old_name} was renamed to" OR NOT error MATCHES "${new_name}")
            message(FATAL_ERROR "Expected ${old_name}=${value} to report its replacement ${new_name}.\n${output}\n${error}")
        endif()
    endforeach()
endfunction()

check_renamed_option(MSCCLPP_BUILD_DOCA_RCX MSCCLPP_BUILD_DOCA_MRC)
check_renamed_option(MSCCLPP_USE_DOCA_RCX MSCCLPP_USE_DOCA_MRC)
check_renamed_option(MSCCLPP_DOCA_RCX_MRC_EXPORT MSCCLPP_DOCA_MRC_NATIVE_EXPORT)
