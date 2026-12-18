# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

add_subdirectory(csrc)

target_compile_definitions(mscclpp_py PRIVATE
  $<$<BOOL:${MSCCLPP_DISABLE_NB_LEAK_WARNINGS}>:MSCCLPP_DISABLE_NB_LEAK_WARNINGS>
)

add_custom_target(pytest_lib_copy ALL
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:mscclpp_py>
        ${CMAKE_CURRENT_SOURCE_DIR}/mscclpp
    DEPENDS mscclpp_py
)

if(MSCCLPP_BUILD_TESTS)
    add_subdirectory(test)
    add_custom_target(pytest_ext_copy ALL
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:mscclpp_py_test>
            ${CMAKE_CURRENT_SOURCE_DIR}/test/_cpp
        DEPENDS mscclpp_py_test
    )
endif()

if(TARGET mscclpp_ep_cpp)
    add_custom_target(ep_py_copy ALL
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:mscclpp_ep_cpp>
            ${CMAKE_CURRENT_SOURCE_DIR}/mscclpp
        DEPENDS mscclpp_ep_cpp
    )
endif()
