# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

cmake_minimum_required(VERSION 3.24)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/korpa/version.hpp" _korpa_version_hpp)

string(REGEX MATCH "#define KORPA_VERSION_MAJOR ([0-9]+)" _korpa_major_matched "${_korpa_version_hpp}")
if(NOT _korpa_major_matched)
  message(FATAL_ERROR "Failed to parse KORPA_VERSION_MAJOR from include/korpa/version.hpp")
endif()
set(KORPA_VERSION_MAJOR "${CMAKE_MATCH_1}")

string(REGEX MATCH "#define KORPA_VERSION_MINOR ([0-9]+)" _korpa_minor_matched "${_korpa_version_hpp}")
if(NOT _korpa_minor_matched)
  message(FATAL_ERROR "Failed to parse KORPA_VERSION_MINOR from include/korpa/version.hpp")
endif()
set(KORPA_VERSION_MINOR "${CMAKE_MATCH_1}")

string(REGEX MATCH "#define KORPA_VERSION_PATCH ([0-9]+)" _korpa_patch_matched "${_korpa_version_hpp}")
if(NOT _korpa_patch_matched)
  message(FATAL_ERROR "Failed to parse KORPA_VERSION_PATCH from include/korpa/version.hpp")
endif()
set(KORPA_VERSION_PATCH "${CMAKE_MATCH_1}")

project(
  korpa
  VERSION ${KORPA_VERSION_MAJOR}.${KORPA_VERSION_MINOR}.${KORPA_VERSION_PATCH}
  LANGUAGES CXX
)

add_library(korpa INTERFACE)
add_library(korpa::korpa ALIAS korpa)

target_compile_features(korpa INTERFACE cxx_std_17)

target_include_directories(korpa INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
