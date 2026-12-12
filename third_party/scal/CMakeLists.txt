# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

cmake_minimum_required(VERSION 3.24)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/scal/version.hpp" _scal_version_hpp)

string(REGEX MATCH "#define SCAL_VERSION_MAJOR ([0-9]+)" _scal_major_matched "${_scal_version_hpp}")
if(NOT _scal_major_matched)
  message(FATAL_ERROR "Failed to parse SCAL_VERSION_MAJOR from include/scal/version.hpp")
endif()
set(SCAL_VERSION_MAJOR "${CMAKE_MATCH_1}")

string(REGEX MATCH "#define SCAL_VERSION_MINOR ([0-9]+)" _scal_minor_matched "${_scal_version_hpp}")
if(NOT _scal_minor_matched)
  message(FATAL_ERROR "Failed to parse SCAL_VERSION_MINOR from include/scal/version.hpp")
endif()
set(SCAL_VERSION_MINOR "${CMAKE_MATCH_1}")

string(REGEX MATCH "#define SCAL_VERSION_PATCH ([0-9]+)" _scal_patch_matched "${_scal_version_hpp}")
if(NOT _scal_patch_matched)
  message(FATAL_ERROR "Failed to parse SCAL_VERSION_PATCH from include/scal/version.hpp")
endif()
set(SCAL_VERSION_PATCH "${CMAKE_MATCH_1}")

project(
  scal
  VERSION ${SCAL_VERSION_MAJOR}.${SCAL_VERSION_MINOR}.${SCAL_VERSION_PATCH}
  LANGUAGES CXX
)

add_library(scal INTERFACE)
add_library(scal::scal ALIAS scal)

target_compile_features(scal INTERFACE cxx_std_17)

target_include_directories(scal INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
