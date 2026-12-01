// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_DOCA_CHECKS_HPP_
#define MSCCLPP_DOCA_CHECKS_HPP_

#include <doca_error.h>

#include "logger.hpp"

#define MSCCLPP_DOCA_THROW(expr, ...)                                                                                  \
  do {                                                                                                                 \
    doca_error_t status__ = (expr);                                                                                    \
    if (status__ != DOCA_SUCCESS) {                                                                                    \
      THROW(::mscclpp::NET, ::mscclpp::Error, ::mscclpp::ErrorCode::SystemError, "DOCA GPUNetIO call failed: ", #expr, \
            " (", status__, ")" __VA_OPT__(, ": ", ) __VA_ARGS__);                                                     \
    }                                                                                                                  \
  } while (0)

#endif  // MSCCLPP_DOCA_CHECKS_HPP_
