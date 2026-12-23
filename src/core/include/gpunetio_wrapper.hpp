// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_GPUNETIO_WRAPPER_HPP_
#define MSCCLPP_GPUNETIO_WRAPPER_HPP_

#if defined(MSCCLPP_USE_CUDA) && defined(USE_IBVERBS) && !defined(MSCCLPP_GPUNETIO_SDK)

#include <utility>

#include "gpunetio_funcs.hpp"

extern "C" {
#include "host/doca_gpunetio.h"
#include "host/doca_gpunetio_high_level.h"
#include "host/doca_verbs.h"
}

namespace mscclpp {

/// Runtime-loaded DOCA GPUNetIO host API.
///
/// libmscclpp does not link the DOCA GPUNetIO host library. It is loaded with `dlopen(RTLD_NOW | RTLD_LOCAL)` on the
/// first call, so its `doca_*` symbols never enter the global symbol scope and cannot clash with another DOCA library
/// in the process (e.g. the DOCA SDK or MRC's `libdoca_verbs.so`). The library is looked up in this order:
///   1. `libmscclpp_gpunetio.so.<SOVERSION>` in the directory containing libmscclpp.
///   2. `libmscclpp_gpunetio.so.<SOVERSION>` through the dynamic loader search path (RPATH, LD_LIBRARY_PATH, ...).
struct GpuNetIo {
  /// Function pointers to the loaded library, one per entry of MSCCLPP_GPUNETIO_FUNCS.
  struct Table {
#define MSCCLPP_GPUNETIO_DECLARE_PTR(func__) decltype(&::func__) func__ = nullptr;
    MSCCLPP_GPUNETIO_FUNCS(MSCCLPP_GPUNETIO_DECLARE_PTR)
#undef MSCCLPP_GPUNETIO_DECLARE_PTR
  };

  /// Loads the library and resolves the whole table on the first call, i.e. before any DOCA object is created. Throws
  /// a catchable mscclpp::Error if the library cannot be loaded or misses any required symbol, so an incompatible
  /// library is rejected up front instead of failing later (e.g. in a destructor). A failed call is retried by the
  /// next one. Once it has succeeded, it never throws.
  static const Table& table();

#define MSCCLPP_GPUNETIO_DEFINE_WRAPPER(func__)                                              \
  template <typename... Args>                                                                \
  static inline auto(func__)(Args && ... args) {                                             \
    static_assert(sizeof(&::func__) > 0, #func__ " is expected be a function, not a macro"); \
    return table().func__(std::forward<Args>(args)...);                                      \
  }
  MSCCLPP_GPUNETIO_FUNCS(MSCCLPP_GPUNETIO_DEFINE_WRAPPER)
#undef MSCCLPP_GPUNETIO_DEFINE_WRAPPER
};

}  // namespace mscclpp

#endif  // defined(MSCCLPP_USE_CUDA) && defined(USE_IBVERBS) && !defined(MSCCLPP_GPUNETIO_SDK)

#endif  // MSCCLPP_GPUNETIO_WRAPPER_HPP_
