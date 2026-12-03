// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_GPUNETIO_WRAPPER_HPP_
#define MSCCLPP_GPUNETIO_WRAPPER_HPP_

#if defined(MSCCLPP_USE_CUDA) && defined(USE_IBVERBS)

#include <utility>

extern "C" {
#include "host/doca_gpunetio.h"
#include "host/doca_gpunetio_high_level.h"
#include "host/doca_verbs.h"
}

namespace mscclpp {

// The DOCA GPUNetIO host API used by MSCCL++. Every function listed here must be exported by the loaded library.
#define MSCCLPP_GPUNETIO_FUNCS(X)              \
  X(doca_gpu_create)                           \
  X(doca_gpu_destroy)                          \
  X(doca_verbs_dev_open)                       \
  X(doca_verbs_dev_close)                      \
  X(doca_gpu_verbs_create_qp_hl)               \
  X(doca_gpu_verbs_destroy_qp_hl)              \
  X(doca_gpu_verbs_get_qp_dev)                 \
  X(doca_verbs_qp_get_qpn)                     \
  X(doca_verbs_qp_modify)                      \
  X(doca_verbs_ah_attr_create)                 \
  X(doca_verbs_ah_attr_destroy)                \
  X(doca_verbs_ah_attr_set_gid)                \
  X(doca_verbs_ah_attr_set_dlid)               \
  X(doca_verbs_ah_attr_set_sl)                 \
  X(doca_verbs_ah_attr_set_sgid_index)         \
  X(doca_verbs_ah_attr_set_hop_limit)          \
  X(doca_verbs_ah_attr_set_addr_type)          \
  X(doca_verbs_qp_attr_create)                 \
  X(doca_verbs_qp_attr_destroy)                \
  X(doca_verbs_qp_attr_set_next_state)         \
  X(doca_verbs_qp_attr_set_port_num)           \
  X(doca_verbs_qp_attr_set_allow_remote_write) \
  X(doca_verbs_qp_attr_set_allow_remote_read)  \
  X(doca_verbs_qp_attr_set_atomic_mode)        \
  X(doca_verbs_qp_attr_set_rq_psn)             \
  X(doca_verbs_qp_attr_set_sq_psn)             \
  X(doca_verbs_qp_attr_set_dest_qp_num)        \
  X(doca_verbs_qp_attr_set_path_mtu)           \
  X(doca_verbs_qp_attr_set_ah_attr)            \
  X(doca_verbs_qp_attr_set_min_rnr_timer)      \
  X(doca_verbs_qp_attr_set_max_dest_rd_atomic) \
  X(doca_verbs_qp_attr_set_ack_timeout)        \
  X(doca_verbs_qp_attr_set_retry_cnt)          \
  X(doca_verbs_qp_attr_set_rnr_retry)          \
  X(doca_verbs_qp_attr_set_max_rd_atomic)

/// Runtime-loaded DOCA GPUNetIO host API.
///
/// libmscclpp does not link the DOCA GPUNetIO host library. It is loaded with `dlopen(RTLD_NOW | RTLD_LOCAL)` on the
/// first call, so its `doca_*` symbols never enter the global symbol scope and cannot clash with another DOCA library
/// in the process (e.g. the DOCA SDK or MRC's `libdoca_verbs.so`). The library is looked up in this order:
///   1. `MSCCLPP_GPUNETIO_SO`, if set.
///   2. `libmscclpp_gpunetio.so.<SOVERSION>` in the directory containing libmscclpp.
///   3. `libmscclpp_gpunetio.so.<SOVERSION>` and `libmscclpp_gpunetio.so` through the dynamic loader search path.
///   4. `libmscclpp_gpunetio.so.<SOVERSION>` in the library directory of the configured install prefix.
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

#endif  // defined(MSCCLPP_USE_CUDA) && defined(USE_IBVERBS)

#endif  // MSCCLPP_GPUNETIO_WRAPPER_HPP_
