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

/// Runtime-loaded DOCA GPUNetIO host API.
///
/// libmscclpp does not link the DOCA GPUNetIO host library. It is loaded with `dlopen(RTLD_NOW | RTLD_LOCAL)` on the
/// first call, so its `doca_*` symbols never enter the global symbol scope and cannot clash with another DOCA library
/// in the process (e.g. the DOCA SDK or MRC's `libdoca_verbs.so`). The library is looked up in this order:
///   1. `MSCCLPP_GPUNETIO_SO`, if set.
///   2. `libmscclpp_gpunetio.so.<SOVERSION>` in the directory containing libmscclpp.
///   3. `libmscclpp_gpunetio.so.<SOVERSION>` and `libmscclpp_gpunetio.so` through the dynamic loader search path.
struct GpuNetIo {
 private:
  static void* dlsym(const char* symbol);

 public:
#define REGISTER_GPUNETIO_FUNC(func__)                                                        \
  template <typename... Args>                                                                 \
  static inline auto(func__)(Args && ... args) {                                              \
    static_assert(sizeof(&::func__) > 0, #func__ " is expected be a function, not a macro");  \
    static const auto impl = reinterpret_cast<decltype(&::func__)>(GpuNetIo::dlsym(#func__)); \
    return impl(std::forward<Args>(args)...);                                                 \
  }

  REGISTER_GPUNETIO_FUNC(doca_gpu_create)
  REGISTER_GPUNETIO_FUNC(doca_gpu_destroy)
  REGISTER_GPUNETIO_FUNC(doca_verbs_dev_open)
  REGISTER_GPUNETIO_FUNC(doca_verbs_dev_close)
  REGISTER_GPUNETIO_FUNC(doca_gpu_verbs_create_qp_hl)
  REGISTER_GPUNETIO_FUNC(doca_gpu_verbs_destroy_qp_hl)
  REGISTER_GPUNETIO_FUNC(doca_gpu_verbs_get_qp_dev)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_get_qpn)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_modify)
  REGISTER_GPUNETIO_FUNC(doca_verbs_ah_attr_create)
  REGISTER_GPUNETIO_FUNC(doca_verbs_ah_attr_destroy)
  REGISTER_GPUNETIO_FUNC(doca_verbs_ah_attr_set_gid)
  REGISTER_GPUNETIO_FUNC(doca_verbs_ah_attr_set_dlid)
  REGISTER_GPUNETIO_FUNC(doca_verbs_ah_attr_set_sl)
  REGISTER_GPUNETIO_FUNC(doca_verbs_ah_attr_set_sgid_index)
  REGISTER_GPUNETIO_FUNC(doca_verbs_ah_attr_set_hop_limit)
  REGISTER_GPUNETIO_FUNC(doca_verbs_ah_attr_set_addr_type)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_create)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_destroy)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_next_state)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_port_num)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_allow_remote_write)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_allow_remote_read)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_atomic_mode)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_rq_psn)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_sq_psn)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_dest_qp_num)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_path_mtu)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_ah_attr)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_min_rnr_timer)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_max_dest_rd_atomic)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_ack_timeout)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_retry_cnt)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_rnr_retry)
  REGISTER_GPUNETIO_FUNC(doca_verbs_qp_attr_set_max_rd_atomic)

#undef REGISTER_GPUNETIO_FUNC
};

}  // namespace mscclpp

#endif  // defined(MSCCLPP_USE_CUDA) && defined(USE_IBVERBS)

#endif  // MSCCLPP_GPUNETIO_WRAPPER_HPP_
