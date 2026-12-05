// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef KORPA_SM100_SCHED_HPP_
#define KORPA_SM100_SCHED_HPP_

#include <cstdint>

#include "../debug.hpp"

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ < 1000 || \
                               __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1100)
#error "korpa/sm100 requires an SM100-family (sm_100f/sm_100a/sm_103f/sm_103a) compilation target"
#endif

namespace korpa::sm100 {

// Request async cancellation of one unlaunched CTA (or cluster with broadcast when Mcast).
// Writes a 16B CLC response into SMEM; arm mbar_smem_addr with 16 expected tx bytes per receiving CTA.
template <bool Mcast = false>
__device__ __forceinline__ void clc_try_cancel(uint32_t resp_smem_addr, uint32_t mbar_smem_addr) {
  KORPA_EXPECT_SINGLE_LANE();
  KORPA_EXPECT_ALIGNED(resp_smem_addr, 16u);
  KORPA_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  if constexpr (!Mcast) {
    asm volatile(
        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%0], [%1];" ::"r"(
            resp_smem_addr),
        "r"(mbar_smem_addr)
        : "memory");
  } else {
    asm volatile(
        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 "
        "[%0], [%1];" ::"r"(resp_smem_addr),
        "r"(mbar_smem_addr)
        : "memory");
  }
}

// Decode a 16B SMEM CLC response after its mbarrier completes; fence_async_smem_cta() before reusing resp_smem_addr.
__device__ __forceinline__ bool clc_query_cancel_cta(uint32_t resp_smem_addr, uint32_t& cta_x, uint32_t& cta_y,
                                                     uint32_t& cta_z) {
  KORPA_EXPECT_ALIGNED(resp_smem_addr, 16u);
  uint32_t valid = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p1;\n\t"
      ".reg .b128 clc_result;\n\t"
      "ld.shared.b128 clc_result, [%4];\n\t"
      "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_result;\n\t"
      "selp.u32 %3, 1, 0, p1;\n\t"
      "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_result;\n\t"
      "}"
      : "=r"(cta_x), "=r"(cta_y), "=r"(cta_z), "=r"(valid)
      : "r"(resp_smem_addr)
      : "memory");
  return valid != 0u;
}

// Wait until primary-grid writes from the predecessor kernel are visible before issuing dependent global loads.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// Hint the scheduler that a dependent successor kernel may begin its prologue (successor must still call pdl_wait()).
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

}  // namespace korpa::sm100

#endif  // KORPA_SM100_SCHED_HPP_
