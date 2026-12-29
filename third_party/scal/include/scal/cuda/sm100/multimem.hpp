// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM100_MULTIMEM_HPP_
#define SCAL_CUDA_SM100_MULTIMEM_HPP_

#include <cstdint>

#include "../sm90/multimem.hpp"

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ < 1000 || \
                               __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1100)
#error "scal/cuda/sm100 requires an sm_100f/sm_100a/sm_103f/sm_103a compilation target"
#endif

namespace scal::cuda::sm100 {

using sm90::multimem_ld_reduce_bf16x8;
using sm90::multimem_ld_reduce_f16x8;
using sm90::multimem_ld_reduce_f32x4;
using sm90::multimem_red_add_relaxed_u64_sys;
using sm90::multimem_red_add_release_u64_sys;
using sm90::multimem_store_bf16x8;
using sm90::multimem_store_f16x8;
using sm90::multimem_store_f32x4;

// 128-bit NVLS multicast load+reduce-add of 16 packed FP8 E4M3 elements (optional .acc::f16 accumulator).
template <bool AccF16 = false>
__device__ __forceinline__ void multimem_ld_reduce_e4m3x16(const void* mc_ptr, uint32_t (&out)[4]) {
  SCAL_EXPECT_PTR_ALIGNED(mc_ptr, 16u);
  SCAL_PERTURB_POINT();
  if constexpr (AccF16) {
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f16.v4.e4m3x4 {%0,%1,%2,%3}, [%4];"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
                 : "l"(mc_ptr)
                 : "memory");
  } else {
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.e4m3x4 {%0,%1,%2,%3}, [%4];"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
                 : "l"(mc_ptr)
                 : "memory");
  }
}

// 128-bit NVLS multicast load+reduce-add of 16 packed FP8 E5M2 elements (optional .acc::f16 accumulator).
template <bool AccF16 = false>
__device__ __forceinline__ void multimem_ld_reduce_e5m2x16(const void* mc_ptr, uint32_t (&out)[4]) {
  SCAL_EXPECT_PTR_ALIGNED(mc_ptr, 16u);
  SCAL_PERTURB_POINT();
  if constexpr (AccF16) {
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f16.v4.e5m2x4 {%0,%1,%2,%3}, [%4];"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
                 : "l"(mc_ptr)
                 : "memory");
  } else {
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.e5m2x4 {%0,%1,%2,%3}, [%4];"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
                 : "l"(mc_ptr)
                 : "memory");
  }
}

__device__ __forceinline__ void multimem_store_e4m3x16(void* mc_ptr, const uint32_t (&val)[4]) {
  SCAL_EXPECT_PTR_ALIGNED(mc_ptr, 16u);
  SCAL_PERTURB_POINT();
  asm volatile("multimem.st.relaxed.sys.global.v4.e4m3x4 [%0], {%1,%2,%3,%4};" ::"l"(mc_ptr), "r"(val[0]), "r"(val[1]),
               "r"(val[2]), "r"(val[3])
               : "memory");
}

__device__ __forceinline__ void multimem_store_e5m2x16(void* mc_ptr, const uint32_t (&val)[4]) {
  SCAL_EXPECT_PTR_ALIGNED(mc_ptr, 16u);
  SCAL_PERTURB_POINT();
  asm volatile("multimem.st.relaxed.sys.global.v4.e5m2x4 [%0], {%1,%2,%3,%4};" ::"l"(mc_ptr), "r"(val[0]), "r"(val[1]),
               "r"(val[2]), "r"(val[3])
               : "memory");
}

}  // namespace scal::cuda::sm100

#endif  // SCAL_CUDA_SM100_MULTIMEM_HPP_
