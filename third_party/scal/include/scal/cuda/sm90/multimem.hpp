// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM90_MULTIMEM_HPP_
#define SCAL_CUDA_SM90_MULTIMEM_HPP_

#include <cstdint>

#include "../../debug.hpp"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900)
#error "scal/cuda/sm90 requires sm_90 or higher"
#endif

namespace scal::cuda::sm90 {

// 128-bit NVLS multicast load+reduce-add of 8 packed BF16 elements (v4.bf16x2).
__device__ __forceinline__ void multimem_ld_reduce_bf16x8(const void* mc_ptr, uint32_t (&out)[4]) {
  SCAL_EXPECT_PTR_ALIGNED(mc_ptr, 16u);
  SCAL_PERTURB_POINT();
  asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
               : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
               : "l"(mc_ptr)
               : "memory");
}

// 128-bit NVLS multicast load+reduce-add of 8 packed FP16 elements (v4.f16x2).
__device__ __forceinline__ void multimem_ld_reduce_f16x8(const void* mc_ptr, uint32_t (&out)[4]) {
  SCAL_EXPECT_PTR_ALIGNED(mc_ptr, 16u);
  SCAL_PERTURB_POINT();
  asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f16x2 {%0,%1,%2,%3}, [%4];"
               : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
               : "l"(mc_ptr)
               : "memory");
}

// 128-bit NVLS multicast load+reduce-add of 4 FP32 elements (v4.f32).
__device__ __forceinline__ void multimem_ld_reduce_f32x4(const void* mc_ptr, uint32_t (&out)[4]) {
  SCAL_EXPECT_PTR_ALIGNED(mc_ptr, 16u);
  SCAL_PERTURB_POINT();
  asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
               : "l"(mc_ptr)
               : "memory");
}

// 128-bit NVLS multicast broadcast stores (BF16x8, FP16x8, FP32x4).
__device__ __forceinline__ void multimem_store_bf16x8(void* mc_ptr, const uint32_t (&val)[4]) {
  SCAL_EXPECT_PTR_ALIGNED(mc_ptr, 16u);
  SCAL_PERTURB_POINT();
  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};" ::"l"(mc_ptr), "r"(val[0]), "r"(val[1]),
               "r"(val[2]), "r"(val[3])
               : "memory");
}

__device__ __forceinline__ void multimem_store_f16x8(void* mc_ptr, const uint32_t (&val)[4]) {
  SCAL_EXPECT_PTR_ALIGNED(mc_ptr, 16u);
  SCAL_PERTURB_POINT();
  asm volatile("multimem.st.relaxed.sys.global.v4.f16x2 [%0], {%1,%2,%3,%4};" ::"l"(mc_ptr), "r"(val[0]), "r"(val[1]),
               "r"(val[2]), "r"(val[3])
               : "memory");
}

__device__ __forceinline__ void multimem_store_f32x4(void* mc_ptr, const uint32_t (&val)[4]) {
  SCAL_EXPECT_PTR_ALIGNED(mc_ptr, 16u);
  SCAL_PERTURB_POINT();
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(mc_ptr), "r"(val[0]), "r"(val[1]),
               "r"(val[2]), "r"(val[3])
               : "memory");
}

// NVLS switch group-barrier arrival: atomic multicast add on shared arrival counter (release / relaxed).
__device__ __forceinline__ void multimem_red_add_release_u64_sys(void* mc_ptr, uint64_t val = 1ull) {
  SCAL_EXPECT_PTR_ALIGNED(mc_ptr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile("multimem.red.release.sys.global.add.u64 [%0], %1;" ::"l"(mc_ptr), "l"(val) : "memory");
}

__device__ __forceinline__ void multimem_red_add_relaxed_u64_sys(void* mc_ptr, uint64_t val = 1ull) {
  SCAL_EXPECT_PTR_ALIGNED(mc_ptr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile("multimem.red.relaxed.sys.global.add.u64 [%0], %1;" ::"l"(mc_ptr), "l"(val) : "memory");
}

}  // namespace scal::cuda::sm90

#endif  // SCAL_CUDA_SM90_MULTIMEM_HPP_
