// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_GMEM_HPP_
#define SCAL_CUDA_GMEM_HPP_

#include <cstdint>

#include "../debug.hpp"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#error "scal/cuda requires sm_80 or higher"
#endif

namespace scal::cuda {

// System-scope acquire load of a 64-bit global/peer semaphore token.
__device__ __forceinline__ uint64_t gmem_load_acq_u64_sys(const uint64_t* ptr) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  uint64_t out;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(out) : "l"(ptr) : "memory");
  return out;
}

// GPU-scope acquire load of a 32-bit global flag (pairs with gmem_red_add_u32_gpu).
__device__ __forceinline__ uint32_t gmem_load_acq_u32_gpu(const uint32_t* ptr) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  uint32_t out;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(out) : "l"(ptr) : "memory");
  return out;
}

// System-scope release store of a 64-bit global/peer semaphore token.
__device__ __forceinline__ void gmem_store_rel_u64_sys(uint64_t* ptr, uint64_t val) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
}

// System-scope non-returning atomic add to a global/peer 64-bit semaphore counter.
template <bool Release = true>
__device__ __forceinline__ void gmem_red_add_u64_sys(uint64_t* ptr, uint64_t val = 1ull) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  if constexpr (Release) {
    asm volatile("red.release.sys.global.add.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
  } else {
    asm volatile("red.relaxed.sys.global.add.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
  }
}

// System-scope fetch-add on a 64-bit global/peer counter (release or relaxed).
template <bool Release = true>
__device__ __forceinline__ uint64_t gmem_atom_add_u64_sys(uint64_t* ptr, uint64_t val = 1ull) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  uint64_t old;
  if constexpr (Release) {
    asm volatile("atom.add.release.sys.global.u64 %0, [%1], %2;" : "=l"(old) : "l"(ptr), "l"(val) : "memory");
  } else {
    asm volatile("atom.add.relaxed.sys.global.u64 %0, [%1], %2;" : "=l"(old) : "l"(ptr), "l"(val) : "memory");
  }
  return old;
}

// GPU-scope non-returning atomic add on a 32-bit global counter (release or relaxed, intra-GPU CTA signaling).
template <bool Release = true>
__device__ __forceinline__ void gmem_red_add_u32_gpu(uint32_t* ptr, uint32_t val = 1u) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  if constexpr (Release) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
  } else {
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
  }
}

}  // namespace scal::cuda

#endif  // SCAL_CUDA_GMEM_HPP_
