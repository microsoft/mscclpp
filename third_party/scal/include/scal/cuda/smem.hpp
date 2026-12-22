// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SMEM_HPP_
#define SCAL_CUDA_SMEM_HPP_

#include <cstdint>

#include "../debug.hpp"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#error "scal/cuda requires sm_80 or higher"
#endif

namespace scal::cuda {

// Explicit shared::cta 32-bit atomics (avoid generic-address ATOMS overhead).
__device__ __forceinline__ uint32_t smem_atom_add_u32_cta(uint32_t smem_addr, uint32_t val) {
  SCAL_EXPECT_ALIGNED(smem_addr, 4u);
  SCAL_PERTURB_POINT();
  uint32_t old;
  asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(smem_addr), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ void smem_red_add_u32_cta(uint32_t smem_addr, uint32_t val) {
  SCAL_EXPECT_ALIGNED(smem_addr, 4u);
  SCAL_PERTURB_POINT();
  asm volatile("red.release.cta.shared.add.u32 [%0], %1;" ::"r"(smem_addr), "r"(val) : "memory");
}

__device__ __forceinline__ void smem_atom_exch_u32_cta(uint32_t smem_addr, uint32_t val) {
  SCAL_EXPECT_ALIGNED(smem_addr, 4u);
  SCAL_PERTURB_POINT();
  asm volatile("atom.relaxed.cta.shared.exch.b32 _, [%0], %1;" ::"r"(smem_addr), "r"(val) : "memory");
}

// Explicit-order CTA-scope 32-bit shared::cta loads and stores (acquire/release/relaxed).
__device__ __forceinline__ uint32_t smem_load_acq_u32_cta(uint32_t smem_addr) {
  SCAL_EXPECT_ALIGNED(smem_addr, 4u);
  SCAL_PERTURB_POINT();
  uint32_t out;
  asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];" : "=r"(out) : "r"(smem_addr) : "memory");
  return out;
}

__device__ __forceinline__ uint32_t smem_load_relaxed_u32_cta(uint32_t smem_addr) {
  SCAL_EXPECT_ALIGNED(smem_addr, 4u);
  SCAL_PERTURB_POINT();
  uint32_t out;
  asm volatile("ld.relaxed.cta.shared::cta.u32 %0, [%1];" : "=r"(out) : "r"(smem_addr) : "memory");
  return out;
}

__device__ __forceinline__ void smem_store_release_u32_cta(uint32_t smem_addr, uint32_t val) {
  SCAL_EXPECT_ALIGNED(smem_addr, 4u);
  SCAL_PERTURB_POINT();
  asm volatile("st.release.cta.shared::cta.u32 [%0], %1;" ::"r"(smem_addr), "r"(val) : "memory");
}

__device__ __forceinline__ void smem_store_relaxed_u32_cta(uint32_t smem_addr, uint32_t val) {
  SCAL_EXPECT_ALIGNED(smem_addr, 4u);
  SCAL_PERTURB_POINT();
  asm volatile("st.relaxed.cta.shared::cta.u32 [%0], %1;" ::"r"(smem_addr), "r"(val) : "memory");
}

}  // namespace scal::cuda

#endif  // SCAL_CUDA_SMEM_HPP_
