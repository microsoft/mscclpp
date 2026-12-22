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

// Acquire loads of 32-bit and 64-bit global/peer flags and semaphore tokens (.gpu / .sys scope).
__device__ __forceinline__ uint32_t gmem_load_acq_u32_gpu(const uint32_t* ptr) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  uint32_t out;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(out) : "l"(ptr) : "memory");
  return out;
}

__device__ __forceinline__ uint32_t gmem_load_acq_u32_sys(const uint32_t* ptr) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  uint32_t out;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(out) : "l"(ptr) : "memory");
  return out;
}

__device__ __forceinline__ uint64_t gmem_load_acq_u64_gpu(const uint64_t* ptr) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  uint64_t out;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(out) : "l"(ptr) : "memory");
  return out;
}

__device__ __forceinline__ uint64_t gmem_load_acq_u64_sys(const uint64_t* ptr) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  uint64_t out;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(out) : "l"(ptr) : "memory");
  return out;
}

// Release stores of 32-bit and 64-bit global/peer flags and semaphore tokens (.gpu / .sys scope).
__device__ __forceinline__ void gmem_store_release_u32_gpu(uint32_t* ptr, uint32_t val) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void gmem_store_release_u32_sys(uint32_t* ptr, uint32_t val) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void gmem_store_release_u64_gpu(uint64_t* ptr, uint64_t val) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ void gmem_store_release_u64_sys(uint64_t* ptr, uint64_t val) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
}

// Relaxed strong loads of 32-bit and 64-bit global/peer flags (PTX §8.8 spin-wait / data-race-free flags).
__device__ __forceinline__ uint32_t gmem_load_relaxed_u32_gpu(const uint32_t* ptr) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  uint32_t out;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(out) : "l"(ptr) : "memory");
  return out;
}

__device__ __forceinline__ uint32_t gmem_load_relaxed_u32_sys(const uint32_t* ptr) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  uint32_t out;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(out) : "l"(ptr) : "memory");
  return out;
}

__device__ __forceinline__ uint64_t gmem_load_relaxed_u64_gpu(const uint64_t* ptr) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  uint64_t out;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(out) : "l"(ptr) : "memory");
  return out;
}

__device__ __forceinline__ uint64_t gmem_load_relaxed_u64_sys(const uint64_t* ptr) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  uint64_t out;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(out) : "l"(ptr) : "memory");
  return out;
}

// Relaxed strong stores of 32-bit and 64-bit global/peer flags (PTX §8.8 data-race-free signaling).
__device__ __forceinline__ void gmem_store_relaxed_u32_gpu(uint32_t* ptr, uint32_t val) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void gmem_store_relaxed_u32_sys(uint32_t* ptr, uint32_t val) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void gmem_store_relaxed_u64_gpu(uint64_t* ptr, uint64_t val) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ void gmem_store_relaxed_u64_sys(uint64_t* ptr, uint64_t val) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
}

// Non-returning atomic add on a 32-bit global/peer counter (release / relaxed, .gpu / .sys scope).
__device__ __forceinline__ void gmem_red_add_release_u32_gpu(uint32_t* ptr, uint32_t val = 1u) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void gmem_red_add_relaxed_u32_gpu(uint32_t* ptr, uint32_t val = 1u) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void gmem_red_add_release_u32_sys(uint32_t* ptr, uint32_t val = 1u) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  asm volatile("red.release.sys.global.add.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void gmem_red_add_relaxed_u32_sys(uint32_t* ptr, uint32_t val = 1u) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  asm volatile("red.relaxed.sys.global.add.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

// Non-returning atomic add on a 64-bit global/peer counter (release / relaxed, .gpu / .sys scope).
__device__ __forceinline__ void gmem_red_add_release_u64_gpu(uint64_t* ptr, uint64_t val = 1ull) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile("red.release.gpu.global.add.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ void gmem_red_add_relaxed_u64_gpu(uint64_t* ptr, uint64_t val = 1ull) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ void gmem_red_add_release_u64_sys(uint64_t* ptr, uint64_t val = 1ull) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile("red.release.sys.global.add.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ void gmem_red_add_relaxed_u64_sys(uint64_t* ptr, uint64_t val = 1ull) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile("red.relaxed.sys.global.add.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
}

// Fetch-add on a 32-bit global/peer counter (release / relaxed / acq_rel, .gpu / .sys scope).
__device__ __forceinline__ uint32_t gmem_atom_add_release_u32_gpu(uint32_t* ptr, uint32_t val = 1u) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  uint32_t old;
  asm volatile("atom.add.release.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ uint32_t gmem_atom_add_relaxed_u32_gpu(uint32_t* ptr, uint32_t val = 1u) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  uint32_t old;
  asm volatile("atom.add.relaxed.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ uint32_t gmem_atom_add_acq_rel_u32_gpu(uint32_t* ptr, uint32_t val = 1u) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  uint32_t old;
  asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ uint32_t gmem_atom_add_release_u32_sys(uint32_t* ptr, uint32_t val = 1u) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  uint32_t old;
  asm volatile("atom.add.release.sys.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ uint32_t gmem_atom_add_relaxed_u32_sys(uint32_t* ptr, uint32_t val = 1u) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  uint32_t old;
  asm volatile("atom.add.relaxed.sys.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ uint32_t gmem_atom_add_acq_rel_u32_sys(uint32_t* ptr, uint32_t val = 1u) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 4u);
  SCAL_PERTURB_POINT();
  uint32_t old;
  asm volatile("atom.add.acq_rel.sys.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
  return old;
}

// Fetch-add on a 64-bit global/peer counter (release / relaxed / acq_rel, .gpu / .sys scope).
__device__ __forceinline__ uint64_t gmem_atom_add_acq_rel_u64_gpu(uint64_t* ptr, uint64_t val = 1ull) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  uint64_t old;
  asm volatile("atom.add.acq_rel.gpu.global.u64 %0, [%1], %2;" : "=l"(old) : "l"(ptr), "l"(val) : "memory");
  return old;
}

__device__ __forceinline__ uint64_t gmem_atom_add_release_u64_sys(uint64_t* ptr, uint64_t val = 1ull) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  uint64_t old;
  asm volatile("atom.add.release.sys.global.u64 %0, [%1], %2;" : "=l"(old) : "l"(ptr), "l"(val) : "memory");
  return old;
}

__device__ __forceinline__ uint64_t gmem_atom_add_relaxed_u64_sys(uint64_t* ptr, uint64_t val = 1ull) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  uint64_t old;
  asm volatile("atom.add.relaxed.sys.global.u64 %0, [%1], %2;" : "=l"(old) : "l"(ptr), "l"(val) : "memory");
  return old;
}

__device__ __forceinline__ uint64_t gmem_atom_add_acq_rel_u64_sys(uint64_t* ptr, uint64_t val = 1ull) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 8u);
  SCAL_PERTURB_POINT();
  uint64_t old;
  asm volatile("atom.add.acq_rel.sys.global.u64 %0, [%1], %2;" : "=l"(old) : "l"(ptr), "l"(val) : "memory");
  return old;
}

}  // namespace scal::cuda

#endif  // SCAL_CUDA_GMEM_HPP_
