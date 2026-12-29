// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM100_GMEM_HPP_
#define SCAL_CUDA_SM100_GMEM_HPP_

#include <cstdint>

#include "../gmem.hpp"

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ < 1000 || \
                               __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1100)
#error "scal/cuda/sm100 requires an sm_100f/sm_100a/sm_103f/sm_103a compilation target"
#endif

namespace scal::cuda::sm100 {

using cuda::gmem_atom_add_acq_rel_u32_gpu;
using cuda::gmem_atom_add_acq_rel_u32_sys;
using cuda::gmem_atom_add_acq_rel_u64_gpu;
using cuda::gmem_atom_add_acq_rel_u64_sys;
using cuda::gmem_atom_add_relaxed_u32_gpu;
using cuda::gmem_atom_add_relaxed_u32_sys;
using cuda::gmem_atom_add_relaxed_u64_sys;
using cuda::gmem_atom_add_release_u32_gpu;
using cuda::gmem_atom_add_release_u32_sys;
using cuda::gmem_atom_add_release_u64_sys;
using cuda::gmem_load_acq_u32_gpu;
using cuda::gmem_load_acq_u32_sys;
using cuda::gmem_load_acq_u64_gpu;
using cuda::gmem_load_acq_u64_sys;
using cuda::gmem_load_relaxed_u32_gpu;
using cuda::gmem_load_relaxed_u32_sys;
using cuda::gmem_load_relaxed_u64_gpu;
using cuda::gmem_load_relaxed_u64_sys;
using cuda::gmem_red_add_relaxed_u32_gpu;
using cuda::gmem_red_add_relaxed_u32_sys;
using cuda::gmem_red_add_relaxed_u64_gpu;
using cuda::gmem_red_add_relaxed_u64_sys;
using cuda::gmem_red_add_release_u32_gpu;
using cuda::gmem_red_add_release_u32_sys;
using cuda::gmem_red_add_release_u64_gpu;
using cuda::gmem_red_add_release_u64_sys;
using cuda::gmem_store_relaxed_u32_gpu;
using cuda::gmem_store_relaxed_u32_sys;
using cuda::gmem_store_relaxed_u64_gpu;
using cuda::gmem_store_relaxed_u64_sys;
using cuda::gmem_store_release_u32_gpu;
using cuda::gmem_store_release_u32_sys;
using cuda::gmem_store_release_u64_gpu;
using cuda::gmem_store_release_u64_sys;

// 256-bit global load (8 x 32-bit registers, 32-byte aligned, SM100 PTX 8.8+).
__device__ __forceinline__ void gmem_load_256b_u32(const void* ptr, uint32_t (&out)[8]) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 32u);
  asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]), "=r"(out[4]), "=r"(out[5]), "=r"(out[6]),
                 "=r"(out[7])
               : "l"(ptr)
               : "memory");
}

// 256-bit global store (8 x 32-bit registers, 32-byte aligned, SM100 PTX 8.8+).
__device__ __forceinline__ void gmem_store_256b_u32(void* ptr, const uint32_t (&val)[8]) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 32u);
  asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(ptr), "r"(val[0]), "r"(val[1]), "r"(val[2]),
               "r"(val[3]), "r"(val[4]), "r"(val[5]), "r"(val[6]), "r"(val[7])
               : "memory");
}

// 256-bit global load (4 x 64-bit registers, 32-byte aligned, SM100 PTX 8.8+).
__device__ __forceinline__ void gmem_load_256b_u64(const void* ptr, uint64_t (&out)[4]) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 32u);
  asm volatile("ld.global.v4.b64 {%0,%1,%2,%3}, [%4];"
               : "=l"(out[0]), "=l"(out[1]), "=l"(out[2]), "=l"(out[3])
               : "l"(ptr)
               : "memory");
}

// 256-bit global store (4 x 64-bit registers, 32-byte aligned, SM100 PTX 8.8+).
__device__ __forceinline__ void gmem_store_256b_u64(void* ptr, const uint64_t (&val)[4]) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 32u);
  asm volatile("st.global.v4.b64 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "l"(val[0]), "l"(val[1]), "l"(val[2]), "l"(val[3])
               : "memory");
}

// Cache-operator 256-bit global loads (.cg L2-only, .cs streaming) and stores (.cs streaming, SM100 PTX 8.8+).
__device__ __forceinline__ void gmem_load_256b_cg_u32(const void* ptr, uint32_t (&out)[8]) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 32u);
  asm volatile("ld.global.cg.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]), "=r"(out[4]), "=r"(out[5]), "=r"(out[6]),
                 "=r"(out[7])
               : "l"(ptr)
               : "memory");
}

__device__ __forceinline__ void gmem_load_256b_cs_u32(const void* ptr, uint32_t (&out)[8]) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 32u);
  asm volatile("ld.global.cs.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]), "=r"(out[4]), "=r"(out[5]), "=r"(out[6]),
                 "=r"(out[7])
               : "l"(ptr)
               : "memory");
}

__device__ __forceinline__ void gmem_store_256b_cs_u32(void* ptr, const uint32_t (&val)[8]) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 32u);
  asm volatile("st.global.cs.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(ptr), "r"(val[0]), "r"(val[1]), "r"(val[2]),
               "r"(val[3]), "r"(val[4]), "r"(val[5]), "r"(val[6]), "r"(val[7])
               : "memory");
}

__device__ __forceinline__ void gmem_load_256b_cg_u64(const void* ptr, uint64_t (&out)[4]) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 32u);
  asm volatile("ld.global.cg.v4.b64 {%0,%1,%2,%3}, [%4];"
               : "=l"(out[0]), "=l"(out[1]), "=l"(out[2]), "=l"(out[3])
               : "l"(ptr)
               : "memory");
}

__device__ __forceinline__ void gmem_load_256b_cs_u64(const void* ptr, uint64_t (&out)[4]) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 32u);
  asm volatile("ld.global.cs.v4.b64 {%0,%1,%2,%3}, [%4];"
               : "=l"(out[0]), "=l"(out[1]), "=l"(out[2]), "=l"(out[3])
               : "l"(ptr)
               : "memory");
}

__device__ __forceinline__ void gmem_store_256b_cs_u64(void* ptr, const uint64_t (&val)[4]) {
  SCAL_EXPECT_PTR_ALIGNED(ptr, 32u);
  asm volatile("st.global.cs.v4.b64 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "l"(val[0]), "l"(val[1]), "l"(val[2]), "l"(val[3])
               : "memory");
}

}  // namespace scal::cuda::sm100

#endif  // SCAL_CUDA_SM100_GMEM_HPP_
