// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM100_SMEM_HPP_
#define SCAL_CUDA_SM100_SMEM_HPP_

#include <cstdint>

#include "../sm90/smem.hpp"

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ < 1000 || \
                               __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1100)
#error "scal/cuda/sm100 requires an sm_100f/sm_100a/sm_103f/sm_103a compilation target"
#endif

namespace scal::cuda::sm100 {

using sm90::smem_atom_add_u32_cta;
using sm90::smem_atom_exch_u32_cta;
using sm90::smem_load_acq_u32_cta;
using sm90::smem_load_relaxed_u32_cta;
using sm90::smem_red_add_u32_cta;
using sm90::smem_store_async_b32_cluster;
using sm90::smem_store_async_b32x2_cluster;
using sm90::smem_store_async_b32x4_cluster;
using sm90::smem_store_async_b64_cluster;
using sm90::smem_store_relaxed_u32_cta;
using sm90::smem_store_release_u32_cta;

// Hardware bulk zero-initialization of CTA shared memory (size must be a multiple of 8 bytes, PTX 8.6+).
__device__ __forceinline__ void smem_zero_cta(uint32_t smem_dst, uint64_t bytes) {
  SCAL_EXPECT_ALIGNED(smem_dst, 8u);
  SCAL_EXPECT(bytes <= 16777216ull && (bytes & 7ull) == 0ull);
  asm volatile("st.bulk.weak.shared::cta [%0], %1, 0;" ::"r"(smem_dst), "l"(bytes) : "memory");
}

}  // namespace scal::cuda::sm100

#endif  // SCAL_CUDA_SM100_SMEM_HPP_
