// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM90_SMEM_HPP_
#define SCAL_CUDA_SM90_SMEM_HPP_

#include <cstdint>

#include "../smem.hpp"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900)
#error "scal/cuda/sm90 requires sm_90 or higher"
#endif

namespace scal::cuda::sm90 {

using cuda::smem_atom_add_u32_cta;
using cuda::smem_atom_exch_u32_cta;
using cuda::smem_load_acq_u32_cta;
using cuda::smem_load_relaxed_u32_cta;
using cuda::smem_red_add_u32_cta;
using cuda::smem_store_relaxed_u32_cta;
using cuda::smem_store_release_u32_cta;

// Async cluster SMEM store with remote mbarrier tx-byte completion (32-bit, SM90+ / PTX 8.1+).
__device__ __forceinline__ void smem_store_async_b32_cluster(uint32_t smem_dst, uint32_t mbar_smem_addr,
                                                             uint32_t target_cta_rank, uint32_t val) {
  SCAL_EXPECT_ALIGNED(smem_dst, 4u);
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT(::scal::detail::cluster_size() > 1u && target_cta_rank < ::scal::detail::cluster_size());
  SCAL_PERTURB_POINT();
  asm volatile(
      "{\n\t"
      ".reg .b32 rem_dst, rem_bar;\n\t"
      "mapa.shared::cluster.u32 rem_dst, %0, %2;\n\t"
      "mapa.shared::cluster.u32 rem_bar, %1, %2;\n\t"
      "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [rem_dst], %3, [rem_bar];\n\t"
      "}" ::"r"(smem_dst),
      "r"(mbar_smem_addr), "r"(target_cta_rank), "r"(val)
      : "memory");
}

// Async cluster SMEM store with remote mbarrier tx-byte completion (64-bit, SM90+ / PTX 8.1+).
__device__ __forceinline__ void smem_store_async_b64_cluster(uint32_t smem_dst, uint32_t mbar_smem_addr,
                                                             uint32_t target_cta_rank, uint64_t val) {
  SCAL_EXPECT_ALIGNED(smem_dst, 8u);
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT(::scal::detail::cluster_size() > 1u && target_cta_rank < ::scal::detail::cluster_size());
  SCAL_PERTURB_POINT();
  asm volatile(
      "{\n\t"
      ".reg .b32 rem_dst, rem_bar;\n\t"
      "mapa.shared::cluster.u32 rem_dst, %0, %2;\n\t"
      "mapa.shared::cluster.u32 rem_bar, %1, %2;\n\t"
      "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b64 [rem_dst], %3, [rem_bar];\n\t"
      "}" ::"r"(smem_dst),
      "r"(mbar_smem_addr), "r"(target_cta_rank), "l"(val)
      : "memory");
}

// Async cluster SMEM store with remote mbarrier tx-byte completion (v2.b32 / 64-bit, SM90+ / PTX 8.1+).
__device__ __forceinline__ void smem_store_async_b32x2_cluster(uint32_t smem_dst, uint32_t mbar_smem_addr,
                                                               uint32_t target_cta_rank, uint32_t v0, uint32_t v1) {
  SCAL_EXPECT_ALIGNED(smem_dst, 8u);
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT(::scal::detail::cluster_size() > 1u && target_cta_rank < ::scal::detail::cluster_size());
  SCAL_PERTURB_POINT();
  asm volatile(
      "{\n\t"
      ".reg .b32 rem_dst, rem_bar;\n\t"
      "mapa.shared::cluster.u32 rem_dst, %0, %2;\n\t"
      "mapa.shared::cluster.u32 rem_bar, %1, %2;\n\t"
      "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [rem_dst], {%3, %4}, [rem_bar];\n\t"
      "}" ::"r"(smem_dst),
      "r"(mbar_smem_addr), "r"(target_cta_rank), "r"(v0), "r"(v1)
      : "memory");
}

// Async cluster SMEM store with remote mbarrier tx-byte completion (v4.b32 / 128-bit, SM90+ / PTX 8.1+).
__device__ __forceinline__ void smem_store_async_b32x4_cluster(uint32_t smem_dst, uint32_t mbar_smem_addr,
                                                               uint32_t target_cta_rank, uint32_t v0, uint32_t v1,
                                                               uint32_t v2, uint32_t v3) {
  SCAL_EXPECT_ALIGNED(smem_dst, 16u);
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT(::scal::detail::cluster_size() > 1u && target_cta_rank < ::scal::detail::cluster_size());
  SCAL_PERTURB_POINT();
  asm volatile(
      "{\n\t"
      ".reg .b32 rem_dst, rem_bar;\n\t"
      "mapa.shared::cluster.u32 rem_dst, %0, %2;\n\t"
      "mapa.shared::cluster.u32 rem_bar, %1, %2;\n\t"
      "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [rem_dst], {%3, %4, %5, %6}, [rem_bar];\n\t"
      "}" ::"r"(smem_dst),
      "r"(mbar_smem_addr), "r"(target_cta_rank), "r"(v0), "r"(v1), "r"(v2), "r"(v3)
      : "memory");
}

}  // namespace scal::cuda::sm90

#endif  // SCAL_CUDA_SM90_SMEM_HPP_
