// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM100_TMA_HPP_
#define SCAL_CUDA_SM100_TMA_HPP_

#include <cstdint>

#include "../sm90/tma.hpp"

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ < 1000 || \
                               __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1100)
#error "scal/cuda/sm100 requires an sm_100f/sm_100a/sm_103f/sm_103a compilation target"
#endif

namespace scal::cuda::sm100 {

using sm90::kTmaL2EvictFirst;
using sm90::kTmaL2EvictLast;
using sm90::kTmaL2EvictNormal;
using sm90::tma_commit_store;
using sm90::tma_cp_fence_cluster;
using sm90::tma_cp_fence_cta;
using sm90::tma_cp_fence_gpu;
using sm90::tma_cp_fence_sys;
using sm90::tma_load_1d_cta;
using sm90::tma_load_1d_hint_cta;
using sm90::tma_load_4d_im2col;
using sm90::tma_prefetch;
using sm90::tma_prefetch_1d_l2;
using sm90::tma_prefetch_2d_l2;
using sm90::tma_prefetch_2d_l2_hint;
using sm90::tma_prefetch_3d_l2;
using sm90::tma_prefetch_3d_l2_hint;
using sm90::tma_prefetch_4d_l2;
using sm90::tma_prefetch_4d_l2_hint;
using sm90::tma_reduce_add_1d_bf16_cta;
using sm90::tma_reduce_add_1d_f16_cta;
using sm90::tma_reduce_add_1d_f32_cta;
using sm90::tma_reduce_add_1d_u32_cta;
using sm90::tma_reduce_add_2d_cta;
using sm90::tma_reduce_add_3d_cta;
using sm90::tma_replace_addr_cta;
using sm90::tma_replace_box_cta;
using sm90::tma_replace_dim_cta;
using sm90::tma_store_1d_cta;
using sm90::tma_store_2d_cta;
using sm90::tma_store_3d_cta;
using sm90::tma_store_4d_cta;
using sm90::tma_store_4d_im2col;
using sm90::tma_store_5d_cta;
using sm90::tma_wait_store;
using sm90::tma_wait_store_read;

// 2D TMA load. For CtaGroup == 2, clears bit 24 of mbar_smem_addr so both CTAs credit leader CTA 0's mbarrier.
template <int CtaGroup, bool Mcast = false>
__device__ __forceinline__ void tma_load_2d(uint32_t smem_dst, const void* tmap_ptr, uint32_t mbar_smem_addr,
                                            int32_t c0, int32_t c1, uint64_t l2_hint = kTmaL2EvictNormal,
                                            uint16_t cta_mask = 0u) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "tma_load_2d requires CtaGroup in {1, 2}");
  SCAL_EXPECT_ALIGNED(smem_dst, 16u);
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_PERTURB_POINT();
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  if constexpr (CtaGroup == 1 && !Mcast) {
    SCAL_EXPECT(cta_mask == 0u);
    SCAL_EXPECT(::scal::detail::tma_cta_owners_valid(smem_dst, mbar_smem_addr));
    (void)cta_mask;
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global."
        "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;" ::"r"(smem_dst),
        "l"(tmap), "r"(mbar_smem_addr), "r"(c0), "r"(c1), "l"(l2_hint)
        : "memory");
  } else if constexpr (CtaGroup == 1 && Mcast) {
    SCAL_EXPECT(::scal::detail::mcast_mask_valid(cta_mask));
    SCAL_EXPECT(::scal::detail::tma_cluster_owners_valid(smem_dst, mbar_smem_addr, false));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global."
        "mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
        "[%0], [%1, {%4, %5}], [%2], %3, %6;" ::"r"(smem_dst),
        "l"(tmap), "r"(mbar_smem_addr), "h"(cta_mask), "r"(c0), "r"(c1), "l"(l2_hint)
        : "memory");
  } else if constexpr (CtaGroup == 2 && !Mcast) {
    SCAL_EXPECT(cta_mask == 0u);
    SCAL_EXPECT((::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
    (void)cta_mask;
    const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
    SCAL_EXPECT(::scal::detail::tma_cluster_owners_valid(smem_dst, leader_mbar, true));
    asm volatile(
        "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global."
        "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;" ::"r"(smem_dst),
        "l"(tmap), "r"(leader_mbar), "r"(c0), "r"(c1), "l"(l2_hint)
        : "memory");
  } else {
    SCAL_EXPECT(::scal::detail::mcast_mask_valid(cta_mask));
    SCAL_EXPECT((::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
    const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
    SCAL_EXPECT(::scal::detail::tma_cluster_owners_valid(smem_dst, leader_mbar, true));
    asm volatile(
        "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global."
        "mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
        "[%0], [%1, {%4, %5}], [%2], %3, %6;" ::"r"(smem_dst),
        "l"(tmap), "r"(leader_mbar), "h"(cta_mask), "r"(c0), "r"(c1), "l"(l2_hint)
        : "memory");
  }
}

// 3D TMA load. For CtaGroup == 2, clears bit 24 of mbar_smem_addr so both CTAs credit leader CTA 0's mbarrier.
template <int CtaGroup>
__device__ __forceinline__ void tma_load_3d(uint32_t smem_dst, const void* tmap_ptr, uint32_t mbar_smem_addr,
                                            int32_t c0, int32_t c1, int32_t c2, uint64_t l2_hint = kTmaL2EvictNormal) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "tma_load_3d requires CtaGroup in {1, 2}");
  SCAL_EXPECT_ALIGNED(smem_dst, 16u);
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_PERTURB_POINT();
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  if constexpr (CtaGroup == 1) {
    SCAL_EXPECT(::scal::detail::tma_cluster_owners_valid(smem_dst, mbar_smem_addr, false));
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global."
        "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;" ::"r"(smem_dst),
        "l"(tmap), "r"(mbar_smem_addr), "r"(c0), "r"(c1), "r"(c2), "l"(l2_hint)
        : "memory");
  } else {
    SCAL_EXPECT((::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
    const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
    SCAL_EXPECT(::scal::detail::tma_cluster_owners_valid(smem_dst, leader_mbar, true));
    asm volatile(
        "cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global."
        "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;" ::"r"(smem_dst),
        "l"(tmap), "r"(leader_mbar), "r"(c0), "r"(c1), "r"(c2), "l"(l2_hint)
        : "memory");
  }
}

// 4D TMA load. For CtaGroup == 2, clears bit 24 of mbar_smem_addr so both CTAs credit leader CTA 0's mbarrier.
template <int CtaGroup, bool Mcast = false>
__device__ __forceinline__ void tma_load_4d(uint32_t smem_dst, const void* tmap_ptr, uint32_t mbar_smem_addr,
                                            int32_t c0, int32_t c1, int32_t c2, int32_t c3,
                                            uint64_t l2_hint = kTmaL2EvictNormal, uint16_t cta_mask = 0u) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "tma_load_4d requires CtaGroup in {1, 2}");
  SCAL_EXPECT_ALIGNED(smem_dst, 16u);
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_PERTURB_POINT();
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  if constexpr (CtaGroup == 1 && !Mcast) {
    SCAL_EXPECT(cta_mask == 0u);
    SCAL_EXPECT(::scal::detail::tma_cluster_owners_valid(smem_dst, mbar_smem_addr, false));
    (void)cta_mask;
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global."
        "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5, %6}], [%2], %7;" ::"r"(smem_dst),
        "l"(tmap), "r"(mbar_smem_addr), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(l2_hint)
        : "memory");
  } else if constexpr (CtaGroup == 1 && Mcast) {
    SCAL_EXPECT(::scal::detail::mcast_mask_valid(cta_mask));
    SCAL_EXPECT(::scal::detail::tma_cluster_owners_valid(smem_dst, mbar_smem_addr, false));
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global."
        "mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
        "[%0], [%1, {%4, %5, %6, %7}], [%2], %3, %8;" ::"r"(smem_dst),
        "l"(tmap), "r"(mbar_smem_addr), "h"(cta_mask), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(l2_hint)
        : "memory");
  } else if constexpr (CtaGroup == 2 && !Mcast) {
    SCAL_EXPECT(cta_mask == 0u);
    SCAL_EXPECT((::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
    (void)cta_mask;
    const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
    SCAL_EXPECT(::scal::detail::tma_cluster_owners_valid(smem_dst, leader_mbar, true));
    asm volatile(
        "cp.async.bulk.tensor.4d.cta_group::2.shared::cluster.global."
        "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5, %6}], [%2], %7;" ::"r"(smem_dst),
        "l"(tmap), "r"(leader_mbar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(l2_hint)
        : "memory");
  } else {
    SCAL_EXPECT(::scal::detail::mcast_mask_valid(cta_mask));
    SCAL_EXPECT((::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
    const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
    SCAL_EXPECT(::scal::detail::tma_cluster_owners_valid(smem_dst, leader_mbar, true));
    asm volatile(
        "cp.async.bulk.tensor.4d.cta_group::2.shared::cluster.global."
        "mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
        "[%0], [%1, {%4, %5, %6, %7}], [%2], %3, %8;" ::"r"(smem_dst),
        "l"(tmap), "r"(leader_mbar), "h"(cta_mask), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(l2_hint)
        : "memory");
  }
}

// Indexed 2D TMA Gather4 load. For CtaGroup == 2, clears bit 24 of mbar_smem_addr to credit leader CTA 0.
template <int CtaGroup, bool Mcast = false>
__device__ __forceinline__ void tma_load_2d_gather4(uint32_t smem_dst, const void* tmap_ptr, uint32_t mbar_smem_addr,
                                                    int32_t col, int32_t row0, int32_t row1, int32_t row2, int32_t row3,
                                                    uint16_t cta_mask = 0u) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "tma_load_2d_gather4 requires CtaGroup in {1, 2}");
  SCAL_EXPECT_ALIGNED(smem_dst, 16u);
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_PERTURB_POINT();
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  if constexpr (CtaGroup == 1 && !Mcast) {
    SCAL_EXPECT(cta_mask == 0u);
    SCAL_EXPECT(::scal::detail::tma_cta_owners_valid(smem_dst, mbar_smem_addr));
    (void)cta_mask;
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::"r"(smem_dst),
        "l"(tmap), "r"(col), "r"(row0), "r"(row1), "r"(row2), "r"(row3), "r"(mbar_smem_addr)
        : "memory");
  } else if constexpr (CtaGroup == 1 && Mcast) {
    SCAL_EXPECT(::scal::detail::mcast_mask_valid(cta_mask));
    SCAL_EXPECT(::scal::detail::tma_cluster_owners_valid(smem_dst, mbar_smem_addr, false));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes."
        "multicast::cluster [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;" ::"r"(smem_dst),
        "l"(tmap), "r"(col), "r"(row0), "r"(row1), "r"(row2), "r"(row3), "r"(mbar_smem_addr), "h"(cta_mask)
        : "memory");
  } else if constexpr (CtaGroup == 2 && !Mcast) {
    SCAL_EXPECT(cta_mask == 0u);
    SCAL_EXPECT((::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
    (void)cta_mask;
    const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
    SCAL_EXPECT(::scal::detail::tma_cluster_owners_valid(smem_dst, leader_mbar, true));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::2 "
        "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::"r"(smem_dst),
        "l"(tmap), "r"(col), "r"(row0), "r"(row1), "r"(row2), "r"(row3), "r"(leader_mbar)
        : "memory");
  } else {
    SCAL_EXPECT(::scal::detail::mcast_mask_valid(cta_mask));
    SCAL_EXPECT((::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
    const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
    SCAL_EXPECT(::scal::detail::tma_cluster_owners_valid(smem_dst, leader_mbar, true));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes."
        "multicast::cluster.cta_group::2 [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;" ::"r"(smem_dst),
        "l"(tmap), "r"(col), "r"(row0), "r"(row1), "r"(row2), "r"(row3), "r"(leader_mbar), "h"(cta_mask)
        : "memory");
  }
}

// Indexed 2D TMA Scatter4 store (divides 2D SMEM tile into 4 non-contiguous rows in global memory, PTX 8.6+).
__device__ __forceinline__ void tma_store_2d_scatter4_cta(const void* tmap_ptr, uint32_t smem_src, int32_t col,
                                                          int32_t row0, int32_t row1, int32_t row2, int32_t row3) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_EXPECT_ALIGNED(smem_src, 16u);
  SCAL_PERTURB_POINT();
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile::scatter4.bulk_group [%0, {%2, %3, %4, %5, %6}], [%1];" ::"l"(
          tmap),
      "r"(smem_src), "r"(col), "r"(row0), "r"(row1), "r"(row2), "r"(row3)
      : "memory");
}

}  // namespace scal::cuda::sm100

#endif  // SCAL_CUDA_SM100_TMA_HPP_
