// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef KORPA_SM100_TMA_HPP_
#define KORPA_SM100_TMA_HPP_

#include <cstdint>

#include "../debug.hpp"

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ < 1000 || \
                               __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1100)
#error "korpa/sm100 requires an SM100-family (sm_100f/sm_100a/sm_103f/sm_103a) compilation target"
#endif

namespace korpa::sm100 {

// L2 cache eviction priority descriptors for the TMA L2::cache_hint operand.
inline constexpr uint64_t kTmaL2EvictNormal = 0x1000000000000000ull;
inline constexpr uint64_t kTmaL2EvictFirst = 0x12F0000000000000ull;
inline constexpr uint64_t kTmaL2EvictLast = 0x14F0000000000000ull;

// Prefetch a 128-byte CUtensorMap descriptor into constant/L1 cache before entering the K-tile loop.
__device__ __forceinline__ void tma_prefetch(const void* tmap_ptr) {
  KORPA_EXPECT_SINGLE_LANE();
  KORPA_EXPECT(tmap_ptr != nullptr);
  const uint64_t addr = reinterpret_cast<uint64_t>(tmap_ptr);
  KORPA_EXPECT_ALIGNED(addr, 64u);
  asm volatile("prefetch.tensormap [%0];" ::"l"(addr) : "memory");
}

// Prefetch a 2D tensor tile into L2 cache ahead of mainloop TMA loads.
__device__ __forceinline__ void tma_prefetch_2d_l2(const void* tmap_ptr, int32_t c0, int32_t c1) {
  KORPA_EXPECT_SINGLE_LANE();
  KORPA_EXPECT(tmap_ptr != nullptr);
  KORPA_EXPECT_ALIGNED(reinterpret_cast<uintptr_t>(tmap_ptr), 64u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(tmap), "r"(c0), "r"(c1)
               : "memory");
}

// 2D TMA load. For CtaGroup == 2, clears bit 24 of mbar_smem_addr so both CTAs credit leader CTA 0's mbarrier.
template <int CtaGroup, bool Mcast = false>
__device__ __forceinline__ void tma_load_2d(uint32_t smem_dst, const void* tmap_ptr, uint32_t mbar_smem_addr,
                                            int32_t c0, int32_t c1, uint64_t l2_hint = kTmaL2EvictNormal,
                                            uint16_t cta_mask = 0u) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "tma_load_2d requires CtaGroup in {1, 2}");
  KORPA_EXPECT_SINGLE_LANE();
  KORPA_EXPECT_ALIGNED(smem_dst, 16u);
  KORPA_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  KORPA_EXPECT(tmap_ptr != nullptr);
  KORPA_EXPECT_ALIGNED(reinterpret_cast<uintptr_t>(tmap_ptr), 64u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  if constexpr (CtaGroup == 1 && !Mcast) {
    KORPA_EXPECT(cta_mask == 0u);
    (void)cta_mask;
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global."
        "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;" ::"r"(smem_dst),
        "l"(tmap), "r"(mbar_smem_addr), "r"(c0), "r"(c1), "l"(l2_hint)
        : "memory");
  } else if constexpr (CtaGroup == 1 && Mcast) {
    KORPA_EXPECT(cta_mask != 0u);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global."
        "mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
        "[%0], [%1, {%4, %5}], [%2], %3, %6;" ::"r"(smem_dst),
        "l"(tmap), "r"(mbar_smem_addr), "h"(cta_mask), "r"(c0), "r"(c1), "l"(l2_hint)
        : "memory");
  } else if constexpr (CtaGroup == 2 && !Mcast) {
    KORPA_EXPECT(cta_mask == 0u);
    (void)cta_mask;
    const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
    asm volatile(
        "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global."
        "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;" ::"r"(smem_dst),
        "l"(tmap), "r"(leader_mbar), "r"(c0), "r"(c1), "l"(l2_hint)
        : "memory");
  } else {
    KORPA_EXPECT(cta_mask != 0u);
    const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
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
  KORPA_EXPECT_SINGLE_LANE();
  KORPA_EXPECT_ALIGNED(smem_dst, 16u);
  KORPA_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  KORPA_EXPECT(tmap_ptr != nullptr);
  KORPA_EXPECT_ALIGNED(reinterpret_cast<uintptr_t>(tmap_ptr), 64u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  if constexpr (CtaGroup == 1) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global."
        "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;" ::"r"(smem_dst),
        "l"(tmap), "r"(mbar_smem_addr), "r"(c0), "r"(c1), "r"(c2), "l"(l2_hint)
        : "memory");
  } else {
    const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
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
  KORPA_EXPECT_SINGLE_LANE();
  KORPA_EXPECT_ALIGNED(smem_dst, 16u);
  KORPA_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  KORPA_EXPECT(tmap_ptr != nullptr);
  KORPA_EXPECT_ALIGNED(reinterpret_cast<uintptr_t>(tmap_ptr), 64u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  if constexpr (CtaGroup == 1 && !Mcast) {
    KORPA_EXPECT(cta_mask == 0u);
    (void)cta_mask;
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global."
        "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5, %6}], [%2], %7;" ::"r"(smem_dst),
        "l"(tmap), "r"(mbar_smem_addr), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(l2_hint)
        : "memory");
  } else if constexpr (CtaGroup == 1 && Mcast) {
    KORPA_EXPECT(cta_mask != 0u);
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global."
        "mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
        "[%0], [%1, {%4, %5, %6, %7}], [%2], %3, %8;" ::"r"(smem_dst),
        "l"(tmap), "r"(mbar_smem_addr), "h"(cta_mask), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(l2_hint)
        : "memory");
  } else if constexpr (CtaGroup == 2 && !Mcast) {
    KORPA_EXPECT(cta_mask == 0u);
    (void)cta_mask;
    const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
    asm volatile(
        "cp.async.bulk.tensor.4d.cta_group::2.shared::cluster.global."
        "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5, %6}], [%2], %7;" ::"r"(smem_dst),
        "l"(tmap), "r"(leader_mbar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(l2_hint)
        : "memory");
  } else {
    KORPA_EXPECT(cta_mask != 0u);
    const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
    asm volatile(
        "cp.async.bulk.tensor.4d.cta_group::2.shared::cluster.global."
        "mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
        "[%0], [%1, {%4, %5, %6, %7}], [%2], %3, %8;" ::"r"(smem_dst),
        "l"(tmap), "r"(leader_mbar), "h"(cta_mask), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(l2_hint)
        : "memory");
  }
}

// 2-row-atom SFB TMA multicast load for wide TileN in {192, 256} on a 2-CTA cluster.
// Each CTA loads one 128-row scale atom and multicasts it to both CTAs' [row_atom=0..1][k_block][512B] stages.
__device__ __forceinline__ void tma_load_4d_sfb2row_cta2_mcast(uint32_t smem_sfb_base, const void* sfb_tmap,
                                                               uint32_t mbar_smem_addr, uint32_t cta_idx,
                                                               uint32_t stage, uint32_t k_blocks_per_tile,
                                                               int32_t start_row_block, int32_t k_tile,
                                                               int32_t expert) {
  KORPA_EXPECT(cta_idx < 2u);
  KORPA_EXPECT(k_blocks_per_tile > 0u);
  const uint32_t atom_bytes = k_blocks_per_tile * 512u;
  const uint32_t stage_bytes = 2u * atom_bytes;
  const uint32_t smem_dst = smem_sfb_base + stage * stage_bytes + cta_idx * atom_bytes;
  tma_load_4d<2, true>(smem_dst, sfb_tmap, mbar_smem_addr, 0, k_tile * int32_t(k_blocks_per_tile),
                       start_row_block + int32_t(cta_idx), expert, kTmaL2EvictLast, 0x3u);
}

// Indexed 2D TMA Gather4 load. For CtaGroup == 2, clears bit 24 of mbar_smem_addr to credit leader CTA 0.
template <int CtaGroup, bool Mcast = false>
__device__ __forceinline__ void tma_load_2d_gather4(uint32_t smem_dst, const void* tmap_ptr, uint32_t mbar_smem_addr,
                                                    int32_t col, int32_t row0, int32_t row1, int32_t row2, int32_t row3,
                                                    uint16_t cta_mask = 0u) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "tma_load_2d_gather4 requires CtaGroup in {1, 2}");
  KORPA_EXPECT_SINGLE_LANE();
  KORPA_EXPECT_ALIGNED(smem_dst, 16u);
  KORPA_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  KORPA_EXPECT(tmap_ptr != nullptr);
  KORPA_EXPECT_ALIGNED(reinterpret_cast<uintptr_t>(tmap_ptr), 64u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  if constexpr (CtaGroup == 1 && !Mcast) {
    KORPA_EXPECT(cta_mask == 0u);
    (void)cta_mask;
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::"r"(smem_dst),
        "l"(tmap), "r"(col), "r"(row0), "r"(row1), "r"(row2), "r"(row3), "r"(mbar_smem_addr)
        : "memory");
  } else if constexpr (CtaGroup == 1 && Mcast) {
    KORPA_EXPECT(cta_mask != 0u);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes."
        "multicast::cluster [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;" ::"r"(smem_dst),
        "l"(tmap), "r"(col), "r"(row0), "r"(row1), "r"(row2), "r"(row3), "r"(mbar_smem_addr), "h"(cta_mask)
        : "memory");
  } else if constexpr (CtaGroup == 2 && !Mcast) {
    KORPA_EXPECT(cta_mask == 0u);
    (void)cta_mask;
    const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::2 "
        "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::"r"(smem_dst),
        "l"(tmap), "r"(col), "r"(row0), "r"(row1), "r"(row2), "r"(row3), "r"(leader_mbar)
        : "memory");
  } else {
    KORPA_EXPECT(cta_mask != 0u);
    const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes."
        "multicast::cluster.cta_group::2 [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;" ::"r"(smem_dst),
        "l"(tmap), "r"(col), "r"(row0), "r"(row1), "r"(row2), "r"(row3), "r"(leader_mbar), "h"(cta_mask)
        : "memory");
  }
}

// 2D/3D/5D TMA stores (bulk_group): call after fence_async_smem_cta() + sync; follow with tma_commit_store() + wait.
__device__ __forceinline__ void tma_store_2d_cta(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1) {
  KORPA_EXPECT_SINGLE_LANE();
  KORPA_EXPECT(tmap_ptr != nullptr);
  KORPA_EXPECT_ALIGNED(reinterpret_cast<uintptr_t>(tmap_ptr), 64u);
  KORPA_EXPECT_ALIGNED(smem_src, 16u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" ::"l"(tmap), "r"(smem_src),
               "r"(c0), "r"(c1)
               : "memory");
}

__device__ __forceinline__ void tma_store_3d_cta(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1,
                                                 int32_t c2) {
  KORPA_EXPECT_SINGLE_LANE();
  KORPA_EXPECT(tmap_ptr != nullptr);
  KORPA_EXPECT_ALIGNED(reinterpret_cast<uintptr_t>(tmap_ptr), 64u);
  KORPA_EXPECT_ALIGNED(smem_src, 16u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];" ::"l"(tmap),
               "r"(smem_src), "r"(c0), "r"(c1), "r"(c2)
               : "memory");
}

__device__ __forceinline__ void tma_store_5d_cta(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1,
                                                 int32_t c2, int32_t c3, int32_t c4) {
  KORPA_EXPECT_SINGLE_LANE();
  KORPA_EXPECT(tmap_ptr != nullptr);
  KORPA_EXPECT_ALIGNED(reinterpret_cast<uintptr_t>(tmap_ptr), 64u);
  KORPA_EXPECT_ALIGNED(smem_src, 16u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.tensor.5d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5, %6}], [%1];" ::"l"(tmap),
               "r"(smem_src), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4)
               : "memory");
}

// 2D/3D TMA bulk atomic reduce-add (FP16/BF16/FP32/S32/U32); track via tma_commit_store() + tma_wait_store_read<N>().
__device__ __forceinline__ void tma_reduce_add_2d_cta(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1) {
  KORPA_EXPECT_SINGLE_LANE();
  KORPA_EXPECT(tmap_ptr != nullptr);
  KORPA_EXPECT_ALIGNED(reinterpret_cast<uintptr_t>(tmap_ptr), 64u);
  KORPA_EXPECT_ALIGNED(smem_src, 16u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group [%0, {%2, %3}], [%1];" ::"l"(tmap),
               "r"(smem_src), "r"(c0), "r"(c1)
               : "memory");
}

__device__ __forceinline__ void tma_reduce_add_3d_cta(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1,
                                                      int32_t c2) {
  KORPA_EXPECT_SINGLE_LANE();
  KORPA_EXPECT(tmap_ptr != nullptr);
  KORPA_EXPECT_ALIGNED(reinterpret_cast<uintptr_t>(tmap_ptr), 64u);
  KORPA_EXPECT_ALIGNED(smem_src, 16u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.bulk_group [%0, {%2, %3, %4}], [%1];" ::"l"(tmap),
               "r"(smem_src), "r"(c0), "r"(c1), "r"(c2)
               : "memory");
}

// Seal prior bulk_group TMA stores into one commit group for pipelined read-completion waits.
__device__ __forceinline__ void tma_commit_store() {
  KORPA_EXPECT_SINGLE_LANE();
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

// Wait until at most MaxPendingGroups TMA store groups still read SMEM (0 before exit; N-1 for an N-stage ring).
template <int MaxPendingGroups>
__device__ __forceinline__ void tma_wait_store_read() {
  static_assert(MaxPendingGroups >= 0 && MaxPendingGroups <= 7);
  KORPA_EXPECT_SINGLE_LANE();
  asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(MaxPendingGroups) : "memory");
}

}  // namespace korpa::sm100

#endif  // KORPA_SM100_TMA_HPP_
