// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM100_TMEM_HPP_
#define SCAL_CUDA_SM100_TMEM_HPP_

#include <cstdint>

#include "../../debug.hpp"

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ < 1000 || \
                               __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1100)
#error "scal/cuda/sm100 requires an sm_100f/sm_100a/sm_103f/sm_103a compilation target"
#endif

namespace scal::cuda::sm100 {

// Allocate TMEM columns and write base address to smem_dst (one warp per CTA; both CTAs when CtaGroup == 2).
template <int CtaGroup>
__device__ __forceinline__ void tmem_alloc(uint32_t smem_dst, uint32_t num_cols) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "tmem_alloc requires CtaGroup in {1, 2}");
  SCAL_EXPECT_ALIGNED(smem_dst, 4u);
  SCAL_EXPECT_WARP_UNIFORM(num_cols);
  SCAL_EXPECT(num_cols >= 32u && num_cols <= 512u && (num_cols & (num_cols - 1u)) == 0u);
  if constexpr (CtaGroup == 1) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_dst), "r"(num_cols)
                 : "memory");
  } else {
    SCAL_EXPECT((::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_dst), "r"(num_cols)
                 : "memory");
  }
}

// Relinquish TMEM allocation permit before deallocating so other CTAs on the SM can allocate TMEM.
template <int CtaGroup>
__device__ __forceinline__ void tmem_relinquish() {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "tmem_relinquish requires CtaGroup in {1, 2}");
  if constexpr (CtaGroup == 1) {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  } else {
    SCAL_EXPECT((::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
}

// Deallocate TMEM columns in the allocating warp after all TMEM accesses complete (after cluster_sync for CtaGroup==2).
template <int CtaGroup>
__device__ __forceinline__ void tmem_dealloc(uint32_t tmem_base, uint32_t num_cols) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "tmem_dealloc requires CtaGroup in {1, 2}");
  SCAL_EXPECT_WARP_UNIFORM(tmem_base);
  SCAL_EXPECT_WARP_UNIFORM(num_cols);
  SCAL_EXPECT(num_cols >= 32u && num_cols <= 512u && (num_cols & (num_cols - 1u)) == 0u);
  SCAL_EXPECT((tmem_base >> 16) == 0u && (tmem_base & 31u) == 0u && (tmem_base & 0xffffu) < 512u);
  if constexpr (CtaGroup == 1) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem_base), "r"(num_cols) : "memory");
  } else {
    SCAL_EXPECT((::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(tmem_base), "r"(num_cols) : "memory");
  }
}

// Store 32-bit words per lane into 32 TMEM datapaths x Width columns; follow with tmem_wait_store().
template <int Width>
__device__ __forceinline__ void tmem_store_32x32b(uint32_t tmem_addr, const uint32_t (&words)[Width]) {
  static_assert(Width == 2 || Width == 4 || Width == 8 || Width == 16 || Width == 32,
                "tmem_store_32x32b requires Width in {2, 4, 8, 16, 32}");
  SCAL_EXPECT_WARP_UNIFORM(tmem_addr);
  SCAL_EXPECT((tmem_addr >> 16) < 128u && ((tmem_addr >> 16) & 31u) == 0u);
  SCAL_EXPECT(32u * ::scal::detail::linear_warp_in_wg() <= (tmem_addr >> 16) &&
              (tmem_addr >> 16) + 32u <= 32u * (::scal::detail::linear_warp_in_wg() + 1u));
  SCAL_EXPECT((tmem_addr & 0xffffu) <= 512u - static_cast<uint32_t>(Width));
  if constexpr (Width == 2) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x2.b32 [%0], {%1,%2};" ::"r"(tmem_addr), "r"(words[0]), "r"(words[1])
                 : "memory");
  } else if constexpr (Width == 4) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};" ::"r"(tmem_addr), "r"(words[0]),
                 "r"(words[1]), "r"(words[2]), "r"(words[3])
                 : "memory");
  } else if constexpr (Width == 8) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(tmem_addr),
                 "r"(words[0]), "r"(words[1]), "r"(words[2]), "r"(words[3]), "r"(words[4]), "r"(words[5]),
                 "r"(words[6]), "r"(words[7])
                 : "memory");
  } else if constexpr (Width == 16) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 "
        "[%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(tmem_addr),
        "r"(words[0]), "r"(words[1]), "r"(words[2]), "r"(words[3]), "r"(words[4]), "r"(words[5]), "r"(words[6]),
        "r"(words[7]), "r"(words[8]), "r"(words[9]), "r"(words[10]), "r"(words[11]), "r"(words[12]), "r"(words[13]),
        "r"(words[14]), "r"(words[15])
        : "memory");
  } else {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x32.b32 "
        "[%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
        "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(tmem_addr),
        "r"(words[0]), "r"(words[1]), "r"(words[2]), "r"(words[3]), "r"(words[4]), "r"(words[5]), "r"(words[6]),
        "r"(words[7]), "r"(words[8]), "r"(words[9]), "r"(words[10]), "r"(words[11]), "r"(words[12]), "r"(words[13]),
        "r"(words[14]), "r"(words[15]), "r"(words[16]), "r"(words[17]), "r"(words[18]), "r"(words[19]), "r"(words[20]),
        "r"(words[21]), "r"(words[22]), "r"(words[23]), "r"(words[24]), "r"(words[25]), "r"(words[26]), "r"(words[27]),
        "r"(words[28]), "r"(words[29]), "r"(words[30]), "r"(words[31])
        : "memory");
  }
}

// 16-datapath TMEM store in 16x256b register layout; follow with tmem_wait_store().
template <int Width>
__device__ __forceinline__ void tmem_store_16x256b(uint32_t tmem_addr, const uint32_t (&words)[Width * 4]) {
  static_assert(Width == 1 || Width == 2 || Width == 4, "tmem_store_16x256b requires Width in {1, 2, 4}");
  SCAL_EXPECT_WARP_UNIFORM(tmem_addr);
  SCAL_EXPECT((tmem_addr >> 16) < 128u && ((tmem_addr >> 16) & 15u) == 0u);
  SCAL_EXPECT(32u * ::scal::detail::linear_warp_in_wg() <= (tmem_addr >> 16) &&
              (tmem_addr >> 16) + 16u <= 32u * (::scal::detail::linear_warp_in_wg() + 1u));
  SCAL_EXPECT((tmem_addr & 0xffffu) <= 512u - static_cast<uint32_t>(Width * 8));
  if constexpr (Width == 1) {
    asm volatile("tcgen05.st.sync.aligned.16x256b.x1.b32 [%0], {%1,%2,%3,%4};" ::"r"(tmem_addr), "r"(words[0]),
                 "r"(words[1]), "r"(words[2]), "r"(words[3])
                 : "memory");
  } else if constexpr (Width == 2) {
    asm volatile("tcgen05.st.sync.aligned.16x256b.x2.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(tmem_addr),
                 "r"(words[0]), "r"(words[1]), "r"(words[2]), "r"(words[3]), "r"(words[4]), "r"(words[5]),
                 "r"(words[6]), "r"(words[7])
                 : "memory");
  } else {
    asm volatile(
        "tcgen05.st.sync.aligned.16x256b.x4.b32 "
        "[%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(tmem_addr),
        "r"(words[0]), "r"(words[1]), "r"(words[2]), "r"(words[3]), "r"(words[4]), "r"(words[5]), "r"(words[6]),
        "r"(words[7]), "r"(words[8]), "r"(words[9]), "r"(words[10]), "r"(words[11]), "r"(words[12]), "r"(words[13]),
        "r"(words[14]), "r"(words[15])
        : "memory");
  }
}

// Wait for prior tcgen05.st instructions issued by this warp to complete in TMEM.
__device__ __forceinline__ void tmem_wait_store() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }

// Load Width 32-bit columns per lane from 32 TMEM datapaths; follow with tmem_wait_load().
template <int Width>
__device__ __forceinline__ void tmem_load_32x32b(uint32_t tmem_addr, uint32_t (&out)[Width]) {
  static_assert(Width == 2 || Width == 4 || Width == 8 || Width == 16 || Width == 32,
                "tmem_load_32x32b requires Width in {2, 4, 8, 16, 32}");
  SCAL_EXPECT_WARP_UNIFORM(tmem_addr);
  SCAL_EXPECT((tmem_addr >> 16) < 128u && ((tmem_addr >> 16) & 31u) == 0u);
  SCAL_EXPECT(32u * ::scal::detail::linear_warp_in_wg() <= (tmem_addr >> 16) &&
              (tmem_addr >> 16) + 32u <= 32u * (::scal::detail::linear_warp_in_wg() + 1u));
  SCAL_EXPECT((tmem_addr & 0xffffu) <= 512u - static_cast<uint32_t>(Width));
  if constexpr (Width == 2) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x2.b32 {%0,%1}, [%2];"
                 : "=r"(out[0]), "=r"(out[1])
                 : "r"(tmem_addr)
                 : "memory");
  } else if constexpr (Width == 4) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
                 : "r"(tmem_addr)
                 : "memory");
  } else if constexpr (Width == 8) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]), "=r"(out[4]), "=r"(out[5]), "=r"(out[6]),
                   "=r"(out[7])
                 : "r"(tmem_addr)
                 : "memory");
  } else if constexpr (Width == 16) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]), "=r"(out[4]), "=r"(out[5]), "=r"(out[6]),
          "=r"(out[7]), "=r"(out[8]), "=r"(out[9]), "=r"(out[10]), "=r"(out[11]), "=r"(out[12]), "=r"(out[13]),
          "=r"(out[14]), "=r"(out[15])
        : "r"(tmem_addr)
        : "memory");
  } else {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]), "=r"(out[4]), "=r"(out[5]), "=r"(out[6]),
          "=r"(out[7]), "=r"(out[8]), "=r"(out[9]), "=r"(out[10]), "=r"(out[11]), "=r"(out[12]), "=r"(out[13]),
          "=r"(out[14]), "=r"(out[15]), "=r"(out[16]), "=r"(out[17]), "=r"(out[18]), "=r"(out[19]), "=r"(out[20]),
          "=r"(out[21]), "=r"(out[22]), "=r"(out[23]), "=r"(out[24]), "=r"(out[25]), "=r"(out[26]), "=r"(out[27]),
          "=r"(out[28]), "=r"(out[29]), "=r"(out[30]), "=r"(out[31])
        : "r"(tmem_addr)
        : "memory");
  }
}

// 16-datapath TMEM load in stmatrix.x4.trans lane order: per 8-col group, lane t gets rows t/4 and t/4+8 at cols
// 2*(t%4), 2*(t%4)+1. Call twice (row_base +0 and +16) for 32 rows; follow with tmem_wait_load().
template <int Width>
__device__ __forceinline__ void tmem_load_16x256b(uint32_t tmem_addr, uint32_t (&out)[Width * 4]) {
  static_assert(Width == 1 || Width == 2 || Width == 4, "tmem_load_16x256b requires Width in {1, 2, 4}");
  SCAL_EXPECT_WARP_UNIFORM(tmem_addr);
  SCAL_EXPECT((tmem_addr >> 16) < 128u && ((tmem_addr >> 16) & 15u) == 0u);
  SCAL_EXPECT(32u * ::scal::detail::linear_warp_in_wg() <= (tmem_addr >> 16) &&
              (tmem_addr >> 16) + 16u <= 32u * (::scal::detail::linear_warp_in_wg() + 1u));
  SCAL_EXPECT((tmem_addr & 0xffffu) <= 512u - static_cast<uint32_t>(Width * 8));
  if constexpr (Width == 1) {
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
                 : "r"(tmem_addr)
                 : "memory");
  } else if constexpr (Width == 2) {
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x2.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]), "=r"(out[4]), "=r"(out[5]), "=r"(out[6]),
                   "=r"(out[7])
                 : "r"(tmem_addr)
                 : "memory");
  } else {
    asm volatile(
        "tcgen05.ld.sync.aligned.16x256b.x4.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]), "=r"(out[4]), "=r"(out[5]), "=r"(out[6]),
          "=r"(out[7]), "=r"(out[8]), "=r"(out[9]), "=r"(out[10]), "=r"(out[11]), "=r"(out[12]), "=r"(out[13]),
          "=r"(out[14]), "=r"(out[15])
        : "r"(tmem_addr)
        : "memory");
  }
}

// Wait for prior tcgen05.ld instructions issued by this warp to complete into registers.
__device__ __forceinline__ void tmem_wait_load() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }

// Transposed 4x(8x8) BF16/FP16 SMEM store (pad BF16 SMEM stride by +8 elems for bank-conflict-free writes).
__device__ __forceinline__ void stmatrix_store_x4_trans_b16(uint32_t smem_addr, uint32_t w0, uint32_t w1, uint32_t w2,
                                                            uint32_t w3) {
  SCAL_EXPECT_ALIGNED(smem_addr, 16u);
  asm volatile("stmatrix.sync.aligned.x4.trans.m8n8.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(smem_addr), "r"(w0), "r"(w1),
               "r"(w2), "r"(w3)
               : "memory");
}

// Transposed 4x(16x8) 8-bit (FP8/INT8) SMEM store.
__device__ __forceinline__ void stmatrix_store_m16n8_x4_trans_b8(uint32_t smem_addr, uint32_t w0, uint32_t w1,
                                                                 uint32_t w2, uint32_t w3) {
  SCAL_EXPECT_ALIGNED(smem_addr, 16u);
  asm volatile("stmatrix.sync.aligned.m16n8.x4.trans.shared.b8 [%0], {%1,%2,%3,%4};" ::"r"(smem_addr), "r"(w0), "r"(w1),
               "r"(w2), "r"(w3)
               : "memory");
}

}  // namespace scal::cuda::sm100

#endif  // SCAL_CUDA_SM100_TMEM_HPP_
