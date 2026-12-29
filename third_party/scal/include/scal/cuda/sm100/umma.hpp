// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM100_UMMA_HPP_
#define SCAL_CUDA_SM100_UMMA_HPP_

#include <cstdint>

#include "../../debug.hpp"
#include "sync.hpp"

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ < 1000 || \
                               __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1100)
#error "scal/cuda/sm100 requires an sm_100f/sm_100a/sm_103f/sm_103a compilation target"
#endif

namespace scal::cuda::sm100 {

// Compute SMEM descriptor offsets in 32-bit 16-byte units (`base_lo + offset16`) and OR the constant high word;
// 64-bit signed byte addition triggers UIADD3.64 + USHF.R.S32.HI on the MMA issue path.

// Invariant low 32-bit base word for SM100 SMEM descriptors (LBO=1 at bit 16, 14-bit 16B-aligned SMEM base).
__host__ __device__ __forceinline__ constexpr uint32_t desc_base_lo_smem(uint32_t smem_addr) {
  SCAL_EXPECT_ALIGNED(smem_addr, 16u);
  return (1u << 16) | ((smem_addr >> 4) & 0x3fffu);
}

// 64-bit SW128 K-major data SMEM descriptor (default SBO = 64 in 16B units, 128B swizzle, v1).
__host__ __device__ __forceinline__ constexpr uint64_t desc_smem_sw128_u16(uint32_t base_lo, uint32_t offset16,
                                                                           uint32_t sbo16 = 64u) {
  const uint32_t hi = (2u << 29) | (1u << 14) | (sbo16 & 0x3fffu);  // 0x40004040u when sbo16 == 64u
  const uint32_t low = base_lo + offset16;
  return (uint64_t{hi} << 32) | low;
}
static_assert(desc_smem_sw128_u16(desc_base_lo_smem(0x100u), 0x20u) == 0x4000404000010030ull,
              "desc_smem_sw128_u16 default SBO bitfield mismatch");
static_assert(desc_smem_sw128_u16(desc_base_lo_smem(0u), 0u, 128u) == 0x4000408000010000ull,
              "desc_smem_sw128_u16 custom SBO bitfield mismatch");

// 64-bit unswizzled scale-factor SMEM descriptor for UTCCP (SBO = 8 in 16B units; offset16 = atom_index * 32).
__host__ __device__ __forceinline__ constexpr uint64_t desc_smem_scale_u16(uint32_t base_lo, uint32_t offset16) {
  constexpr uint32_t kHigh = (1u << 14) | 8u;  // 0x00004008u
  const uint32_t low = base_lo + offset16;
  return (uint64_t{kHigh} << 32) | low;
}
static_assert(desc_smem_scale_u16(desc_base_lo_smem(0x200u), 32u) == 0x0000400800010040ull,
              "desc_smem_scale_u16 bitfield mismatch");

// 32-bit UMMA idesc for MXFP4 (E2M1) x MXFP8 (E4M3) -> FP32 with UE8M0 scales.
// [4:5]=b_sf_id, [7:9]=a_fmt(5), [10:12]=b_fmt(0), [17:22]=N/8, [23]=UE8M0(1), [24:28]=M/16, [29:30]=a_sf_id.
// tmem_sfa/tmem_sfb carry sf_id in bits [30:31].
__host__ __device__ __forceinline__ constexpr uint32_t desc_idesc_mxfp4_mxfp8(uint32_t cluster_size,
                                                                              uint32_t valid_rows, uint32_t tmem_sfa,
                                                                              uint32_t tmem_sfb) {
  SCAL_EXPECT(cluster_size == 1u || cluster_size == 2u);
  SCAL_EXPECT(valid_rows >= 1u && valid_rows <= 256u);
  const uint32_t n_div_8 = ((valid_rows + 15u) / 16u) * 2u;
  return ((8u * cluster_size) << 24) | (1u << 23) | (n_div_8 << 17) | (5u << 7) | ((tmem_sfa >> 1) & 0x60000000u) |
         ((tmem_sfb >> 26) & 0x00000030u);
}
static_assert(desc_idesc_mxfp4_mxfp8(1u, 128u, 0u, 0u) == 0x08a00280u,
              "desc_idesc_mxfp4_mxfp8 1-CTA bitfield mismatch");
static_assert(desc_idesc_mxfp4_mxfp8(2u, 128u, 3u << 30, 2u << 30) == 0x70a002a0u,
              "desc_idesc_mxfp4_mxfp8 2-CTA sf_id bitfield mismatch");

// 32-bit UMMA idesc for MXFP4 (E2M1) x MXFP4 (E2M1) -> FP32 with UE8M0 scales (PTX ISA Table 55, dense K=64).
// [4:5]=b_sf_id, [7:9]=a_fmt(1), [10:11]=b_fmt(1), [17:22]=N/8, [23:24]=UE8M0(1), [27:28]=M/128, [29:30]=a_sf_id.
__host__ __device__ __forceinline__ constexpr uint32_t desc_idesc_mxf4(uint32_t cluster_size, uint32_t valid_rows,
                                                                       uint32_t tmem_sfa, uint32_t tmem_sfb) {
  SCAL_EXPECT(cluster_size == 1u || cluster_size == 2u);
  SCAL_EXPECT(valid_rows >= 1u && valid_rows <= 256u);
  const uint32_t n_div_8 = ((valid_rows + 15u) / 16u) * 2u;
  return ((cluster_size & 3u) << 27) | (1u << 23) | (n_div_8 << 17) | (1u << 10) | (1u << 7) |
         ((tmem_sfa >> 1) & 0x60000000u) | ((tmem_sfb >> 26) & 0x00000030u);
}
static_assert(desc_idesc_mxf4(1u, 128u, 0u, 0u) == 0x08a00480u, "desc_idesc_mxf4 1-CTA bitfield mismatch");
static_assert(desc_idesc_mxf4(2u, 128u, 2u << 30, 2u << 30) == 0x50a004a0u,
              "desc_idesc_mxf4 2-CTA sf_id bitfield mismatch");

// 32-bit UMMA idesc for NVFP4 (E2M1) x NVFP4 (E2M1) -> FP32 with UE4M3 scales (PTX ISA Table 55, dense K=64).
// [4:5]=b_sf_id, [7:9]=a_fmt(1), [10:11]=b_fmt(1), [17:22]=N/8, [23:24]=UE4M3(0), [27:28]=M/128, [29:30]=a_sf_id.
__host__ __device__ __forceinline__ constexpr uint32_t desc_idesc_nvf4(uint32_t cluster_size, uint32_t valid_rows,
                                                                       uint32_t tmem_sfa, uint32_t tmem_sfb) {
  SCAL_EXPECT(cluster_size == 1u || cluster_size == 2u);
  SCAL_EXPECT(valid_rows >= 1u && valid_rows <= 256u);
  const uint32_t n_div_8 = ((valid_rows + 15u) / 16u) * 2u;
  return ((cluster_size & 3u) << 27) | (n_div_8 << 17) | (1u << 10) | (1u << 7) | ((tmem_sfa >> 1) & 0x60000000u) |
         ((tmem_sfb >> 26) & 0x00000030u);
}
static_assert(desc_idesc_nvf4(1u, 128u, 0u, 0u) == 0x08200480u, "desc_idesc_nvf4 1-CTA bitfield mismatch");
static_assert(desc_idesc_nvf4(2u, 128u, 0u, 0u) == 0x10200480u, "desc_idesc_nvf4 2-CTA block16 bitfield mismatch");

// Operand format codes for kind::f8f6f4 idesc (bits [7:9] for A, [10:12] for B).
inline constexpr uint32_t kUmmaFmtE4m3 = 0u;
inline constexpr uint32_t kUmmaFmtE5m2 = 1u;
inline constexpr uint32_t kUmmaFmtE2m3 = 3u;
inline constexpr uint32_t kUmmaFmtE3m2 = 4u;
inline constexpr uint32_t kUmmaFmtE2m1 = 5u;

// 32-bit UMMA idesc for K-major BF16 x BF16 -> FP32 ([4:5]=d_fmt(1), [7:9]=a_fmt(1), [10:12]=b_fmt(1), [17:22]=N/8,
// [24:28]=M/16; m_tile==0 selects 128*cluster_size).
__host__ __device__ __forceinline__ constexpr uint32_t desc_idesc_bf16(uint32_t cluster_size, uint32_t valid_rows,
                                                                       uint32_t m_tile = 0u) {
  SCAL_EXPECT(cluster_size == 1u || cluster_size == 2u);
  SCAL_EXPECT(valid_rows >= 1u && valid_rows <= 256u);
  SCAL_EXPECT(m_tile == 0u || m_tile == 64u || m_tile == 128u || m_tile == 256u);
  const uint32_t m_div_16 = (m_tile == 0u) ? (8u * cluster_size) : (m_tile >> 4);
  const uint32_t n_div_8 = ((valid_rows + 15u) / 16u) * 2u;
  return (m_div_16 << 24) | (n_div_8 << 17) | (1u << 10) | (1u << 7) | (1u << 4);
}
static_assert(desc_idesc_bf16(1u, 32u, 64u) == 0x04080490u, "desc_idesc_bf16 1-CTA M=64 N=32 bitfield mismatch");
static_assert(desc_idesc_bf16(2u, 128u) == 0x10200490u, "desc_idesc_bf16 2-CTA M=256 N=128 bitfield mismatch");

// 32-bit UMMA idesc for unscaled FP8/FP6/FP4 -> FP32 ([4:5]=d_fmt(1), [7:9]=a_fmt, [10:12]=b_fmt, [15]=a_major,
// [16]=b_major (0=K, 1=MN), [17:22]=N/8, [24:28]=M/16).
__host__ __device__ __forceinline__ constexpr uint32_t desc_idesc_f8f6f4(uint32_t cluster_size, uint32_t valid_rows,
                                                                         uint32_t a_fmt = kUmmaFmtE4m3,
                                                                         uint32_t b_fmt = kUmmaFmtE4m3,
                                                                         uint32_t a_major = 0u, uint32_t b_major = 0u) {
  SCAL_EXPECT(cluster_size == 1u || cluster_size == 2u);
  SCAL_EXPECT(valid_rows >= 1u && valid_rows <= 256u);
  SCAL_EXPECT(a_major == 0u || a_fmt == kUmmaFmtE4m3 || a_fmt == kUmmaFmtE5m2);
  SCAL_EXPECT(b_major == 0u || b_fmt == kUmmaFmtE4m3 || b_fmt == kUmmaFmtE5m2);
  const uint32_t n_div_8 = ((valid_rows + 15u) / 16u) * 2u;
  return ((8u * cluster_size) << 24) | (n_div_8 << 17) | ((b_major & 1u) << 16) | ((a_major & 1u) << 15) |
         ((b_fmt & 7u) << 10) | ((a_fmt & 7u) << 7) | (1u << 4);
}
static_assert(desc_idesc_f8f6f4(1u, 128u, kUmmaFmtE4m3, kUmmaFmtE4m3, 0u, 0u) == 0x08200010u,
              "desc_idesc_f8f6f4 1-CTA K-major bitfield mismatch");
static_assert(desc_idesc_f8f6f4(1u, 128u, kUmmaFmtE4m3, kUmmaFmtE4m3, 0u, 1u) == 0x08210010u,
              "desc_idesc_f8f6f4 1-CTA B-MN-major bitfield mismatch");
static_assert(desc_idesc_f8f6f4(2u, 128u, kUmmaFmtE4m3, kUmmaFmtE5m2, 0u, 0u) == 0x10200410u,
              "desc_idesc_f8f6f4 2-CTA E4M3xE5M2 bitfield mismatch");

// Copy one 512B scale-factor atom from SMEM to 4 TMEM columns (replicated warpx4; both CTAs hold identical SMEM
// offsets for CtaGroup == 2).
template <int CtaGroup>
__device__ __forceinline__ void utccp_cp_32x128b(uint32_t tmem_addr, uint64_t smem_desc) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "utccp_cp_32x128b requires CtaGroup in {1, 2}");
  SCAL_EXPECT_SINGLE_LANE();
  SCAL_EXPECT_ALIGNED(tmem_addr, 4u);
  SCAL_EXPECT((tmem_addr >> 16) < 128u && (tmem_addr & 0xffffu) <= 508u);
  SCAL_EXPECT(smem_desc != 0ull);
  if constexpr (CtaGroup == 2) {
    SCAL_EXPECT((cluster_rank() & 1u) == 0u &&
                (::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
  }
  SCAL_PERTURB_POINT();
  if constexpr (CtaGroup == 1) {
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tmem_addr), "l"(smem_desc) : "memory");
  } else {
    asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" ::"r"(tmem_addr), "l"(smem_desc) : "memory");
  }
}

// Copy one 128x128b sparse-metadata tile from SMEM to TMEM (2:4 structured sparsity).
template <int CtaGroup = 1>
__device__ __forceinline__ void utccp_cp_128x128b(uint32_t tmem_addr, uint64_t smem_desc) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "utccp_cp_128x128b requires CtaGroup in {1, 2}");
  SCAL_EXPECT_SINGLE_LANE();
  SCAL_EXPECT_ALIGNED(tmem_addr, 4u);
  SCAL_EXPECT((tmem_addr >> 16) < 128u && (tmem_addr & 0xffffu) <= 508u);
  SCAL_EXPECT(smem_desc != 0ull);
  if constexpr (CtaGroup == 2) {
    SCAL_EXPECT((cluster_rank() & 1u) == 0u &&
                (::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
  }
  SCAL_PERTURB_POINT();
  if constexpr (CtaGroup == 1) {
    asm volatile("tcgen05.cp.cta_group::1.128x128b [%0], %1;" ::"r"(tmem_addr), "l"(smem_desc) : "memory");
  } else {
    asm volatile("tcgen05.cp.cta_group::2.128x128b [%0], %1;" ::"r"(tmem_addr), "l"(smem_desc) : "memory");
  }
}

// 2:4 structured-sparse BF16/FP16 -> FP32 UMMA (SMEM A/B + TMEM metadata E).
template <int CtaGroup = 1>
__device__ __forceinline__ void umma_mma_sp_bf16(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t tmem_e,
                                                 uint32_t idesc, uint32_t accumulate) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "umma_mma_sp_bf16 requires CtaGroup in {1, 2}");
  SCAL_EXPECT_SINGLE_LANE();
  SCAL_EXPECT((tmem_d >> 16) < 128u && (tmem_d & 0xffffu) < 512u);
  SCAL_EXPECT((tmem_e >> 16) < 128u && (tmem_e & 0xffffu) < 512u);
  SCAL_EXPECT(desc_a != 0ull && desc_b != 0ull);
  SCAL_EXPECT(idesc != 0u);
  if constexpr (CtaGroup == 2) {
    SCAL_EXPECT((cluster_rank() & 1u) == 0u &&
                (::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
  }
  SCAL_PERTURB_POINT();
  const uint32_t zero = 0u;
  if constexpr (CtaGroup == 1) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %5, 0;\n\t"
        "tcgen05.mma.sp.cta_group::1.kind::f16 [%0], %1, %2, [%3], %4, {%6,%6,%6,%6}, p;\n\t"
        "}" ::"r"(tmem_d),
        "l"(desc_a), "l"(desc_b), "r"(tmem_e), "r"(idesc), "r"(accumulate), "r"(zero)
        : "memory");
  } else {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %5, 0;\n\t"
        "tcgen05.mma.sp.cta_group::2.kind::f16 [%0], %1, %2, [%3], %4, {%6,%6,%6,%6,%6,%6,%6,%6}, p;\n\t"
        "}" ::"r"(tmem_d),
        "l"(desc_a), "l"(desc_b), "r"(tmem_e), "r"(idesc), "r"(accumulate), "r"(zero)
        : "memory");
  }
}

// Block-scaled MXFP4 x MXFP8 -> FP32 UMMA (K=32, M=128*CtaGroup; pass accumulate=0 on k==0).
template <int CtaGroup>
__device__ __forceinline__ void umma_mma_mxfp4_mxfp8(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc,
                                                     uint32_t tmem_sfa, uint32_t tmem_sfb, uint32_t accumulate) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "umma_mma_mxfp4_mxfp8 requires CtaGroup in {1, 2}");
  SCAL_EXPECT_SINGLE_LANE();
  SCAL_EXPECT((tmem_d >> 16) < 128u && (tmem_d & 0xffffu) < 512u);
  SCAL_EXPECT(desc_a != 0ull && desc_b != 0ull);
  SCAL_EXPECT(idesc != 0u);
  SCAL_EXPECT(((tmem_sfa >> 16) & 0x3fffu) < 128u && (tmem_sfa & 0xffffu) < 512u &&
              ((tmem_sfb >> 16) & 0x3fffu) < 128u && (tmem_sfb & 0xffffu) < 512u);
  if constexpr (CtaGroup == 2) {
    SCAL_EXPECT((cluster_rank() & 1u) == 0u &&
                (::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
  }
  SCAL_PERTURB_POINT();
  if constexpr (CtaGroup == 1) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}" ::"r"(tmem_d),
        "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(accumulate)
        : "memory");
  } else {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}" ::"r"(tmem_d),
        "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(accumulate)
        : "memory");
  }
}

// Block-scaled MXFP4 (E2M1) x MXFP4 (E2M1) -> FP32 UMMA with 32-elem UE8M0 scales (K=64, M=128*CtaGroup).
template <int CtaGroup>
__device__ __forceinline__ void umma_mma_mxf4(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc,
                                              uint32_t tmem_sfa, uint32_t tmem_sfb, uint32_t accumulate) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "umma_mma_mxf4 requires CtaGroup in {1, 2}");
  SCAL_EXPECT_SINGLE_LANE();
  SCAL_EXPECT((tmem_d >> 16) < 128u && (tmem_d & 0xffffu) < 512u);
  SCAL_EXPECT(desc_a != 0ull && desc_b != 0ull);
  SCAL_EXPECT(idesc != 0u);
  SCAL_EXPECT(((tmem_sfa >> 16) & 0x3fffu) < 128u && (tmem_sfa & 0xffffu) < 512u &&
              ((tmem_sfb >> 16) & 0x3fffu) < 128u && (tmem_sfb & 0xffffu) < 512u);
  SCAL_EXPECT((((idesc >> 29u) & 3u) == 0u || ((idesc >> 29u) & 3u) == 2u) &&
              (((idesc >> 4u) & 3u) == 0u || ((idesc >> 4u) & 3u) == 2u));
  if constexpr (CtaGroup == 2) {
    SCAL_EXPECT((cluster_rank() & 1u) == 0u &&
                (::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
  }
  SCAL_PERTURB_POINT();
  if constexpr (CtaGroup == 1) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.block32 [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}" ::"r"(tmem_d),
        "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(accumulate)
        : "memory");
  } else {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::mxf4.block_scale.block32 [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}" ::"r"(tmem_d),
        "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(accumulate)
        : "memory");
  }
}

// Block-scaled NVFP4 (E2M1) x NVFP4 (E2M1) -> FP32 UMMA with 16-elem UE4M3 scales (K=64, M=128*CtaGroup).
template <int CtaGroup>
__device__ __forceinline__ void umma_mma_nvf4(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc,
                                              uint32_t tmem_sfa, uint32_t tmem_sfb, uint32_t accumulate) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "umma_mma_nvf4 requires CtaGroup in {1, 2}");
  SCAL_EXPECT_SINGLE_LANE();
  SCAL_EXPECT((tmem_d >> 16) < 128u && (tmem_d & 0xffffu) < 512u);
  SCAL_EXPECT(desc_a != 0ull && desc_b != 0ull);
  SCAL_EXPECT(idesc != 0u);
  SCAL_EXPECT(((tmem_sfa >> 16) & 0x3fffu) < 128u && (tmem_sfa & 0xffffu) < 512u &&
              ((tmem_sfb >> 16) & 0x3fffu) < 128u && (tmem_sfb & 0xffffu) < 512u);
  SCAL_EXPECT(((idesc >> 29u) & 3u) == 0u && ((idesc >> 4u) & 3u) == 0u);
  if constexpr (CtaGroup == 2) {
    SCAL_EXPECT((cluster_rank() & 1u) == 0u &&
                (::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
  }
  SCAL_PERTURB_POINT();
  if constexpr (CtaGroup == 1) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}" ::"r"(tmem_d),
        "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(accumulate)
        : "memory");
  } else {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}" ::"r"(tmem_d),
        "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(accumulate)
        : "memory");
  }
}

// Unscaled SS (SMEM A x SMEM B) FP8/FP6/FP4 -> FP32 UMMA (K=32, M=128*CtaGroup; pass accumulate=0 on k==0).
template <int CtaGroup>
__device__ __forceinline__ void umma_mma_f8f6f4_ss(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc,
                                                   uint32_t accumulate) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "umma_mma_f8f6f4_ss requires CtaGroup in {1, 2}");
  SCAL_EXPECT_SINGLE_LANE();
  SCAL_EXPECT((tmem_d >> 16) < 128u && (tmem_d & 0xffffu) < 512u);
  SCAL_EXPECT(desc_a != 0ull && desc_b != 0ull);
  SCAL_EXPECT(idesc != 0u);
  if constexpr (CtaGroup == 2) {
    SCAL_EXPECT((cluster_rank() & 1u) == 0u &&
                (::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
  }
  SCAL_PERTURB_POINT();
  const uint32_t zero = 0u;
  if constexpr (CtaGroup == 1) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5,%5,%5,%5}, p;\n\t"
        "}" ::"r"(tmem_d),
        "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate), "r"(zero)
        : "memory");
  } else {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, {%5,%5,%5,%5,%5,%5,%5,%5}, p;\n\t"
        "}" ::"r"(tmem_d),
        "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate), "r"(zero)
        : "memory");
  }
}

// Unscaled TS (TMEM A x SMEM B) FP8/FP6/FP4 -> FP32 UMMA (e.g. TMEM-resident FP8 P x V).
template <int CtaGroup>
__device__ __forceinline__ void umma_mma_f8f6f4_ts(uint32_t tmem_d, uint32_t tmem_a, uint64_t desc_b, uint32_t idesc,
                                                   uint32_t accumulate) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "umma_mma_f8f6f4_ts requires CtaGroup in {1, 2}");
  SCAL_EXPECT_SINGLE_LANE();
  SCAL_EXPECT((tmem_d >> 16) < 128u && (tmem_d & 0xffffu) < 512u && (tmem_a >> 16) < 128u && (tmem_a & 0xffffu) < 512u);
  SCAL_EXPECT(desc_b != 0ull);
  SCAL_EXPECT(idesc != 0u);
  if constexpr (CtaGroup == 2) {
    SCAL_EXPECT((cluster_rank() & 1u) == 0u &&
                (::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
  }
  SCAL_PERTURB_POINT();
  if constexpr (CtaGroup == 1) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, p;\n\t"
        "}" ::"r"(tmem_d),
        "r"(tmem_a), "l"(desc_b), "r"(idesc), "r"(accumulate)
        : "memory");
  } else {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [%1], %2, %3, p;\n\t"
        "}" ::"r"(tmem_d),
        "r"(tmem_a), "l"(desc_b), "r"(idesc), "r"(accumulate)
        : "memory");
  }
}

// TS (TMEM A x SMEM B) BF16 -> FP32 UMMA (A staged in TMEM via tmem_store_*).
template <int CtaGroup>
__device__ __forceinline__ void umma_mma_bf16_ts(uint32_t tmem_d, uint32_t tmem_a, uint64_t desc_b, uint32_t idesc,
                                                 uint32_t accumulate) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "umma_mma_bf16_ts requires CtaGroup in {1, 2}");
  SCAL_EXPECT_SINGLE_LANE();
  SCAL_EXPECT((tmem_d >> 16) < 128u && (tmem_d & 0xffffu) < 512u && (tmem_a >> 16) < 128u && (tmem_a & 0xffffu) < 512u);
  SCAL_EXPECT(desc_b != 0ull);
  SCAL_EXPECT(idesc != 0u);
  if constexpr (CtaGroup == 2) {
    SCAL_EXPECT((cluster_rank() & 1u) == 0u &&
                (::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
  }
  SCAL_PERTURB_POINT();
  const uint32_t zero = 0u;
  if constexpr (CtaGroup == 1) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, {%5,%5,%5,%5}, p;\n\t"
        "}" ::"r"(tmem_d),
        "r"(tmem_a), "l"(desc_b), "r"(idesc), "r"(accumulate), "r"(zero)
        : "memory");
  } else {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, {%5,%5,%5,%5,%5,%5,%5,%5}, p;\n\t"
        "}" ::"r"(tmem_d),
        "r"(tmem_a), "l"(desc_b), "r"(idesc), "r"(accumulate), "r"(zero)
        : "memory");
  }
}

// SS (SMEM A x SMEM B) BF16 -> FP32 UMMA (K=16; M in {64, 128} for CtaGroup==1, M=256 for CtaGroup==2).
template <int CtaGroup>
__device__ __forceinline__ void umma_mma_bf16_ss(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc,
                                                 uint32_t accumulate) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "umma_mma_bf16_ss requires CtaGroup in {1, 2}");
  SCAL_EXPECT_SINGLE_LANE();
  SCAL_EXPECT((tmem_d >> 16) < 128u && (tmem_d & 0xffffu) < 512u);
  SCAL_EXPECT(desc_a != 0ull && desc_b != 0ull);
  SCAL_EXPECT(idesc != 0u);
  if constexpr (CtaGroup == 2) {
    SCAL_EXPECT((cluster_rank() & 1u) == 0u &&
                (::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
  }
  SCAL_PERTURB_POINT();
  if constexpr (CtaGroup == 1) {
    const uint32_t zero = 0u;
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5,%5,%5,%5}, p;\n\t"
        "}" ::"r"(tmem_d),
        "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate), "r"(zero)
        : "memory");
  } else {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
        "}" ::"r"(tmem_d),
        "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate)
        : "memory");
  }
}

// Track completion of all prior UMMA/UTCCP ops on mbar_smem_addr (multicasts arrival via cta_mask when Mcast).
template <int CtaGroup, bool Mcast = false>
__device__ __forceinline__ void umma_commit(uint32_t mbar_smem_addr, uint16_t cta_mask = 0u) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "umma_commit requires CtaGroup in {1, 2}");
  SCAL_EXPECT_SINGLE_LANE();
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  if constexpr (CtaGroup == 2) {
    SCAL_EXPECT((cluster_rank() & 1u) == 0u &&
                (::scal::detail::cluster_self_rank() ^ 1u) < ::scal::detail::cluster_size());
  }
  SCAL_PERTURB_POINT();
  if constexpr (CtaGroup == 1 && !Mcast) {
    SCAL_EXPECT(cta_mask == 0u);
    (void)cta_mask;
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(mbar_smem_addr)
                 : "memory");
  } else if constexpr (CtaGroup == 1 && Mcast) {
    SCAL_EXPECT(::scal::detail::mcast_mask_valid(cta_mask));
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" ::"r"(
            mbar_smem_addr),
        "h"(cta_mask)
        : "memory");
  } else if constexpr (CtaGroup == 2 && !Mcast) {
    SCAL_EXPECT(cta_mask == 0u);
    (void)cta_mask;
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(mbar_smem_addr)
                 : "memory");
  } else {
    SCAL_EXPECT(::scal::detail::mcast_mask_valid(cta_mask));
    asm volatile(
        "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" ::"r"(
            mbar_smem_addr),
        "h"(cta_mask)
        : "memory");
  }
}

// Order TMEM accesses across an intra-CTA thread sync (after UMMA wait before TMEM loads, or after TMEM loads before
// releasing the accumulator slot).
__device__ __forceinline__ void umma_fence_before_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void umma_fence_after_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

}  // namespace scal::cuda::sm100

#endif  // SCAL_CUDA_SM100_UMMA_HPP_
