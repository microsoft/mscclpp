// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM90_TMA_HPP_
#define SCAL_CUDA_SM90_TMA_HPP_

#include <cstdint>

#include "../../debug.hpp"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900)
#error "scal/cuda/sm90 requires sm_90 or higher"
#endif

namespace scal::cuda::sm90 {

// L2 cache eviction priority descriptors for the TMA L2::cache_hint operand.
inline constexpr uint64_t kTmaL2EvictNormal = 0x1000000000000000ull;
inline constexpr uint64_t kTmaL2EvictFirst = 0x12F0000000000000ull;
inline constexpr uint64_t kTmaL2EvictLast = 0x14F0000000000000ull;

// Prefetch a 128-byte CUtensorMap descriptor into constant/L1 cache before entering the K-tile loop.
__device__ __forceinline__ void tma_prefetch(const void* tmap_ptr) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  const uint64_t addr = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("prefetch.tensormap [%0];" ::"l"(addr) : "memory");
}

// Linear L2 cache hint (PTX 9.5 §9.7.10.28.4.3): no guaranteed prefetch or synchronization.
// The global source must be 16-byte aligned and the byte count a multiple of 16.
__device__ __forceinline__ void tma_prefetch_1d_l2(const void* global_src, uint32_t bytes) {
  SCAL_EXPECT_PTR_ALIGNED(global_src, 16u);
  SCAL_EXPECT((bytes & 15u) == 0u);
  SCAL_PERTURB_POINT();
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(global_src), "r"(bytes) : "memory");
}

// Prefetch 2D/3D/4D tensor tiles into L2 cache ahead of TMA loads (optional L2::cache_hint).
__device__ __forceinline__ void tma_prefetch_2d_l2(const void* tmap_ptr, int32_t c0, int32_t c1) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(tmap), "r"(c0), "r"(c1)
               : "memory");
}

__device__ __forceinline__ void tma_prefetch_2d_l2_hint(const void* tmap_ptr, int32_t c0, int32_t c1,
                                                        uint64_t cache_hint) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile.L2::cache_hint [%0, {%1, %2}], %3;" ::"l"(tmap),
               "r"(c0), "r"(c1), "l"(cache_hint)
               : "memory");
}

__device__ __forceinline__ void tma_prefetch_3d_l2(const void* tmap_ptr, int32_t c0, int32_t c1, int32_t c2) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" ::"l"(tmap), "r"(c0), "r"(c1),
               "r"(c2)
               : "memory");
}

__device__ __forceinline__ void tma_prefetch_3d_l2_hint(const void* tmap_ptr, int32_t c0, int32_t c1, int32_t c2,
                                                        uint64_t cache_hint) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile.L2::cache_hint [%0, {%1, %2, %3}], %4;" ::"l"(tmap),
               "r"(c0), "r"(c1), "r"(c2), "l"(cache_hint)
               : "memory");
}

__device__ __forceinline__ void tma_prefetch_4d_l2(const void* tmap_ptr, int32_t c0, int32_t c1, int32_t c2,
                                                   int32_t c3) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.prefetch.tensor.4d.L2.global.tile [%0, {%1, %2, %3, %4}];" ::"l"(tmap), "r"(c0), "r"(c1),
               "r"(c2), "r"(c3)
               : "memory");
}

__device__ __forceinline__ void tma_prefetch_4d_l2_hint(const void* tmap_ptr, int32_t c0, int32_t c1, int32_t c2,
                                                        int32_t c3, uint64_t cache_hint) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.prefetch.tensor.4d.L2.global.tile.L2::cache_hint [%0, {%1, %2, %3, %4}], %5;" ::"l"(tmap),
               "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(cache_hint)
               : "memory");
}

// 1D bulk TMA load (global -> SMEM, 16-byte aligned addresses and byte count; tracks completion via mbar_smem_addr).
__device__ __forceinline__ void tma_load_1d_cta(uint32_t smem_dst, const void* global_src, uint32_t bytes,
                                                uint32_t mbar_smem_addr) {
  SCAL_EXPECT_ALIGNED(smem_dst, 16u);
  SCAL_EXPECT_PTR_ALIGNED(global_src, 16u);
  SCAL_EXPECT((bytes & 15u) == 0u);
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_dst),
               "l"(global_src), "r"(bytes), "r"(mbar_smem_addr)
               : "memory");
}

// Same CTA-local bulk load with a caller-supplied L2 eviction policy hint.
__device__ __forceinline__ void tma_load_1d_hint_cta(uint32_t smem_dst, const void* global_src, uint32_t bytes,
                                                     uint32_t mbar_smem_addr, uint64_t l2_hint) {
  SCAL_EXPECT_ALIGNED(smem_dst, 16u);
  SCAL_EXPECT_PTR_ALIGNED(global_src, 16u);
  SCAL_EXPECT((bytes & 15u) == 0u);
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1], %2, [%3], %4;" ::"r"(smem_dst),
      "l"(global_src), "r"(bytes), "r"(mbar_smem_addr), "l"(l2_hint)
      : "memory");
}

// 1D bulk TMA store (SMEM -> global/peer, 16-byte aligned; call after fence_async_smem_cta(), track via commit/wait).
__device__ __forceinline__ void tma_store_1d_cta(void* global_dst, uint32_t smem_src, uint32_t bytes) {
  SCAL_EXPECT_PTR_ALIGNED(global_dst, 16u);
  SCAL_EXPECT_ALIGNED(smem_src, 16u);
  SCAL_EXPECT((bytes & 15u) == 0u);
  SCAL_PERTURB_POINT();
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(global_dst), "r"(smem_src),
               "r"(bytes)
               : "memory");
}

// 1D bulk TMA atomic reduce-add (SMEM -> global/peer, 16-byte aligned; BF16 requires .noftz).
__device__ __forceinline__ void tma_reduce_add_1d_bf16_cta(void* global_dst, uint32_t smem_src, uint32_t bytes) {
  SCAL_EXPECT_PTR_ALIGNED(global_dst, 16u);
  SCAL_EXPECT_ALIGNED(smem_src, 16u);
  SCAL_EXPECT((bytes & 15u) == 0u);
  SCAL_PERTURB_POINT();
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [%0], [%1], %2;" ::"l"(global_dst),
               "r"(smem_src), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void tma_reduce_add_1d_f16_cta(void* global_dst, uint32_t smem_src, uint32_t bytes) {
  SCAL_EXPECT_PTR_ALIGNED(global_dst, 16u);
  SCAL_EXPECT_ALIGNED(smem_src, 16u);
  SCAL_EXPECT((bytes & 15u) == 0u);
  SCAL_PERTURB_POINT();
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%0], [%1], %2;" ::"l"(global_dst),
               "r"(smem_src), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void tma_reduce_add_1d_f32_cta(void* global_dst, uint32_t smem_src, uint32_t bytes) {
  SCAL_EXPECT_PTR_ALIGNED(global_dst, 16u);
  SCAL_EXPECT_ALIGNED(smem_src, 16u);
  SCAL_EXPECT((bytes & 15u) == 0u);
  SCAL_PERTURB_POINT();
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" ::"l"(global_dst),
               "r"(smem_src), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void tma_reduce_add_1d_u32_cta(void* global_dst, uint32_t smem_src, uint32_t bytes) {
  SCAL_EXPECT_PTR_ALIGNED(global_dst, 16u);
  SCAL_EXPECT_ALIGNED(smem_src, 16u);
  SCAL_EXPECT((bytes & 15u) == 0u);
  SCAL_PERTURB_POINT();
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.u32 [%0], [%1], %2;" ::"l"(global_dst),
               "r"(smem_src), "r"(bytes)
               : "memory");
}

// 2D/3D/5D TMA stores (bulk_group): call after fence_async_smem_cta() + sync; follow with tma_commit_store() + wait.
__device__ __forceinline__ void tma_store_2d_cta(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_EXPECT_ALIGNED(smem_src, 16u);
  SCAL_PERTURB_POINT();
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" ::"l"(tmap), "r"(smem_src),
               "r"(c0), "r"(c1)
               : "memory");
}

__device__ __forceinline__ void tma_store_3d_cta(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1,
                                                 int32_t c2) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_EXPECT_ALIGNED(smem_src, 16u);
  SCAL_PERTURB_POINT();
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];" ::"l"(tmap),
               "r"(smem_src), "r"(c0), "r"(c1), "r"(c2)
               : "memory");
}

__device__ __forceinline__ void tma_store_4d_cta(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1,
                                                 int32_t c2, int32_t c3) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_EXPECT_ALIGNED(smem_src, 16u);
  SCAL_PERTURB_POINT();
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];" ::"l"(tmap),
               "r"(smem_src), "r"(c0), "r"(c1), "r"(c2), "r"(c3)
               : "memory");
}

__device__ __forceinline__ void tma_store_5d_cta(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1,
                                                 int32_t c2, int32_t c3, int32_t c4) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_EXPECT_ALIGNED(smem_src, 16u);
  SCAL_PERTURB_POINT();
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.tensor.5d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5, %6}], [%1];" ::"l"(tmap),
               "r"(smem_src), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4)
               : "memory");
}

// 4D im2col TMA load (global -> SMEM, Conv2d/Conv3d implicit GEMM; CtaGroup==2 clears bit 24 of mbar).
template <int CtaGroup = 1>
__device__ __forceinline__ void tma_load_4d_im2col(uint32_t smem_dst, const void* tmap_ptr, uint32_t mbar_smem_addr,
                                                   int32_t c0, int32_t c1, int32_t c2, int32_t c3, uint16_t off0,
                                                   uint16_t off1) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "tma_load_4d_im2col requires CtaGroup in {1, 2}");
  SCAL_EXPECT_ALIGNED(smem_dst, 16u);
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_PERTURB_POINT();
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  if constexpr (CtaGroup == 1) {
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global.im2col.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4, %5, %6}], [%2], {%7, %8};" ::"r"(smem_dst),
        "l"(tmap), "r"(mbar_smem_addr), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "h"(off0), "h"(off1)
        : "memory");
  } else {
    const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
    asm volatile(
        "cp.async.bulk.tensor.4d.cta_group::2.shared::cluster.global.im2col.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4, %5, %6}], [%2], {%7, %8};" ::"r"(smem_dst),
        "l"(tmap), "r"(leader_mbar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "h"(off0), "h"(off1)
        : "memory");
  }
}

// 4D im2col_no_offs TMA store (bulk_group): call after fence_async_smem_cta() + sync; follow with commit + wait.
__device__ __forceinline__ void tma_store_4d_im2col(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1,
                                                    int32_t c2, int32_t c3) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_EXPECT_ALIGNED(smem_src, 16u);
  SCAL_PERTURB_POINT();
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile(
      "cp.async.bulk.tensor.4d.global.shared::cta.im2col_no_offs.bulk_group [%0, {%2, %3, %4, %5}], [%1];" ::"l"(tmap),
      "r"(smem_src), "r"(c0), "r"(c1), "r"(c2), "r"(c3)
      : "memory");
}

// 2D/3D TMA bulk atomic reduce-add (FP16/BF16/FP32/S32/U32); track via tma_commit_store() + tma_wait_store_read<N>().
__device__ __forceinline__ void tma_reduce_add_2d_cta(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_EXPECT_ALIGNED(smem_src, 16u);
  SCAL_PERTURB_POINT();
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group [%0, {%2, %3}], [%1];" ::"l"(tmap),
               "r"(smem_src), "r"(c0), "r"(c1)
               : "memory");
}

__device__ __forceinline__ void tma_reduce_add_3d_cta(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1,
                                                      int32_t c2) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_EXPECT_ALIGNED(smem_src, 16u);
  SCAL_PERTURB_POINT();
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.bulk_group [%0, {%2, %3, %4}], [%1];" ::"l"(tmap),
               "r"(smem_src), "r"(c0), "r"(c1), "r"(c2)
               : "memory");
}

// In-place device-side CUtensorMap updates in SMEM (128B-aligned; fence.proxy.tensormap::generic before TMA use).
__device__ __forceinline__ void tma_replace_addr_cta(uint32_t tmap_smem_addr, const void* global_addr) {
  SCAL_EXPECT_ALIGNED(tmap_smem_addr, 128u);
  SCAL_EXPECT_PTR_ALIGNED(global_addr, 16u);
  SCAL_PERTURB_POINT();
  const uint64_t addr = reinterpret_cast<uint64_t>(global_addr);
  asm volatile("tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%0], %1;" ::"r"(tmap_smem_addr), "l"(addr)
               : "memory");
}

template <uint32_t Dim>
__device__ __forceinline__ void tma_replace_dim_cta(uint32_t tmap_smem_addr, uint32_t new_dim) {
  static_assert(Dim < 5u, "tma_replace_dim_cta requires Dim in [0, 4]");
  SCAL_EXPECT_ALIGNED(tmap_smem_addr, 128u);
  SCAL_EXPECT(new_dim > 0u);
  SCAL_PERTURB_POINT();
  asm volatile("tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%0], %1, %2;" ::"r"(tmap_smem_addr), "n"(Dim),
               "r"(new_dim)
               : "memory");
}

template <uint32_t Dim>
__device__ __forceinline__ void tma_replace_box_cta(uint32_t tmap_smem_addr, uint32_t new_box) {
  static_assert(Dim < 5u, "tma_replace_box_cta requires Dim in [0, 4]");
  SCAL_EXPECT_ALIGNED(tmap_smem_addr, 128u);
  SCAL_EXPECT(new_box > 0u && new_box <= 256u);
  SCAL_PERTURB_POINT();
  asm volatile("tensormap.replace.tile.box_dim.shared::cta.b1024.b32 [%0], %1, %2;" ::"r"(tmap_smem_addr), "n"(Dim),
               "r"(new_box)
               : "memory");
}

// Warp-convergent (.sync.aligned) 128-byte tensormap copy SMEM -> global + tensormap::generic release fence.
__device__ __forceinline__ void tma_cp_fence_cta(void* gmem_tmap, uint32_t smem_tmap) {
  SCAL_EXPECT_PTR_ALIGNED(gmem_tmap, 128u);
  SCAL_EXPECT_ALIGNED(smem_tmap, 128u);
  asm volatile(
      "tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.cta.sync.aligned [%0], [%1], 128;" ::"l"(
          gmem_tmap),
      "r"(smem_tmap)
      : "memory");
}

__device__ __forceinline__ void tma_cp_fence_cluster(void* gmem_tmap, uint32_t smem_tmap) {
  SCAL_EXPECT_PTR_ALIGNED(gmem_tmap, 128u);
  SCAL_EXPECT_ALIGNED(smem_tmap, 128u);
  asm volatile(
      "tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.cluster.sync.aligned [%0], [%1], "
      "128;" ::"l"(gmem_tmap),
      "r"(smem_tmap)
      : "memory");
}

__device__ __forceinline__ void tma_cp_fence_gpu(void* gmem_tmap, uint32_t smem_tmap) {
  SCAL_EXPECT_PTR_ALIGNED(gmem_tmap, 128u);
  SCAL_EXPECT_ALIGNED(smem_tmap, 128u);
  asm volatile(
      "tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [%0], [%1], 128;" ::"l"(
          gmem_tmap),
      "r"(smem_tmap)
      : "memory");
}

__device__ __forceinline__ void tma_cp_fence_sys(void* gmem_tmap, uint32_t smem_tmap) {
  SCAL_EXPECT_PTR_ALIGNED(gmem_tmap, 128u);
  SCAL_EXPECT_ALIGNED(smem_tmap, 128u);
  asm volatile(
      "tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.sys.sync.aligned [%0], [%1], 128;" ::"l"(
          gmem_tmap),
      "r"(smem_tmap)
      : "memory");
}

// Seal prior bulk_group TMA stores into one commit group for pipelined read-completion waits.
__device__ __forceinline__ void tma_commit_store() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }

// Wait until at most MaxPendingGroups TMA store groups still read SMEM (0 before exit; N-1 for an N-stage ring).
template <int MaxPendingGroups>
__device__ __forceinline__ void tma_wait_store_read() {
  static_assert(MaxPendingGroups >= 0 && MaxPendingGroups <= 7);
  asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(MaxPendingGroups) : "memory");
}

// Wait until at most MaxPendingGroups TMA store/reduce groups remain incomplete at their destination (global/peer).
template <int MaxPendingGroups>
__device__ __forceinline__ void tma_wait_store() {
  static_assert(MaxPendingGroups >= 0 && MaxPendingGroups <= 7);
  asm volatile("cp.async.bulk.wait_group %0;" ::"n"(MaxPendingGroups) : "memory");
}

}  // namespace scal::cuda::sm90

#endif  // SCAL_CUDA_SM90_TMA_HPP_
