// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM100_SYNC_HPP_
#define SCAL_CUDA_SM100_SYNC_HPP_

#include <cstdint>

#include "../sm90/sync.hpp"

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ < 1000 || \
                               __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1100)
#error "scal/cuda/sm100 requires an sm_100f/sm_100a/sm_103f/sm_103a compilation target"
#endif

namespace scal::cuda::sm100 {

using sm90::bar_arrive_cta;
using sm90::bar_sync_cta;
using sm90::cluster_arrive_relaxed;
using sm90::cluster_arrive_release;
using sm90::cluster_dim_x;
using sm90::cluster_dim_y;
using sm90::cluster_dim_z;
using sm90::cluster_id_x;
using sm90::cluster_id_y;
using sm90::cluster_id_z;
using sm90::cluster_rank;
using sm90::cluster_sync;
using sm90::cluster_wait;
using sm90::cluster_wait_acquire;
using sm90::fence_acq_rel_cluster;
using sm90::fence_acq_rel_cta;
using sm90::fence_acq_rel_gpu;
using sm90::fence_acq_rel_sys;
using sm90::fence_alias;
using sm90::fence_async_acquire_cluster;
using sm90::fence_async_global;
using sm90::fence_async_release_cluster;
using sm90::fence_async_smem_cluster;
using sm90::fence_async_smem_cta;
using sm90::fence_mbar_init_cluster;
using sm90::fence_sc_cluster;
using sm90::fence_sc_cta;
using sm90::fence_sc_gpu;
using sm90::fence_sys;
using sm90::fence_tmap_acquire_cluster;
using sm90::fence_tmap_acquire_cta;
using sm90::fence_tmap_acquire_gpu;
using sm90::fence_tmap_acquire_sys;
using sm90::fence_tmap_release_cluster;
using sm90::fence_tmap_release_cta;
using sm90::fence_tmap_release_gpu;
using sm90::fence_tmap_release_sys;
using sm90::mbar_arrive_cta;
using sm90::mbar_arrive_noinc_cta;
using sm90::mbar_arrive_peer;
using sm90::mbar_arrive_relaxed_cluster;
using sm90::mbar_arrive_release_cluster;
using sm90::mbar_arrive_tx_cta;
using sm90::mbar_arrive_tx_peer;
using sm90::mbar_expect_tx_cta;
using sm90::mbar_init_cta;
using sm90::mbar_inval_cta;
using sm90::mbar_test_wait_parity_cluster;
using sm90::mbar_test_wait_parity_cta;
using sm90::mbar_try_wait_parity_cluster;
using sm90::mbar_try_wait_parity_cta;
using sm90::mbar_try_wait_parity_relaxed_cluster;
using sm90::mbar_wait_parity_cluster;
using sm90::mbar_wait_parity_cta;
using sm90::mbar_wait_parity_relaxed_cluster;
using sm90::reg_dec_wg;
using sm90::reg_inc_wg;
using sm90::warp_elect;
using sm90::warp_sync;

// For both reductions, all non-exited lanes named by a mask must use that mask and the same qualifiers.
// Debug checks only self-membership: simultaneously active lanes can belong to disjoint groups.

// Hardware FP32 warp max reduction (redux.sync.max{.abs}{.NaN}.f32, PTX 8.6+).
template <bool Abs = false, bool Nan = false>
__device__ __forceinline__ float warp_reduce_max_f32(float val, uint32_t mask = 0xffffffffu) {
  SCAL_EXPECT((mask & (1u << ::scal::detail::lane_id())) != 0u);
  float out;
  if constexpr (!Abs && !Nan) {
    asm volatile("redux.sync.max.f32 %0, %1, %2;" : "=f"(out) : "f"(val), "r"(mask));
  } else if constexpr (Abs && !Nan) {
    asm volatile("redux.sync.max.abs.f32 %0, %1, %2;" : "=f"(out) : "f"(val), "r"(mask));
  } else if constexpr (!Abs && Nan) {
    asm volatile("redux.sync.max.NaN.f32 %0, %1, %2;" : "=f"(out) : "f"(val), "r"(mask));
  } else {
    asm volatile("redux.sync.max.abs.NaN.f32 %0, %1, %2;" : "=f"(out) : "f"(val), "r"(mask));
  }
  return out;
}

// Hardware FP32 warp min reduction (redux.sync.min{.abs}{.NaN}.f32, PTX 8.6+).
template <bool Abs = false, bool Nan = false>
__device__ __forceinline__ float warp_reduce_min_f32(float val, uint32_t mask = 0xffffffffu) {
  SCAL_EXPECT((mask & (1u << ::scal::detail::lane_id())) != 0u);
  float out;
  if constexpr (!Abs && !Nan) {
    asm volatile("redux.sync.min.f32 %0, %1, %2;" : "=f"(out) : "f"(val), "r"(mask));
  } else if constexpr (Abs && !Nan) {
    asm volatile("redux.sync.min.abs.f32 %0, %1, %2;" : "=f"(out) : "f"(val), "r"(mask));
  } else if constexpr (!Abs && Nan) {
    asm volatile("redux.sync.min.NaN.f32 %0, %1, %2;" : "=f"(out) : "f"(val), "r"(mask));
  } else {
    asm volatile("redux.sync.min.abs.NaN.f32 %0, %1, %2;" : "=f"(out) : "f"(val), "r"(mask));
  }
  return out;
}

// Fast arrival to CTA 0 in a 2-CTA cluster without mapa: bit 24 encodes CTA rank parity, so & 0xfeffffffu maps CTA 1
// to CTA 0.
__device__ __forceinline__ void mbar_arrive_leader_cta2(uint32_t mbar_smem_addr) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  const uint32_t leader_addr = mbar_smem_addr & 0xfeffffffu;
  SCAL_PERTURB_POINT();
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(leader_addr) : "memory");
}

// Fast expect-tx arrival to CTA 0 in a 2-CTA cluster without mapa (clears bit 24) with explicit release ordering.
__device__ __forceinline__ void mbar_arrive_tx_leader_cta2(uint32_t mbar_smem_addr, uint32_t tx_bytes) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT(tx_bytes <= 0xfffffu);
  const uint32_t leader_addr = mbar_smem_addr & ~0x01000000u;
  SCAL_PERTURB_POINT();
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;" ::"r"(leader_addr),
               "r"(tx_bytes)
               : "memory");
}

}  // namespace scal::cuda::sm100

#endif  // SCAL_CUDA_SM100_SYNC_HPP_
