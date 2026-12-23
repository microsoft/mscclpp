// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM90_SYNC_HPP_
#define SCAL_CUDA_SM90_SYNC_HPP_

#include <cstdint>

#include "../sync.hpp"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900)
#error "scal/cuda/sm90 requires sm_90 or higher"
#endif

namespace scal::cuda::sm90 {

using cuda::bar_arrive_cta;
using cuda::bar_sync_cta;
using cuda::fence_acq_rel_cta;
using cuda::fence_acq_rel_gpu;
using cuda::fence_acq_rel_sys;
using cuda::fence_alias;
using cuda::fence_sc_cta;
using cuda::fence_sc_gpu;
using cuda::fence_sys;
using cuda::mbar_arrive_cta;
using cuda::mbar_arrive_noinc_cta;
using cuda::mbar_init_cta;
using cuda::mbar_inval_cta;
using cuda::warp_sync;

// Elect one active lane in a warp (elect.sync is not .aligned in PTX ISA 9.5).
__device__ __forceinline__ bool warp_elect() {
  uint32_t pred = 0u;
  uint32_t lane = 0u;
  asm volatile(
      "{\n\t"
      ".reg .b32 rx;\n\t"
      ".reg .pred px;\n\t"
      "elect.sync rx|px, %2;\n\t"
      "@px mov.s32 %1, 1;\n\t"
      "mov.s32 %0, rx;\n\t"
      "}"
      : "+r"(lane), "+r"(pred)
      : "r"(0xffffffffu));
  return pred != 0u;
}

// Query this CTA's linear rank or X/Y/Z coordinate within its cluster.
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  return rank;
}

__device__ __forceinline__ uint32_t cluster_id_x() {
  uint32_t x;
  asm volatile("mov.u32 %0, %%cluster_ctaid.x;" : "=r"(x));
  return x;
}

__device__ __forceinline__ uint32_t cluster_id_y() {
  uint32_t y;
  asm volatile("mov.u32 %0, %%cluster_ctaid.y;" : "=r"(y));
  return y;
}

__device__ __forceinline__ uint32_t cluster_id_z() {
  uint32_t z;
  asm volatile("mov.u32 %0, %%cluster_ctaid.z;" : "=r"(z));
  return z;
}

// Query the cluster's X/Y/Z CTA dimensions.
__device__ __forceinline__ uint32_t cluster_dim_x() {
  uint32_t x;
  asm volatile("mov.u32 %0, %%cluster_nctaid.x;" : "=r"(x));
  return x;
}

__device__ __forceinline__ uint32_t cluster_dim_y() {
  uint32_t y;
  asm volatile("mov.u32 %0, %%cluster_nctaid.y;" : "=r"(y));
  return y;
}

__device__ __forceinline__ uint32_t cluster_dim_z() {
  uint32_t z;
  asm volatile("mov.u32 %0, %%cluster_nctaid.z;" : "=r"(z));
  return z;
}

// Make mbarrier.init writes visible to all CTAs in the cluster and the async proxy.
__device__ __forceinline__ void fence_mbar_init_cluster() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

// Cluster-scope acquire-release and sequentially-consistent thread fences.
__device__ __forceinline__ void fence_acq_rel_cluster() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.acq_rel.cluster;" ::: "memory");
}

__device__ __forceinline__ void fence_sc_cluster() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.sc.cluster;" ::: "memory");
}

// Order generic SMEM writes before async proxy reads (TMA store, UTCCP/UMMA).
__device__ __forceinline__ void fence_async_smem_cta() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// Order generic cluster-SMEM accesses with async proxy accesses across CTAs in a cluster.
__device__ __forceinline__ void fence_async_smem_cluster() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.proxy.async.shared::cluster;" ::: "memory");
}

// Uni-directional async::generic proxy fences at cluster scope (PTX ISA 9.5 §9.7.15.4).
__device__ __forceinline__ void fence_async_acquire_cluster() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;" ::: "memory");
}

__device__ __forceinline__ void fence_async_release_cluster() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;" ::: "memory");
}

// Order generic global writes before async proxy global reads (TMA load).
__device__ __forceinline__ void fence_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

// Publish generic tensormap writes to the tensormap proxy (.cta / .cluster / .gpu / .sys scope).
__device__ __forceinline__ void fence_tmap_release_cta() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.proxy.tensormap::generic.release.cta;" ::: "memory");
}

__device__ __forceinline__ void fence_tmap_release_cluster() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.proxy.tensormap::generic.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void fence_tmap_release_gpu() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.proxy.tensormap::generic.release.gpu;" ::: "memory");
}

__device__ __forceinline__ void fence_tmap_release_sys() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.proxy.tensormap::generic.release.sys;" ::: "memory");
}

// Acquire published 128-byte tensormap descriptor into the tensormap proxy (.cta / .cluster / .gpu / .sys scope).
__device__ __forceinline__ void fence_tmap_acquire_cta(const void* tmap_ptr) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_PERTURB_POINT();
  asm volatile("fence.proxy.tensormap::generic.acquire.cta [%0], 128;" ::"l"(tmap_ptr) : "memory");
}

__device__ __forceinline__ void fence_tmap_acquire_cluster(const void* tmap_ptr) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_PERTURB_POINT();
  asm volatile("fence.proxy.tensormap::generic.acquire.cluster [%0], 128;" ::"l"(tmap_ptr) : "memory");
}

__device__ __forceinline__ void fence_tmap_acquire_gpu(const void* tmap_ptr) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_PERTURB_POINT();
  asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(tmap_ptr) : "memory");
}

__device__ __forceinline__ void fence_tmap_acquire_sys(const void* tmap_ptr) {
  SCAL_EXPECT_PTR_ALIGNED(tmap_ptr, 64u);
  SCAL_PERTURB_POINT();
  asm volatile("fence.proxy.tensormap::generic.acquire.sys [%0], 128;" ::"l"(tmap_ptr) : "memory");
}

// Add expected transaction bytes to a CTA-local mbarrier without arriving.
__device__ __forceinline__ void mbar_expect_tx_cta(uint32_t mbar_smem_addr, uint32_t tx_bytes) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT(tx_bytes <= 0xfffffu);
  SCAL_PERTURB_POINT();
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" ::"r"(mbar_smem_addr), "r"(tx_bytes)
               : "memory");
}

// Local-CTA expect-tx arrival; tx_bytes must match total bytes delivered for the stage.
__device__ __forceinline__ void mbar_arrive_tx_cta(uint32_t mbar_smem_addr, uint32_t tx_bytes) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT(tx_bytes <= 0xfffffu);
  SCAL_PERTURB_POINT();
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(mbar_smem_addr), "r"(tx_bytes)
               : "memory");
}

// Remote-CTA cluster arrival on a peer CTA's mbarrier via mapa.shared::cluster.
__device__ __forceinline__ void mbar_arrive_peer(uint32_t mbar_smem_addr, uint32_t target_cta_rank) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT(target_cta_rank < ::scal::detail::cluster_size());
  SCAL_PERTURB_POINT();
  asm volatile(
      "{\n\t"
      ".reg .b32 rem_addr;\n\t"
      "mapa.shared::cluster.u32 rem_addr, %0, %1;\n\t"
      "mbarrier.arrive.shared::cluster.b64 _, [rem_addr];\n\t"
      "}" ::"r"(mbar_smem_addr),
      "r"(target_cta_rank)
      : "memory");
}

// Signal the target CTA's mbarrier without ordering memory accesses.
__device__ __forceinline__ void mbar_arrive_relaxed_cluster(uint32_t mbar_smem_addr, uint32_t target_cta_rank) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT(target_cta_rank < ::scal::detail::cluster_size());
  SCAL_PERTURB_POINT();
  asm volatile(
      "{\n\t"
      ".reg .b32 rem_addr;\n\t"
      "mapa.shared::cluster.u32 rem_addr, %0, %1;\n\t"
      "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [rem_addr];\n\t"
      "}" ::"r"(mbar_smem_addr),
      "r"(target_cta_rank)
      : "memory");
}

// Publish prior accesses with a cluster-scope release to the target CTA's mbarrier.
__device__ __forceinline__ void mbar_arrive_release_cluster(uint32_t mbar_smem_addr, uint32_t target_cta_rank) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT(target_cta_rank < ::scal::detail::cluster_size());
  SCAL_PERTURB_POINT();
  asm volatile(
      "{\n\t"
      ".reg .b32 rem_addr;\n\t"
      "mapa.shared::cluster.u32 rem_addr, %0, %1;\n\t"
      "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [rem_addr];\n\t"
      "}" ::"r"(mbar_smem_addr),
      "r"(target_cta_rank)
      : "memory");
}

// Predicated remote-CTA expect-tx arrival via mapa.shared::cluster.
__device__ __forceinline__ void mbar_arrive_tx_peer(uint32_t mbar_smem_addr, uint32_t target_cta_rank,
                                                    uint32_t tx_bytes, uint32_t pred) {
  SCAL_EXPECT(pred == 0u || ((mbar_smem_addr & 7u) == 0u && target_cta_rank < ::scal::detail::cluster_size() &&
                             tx_bytes <= 0xfffffu));
  if (pred != 0u) {
    SCAL_PERTURB_POINT();
  }
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      ".reg .b32 rem_addr;\n\t"
      "setp.ne.u32 p, %2, 0;\n\t"
      "@p mapa.shared::cluster.u32 rem_addr, %0, %1;\n\t"
      "@p mbarrier.arrive.expect_tx.shared::cluster.b64 _, [rem_addr], %3;\n\t"
      "}" ::"r"(mbar_smem_addr),
      "r"(target_cta_rank), "r"(pred), "r"(tx_bytes)
      : "memory");
}

// Non-blocking parity try-wait for pipeline lookahead.
__device__ __forceinline__ bool mbar_try_wait_parity_cta(uint32_t mbar_smem_addr, uint32_t phase) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT((phase & ~1u) == 0u);
  uint32_t ready;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(ready)
      : "r"(mbar_smem_addr), "r"(phase)
      : "memory");
  return ready != 0u;
}

// Non-blocking parity test-wait without sleeping/yielding.
__device__ __forceinline__ bool mbar_test_wait_parity_cta(uint32_t mbar_smem_addr, uint32_t phase, uint32_t pred = 1u) {
  SCAL_EXPECT(pred == 0u || ((mbar_smem_addr & 7u) == 0u && (phase & ~1u) == 0u));
  uint32_t ready = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p_ready;\n\t"
      ".reg .pred p_en;\n\t"
      "setp.ne.u32 p_en, %3, 0;\n\t"
      "@p_en mbarrier.test_wait.parity.shared::cta.b64 p_ready, [%1], %2;\n\t"
      "@p_en selp.b32 %0, 1, 0, p_ready;\n\t"
      "}"
      : "+r"(ready)
      : "r"(mbar_smem_addr), "r"(phase), "r"(pred)
      : "memory");
  return ready != 0u;
}

// Blocking parity wait with 10 ms suspend-hint timeout; pair with mbar_try_wait_parity_cta() lookahead in steady state.
__device__ __forceinline__ void mbar_wait_parity_cta(uint32_t mbar_smem_addr, uint32_t phase) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT((phase & ~1u) == 0u);
  constexpr uint32_t kTimeoutNs = 0x989680u;  // 10,000,000 ns suspend hint
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "LAB_WAIT:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n\t"
      "@p bra DONE;\n\t"
      "bra LAB_WAIT;\n\t"
      "DONE:\n\t"
      "}" ::"r"(mbar_smem_addr),
      "r"(phase), "r"(kTimeoutNs)
      : "memory");
}

// Non-blocking cluster-acquire parity try-wait for cross-CTA pipeline lookahead.
__device__ __forceinline__ bool mbar_try_wait_parity_cluster(uint32_t mbar_smem_addr, uint32_t phase) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT((phase & ~1u) == 0u);
  uint32_t ready;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(ready)
      : "r"(mbar_smem_addr), "r"(phase)
      : "memory");
  return ready != 0u;
}

// Non-blocking cluster-acquire parity test-wait without sleeping/yielding.
__device__ __forceinline__ bool mbar_test_wait_parity_cluster(uint32_t mbar_smem_addr, uint32_t phase,
                                                              uint32_t pred = 1u) {
  SCAL_EXPECT(pred == 0u || ((mbar_smem_addr & 7u) == 0u && (phase & ~1u) == 0u));
  uint32_t ready = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p_ready;\n\t"
      ".reg .pred p_en;\n\t"
      "setp.ne.u32 p_en, %3, 0;\n\t"
      "@p_en mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p_ready, [%1], %2;\n\t"
      "@p_en selp.b32 %0, 1, 0, p_ready;\n\t"
      "}"
      : "+r"(ready)
      : "r"(mbar_smem_addr), "r"(phase), "r"(pred)
      : "memory");
  return ready != 0u;
}

// Blocking cluster-acquire parity wait with 10 ms suspend-hint timeout.
__device__ __forceinline__ void mbar_wait_parity_cluster(uint32_t mbar_smem_addr, uint32_t phase) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT((phase & ~1u) == 0u);
  constexpr uint32_t kTimeoutNs = 0x989680u;  // 10,000,000 ns suspend hint
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "LAB_WAIT_CLUSTER:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1, %2;\n\t"
      "@p bra DONE_CLUSTER;\n\t"
      "bra LAB_WAIT_CLUSTER;\n\t"
      "DONE_CLUSTER:\n\t"
      "}" ::"r"(mbar_smem_addr),
      "r"(phase), "r"(kTimeoutNs)
      : "memory");
}

// Check the local mbarrier once. The thread may suspend; success does not acquire memory.
__device__ __forceinline__ bool mbar_try_wait_parity_relaxed_cluster(uint32_t mbar_smem_addr, uint32_t phase) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT((phase & ~1u) == 0u);
  uint32_t ready;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 p, [%1], %2;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(ready)
      : "r"(mbar_smem_addr), "r"(phase)
      : "memory");
  return ready != 0u;
}

// Wait for phase completion without acquire ordering. The 10 ms hint applies to each attempt.
__device__ __forceinline__ void mbar_wait_parity_relaxed_cluster(uint32_t mbar_smem_addr, uint32_t phase) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT((phase & ~1u) == 0u);
  constexpr uint32_t kTimeoutNs = 0x989680u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "LAB_WAIT_RELAXED_CLUSTER:\n\t"
      "mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 p, [%0], %1, %2;\n\t"
      "@!p bra LAB_WAIT_RELAXED_CLUSTER;\n\t"
      "}" ::"r"(mbar_smem_addr),
      "r"(phase), "r"(kTimeoutNs)
      : "memory");
}

// Dynamic per-warpgroup register reallocation (128-thread warpgroup convergent).
template <uint32_t RegCount>
__device__ __forceinline__ void reg_inc_wg() {
  static_assert(RegCount >= 24 && RegCount <= 256 && RegCount % 8 == 0);
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(RegCount));
}

template <uint32_t RegCount>
__device__ __forceinline__ void reg_dec_wg() {
  static_assert(RegCount >= 24 && RegCount <= 256 && RegCount % 8 == 0);
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(RegCount));
}

// Full cluster-wide barrier (arrive + wait).
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

// Split relaxed cluster barrier (relaxed arrive does not order prior global writes).
__device__ __forceinline__ void cluster_arrive_relaxed() {
  SCAL_PERTURB_POINT();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

// Split release/acquire cluster barrier.
__device__ __forceinline__ void cluster_arrive_release() {
  SCAL_PERTURB_POINT();
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait_acquire() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

}  // namespace scal::cuda::sm90

#endif  // SCAL_CUDA_SM90_SYNC_HPP_
