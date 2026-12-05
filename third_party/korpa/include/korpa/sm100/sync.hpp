// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef KORPA_SM100_SYNC_HPP_
#define KORPA_SM100_SYNC_HPP_

#include <cstdint>

#include "../debug.hpp"

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ < 1000 || \
                               __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1100)
#error "korpa/sm100 requires an SM100-family (sm_100f/sm_100a/sm_103f/sm_103a) compilation target"
#endif

namespace korpa::sm100 {

// Hardware named-barrier IDs on SM100 (user barrier IDs start at +8).
inline constexpr uint32_t kEpilogueBarrierId = 1u;
inline constexpr uint32_t kTransformBarrierId = 3u;
inline constexpr uint32_t kFirstUserBarrierId = 8u;

// Elect one active lane in a converged warp.
__device__ __forceinline__ bool warp_elect() {
  KORPA_EXPECT_WARP_CONVERGENT();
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

// Initialize one 8-byte SMEM mbarrier; follow with fence_mbar_init_cluster() before use.
__device__ __forceinline__ void mbar_init_cta(uint32_t mbar_smem_addr, uint32_t arrive_count) {
  KORPA_EXPECT(__popc(__match_any_sync(__activemask(), mbar_smem_addr)) == 1);
  KORPA_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  KORPA_EXPECT(arrive_count > 0u);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(mbar_smem_addr), "r"(arrive_count) : "memory");
}

// Make mbarrier.init writes visible to all CTAs in the cluster and the async proxy.
__device__ __forceinline__ void fence_mbar_init_cluster() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

// Order generic SMEM writes before async proxy reads (TMA store, UTCCP/UMMA).
__device__ __forceinline__ void fence_async_smem_cta() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// Order generic global writes before async proxy global reads (TMA load).
__device__ __forceinline__ void fence_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

// Local-CTA mbarrier arrival (arrival count += 1).
__device__ __forceinline__ void mbar_arrive_cta(uint32_t mbar_smem_addr) {
  KORPA_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(mbar_smem_addr) : "memory");
}

// Local-CTA expect-tx arrival; tx_bytes must match total bytes delivered for the stage.
__device__ __forceinline__ void mbar_arrive_tx_cta(uint32_t mbar_smem_addr, uint32_t tx_bytes) {
  KORPA_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  KORPA_EXPECT(tx_bytes > 0u);
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(mbar_smem_addr), "r"(tx_bytes)
               : "memory");
}

// Remote-CTA cluster arrival on a peer CTA's mbarrier via mapa.shared::cluster.
__device__ __forceinline__ void mbar_arrive_peer(uint32_t mbar_smem_addr, uint32_t target_cta_rank) {
  KORPA_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  KORPA_EXPECT(target_cta_rank < 16u);
  asm volatile(
      "{\n\t"
      ".reg .b32 rem_addr;\n\t"
      "mapa.shared::cluster.u32 rem_addr, %0, %1;\n\t"
      "mbarrier.arrive.shared::cluster.b64 _, [rem_addr];\n\t"
      "}" ::"r"(mbar_smem_addr),
      "r"(target_cta_rank)
      : "memory");
}

// Fast arrival to CTA 0 in a 2-CTA cluster without mapa: bit 24 encodes CTA rank parity, so & 0xfeffffffu maps CTA 1
// to CTA 0.
__device__ __forceinline__ void mbar_arrive_leader_cta2(uint32_t mbar_smem_addr) {
  KORPA_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  const uint32_t leader_addr = mbar_smem_addr & 0xfeffffffu;
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(leader_addr) : "memory");
}

// Fast expect-tx arrival to CTA 0 in a 2-CTA cluster without mapa (clears bit 24) with explicit release ordering.
__device__ __forceinline__ void mbar_arrive_tx_leader_cta2(uint32_t mbar_smem_addr, uint32_t tx_bytes) {
  KORPA_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  KORPA_EXPECT(tx_bytes > 0u);
  const uint32_t leader_addr = mbar_smem_addr & ~0x01000000u;
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;" ::"r"(leader_addr),
               "r"(tx_bytes)
               : "memory");
}

// Bind pending cp.async transfers to a CTA-local mbarrier without incrementing its arrival count.
__device__ __forceinline__ void mbar_arrive_noinc_cta(uint32_t mbar_smem_addr) {
  KORPA_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(mbar_smem_addr) : "memory");
}

// Predicated remote-CTA expect-tx arrival via mapa.shared::cluster.
__device__ __forceinline__ void mbar_arrive_peer_tx(uint32_t mbar_smem_addr, uint32_t target_cta_rank,
                                                    uint32_t tx_bytes, uint32_t pred) {
  KORPA_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  KORPA_EXPECT(pred == 0u || (target_cta_rank < 16u && tx_bytes > 0u));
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
  KORPA_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  KORPA_EXPECT((phase & ~1u) == 0u);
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
  KORPA_EXPECT(pred == 0u || ((mbar_smem_addr & 7u) == 0u && (phase & ~1u) == 0u));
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
  KORPA_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  KORPA_EXPECT((phase & ~1u) == 0u);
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

// Hardware named-barrier sync/arrive; use kFirstUserBarrierId + N (>= 8) to avoid colliding with epilogue/transform
// IDs.
__device__ __forceinline__ void bar_sync_cta(uint32_t barrier_id, uint32_t thread_count) {
  KORPA_EXPECT(barrier_id < 16u);
  KORPA_EXPECT(thread_count > 0u && (thread_count & 31u) == 0u);
  asm volatile("bar.sync %0, %1;" ::"r"(barrier_id), "r"(thread_count) : "memory");
}

__device__ __forceinline__ void bar_arrive_cta(uint32_t barrier_id, uint32_t thread_count) {
  KORPA_EXPECT(barrier_id < 16u);
  KORPA_EXPECT(thread_count > 0u && (thread_count & 31u) == 0u);
  asm volatile("bar.arrive %0, %1;" ::"r"(barrier_id), "r"(thread_count) : "memory");
}

// Dynamic per-warpgroup register reallocation (128-thread warpgroup convergent).
template <uint32_t RegCount>
__device__ __forceinline__ void reg_inc_wg() {
  static_assert(RegCount >= 24 && RegCount <= 256 && RegCount % 8 == 0);
  KORPA_EXPECT_WARP_CONVERGENT();
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(RegCount));
}

template <uint32_t RegCount>
__device__ __forceinline__ void reg_dec_wg() {
  static_assert(RegCount >= 24 && RegCount <= 256 && RegCount % 8 == 0);
  KORPA_EXPECT_WARP_CONVERGENT();
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(RegCount));
}

// Full cluster-wide barrier (arrive + wait).
__device__ __forceinline__ void cluster_sync() {
  KORPA_EXPECT_WARP_CONVERGENT();
  asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

// Split relaxed cluster barrier (relaxed arrive does not order prior global writes).
__device__ __forceinline__ void cluster_arrive_relaxed() {
  KORPA_EXPECT_WARP_CONVERGENT();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() {
  KORPA_EXPECT_WARP_CONVERGENT();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

// Split release/acquire cluster barrier.
__device__ __forceinline__ void cluster_arrive_release() {
  KORPA_EXPECT_WARP_CONVERGENT();
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait_acquire() {
  KORPA_EXPECT_WARP_CONVERGENT();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

}  // namespace korpa::sm100

#endif  // KORPA_SM100_SYNC_HPP_
