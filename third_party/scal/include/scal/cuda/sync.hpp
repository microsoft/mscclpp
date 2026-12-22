// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SYNC_HPP_
#define SCAL_CUDA_SYNC_HPP_

#include <cstdint>

#include "../debug.hpp"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#error "scal/cuda requires sm_80 or higher"
#endif

namespace scal::cuda {

// Initialize one 8-byte SMEM mbarrier (follow with fence_mbar_init_cluster() on SM90+ clusters before use).
__device__ __forceinline__ void mbar_init_cta(uint32_t mbar_smem_addr, uint32_t arrive_count) {
  SCAL_EXPECT(__popc(__match_any_sync(__activemask(), mbar_smem_addr)) == 1);
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT(arrive_count > 0u && arrive_count <= 0xfffffu);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(mbar_smem_addr), "r"(arrive_count) : "memory");
}

// Invalidate a CTA-local mbarrier before reusing its SMEM storage.
__device__ __forceinline__ void mbar_inval_cta(uint32_t mbar_smem_addr) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(mbar_smem_addr) : "memory");
}

// Local-CTA mbarrier arrival (arrival count += 1).
__device__ __forceinline__ void mbar_arrive_cta(uint32_t mbar_smem_addr) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(mbar_smem_addr) : "memory");
}

// Bind pending cp.async transfers to a CTA-local mbarrier without incrementing its arrival count.
__device__ __forceinline__ void mbar_arrive_noinc_cta(uint32_t mbar_smem_addr) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(mbar_smem_addr) : "memory");
}

// Hardware named-barrier sync/arrive (barrier_id in [0, 15], thread_count multiple of 32).
__device__ __forceinline__ void bar_sync_cta(uint32_t barrier_id, uint32_t thread_count) {
  SCAL_EXPECT(barrier_id < 16u);
  SCAL_EXPECT(thread_count > 0u && thread_count <= 1024u && (thread_count & 31u) == 0u);
  asm volatile("bar.sync %0, %1;" ::"r"(barrier_id), "r"(thread_count) : "memory");
}

__device__ __forceinline__ void bar_arrive_cta(uint32_t barrier_id, uint32_t thread_count) {
  SCAL_EXPECT(barrier_id < 16u);
  SCAL_EXPECT(thread_count > 0u && thread_count <= 1024u && (thread_count & 31u) == 0u);
  asm volatile("bar.arrive %0, %1;" ::"r"(barrier_id), "r"(thread_count) : "memory");
}

// Warp-level synchronization barrier (bar.warp.sync; establishes intra-warp sw handoff after single-lane acquire).
__device__ __forceinline__ void warp_sync(uint32_t mask = 0xffffffffu) {
  SCAL_EXPECT((mask & (1u << ::scal::detail::lane_id())) != 0u);
  SCAL_PERTURB_POINT();
  asm volatile("bar.warp.sync %0;" ::"r"(mask) : "memory");
}

// Acquire-release memory fences at CTA, GPU, and system scope.
__device__ __forceinline__ void fence_acq_rel_cta() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.acq_rel.cta;" ::: "memory");
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ void fence_acq_rel_sys() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.acq_rel.sys;" ::: "memory");
}

// Sequentially-consistent memory fences at CTA, GPU, and system scope.
__device__ __forceinline__ void fence_sc_cta() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.sc.cta;" ::: "memory");
}

__device__ __forceinline__ void fence_sc_gpu() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.sc.gpu;" ::: "memory");
}

__device__ __forceinline__ void fence_sys() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.sc.sys;" ::: "memory");
}

// Order generic memory accesses across virtual-address aliases of the same physical location.
__device__ __forceinline__ void fence_alias() {
  SCAL_PERTURB_POINT();
  asm volatile("fence.proxy.alias;" ::: "memory");
}

}  // namespace scal::cuda

#endif  // SCAL_CUDA_SYNC_HPP_
