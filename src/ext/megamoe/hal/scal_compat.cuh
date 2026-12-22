// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_HAL_SCAL_COMPAT_CUH_
#define MSCCLPP_EXT_MEGAMOE_HAL_SCAL_COMPAT_CUH_

#include <cstdint>
#include <scal/debug.hpp>

namespace mscclpp::megamoe::hal::scal_compat {

// Keep the downstream instructions from MSCCL++ 9566309f outside the unmodified
// chhwang/scal bfda09c69156e32ab14699dda687336a956d94bb snapshot (0.3.0 candidate).
// Retire each binding when SCAL exposes the same qualifiers and operands.

// #1022: raw bulk weight loads must carry the caller's L2 policy.
__device__ __forceinline__ void tma_load_1d_cta(uint32_t smem_dst, const void* global_src, uint32_t bytes,
                                                uint32_t mbar_smem_addr, uint64_t l2_hint) {
  SCAL_EXPECT_ALIGNED(smem_dst, 16u);
  SCAL_EXPECT_PTR_ALIGNED(global_src, 16u);
  SCAL_EXPECT((bytes & 15u) == 0u);
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_PERTURB_POINT();
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
          smem_dst),
      "l"(global_src), "r"(bytes), "r"(mbar_smem_addr), "l"(l2_hint)
      : "memory");
}

// #1029: relaxed arrivals/waits rely on the surrounding tcgen05 fences.
__device__ __forceinline__ void mbar_arrive_relaxed_cluster_leader_cta2(uint32_t mbar_smem_addr) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  const uint32_t leader_addr = mbar_smem_addr & 0xfeffffffu;
  SCAL_PERTURB_POINT();
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" ::"r"(leader_addr) : "memory");
}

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

__device__ __forceinline__ void mbar_wait_parity_relaxed_cluster(uint32_t mbar_smem_addr, uint32_t phase) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT((phase & ~1u) == 0u);
  constexpr uint32_t kTimeoutNs = 0x989680u;  // 10,000,000 ns suspend hint
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "LAB_WAIT:\n\t"
      "mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 p, [%0], %1, %2;\n\t"
      "@!p bra LAB_WAIT;\n\t"
      "}" ::"r"(mbar_smem_addr),
      "r"(phase), "r"(kTimeoutNs)
      : "memory");
}

// Forwarding shared-stage reads requires an explicit cluster release.
__device__ __forceinline__ void mbar_arrive_release_cluster(uint32_t mbar_smem_addr, uint32_t target_cta_rank) {
  SCAL_EXPECT_ALIGNED(mbar_smem_addr, 8u);
  SCAL_EXPECT(target_cta_rank < 16u);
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

// #1026: preserve the non-FTZ SwiGLU instructions and packed lane order.
__device__ __forceinline__ void cvt_bf16x2_to_f32x2(uint32_t bf16x2, float& lo, float& hi) {
  asm("{ .reg .b16 b0, b1; mov.b32 {b0, b1}, %2; cvt.f32.bf16 %0, b0; cvt.f32.bf16 %1, b1; }"
      : "=f"(lo), "=f"(hi)
      : "r"(bf16x2));
}

__device__ __forceinline__ float math_ex2_f32_approx_noftz(float x) {
  float out;
  asm("ex2.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ float math_rcp_f32_approx_noftz(float x) {
  float out;
  asm("rcp.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ float math_div_f32_full(float num, float den) {
  float out;
  asm("div.full.f32 %0, %1, %2;" : "=f"(out) : "f"(num), "f"(den));
  return out;
}

// W8 weight decode on CUDA 13.0–13.2.
__device__ __forceinline__ void cvt_f16x2_to_f32x2(uint32_t f16x2, float& lo, float& hi) {
  asm("{ .reg .f16 h0, h1; mov.b32 {h0, h1}, %2; cvt.f32.f16 %0, h0; cvt.f32.f16 %1, h1; }"
      : "=f"(lo), "=f"(hi)
      : "r"(f16x2));
}

}  // namespace mscclpp::megamoe::hal::scal_compat

#endif  // MSCCLPP_EXT_MEGAMOE_HAL_SCAL_COMPAT_CUH_
