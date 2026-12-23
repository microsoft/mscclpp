// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_ALU_HPP_
#define SCAL_CUDA_ALU_HPP_

#include <cstdint>

#include "../debug.hpp"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#error "scal/cuda requires sm_80 or higher"
#endif

namespace scal::cuda {

// Widen one BF16 bit pattern to FP32.
__device__ __forceinline__ float cvt_bf16_to_f32(uint16_t bits) {
  float out;
  asm("cvt.f32.bf16 %0, %1;" : "=f"(out) : "h"(bits));
  return out;
}

// Widen one FP16 bit pattern to FP32.
__device__ __forceinline__ float cvt_f16_to_f32(uint16_t bits) {
  float out;
  asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
  return out;
}

// Convert two FP32 values into packed BF16x2 (lo in low 16 bits, hi in high 16 bits).
__device__ __forceinline__ uint32_t cvt_f32x2_to_bf16x2(float lo, float hi) {
  uint32_t bf16x2;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bf16x2) : "f"(hi), "f"(lo));
  return bf16x2;
}

// Full-range approximate FP32 division without FTZ (not correctly rounded).
__device__ __forceinline__ float math_div_f32_full(float num, float den) {
  float out;
  asm("div.full.f32 %0, %1, %2;" : "=f"(out) : "f"(num), "f"(den));
  return out;
}

// Fast approximate base-2 exponential in FP32 (FTZ).
__device__ __forceinline__ float math_ex2_f32_approx(float x) {
  float out;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

// Fast approximate base-2 exponential in FP32 (no FTZ).
__device__ __forceinline__ float math_ex2_f32_approx_noftz(float x) {
  float out;
  asm("ex2.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

// Fast approximate base-2 logarithm in FP32 (FTZ).
__device__ __forceinline__ float math_lg2_f32_approx(float x) {
  float out;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

// Fast approximate reciprocal in FP32 (FTZ).
__device__ __forceinline__ float math_rcp_f32_approx(float x) {
  float out;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

// Fast approximate reciprocal in FP32 (no FTZ).
__device__ __forceinline__ float math_rcp_f32_approx_noftz(float x) {
  float out;
  asm("rcp.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

// Fast approximate hyperbolic tangent in FP32 (SM75+ / PTX 7.0+).
__device__ __forceinline__ float math_tanh_f32_approx(float x) {
  float out;
  asm("tanh.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

}  // namespace scal::cuda

#endif  // SCAL_CUDA_ALU_HPP_
