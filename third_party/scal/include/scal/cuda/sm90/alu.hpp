// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM90_ALU_HPP_
#define SCAL_CUDA_SM90_ALU_HPP_

#include <cstdint>

#include "../alu.hpp"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900)
#error "scal/cuda/sm90 requires sm_90 or higher"
#endif

namespace scal::cuda::sm90 {

using cuda::cvt_bf16_to_f32;
using cuda::cvt_f16_to_f32;
using cuda::cvt_f32x2_to_bf16x2;
using cuda::math_div_f32_full;
using cuda::math_ex2_f32_approx;
using cuda::math_ex2_f32_approx_noftz;
using cuda::math_lg2_f32_approx;
using cuda::math_rcp_f32_approx;
using cuda::math_rcp_f32_approx_noftz;
using cuda::math_tanh_f32_approx;

// Convert two FP32 values into packed saturated FP8 E4M3x2 (lo in low byte, hi in high byte).
__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t e4m3x2;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2) : "f"(hi), "f"(lo));
  return e4m3x2;
}

// Widen two packed FP8 E4M3 weights into packed FP16x2.
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t e4m3x2) {
  uint32_t f16x2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(e4m3x2));
  return f16x2;
}

// Packed BF16x2 multiply.
__device__ __forceinline__ uint32_t math_mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t out;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
  return out;
}

}  // namespace scal::cuda::sm90

#endif  // SCAL_CUDA_SM90_ALU_HPP_
