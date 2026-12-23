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

using cuda::cvt_bf16x2_to_f32x2;
using cuda::cvt_f32x2_to_bf16x2;
using cuda::math_div_f32_full;
using cuda::math_ex2_f32_approx;
using cuda::math_lg2_f32_approx;
using cuda::math_rcp_f32_approx;

// Convert two FP32 values into packed saturated FP8 E4M3x2 (lo in low byte, hi in high byte).
__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t e4m3x2;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2) : "f"(hi), "f"(lo));
  return e4m3x2;
}

// Convert packed BF16x2 into saturated FP8 E4M3x2 (native PTX on CUDA >= 13.1, BF16->FP32->E4M3 fallback on 13.0).
__device__ __forceinline__ uint16_t cvt_bf16x2_to_e4m3x2(uint32_t bf16x2) {
  uint16_t e4m3x2;
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)
  asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2) : "r"(bf16x2));
#else
  float lo, hi;
  asm("{ .reg .b16 b0, b1; mov.b32 {b0, b1}, %2; cvt.f32.bf16 %0, b0; cvt.f32.bf16 %1, b1; }"
      : "=f"(lo), "=f"(hi)
      : "r"(bf16x2));
  e4m3x2 = cvt_f32x2_to_e4m3x2(lo, hi);
#endif
  return e4m3x2;
}

// Widen two packed FP8 E4M3 weights into packed FP16x2.
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t e4m3x2) {
  uint32_t f16x2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(e4m3x2));
  return f16x2;
}

// Widen two packed FP8 E4M3 weights into BF16x2 (native PTX on CUDA >= 13.3, FP16->FP32->BF16 fallback on 13.0-13.2).
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_bf16x2(uint16_t e4m3x2) {
  uint32_t bf16x2;
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 3)
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf16x2) : "h"(e4m3x2));
#else
  uint32_t f16x2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(e4m3x2));
  float lo, hi;
  asm("{ .reg .f16 h0, h1; mov.b32 {h0, h1}, %2; cvt.f32.f16 %0, h0; cvt.f32.f16 %1, h1; }"
      : "=f"(lo), "=f"(hi)
      : "r"(f16x2));
  bf16x2 = cvt_f32x2_to_bf16x2(lo, hi);
#endif
  return bf16x2;
}

// Widen 4 packed FP8 E4M3 weights into two BF16x2 registers.
__device__ __forceinline__ void cvt_e4m3x4_to_bf16x2x2(uint32_t e4m3x4, uint32_t& bf16x2_lo, uint32_t& bf16x2_hi) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 3)
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; cvt.rn.bf16x2.e4m3x2 %0, lo; cvt.rn.bf16x2.e4m3x2 %1, hi; }"
      : "=r"(bf16x2_lo), "=r"(bf16x2_hi)
      : "r"(e4m3x4));
#else
  uint32_t f16_lo, f16_hi;
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; cvt.rn.f16x2.e4m3x2 %0, lo; cvt.rn.f16x2.e4m3x2 %1, hi; }"
      : "=r"(f16_lo), "=r"(f16_hi)
      : "r"(e4m3x4));
  float f0, f1, f2, f3;
  asm("{ .reg .f16 h0, h1; mov.b32 {h0, h1}, %2; cvt.f32.f16 %0, h0; cvt.f32.f16 %1, h1; }"
      : "=f"(f0), "=f"(f1)
      : "r"(f16_lo));
  asm("{ .reg .f16 h0, h1; mov.b32 {h0, h1}, %2; cvt.f32.f16 %0, h0; cvt.f32.f16 %1, h1; }"
      : "=f"(f2), "=f"(f3)
      : "r"(f16_hi));
  bf16x2_lo = cvt_f32x2_to_bf16x2(f0, f1);
  bf16x2_hi = cvt_f32x2_to_bf16x2(f2, f3);
#endif
}

// Packed BF16x2 multiply.
__device__ __forceinline__ uint32_t math_mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t out;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
  return out;
}

}  // namespace scal::cuda::sm90

#endif  // SCAL_CUDA_SM90_ALU_HPP_
