// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef KORPA_SM100_ALU_HPP_
#define KORPA_SM100_ALU_HPP_

#include <vector_types.h>

#include <cstdint>

#include "../debug.hpp"

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ < 1000 || \
                               __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1100)
#error "korpa/sm100 requires an SM100-family (sm_100f/sm_100a/sm_103f/sm_103a) compilation target"
#endif

namespace korpa::sm100 {

// Expand two packed UE8M0 block-scale bytes into packed BF16x2.
__device__ __forceinline__ uint32_t cvt_ue8m0x2_to_bf16x2(uint16_t packed_ue8m0) {
  uint32_t bf16x2;
  asm("cvt.rn.bf16x2.ue8m0x2 %0, %1;" : "=r"(bf16x2) : "h"(packed_ue8m0));
  return bf16x2;
}

// Convert two FP32 values into packed BF16x2 (lo in low 16 bits, hi in high 16 bits).
__device__ __forceinline__ uint32_t cvt_f32x2_to_bf16x2(float lo, float hi) {
  uint32_t bf16x2;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bf16x2) : "f"(hi), "f"(lo));
  return bf16x2;
}

// Convert two FP32 values into packed saturated FP8 E4M3x2 (lo in low byte, hi in high byte).
__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t e4m3x2;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2) : "f"(hi), "f"(lo));
  return e4m3x2;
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

// Dual-issue packed FP32x2 fused multiply-add (a * b + c).
template <bool Ftz = false>
__device__ __forceinline__ float2 math_fma_f32x2(float2 a, float2 b, float2 c) {
  float2 out;
  if constexpr (!Ftz) {
    asm("{\n\t"
        ".reg .b64 ra, rb, rc, rd;\n\t"
        "mov.b64 ra, {%2, %3};\n\t"
        "mov.b64 rb, {%4, %5};\n\t"
        "mov.b64 rc, {%6, %7};\n\t"
        "fma.rn.f32x2 rd, ra, rb, rc;\n\t"
        "mov.b64 {%0, %1}, rd;\n\t"
        "}"
        : "=f"(out.x), "=f"(out.y)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y), "f"(c.x), "f"(c.y));
  } else {
    asm("{\n\t"
        ".reg .b64 ra, rb, rc, rd;\n\t"
        "mov.b64 ra, {%2, %3};\n\t"
        "mov.b64 rb, {%4, %5};\n\t"
        "mov.b64 rc, {%6, %7};\n\t"
        "fma.rn.ftz.f32x2 rd, ra, rb, rc;\n\t"
        "mov.b64 {%0, %1}, rd;\n\t"
        "}"
        : "=f"(out.x), "=f"(out.y)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y), "f"(c.x), "f"(c.y));
  }
  return out;
}

// Dual-issue packed FP32x2 multiply (a * b).
template <bool Ftz = false>
__device__ __forceinline__ float2 math_mul_f32x2(float2 a, float2 b) {
  float2 out;
  if constexpr (!Ftz) {
    asm("{\n\t"
        ".reg .b64 ra, rb, rd;\n\t"
        "mov.b64 ra, {%2, %3};\n\t"
        "mov.b64 rb, {%4, %5};\n\t"
        "mul.rn.f32x2 rd, ra, rb;\n\t"
        "mov.b64 {%0, %1}, rd;\n\t"
        "}"
        : "=f"(out.x), "=f"(out.y)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  } else {
    asm("{\n\t"
        ".reg .b64 ra, rb, rd;\n\t"
        "mov.b64 ra, {%2, %3};\n\t"
        "mov.b64 rb, {%4, %5};\n\t"
        "mul.rn.ftz.f32x2 rd, ra, rb;\n\t"
        "mov.b64 {%0, %1}, rd;\n\t"
        "}"
        : "=f"(out.x), "=f"(out.y)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  }
  return out;
}

// Dual-issue packed FP32x2 add (a + b).
template <bool Ftz = false>
__device__ __forceinline__ float2 math_add_f32x2(float2 a, float2 b) {
  float2 out;
  if constexpr (!Ftz) {
    asm("{\n\t"
        ".reg .b64 ra, rb, rd;\n\t"
        "mov.b64 ra, {%2, %3};\n\t"
        "mov.b64 rb, {%4, %5};\n\t"
        "add.rn.f32x2 rd, ra, rb;\n\t"
        "mov.b64 {%0, %1}, rd;\n\t"
        "}"
        : "=f"(out.x), "=f"(out.y)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  } else {
    asm("{\n\t"
        ".reg .b64 ra, rb, rd;\n\t"
        "mov.b64 ra, {%2, %3};\n\t"
        "mov.b64 rb, {%4, %5};\n\t"
        "add.rn.ftz.f32x2 rd, ra, rb;\n\t"
        "mov.b64 {%0, %1}, rd;\n\t"
        "}"
        : "=f"(out.x), "=f"(out.y)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  }
  return out;
}

// Fast approximate base-2 exponential in FP32 (FTZ).
__device__ __forceinline__ float math_ex2_f32_approx(float x) {
  float out;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

// Fast approximate base-2 logarithm in FP32 (FTZ).
__device__ __forceinline__ float math_lg2_f32_approx(float x) {
  KORPA_EXPECT(x > 0.0f);
  float out;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

// Fast approximate reciprocal in FP32 (FTZ).
__device__ __forceinline__ float math_rcp_f32_approx(float x) {
  KORPA_EXPECT(x != 0.0f);
  float out;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

}  // namespace korpa::sm100

#endif  // KORPA_SM100_ALU_HPP_
