// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM100_ALU_HPP_
#define SCAL_CUDA_SM100_ALU_HPP_

#include <vector_types.h>

#include <cstdint>

#include "../sm90/alu.hpp"

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ < 1000 || \
                               __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1100)
#error "scal/cuda/sm100 requires an sm_100f/sm_100a/sm_103f/sm_103a compilation target"
#endif

namespace scal::cuda::sm100 {

using sm90::cvt_bf16_to_f32;
using sm90::cvt_e4m3x2_to_f16x2;
using sm90::cvt_f16_to_f32;
using sm90::cvt_f32x2_to_bf16x2;
using sm90::cvt_f32x2_to_e4m3x2;
using sm90::math_div_f32_full;
using sm90::math_ex2_f32_approx;
using sm90::math_ex2_f32_approx_noftz;
using sm90::math_lg2_f32_approx;
using sm90::math_mul_bf16x2;
using sm90::math_rcp_f32_approx;
using sm90::math_rcp_f32_approx_noftz;
using sm90::math_tanh_f32_approx;

// Expand two packed UE8M0 block-scale bytes into packed BF16x2.
__device__ __forceinline__ uint32_t cvt_ue8m0x2_to_bf16x2(uint16_t packed_ue8m0) {
  uint32_t bf16x2;
  asm("cvt.rn.bf16x2.ue8m0x2 %0, %1;" : "=r"(bf16x2) : "h"(packed_ue8m0));
  return bf16x2;
}

// Convert two FP32 values into packed saturated FP4 E2M1x2 (lo in low nibble, hi in high nibble; PTX 8.6+).
__device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2(float lo, float hi) {
  uint16_t packed;
  asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; mov.b16 %0, {q, q}; }" : "=h"(packed) : "f"(hi), "f"(lo));
  return static_cast<uint8_t>(packed);
}

// Convert two FP32 scale magnitudes into packed UE8M0x2 (round-up saturating, PTX 8.6+).
__device__ __forceinline__ uint16_t cvt_f32x2_to_ue8m0x2(float lo, float hi) {
  uint16_t ue8m0x2;
  asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(ue8m0x2) : "f"(hi), "f"(lo));
  return ue8m0x2;
}

// Convert packed BF16x2 scale magnitudes into packed UE8M0x2 (round-up saturating, PTX 8.6+).
__device__ __forceinline__ uint16_t cvt_bf16x2_to_ue8m0x2(uint32_t bf16x2) {
  uint16_t ue8m0x2;
  asm("cvt.rp.satfinite.ue8m0x2.bf16x2 %0, %1;" : "=h"(ue8m0x2) : "r"(bf16x2));
  return ue8m0x2;
}

// Widen packed FP4 E2M1x2 into packed FP16x2 (PTX 8.6+).
__device__ __forceinline__ uint32_t cvt_e2m1x2_to_f16x2(uint8_t e2m1x2) {
  const uint16_t in = static_cast<uint16_t>(e2m1x2);
  uint32_t f16x2;
  asm("{ .reg .b8 q; mov.b16 {q, _}, %1; cvt.rn.f16x2.e2m1x2 %0, q; }" : "=r"(f16x2) : "h"(in));
  return f16x2;
}

#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)
// Convert packed BF16x2 into saturated FP8 E4M3x2 (native SM100f+, PTX 9.1 / CUDA 13.1+).
__device__ __forceinline__ uint16_t cvt_bf16x2_to_e4m3x2(uint32_t bf16x2) {
  uint16_t e4m3x2;
  asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2) : "r"(bf16x2));
  return e4m3x2;
}
#endif

#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
// Widen two packed FP8 E4M3 weights into packed BF16x2 (native SM100f+, PTX 9.2 / CUDA 13.2+).
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_bf16x2(uint16_t e4m3x2) {
  uint32_t bf16x2;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf16x2) : "h"(e4m3x2));
  return bf16x2;
}

// Widen packed FP4 E2M1x2 into packed BF16x2 (native SM100f+, PTX 9.2 / CUDA 13.2+).
__device__ __forceinline__ uint32_t cvt_e2m1x2_to_bf16x2(uint8_t e2m1x2) {
  const uint16_t in = static_cast<uint16_t>(e2m1x2);
  uint32_t bf16x2;
  asm("{ .reg .b8 q; mov.b16 {q, _}, %1; cvt.rn.bf16x2.e2m1x2 %0, q; }" : "=r"(bf16x2) : "h"(in));
  return bf16x2;
}
#endif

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

// Dual-issue packed FP32x2 subtract (a - b).
template <bool Ftz = false>
__device__ __forceinline__ float2 math_sub_f32x2(float2 a, float2 b) {
  float2 out;
  if constexpr (!Ftz) {
    asm("{\n\t"
        ".reg .b64 ra, rb, rd;\n\t"
        "mov.b64 ra, {%2, %3};\n\t"
        "mov.b64 rb, {%4, %5};\n\t"
        "sub.rn.f32x2 rd, ra, rb;\n\t"
        "mov.b64 {%0, %1}, rd;\n\t"
        "}"
        : "=f"(out.x), "=f"(out.y)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  } else {
    asm("{\n\t"
        ".reg .b64 ra, rb, rd;\n\t"
        "mov.b64 ra, {%2, %3};\n\t"
        "mov.b64 rb, {%4, %5};\n\t"
        "sub.rn.ftz.f32x2 rd, ra, rb;\n\t"
        "mov.b64 {%0, %1}, rd;\n\t"
        "}"
        : "=f"(out.x), "=f"(out.y)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  }
  return out;
}

}  // namespace scal::cuda::sm100

#endif  // SCAL_CUDA_SM100_ALU_HPP_
