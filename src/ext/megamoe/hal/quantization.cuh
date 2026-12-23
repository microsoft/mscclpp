// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_HAL_QUANTIZATION_CUH_
#define MSCCLPP_EXT_MEGAMOE_HAL_QUANTIZATION_CUH_

#include <cuda_fp16.h>

#include <cstdint>
#include <mscclpp/gpu_data_types.hpp>
#include <mscclpp/gpu_utils.hpp>
#include <scal/cuda/sm100/alu.hpp>
#include <type_traits>

#include "hal/arch.cuh"

namespace mscclpp::megamoe::hal {

template <bool FastMath = false>
MSCCLPP_DEVICE_INLINE uint8_t quantizeE8M0Scale(float maximum) {
  if constexpr (FastMath) {
    uint32_t code;
    asm("{\n"
        "  .reg .f32 scale;\n"
        "  mul.ftz.f32 scale, %1, 0f3b124925;\n"
        "  lg2.approx.ftz.f32 scale, scale;\n"
        "  cvt.rpi.f32.f32 scale, scale;\n"
        "  max.ftz.f32 scale, scale, 0fc2fe0000;\n"
        "  min.ftz.f32 scale, scale, 0f42fe0000;\n"
        "  add.f32 scale, scale, 0f42fe0000;\n"
        "  cvt.rzi.u32.f32 %0, scale;\n"
        "}\n"
        : "=r"(code)
        : "f"(maximum));
    return uint8_t(code);
  }
  if (maximum == 0.0f) return 127;
  uint32_t bits = mscclpp::bit_cast<uint32_t>(maximum);
  uint32_t exponent = (bits >> 23) & 0xff;
  if (exponent == 0xff) return 254;
  // 448 = 1.75 * 2^8; compare the significand directly instead of dividing.
  int scale = int(exponent) - 8 + int((bits & 0x7fffff) > 0x600000);
  return uint8_t(max(1, min(scale, 254)));
}

template <bool FastMath = false>
MSCCLPP_DEVICE_INLINE float inverseE8M0Scale(uint8_t scale) {
  if constexpr (FastMath) {
    return __uint_as_float(uint32_t(254 - scale) << 23);
  }
  // The reciprocal of 2^127 is a representable FP32 subnormal, not zero.
  return __uint_as_float(scale == 254 ? 0x00400000u : uint32_t(254 - scale) << 23);
}

MSCCLPP_DEVICE_INLINE float2 mulF32x2Ftz(float2 a, float2 b) {
  float2 out;
  asm("{ .reg .b64 ra, rb, rd; mov.b64 ra, {%2, %3}; mov.b64 rb, {%4, %5}; "
      "mul.rn.ftz.f32x2 rd, ra, rb; mov.b64 {%0, %1}, rd; }"
      : "=f"(out.x), "=f"(out.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return out;
}

template <bool FastMath = false, class Values>
MSCCLPP_DEVICE_INLINE auto quantizeE4M3(const Values& values, float inverse) {
  constexpr int N = Values::Size;
  static_assert(std::is_same_v<typename Values::ElementType, float> && N % 4 == 0);
  mscclpp::VectorType<__fp8_e4m3, N> quantized;
#pragma unroll
  for (int i = 0; i < N; i += 4) {
    // Assemble whole words; byte-wise vector assembly costs extra permutes per pair.
    float2 low;
    float2 high;
    if constexpr (FastMath) {
      low = mulF32x2Ftz(make_float2(values[i], values[i + 1]), make_float2(inverse, inverse));
      high = mulF32x2Ftz(make_float2(values[i + 2], values[i + 3]), make_float2(inverse, inverse));
    } else {
      low = __fmul2_rn(make_float2(values[i], values[i + 1]), make_float2(inverse, inverse));
      high = __fmul2_rn(make_float2(values[i + 2], values[i + 3]), make_float2(inverse, inverse));
    }
    quantized.words[i / 4] = uint32_t(scal::cuda::sm100::cvt_f32x2_to_e4m3x2(low.x, low.y)) |
                             (uint32_t(scal::cuda::sm100::cvt_f32x2_to_e4m3x2(high.x, high.y)) << 16);
  }
  return quantized;
}

MSCCLPP_DEVICE_INLINE mscclpp::f32x8 dequantizeE4M3x8(uint2 raw) {
  mscclpp::f32x8 out;
  *reinterpret_cast<float2*>(&out.data[0]) =
      mscclpp::to<mscclpp::f32x2>(mscclpp::bit_cast<mscclpp::f8_e4m3x2>(uint16_t(raw.x & 0xffffu)));
  *reinterpret_cast<float2*>(&out.data[2]) =
      mscclpp::to<mscclpp::f32x2>(mscclpp::bit_cast<mscclpp::f8_e4m3x2>(uint16_t(raw.x >> 16)));
  *reinterpret_cast<float2*>(&out.data[4]) =
      mscclpp::to<mscclpp::f32x2>(mscclpp::bit_cast<mscclpp::f8_e4m3x2>(uint16_t(raw.y & 0xffffu)));
  *reinterpret_cast<float2*>(&out.data[6]) =
      mscclpp::to<mscclpp::f32x2>(mscclpp::bit_cast<mscclpp::f8_e4m3x2>(uint16_t(raw.y >> 16)));
  return out;
}

// At E8M0 scale code 1 (2^-126), E2M1 magnitude 0.5 produces +-2^-127 (an FP32 subnormal)
// that fast-math MXFP8 weight conversion flushes to signed zero.
MSCCLPP_DEVICE_INLINE uint8_t ftzMxfp4(uint8_t packed, uint8_t scale) {
  if (scale != 1) return packed;
  uint8_t clearMask = uint8_t((packed & 0x07u) == 0x01u) | (uint8_t((packed & 0x70u) == 0x10u) << 4);
  return packed & ~clearMask;
}

template <class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE uint32_t expandE8M0ScalePair(uint8_t scale) {
  const uint16_t packedScale = uint16_t(scale) | (uint16_t(scale) << 8);
  return scal::cuda::sm100::cvt_ue8m0x2_to_bf16x2(packedScale);
}

template <class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE uint32_t decodeScaledPairWithExpandedScale(uint16_t weights, uint32_t expandedScale) {
  // Preserve MegaMoE's original 13.3 cutover and exact widening sequence on earlier toolkits.
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 3)
  const uint32_t pair = scal::cuda::sm100::cvt_e4m3x2_to_bf16x2(weights);
#else
  const uint32_t packed = scal::cuda::sm100::cvt_e4m3x2_to_f16x2(weights);
  const float lo = scal::cuda::sm100::cvt_f16_to_f32(uint16_t(packed));
  const float hi = scal::cuda::sm100::cvt_f16_to_f32(uint16_t(packed >> 16));
  const uint32_t pair = scal::cuda::sm100::cvt_f32x2_to_bf16x2(lo, hi);
#endif
  return scal::cuda::sm100::math_mul_bf16x2(pair, expandedScale);
}

}  // namespace mscclpp::megamoe::hal

#endif  // MSCCLPP_EXT_MEGAMOE_HAL_QUANTIZATION_CUH_
