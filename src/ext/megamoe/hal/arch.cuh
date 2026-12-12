// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_HAL_ARCH_CUH_
#define MSCCLPP_EXT_MEGAMOE_HAL_ARCH_CUH_

#include <cuda_runtime_api.h>

#include <cstdint>
#include <mscclpp/device.hpp>

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ < 1000 || \
                               __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1100)
#error "Native MegaMoE requires an SM100-family compilation target"
#endif

#ifndef WARP_SIZE
#if defined(__HIP_PLATFORM_AMD__)
#define WARP_SIZE 64
#else
#define WARP_SIZE 32
#endif
#endif

namespace mscclpp::megamoe::hal {

// Compile-time target architecture tags used to specialize low-level PTX primitives.
struct Sm100Tag {
  static constexpr int ArchCode = 1000;
  static constexpr int TmemColumns = 512;
};

struct Sm103Tag : Sm100Tag {
  static constexpr int ArchCode = 1030;
};

#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030) || \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1030)
using ActiveArch = Sm103Tag;
#else
using ActiveArch = Sm100Tag;
#endif

inline bool isSupportedDeviceArch(const cudaDeviceProp& properties) {
  return properties.major == 10 && (properties.minor == 0 || properties.minor == 3 || properties.minor == 7);
}

}  // namespace mscclpp::megamoe::hal

#endif  // MSCCLPP_EXT_MEGAMOE_HAL_ARCH_CUH_
