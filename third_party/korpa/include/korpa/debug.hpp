// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef KORPA_DEBUG_HPP_
#define KORPA_DEBUG_HPP_

// Zero-cost-in-release device precondition macros shared across Korpa targets.
// Compile with -DKORPA_DEBUG=1 to enable immediate device-side trap checks.
#if defined(KORPA_DEBUG) && (KORPA_DEBUG != 0) && (defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__))

namespace korpa {
__host__ __device__ __forceinline__ constexpr bool is_constant_evaluated() noexcept {
  return __builtin_is_constant_evaluated();
}
}  // namespace korpa

#if defined(__CUDA_ARCH__)
#define KORPA_TRAP() __trap()
#define KORPA_EXPECT_WARP_CONVERGENT() KORPA_EXPECT(__activemask() == 0xffffffffu)
#define KORPA_EXPECT_SINGLE_LANE() KORPA_EXPECT(__popc(__activemask()) == 1)
#else
#define KORPA_TRAP() __builtin_trap()
#define KORPA_EXPECT_WARP_CONVERGENT() KORPA_EXPECT(__ballot(1) == (warpSize == 64 ? ~0ULL : 0xffffffffULL))
#define KORPA_EXPECT_SINGLE_LANE() KORPA_EXPECT(__popcll(__ballot(1)) == 1)
#endif

#define KORPA_EXPECT(cond)                              \
  do {                                                  \
    if (!::korpa::is_constant_evaluated() && !(cond)) { \
      KORPA_TRAP();                                     \
    }                                                   \
  } while (0)
#define KORPA_EXPECT_ALIGNED(addr, align) KORPA_EXPECT(((addr) & ((align) - 1u)) == 0u)

#else

#define KORPA_TRAP() ((void)0)
#define KORPA_EXPECT(cond) ((void)0)
#define KORPA_EXPECT_ALIGNED(addr, align) ((void)0)
#define KORPA_EXPECT_WARP_CONVERGENT() ((void)0)
#define KORPA_EXPECT_SINGLE_LANE() ((void)0)

#endif

#endif  // KORPA_DEBUG_HPP_
