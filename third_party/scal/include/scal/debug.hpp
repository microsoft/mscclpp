// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_DEBUG_HPP_
#define SCAL_DEBUG_HPP_

#include <cstdint>

// Zero-cost-in-release device precondition macros shared across SCAL targets.
// Compile with -DSCAL_DEBUG=1 to enable immediate device-side trap checks.
#if defined(SCAL_DEBUG) && (SCAL_DEBUG != 0) && (defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__))

namespace scal {
__host__ __device__ __forceinline__ constexpr bool is_constant_evaluated() noexcept {
  return __builtin_is_constant_evaluated();
}

namespace detail {
#if defined(__CUDA_ARCH__)
__device__ __forceinline__ uint32_t lane_id() {
  uint32_t id;
  asm("mov.u32 %0, %%laneid;" : "=r"(id));
  return id;
}

__device__ __forceinline__ uint32_t linear_warp_in_wg() {
  const uint32_t tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  return (tid >> 5u) & 3u;
}
#if (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ uint32_t cluster_size() {
  uint32_t n;
  asm("mov.u32 %0, %%cluster_nctarank;" : "=r"(n));
  return n;
}

__device__ __forceinline__ uint32_t cluster_self_rank() {
  uint32_t r;
  asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ uint32_t smem_cta_rank(uint32_t smem_addr) {
  uint32_t r;
  asm("getctarank.shared::cluster.u32 %0, %1;" : "=r"(r) : "r"(smem_addr));
  return r;
}

__device__ __forceinline__ bool mcast_mask_valid(uint16_t cta_mask) {
  const uint32_t n = cluster_size();
  const uint32_t bits = (n < 16u) ? n : 16u;
  const uint32_t legal = (1u << bits) - 1u;
  return cta_mask != 0u && (static_cast<uint32_t>(cta_mask) & ~legal) == 0u;
}

__device__ __forceinline__ bool tma_cta_owners_valid(uint32_t smem_dst, uint32_t mbar_addr) {
  const uint32_t self = cluster_self_rank();
  return smem_cta_rank(smem_dst) == self && smem_cta_rank(mbar_addr) == self;
}

__device__ __forceinline__ bool tma_cluster_owners_valid(uint32_t smem_dst, uint32_t mbar_addr, bool group2) {
  const uint32_t d = smem_cta_rank(smem_dst);
  const uint32_t m = smem_cta_rank(mbar_addr);
  return group2 ? (m == d || m == (d ^ 1u)) : (m == d);
}
#endif
#endif
}  // namespace detail
}  // namespace scal

#if defined(__CUDA_ARCH__)
#define SCAL_TRAP() __trap()
// Note: SM70+ Independent Thread Scheduling reconverges logically converged .sync.aligned lanes in hardware (no
// __activemask() trap).
#define SCAL_EXPECT_SINGLE_LANE() SCAL_EXPECT(__popc(__activemask()) == 1)
#define SCAL_EXPECT_WARP_UNIFORM(val)                                              \
  do {                                                                             \
    if (!::scal::is_constant_evaluated()) {                                        \
      const unsigned _scal_u_mask = __activemask();                                \
      const int _scal_u_leader = __ffs(_scal_u_mask) - 1;                          \
      const auto _scal_u_val = (val);                                              \
      if (__shfl_sync(_scal_u_mask, _scal_u_val, _scal_u_leader) != _scal_u_val) { \
        SCAL_TRAP();                                                               \
      }                                                                            \
    }                                                                              \
  } while (0)
#else
#define SCAL_TRAP() __builtin_trap()
#define SCAL_EXPECT_SINGLE_LANE() SCAL_EXPECT(__popcll(__ballot(1)) == 1)
#define SCAL_EXPECT_WARP_UNIFORM(val) ((void)(val))
#endif

#define SCAL_EXPECT(cond)                              \
  do {                                                 \
    if (!::scal::is_constant_evaluated() && !(cond)) { \
      SCAL_TRAP();                                     \
    }                                                  \
  } while (0)
#define SCAL_EXPECT_ALIGNED(addr, align) SCAL_EXPECT(((addr) & ((align) - 1u)) == 0u)
#define SCAL_EXPECT_PTR_ALIGNED(ptr, align)                                                               \
  do {                                                                                                    \
    const auto* _scal_ptr = (ptr);                                                                        \
    SCAL_EXPECT(_scal_ptr != nullptr && (reinterpret_cast<uintptr_t>(_scal_ptr) & ((align) - 1u)) == 0u); \
  } while (0)

#else

#define SCAL_TRAP() ((void)0)
#define SCAL_EXPECT(cond) ((void)0)
#define SCAL_EXPECT_ALIGNED(addr, align) ((void)0)
#define SCAL_EXPECT_PTR_ALIGNED(ptr, align) ((void)0)
#define SCAL_EXPECT_SINGLE_LANE() ((void)0)
#define SCAL_EXPECT_WARP_UNIFORM(val) ((void)0)

#endif

// Optional timing-jitter macro for stress-testing async/sync protocols (-DSCAL_PERTURB=<seed>).
// Uses a warp-uniform delay per active mask and composes cleanly with -DSCAL_DEBUG=1.
// Compiles to a no-op in release builds (0 user nanosleep instructions emitted).
#if defined(SCAL_PERTURB) && (SCAL_PERTURB != 0) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
#define SCAL_PERTURB_POINT()                                                                                 \
  do {                                                                                                       \
    const unsigned _scal_mask = __activemask();                                                              \
    const int _scal_leader = __ffs(_scal_mask) - 1;                                                          \
    const unsigned _scal_clk = __shfl_sync(_scal_mask, static_cast<unsigned>(clock()), _scal_leader);        \
    const unsigned _scal_mix = _scal_clk ^ (blockIdx.x * 2654435761u) ^ ((threadIdx.x >> 5) * 2246822519u) ^ \
                               (static_cast<unsigned>(SCAL_PERTURB) * 374761393u);                           \
    __nanosleep((_scal_mix & 31u) * 32u);                                                                    \
  } while (0)
#else
#define SCAL_PERTURB_POINT() ((void)0)
#endif

#endif  // SCAL_DEBUG_HPP_
