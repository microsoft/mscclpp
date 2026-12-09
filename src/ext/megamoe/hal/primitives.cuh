// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_HAL_PRIMITIVES_CUH_
#define MSCCLPP_EXT_MEGAMOE_HAL_PRIMITIVES_CUH_

#include <cassert>
#include <cstdint>
#include <scal/cuda/sm100/sched.hpp>
#include <scal/cuda/sm100/sync.hpp>
#include <mscclpp/bulk_device.hpp>
#include <mscclpp/gpu_utils.hpp>
#include <mscclpp/memory_channel_device.hpp>
#include <type_traits>

#include "hal/arch.cuh"

namespace mscclpp::megamoe::hal {

// Positive-divisor / nonnegative-dividend fast integer division for task scheduling and combine indexing.
struct TaskDivmod {
  int32_t divisor = 1;
  uint32_t multiplier = 0;
  uint32_t shiftRight = 0;

  constexpr TaskDivmod() = default;
  explicit constexpr TaskDivmod(int divisor_) : divisor(divisor_) {
    assert(divisor > 0);
    if (divisor == 1) return;
    unsigned p = 31;
    for (uint32_t v = uint32_t(divisor - 1); v != 0; v >>= 1) ++p;
    multiplier = uint32_t(((1ull << p) + uint32_t(divisor) - 1) / uint32_t(divisor));
    shiftRight = p - 32;
  }

#if defined(__CUDACC__)
  __host__ __device__ __forceinline__
#endif
      int
      div(int dividend) const {
#if defined(__CUDA_ARCH__)
    return divisor != 1 ? int(__umulhi(uint32_t(dividend), multiplier) >> shiftRight) : dividend;
#else
    return divisor != 1 ? int(((uint64_t(uint32_t(dividend)) * multiplier) >> 32) >> shiftRight) : dividend;
#endif
  }

#if defined(__CUDACC__)
  __host__ __device__ __forceinline__
#endif
      void
      operator()(int& quotient, int& remainder, int dividend) const {
    quotient = div(dividend);
    remainder = dividend - quotient * divisor;
  }
};
static_assert(sizeof(TaskDivmod) == 12 && alignof(TaskDivmod) == 4);

constexpr int64_t SpinLimit = 1000000000;

template <class T, auto Scope = scopeDevice>
MSCCLPP_DEVICE_INLINE void storeRelease(T* address, std::type_identity_t<T> value) {
  atomicStore<T, Scope>(address, value, memoryOrderRelease);
}

template <class T, auto Scope = scopeDevice>
MSCCLPP_DEVICE_INLINE void waitAtLeast(T* address, std::type_identity_t<T> value) {
  POLL_MAYBE_JAILBREAK((atomicLoad<T, Scope>(address, memoryOrderAcquire) < value), SpinLimit);
}

// Sense-reversing barrier for a complete resident 1D grid. Every CTA must call each round, `leaderCta` must
// participate, and the zero-initialized state cannot be shared by concurrent grids.
MSCCLPP_DEVICE_INLINE void syncResidentGrid(uint32_t* state, int ctas, int leaderCta = 0) {
  constexpr uint32_t Phase = 1u << 31;
  __syncthreads();
  if (ctas == 1) return;
  if (threadIdx.x == 0) {
    uint32_t increment = int(blockIdx.x) == leaderCta ? Phase - uint32_t(ctas - 1) : 1u;
    uint32_t phase = atomicFetchAdd<uint32_t, scopeDevice>(state, increment, memoryOrderRelease) & Phase;
    POLL_MAYBE_JAILBREAK((atomicLoad<uint32_t, scopeDevice>(state, memoryOrderAcquire) & Phase) == phase, SpinLimit);
  }
  __syncthreads();
}

MSCCLPP_DEVICE_INLINE void signalAndWaitPeer(uint64_t* localSignal, uint64_t* remoteSignal, uint64_t* expectedSignal) {
  BaseMemoryChannelDeviceHandle channel{
      MemoryDevice2DeviceSemaphoreDeviceHandle{localSignal, remoteSignal, expectedSignal}};
  channel.signal();
  channel.wait(SpinLimit);
}

MSCCLPP_DEVICE_INLINE void atomicAddGlobalRelease(int* address, uint32_t value = 1u) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(address), "r"(value) : "memory");
}

MSCCLPP_DEVICE_INLINE int atomicAddShared(int* address, int value) {
  int old;
  // An explicit shared address avoids the generic-address atomic instruction.
  uint32_t sharedAddr = static_cast<uint32_t>(__cvta_generic_to_shared(address));
  asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sharedAddr), "r"(value) : "memory");
  return old;
}

MSCCLPP_DEVICE_INLINE void atomicAddSharedRelease(uint32_t* address, uint32_t value) {
  uint32_t sharedAddr = static_cast<uint32_t>(__cvta_generic_to_shared(address));
  asm volatile("red.release.cta.shared.add.u32 [%0], %1;" ::"r"(sharedAddr), "r"(value) : "memory");
}

MSCCLPP_DEVICE_INLINE void atomicResetSharedRelaxed(uint32_t* address) {
  uint32_t sharedAddr = static_cast<uint32_t>(__cvta_generic_to_shared(address));
  asm volatile("atom.relaxed.cta.shared.exch.b32 _, [%0], 0;" ::"r"(sharedAddr) : "memory");
}

MSCCLPP_DEVICE_INLINE uint32_t loadVolatileU32(const void* address) {
  uint32_t bits;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(bits) : "l"(address) : "memory");
  return bits;
}

MSCCLPP_DEVICE_INLINE void fenceAsyncProxyGlobal() { scal::cuda::sm100::fence_async_global(); }

MSCCLPP_DEVICE_INLINE uint64_t readGlobalTimerNs() {
  uint64_t timestamp;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(timestamp) : : "memory");
  return timestamp;
}

MSCCLPP_DEVICE_INLINE void triggerProgrammaticLaunchCompletion() { scal::cuda::sm100::pdl_launch(); }

MSCCLPP_DEVICE_INLINE void waitProgrammaticLaunchDependency() { scal::cuda::sm100::pdl_wait(); }

}  // namespace mscclpp::megamoe::hal

#endif  // MSCCLPP_EXT_MEGAMOE_HAL_PRIMITIVES_CUH_
