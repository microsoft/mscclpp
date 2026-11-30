// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_HAL_PRIMITIVES_CUH_
#define MSCCLPP_EXT_MEGAMOE_HAL_PRIMITIVES_CUH_

#include <cstdint>
#include <mscclpp/bulk_device.hpp>
#include <mscclpp/gpu_utils.hpp>
#include <mscclpp/memory_channel_device.hpp>

#include "hal/arch.cuh"

namespace MSCCLPP_MEGAMOE_KERNEL_NAMESPACE::hal {

constexpr int64_t SpinLimit = 1000000000;

// Notify a consumer stream that CTA 0 has entered the kernel, not that output is ready.
MSCCLPP_DEVICE_INLINE void signalKernelEntry(uint32_t* kernelEntrySignal) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && kernelEntrySignal) {
    atomicStore<uint32_t, scopeDevice>(kernelEntrySignal, 1, memoryOrderRelease);
  }
}

template <class T, auto Scope>
__device__ void waitAtLeast(T* address, T value) {
  POLL_MAYBE_JAILBREAK((atomicLoad<T, Scope>(address, memoryOrderAcquire) < value), SpinLimit);
}

MSCCLPP_DEVICE_INLINE void signalReadyCounter(int* counter, uint32_t count = 1u) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(counter), "r"(count) : "memory");
}

MSCCLPP_DEVICE_INLINE void waitReadyCounter(int* counter, int expectedCount) {
  waitAtLeast<int, scopeDevice>(counter, expectedCount);
}

// Sense-reversing barrier for a complete resident 1D grid. Every CTA must call each round, CTA0 must participate,
// and the zero-initialized state cannot be shared by concurrent grids.
MSCCLPP_DEVICE_INLINE void syncResidentGrid(uint32_t* state, int ctas) {
  constexpr uint32_t Phase = 1u << 31;
  __syncthreads();
  if (ctas == 1) return;
  if (threadIdx.x == 0) {
    uint32_t increment = blockIdx.x == 0 ? Phase - uint32_t(ctas - 1) : 1u;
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

MSCCLPP_DEVICE_INLINE int atomicAddShared(int* counter, int value) {
  int old;
  // An explicit shared address avoids the generic-address atomic instruction.
  uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(counter));
  asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(address), "r"(value) : "memory");
  return old;
}

MSCCLPP_DEVICE_INLINE void addSharedRelease(uint32_t* counter, uint32_t value) {
  uint32_t sharedAddr = static_cast<uint32_t>(__cvta_generic_to_shared(counter));
  asm volatile("red.release.cta.shared.add.u32 [%0], %1;" ::"r"(sharedAddr), "r"(value) : "memory");
}

MSCCLPP_DEVICE_INLINE void resetSharedRelaxed(uint32_t* counter) {
  uint32_t sharedAddr = static_cast<uint32_t>(__cvta_generic_to_shared(counter));
  asm volatile("atom.relaxed.cta.shared.exch.b32 _, [%0], 0;" ::"r"(sharedAddr) : "memory");
}

MSCCLPP_DEVICE_INLINE uint32_t loadVolatileU32(const void* address) {
  uint32_t bits;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(bits) : "l"(address) : "memory");
  return bits;
}

MSCCLPP_DEVICE_INLINE void fenceAsyncProxyGlobal() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

MSCCLPP_DEVICE_INLINE uint64_t readGlobalTimerNs() {
  uint64_t timestamp;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(timestamp) : : "memory");
  return timestamp;
}

MSCCLPP_DEVICE_INLINE void triggerProgrammaticLaunchCompletion() { cudaTriggerProgrammaticLaunchCompletion(); }

MSCCLPP_DEVICE_INLINE void waitProgrammaticLaunchDependency() { cudaGridDependencySynchronize(); }

}  // namespace MSCCLPP_MEGAMOE_KERNEL_NAMESPACE::hal

#endif  // MSCCLPP_EXT_MEGAMOE_HAL_PRIMITIVES_CUH_
