// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_COMMON_DEVICE_HELPERS_CUH_
#define MSCCLPP_EP_COMMON_DEVICE_HELPERS_CUH_

#include <mscclpp/atomic_device.hpp>
#include <mscclpp/memory_channel_device.hpp>
#include <mscclpp/port_channel_device.hpp>
#include <type_traits>

#include "exception.hpp"

#ifndef WARP_SIZE
#if defined(__HIP_PLATFORM_AMD__)
#define WARP_SIZE 64
#else
#define WARP_SIZE 32
#endif
#endif

namespace mscclpp {
namespace ep {

MSCCLPP_DEVICE_INLINE void syncNamedBarrier(int barrierId, int numThreads) {
  asm volatile("bar.sync %0, %1;" ::"r"(barrierId), "r"(numThreads) : "memory");
}

MSCCLPP_DEVICE_INLINE void pdlTriggerLaunchCompletion() {
#if defined(MSCCLPP_DEVICE_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

MSCCLPP_DEVICE_INLINE void pdlGridDependencySynchronize() {
#if defined(MSCCLPP_DEVICE_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
}

MSCCLPP_DEVICE_INLINE uint64_t readGlobalTimerNs() {
#if defined(MSCCLPP_DEVICE_CUDA)
  uint64_t t = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
#else
  return 0;
#endif
}

MSCCLPP_DEVICE_INLINE void atomicAddReleaseDevice(int* ptr, int value) {
#if defined(MSCCLPP_DEVICE_CUDA)
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(ptr), "r"(value) : "memory");
#else
  (void)mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(ptr, value, mscclpp::memoryOrderRelease);
#endif
}

// Non-blocking poll and spin-wait for per-round zero-reset counters/signals (*ptr >= minValue).
template <auto Scope, auto Order = mscclpp::memoryOrderAcquire, typename T>
MSCCLPP_DEVICE_INLINE bool pollAtLeast(const T* ptr, int minValue) {
  static_assert(std::is_integral_v<T>);
  return mscclpp::atomicLoad<T, Scope>(const_cast<T*>(ptr), Order) >= static_cast<T>(minValue);
}

template <auto Scope, auto Order = mscclpp::memoryOrderAcquire, typename T>
MSCCLPP_DEVICE_INLINE void waitAtLeast(const T* ptr, int minValue) {
  while (!pollAtLeast<Scope, Order>(ptr, minValue)) {
  }
}

template <auto Scope, auto Order = mscclpp::memoryOrderAcquire, typename T>
MSCCLPP_DEVICE_INLINE T waitAtLeastValue(const T* ptr, int minValue) {
  while (true) {
    const T v = mscclpp::atomicLoad<T, Scope>(const_cast<T*>(ptr), Order);
    if (v >= static_cast<T>(minValue)) return v;
  }
}

// Non-blocking poll and spin-wait for persistent cross-round epoch flags (*ptr == expected).
template <auto Scope, auto Order = mscclpp::memoryOrderAcquire, typename T>
MSCCLPP_DEVICE_INLINE bool pollEqual(const T* ptr, uint32_t expected) {
  static_assert(std::is_integral_v<T>);
  return mscclpp::atomicLoad<T, Scope>(const_cast<T*>(ptr), Order) == static_cast<T>(expected);
}

template <auto Scope, auto Order = mscclpp::memoryOrderAcquire, typename T>
MSCCLPP_DEVICE_INLINE void waitEqual(const T* ptr, uint32_t expected) {
  while (!pollEqual<Scope, Order>(ptr, expected)) {
  }
}

template <typename dtype_a_t, typename dtype_b_t>
MSCCLPP_DEVICE_INLINE dtype_b_t pack2(const dtype_a_t& x, const dtype_a_t& y) {
  EP_STATIC_ASSERT(sizeof(dtype_a_t) * 2 == sizeof(dtype_b_t), "Invalid dtypes");
  dtype_b_t packed;
  auto unpacked_ptr = reinterpret_cast<dtype_a_t*>(&packed);
  unpacked_ptr[0] = x, unpacked_ptr[1] = y;
  return packed;
}

template <typename dtype_a_t, typename dtype_b_t>
MSCCLPP_DEVICE_INLINE void unpack2(const dtype_b_t& packed, dtype_a_t& x, dtype_a_t& y) {
  EP_STATIC_ASSERT(sizeof(dtype_a_t) * 2 == sizeof(dtype_b_t), "Invalid dtypes");
  auto unpacked_ptr = reinterpret_cast<const dtype_a_t*>(&packed);
  x = unpacked_ptr[0], y = unpacked_ptr[1];
}

template <typename T>
MSCCLPP_DEVICE_INLINE T warpBroadcast(T value, int sourceLane) {
  EP_STATIC_ASSERT(sizeof(T) % sizeof(int) == 0, "");
  const auto* sourceValues = reinterpret_cast<const int*>(&value);
  T result;
  auto* resultValues = reinterpret_cast<int*>(&result);
#pragma unroll
  for (int i = 0; i < sizeof(T) / sizeof(int); ++i) {
    resultValues[i] = __shfl_sync(0xffffffff, sourceValues[i], sourceLane);
  }
  return result;
}

// All warp lanes participate; bit i is set exactly when lane i's predicate is true.
MSCCLPP_DEVICE_INLINE unsigned warpLaneMask(bool predicate) { return __ballot_sync(0xffffffffu, predicate); }

MSCCLPP_DEVICE_INLINE int warpInclusiveSum(int value, int laneId) {
#pragma unroll
  for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
    const int previous = __shfl_up_sync(0xffffffff, value, offset);
    if (laneId >= offset) value += previous;
  }
  return value;
}

MSCCLPP_DEVICE_INLINE bool isFirstLaneForRank(int rank, int laneId) {
  const unsigned matchMask = __match_any_sync(0xffffffff, rank);
  return (__ffs(matchMask) - 1) == laneId;
}

MSCCLPP_DEVICE_INLINE int getLaneId() {
  int laneId;
  asm("mov.s32 %0, %laneid;" : "=r"(laneId));
  return laneId;
}

MSCCLPP_DEVICE_INLINE bool isActiveThroughputRow(int row, const int* recvCounts, int maxTokensPerRank, bool rankMajor) {
  return !rankMajor || row % maxTokensPerRank < recvCounts[row / maxTokensPerRank];
}

// All block threads participate; one thread publishes to and waits for each peer.
MSCCLPP_DEVICE_INLINE void blockPeerBarrier(BaseMemoryChannelDeviceHandle* channels, int rank, int numRanks) {
  constexpr int64_t MaxSpinCount = 100'000'000;
  const int peer = static_cast<int>(threadIdx.x);
  EP_DEVICE_ASSERT(numRanks > 0 && numRanks <= static_cast<int>(blockDim.x));

  if (peer < numRanks && peer != rank) {
    channels[peer].signal();
    channels[peer].wait(MaxSpinCount);
  }
  __syncthreads();
}

#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS)
// Deferred PortChannel helpers built on public put / putWithAccumulate.
template <uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock,
          typename WaitFn>
MSCCLPP_DEVICE_INLINE void putAfter(PortChannelDeviceHandle<PortChannelBackend::Device>& channel, uint64_t dstOffset,
                                    uint64_t srcOffset, uint64_t size, int slotIdx, WaitFn&& waitReady) {
  constexpr auto kExclusive = PortChannelDeviceHandle<PortChannelBackend::Device>::Concurrency::Exclusive;
  waitReady();
  channel.put<kExclusive, MaxExclusiveThreadsPerBlock>(dstOffset, srcOffset, size, slotIdx);
}

template <uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock,
          typename WaitFn>
MSCCLPP_DEVICE_INLINE void putWithAccumulateAfter(PortChannelDeviceHandle<PortChannelBackend::Device>& channel,
                                                  uint64_t dstOffset, uint64_t srcOffset, uint64_t size,
                                                  uint64_t accOffset, int64_t value, int slotIdx, WaitFn&& waitReady) {
  constexpr auto kExclusive = PortChannelDeviceHandle<PortChannelBackend::Device>::Concurrency::Exclusive;
  waitReady();
  channel.putWithAccumulate<kExclusive, MaxExclusiveThreadsPerBlock>(dstOffset, srcOffset, size, accOffset, value,
                                                                     slotIdx);
}
#endif

}  // namespace ep
}  // namespace mscclpp

#endif  // MSCCLPP_EP_COMMON_DEVICE_HELPERS_CUH_
