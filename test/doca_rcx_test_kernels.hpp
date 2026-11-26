// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_DOCA_RCX_TEST_KERNELS_HPP_
#define MSCCLPP_DOCA_RCX_TEST_KERNELS_HPP_

#include <cuda_runtime_api.h>

#include "doca_rcx.hpp"

namespace mscclpp::test {

constexpr size_t kRcxSourceOffset = 13;
constexpr size_t kRcxDestinationOffset = 17;
constexpr uint64_t kRcxTimeoutNs = 5'000'000'000;
constexpr size_t kRcxSlotBytes = 128;
constexpr size_t kRcxWindowPayloadBytes = 64;
constexpr size_t kRcxAckOffset = 64 * kRcxSlotBytes;
constexpr size_t kRcxWindowRegionBytes = kRcxAckOffset + 64;
constexpr uint32_t kRcxAccumulationRounds = 64;
constexpr uint64_t kRcxAccumulationDelta0 = 0xffffffff;
constexpr uint64_t kRcxAccumulationDelta1 = (uint64_t{1} << 40) + 3;

struct DocaRcxSignalTestResult {
  int owner = 0;
  int observer = 0;
};

#ifdef __CUDACC__
__host__ __device__
#endif
    inline uint8_t
    rcxPayloadValue(size_t index, uint32_t token) {
  return static_cast<uint8_t>((index * 17) ^ token ^ (token >> 8));
}

#ifdef __CUDACC__
__host__ __device__
#endif
    inline uint8_t
    rcxSignalPayloadValue(size_t index, uint64_t token) {
  return static_cast<uint8_t>((index * 17) ^ token ^ (token >> 8) ^ (token >> 32) ^ (token >> 40));
}

cudaError_t initializeRcxReceive(detail::DocaRcxDeviceHandle handle, int* result);
cudaError_t flushRcx(detail::DocaRcxDeviceHandle handle, int* result);
cudaError_t rejectRcxBounds(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView local,
                            detail::DocaRcxMemoryView remote, int* result);
cudaError_t sendRcxPayload(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView local,
                           detail::DocaRcxMemoryView remote, size_t bytes, uint32_t token, int* result);
cudaError_t receiveRcxPayload(detail::DocaRcxDeviceHandle handle, uint32_t token, int* result,
                              uint64_t timeoutNs = kRcxTimeoutNs);
cudaError_t runRcxWindow(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView localSource,
                         detail::DocaRcxMemoryView localDestination, detail::DocaRcxMemoryView remoteSource,
                         detail::DocaRcxMemoryView remoteDestination, uint32_t total, bool sender, int* result);

cudaError_t runRcxSignal(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView localSource,
                         detail::DocaRcxMemoryView localDestination, detail::DocaRcxMemoryView remoteDestination,
                         detail::DocaRcxSignalState* state, uint64_t wireValue, uint64_t expected, bool sender,
                         bool mismatch, DocaRcxSignalTestResult* result, bool accumulation = false);
cudaError_t waitRcxSignal(detail::DocaRcxSignalState* state, uint64_t expected, uint64_t timeoutNs, int* result);
cudaError_t runRcxConcurrentAccumulation(detail::DocaRcxDeviceHandle* handles, detail::DocaRcxMemoryView localSource,
                                         detail::DocaRcxMemoryView localDestination,
                                         detail::DocaRcxMemoryView remoteDestination, detail::DocaRcxSignalState* state,
                                         bool sender, int* results);

}  // namespace mscclpp::test

#endif  // MSCCLPP_DOCA_RCX_TEST_KERNELS_HPP_
