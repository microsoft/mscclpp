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

#ifdef __CUDACC__
__host__ __device__
#endif
    inline uint8_t
    rcxPayloadValue(size_t index, uint32_t token) {
  return static_cast<uint8_t>((index * 17) ^ token ^ (token >> 8));
}

cudaError_t initializeRcxReceive(detail::DocaRcxDeviceHandle handle, int* result);
cudaError_t flushRcx(detail::DocaRcxDeviceHandle handle, int* result);
cudaError_t rejectRcxBounds(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView local,
                            detail::DocaRcxMemoryView remote, int* result);
cudaError_t sendRcxPayload(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView local,
                           detail::DocaRcxMemoryView remote, size_t bytes, uint32_t token, int* result);
cudaError_t receiveRcxPayload(detail::DocaRcxDeviceHandle handle, uint32_t token, int* result,
                              uint64_t timeoutNs = kRcxTimeoutNs);

}  // namespace mscclpp::test

#endif  // MSCCLPP_DOCA_RCX_TEST_KERNELS_HPP_
