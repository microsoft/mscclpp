// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "doca_rcx_device.cuh"
#include "doca_rcx_test_kernels.hpp"

namespace mscclpp::test {
namespace {

__global__ void initialize(detail::DocaRcxDeviceHandle handle, int* result) { *result = handle.initializeReceive(); }

__global__ void invalidBounds(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView local,
                              detail::DocaRcxMemoryView remote, int* result) {
  *result = handle.put(local, 0, remote, remote.bytes + 1, 1, 0);
}

__global__ void flush(detail::DocaRcxDeviceHandle handle, int* result) { *result = handle.flush(kRcxTimeoutNs); }

__global__ void send(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView local,
                     detail::DocaRcxMemoryView remote, size_t bytes, uint32_t token, int* result) {
  auto* source = reinterpret_cast<uint8_t*>(local.address + kRcxSourceOffset);
  for (size_t index = 0; index < bytes; ++index) source[index] = rcxPayloadValue(index, token);
  int status = handle.put(local, kRcxSourceOffset, remote, kRcxDestinationOffset, bytes, token);
  if (status == 0 && handle.put(local, kRcxSourceOffset, remote, kRcxDestinationOffset, bytes, token) != -EBUSY) {
    status = -EPROTO;
  }
  if (status == 0) status = handle.flush(kRcxTimeoutNs);
  if (status == 0) {
    // Reuse the source inside the GPU kernel, immediately after local completion.
    for (size_t index = 0; index < bytes; ++index) source[index] = 0xee;
  }
  *result = status;
}

__global__ void receive(detail::DocaRcxDeviceHandle handle, uint32_t token, uint64_t timeoutNs, int* result) {
  *result = handle.receive(token, timeoutNs);
}

}  // namespace

cudaError_t initializeRcxReceive(detail::DocaRcxDeviceHandle handle, int* result) {
  initialize<<<1, 1>>>(handle, result);
  return cudaGetLastError();
}

cudaError_t flushRcx(detail::DocaRcxDeviceHandle handle, int* result) {
  flush<<<1, 1>>>(handle, result);
  return cudaGetLastError();
}

cudaError_t rejectRcxBounds(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView local,
                            detail::DocaRcxMemoryView remote, int* result) {
  invalidBounds<<<1, 1>>>(handle, local, remote, result);
  return cudaGetLastError();
}

cudaError_t sendRcxPayload(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView local,
                           detail::DocaRcxMemoryView remote, size_t bytes, uint32_t token, int* result) {
  send<<<1, 1>>>(handle, local, remote, bytes, token, result);
  return cudaGetLastError();
}

cudaError_t receiveRcxPayload(detail::DocaRcxDeviceHandle handle, uint32_t token, int* result, uint64_t timeoutNs) {
  receive<<<1, 1>>>(handle, token, timeoutNs, result);
  return cudaGetLastError();
}

}  // namespace mscclpp::test
