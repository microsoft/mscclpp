// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#if defined(MSCCLPP_GPUNETIO_SDK)
#include <mscclpp/gpu_utils.hpp>
#include <mscclpp/gpunetio_immediate_device.hpp>

namespace mscclpp {
namespace {
__global__ void initializeSdkReceiveQueue(detail::GpuNetIoImmediateDeviceHandle handle) { handle.initializeReceives(); }
}  // namespace

void initializeSdkReceives(void* qp) {
  detail::GpuNetIoImmediateDeviceHandle handle{};
  handle.qp = qp;
  initializeSdkReceiveQueue<<<1, 1>>>(handle);
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
}
}  // namespace mscclpp
#endif
