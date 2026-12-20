// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#if defined(MSCCLPP_GPUNETIO_SDK)
#include <mscclpp/errors.hpp>
#include <mscclpp/gpu_utils.hpp>
#include <mscclpp/gpunetio_immediate_device.hpp>

namespace mscclpp {
namespace {
__global__ void initializeSdkReceiveQueue(detail::GpuNetIoImmediateDeviceHandle handle) { handle.initializeReceives(); }
}  // namespace

void initializeSdkReceives(void* qp) {
  if (qp == nullptr) {
    throw Error("SDK receive queue initialization requires a non-null QP", ErrorCode::InvalidUsage);
  }
  AvoidCudaGraphCaptureGuard cgcGuard;
  cudaStream_t stream = nullptr;
  MSCCLPP_CUDATHROW(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  struct StreamGuard {
    cudaStream_t stream;
    ~StreamGuard() {
      if (stream != nullptr) cudaStreamDestroy(stream);
    }
  } guard{stream};
  detail::GpuNetIoImmediateDeviceHandle handle{};
  handle.qp = qp;
  initializeSdkReceiveQueue<<<1, 1, 0, stream>>>(handle);
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));
}
}  // namespace mscclpp
#endif
