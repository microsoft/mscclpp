// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <cuda_runtime.h>

#include <mscclpp/doca_rcx_primitives.hpp>
#include <mscclpp/gpu_utils.hpp>

#include "doca_rcx.hpp"
#include "logger.hpp"

namespace mscclpp::detail {
namespace {
__global__ void initialize(DocaRcxDeviceHandle handle, int* status) { *status = handle.initializeReceive(); }
}  // namespace

void initializeDocaRcxReceive(DocaRcxDeviceHandle handle) {
  auto statusOwner = allocateDocaRcxBuffer(sizeof(int));
  auto* status = static_cast<int*>(statusOwner.get());
  cudaStream_t stream = nullptr;
  MSCCLPP_CUDATHROW(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  initialize<<<1, 1, 0, stream>>>(handle, status);
  const auto launch = cudaGetLastError();
  const auto completion = cudaStreamSynchronize(stream);
  const auto cleanup = cudaStreamDestroy(stream);
  MSCCLPP_CUDATHROW(launch);
  MSCCLPP_CUDATHROW(completion);
  MSCCLPP_CUDATHROW(cleanup);
  int result = 0;
  MSCCLPP_CUDATHROW(cudaMemcpy(&result, status, sizeof(result), cudaMemcpyDeviceToHost));
  if (result) THROW(NET, Error, ErrorCode::InternalError, "SDK receive initialization returned ", result);
}
}  // namespace mscclpp::detail
