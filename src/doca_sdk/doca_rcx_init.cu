// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <cuda_runtime.h>

#include <mscclpp/doca_rcx_primitives.hpp>
#include <stdexcept>
#include <string>

#include "doca_rcx.hpp"

namespace mscclpp::detail {
namespace {
__global__ void initialize(DocaRcxDeviceHandle handle, int* status) { *status = handle.initializeReceive(); }
}  // namespace

void initializeDocaRcxReceive(DocaRcxDeviceHandle handle) {
  auto statusOwner = allocateDocaRcxBuffer(sizeof(int));
  auto* status = static_cast<int*>(statusOwner.get());
  cudaStream_t stream = nullptr;
  auto check = [](cudaError_t error) {
    if (error != cudaSuccess)
      throw std::runtime_error(std::string("SDK receive initialization: ") + cudaGetErrorString(error));
  };
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  initialize<<<1, 1, 0, stream>>>(handle, status);
  const auto launch = cudaGetLastError();
  const auto completion = cudaStreamSynchronize(stream);
  const auto cleanup = cudaStreamDestroy(stream);
  check(launch);
  check(completion);
  check(cleanup);
  int result = 0;
  check(cudaMemcpy(&result, status, sizeof(result), cudaMemcpyDeviceToHost));
  if (result) throw std::runtime_error("SDK receive initialization returned " + std::to_string(result));
}
}  // namespace mscclpp::detail
