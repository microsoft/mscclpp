// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_HOST_HPP_
#define SCAL_CUDA_HOST_HPP_

#include <cuda_runtime.h>

#include <cstddef>

namespace scal::cuda {

// Opt a kernel into >48 KB dynamic shared memory.
inline cudaError_t launch_set_smem_host(const void* kernel, size_t smem_bytes) {
  return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
}

}  // namespace scal::cuda

#endif  // SCAL_CUDA_HOST_HPP_
