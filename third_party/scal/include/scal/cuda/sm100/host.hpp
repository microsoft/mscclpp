// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM100_HOST_HPP_
#define SCAL_CUDA_SM100_HOST_HPP_

#include <cuda_runtime.h>

#include <cstddef>

#include "../sm90/host.hpp"

namespace scal::cuda::sm100 {

using sm90::launch_set_smem_host;
using sm90::tmap_encode_host;

// Launch a CtaGroup x 1 x 1 cooperative cluster kernel with optional PDL programmatic stream serialization.
template <int CtaGroup = 2>
inline cudaError_t launch_cluster_host(const void* kernel, dim3 grid, dim3 block, void** args, size_t smem_bytes,
                                       cudaStream_t stream = nullptr, bool enable_pdl = false) {
  static_assert(CtaGroup == 1 || CtaGroup == 2, "launch_cluster_host requires CtaGroup in {1, 2}");
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim = {static_cast<unsigned int>(CtaGroup), 1u, 1u};
  int num_attrs = 1;
  if (enable_pdl) {
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    num_attrs = 2;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;
  cfg.attrs = attrs;
  cfg.numAttrs = num_attrs;
  return cudaLaunchKernelExC(&cfg, kernel, args);
}

}  // namespace scal::cuda::sm100

#endif  // SCAL_CUDA_SM100_HOST_HPP_
