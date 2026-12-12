// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM90_HOST_HPP_
#define SCAL_CUDA_SM90_HOST_HPP_

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "../host.hpp"

static_assert(alignof(CUtensorMap) >= 64,
              "CUtensorMap must be at least 64-byte aligned (64 in CUDA 12, 128 in CUDA 13+)");
static_assert(sizeof(CUtensorMap) == 128, "CUtensorMap must be 128 bytes");

namespace scal::cuda::sm90 {

using cuda::launch_set_smem_host;

// Encode a Rank-D CUtensorMap via dynamic driver entry point lookup (no -lcuda link dependency).
template <int Rank>
inline cudaError_t tmap_encode_host(CUtensorMap* out, void* global_addr, CUtensorMapDataType dtype,
                                    const uint64_t (&dims)[Rank], const uint64_t (&strides)[Rank - 1],
                                    const uint32_t (&box)[Rank],
                                    CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B,
                                    CUtensorMapL2promotion l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  static_assert(Rank >= 2 && Rank <= 5, "tmap_encode_host requires Rank in [2, 5]");
  using TensorMapEncodeTiledFn = CUresult (*)(
      CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
      const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static TensorMapEncodeTiledFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
    void* ptr = nullptr;
    const cudaError_t qerr = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000u, 0ull, &status);
    if (qerr != cudaSuccess || status != cudaDriverEntryPointSuccess || !ptr) {
      return (qerr != cudaSuccess) ? qerr : cudaErrorNotSupported;
    }
    fn = reinterpret_cast<TensorMapEncodeTiledFn>(ptr);
  }
  cuuint64_t cu_dims[Rank];
  cuuint64_t cu_strides[Rank - 1];
  cuuint32_t cu_box[Rank];
  cuuint32_t elem_strides[Rank];
  for (int i = 0; i < Rank; ++i) {
    cu_dims[i] = dims[i];
    cu_box[i] = box[i];
    elem_strides[i] = 1u;
  }
  for (int i = 0; i < Rank - 1; ++i) {
    cu_strides[i] = strides[i];
  }
  const CUresult res =
      fn(out, dtype, static_cast<uint32_t>(Rank), global_addr, cu_dims, cu_strides, cu_box, elem_strides,
         CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2_promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return (res == CUDA_SUCCESS) ? cudaSuccess : cudaErrorInvalidValue;
}

}  // namespace scal::cuda::sm90

#endif  // SCAL_CUDA_SM90_HOST_HPP_
