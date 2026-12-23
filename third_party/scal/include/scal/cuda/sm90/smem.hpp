// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM90_SMEM_HPP_
#define SCAL_CUDA_SM90_SMEM_HPP_

#include "../smem.hpp"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900)
#error "scal/cuda/sm90 requires sm_90 or higher"
#endif

namespace scal::cuda::sm90 {

using cuda::smem_atom_add_u32_cta;
using cuda::smem_atom_exch_u32_cta;
using cuda::smem_red_add_u32_cta;

}  // namespace scal::cuda::sm90

#endif  // SCAL_CUDA_SM90_SMEM_HPP_
