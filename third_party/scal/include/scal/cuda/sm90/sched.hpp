// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef SCAL_CUDA_SM90_SCHED_HPP_
#define SCAL_CUDA_SM90_SCHED_HPP_

#include "../../debug.hpp"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900)
#error "scal/cuda/sm90 requires sm_90 or higher"
#endif

namespace scal::cuda::sm90 {

// Wait until primary-grid writes from the predecessor kernel are visible before issuing dependent global loads.
__device__ __forceinline__ void pdl_wait() {
  SCAL_PERTURB_POINT();
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

// Hint the scheduler that a dependent successor kernel may begin execution (successor must still call pdl_wait()).
__device__ __forceinline__ void pdl_launch() {
  SCAL_PERTURB_POINT();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

}  // namespace scal::cuda::sm90

#endif  // SCAL_CUDA_SM90_SCHED_HPP_
