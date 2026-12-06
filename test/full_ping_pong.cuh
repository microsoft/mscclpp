// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_TEST_FULL_PING_PONG_CUH_
#define MSCCLPP_TEST_FULL_PING_PONG_CUH_

#include <cuda_runtime.h>

namespace mscclpp::test {

template <typename Channel>
__device__ __forceinline__ void fullPingPong(Channel& channel, int* buffer, int rank, int elements, int iterations,
                                             int* result) {
  volatile int* payload = buffer;
  constexpr int replyOffset = 10000000;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    if (rank == 1 || iteration > 0) {
      if (threadIdx.x == 0) channel.wait();
      __syncthreads();
      const int expected = rank == 1 ? iteration : replyOffset + iteration - 1;
      for (int element = threadIdx.x; element < elements; element += blockDim.x) {
        const int observed = payload[element];
        if (observed != expected + element) {
          if (atomicCAS(result, 0, 1) == 0) {
            printf("Payload-before-signal failure: rank=%d iteration=%d element=%d observed=%d expected=%d\n", rank,
                   iteration, element, observed, expected + element);
          }
        }
      }
    }
    if (rank == 0 || iteration < iterations - 1) {
      const int value = rank == 0 ? iteration : replyOffset + iteration;
      for (int element = threadIdx.x; element < elements; element += blockDim.x) payload[element] = value + element;
      if (threadIdx.x < elements) __threadfence_system();
      __syncthreads();
      if (threadIdx.x == 0) channel.putWithSignal(0, elements * sizeof(int));
    }
    if (threadIdx.x == 0) channel.flush();
    __syncthreads();
  }
}

}  // namespace mscclpp::test

#endif  // MSCCLPP_TEST_FULL_PING_PONG_CUH_
