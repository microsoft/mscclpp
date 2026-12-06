// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_TEST_DOCA_SEQUENCE_CHANNEL_CUH_
#define MSCCLPP_TEST_DOCA_SEQUENCE_CHANNEL_CUH_

#include "packet_channel.cuh"

namespace mscclpp::test {

struct SequenceChannel {
  PacketChannel writes;
  size_t tokenOffset;
  uint64_t* counters;
  uint64_t* inbound;

  __device__ __forceinline__ bool poll() {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system> token(*inbound);
    const uint64_t expected = counters[0] + 1;
    if (token.load(cuda::memory_order_acquire) < expected) return false;
    counters[0] = expected;
    return true;
  }

  __device__ __forceinline__ void wait() {
    int spins = 0;
    while (!poll()) {
      if (++spins == 100000000) {
        printf("Sequence signal timeout: expected=%llu\n", static_cast<unsigned long long>(counters[0] + 1));
        __trap();
      }
    }
  }

  __device__ __forceinline__ void putWithSignal(size_t offset, size_t bytes) {
    if (offset != 0 || bytes > tokenOffset) {
      printf("Invalid sequence payload range\n");
      __trap();
    }
    auto* outbound = reinterpret_cast<volatile uint64_t*>(writes.handle.source + tokenOffset);
    *outbound = ++counters[1];
    __threadfence_system();
    writes.write(0, 0, bytes);
    // Back-to-back payload/token WRITEs exposed stale payloads; complete the payload before notification.
    writes.flush();
    writes.write(tokenOffset, tokenOffset + 16, sizeof(uint64_t));
  }

  __device__ __forceinline__ void flush() { writes.flush(); }
};

}  // namespace mscclpp::test

#endif  // MSCCLPP_TEST_DOCA_SEQUENCE_CHANNEL_CUH_
