// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_TEST_PACKET_PING_PONG_CUH_
#define MSCCLPP_TEST_PACKET_PING_PONG_CUH_

#include <mscclpp/concurrency_device.hpp>
#include <mscclpp/copy_device.hpp>

namespace mscclpp::test {

template <bool CheckCorrectness, bool BoundedWait = false, typename Channel>
MSCCLPP_DEVICE_INLINE void packetPingPong(Channel channel, DeviceSyncer& syncer, int* buff, LLPacket* putPackets,
                                          LLPacket* getPackets, int rank, int nElem, int nTries, int* result) {
  if (rank > 1) return;
  volatile int* buffPtr = buff;
  const int putOffset = rank == 0 ? 0 : 10000000;
  const int getOffset = rank == 0 ? 10000000 : 0;
  const int threadId = threadIdx.x + blockIdx.x * blockDim.x;
  const int numThreads = blockDim.x * gridDim.x;
  const int nPackets = nElem / 2;
  int sends = 0;
  for (int i = 0; i < nTries; ++i) {
    const uint32_t flag = static_cast<uint32_t>(i) + 1;
    if ((rank ^ (i & 1)) == 0) {
      if constexpr (CheckCorrectness) {
        for (int j = threadId; j < nPackets; j += numThreads) {
          buffPtr[2 * j] = putOffset + i + 2 * j;
          buffPtr[2 * j + 1] = putOffset + i + 2 * j + 1;
        }
      }
      copyToPackets(putPackets, buff, nElem * sizeof(int), threadId, numThreads, flag);
      syncer.sync(gridDim.x);
      if (threadId == 0) channel.put(0, nPackets * sizeof(LLPacket));
      if (++sends == 64) {
        if (threadId == 0) channel.flush();
        sends = 0;
      }
    } else {
      if constexpr (BoundedWait) {
        auto* output = reinterpret_cast<uint2*>(buff);
        for (int j = threadId; j < nPackets; j += numThreads) {
          uint2 value;
          int spins = 0;
          while (getPackets[j].readOnce(flag, value)) {
            if (++spins == 100000000) {
              printf("Packet flag timeout: rank=%d iteration=%d packet=%d flag=%u\n", rank, i, j, flag);
#if defined(MSCCLPP_DEVICE_CUDA)
              __trap();
#else
              __builtin_trap();
#endif
            }
          }
          output[j] = value;
        }
      } else {
        copyFromPackets(buff, getPackets, nElem * sizeof(int), threadId, numThreads, flag);
      }
      if constexpr (CheckCorrectness) {
        for (int j = threadId; j < nPackets; j += numThreads) {
          if (buffPtr[2 * j] != getOffset + i + 2 * j || buffPtr[2 * j + 1] != getOffset + i + 2 * j + 1) {
            *result = 1;
            break;
          }
        }
      }
      syncer.sync(gridDim.x);
    }
  }
}

}  // namespace mscclpp::test

#endif  // MSCCLPP_TEST_PACKET_PING_PONG_CUH_
