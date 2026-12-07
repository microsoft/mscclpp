// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_TEST_DOCA_STOCK_EXPERIMENTS_CUH_
#define MSCCLPP_TEST_DOCA_STOCK_EXPERIMENTS_CUH_

#include "immediate_channel.cuh"

namespace mscclpp::test {

#if defined(MSCCLPP_DOCA_STOCK_NATIVE4)
struct NativeFourByteChannel {
  ImmediateChannel channel;

  __device__ __forceinline__ bool poll() { return channel.poll(16, true); }
  __device__ __forceinline__ void wait() { channel.wait(16, true); }
  __device__ __forceinline__ void putWithSignal(size_t offset, size_t bytes) { channel.putWithSignal(offset, bytes); }
  __device__ __forceinline__ void flush() { channel.flush(); }
};
#endif

struct StockExperimentalChannel {
  ImmediateChannel channel;

  __device__ __forceinline__ bool poll() {
#if defined(MSCCLPP_DOCA_STOCK_RECEIVE64)
    return channel.poll(64);
#else
    return channel.poll();
#endif
  }

  __device__ __forceinline__ void wait() {
#if defined(MSCCLPP_DOCA_STOCK_RECEIVE64)
    channel.wait(64);
#else
    channel.wait();
#endif
  }

  __device__ __forceinline__ void putWithSignal(size_t offset, size_t bytes) {
#if defined(MSCCLPP_DOCA_STOCK_WRITE4)
    if (bytes == sizeof(uint32_t)) {
      channel.writes.write(offset, offset, sizeof(uint32_t), true, static_cast<uint32_t>(++channel.counters[1]), true);
      return;
    }
#endif
    channel.putWithSignal(offset, bytes);
  }

  __device__ __forceinline__ void flush() {
#if defined(MSCCLPP_DOCA_STOCK_SEND16)
    channel.writes.flush(false);
    auto* q = channel.writes.handle.qp;
    const uint64_t capacityLimit = (static_cast<uint64_t>(q->cq_sq.cqe_mask) + 1) / 2;
    const uint64_t batch = capacityLimit == 0 ? 1 : (capacityLimit < 16 ? capacityLimit : 16);
    if (q->cq_sq.cqe_ci % batch == 0) channel.writes.publishSend();
#else
    channel.flush();
#endif
  }
};

#if defined(MSCCLPP_DOCA_STOCK_NATIVE4)
template <bool NativeFourByte>
__device__ __forceinline__ auto makeStockChannel(PacketHandle handle, PacketHandle consistency, uint64_t* counters,
                                                 size_t scratchOffset, bool native, doca_gpu_dev_verbs_wqe* sharedWqe) {
  ImmediateChannel channel{{handle, sharedWqe}, {consistency, nullptr}, counters, scratchOffset, native};
  if constexpr (NativeFourByte) {
    return NativeFourByteChannel{channel};
  } else {
    return channel;
  }
}
#endif

}  // namespace mscclpp::test

#endif  // MSCCLPP_TEST_DOCA_STOCK_EXPERIMENTS_CUH_
