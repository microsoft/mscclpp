// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_TEST_DOCA_STOCK_PROFILE_CUH_
#define MSCCLPP_TEST_DOCA_STOCK_PROFILE_CUH_

#include "immediate_channel.cuh"

namespace mscclpp::test {

constexpr uint32_t stockProfileCapacity = 128;
constexpr uint32_t stockProfilePeriod = 32;
enum class StockProfileOperation : uint32_t { Put, Flush, Wait, Clock };

struct StockProfileEvent {
  uint64_t begin;
  uint64_t end;
  uint32_t operation;
  uint32_t ordinal;
};

struct StockProfileData {
  StockProfileEvent events[stockProfileCapacity];
  uint64_t kernelBegin;
  uint64_t kernelEnd;
  uint32_t eventCount;
  uint32_t operations[3];
};

struct StockProfileTrace {
  StockProfileData* data;
  bool active;
};

struct StockProfileChannel {
  ImmediateChannel channel;
  StockProfileTrace trace;
  uint32_t operations[3]{};
  uint32_t eventCount = 0;
  uint64_t kernelBegin = 0;

  __device__ __forceinline__ static uint64_t clock() {
    uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value)::"memory");
    return value;
  }

  __device__ __forceinline__ void record(StockProfileOperation operation, uint32_t ordinal, uint64_t begin,
                                         uint64_t end) {
    if (eventCount == stockProfileCapacity) {
      printf("Stock profile event capacity exceeded\n");
      __trap();
    }
    trace.data->events[eventCount++] = {begin, end, static_cast<uint32_t>(operation), ordinal};
  }

  __device__ __forceinline__ void beginKernel() {
    if (!trace.active) return;
    kernelBegin = clock();
    for (uint32_t index = 0; index < 16; ++index) {
      const auto begin = clock();
      const auto end = clock();
      record(StockProfileOperation::Clock, index, begin, end);
    }
  }

  __device__ __forceinline__ void finishKernel() {
    if (!trace.active) return;
    const auto end = clock();
    trace.data->kernelBegin = kernelBegin;
    trace.data->kernelEnd = end;
    trace.data->eventCount = eventCount;
    for (uint32_t index = 0; index < 3; ++index) trace.data->operations[index] = operations[index];
  }

  __device__ __forceinline__ uint64_t begin(StockProfileOperation operation, uint32_t& ordinal) {
    if (!trace.active) return 0;
    ordinal = operations[static_cast<uint32_t>(operation)]++;
    return ordinal % stockProfilePeriod == 0 ? clock() : 0;
  }

  __device__ __forceinline__ void end(StockProfileOperation operation, uint32_t ordinal, uint64_t begin) {
    if (!trace.active || ordinal % stockProfilePeriod != 0) return;
    const auto finished = clock();
    record(operation, ordinal, begin, finished);
  }

  __device__ __forceinline__ void putWithSignal(size_t offset, size_t bytes) {
    uint32_t ordinal = 0;
    const auto started = begin(StockProfileOperation::Put, ordinal);
    channel.putWithSignal(offset, bytes);
    end(StockProfileOperation::Put, ordinal, started);
  }

  __device__ __forceinline__ void flush() {
    uint32_t ordinal = 0;
    const auto started = begin(StockProfileOperation::Flush, ordinal);
    channel.flush();
    end(StockProfileOperation::Flush, ordinal, started);
  }

  __device__ __forceinline__ void wait() {
    uint32_t ordinal = 0;
    const auto started = begin(StockProfileOperation::Wait, ordinal);
    channel.wait();
    end(StockProfileOperation::Wait, ordinal, started);
  }

  __device__ __forceinline__ bool poll() { return channel.poll(); }
};

}  // namespace mscclpp::test

#endif  // MSCCLPP_TEST_DOCA_STOCK_PROFILE_CUH_
