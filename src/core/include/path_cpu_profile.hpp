// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_PATH_CPU_PROFILE_HPP_
#define MSCCLPP_PATH_CPU_PROFILE_HPP_

#include <cstdint>

namespace mscclpp::detail::path_cpu {
constexpr uint32_t capacity = 32768;
constexpr uint32_t stages = 8;
enum Stage : uint32_t { Handler, Write, Signal, SendCq, ReceiveCq, Forward, Repost, FlushPublish };
struct Event {
  uint64_t begin;
  uint64_t end;
  uint32_t stage;
  uint32_t ordinal;
};
struct Data {
  Event events[capacity];
  uint64_t calls[stages];
  uint64_t totals[stages];
  uint32_t eventCount;
};
}  // namespace mscclpp::detail::path_cpu

#if defined(MSCCLPP_PATH_PROFILE)
extern "C" void mscclpp_path_cpu_reset(int active);
extern "C" void mscclpp_path_cpu_read(mscclpp::detail::path_cpu::Data* output);
#if !defined(__CUDACC__)
#include <atomic>
#include <chrono>
#include <thread>

namespace mscclpp::detail::path_cpu {
inline std::atomic<bool> active{false};
inline std::atomic<uint64_t> inflight{0};
inline std::atomic<uint64_t> calls[stages]{};
inline std::atomic<uint64_t> totals[stages]{};
inline std::atomic<uint32_t> eventCount{0};
inline Event events[capacity]{};

inline uint64_t clock() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
struct Scope {
  uint32_t stage;
  uint32_t ordinal = 0;
  uint64_t begin = 0;
  explicit Scope(uint32_t id, uint64_t suppliedBegin = 0) : stage(id) {
    if (!active.load(std::memory_order_acquire)) return;
    inflight.fetch_add(1, std::memory_order_acq_rel);
    if (!active.load(std::memory_order_acquire)) {
      inflight.fetch_sub(1, std::memory_order_release);
      return;
    }
    ordinal = calls[stage].fetch_add(1, std::memory_order_relaxed);
    begin = suppliedBegin ? suppliedBegin : clock();
  }
  ~Scope() {
    if (!begin) return;
    const auto end = clock();
    totals[stage].fetch_add(end - begin, std::memory_order_relaxed);
    if (ordinal % 31 == 0) {
      const auto index = eventCount.fetch_add(1, std::memory_order_relaxed);
      if (index < capacity) events[index] = {begin, end, stage, ordinal};
    }
    inflight.fetch_sub(1, std::memory_order_release);
  }
};
}  // namespace mscclpp::detail::path_cpu
#define MSCCLPP_PATH_CPU_SCOPE(name, stage) mscclpp::detail::path_cpu::Scope name(mscclpp::detail::path_cpu::stage)
#else
#define MSCCLPP_PATH_CPU_SCOPE(name, stage)
#endif
#else
#define MSCCLPP_PATH_CPU_SCOPE(name, stage)
#endif
#endif
