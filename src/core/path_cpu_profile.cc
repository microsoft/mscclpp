// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "path_cpu_profile.hpp"

#if defined(MSCCLPP_PATH_PROFILE)
#include "api.h"

extern "C" MSCCLPP_API_CPP void mscclpp_path_cpu_reset(int enable) {
  using namespace mscclpp::detail::path_cpu;
  active.store(false, std::memory_order_release);
  while (inflight.load(std::memory_order_acquire)) std::this_thread::yield();
  for (uint32_t index = 0; index < stages; ++index) {
    calls[index].store(0, std::memory_order_relaxed);
    totals[index].store(0, std::memory_order_relaxed);
  }
  eventCount.store(0, std::memory_order_relaxed);
  active.store(enable != 0, std::memory_order_release);
}

extern "C" MSCCLPP_API_CPP void mscclpp_path_cpu_read(mscclpp::detail::path_cpu::Data* output) {
  using namespace mscclpp::detail::path_cpu;
  active.store(false, std::memory_order_release);
  while (inflight.load(std::memory_order_acquire)) std::this_thread::yield();
  output->eventCount = eventCount.load(std::memory_order_relaxed);
  for (uint32_t index = 0; index < stages; ++index) {
    output->calls[index] = calls[index].load(std::memory_order_relaxed);
    output->totals[index] = totals[index].load(std::memory_order_relaxed);
  }
  for (uint32_t index = 0; index < output->eventCount && index < capacity; ++index)
    output->events[index] = events[index];
}
#endif
