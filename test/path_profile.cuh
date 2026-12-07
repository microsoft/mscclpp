// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_TEST_PATH_PROFILE_CUH_
#define MSCCLPP_TEST_PATH_PROFILE_CUH_

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace mscclpp::test {

constexpr uint32_t pathProfileCapacity = 1024;
// Coprime with the 16-receive publication batch, so samples do not miss all publications.
constexpr uint32_t pathProfilePeriod = 31;
enum class PathStage : uint32_t {
  Put,
  Flush,
  Wait,
  Clock,
  Reserve,
  Prepare,
  MirrorReady,
  Submit,
  SourceWait,
  SendCq,
  SendPublish,
  ReceiveValidate,
  ReceivePublish,
  ReceiveSignal,
  HostFlushPush,
  HostFlushWait
};

struct PathEvent {
  uint64_t begin;
  uint64_t end;
  uint32_t stage;
  uint32_t ordinal;
};

struct PathProfileData {
  PathEvent events[pathProfileCapacity];
  uint64_t regionBegin;
  uint64_t regionEnd;
  uint64_t totals[3];
  uint64_t first[3];
  uint32_t counts[3];
  uint32_t eventCount;
};

inline int pathProfileLevel() {
  const char* setting = std::getenv("MSCCLPP_PATH_PROFILE_LEVEL");
  const std::string value = setting ? setting : "1";
  if (value != "0" && value != "1" && value != "2") {
    throw std::invalid_argument("MSCCLPP_PATH_PROFILE_LEVEL must be 0, 1 or 2");
  }
  return value[0] - '0';
}

inline void reportPathProfile(const PathProfileData& data, int rank, int level) {
  if (level == 0) return;
  const uint32_t puts = rank == 0 ? 1000 : 999;
  const uint32_t waits = rank == 0 ? 999 : 1000;
  if (data.counts[0] != puts || data.counts[1] != 1000 || data.counts[2] != waits ||
      data.regionEnd <= data.regionBegin || data.eventCount > pathProfileCapacity) {
    throw std::runtime_error("Path profile operation/bounds accounting mismatch");
  }
  std::ostringstream summary;
  summary << "PATH_GPU_SUMMARY rank=" << rank << " level=" << level << " begin_ns=" << data.regionBegin
          << " end_ns=" << data.regionEnd << " events=" << data.eventCount << " sample_period=" << pathProfilePeriod;
  for (int stage = 0; stage < 3; ++stage) {
    summary << " count" << stage << "=" << data.counts[stage] << " total" << stage << "_ns=" << data.totals[stage]
            << " first" << stage << "_ns=" << data.first[stage];
  }
  std::cout << summary.str() << std::endl;
  for (uint32_t index = 0; index < data.eventCount; ++index) {
    const auto& event = data.events[index];
    if (event.begin < data.regionBegin || event.end < event.begin || event.end > data.regionEnd) {
      throw std::runtime_error("Path profile event outside owner region");
    }
    std::ostringstream line;
    line << "PATH_GPU_EVENT rank=" << rank << " event=" << index << " stage=" << event.stage
         << " ordinal=" << event.ordinal << " begin_ns=" << event.begin << " end_ns=" << event.end;
    std::cout << line.str() << std::endl;
  }
}

#if defined(__CUDACC__)
struct PathTrace {
  PathProfileData* data;
  int level;
  uint64_t regionBegin = 0;
  uint64_t totals[3]{};
  uint64_t first[3]{};
  uint32_t counts[3]{};
  uint32_t eventCount = 0;
  uint32_t ordinal = 0;
  bool detail = false;

  __device__ __forceinline__ static uint64_t clock() {
    uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value)::"memory");
    return value;
  }

  __device__ __forceinline__ void record(PathStage stage, uint32_t index, uint64_t begin, uint64_t end) {
    if (eventCount == pathProfileCapacity) {
      printf("Path profile event capacity exceeded\n");
      __trap();
    }
    data->events[eventCount++] = {begin, end, static_cast<uint32_t>(stage), index};
  }

  __device__ __forceinline__ void beginRegion() {
    if (level == 0) return;
    regionBegin = clock();
    for (uint32_t index = 0; index < 16; ++index) {
      const auto begin = clock();
      const auto end = clock();
      record(PathStage::Clock, index, begin, end);
    }
  }

  __device__ __forceinline__ void finishRegion() {
    if (level == 0) return;
    data->regionEnd = clock();
    data->regionBegin = regionBegin;
    data->eventCount = eventCount;
    for (uint32_t index = 0; index < 3; ++index) {
      data->totals[index] = totals[index];
      data->first[index] = first[index];
      data->counts[index] = counts[index];
    }
  }

  __device__ __forceinline__ uint64_t begin(PathStage stage) {
    if (level == 0) return 0;
    ordinal = counts[static_cast<uint32_t>(stage)]++;
    detail = level == 2 && ordinal % pathProfilePeriod == 0;
    return clock();
  }

  __device__ __forceinline__ void end(PathStage stage, uint64_t begin) {
    if (level == 0) return;
    const auto finished = clock();
    const auto index = static_cast<uint32_t>(stage);
    totals[index] += finished - begin;
    if (ordinal == 0) first[index] = finished - begin;
    if (ordinal % pathProfilePeriod == 0) record(stage, ordinal, begin, finished);
    detail = false;
  }

  __device__ __forceinline__ uint64_t beginDetail() { return detail ? clock() : 0; }
  __device__ __forceinline__ void endDetail(PathStage stage, uint64_t begin) {
    if (begin) record(stage, ordinal, begin, clock());
  }
};

template <typename Channel>
struct PathProfileChannel {
  Channel channel;
  PathTrace trace;

  __device__ __forceinline__ void putWithSignal(size_t offset, size_t bytes) {
    const auto begin = trace.begin(PathStage::Put);
    channel.putWithSignal(offset, bytes);
    trace.end(PathStage::Put, begin);
  }
  __device__ __forceinline__ void flush() {
    const auto begin = trace.begin(PathStage::Flush);
    channel.flush();
    trace.end(PathStage::Flush, begin);
  }
  __device__ __forceinline__ void wait() {
    const auto begin = trace.begin(PathStage::Wait);
    channel.wait();
    trace.end(PathStage::Wait, begin);
  }
  __device__ __forceinline__ bool poll() { return channel.poll(); }
};
#endif
}  // namespace mscclpp::test

#if defined(MSCCLPP_PATH_PROFILE)
#define MSCCLPP_PATH_START(name) const auto name = profile ? profile->beginDetail() : 0
#define MSCCLPP_PATH_STOP(name, stage) \
  if (profile) profile->endDetail(mscclpp::test::PathStage::stage, name)
#else
#define MSCCLPP_PATH_START(name)
#define MSCCLPP_PATH_STOP(name, stage)
#endif
#endif
