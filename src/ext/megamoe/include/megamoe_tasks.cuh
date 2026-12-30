// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_TASKS_CUH_
#define MSCCLPP_EXT_MEGAMOE_TASKS_CUH_

#include "megamoe_device.cuh"

namespace mscclpp::megamoe {

template <class KernelParams>
MSCCLPP_DEVICE_INLINE int numFc1Tiles(int intermediate) {
  return 2 * intermediate / KernelParams::Tiles::M;
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE int numFc2Tiles(int hidden) {
  return (hidden + KernelParams::Tiles::M - 1) / KernelParams::Tiles::M;
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE int numFc1Completions(int intermediate) {
  return KernelParams::Tiles::ClusterSize * numFc1Tiles<KernelParams>(intermediate);
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE int numTaskTokenTiles(const KernelParams& params, int numTokens) {
  if constexpr (KernelParams::LocalExpert) return (numTokens + KernelParams::Tiles::N - 1) / KernelParams::Tiles::N;
  return params.workspace.control->numTokenTiles;
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE TokenTile resolveTokenTile(const KernelParams& params, int& tileIdx, int& mTileIdx,
                                                 int nLayerTiles, int nTokens) {
  if constexpr (KernelParams::LocalExpert) {
    return TokenTile::make(0, min(int(KernelParams::Tiles::N), nTokens - tileIdx * KernelParams::Tiles::N));
  }
  TokenTile tokenTile = params.workspace.tokenTiles[tileIdx];
  if constexpr (KernelParams::Collective::ExpertMajorTasks) {
    int groupSizeLog2 = tokenTile.tileGroupSizeLog2();
    if (groupSizeLog2 > 0) {
      int inGroup = int(tokenTile.tileIdxInGroup) * nLayerTiles + mTileIdx;
      int newTileIdx = tileIdx + (inGroup & ((1 << groupSizeLog2) - 1)) - int(tokenTile.tileIdxInGroup);
      mTileIdx = inGroup >> groupSizeLog2;
      if (newTileIdx != tileIdx) {
        tileIdx = newTileIdx;
        if constexpr (!SelectTokenTilePolicy<KernelParams>::HasUniformFullTiles) {
          tokenTile = params.workspace.tokenTiles[tileIdx];
        }
      }
    }
  }
  return tokenTile;
}

struct ScheduledTaskCoord {
  bool isFc1;
  int tileIdx;
  int mTileIdx;
};

template <class Policy, class KernelParams>
concept TaskSchedulePolicy =
    requires(const KernelParams& params, int taskOrdinal, int nTokenTiles, int nFc1Tiles, int nFc2Tiles) {
      requires std::is_same_v<decltype(Policy::mapOrdinal(params, taskOrdinal, nTokenTiles, nFc1Tiles, nFc2Tiles)),
                              ScheduledTaskCoord>;
    };

// Packed N192 non-wave splits use static, tile-major tasks with fixed GEMM dimensions.
template <class KernelParams>
constexpr bool UseWarpTilePlan = KernelParams::PackedRoutes && KernelParams::SplitExpert && !KernelParams::WaveSplit &&
                                 KernelParams::Tiles::N == 192;

// Executes all FC1 tasks across every token tile before starting FC2 tasks.
struct SequentialTaskSchedulePolicy {
  template <class KernelParams>
  MSCCLPP_DEVICE_INLINE static ScheduledTaskCoord mapOrdinal(const KernelParams& params, int taskOrdinal,
                                                             int nTokenTiles, int nFc1Tiles, int nFc2Tiles) {
    const int nFc1Tasks = nTokenTiles * nFc1Tiles;
    const bool isFc1 = taskOrdinal < nFc1Tasks;
    const int layerOrdinal = isFc1 ? taskOrdinal : (taskOrdinal - nFc1Tasks);
    int tileIdx = 0;
    int mTileIdx = 0;
    if constexpr (UseWarpTilePlan<KernelParams>) {
      // Keep both constant divisors visible instead of indexing the run-time divider table.
      if (isFc1) {
        tileIdx = unsigned(taskOrdinal) / nFc1Tiles;
        mTileIdx = taskOrdinal - tileIdx * nFc1Tiles;
      } else {
        tileIdx = unsigned(taskOrdinal - nFc1Tasks) / nFc2Tiles;
        mTileIdx = layerOrdinal - tileIdx * nFc2Tiles;
      }
    } else {
      (isFc1 ? params.fc1TaskDivisor : params.fc2TaskDivisor)(tileIdx, mTileIdx, layerOrdinal);
    }
    // Match the interleaved policy's rank permutation on small split batches.
    // All roles resolve the same 16 FC2 tiles; FC1 and token order are unchanged.
    if constexpr (KernelParams::SplitExpert) {
      if (!isFc1) mTileIdx ^= params.config.rank & (nFc2Tiles - 1);
    }
    return ScheduledTaskCoord{isFc1, tileIdx, mTileIdx};
  }
};

constexpr int DefaultInterleaveTileLag = 32;

// Overlaps outbound FC2 stores of tile `s` with FC1 compute of tile `s + TileLag` after a `TileLag`-tile FC1 prologue.
template <int TileLag = DefaultInterleaveTileLag>
struct LaggedInterleavedTaskSchedulePolicy {
  static_assert(TileLag > 0);

  template <class KernelParams>
  MSCCLPP_DEVICE_INLINE static ScheduledTaskCoord mapOrdinal(const KernelParams& params, int taskOrdinal,
                                                             int nTokenTiles, int nFc1Tiles, int nFc2Tiles) {
    const int prologueTasks = TileLag * nFc1Tiles;
    const int tasksPerStep = nFc1Tiles + nFc2Tiles;
    const int nSteadySteps = nTokenTiles - TileLag;
    const int steadyEndOrdinal = prologueTasks + nSteadySteps * tasksPerStep;

    if (taskOrdinal < prologueTasks) {
      int tileIdx = 0;
      int mTileIdx = 0;
      params.fc1TaskDivisor(tileIdx, mTileIdx, taskOrdinal);
      return ScheduledTaskCoord{true, tileIdx, mTileIdx};
    }
    if (taskOrdinal < steadyEndOrdinal) {
      const int steadyOffset = taskOrdinal - prologueTasks;
      int stepIdx = 0;
      int stepRem = 0;
      params.stepTaskDivisor(stepIdx, stepRem, steadyOffset);
      if (stepRem < nFc1Tiles) {
        return ScheduledTaskCoord{true, TileLag + stepIdx, stepRem};
      }
      int mTileIdx = stepRem - nFc1Tiles;
      if ((nFc2Tiles & (nFc2Tiles - 1)) == 0) {
        mTileIdx ^= (params.config.rank & (nFc2Tiles - 1));
      }
      return ScheduledTaskCoord{false, stepIdx, mTileIdx};
    }
    const int tailOrdinal = taskOrdinal - steadyEndOrdinal;
    int tailTileOffset = 0;
    int mTileIdx = 0;
    params.fc2TaskDivisor(tailTileOffset, mTileIdx, tailOrdinal);
    if ((nFc2Tiles & (nFc2Tiles - 1)) == 0) {
      mTileIdx ^= (params.config.rank & (nFc2Tiles - 1));
    }
    return ScheduledTaskCoord{false, nSteadySteps + tailTileOffset, mTileIdx};
  }
};

template <class Policy, class KernelParams>
  requires TaskSchedulePolicy<Policy, KernelParams>
MSCCLPP_DEVICE_INLINE Task resolveScheduledTask(const KernelParams& params, int taskOrdinal, int nTokenTiles,
                                                int nFc1Tiles, int nFc2Tiles, int nTokens = 0) {
  ScheduledTaskCoord coord = Policy::mapOrdinal(params, taskOrdinal, nTokenTiles, nFc1Tiles, nFc2Tiles);
  const int nLayerTiles = coord.isFc1 ? nFc1Tiles : nFc2Tiles;
  TokenTile tokenTile = resolveTokenTile(params, coord.tileIdx, coord.mTileIdx, nLayerTiles, nTokens);
  return Task{coord.isFc1, coord.tileIdx, coord.mTileIdx, tokenTile};
}

template <class KernelParams>
constexpr bool SupportsInterleavedSchedule =
    !KernelParams::LocalExpert && KernelParams::WeightMxfp4 && (KernelParams::Collective::DispatchWarps >= 4);

// Use a 4096-row prologue except for N256, which uses a shorter eight-tile lag.
constexpr int InterleavePrologueRows = DefaultInterleaveTileLag * 128;
constexpr int InterleaveMinRowsPerExpert = 2 * 128;

template <class KernelParams>
constexpr int InterleaveTileLag =
    KernelParams::Tiles::N == 256 ? 8 : (InterleavePrologueRows + KernelParams::Tiles::N - 1) / KernelParams::Tiles::N;

template <class KernelParams>
MSCCLPP_DEVICE_INLINE bool shouldInterleaveTasks(int nTokenTiles, int nLocalExperts) {
  constexpr int TileN = KernelParams::Tiles::N;
  constexpr int TileLag = InterleaveTileLag<KernelParams>;
  return SupportsInterleavedSchedule<KernelParams> &&
         (nTokenTiles * TileN > max(InterleaveMinRowsPerExpert * nLocalExperts, 2 * TileLag * TileN));
}

template <class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void initTaskQueue(const KernelParams& params, Storage& storage, int warpIdx) {
  using Types = typename KernelParams::Collective;
  if constexpr (Types::DynamicScheduling) {
    // Routing's resident-grid barrier publishes the reset before any cluster claims work.
    if (blockIdx.x == 0 && threadIdx.x == 0) params.workspace.control->nextTask = 0;
    if (warpIdx == Types::WarpSchedule::SchedulerWarp) {
      constexpr int ClusterSize = KernelParams::Tiles::ClusterSize;
      constexpr int LocalReaders = Types::EpilogueWarps * WARP_SIZE;
      const bool waitForFollower = ClusterSize == 2 && blockIdx.x % ClusterSize == 0;
      hal::stageInitPair(storage.dispatch.taskQueue.barriers, 1, LocalReaders + waitForFollower);
    }
  } else if constexpr (KernelParams::StripedRoutes) {
    // Initialize before the common pipeline init fence and routing join.
    if (warpIdx == Types::WarpSchedule::SchedulerWarp) {
      auto& table = storage.stripeTasks;
      const int lane = threadIdx.x % WARP_SIZE;
      if (lane < StripeTaskTable::Capacity / WARP_SIZE) hal::stageInit(&table.decoded[lane], 1);
#pragma unroll
      for (int i = lane; i < StripeTaskTable::Capacity; i += WARP_SIZE) hal::stageInit(&table.ready[i], 1);
    }
  }
}

// Tile-group coordinates are only used during resolution. Keep the ordinal for tracing and termination.
struct TaskDescriptor {
  uint32_t ordinal;
  int tileIdx;
  uint32_t mTileIdx : 30;
  uint32_t isFc1 : 1;
  uint32_t weightEvictNormal : 1;
  int16_t expertIdx;
  int16_t numTokens;

  MSCCLPP_DEVICE_INLINE static TaskDescriptor make(uint32_t ordinal, const Task& task) {
    return {ordinal,
            task.tileIdx,
            uint32_t(task.mTileIdx),
            task.isFc1,
            task.tokenTile.weightEvictNormal(),
            task.tokenTile.expertIdx,
            task.tokenTile.numTokens};
  }

  MSCCLPP_DEVICE_INLINE Task task() const {
    return {bool(isFc1), tileIdx, int(mTileIdx), TokenTile::make(expertIdx, numTokens, 0, 0, weightEvictNormal)};
  }
};
static_assert(sizeof(TaskDescriptor) == sizeof(uint4));

// Each FC1 chunk and each FC2 tile consumes one device-scope publication.
template <bool Lookahead = false, class KernelParams>
MSCCLPP_DEVICE_INLINE void waitTaskData(const KernelParams& params, const Task& task, int chunk) {
  using Types = typename KernelParams::Collective;
  if (task.isFc1) {
    hal::waitAtLeast(inputChunkReadyFlag<Types>(params.workspace, params.config.hidden, task.tileIdx, chunk),
                     task.tokenTile.numTokens);
  } else {
    auto* flag = params.workspace.hiddenReadyFlags + size_t(task.tileIdx) * ReadyFlagStride;
    const int goal = numFc1Completions<KernelParams>(params.config.intermediate);
    if constexpr (Lookahead) {
      // FC2 can be many FC1 tasks away; back off on incomplete tiles.
      auto pending = [&] {
        if (atomicLoad<int, scopeDevice>(flag, memoryOrderAcquire) >= goal) return false;
        __nanosleep(256);
        return true;
      };
      POLL_MAYBE_JAILBREAK(pending(), SpinLimit);
    } else {
      hal::waitAtLeast(flag, goal);
    }
  }
}

template <class KernelParams>
struct TaskScheduler {
  MSCCLPP_DEVICE_INLINE TaskScheduler(const KernelParams& params, const typename KernelParams::SharedStorage& storage,
                                      int clusterIdx, int nTasks, int nTokenTiles, int nLocalExperts)
      : isInterleaved(shouldInterleaveTasks<KernelParams>(nTokenTiles, nLocalExperts)),
        params(params),
        storage(storage),
        numTokenTiles(nTokenTiles),
        numTasks(nTasks),
        nextId(clusterIdx) {
    if constexpr (UseWarpTilePlan<KernelParams>) {
      // Routing published these immutable descriptors before the compute roles started.
      static_assert(!KernelParams::Collective::DynamicScheduling && !KernelParams::Collective::ExpertMajorTasks);
      const int lane = threadIdx.x % WARP_SIZE;
      if (nTokenTiles <= WARP_SIZE && lane < nTokenTiles)
        laneTile = mscclpp::bit_cast<uint64_t>(params.workspace.tokenTiles[lane]);
    }
  }

  MSCCLPP_DEVICE_INLINE bool cached() const {
    if constexpr (KernelParams::StripedRoutes) {
      static_assert(numInputChunks<typename KernelParams::Collective>(decltype(KernelParams::config)::hidden) == 1);
      return numTasks <= StripeTaskTable::Capacity * (gridDim.x / KernelParams::Tiles::ClusterSize);
    }
    return false;
  }

  MSCCLPP_DEVICE_INLINE bool nextTask(int& id, Task& task, int numTokens = 0) {
    // Clusters with no initial work have no scheduler warp publishing to their queue.
    if (nextId >= numTasks) return false;
    if constexpr (KernelParams::Collective::DynamicScheduling) {
      const auto& queue = storage.dispatch.taskQueue;
      hal::stageWait(&queue.barriers.fullBarrier[state.index()], state.phase());
      const auto descriptor = mscclpp::bit_cast<TaskDescriptor>(queue.descriptors[state.index()]);
      ++state;
      if (descriptor.ordinal >= numTasks) return false;
      id = int(descriptor.ordinal);
      task = descriptor.task();
    } else {
      id = int(nextId);
      if constexpr (KernelParams::StripedRoutes) {
        if (cached()) {
          const auto& table = storage.stripeTasks;
          if (slot % WARP_SIZE == 0) hal::stageWait(&table.decoded[slot / WARP_SIZE], 0);
          task = mscclpp::bit_cast<TaskDescriptor>(table.descriptors[slot++]).task();
          nextId += gridDim.x / KernelParams::Tiles::ClusterSize;
          return true;
        }
      }
      task = hasPrefetchedTask ? prefetchedTask : taskAt(id, numTokens);
      hasPrefetchedTask = false;
      nextId += gridDim.x / KernelParams::Tiles::ClusterSize;
    }
    return true;
  }

  // The scheduler relays the device acquire through a one-shot CTA barrier.
  MSCCLPP_DEVICE_INLINE void waitActivation(const Task& task, int chunk, int laneIdx) const {
    if constexpr (KernelParams::StripedRoutes) {
      if (cached()) {
        hal::stageWait(&storage.stripeTasks.ready[slot - 1], 0);
        return;
      }
    }
    if (laneIdx == 0) waitTaskData(params, task, chunk);
    __syncwarp();
  }

  // Resolve the next static task without advancing. The scheduler warp handles dynamic lookahead.
  MSCCLPP_DEVICE_INLINE void prefetch(int numTokens = 0) {
    if constexpr (!KernelParams::Collective::DynamicScheduling) {
      if (cached() || nextId >= numTasks) return;
      prefetchedTask = taskAt(int(nextId), numTokens);
      hasPrefetchedTask = true;
    }
  }

  MSCCLPP_DEVICE_INLINE Task taskAt(int taskOrdinal, int numTokens = 0) const {
    const int fc1Tiles = numFc1Tiles<KernelParams>(params.config.intermediate);
    const int fc2Tiles = numFc2Tiles<KernelParams>(params.config.hidden);
    if constexpr (SupportsInterleavedSchedule<KernelParams>) {
      if (isInterleaved) {
        return resolveScheduledTask<LaggedInterleavedTaskSchedulePolicy<InterleaveTileLag<KernelParams>>>(
            params, taskOrdinal, numTokenTiles, fc1Tiles, fc2Tiles, numTokens);
      }
    }
    if constexpr (UseWarpTilePlan<KernelParams>) {
      // Static lookahead and consumption are warp-uniform. Broadcast the full descriptor,
      // including the borrowed expert index and weight eviction hint, without a per-task load.
      const auto coord =
          SequentialTaskSchedulePolicy::mapOrdinal(params, taskOrdinal, numTokenTiles, fc1Tiles, fc2Tiles);
      const auto tile = numTokenTiles <= WARP_SIZE
                            ? mscclpp::bit_cast<TokenTile>(__shfl_sync(0xffffffff, laneTile, coord.tileIdx))
                            : params.workspace.tokenTiles[coord.tileIdx];
      return Task{coord.isFc1, coord.tileIdx, coord.mTileIdx, tile};
    }
    return resolveScheduledTask<SequentialTaskSchedulePolicy>(params, taskOrdinal, numTokenTiles, fc1Tiles, fc2Tiles,
                                                              numTokens);
  }

  const bool isInterleaved;

 private:
  const KernelParams& params;
  const typename KernelParams::SharedStorage& storage;
  const int numTokenTiles;
  const uint32_t numTasks;
  uint32_t nextId;
  uint64_t laneTile = 0;
  int slot = 0;
  Task prefetchedTask;
  bool hasPrefetchedTask = false;
  TaskQueueStorage::PipelineState state;
};

template <int ClusterSize>
MSCCLPP_DEVICE_INLINE void publishTask(TaskQueueStorage& queue, int slot, uint4 descriptor, int laneIdx) {
  if (laneIdx < ClusterSize)
    hal::stageStoreAndSignal<ClusterSize>(&queue.descriptors[slot], descriptor, &queue.barriers.fullBarrier[slot],
                                          laneIdx);
  __syncwarp();
}

MSCCLPP_DEVICE_INLINE void forwardTaskReleases(const TaskQueueStorage& queue, uint32_t numTasks) {
  TaskQueueStorage::PipelineState state;
  while (true) {
    const int slot = state.index();
    hal::stageWait(&queue.barriers.fullBarrier[slot], state.phase());
    const auto descriptor = mscclpp::bit_cast<TaskDescriptor>(queue.descriptors[slot]);
    if (descriptor.ordinal >= numTasks) return;  // The stop descriptor has no epilogue.
    hal::stageArriveCluster(&queue.barriers.emptyBarrier[slot], state.phase(), /*forward=*/true);
    ++state;
  }
}

template <class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void runTaskScheduler(const KernelParams& params, Storage& storage,
                                            const KernelThreadLocation& loc, int nTasks) {
  constexpr int ClusterSize = KernelParams::Tiles::ClusterSize;
  if (loc.clusterIdx >= nTasks) return;
  if constexpr (KernelParams::StripedRoutes) {
    // Publish all descriptors first: no task may depend on a later FC1 completion
    // just to learn its ordinal. Both CTAs decode in their own shared memory.
    const TaskScheduler scheduler(params, storage, loc.clusterIdx, nTasks, params.workspace.control->numTokenTiles,
                                  params.executionExperts());
    if (!scheduler.cached()) return;
    auto& table = storage.stripeTasks;
    const int stride = gridDim.x / ClusterSize;
#pragma unroll 1
    for (int base = 0; loc.clusterIdx + base * stride < nTasks; base += WARP_SIZE) {
      const int slot = base + loc.laneIdx;
      const int ordinal = loc.clusterIdx + slot * stride;
      if (ordinal < nTasks) {
        const auto descriptor = TaskDescriptor::make(ordinal, scheduler.taskAt(ordinal));
        table.descriptors[slot] = mscclpp::bit_cast<uint4>(descriptor);
      }
      __syncwarp();
      if (loc.laneIdx == 0) hal::stageArriveCta(&table.decoded[base / WARP_SIZE]);
    }
    if (loc.laneIdx == 0) {
#pragma unroll 1
      for (int slot = 0; loc.clusterIdx + slot * stride < nTasks; ++slot) {
        const Task task = mscclpp::bit_cast<TaskDescriptor>(table.descriptors[slot]).task();
        waitTaskData<true>(params, task, 0);
        hal::stageArriveCta(&table.ready[slot]);
      }
    }
    return;
  }
  auto& queue = storage.dispatch.taskQueue;
  if (loc.ctaIdx != 0) {
    if (loc.laneIdx == 0) forwardTaskReleases(queue, nTasks);
    return;
  }
  const TaskScheduler scheduler(params, storage, loc.clusterIdx, nTasks, params.workspace.control->numTokenTiles,
                                params.config.numExperts / params.config.worldSize);
  auto state = hal::producerStartState<TaskQueueStorage>();
  while (true) {
    hal::stageWaitCluster<ClusterSize>(&queue.barriers.emptyBarrier[state.index()], state.phase());
    uint32_t ordinal = 0;
    if (loc.laneIdx == 0)
      ordinal = atomicFetchAdd<uint32_t, scopeDevice>(&params.workspace.control->nextTask, 1u, memoryOrderRelaxed);
    ordinal = __shfl_sync(0xffffffff, ordinal, 0);
    const Task task = ordinal < uint32_t(nTasks) ? scheduler.taskAt(int(ordinal)) : Task{};
    const auto descriptor = mscclpp::bit_cast<uint4>(TaskDescriptor::make(ordinal, task));
    publishTask<ClusterSize>(queue, state.index(), descriptor, loc.laneIdx);
    if (ordinal >= uint32_t(nTasks)) break;
    ++state;
  }
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE int numTaskKTiles(const KernelParams&, const Task& task, int hidden, int intermediate) {
  constexpr int KernelTileK = KernelParams::Tiles::K;
  return ((task.isFc1 ? hidden : intermediate) + KernelTileK - 1) / KernelTileK;
}

struct TaskCoord {
  int m;
  int n;
  int expert;
};

template <class KernelParams>
MSCCLPP_DEVICE_INLINE TaskCoord taskCoord(const KernelParams&, const Task& task, int ctaIdx) {
  constexpr int BlockStride = KernelParams::Tiles::TokenStride / KernelParams::Tiles::N;
  return TaskCoord{task.mTileIdx * KernelParams::Tiles::ClusterSize + ctaIdx, task.tileIdx * BlockStride,
                   task.tokenTile.expertIdx};
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_TASKS_CUH_
