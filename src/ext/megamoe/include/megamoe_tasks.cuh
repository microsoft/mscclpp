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

// Executes all FC1 tasks across every token tile before starting FC2 tasks. With an inter-rack path, the tiles of the
// network segments [netFirstTileIdx, netEndTileIdx) go through FC2 right after their FC1, before the FC1 of the
// local-rack tiles past them (routeSegmentAt), so their rack partial sums return to the sources while the rest runs
// (megamoe_net.hpp): FC1 of tiles [0, netEnd), FC2 of the network tiles, FC1 of tiles [netEnd, n), then FC2 of the
// local-rack tiles in tile order.
struct SequentialTaskSchedulePolicy {
  template <class KernelParams>
  MSCCLPP_DEVICE_INLINE static ScheduledTaskCoord mapOrdinal(const KernelParams& params, int taskOrdinal,
                                                             int nTokenTiles, int nFc1Tiles, int nFc2Tiles) {
    int tileIdx = 0;
    int mTileIdx = 0;
    if constexpr (!KernelParams::LocalExpert) {
      if (params.net.nNet) {
        const int netFirst = params.workspace.control->netFirstTileIdx;
        const int netEnd = params.workspace.control->netEndTileIdx;
        const int nLeadFc1Tasks = netEnd * nFc1Tiles;
        const int nNetFc2Tasks = (netEnd - netFirst) * nFc2Tiles;
        const int nRestFc1Tasks = (nTokenTiles - netEnd) * nFc1Tiles;
        if (taskOrdinal < nLeadFc1Tasks) {
          params.fc1TaskDivisor(tileIdx, mTileIdx, taskOrdinal);
          return ScheduledTaskCoord{true, tileIdx, mTileIdx};
        }
        taskOrdinal -= nLeadFc1Tasks;
        if (taskOrdinal < nNetFc2Tasks) {
          params.fc2TaskDivisor(tileIdx, mTileIdx, taskOrdinal);
          return ScheduledTaskCoord{false, netFirst + tileIdx, mTileIdx};
        }
        taskOrdinal -= nNetFc2Tasks;
        if (taskOrdinal < nRestFc1Tasks) {
          params.fc1TaskDivisor(tileIdx, mTileIdx, taskOrdinal);
          return ScheduledTaskCoord{true, netEnd + tileIdx, mTileIdx};
        }
        params.fc2TaskDivisor(tileIdx, mTileIdx, taskOrdinal - nRestFc1Tasks);
        return ScheduledTaskCoord{false, tileIdx < netFirst ? tileIdx : tileIdx + netEnd - netFirst, mTileIdx};
      }
    }
    const int nFc1Tasks = nTokenTiles * nFc1Tiles;
    const bool isFc1 = taskOrdinal < nFc1Tasks;
    const int layerOrdinal = isFc1 ? taskOrdinal : (taskOrdinal - nFc1Tasks);
    (isFc1 ? params.fc1TaskDivisor : params.fc2TaskDivisor)(tileIdx, mTileIdx, layerOrdinal);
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

// Interleaving thresholds expressed in token-row budgets so they scale uniformly across TileN:
// 4096 prologue rows (32 tiles at N128, 22 at N192, 16 at N256) and 256 tile-slot rows per local expert.
constexpr int InterleavePrologueRows = DefaultInterleaveTileLag * 128;
constexpr int InterleaveMinRowsPerExpert = 2 * 128;

template <class KernelParams>
constexpr int InterleaveTileLag = (KernelParams::WeightMxfp4 && KernelParams::Tiles::N == 256)
                                      ? 8
                                      : (InterleavePrologueRows + KernelParams::Tiles::N - 1) / KernelParams::Tiles::N;

template <class KernelParams>
MSCCLPP_DEVICE_INLINE bool shouldInterleaveTasks(int nTokenTiles, int nLocalExperts) {
  constexpr int TileN = KernelParams::Tiles::N;
  constexpr int TileLag = InterleaveTileLag<KernelParams>;
  return SupportsInterleavedSchedule<KernelParams> &&
         (nTokenTiles * TileN > max(InterleaveMinRowsPerExpert * nLocalExperts, 2 * TileLag * TileN));
}

struct TaskScheduler {
  int numTokenTiles;
  int numFc1Tiles;
  int numFc2Tiles;
  bool isInterleaved;

  template <class KernelParams>
  MSCCLPP_DEVICE_INLINE Task taskAt(const KernelParams& params, int taskOrdinal, int numTokens = 0) const {
    if constexpr (SupportsInterleavedSchedule<KernelParams>) {
      // Interleaving would run network sources' FC2 late, after their late FC1, so the inter-rack path keeps the
      // sequential schedule (SequentialTaskSchedulePolicy).
      if (isInterleaved && !params.net.nNet) {
        return resolveScheduledTask<LaggedInterleavedTaskSchedulePolicy<InterleaveTileLag<KernelParams>>>(
            params, taskOrdinal, numTokenTiles, numFc1Tiles, numFc2Tiles, numTokens);
      }
    }
    return resolveScheduledTask<SequentialTaskSchedulePolicy>(params, taskOrdinal, numTokenTiles, numFc1Tiles,
                                                              numFc2Tiles, numTokens);
  }
};

template <class KernelParams>
MSCCLPP_DEVICE_INLINE TaskScheduler makeTaskScheduler(int numTokenTiles, int numLocalExperts, int hidden,
                                                      int intermediate) {
  return TaskScheduler{numTokenTiles, numFc1Tiles<KernelParams>(intermediate), numFc2Tiles<KernelParams>(hidden),
                       shouldInterleaveTasks<KernelParams>(numTokenTiles, numLocalExperts)};
}

template <class KernelParams>
__device__ Task taskAt(const KernelParams& params, int taskOrdinal, int hidden, int intermediate, int numTokens = 0) {
  const int numTiles = numTaskTokenTiles(params, numTokens);
  const int numLocalExperts = params.config.numExperts / params.config.worldSize;
  return makeTaskScheduler<KernelParams>(numTiles, numLocalExperts, hidden, intermediate)
      .taskAt(params, taskOrdinal, numTokens);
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
