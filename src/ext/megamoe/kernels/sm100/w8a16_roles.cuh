// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W8A16_ROLES_CUH_
#define MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W8A16_ROLES_CUH_

#include "hal/pipeline.cuh"
#include "hal/quantization.cuh"
#include "hal/tcgen05.cuh"
#include "kernels/sm100/collective.cuh"
#include "megamoe_combine.cuh"
#include "megamoe_dispatch.cuh"
#include "megamoe_epilogue.cuh"
#include "megamoe_mma.cuh"
#include "megamoe_routing.cuh"
#include "megamoe_tasks.cuh"

namespace mscclpp::megamoe {

template <bool Local>
struct W8A16Pipelines {
  using Types = W8A16CollectiveTypesT<Local>;
  typename Types::LoadA loadA;
  typename Types::LoadB loadB;
  typename Types::Transform transform;
  typename Types::Accumulate accumulate;
  hal::TmemAllocator<2> allocator;
};

template <bool Local, class Storage>
MSCCLPP_DEVICE_INLINE W8A16Pipelines<Local> initW8A16PipelinesAndStorage(Storage& sharedStorage,
                                                                         const KernelThreadLocation& threadLoc) {
  using Types = W8A16CollectiveTypesT<Local>;
  using Mainloop = typename Types::Mainloop;
  using LoadA = typename Types::LoadA;
  using LoadB = typename Types::LoadB;
  using Transform = typename Types::Transform;
  using Accumulate = typename Types::Accumulate;
  using Schedule = typename Types::WarpSchedule;

  const bool transformWarp =
      threadLoc.warpIdx >= Schedule::TransformBegin && threadLoc.warpIdx < Schedule::TransformEnd;
  const bool mmaWarp = threadLoc.warpIdx == Schedule::MmaWarp;
  const auto aRole = threadLoc.warpIdx == Schedule::LoadAWarp
                         ? hal::StageRole::Producer
                         : (transformWarp ? hal::StageRole::Consumer : hal::StageRole::NonParticipant);
  LoadA aPipeline(sharedStorage.mainloopA, aRole, threadLoc.laneIdx == 0, Mainloop::TmaTransactionBytes_A,
                  Schedule::LoadAWarp);

  const auto bRole = threadLoc.warpIdx == Schedule::LoadBWarp
                         ? hal::StageRole::Producer
                         : (mmaWarp ? hal::StageRole::Consumer : hal::StageRole::NonParticipant);
  // W8A16Mainloop::load_B sets exact sub-tile transaction bytes per K-tile.
  LoadB bPipeline(sharedStorage.mainloopB, bRole);
  LoadB::init(sharedStorage.mainloopB, Schedule::LoadBWarp);

  const auto tRole =
      transformWarp ? hal::StageRole::Producer : (mmaWarp ? hal::StageRole::Consumer : hal::StageRole::NonParticipant);
  Transform tPipeline(sharedStorage.transformed, tRole, Schedule::TransformBegin);
  auto cPipeline = makeAccumulatorPipeline<Accumulate, Schedule>(sharedStorage.accumulated, threadLoc.warpIdx);
  aPipeline.initMasks(hal::blockIdInCluster());
  bPipeline.initW8BMask();
  tPipeline.initMasks();
  cPipeline.initMasks();
  hal::TmemAllocator<2> allocator{};
  if (threadLoc.warpIdx == Schedule::MmaWarp) allocator.allocate(hal::ActiveArch::TmemColumns, &sharedStorage.tmem);
  if constexpr (!Local)
    initDispatchStorage<Types::DispatchStages, Schedule>(sharedStorage, threadLoc.warpIdx, threadLoc.laneIdx);
  hal::fenceBarrierInit();
  return W8A16Pipelines<Local>{aPipeline, bPipeline, tPipeline, cPipeline, allocator};
}

template <bool Local, bool FixedTokenCount = false, class KernelParams>
MSCCLPP_DEVICE_INLINE int runW8A16RoutingStage(const KernelParams& params, int nTokens, const int32_t* ids,
                                               const float* scores) {
  if constexpr (Local) {
    __syncthreads();
    hal::clusterSync();
    return (nTokens + KernelParams::Tiles::N - 1) / KernelParams::Tiles::N;
  } else {
    traceKernel(KernelTracePhase::Routing, true);
    if (params.config.computeOnly) {
      prepareLocalRoutes(params, nTokens, ids);
    } else {
      prepareRoutes<FixedTokenCount>(params, nTokens, ids, scores);
    }
    traceKernel(KernelTracePhase::Routing, false);
    return params.workspace.control->numTokenTiles;
  }
}

// One lane reads one SW128 row. Each TMEM store covers four consecutive K16 groups.
template <bool Local = false>
MSCCLPP_DEVICE_INLINE void transformWeights(
    typename W8A16CollectiveTypesT<Local>::LoadA& load,
    typename W8A16CollectiveTypesT<Local>::LoadA::PipelineState& loadState,
    typename W8A16CollectiveTypesT<Local>::Transform& transformed,
    typename W8A16CollectiveTypesT<Local>::Transform::PipelineState& transformState,
    const typename W8A16CollectiveTypesT<Local>::Mainloop::TensorStorage& shared, uint32_t weightBase, int kTiles) {
  const int lane = threadIdx.x % 128;
#pragma unroll 1
  for (int k = 0; k < kTiles; ++k) {
    load.consumerWait(loadState);
    const int stage = loadState.index();
    uint4 raw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      raw[i] = *reinterpret_cast<const uint4*>(shared.smem_A + w8RawOffset(stage, lane, i * 16));
    uint8_t blockScales[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) blockScales[i] = shared.smem_scale[w8ScaleOffset(stage, lane, i)];
    // Order every lane's SMEM reads before the leader releases the stage for TMA overwrite.
    scal::cuda::sm100::fence_async_smem_cta();
    hal::namedBarrierSync(128, hal::TransformBarrierId);
    load.consumerRelease(loadState);
    ++loadState;

    // Each K32 block shares one E8M0 scale byte; expand once per block and reuse across all 16 BF16 pairs.
    uint32_t converted[2][32];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint32_t expandedScale = hal::expandE8M0ScalePair(blockScales[b]);
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int i = b * 2 + half;
        uint32_t* dst = converted[i / 4] + (i % 4) * 8;
        const uint32_t words[4] = {raw[i].x, raw[i].y, raw[i].z, raw[i].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dst[2 * j] = hal::decodeScaledPairWithExpandedScale(uint16_t(words[j]), expandedScale);
          dst[2 * j + 1] = hal::decodeScaledPairWithExpandedScale(uint16_t(words[j] >> 16), expandedScale);
        }
      }
    }
    transformed.producerAcquire(transformState);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      scal::cuda::sm100::tmem_store_32x32b<32>(w8WeightAddress(weightBase, transformState.index(), i * 4, lane),
                                               converted[i]);
    }
    scal::cuda::sm100::tmem_wait_store();
    transformed.producerCommit(transformState);
    ++transformState;
  }
}

template <bool Local, class KernelParams, class Storage, class LoadA, class Transform>
MSCCLPP_DEVICE_INLINE void runW8A16TransformRole(const KernelParams& params, int nTokens, Storage& sharedStorage,
                                                 LoadA& loadPipeline, Transform& transformPipeline,
                                                 uint32_t accumulators, int hidden, int intermediate, int clusterIdx,
                                                 int nTasks, int nTokenTiles, int nLocalExperts) {
  hal::regAlloc<KernelParams::Collective::TransformRegisters>();
  typename LoadA::PipelineState loadState;
  auto transformState = hal::producerStartState<Transform>();
  const uint32_t weightBase = W8A16CollectiveTypesT<Local>::Mainloop::weightTmemBase(accumulators);
  const auto scheduler = makeTaskScheduler<KernelParams>(nTokenTiles, nLocalExperts, hidden, intermediate);
  const int numClusters = gridDim.x / KernelParams::Tiles::ClusterSize;
  if (clusterIdx < nTasks) {
    Task nextTask = scheduler.taskAt(params, clusterIdx, nTokens);
    for (int i = clusterIdx; i < nTasks; i += numClusters) {
      Task task = nextTask;
      const bool hasNext = (i + numClusters) < nTasks;
      auto phase = task.isFc1 ? KernelTracePhase::TransformFc1 : KernelTracePhase::TransformFc2;
      traceKernel(phase, true, i);
      transformWeights<Local>(loadPipeline, loadState, transformPipeline, transformState, sharedStorage.tensors,
                              weightBase, numTaskKTiles(params, task, hidden, intermediate));
      if (hasNext) nextTask = scheduler.taskAt(params, i + numClusters, nTokens);
      traceKernel(phase, false, i);
    }
  }
  transformPipeline.producerTail(transformState);
}

template <bool Local, class KernelParams, class LoadTiles>
MSCCLPP_DEVICE_INLINE void loadW8A16ActivationTiles(const KernelParams& params, const Task& task, int hidden,
                                                    int intermediate, int kTiles, LoadTiles&& loadTiles) {
  using Types = typename KernelParams::Collective;
  if constexpr (Local) {
    if (!task.isFc1)
      hal::waitAtLeast(params.workspace.hiddenReadyFlags + size_t(task.tileIdx) * ReadyFlagStride,
                       numFc1Completions<KernelParams>(intermediate));
    loadTiles(0, kTiles);
    return;
  }
  if (task.isFc1) {
    constexpr int TilesPerChunk = Types::DispatchChunk / (KernelParams::Tiles::K * sizeof(__bfloat16));
    for (int first = 0; first < kTiles; first += TilesPerChunk) {
      traceKernel(KernelTracePhase::TokenReady, true, first / TilesPerChunk);
      hal::waitAtLeast(inputChunkReadyFlag<Types>(params.workspace, hidden, task.tileIdx, first / TilesPerChunk),
                       task.tokenTile.numTokens);
      traceKernel(KernelTracePhase::TokenReady, false, first / TilesPerChunk);
      loadTiles(first, min(TilesPerChunk, kTiles - first));
    }
  } else {
    traceKernel(KernelTracePhase::TokenReady, true, int(task.isFc1));
    hal::waitAtLeast(params.workspace.hiddenReadyFlags + size_t(task.tileIdx) * ReadyFlagStride,
                     numFc1Completions<KernelParams>(intermediate));
    traceKernel(KernelTracePhase::TokenReady, false, int(task.isFc1));
    loadTiles(0, kTiles);
  }
}

template <class KernelParams>
struct W8A16ComputeContext {
  using Mainloop = typename KernelParams::Collective::Mainloop;
  Mainloop fc1;
  Mainloop fc2;
  uint32_t accumulators;
  int numTokenTiles;
  int numTasks;
  int numLocalExperts;
};

template <class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE W8A16ComputeContext<KernelParams> makeW8A16ComputeContext(const KernelParams& params,
                                                                                Storage& sharedStorage, int ctaIdx,
                                                                                int numTokenTiles) {
  using Mainloop = typename KernelParams::Collective::Mainloop;
  const int hidden = params.config.hidden;
  const int intermediate = params.config.intermediate;
  const int numTasks = numTokenTiles * (numFc1Tiles<KernelParams>(intermediate) + numFc2Tiles<KernelParams>(hidden));
  const int numLocalExperts = params.config.numExperts / params.config.worldSize;
  return W8A16ComputeContext<KernelParams>{Mainloop(ctaIdx), Mainloop(ctaIdx), sharedStorage.tmem,
                                           numTokenTiles,    numTasks,         numLocalExperts};
}

template <class KernelParams, class Storage, class LoadA, class ComputeCtx>
MSCCLPP_DEVICE_INLINE void runW8A16LoadAStage(const KernelParams& params, Storage& sharedStorage, LoadA& aPipeline,
                                              ComputeCtx& computeCtx, const KernelThreadLocation& threadLoc,
                                              int nTokens) {
  if (threadLoc.laneIdx != 0) return;
  const int hidden = params.config.hidden;
  const int intermediate = params.config.intermediate;
  auto state = hal::producerStartState<LoadA>();
  using Mainloop = typename KernelParams::Collective::Mainloop;
  Mainloop::prefetch(params.fc1);
  Mainloop::prefetch(params.fc2);
  const auto scheduler =
      makeTaskScheduler<KernelParams>(computeCtx.numTokenTiles, computeCtx.numLocalExperts, hidden, intermediate);
  const int numClusters = gridDim.x / KernelParams::Tiles::ClusterSize;
  if (threadLoc.clusterIdx < computeCtx.numTasks) {
    Task nextTask = scheduler.taskAt(params, threadLoc.clusterIdx, nTokens);
    for (int i = threadLoc.clusterIdx; i < computeCtx.numTasks; i += numClusters) {
      Task task = nextTask;
      const bool hasNext = (i + numClusters) < computeCtx.numTasks;
      auto coord = taskCoord(params, task, threadLoc.ctaIdx);
      int kTiles = numTaskKTiles(params, task, hidden, intermediate);
      const bool weightEvictNormal =
          KernelParams::LocalExpert
              ? (nTokens > KernelParams::Tiles::N)
              : (W8CacheWeights || (W8AdaptiveCacheWeights && task.tokenTile.weightEvictNormal()));
      auto phase = task.isFc1 ? KernelTracePhase::LoadFc1 : KernelTracePhase::LoadFc2;
      traceKernel(phase, true, i);
      state = task.isFc1 ? computeCtx.fc1.load_A(params.fc1, aPipeline, state, sharedStorage.tensors, coord, 0, kTiles,
                                                 weightEvictNormal)
                         : computeCtx.fc2.load_A(params.fc2, aPipeline, state, sharedStorage.tensors, coord, 0, kTiles,
                                                 weightEvictNormal);
      if (hasNext) nextTask = scheduler.taskAt(params, i + numClusters, nTokens);
      traceKernel(phase, false, i);
    }
  }
  aPipeline.producerTail(state);
}

template <bool Local, class KernelParams, class Storage, class LoadB, class ComputeCtx>
MSCCLPP_DEVICE_INLINE void runW8A16LoadBStage(const KernelParams& params, Storage& sharedStorage, LoadB& bPipeline,
                                              ComputeCtx& computeCtx, const KernelThreadLocation& threadLoc,
                                              int nTokens) {
  if (threadLoc.laneIdx != 0) return;
  const int hidden = params.config.hidden;
  const int intermediate = params.config.intermediate;
  using Mainloop = typename KernelParams::Collective::Mainloop;
  auto state = hal::producerStartState<LoadB>();
  Mainloop::prefetch(params.fc1);
  Mainloop::prefetch(params.fc2);
  const auto scheduler =
      makeTaskScheduler<KernelParams>(computeCtx.numTokenTiles, computeCtx.numLocalExperts, hidden, intermediate);
  const int numClusters = gridDim.x / KernelParams::Tiles::ClusterSize;
  if (threadLoc.clusterIdx < computeCtx.numTasks) {
    Task nextTask = scheduler.taskAt(params, threadLoc.clusterIdx, nTokens);
    for (int i = threadLoc.clusterIdx; i < computeCtx.numTasks; i += numClusters) {
      Task task = nextTask;
      const bool hasNext = (i + numClusters) < computeCtx.numTasks;
      auto coord = taskCoord(params, task, threadLoc.ctaIdx);
      int kTiles = numTaskKTiles(params, task, hidden, intermediate);
      auto phase = task.isFc1 ? KernelTracePhase::LoadFc1 : KernelTracePhase::LoadFc2;
      traceKernel(phase, true, i);
      loadW8A16ActivationTiles<Local>(params, task, hidden, intermediate, kTiles, [&](int first, int count) {
        state = task.isFc1 ? computeCtx.fc1.load_B(params.fc1, bPipeline, state, sharedStorage.tensors, coord, first,
                                                   count, task.tokenTile.numTokens)
                           : computeCtx.fc2.load_B(params.fc2, bPipeline, state, sharedStorage.tensors, coord, first,
                                                   count, task.tokenTile.numTokens);
      });
      if (hasNext) nextTask = scheduler.taskAt(params, i + numClusters, nTokens);
      traceKernel(phase, false, i);
    }
  }
  bPipeline.producerTail(state);
}

template <bool Local, class KernelParams, class Storage, class LoadA, class Transform, class ComputeCtx>
MSCCLPP_DEVICE_INLINE void runW8A16TransformStage(const KernelParams& params, Storage& sharedStorage, LoadA& aPipeline,
                                                  Transform& tPipeline, ComputeCtx& computeCtx,
                                                  const KernelThreadLocation& threadLoc, int nTokens) {
  runW8A16TransformRole<Local>(params, nTokens, sharedStorage, aPipeline, tPipeline, computeCtx.accumulators,
                               params.config.hidden, params.config.intermediate, threadLoc.clusterIdx,
                               computeCtx.numTasks, computeCtx.numTokenTiles, computeCtx.numLocalExperts);
}

template <bool Local, class Schedule, class KernelParams, class Storage, class Pipelines, class ComputeCtx>
MSCCLPP_DEVICE_INLINE void runW8A16MmaStage(const KernelParams& params, Storage& sharedStorage, Pipelines& pipelines,
                                            ComputeCtx& computeCtx, const KernelThreadLocation& threadLoc,
                                            int nTokens) {
  runW8A16MmaRole<Local, Schedule>(
      params, nTokens, sharedStorage, pipelines.loadB, pipelines.transform, pipelines.accumulate,
      computeCtx.accumulators, params.config.hidden, params.config.intermediate, threadLoc.warpIdx, threadLoc.ctaIdx,
      threadLoc.clusterIdx, computeCtx.numTasks, computeCtx.numTokenTiles, computeCtx.numLocalExperts);
}

template <class Schedule, int LocalMode, class KernelParams, class Storage, class Accumulate, class ComputeCtx>
MSCCLPP_DEVICE_INLINE void runW8A16EpilogueStage(const KernelParams& params, Storage& sharedStorage,
                                                 Accumulate& cPipeline, ComputeCtx& computeCtx,
                                                 const KernelThreadLocation& threadLoc, int nTokens,
                                                 __bfloat16* output) {
  runEpilogueRole<Schedule, LocalMode>(params, sharedStorage, cPipeline, computeCtx.accumulators, params.config.hidden,
                                       params.config.intermediate, threadLoc.clusterIdx, computeCtx.numTasks, output,
                                       nTokens);
}

template <bool Local, class Schedule, class RoleFn>
MSCCLPP_DEVICE_INLINE void dispatchW8A16WarpRole(int warpIdx, RoleFn&& runRole) {
  using Types = W8A16CollectiveTypesT<Local>;
  using LaunchConfig = KernelLaunchConfig<WeightDtype::Mxfp8, Local>;
  if constexpr (!Local) {
    static_assert(4 * Types::EpilogueRegisters + 4 * Types::TransformRegisters + 4 * Types::DispatchRegisters +
                      4 * MinTransferRegisters <=
                  Types::NumWarps * LaunchConfig::EntryRegisters);
  }
  if (warpIdx >= Schedule::EpilogueBegin && warpIdx < Schedule::EpilogueEnd) {
    runRole.template operator()<WarpRole::Epilogue>();
  } else if (warpIdx >= Schedule::TransformBegin && warpIdx < Schedule::TransformEnd) {
    runRole.template operator()<WarpRole::Transform>();
  } else if constexpr (!Local) {
    if (warpIdx >= Schedule::DispatchBegin && warpIdx < Schedule::DispatchEnd) {
      hal::regDealloc<Types::DispatchRegisters>();
      runRole.template operator()<WarpRole::Dispatch>();
      return;
    }
    hal::regDealloc<MinTransferRegisters>();
    if (warpIdx == Schedule::LoadAWarp) {
      runRole.template operator()<WarpRole::LoadA>();
    } else if (warpIdx == Schedule::LoadBWarp) {
      runRole.template operator()<WarpRole::LoadB>();
    } else if (warpIdx == Schedule::MmaWarp) {
      runRole.template operator()<WarpRole::Mma>();
    }
  } else {
    hal::regDealloc<MinTransferRegisters>();
    if (warpIdx == Schedule::LoadAWarp) {
      runRole.template operator()<WarpRole::LoadA>();
    } else if (warpIdx == Schedule::LoadBWarp) {
      runRole.template operator()<WarpRole::LoadB>();
    } else if (warpIdx == Schedule::MmaWarp) {
      runRole.template operator()<WarpRole::Mma>();
    }
  }
}

template <int Hidden, bool Local, class KernelParams, class Storage, class Allocator>
MSCCLPP_DEVICE_INLINE void finishW8A16KernelStage(const KernelParams& params, Storage& sharedStorage,
                                                  Allocator& allocator, int warpIdx, int nTokens, __bfloat16* output) {
  (void)output;
  using Schedule = typename W8A16CollectiveTypesT<Local>::WarpSchedule;
  using LaunchConfig = KernelLaunchConfig<WeightDtype::Mxfp8, Local>;
  constexpr int RestoreRegisters = LaunchConfig::EntryRegisters;
  __syncthreads();
  if ((warpIdx >= Schedule::EpilogueBegin && warpIdx < Schedule::EpilogueEnd) ||
      (warpIdx >= Schedule::TransformBegin && warpIdx < Schedule::TransformEnd)) {
    hal::regDealloc<RestoreRegisters>();
  } else {
    hal::regAlloc<RestoreRegisters>();
  }
  hal::clusterSync();
  if (warpIdx == Schedule::MmaWarp) {
    allocator.release_allocation_lock();
    allocator.free(sharedStorage.tmem, LaunchConfig::TmemColumns);
  }
  if constexpr (!Local) {
    if (!params.config.computeOnly) completeStandaloneCombineEpoch(params, nTokens);
  }
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W8A16_ROLES_CUH_
