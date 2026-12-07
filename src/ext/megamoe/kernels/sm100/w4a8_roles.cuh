// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W4A8_ROLES_CUH_
#define MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W4A8_ROLES_CUH_

#include "hal/pipeline.cuh"
#include "hal/tcgen05.cuh"
#include "kernels/sm100/collective.cuh"
#include "megamoe_combine.cuh"
#include "megamoe_dispatch.cuh"
#include "megamoe_epilogue.cuh"
#include "megamoe_mma.cuh"
#include "megamoe_routing.cuh"
#include "megamoe_tasks.cuh"
#include "megamoe_trace.cuh"

namespace mscclpp::megamoe {

template <class Types, class Storage>
MSCCLPP_DEVICE_INLINE auto makeW4A8LoadPipeline(Storage& storage, int warpIdx) {
  using Load = typename Types::Load;
  using Schedule = typename Types::WarpSchedule;
  constexpr bool SharedProducers = Types::LoadWarps == 2;
  const bool producer = warpIdx == Schedule::LoadWarp || (SharedProducers && warpIdx == Schedule::ActivationLoadWarp);
  const auto role = producer
                        ? hal::StageRole::Producer
                        : (warpIdx == Schedule::MmaWarp ? hal::StageRole::Consumer : hal::StageRole::NonParticipant);
  Load pipeline(storage, role);
  if constexpr (SharedProducers) {
    // Both loaders arrive before the shared stage can become ready.
    Load::initSharedW4(storage, Schedule::LoadWarp, warpIdx);
  } else {
    Load::init(storage, Schedule::LoadWarp);
  }
  return pipeline;
}

template <class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void runW4A8LoadRole(const KernelParams& params, Storage& sharedStorage,
                                           typename KernelParams::Collective::Load& loadPipeline,
                                           typename KernelParams::Collective::Mainloop& fc1,
                                           typename KernelParams::Collective::Mainloop& fc2, int hidden,
                                           int intermediate, int warpIdx, int laneIdx, int ctaIdx, int clusterIdx,
                                           int nTasks, int nTokenTiles, int nLocalExperts) {
  using Types = typename KernelParams::Collective;
  using Load = typename KernelParams::Collective::Load;
  using Schedule = typename Types::WarpSchedule;
  auto state = hal::producerStartState<Load>();
  fc1.prefetch();
  fc2.prefetch();
  auto& shared = sharedStorage.tensors;
  const auto scheduler = makeTaskScheduler<KernelParams>(nTokenTiles, nLocalExperts, hidden, intermediate);
  const int numClusters = gridDim.x / KernelParams::Tiles::ClusterSize;
  if (clusterIdx < nTasks) {
    Task nextTask = scheduler.taskAt(params, clusterIdx);
    for (int i = clusterIdx; i < nTasks; i += numClusters) {
      Task task = nextTask;
      const bool hasNext = (i + numClusters) < nTasks;
      const bool weightEvictNormal =
          (Types::LoadWarps == 1 || warpIdx == Schedule::LoadWarp) && task.tokenTile.weightEvictNormal();
      if (!task.isFc1 && (Types::LoadWarps == 1 || warpIdx == Schedule::ActivationLoadWarp)) {
        traceKernel(KernelTracePhase::TokenReady, true, int(task.isFc1));
        if (laneIdx == 0)
          hal::waitAtLeast(params.workspace.hiddenReadyFlags + size_t(task.tileIdx) * ReadyFlagStride,
                           numFc1Completions<KernelParams>(intermediate));
        __syncwarp();
        traceKernel(KernelTracePhase::TokenReady, false, int(task.isFc1));
      }
      auto coord = taskCoord(params, task, ctaIdx);
      int kTiles = numTaskKTiles(params, task, hidden, intermediate);
      auto phase = task.isFc1 ? KernelTracePhase::LoadFc1 : KernelTracePhase::LoadFc2;
      traceKernel(phase, true, i);
      auto loadTiles = [&](int first, int count) {
        constexpr ActivationDtype ActDtype = KernelParams::Activation;
        auto run = [&](auto& loop) {
          if constexpr (Types::LoadWarps == 2) {
            if (warpIdx == Schedule::LoadWarp)
              return loop.template load<1, ActDtype>(loadPipeline, state, shared, coord, first, count,
                                                     task.tokenTile.numTokens, weightEvictNormal);
            return loop.template load<2, ActDtype>(loadPipeline, state, shared, coord, first, count,
                                                   task.tokenTile.numTokens, weightEvictNormal);
          } else {
            return loop.template load<0, ActDtype>(loadPipeline, state, shared, coord, first, count,
                                                   task.tokenTile.numTokens, weightEvictNormal);
          }
        };
        state = task.isFc1 ? run(fc1) : run(fc2);
      };
      if (task.isFc1 && (Types::LoadWarps == 1 || warpIdx == Schedule::ActivationLoadWarp)) {
        constexpr int TilesPerChunk = Types::DispatchChunk / KernelParams::Tiles::K;
        for (int first = 0; first < kTiles; first += TilesPerChunk) {
          traceKernel(KernelTracePhase::TokenReady, true, first / TilesPerChunk);
          if (laneIdx == 0)
            hal::waitAtLeast(inputChunkReadyFlag<Types>(params.workspace, hidden, task.tileIdx, first / TilesPerChunk),
                             task.tokenTile.numTokens);
          __syncwarp();
          traceKernel(KernelTracePhase::TokenReady, false, first / TilesPerChunk);
          int count = min(TilesPerChunk, kTiles - first);
          if constexpr (Types::DispatchChunk >= 4096) {
            if (first == 0 && hasNext && count > 1) {
              loadTiles(0, 1);
              nextTask = scheduler.taskAt(params, i + numClusters);
              loadTiles(1, count - 1);
            } else {
              loadTiles(first, count);
              if (first == 0 && hasNext) nextTask = scheduler.taskAt(params, i + numClusters);
            }
          } else {
            loadTiles(first, count);
            if (first == 0 && hasNext) nextTask = scheduler.taskAt(params, i + numClusters);
          }
        }
      } else {
        if constexpr (Types::DispatchChunk >= 4096) {
          if (hasNext && kTiles > 1) {
            loadTiles(0, 1);
            nextTask = scheduler.taskAt(params, i + numClusters);
            loadTiles(1, kTiles - 1);
          } else {
            loadTiles(0, kTiles);
            if (hasNext) nextTask = scheduler.taskAt(params, i + numClusters);
          }
        } else {
          loadTiles(0, kTiles);
          if (hasNext) nextTask = scheduler.taskAt(params, i + numClusters);
        }
      }
      traceKernel(phase, false, i);
    }
  }
  fc1.loadTail(loadPipeline, state);
}

template <class Types>
struct W4A8Pipelines {
  using Allocator = hal::TmemAllocator<Types::Tiles::ClusterSize>;
  typename Types::Load load;
  typename Types::Accumulate accumulate;
  Allocator allocator;
};

template <class Types, class Storage>
MSCCLPP_DEVICE_INLINE W4A8Pipelines<Types> initW4A8PipelinesAndStorage(Storage& sharedStorage,
                                                                       const KernelThreadLocation& threadLoc) {
  using Schedule = typename Types::WarpSchedule;
  using Accumulate = typename Types::Accumulate;
  auto loadPipeline = makeW4A8LoadPipeline<Types>(sharedStorage.mainloop, threadLoc.warpIdx);
  auto accumulatePipeline = makeAccumulatorPipeline<Accumulate, Schedule>(sharedStorage.accumulated, threadLoc.warpIdx);
  typename W4A8Pipelines<Types>::Allocator allocator{};
  if (threadLoc.warpIdx < Schedule::DispatchBegin) {
    loadPipeline.initW4Mask(hal::blockIdInCluster());
    accumulatePipeline.initMasks();
    if (threadLoc.warpIdx == Schedule::MmaWarp)
      allocator.allocate(KernelLaunchConfig<WeightDtype::Mxfp4>::TmemColumns, &sharedStorage.tmem);
  } else {
    initDispatchStorage<Types::DispatchStages, Schedule>(sharedStorage, threadLoc.warpIdx, threadLoc.laneIdx);
  }
  hal::fenceBarrierInit();
  return W4A8Pipelines<Types>{loadPipeline, accumulatePipeline, allocator};
}

template <bool FixedTokenCount, class KernelParams>
MSCCLPP_DEVICE_INLINE void runW4A8RoutingStage(const KernelParams& params, int nTokens, const int32_t* ids,
                                               const float* scores) {
  traceKernel(KernelTracePhase::Routing, true);
  if (params.config.computeOnly) {
    prepareLocalRoutes(params, nTokens, ids);
  } else {
    // Local routes read source inputs directly; remote routes consume current-epoch packets.
    prepareRoutes<FixedTokenCount>(params, nTokens, ids, scores);
  }
  traceKernel(KernelTracePhase::Routing, false);
}

template <ActivationDtype ActDtype, class Types, class Storage>
MSCCLPP_DEVICE_INLINE void initW4A8StaticScaleStage(Storage& sharedStorage) {
  if constexpr (ActDtype == ActivationDtype::Fp8Static) {
    constexpr int SfbWordsPerStage = sizeof(sharedStorage.tensors.smem_SFB) / (Types::Load::Stages * sizeof(uint32_t));
    auto* sfbStage0 = reinterpret_cast<uint32_t*>(sharedStorage.tensors.smem_SFB);
    for (int i = threadIdx.x; i < SfbWordsPerStage; i += KernelLaunchConfig<WeightDtype::Mxfp4>::NumThreads)
      sfbStage0[i] = 0x7f7f7f7fU;
    if constexpr (Types::Tiles::ClusterSize > 1) {
      hal::clusterSync();
    } else {
      __syncthreads();
    }
    scal::cuda::sm100::fence_async_smem_cta();
  }
}

template <class KernelParams>
struct W4A8ComputeContext {
  typename KernelParams::Collective::Mainloop fc1;
  typename KernelParams::Collective::Mainloop fc2;
  int numTokenTiles;
  int numTasks;
  int numLocalExperts;
};

template <class KernelParams>
MSCCLPP_DEVICE_INLINE W4A8ComputeContext<KernelParams> makeW4A8ComputeContext(const KernelParams& params, int ctaIdx) {
  using Types = typename KernelParams::Collective;
  using Mainloop = typename Types::Mainloop;
  const int hidden = params.config.hidden;
  const int intermediate = params.config.intermediate;
  const int numTokenTiles = params.workspace.control->numTokenTiles;
  const int numTasks = numTokenTiles * (numFc1Tiles<KernelParams>(intermediate) + numFc2Tiles<KernelParams>(hidden));
  const int numLocalExperts = params.config.numExperts / params.config.worldSize;
  return W4A8ComputeContext<KernelParams>{Mainloop(params.fc1, ctaIdx), Mainloop(params.fc2, ctaIdx), numTokenTiles,
                                          numTasks, numLocalExperts};
}

template <class KernelParams, class Storage, class Pipelines>
MSCCLPP_DEVICE_INLINE void runW4A8LoadStage(const KernelParams& params, Storage& sharedStorage, Pipelines& pipelines,
                                            const KernelThreadLocation& threadLoc) {
  auto computeCtx = makeW4A8ComputeContext(params, threadLoc.ctaIdx);
  runW4A8LoadRole(params, sharedStorage, pipelines.load, computeCtx.fc1, computeCtx.fc2, params.config.hidden,
                  params.config.intermediate, threadLoc.warpIdx, threadLoc.laneIdx, threadLoc.ctaIdx,
                  threadLoc.clusterIdx, computeCtx.numTasks, computeCtx.numTokenTiles, computeCtx.numLocalExperts);
}

template <class KernelParams, class Storage, class Pipelines>
MSCCLPP_DEVICE_INLINE void runW4A8MmaStage(const KernelParams& params, Storage& sharedStorage, Pipelines& pipelines,
                                           const KernelThreadLocation& threadLoc) {
  auto computeCtx = makeW4A8ComputeContext(params, threadLoc.ctaIdx);
  runMmaRole(params, sharedStorage, pipelines.load, pipelines.accumulate, sharedStorage.tmem, params.config.hidden,
             params.config.intermediate, threadLoc.warpIdx, threadLoc.ctaIdx, threadLoc.clusterIdx, computeCtx.numTasks,
             computeCtx.numTokenTiles, computeCtx.numLocalExperts);
}

template <class Schedule, class KernelParams, class Storage, class Pipelines>
MSCCLPP_DEVICE_INLINE void runW4A8EpilogueStage(const KernelParams& params, Storage& sharedStorage,
                                                Pipelines& pipelines, const KernelThreadLocation& threadLoc,
                                                int nTokens, __bfloat16* output) {
  auto computeCtx = makeW4A8ComputeContext(params, threadLoc.ctaIdx);
  runEpilogueRole<Schedule>(params, sharedStorage, pipelines.accumulate, sharedStorage.tmem, params.config.hidden,
                            params.config.intermediate, threadLoc.clusterIdx, computeCtx.numTasks, output, nTokens);
}

template <class Types, class RoleFn>
MSCCLPP_DEVICE_INLINE void dispatchW4A8WarpRole(int warpIdx, bool hasNetwork, RoleFn&& runRole) {
  using Schedule = typename Types::WarpSchedule;
  if (warpIdx < Schedule::DispatchBegin) {
    // Reconfigure the complete transfer warpgroup before its load/MMA roles diverge.
    if (warpIdx >= Schedule::EpilogueEnd) hal::regDealloc<Types::TransferRegisters>();
    const bool isLoadWarp =
        warpIdx == Schedule::LoadWarp || (Types::LoadWarps == 2 && warpIdx == Schedule::ActivationLoadWarp);
    if (isLoadWarp) {
      runRole.template operator()<WarpRole::Load>();
    } else if (warpIdx >= Schedule::EpilogueBegin && warpIdx < Schedule::EpilogueEnd) {
      runRole.template operator()<WarpRole::Epilogue>();
    } else if (warpIdx == Schedule::MmaWarp) {
      runRole.template operator()<WarpRole::Mma>();
    }
  } else {
    // Donate only the registers needed to fund epilogue growth; retain the remaining CTA budget on dispatch/offload
    // warps. When the network agent posts RDMA during the GEMM (W4NetAgentPosts), its warpgroup keeps
    // W4NetAgentRegisters under its own setmaxnreg, which lets ptxas allocate the posting path, and the dispatch warps
    // share the rest.
    using LaunchConfig = KernelLaunchConfig<WeightDtype::Mxfp4>;
    constexpr int AgentThreads = W4NetAgentPosts ? LaunchConfig::NumThreads - W4NetAgentWarp * WARP_SIZE : 0;
    constexpr int DispatchThreads = LaunchConfig::NumThreads - Types::EpilogueWarps * WARP_SIZE - 128 - AgentThreads;
    constexpr int AvailDispatchRegs = ((LaunchConfig::NumThreads * LaunchConfig::EntryRegisters -
                                        Types::EpilogueWarps * WARP_SIZE * Types::EpilogueRegisters -
                                        128 * Types::TransferRegisters - AgentThreads * W4NetAgentRegisters) /
                                       DispatchThreads) &
                                      ~7;
    constexpr int DispatchRoleRegisters = AvailDispatchRegs < MinTransferRegisters
                                              ? MinTransferRegisters
                                              : (AvailDispatchRegs > 80 ? 80 : AvailDispatchRegs);
    if (W4NetAgentPosts && warpIdx >= W4NetAgentWarp) {
      hal::regDealloc<W4NetAgentRegisters>();
      if (hasNetwork) {
        if (warpIdx == W4NetAgentWarp) runRole.template operator()<WarpRole::NetAgentPosting>();
      } else {
        runRole.template operator()<WarpRole::OutputOffload>();
      }
    } else {
      if constexpr (DispatchRoleRegisters < LaunchConfig::EntryRegisters) hal::regDealloc<DispatchRoleRegisters>();
      if (warpIdx < Schedule::DispatchEnd) {
        runRole.template operator()<WarpRole::Dispatch>();
      } else if (hasNetwork && W4NetAgent && warpIdx == W4NetAgentWarp) {
        runRole.template operator()<WarpRole::NetAgent>();
      } else {
        runRole.template operator()<WarpRole::OutputOffload>();
      }
    }
  }
}

template <int Hidden, class Types, class KernelParams, class Storage, class Allocator>
MSCCLPP_DEVICE_INLINE void finishW4A8KernelStage(const KernelParams& params, Storage& sharedStorage,
                                                 Allocator& allocator, int warpIdx, int nTokens, __bfloat16* output) {
  using Schedule = typename Types::WarpSchedule;
  using LaunchConfig = KernelLaunchConfig<WeightDtype::Mxfp4>;
  // Join even idle roles before the next register reconfiguration.
  __syncthreads();
  if (warpIdx >= Schedule::EpilogueBegin && warpIdx < Schedule::EpilogueEnd)
    hal::regDealloc<LaunchConfig::EntryRegisters>();
  else
    hal::regAlloc<LaunchConfig::EntryRegisters>();
  hal::clusterSync();
  if (warpIdx == Schedule::MmaWarp) {
    allocator.release_allocation_lock();
    allocator.free(sharedStorage.tmem, LaunchConfig::TmemColumns);
  }
  if constexpr (!W4NetAgentPosts) {
    // The agent could not post during the GEMM, so the serving CTA returns the source's results now.
    if (blockIdx.x < params.net.nNet && warpIdx < params.net.qps && threadIdx.x % WARP_SIZE == 0)
      netReturnResults(params.net, blockIdx.x, params.workspace.control->epoch, warpIdx);
  }
  if (threadIdx.x == 0) netTrace(params.net, NetTrace::KernelEnd, params.workspace.control->epoch);
  if (params.config.computeOnly) return;
  if constexpr (KernelParams::WeightMxfp4 && KernelParams::Activation == ActivationDtype::Mxfp8) {
    if constexpr (KernelParams::Collective::BulkReduceCombine) {
      if (useBulkReduceCombine(params)) {
        constexpr bool DeferredZero = UseOutputOffload<Schedule, 0, KernelParams>;
        joinAndCopyZeroReducedOutputs<Hidden, DeferredZero>(params, nTokens, output);
        return;
      }
    }
    completeStandaloneCombineEpoch(params, nTokens, output);
    return;
  }
  joinAndCombineOutputs<Hidden>(params, nTokens, output);
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W4A8_ROLES_CUH_
