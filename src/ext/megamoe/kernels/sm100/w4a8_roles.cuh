// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W4A8_ROLES_CUH_
#define MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W4A8_ROLES_CUH_

#include <scal/cuda/sm100/gmem.hpp>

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

// When local work hides the refresh, only publish after both layers.
template <class KernelParams>
constexpr bool PublishFc1Early = KernelParams::Tiles::N < 256;

// Offload warps have no FC2 stores during the FC1 prologue. Stripe the
// donor's four contiguous packed planes across them before serving stores.
template <class Schedule, class KernelParams>
MSCCLPP_DEVICE_INLINE void pushExpertReplica(const KernelParams& params, int warpIdx, int laneIdx) {
  constexpr int CopyWarps = Schedule::NumWarps - Schedule::DispatchEnd;
  static_assert(CopyWarps == 4 && UseOutputOffload<Schedule, 0, KernelParams>);
  const int warp = warpIdx - (Schedule::NumWarps - CopyWarps);
  auto* control = params.workspace.control;
  const int expert = control->donateExpert;
  if (expert < 0) return;
  const unsigned helpers = control->helperMask;
  const unsigned full = control->fullMask;
  const int totalWarps = gridDim.x * CopyWarps;
  const int tid = (blockIdx.x * CopyWarps + warp) * WARP_SIZE + laneIdx;
  const int stride = totalWarps * WARP_SIZE;
  auto& shadow = *params.workspace.shadow;
  auto copy = [&](size_t planeOffset, auto& saved, const void* base) {
    // Packed weights have dedicated allocations. Issue both stripes of a
    // warp's read batch before testing any 32-byte sector for changes.
    constexpr int Batch = 2;
    constexpr int Bytes = 32;
    static_assert(sizeof(saved) % (WARP_SIZE * Batch * Bytes) == 0);
    const auto* src = static_cast<const uint8_t*>(base) + expert * sizeof(saved);
#pragma unroll 1
    for (int i = (tid - laneIdx) * Batch + laneIdx; i < int(sizeof(saved) / Bytes); i += stride * Batch) {
      uint32_t a[Batch][8], b[Batch][8];
#pragma unroll
      for (int k = 0; k < Batch; ++k) {
        const int offset = (i + k * WARP_SIZE) * Bytes;
        scal::cuda::sm100::gmem_load_256b_u32(src + offset, a[k]);
        if (helpers != full) scal::cuda::sm100::gmem_load_256b_u32(saved + offset, b[k]);
      }
#pragma unroll
      for (int k = 0; k < Batch; ++k) {
        unsigned delta = 0;
        if (helpers != full) {
#pragma unroll
          for (int j = 0; j < 8; ++j) delta |= a[k][j] ^ b[k][j];
        }
        // Compare once regardless of fan-out. New recipients need even
        // sectors identical to the shadow; continuing ones only need deltas.
        unsigned targets = delta ? helpers : full;
        if (targets) {
          const int offset = (i + k * WARP_SIZE) * Bytes;
          scal::cuda::sm100::gmem_store_256b_u32(saved + offset, a[k]);
#pragma unroll 1
          do {
            auto* dest = peerAt<SplitInbox>(params, __ffs(targets) - 1, params.symmetric.splitInbox);
            auto* plane = reinterpret_cast<uint8_t*>(&dest->weights) + planeOffset;
            scal::cuda::sm100::gmem_store_256b_u32(plane + offset, a[k]);
            targets &= targets - 1;
          } while (targets);
        }
      }
    }
  };
  auto publish = [&](int layer) {
    __syncwarp();
    // The last warp acquires all stores before publishing to every helper.
    if (laneIdx == 0 &&
        atomicFetchAdd<int, scopeSystem>(control->copyWarpsDone + layer, 1, memoryOrderAcqRel) == totalWarps - 1) {
      if (layer == 1) control->shadowEpoch = control->epoch;
      for (unsigned pending = helpers; pending; pending &= pending - 1) {
        auto* dest = peerAt<SplitInbox>(params, __ffs(pending) - 1, params.symmetric.splitInbox);
        hal::storeRelease<uint64_t, scopeSystem>(dest->ready + layer, control->epoch);
      }
    }
  };
  copy(offsetof(SplitWeights, fc1), shadow.fc1, params.fc1.replica.packedA);
  copy(offsetof(SplitWeights, fc1Scale), shadow.fc1Scale, params.fc1.replica.packedSFA);
  if constexpr (PublishFc1Early<KernelParams>) publish(0);
  copy(offsetof(SplitWeights, fc2), shadow.fc2, params.fc2.replica.packedA);
  copy(offsetof(SplitWeights, fc2Scale), shadow.fc2Scale, params.fc2.replica.packedSFA);
  publish(1);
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
  TaskScheduler scheduler(params, sharedStorage, clusterIdx, nTasks, nTokenTiles, nLocalExperts);
  const int numClusters = gridDim.x / KernelParams::Tiles::ClusterSize;
  int taskId;
  Task task;
  unsigned replicaReady = 0;
  while (scheduler.nextTask(taskId, task)) {
    if constexpr (KernelParams::SplitExpert) {
      const int layer = PublishFc1Early<KernelParams> && task.isFc1 ? 0 : 1;
      if ((Types::LoadWarps == 1 || warpIdx == Schedule::LoadWarp) && task.tokenTile.expertIdx == 4 &&
          !(replicaReady & (1u << layer))) {
        auto* inbox = at<SplitInbox>(params.local, params.symmetric.splitInbox);
        if (laneIdx == 0)
          hal::waitAtLeast<uint64_t, scopeSystem>(inbox->ready + layer, params.workspace.control->epoch);
        __syncwarp();
        scal::cuda::sm100::fence_async_global();
        replicaReady |= 1u << layer;
      }
    }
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
    traceKernel(phase, true, taskId);
    auto loadTiles = [&](int first, int count) {
      constexpr ActivationDtype ActDtype = KernelParams::Activation;
      auto run = [&](auto& loop) {
        if constexpr (Types::LoadWarps == 2) {
          if (warpIdx == Schedule::LoadWarp)
            return loop.template load<1, ActDtype, KernelParams::SplitExpert>(
                loadPipeline, state, shared, coord, first, count, task.tokenTile.numTokens, weightEvictNormal);
          return loop.template load<2, ActDtype, KernelParams::SplitExpert>(
              loadPipeline, state, shared, coord, first, count, task.tokenTile.numTokens, weightEvictNormal);
        } else {
          return loop.template load<0, ActDtype, KernelParams::SplitExpert>(
              loadPipeline, state, shared, coord, first, count, task.tokenTile.numTokens, weightEvictNormal);
        }
      };
      state = task.isFc1 ? run(fc1) : run(fc2);
    };
    auto loadChunk = [&](int first, int count) {
      if constexpr (!Types::DynamicScheduling) {
        if (first == 0 && taskId + numClusters < nTasks) {
          // Overlap static task lookup with the first TMA transfer.
          const int initial = Types::DispatchChunk >= 4096 ? 1 : count;
          loadTiles(0, initial);
          scheduler.prefetch();
          if (initial < count) loadTiles(initial, count - initial);
          return;
        }
      }
      loadTiles(first, count);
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
        loadChunk(first, min(TilesPerChunk, kTiles - first));
      }
    } else {
      loadChunk(0, kTiles);
    }
    traceKernel(phase, false, taskId);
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
    // Publish each CTA's scale writes before the leader can issue tcgen05.cp.
    scal::cuda::sm100::fence_async_smem_cta();
  }
  if constexpr (Types::Tiles::ClusterSize > 1 && (ActDtype == ActivationDtype::Fp8Static || Types::DynamicScheduling)) {
    hal::clusterSync();
  } else if constexpr (ActDtype == ActivationDtype::Fp8Static) {
    __syncthreads();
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
  const int numLocalExperts = params.executionExperts();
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

template <class Schedule, bool FastMath, class KernelParams, class Storage, class Pipelines>
MSCCLPP_DEVICE_INLINE void runW4A8EpilogueStage(const KernelParams& params, Storage& sharedStorage,
                                                Pipelines& pipelines, const KernelThreadLocation& threadLoc,
                                                int nTokens, __bfloat16* output) {
  auto computeCtx = makeW4A8ComputeContext(params, threadLoc.ctaIdx);
  runEpilogueRole<Schedule, 0, FastMath>(params, sharedStorage, pipelines.accumulate, sharedStorage.tmem,
                                         params.config.hidden, params.config.intermediate, threadLoc.clusterIdx,
                                         computeCtx.numTasks, output, nTokens);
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
    } else if constexpr (Types::DynamicScheduling) {
      if (warpIdx == Schedule::SchedulerWarp) runRole.template operator()<WarpRole::Scheduler>();
    }
  } else {
    // Donate only the registers needed to fund epilogue growth; retain the remaining CTA budget on dispatch/offload
    // warps. When the network agent posts RDMA during the GEMM (W4NetAgentPosts), its warpgroup keeps
    // W4NetAgentRegisters under its own setmaxnreg, which lets ptxas allocate the posting path, and the dispatch warps
    // share the rest.
    using LaunchConfig = KernelLaunchConfig<WeightDtype::Mxfp4>;
    constexpr auto dispatchRegisters = [](int agentThreads) {
      const int threads = LaunchConfig::NumThreads - Types::EpilogueWarps * WARP_SIZE - 128 - agentThreads;
      const int budget = LaunchConfig::NumThreads * LaunchConfig::EntryRegisters -
                         Types::EpilogueWarps * WARP_SIZE * Types::EpilogueRegisters - 128 * Types::TransferRegisters -
                         agentThreads * W4NetAgentRegisters;
      const int available = (budget / threads) & ~7;
      return available > 80 ? 80 : available;
    };
    constexpr int AgentThreads = W4NetAgentPosts ? LaunchConfig::NumThreads - W4NetAgentWarp * WARP_SIZE : 0;
    if (hasNetwork && W4NetAgentPosts && warpIdx >= W4NetAgentWarp) {
      hal::regDealloc<W4NetAgentRegisters>();
      if (warpIdx == W4NetAgentWarp) runRole.template operator()<WarpRole::NetAgentPosting>();
    } else {
      if (hasNetwork && W4NetAgentPosts)
        hal::regDealloc<dispatchRegisters(AgentThreads)>();
      else
        hal::regDealloc<dispatchRegisters(0)>();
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
    if (int(blockIdx.x) < params.net.nNet && warpIdx == 0)
      netReturnResults(params.net, blockIdx.x, params.workspace.control->epoch);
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
    completeStandaloneCombineEpoch(params, nTokens);
    return;
  }
  joinAndCombineOutputs<Hidden>(params, nTokens, output);
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W4A8_ROLES_CUH_
