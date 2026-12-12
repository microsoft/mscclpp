// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_MMA_CUH_
#define MSCCLPP_EXT_MEGAMOE_MMA_CUH_

#include "hal/pipeline.cuh"
#include "hal/tcgen05.cuh"
#include "kernels/sm100/collective.cuh"
#include "megamoe_tasks.cuh"
#include "megamoe_trace.cuh"

namespace mscclpp::megamoe {

template <class Pipeline, class Schedule>
MSCCLPP_DEVICE_INLINE Pipeline makeAccumulatorPipeline(typename Pipeline::SharedStorage& storage, int warp) {
  typename Pipeline::Params params{};
  params.role = warp == Schedule::MmaWarp ? Pipeline::ThreadCategory::Producer
                                          : (warp >= Schedule::EpilogueBegin && warp < Schedule::EpilogueEnd
                                                 ? Pipeline::ThreadCategory::Consumer
                                                 : Pipeline::ThreadCategory::NonParticipant);
  params.producerArvCount = 1;
  params.consumerArvCount = Pipeline::consumerArrivals(Schedule::EpilogueEnd - Schedule::EpilogueBegin);
  params.initializingWarp = Schedule::EpilogueBegin;
  return Pipeline(storage, params);
}

template <int ClusterSize, int TileK, int NumRowAtoms = 1>
MSCCLPP_DEVICE_INLINE void copyW4Scale(uint32_t source, uint32_t target, int stage) {
  static_assert(ClusterSize == 1 || ClusterSize == 2);
  static_assert(NumRowAtoms == 1 || NumRowAtoms == 2);
  constexpr int KBlocks = TileK / 128;
#pragma unroll
  for (int kBlock = 0; kBlock < KBlocks; ++kBlock) {
#pragma unroll
    for (int rowAtom = 0; rowAtom < NumRowAtoms; ++rowAtom) {
      const uint64_t desc = w4UtccpSource<TileK, NumRowAtoms>(source, stage, rowAtom * KBlocks + kBlock);
      const uint32_t tmem = target + uint32_t((kBlock * NumRowAtoms + rowAtom) * 4);
      hal::copyScaleAtomToTmem<ClusterSize>(tmem, desc);
    }
  }
}

template <bool Local>
struct W8MmaStates {
  using Types = W8A16CollectiveTypesT<Local>;
  typename Types::LoadB::PipelineState load;
  typename Types::Transform::PipelineState transform;
  typename Types::Accumulate::PipelineState accumulate;
};

template <bool Local = false>
MSCCLPP_DEVICE_INLINE W8MmaStates<Local> mmaW8A16Tiles(
    typename W8A16CollectiveTypesT<Local>::LoadB loadPipeline,
    typename W8A16CollectiveTypesT<Local>::LoadB::PipelineState loadState,
    typename W8A16CollectiveTypesT<Local>::Transform transformPipeline,
    typename W8A16CollectiveTypesT<Local>::Transform::PipelineState transformState,
    typename W8A16CollectiveTypesT<Local>::Accumulate accumulatePipeline,
    typename W8A16CollectiveTypesT<Local>::Accumulate::PipelineState accumulateState, uint32_t accumulators,
    uint32_t weightBase, uint32_t activationBase, int kTiles, int validRows) {
  auto currentLoad = loadState;
  auto nextLoad = loadState;
  auto currentTransform = transformState;
  auto nextTransform = transformState;
  uint32_t skip = kTiles <= 0;
  auto transformReady = transformPipeline.consumerTryWait(nextTransform, skip);
  auto loadReady = loadPipeline.consumerTryWait(nextLoad, skip);
  ++nextTransform;
  ++nextLoad;
  using Types = W8A16CollectiveTypesT<Local>;
  accumulatePipeline.producerAcquire(accumulateState);
  const uint32_t destination = hal::accumulatorStage<Types::EffectiveTileN>(accumulators, accumulateState.index());
  auto currentAccumulate = accumulateState;
  ++accumulateState;
  uint32_t accumulate = 0;
  const bool issuer = hal::electOneSync();
  const uint32_t instruction = w8Instruction(validRows);
#pragma unroll 1
  for (; kTiles > 0; --kTiles) {
    loadPipeline.consumerWait(currentLoad, loadReady);
    transformPipeline.consumerWait(currentTransform, transformReady);
    // Elect once for the K128 bundle, not once for each K16 MMA. Pipeline
    // waits/releases below still require the complete issuing warp.
    if (issuer) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        hal::issueMmaF16(destination, w8WeightAddress(weightBase, currentTransform.index(), k),
                         w8ActivationDescriptor<Types::Mainloop::CtaTileN>(activationBase, currentLoad.index(), k),
                         instruction, k == 0 ? accumulate : 1u);
      }
    }
    accumulate = 1;
    loadPipeline.consumerRelease(currentLoad);
    transformPipeline.consumerRelease(currentTransform);
    skip = kTiles <= 1;
    loadReady = loadPipeline.consumerTryWait(nextLoad, skip);
    transformReady = transformPipeline.consumerTryWait(nextTransform, skip);
    currentLoad = nextLoad;
    currentTransform = nextTransform;
    ++nextLoad;
    ++nextTransform;
  }
  accumulatePipeline.producerCommit(currentAccumulate);
  return {currentLoad, currentTransform, accumulateState};
}

template <class KernelParams, class LoadPipeline, class LoadState, class AccumulatePipeline, class AccumulateState,
          class MmaInputs>
MSCCLPP_DEVICE_INLINE LoadState mmaW4A8Tiles(LoadPipeline& loadPipe, LoadState loadState, AccumulatePipeline& accPipe,
                                             AccumulateState accState, uint32_t destination, const MmaInputs& inputs,
                                             int kTiles, int validRows, int tileBlock) {
  using Mainloop = typename KernelParams::Collective::Mainloop;
  constexpr int ClusterSize = KernelParams::Tiles::ClusterSize;
  constexpr int TileK = KernelParams::Tiles::K;
  constexpr int NumSfbRowAtoms = Mainloop::NumSfbRowAtoms;
  const uint32_t tileScaleB = Mainloop::sliceScaleFactorB(inputs.scaleB, tileBlock);
  traceKernel(KernelTracePhase::AccumulatorFree, true, accState.index());
  accPipe.producerAcquire(accState);
  traceKernel(KernelTracePhase::AccumulatorFree, false, accState.index());
  uint32_t accumulate = 0;
  uint64_t waitNs = 0;
  uint64_t issueNs = 0;
  uint64_t releaseNs = 0;
  uint32_t inputReady = 0;
  const int iterations = kTiles;
  // Elect once for the entire K-tile loop while keeping pipeline waits/releases warp-wide.
  const bool issuer = hal::electOneSync();
  for (; kTiles > 0; --kTiles) {
#if MSCCLPP_MEGAMOE_TRACE == 1
    inputReady += hal::testClusterBarrierWait(loadPipe.producerGetBarrier(loadState), loadState.phase(), 1);
#endif
    auto start = traceKernelClock();
    loadPipe.consumerWait(loadState);
    waitNs += traceKernelClock() - start;
    const int stage = loadState.index();
    start = traceKernelClock();
    if (issuer) {
      copyW4Scale<ClusterSize, TileK, 1>(inputs.sharedScaleA, inputs.scaleA, stage);
      if constexpr (KernelParams::Activation == ActivationDtype::Mxfp8) {
        copyW4Scale<ClusterSize, TileK, NumSfbRowAtoms>(inputs.sharedScaleB, inputs.scaleB, stage);
      }
#pragma unroll
      for (int k = 0; k < TileK / 32; ++k) {
        const uint32_t scaleA = w4MmaScale<1>(inputs.scaleA, k);
        const uint32_t scaleB = w4MmaScale<NumSfbRowAtoms>(tileScaleB, k);
        const uint32_t instruction = w4Instruction<ClusterSize>(validRows, scaleA, scaleB);
        hal::issueMmaBlockScaled<ClusterSize>(destination, w4MmaData<TileK, 128>(inputs.dataA, stage, k),
                                              w4MmaData<TileK, Mainloop::CtaTileN>(inputs.dataB, stage, k), instruction,
                                              scaleA, scaleB, k == 0 ? accumulate : 1u);
      }
    }
    accumulate = 1;
    issueNs += traceKernelClock() - start;
    start = traceKernelClock();
    loadPipe.consumerRelease(loadState);
    releaseNs += traceKernelClock() - start;
    ++loadState;
  }
  traceKernelTotal(KernelTracePhase::MmaInputWait, waitNs, iterations);
  traceKernelCount(KernelTracePhase::InputReadyAtEntry, inputReady, iterations);
  traceKernelTotal(KernelTracePhase::MmaIssue, issueNs, iterations);
  traceKernelTotal(KernelTracePhase::StageRelease, releaseNs, iterations);
  return loadState;
}

template <bool Local, class Schedule, class KernelParams, class Storage, class LoadB, class Transform, class Accumulate>
MSCCLPP_DEVICE_INLINE void runW8A16MmaRole(const KernelParams& params, int nTokens, Storage& sharedStorage,
                                           LoadB& bPipeline, Transform& tPipeline, Accumulate& cPipeline,
                                           uint32_t accumulators, int hidden, int intermediate, int warpIdx, int ctaIdx,
                                           int clusterIdx, int nTasks, int nTokenTiles, int nLocalExperts) {
  if (warpIdx == Schedule::MmaWarp && ctaIdx == 0) {
    typename LoadB::PipelineState bState;
    typename Transform::PipelineState tState;
    auto cState = hal::producerStartState<Accumulate>();
    const uint32_t weightBase = W8A16CollectiveTypesT<Local>::Mainloop::weightTmemBase(accumulators);
    const uint32_t activationBase = static_cast<uint32_t>(__cvta_generic_to_shared(sharedStorage.tensors.smem_B));
    const auto scheduler = makeTaskScheduler<KernelParams>(nTokenTiles, nLocalExperts, hidden, intermediate);
    const int numClusters = gridDim.x / KernelParams::Tiles::ClusterSize;
    if (clusterIdx < nTasks) {
      Task nextTask = scheduler.taskAt(params, clusterIdx, nTokens);
      for (int i = clusterIdx; i < nTasks; i += numClusters) {
        Task task = nextTask;
        const bool hasNext = (i + numClusters) < nTasks;
        auto phase = task.isFc1 ? KernelTracePhase::MmaFc1 : KernelTracePhase::MmaFc2;
        traceKernel(phase, true, i);
        auto result = mmaW8A16Tiles<Local>(bPipeline, bState, tPipeline, tState, cPipeline, cState, accumulators,
                                           weightBase, activationBase,
                                           numTaskKTiles(params, task, hidden, intermediate), task.tokenTile.numTokens);
        if (hasNext) nextTask = scheduler.taskAt(params, i + numClusters, nTokens);
        traceKernel(phase, false, i);
        bState = result.load;
        tState = result.transform;
        cState = result.accumulate;
      }
    }
    cPipeline.producerTail(cState);
  }
}

template <class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void runMmaRole(const KernelParams& params, Storage& sharedStorage,
                                      typename KernelParams::Collective::Load& loadPipeline,
                                      typename KernelParams::Collective::Accumulate& accumulatePipeline,
                                      uint32_t accumulators, int hidden, int intermediate, int warpIdx, int ctaIdx,
                                      int clusterIdx, int nTasks, int nTokenTiles, int nLocalExperts) {
  using Types = typename KernelParams::Collective;
  using Mainloop = typename Types::Mainloop;
  using Load = typename Types::Load;
  using Accumulate = typename Types::Accumulate;
  using Schedule = typename Types::WarpSchedule;
  if (warpIdx == Schedule::MmaWarp && ctaIdx == 0) {
    typename Load::PipelineState loadState;
    auto accumulateState = hal::producerStartState<Accumulate>();
    auto mmaInputs = Mainloop::mmaInit(accumulators, sharedStorage.tensors);
    if constexpr (KernelParams::Activation == ActivationDtype::Fp8Static) {
      if (hal::electOneSync()) {
        copyW4Scale<KernelParams::Tiles::ClusterSize, KernelParams::Tiles::K, Mainloop::NumSfbRowAtoms>(
            mmaInputs.sharedScaleB, mmaInputs.scaleB, 0);
      }
    }
    const auto scheduler = makeTaskScheduler<KernelParams>(nTokenTiles, nLocalExperts, hidden, intermediate);
    const int numClusters = gridDim.x / KernelParams::Tiles::ClusterSize;
    if (clusterIdx < nTasks) {
      Task nextTask = scheduler.taskAt(params, clusterIdx);
      for (int i = clusterIdx; i < nTasks; i += numClusters) {
        Task task = nextTask;
        const bool hasNext = (i + numClusters) < nTasks;
        int kTiles = numTaskKTiles(params, task, hidden, intermediate);
        const uint32_t accumulator =
            hal::accumulatorStage<Mainloop::EffectiveTileN>(accumulators, accumulateState.index());
        auto phase = task.isFc1 ? KernelTracePhase::MmaFc1 : KernelTracePhase::MmaFc2;
        traceKernel(phase, true, i);
        loadState = mmaW4A8Tiles<KernelParams>(loadPipeline, loadState, accumulatePipeline, accumulateState,
                                               accumulator, mmaInputs, kTiles, task.tokenTile.numTokens, task.tileIdx);
        if (hasNext) nextTask = scheduler.taskAt(params, i + numClusters);
        traceKernel(phase, false, i);
        accumulatePipeline.producerCommit(accumulateState);
        ++accumulateState;
      }
    }
    accumulatePipeline.producerTail(accumulateState);
  }
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_MMA_CUH_
