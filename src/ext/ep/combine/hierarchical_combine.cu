// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "codec/epcc_fused_codec.cuh"
#include "combine/common.cuh"
#include "common/gateway.cuh"
#include "common/mrc.cuh"

namespace mscclpp::ep {

#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && MSCCLPP_BULK_AVAILABLE

template <int StageSlots>
struct HierarchicalCombineGroup {
  uint8_t* sharedTokens;
  HierarchicalCombineGroupControl<StageSlots>& control;
  uint32_t& phase;
  int warpIdx;
  int threadIdx;
  int barrierId;

  MSCCLPP_DEVICE_INLINE void sync() const { syncNamedBarrier(barrierId, HierarchicalCombineGroupThreads); }
};

struct IntraDomainRoute {
  int peerRank = -1;
  int slotIdx = -1;
  float weight = 1.0f;
};

MSCCLPP_DEVICE_INLINE bool useBf16InterDomainCombine(const HierarchicalDeviceContext& hierarchicalCtx) {
  return hierarchicalCtx.combineInterDomainDtype_ == mscclpp::DataType::BFLOAT16;
}

MSCCLPP_DEVICE_INLINE bool pollCombineRemoteToken(const DeviceContext* context, const Gateway& gateway,
                                                  int remoteTokenIdx, int nExpectedRecvTokens) {
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  if (hierarchicalCtx.mrcCombineCodec_) {
    const int nQps = hierarchicalCtx.portChannelCtx_->numQpsPerPeer;
    const size_t rawTokenBytes = static_cast<size_t>(hierarchicalCtx.hidden_) * sizeof(float);
    const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(nExpectedRecvTokens) * rawTokenBytes, nQps);
    const int q = mrcTokenQp(remoteTokenIdx, nExpectedRecvTokens, recvQps);
    return pollAtLeast<mscclpp::scopeDevice>(hierarchicalCtx.combineControl_->qpSignals + q, 1);
  }
  if (hierarchicalCtx.mrcDirectExchange_) {
    const int nQps = hierarchicalCtx.portChannelCtx_->numQpsPerPeer;
    const size_t tokenBytes =
        mrcCombineWireTokenBytes(hierarchicalCtx.hidden_, useBf16InterDomainCombine(hierarchicalCtx));
    const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(nExpectedRecvTokens) * tokenBytes, nQps);
    const int q = mrcTokenQp(remoteTokenIdx, nExpectedRecvTokens, recvQps);
    int requiredSignal = 1;
    if (hierarchicalCtx.mrcCombineStream_) {
      const int subWaves =
          hierarchicalCtx.mrcCombineSubWaves_ > 0 ? hierarchicalCtx.mrcCombineSubWaves_ : MrcCombineRawStreamSubWaves;
      if (subWaves > 1) {
        const MrcTokenSlice recvSlice = computeMrcTokenSlice(nExpectedRecvTokens, q, recvQps);
        requiredSignal = mrcTokenSubWave(remoteTokenIdx, recvSlice, subWaves) + 1;
      }
    }
    return pollAtLeast<mscclpp::scopeDevice>(hierarchicalCtx.combineControl_->qpSignals + q, requiredSignal);
  }
  return gateway.poll(remoteTokenIdx);
}

MSCCLPP_DEVICE_INLINE void waitCombineRemoteToken(const DeviceContext* context, const Gateway& gateway,
                                                  int remoteTokenIdx, int nExpectedRecvTokens) {
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  if (hierarchicalCtx.mrcCombineCodec_) {
    const int nQps = hierarchicalCtx.portChannelCtx_->numQpsPerPeer;
    const size_t rawTokenBytes = static_cast<size_t>(hierarchicalCtx.hidden_) * sizeof(float);
    const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(nExpectedRecvTokens) * rawTokenBytes, nQps);
    const int q = mrcTokenQp(remoteTokenIdx, nExpectedRecvTokens, recvQps);
    waitAtLeast<mscclpp::scopeDevice>(hierarchicalCtx.combineControl_->qpSignals + q, 1);
    return;
  }
  if (hierarchicalCtx.mrcDirectExchange_) {
    const int nQps = hierarchicalCtx.portChannelCtx_->numQpsPerPeer;
    const size_t tokenBytes =
        mrcCombineWireTokenBytes(hierarchicalCtx.hidden_, useBf16InterDomainCombine(hierarchicalCtx));
    const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(nExpectedRecvTokens) * tokenBytes, nQps);
    const int q = mrcTokenQp(remoteTokenIdx, nExpectedRecvTokens, recvQps);
    int requiredSignal = 1;
    if (hierarchicalCtx.mrcCombineStream_) {
      const int subWaves =
          hierarchicalCtx.mrcCombineSubWaves_ > 0 ? hierarchicalCtx.mrcCombineSubWaves_ : MrcCombineRawStreamSubWaves;
      if (subWaves > 1) {
        const MrcTokenSlice recvSlice = computeMrcTokenSlice(nExpectedRecvTokens, q, recvQps);
        requiredSignal = mrcTokenSubWave(remoteTokenIdx, recvSlice, subWaves) + 1;
      }
    }
    waitAtLeast<mscclpp::scopeDevice>(hierarchicalCtx.combineControl_->qpSignals + q, requiredSignal);
    return;
  }
  while (!gateway.poll(remoteTokenIdx)) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(64);
#endif
  }
}

template <int Hidden>
MSCCLPP_DEVICE_INLINE void combineStoreFinalVector(void* output, mscclpp::f32x8 sum, int tokenIdx, int remoteTokenIdx,
                                                   int vectorIdx, const DeviceContext* context) {
  constexpr int NHiddenVectors = Hidden / mscclpp::f32x8::Size;
  constexpr int NPairsPerVector = mscclpp::f32x8::Size / mscclpp::f32x2::Size;
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  if (remoteTokenIdx >= 0) {
    const size_t remoteVecIdx = static_cast<size_t>(remoteTokenIdx) * NHiddenVectors + vectorIdx;
    const mscclpp::f32x8 partial =
        useBf16InterDomainCombine(hierarchicalCtx)
            ? mscclpp::to<mscclpp::f32x8>(
                  reinterpret_cast<const mscclpp::bf16x8*>(hierarchicalCtx.combineRecvBuffer_)[remoteVecIdx])
            : reinterpret_cast<const mscclpp::f32x8*>(hierarchicalCtx.combineRecvBuffer_)[remoteVecIdx];
    auto* sumPairs = reinterpret_cast<mscclpp::f32x2*>(&sum);
    const auto* partialPairs = reinterpret_cast<const mscclpp::f32x2*>(&partial);
#pragma unroll
    for (int pairIdx = 0; pairIdx < NPairsPerVector; ++pairIdx) {
      sumPairs[pairIdx] = sumPairs[pairIdx] + partialPairs[pairIdx];
    }
  }
  static_cast<mscclpp::bf16x8*>(output)[static_cast<size_t>(tokenIdx) * NHiddenVectors + vectorIdx] =
      mscclpp::to<mscclpp::bf16x8>(sum);
}

template <int Hidden, int StageSlots>
MSCCLPP_DEVICE_INLINE void combineFinalize(void* output, int tokenIdx, const DeviceContext* context,
                                           const Gateway& gateway, const HierarchicalCombineGroup<StageSlots>& group) {
  constexpr int NHiddenVectors = Hidden / mscclpp::f32x8::Size;
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  const int remoteTokenIdx = hierarchicalCtx.combineRemoteTokenIndices_[tokenIdx];
  const int nExpectedRecvTokens = hierarchicalCtx.dispatchScratch_->nExpectedCombineRecvTokens;
  if (group.threadIdx == 0 && remoteTokenIdx >= 0) {
    waitCombineRemoteToken(context, gateway, remoteTokenIdx, nExpectedRecvTokens);
  }
  group.sync();
  const auto* local = reinterpret_cast<const mscclpp::f32x8*>(hierarchicalCtx.combineLocalBuffer_ +
                                                              static_cast<size_t>(tokenIdx) * Hidden);
  for (int vectorIdx = group.threadIdx; vectorIdx < NHiddenVectors; vectorIdx += HierarchicalCombineGroupThreads) {
    combineStoreFinalVector<Hidden>(output, local[vectorIdx], tokenIdx, remoteTokenIdx, vectorIdx, context);
  }
}

template <CombineMode Mode>
MSCCLPP_DEVICE_INLINE IntraDomainRoute resolveGatewayRoute(int tokenIdx, int laneIdx, const Workload& workload,
                                                           const DeviceContext* context) {
  constexpr bool IsDirectSend = Mode == CombineMode::DIRECT_SEND;
  const int nTopk = workload.numTopk_;
  if (laneIdx >= nTopk) return {};
  const auto& cached = context->hierarchicalCtx_.combineRoutes_[static_cast<size_t>(tokenIdx) * nTopk + laneIdx];
  const int nLocalExperts = workload.numExperts_ / context->numRanks_;
  const int peerRank =
      cached.expertIdx >= 0 && cached.expertIdx < workload.numExperts_ ? cached.expertIdx / nLocalExperts : -1;
  const float weight = (IsDirectSend && workload.applyRouterWeights_) ? cached.weight : 1.0f;
  return {peerRank, cached.dstSlot, weight};
}

template <CombineMode Mode>
MSCCLPP_DEVICE_INLINE IntraDomainRoute resolveLocalRoute(int tokenIdx, int laneIdx, const int64_t* topkIndices,
                                                         const float* topkWeights, const Workload& workload,
                                                         const DeviceContext* context, const WorkspaceView& workspace) {
  constexpr bool IsDirectSend = Mode == CombineMode::DIRECT_SEND;
  const int nTopk = workload.numTopk_;
  if (laneIdx >= nTopk) return {};
  const size_t routeOffset = static_cast<size_t>(tokenIdx) * nTopk + laneIdx;
  const int64_t expertIdx = topkIndices[routeOffset];
  const int nLocalExperts = workload.numExperts_ / context->numRanks_;
  const int peerRank =
      expertIdx >= 0 && expertIdx < workload.numExperts_ ? static_cast<int>(expertIdx) / nLocalExperts : -1;
  const float weight =
      (IsDirectSend && workload.applyRouterWeights_ && topkWeights != nullptr) ? topkWeights[routeOffset] : 1.0f;
  return {peerRank, workspace.rankMajorSendIndices_[routeOffset], weight};
}

template <CombineMode Mode, int Hidden, DispatchDataType DispatchType, int StageSlots>
MSCCLPP_DEVICE_INLINE void accumulateHierarchicalVector(
    mscclpp::f32x8& sum, int vectorIdx, const uint8_t* sharedTokens, const float* routeWeights, int nStagedTokens,
    float dequantScale,
    size_t stageStrideBytes = static_cast<size_t>(Hidden) * sizeof(DispatchElementType<DispatchType>)) {
  constexpr bool IsDirectSend = Mode == CombineMode::DIRECT_SEND;
  constexpr int NPairsPerVector = mscclpp::f32x8::Size / mscclpp::f32x2::Size;
  auto* sumPairs = reinterpret_cast<mscclpp::f32x2*>(&sum);
#pragma unroll
  for (int stageIdx = 0; stageIdx < StageSlots; ++stageIdx) {
    if (stageIdx >= nStagedTokens) break;
    const float routeWeight = IsDirectSend ? routeWeights[stageIdx] : 1.0f;
    const auto* routeToken = sharedTokens + static_cast<size_t>(stageIdx) * stageStrideBytes;
    if constexpr (DispatchType == DispatchDataType::BF16) {
      const auto values = mscclpp::to<mscclpp::f32x8>(reinterpret_cast<const mscclpp::bf16x8*>(routeToken)[vectorIdx]);
      const auto* pairs = reinterpret_cast<const mscclpp::f32x2*>(&values);
#pragma unroll
      for (int pairIdx = 0; pairIdx < NPairsPerVector; ++pairIdx) {
        if constexpr (IsDirectSend) {
          sumPairs[pairIdx] =
              mscclpp::fma(pairs[pairIdx], mscclpp::f32x2(make_float2(routeWeight, routeWeight)), sumPairs[pairIdx]);
        } else {
          sumPairs[pairIdx] = sumPairs[pairIdx] + pairs[pairIdx];
        }
      }
    } else {
      const auto values = reinterpret_cast<const mscclpp::f8_e4m3x8*>(routeToken)[vectorIdx];
      const float scale = IsDirectSend ? dequantScale * routeWeight : dequantScale;
      if (scale != 0.0f) {
        dequantizeAndAccumulateFp8E4M3(values, scale, sumPairs);
      }
    }
  }
}

template <int NVectors>
MSCCLPP_DEVICE_INLINE void zeroVectors(mscclpp::f32x8 (&vectors)[NVectors]) {
  constexpr int NPairsPerVector = mscclpp::f32x8::Size / mscclpp::f32x2::Size;
#pragma unroll
  for (int stepIdx = 0; stepIdx < NVectors; ++stepIdx) {
    auto* pairs = reinterpret_cast<mscclpp::f32x2*>(&vectors[stepIdx]);
#pragma unroll
    for (int pairIdx = 0; pairIdx < NPairsPerVector; ++pairIdx) {
      pairs[pairIdx].storage = make_float2(0.0f, 0.0f);
    }
  }
}

template <CombineMode Mode, int MaxNTopk>
MSCCLPP_DEVICE_INLINE void compactIntraDomainRoute(const IntraDomainRoute& laneRoute, const TransportView& transport,
                                                   int laneIdx, bool& active, int& compactIdx, int& nRoutes) {
  constexpr bool IsDirectSend = Mode == CombineMode::DIRECT_SEND;
  const bool isLeader = isFirstLaneForRank(laneRoute.peerRank, laneIdx);
  active = laneIdx < MaxNTopk && laneRoute.peerRank >= 0 && (IsDirectSend || isLeader) &&
           transport.isIntraDomainPeer(laneRoute.peerRank);
  const uint32_t validRouteMask = __ballot_sync(0xffffffffu, active);
  nRoutes = __popc(validRouteMask);
  compactIdx = laneIdx < MaxNTopk ? __popc(validRouteMask & ((1u << laneIdx) - 1u)) : 0;
}

template <CombineMode Mode, int Hidden, DispatchDataType DispatchType, int StageSlots, bool Sliced = false>
MSCCLPP_DEVICE_INLINE void loadIntraDomainTokens(int ownerRank, const IntraDomainRoute& laneRoute, int laneIdx,
                                                 bool active, int stageIdx, int nStagedTokens, const void* expertOutput,
                                                 const Workload& workload, const TransportView& transport,
                                                 const WorkspaceView& workspace, uint32_t flag,
                                                 const HierarchicalCombineGroup<StageSlots>& group,
                                                 bool skipReadyPoll = false, size_t sliceByteOffset = 0,
                                                 size_t sliceBytes = static_cast<size_t>(Hidden) *
                                                                     sizeof(DispatchElementType<DispatchType>)) {
  constexpr bool IsDirectSend = Mode == CombineMode::DIRECT_SEND;
  constexpr size_t HiddenBytes = static_cast<size_t>(Hidden) * sizeof(DispatchElementType<DispatchType>);
  const size_t copyOffset = Sliced ? sliceByteOffset : 0;
  const size_t copyBytes = Sliced ? sliceBytes : HiddenBytes;
  const bool inRound = active && stageIdx >= 0 && stageIdx < StageSlots;
  if (inRound) {
    if constexpr (IsDirectSend) group.control.routeWeights[stageIdx] = laneRoute.weight;
  }
  if (laneIdx == 0 && nStagedTokens > 0) {
    group.control.barrier.arriveAndExpect(static_cast<uint32_t>(nStagedTokens * copyBytes));
  }
  __syncwarp();
  if (nStagedTokens == 0) return;

  if (skipReadyPoll) {
    if (inRound) {
      EP_DEVICE_ASSERT(laneRoute.slotIdx >= 0 && laneRoute.slotIdx < workload.maxTokensPerRank_);
      const auto* peerOutput =
          static_cast<const uint8_t*>(transport.mappedBuffer(const_cast<void*>(expertOutput), laneRoute.peerRank));
      const size_t sourceTokenIdx = static_cast<size_t>(ownerRank) * workload.maxTokensPerRank_ + laneRoute.slotIdx;
      const size_t inputTokenIdx = IsDirectSend ? sourceTokenIdx * workload.numTopk_ + laneIdx : sourceTokenIdx;
      mscclpp::bulkLoad(group.sharedTokens + static_cast<size_t>(stageIdx) * copyBytes,
                        peerOutput + inputTokenIdx * HiddenBytes + copyOffset, static_cast<uint32_t>(copyBytes),
                        group.control.barrier);
    }
  } else {
    bool pending = inRound;
    while (__any_sync(0xffffffffu, pending)) {
      bool progressed = false;
      if (pending && pollEqual<mscclpp::scopeDevice>(workspace.combineRankReadyFlags_ + laneRoute.peerRank, flag)) {
        EP_DEVICE_ASSERT(laneRoute.slotIdx >= 0 && laneRoute.slotIdx < workload.maxTokensPerRank_);
        const auto* peerOutput =
            static_cast<const uint8_t*>(transport.mappedBuffer(const_cast<void*>(expertOutput), laneRoute.peerRank));
        const size_t sourceTokenIdx = static_cast<size_t>(ownerRank) * workload.maxTokensPerRank_ + laneRoute.slotIdx;
        const size_t inputTokenIdx = IsDirectSend ? sourceTokenIdx * workload.numTopk_ + laneIdx : sourceTokenIdx;
        mscclpp::bulkLoad(group.sharedTokens + static_cast<size_t>(stageIdx) * copyBytes,
                          peerOutput + inputTokenIdx * HiddenBytes + copyOffset, static_cast<uint32_t>(copyBytes),
                          group.control.barrier);
        pending = false;
        progressed = true;
      }
      if (!__any_sync(0xffffffffu, progressed)) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(32);
#endif
      }
    }
  }
  if (laneIdx == 0) {
    group.control.barrier.wait(group.phase);
    mscclpp::bulkFence();
  }
  __syncwarp();
}

// Gather intra-domain expert outputs over TMA in StageSlots-sized rounds and accumulate FP32 into tokenSum.
template <CombineMode Mode, int Hidden, DispatchDataType DispatchType, int MaxNTopk, int StageSlots,
          bool Sliced = false, typename OnLastLoadFn>
MSCCLPP_DEVICE_INLINE void reduceIntraDomainToken(
    mscclpp::f32x8 (&tokenSum)[configCellDiv(Hidden / mscclpp::f32x8::Size, HierarchicalCombineGroupThreads)],
    int ownerRank, const IntraDomainRoute& laneRoute, const void* expertOutput, const Workload& workload,
    const TransportView& transport, const WorkspaceView& workspace, uint32_t flag, float dequantScale,
    const HierarchicalCombineGroup<StageSlots>& group, OnLastLoadFn&& onLastLoad, bool skipReadyPoll = false,
    int vecBegin = 0, int vecCount = Hidden / mscclpp::f32x8::Size) {
  constexpr int NHiddenVectors = Hidden / mscclpp::f32x8::Size;
  constexpr int MaxVectorsPerThread = configCellDiv(NHiddenVectors, HierarchicalCombineGroupThreads);
  constexpr int MaxRounds = configCellDiv(MaxNTopk, StageSlots);
  constexpr size_t ElemVecBytes = static_cast<size_t>(mscclpp::f32x8::Size) * sizeof(DispatchElementType<DispatchType>);
  constexpr size_t HiddenBytes = static_cast<size_t>(Hidden) * sizeof(DispatchElementType<DispatchType>);
  const size_t sliceByteOffset = Sliced ? static_cast<size_t>(vecBegin) * ElemVecBytes : 0;
  const size_t sliceBytes = Sliced ? static_cast<size_t>(vecCount) * ElemVecBytes : HiddenBytes;
  const int activeVecCount = Sliced ? vecCount : NHiddenVectors;
  const int laneIdx = getLaneId();

  bool active = false;
  int nRoutes = 0;
  int compactIdx = 0;
  int nRounds = 1;
  if (group.warpIdx == 0) {
    compactIntraDomainRoute<Mode, MaxNTopk>(laneRoute, transport, laneIdx, active, compactIdx, nRoutes);
    nRounds = max(1, configCellDiv(nRoutes, StageSlots));
    if (laneIdx == 0) group.control.nRoutes = nRoutes;
  }
  if (!Sliced || group.threadIdx < activeVecCount) {
    zeroVectors(tokenSum);
  }

  for (int roundIdx = 0; roundIdx < MaxRounds; ++roundIdx) {
    const int routeBegin = roundIdx * StageSlots;
    if (group.warpIdx == 0) {
      const int nStagedTokens = min(StageSlots, max(0, nRoutes - routeBegin));
      loadIntraDomainTokens<Mode, Hidden, DispatchType, StageSlots, Sliced>(
          ownerRank, laneRoute, laneIdx, active, compactIdx - routeBegin, nStagedTokens, expertOutput, workload,
          transport, workspace, flag, group, skipReadyPoll, sliceByteOffset, sliceBytes);
      if (laneIdx == 0 && roundIdx + 1 == nRounds) onLastLoad();
    }
    group.sync();

    const int totalRoutes = group.control.nRoutes;
    const int nStagedTokens = min(StageSlots, max(0, totalRoutes - routeBegin));
    if (nStagedTokens > 0 && (!Sliced || group.threadIdx < activeVecCount)) {
#pragma unroll
      for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
        const int vectorIdx = group.threadIdx + stepIdx * HierarchicalCombineGroupThreads;
        if (vectorIdx < activeVecCount) {
          accumulateHierarchicalVector<Mode, Hidden, DispatchType, StageSlots>(
              tokenSum[stepIdx], vectorIdx, group.sharedTokens, group.control.routeWeights, nStagedTokens, dequantScale,
              sliceBytes);
        }
      }
    }
    if constexpr (MaxRounds > 1) {
      if (routeBegin + StageSlots >= totalRoutes) break;
      group.sync();
    }
  }
}

// Gateway path: reduce local-domain contributions for a paired remote token (or a disjoint hidden slice
// when Sliced == true) and write directly into combineSendBuffer_.
template <CombineMode Mode, int Hidden, DispatchDataType DispatchType, int MaxNTopk, int StageSlots,
          bool Sliced = false, typename LoadReadyFn>
MSCCLPP_DEVICE_INLINE void combineGatewayToken(void* dst, const void* expertOutput, int tokenIdx,
                                               const Workload& workload, const DeviceContext* context,
                                               const TransportView& transport, const Gateway& gateway,
                                               const WorkspaceView& workspace, uint32_t flag, float dequantScale,
                                               const HierarchicalCombineGroup<StageSlots>& group,
                                               LoadReadyFn&& loadReady, bool skipReadyPoll = false, int vecBegin = 0,
                                               int vecCount = Hidden / mscclpp::f32x8::Size) {
  constexpr int NHiddenVectors = Hidden / mscclpp::f32x8::Size;
  constexpr int MaxVectorsPerThread = configCellDiv(NHiddenVectors, HierarchicalCombineGroupThreads);
  const int activeVecCount = Sliced ? vecCount : NHiddenVectors;
  const int baseVec = Sliced ? vecBegin : 0;
  const IntraDomainRoute laneRoute =
      group.warpIdx == 0 ? resolveGatewayRoute<Mode>(tokenIdx, getLaneId(), workload, context) : IntraDomainRoute{};
  mscclpp::f32x8 tokenSum[MaxVectorsPerThread];
  reduceIntraDomainToken<Mode, Hidden, DispatchType, MaxNTopk, StageSlots, Sliced>(
      tokenSum, gateway.peerRank(), laneRoute, expertOutput, workload, transport, workspace, flag, dequantScale, group,
      loadReady, skipReadyPoll, vecBegin, vecCount);

  if (!Sliced || group.threadIdx < activeVecCount) {
    const bool bf16InterDomain = useBf16InterDomainCombine(context->hierarchicalCtx_);
#pragma unroll
    for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
      const int localVecIdx = group.threadIdx + stepIdx * HierarchicalCombineGroupThreads;
      if (localVecIdx < activeVecCount) {
        const int globalVecIdx = baseVec + localVecIdx;
        if (bf16InterDomain) {
          const mscclpp::bf16x8 packed = mscclpp::to<mscclpp::bf16x8>(tokenSum[stepIdx]);
#if defined(MSCCLPP_DEVICE_CUDA)
          const uint4 raw = *reinterpret_cast<const uint4*>(&packed);
          asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                       :
                       : "l"(static_cast<mscclpp::bf16x8*>(dst) + globalVecIdx), "r"(raw.x), "r"(raw.y), "r"(raw.z),
                         "r"(raw.w)
                       : "memory");
#else
          static_cast<mscclpp::bf16x8*>(dst)[globalVecIdx] = packed;
#endif
        } else {
          static_cast<mscclpp::f32x8*>(dst)[globalVecIdx] = tokenSum[stepIdx];
        }
      }
    }
  }
}

// Fused EPC-C-EX16 gateway path: reduce local-domain contributions and encode directly from registers into
// QP q's contiguous sub-frame in combineSendBuffer_ without extra kernel launches or HBM roundtrips.
// Kept __noinline__ so EX16 encoder registers do not inflate the raw BF16/FP32 streaming combine fast path.
template <CombineMode Mode, int Hidden, DispatchDataType DispatchType, int MaxNTopk, int StageSlots>
static __device__ __noinline__ void combineGatewayCodecToken(
    uint8_t* qpFrameBase, uint32_t* qpPayloadCursor, const void* expertOutput, int globalTokenIdx, int localTokenIdx,
    int qpTokenCount, size_t sharedTokensBytes, const Workload& workload, const DeviceContext* context,
    const TransportView& transport, const Gateway& gateway, const WorkspaceView& workspace, uint32_t flag,
    float dequantScale, const HierarchicalCombineGroup<StageSlots>& group) {
  constexpr int NHiddenVectors = Hidden / mscclpp::f32x8::Size;
  constexpr int MaxVectorsPerThread = configCellDiv(NHiddenVectors, HierarchicalCombineGroupThreads);
  const IntraDomainRoute laneRoute = group.warpIdx == 0
                                         ? resolveGatewayRoute<Mode>(globalTokenIdx, getLaneId(), workload, context)
                                         : IntraDomainRoute{};
  mscclpp::f32x8 tokenSum[MaxVectorsPerThread];
  reduceIntraDomainToken<Mode, Hidden, DispatchType, MaxNTopk>(tokenSum, gateway.peerRank(), laneRoute, expertOutput,
                                                               workload, transport, workspace, flag, dequantScale,
                                                               group, [] {});
  group.sync();
  codec::epccFusedEncodeTokenCta<Hidden, HierarchicalCombineGroupThreads, MaxVectorsPerThread>(
      tokenSum, group.sharedTokens, sharedTokensBytes, qpFrameBase, qpPayloadCursor,
      static_cast<uint32_t>(localTokenIdx), static_cast<uint32_t>(qpTokenCount), group.threadIdx,
      [&] { group.sync(); });
}

// Fused EPC-C-EX16 finalize path: decode remote FP32 partial from its owning QP sub-frame directly in-register
// and add to local tokenSum.
template <int Hidden, int MaxVectorsPerThread, int StageSlots>
MSCCLPP_DEVICE_INLINE void combineStoreFinalCodecToken(void* output,
                                                       const mscclpp::f32x8 (&tokenSum)[MaxVectorsPerThread],
                                                       int tokenIdx, int remoteTokenIdx, int nExpectedRecvTokens,
                                                       uint32_t flag, const DeviceContext* context,
                                                       const HierarchicalCombineGroup<StageSlots>& group) {
  constexpr int NHiddenVectors = Hidden / mscclpp::f32x8::Size;
  constexpr int NPairsPerVector = mscclpp::f32x8::Size / mscclpp::f32x2::Size;
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  const int nQps = hierarchicalCtx.portChannelCtx_->numQpsPerPeer;
  const size_t rawTokenBytes = static_cast<size_t>(Hidden) * sizeof(float);
  const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(nExpectedRecvTokens) * rawTokenBytes, nQps);
  const int q = mrcTokenQp(remoteTokenIdx, nExpectedRecvTokens, recvQps);
  const MrcTokenSlice qpSlice = computeMrcTokenSlice(nExpectedRecvTokens, q, recvQps);
  const MrcTokenSlice sub0 = computeMrcSubWaveSlice(qpSlice, 0, MrcCombineStreamSubWaves);
  const int subWave = (remoteTokenIdx < sub0.offset + sub0.count) ? 0 : 1;
  const int localRemoteIdx =
      (subWave == 0) ? (remoteTokenIdx - sub0.offset) : (remoteTokenIdx - (sub0.offset + sub0.count));
  const int subSlot = q * MrcCombineStreamSubWaves + subWave;
  const auto* frameBase = static_cast<const uint8_t*>(hierarchicalCtx.combineRecvBuffer_) +
                          static_cast<size_t>(subSlot) * static_cast<size_t>(hierarchicalCtx.combineCodecFrameCap_);
  const auto* hdr = reinterpret_cast<const codec::EpccFusedHeader*>(frameBase);
  if (group.threadIdx == 0) {
    EP_DEVICE_ASSERT(codec::validateEpccFusedHeader(
                         *hdr, static_cast<uint64_t>(flag), static_cast<uint32_t>(hierarchicalCtx.gatewayRank_),
                         static_cast<uint32_t>(context->rank_), static_cast<uint32_t>(Hidden),
                         static_cast<uint32_t>(hierarchicalCtx.maxTokensPerRank_),
                         hierarchicalCtx.combineCodecFrameCap_) == codec::EpccStatus::Ok);
    EP_DEVICE_ASSERT(localRemoteIdx >= 0 && static_cast<uint32_t>(localRemoteIdx) < hdr->nTokens);
  }
  const auto* dir = reinterpret_cast<const codec::EpccFusedDirEntry*>(frameBase + hdr->dirOffset);
  const uint8_t* payBase = frameBase + hdr->payloadOffset;
  const codec::EpccFusedDirEntry entry = dir[localRemoteIdx];
  const codec::EpccTokenMode mode = codec::epccDirMode(entry.desc);
  const uint32_t lenBytes = codec::epccDirBytes(entry.desc);
  auto* tokenOutput = static_cast<mscclpp::bf16x8*>(output) + static_cast<size_t>(tokenIdx) * NHiddenVectors;

  if (mode == codec::EpccTokenMode::Zero) {
#pragma unroll
    for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
      const int vectorIdx = group.threadIdx + stepIdx * HierarchicalCombineGroupThreads;
      if (vectorIdx < NHiddenVectors) tokenOutput[vectorIdx] = mscclpp::to<mscclpp::bf16x8>(tokenSum[stepIdx]);
    }
    return;
  }

  if (mode == codec::EpccTokenMode::Const) {
    const float c = __uint_as_float(entry.offsetOrVal);
    const float2 cFloat2 = make_float2(c, c);
    const mscclpp::f32x2 cPair = *reinterpret_cast<const mscclpp::f32x2*>(&cFloat2);
#pragma unroll
    for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
      const int vectorIdx = group.threadIdx + stepIdx * HierarchicalCombineGroupThreads;
      if (vectorIdx < NHiddenVectors) {
        mscclpp::f32x8 sum = tokenSum[stepIdx];
        auto* sumPairs = reinterpret_cast<mscclpp::f32x2*>(&sum);
#pragma unroll
        for (int pairIdx = 0; pairIdx < NPairsPerVector; ++pairIdx) {
          sumPairs[pairIdx] = sumPairs[pairIdx] + cPair;
        }
        tokenOutput[vectorIdx] = mscclpp::to<mscclpp::bf16x8>(sum);
      }
    }
    return;
  }

  if (mode == codec::EpccTokenMode::Bf16Exact) {
    const auto* src4 = reinterpret_cast<const uint4*>(payBase + entry.offsetOrVal);
#pragma unroll
    for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
      const int vectorIdx = group.threadIdx + stepIdx * HierarchicalCombineGroupThreads;
      if (vectorIdx < NHiddenVectors) {
        const uint4 p = src4[vectorIdx];
        const uint32_t words[8] = {p.x << 16u, p.x & 0xFFFF0000u, p.y << 16u, p.y & 0xFFFF0000u,
                                   p.z << 16u, p.z & 0xFFFF0000u, p.w << 16u, p.w & 0xFFFF0000u};
        mscclpp::f32x8 sum = tokenSum[stepIdx];
        auto* sumPairs = reinterpret_cast<mscclpp::f32x2*>(&sum);
        const auto* partialPairs = reinterpret_cast<const mscclpp::f32x2*>(words);
#pragma unroll
        for (int pairIdx = 0; pairIdx < NPairsPerVector; ++pairIdx) {
          sumPairs[pairIdx] = sumPairs[pairIdx] + partialPairs[pairIdx];
        }
        tokenOutput[vectorIdx] = mscclpp::to<mscclpp::bf16x8>(sum);
      }
    }
    return;
  }

  if (mode == codec::EpccTokenMode::Ex16) {
    const bool ok = codec::epccFusedDecodeVisitEx16Cta<Hidden, HierarchicalCombineGroupThreads, MaxVectorsPerThread>(
        payBase + entry.offsetOrVal, lenBytes, group.threadIdx, [&] { group.sync(); },
        [&](int stepIdx, int vectorIdx, const uint32_t(&words)[8]) {
          mscclpp::f32x8 sum = tokenSum[stepIdx];
          auto* sumPairs = reinterpret_cast<mscclpp::f32x2*>(&sum);
          const auto* partialPairs = reinterpret_cast<const mscclpp::f32x2*>(words);
#pragma unroll
          for (int pairIdx = 0; pairIdx < NPairsPerVector; ++pairIdx) {
            sumPairs[pairIdx] = sumPairs[pairIdx] + partialPairs[pairIdx];
          }
          tokenOutput[vectorIdx] = mscclpp::to<mscclpp::bf16x8>(sum);
        });
    EP_DEVICE_ASSERT(ok);
    return;
  }

  if (mode == codec::EpccTokenMode::Rle) {
    group.sync();
    const bool ok = codec::epccFusedDecodeRleToSmem<Hidden, HierarchicalCombineGroupThreads>(
        payBase + entry.offsetOrVal, lenBytes, reinterpret_cast<uint32_t*>(group.sharedTokens), group.threadIdx,
        [&] { group.sync(); });
    EP_DEVICE_ASSERT(ok);
    const auto* smemVec = reinterpret_cast<const mscclpp::f32x8*>(group.sharedTokens);
#pragma unroll
    for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
      const int vectorIdx = group.threadIdx + stepIdx * HierarchicalCombineGroupThreads;
      if (vectorIdx < NHiddenVectors) {
        mscclpp::f32x8 sum = tokenSum[stepIdx];
        const mscclpp::f32x8 partial = smemVec[vectorIdx];
        auto* sumPairs = reinterpret_cast<mscclpp::f32x2*>(&sum);
        const auto* partialPairs = reinterpret_cast<const mscclpp::f32x2*>(&partial);
#pragma unroll
        for (int pairIdx = 0; pairIdx < NPairsPerVector; ++pairIdx) {
          sumPairs[pairIdx] = sumPairs[pairIdx] + partialPairs[pairIdx];
        }
        tokenOutput[vectorIdx] = mscclpp::to<mscclpp::bf16x8>(sum);
      }
    }
    return;
  }

  // Mode::Dense bit-exact fallback (16-byte aligned per EpccAlignBytes).
  const auto* denseVec4 = reinterpret_cast<const uint4*>(payBase + entry.offsetOrVal);
#pragma unroll
  for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
    const int vectorIdx = group.threadIdx + stepIdx * HierarchicalCombineGroupThreads;
    if (vectorIdx < NHiddenVectors) {
      mscclpp::f32x8 sum = tokenSum[stepIdx];
      mscclpp::f32x8 partial;
      auto* partialVec4 = reinterpret_cast<uint4*>(&partial);
      partialVec4[0] = denseVec4[vectorIdx * 2];
      partialVec4[1] = denseVec4[vectorIdx * 2 + 1];
      auto* sumPairs = reinterpret_cast<mscclpp::f32x2*>(&sum);
      const auto* partialPairs = reinterpret_cast<const mscclpp::f32x2*>(&partial);
#pragma unroll
      for (int pairIdx = 0; pairIdx < NPairsPerVector; ++pairIdx) {
        sumPairs[pairIdx] = sumPairs[pairIdx] + partialPairs[pairIdx];
      }
      tokenOutput[vectorIdx] = mscclpp::to<mscclpp::bf16x8>(sum);
    }
  }
}

// Local path: reduce own intra-domain contributions; overlap in-flight remote RDMA partials across multiple tokens.
template <CombineMode Mode, int Hidden, DispatchDataType DispatchType, int MaxNTopk, int StageSlots>
MSCCLPP_DEVICE_INLINE void combineLocalTokens(void* output, const void* expertOutput, const int64_t* topkIndices,
                                              const float* topkWeights, const Workload& workload,
                                              const DeviceContext* context, const TransportView& transport,
                                              const Gateway& gateway, const WorkspaceView& workspace, uint32_t flag,
                                              float dequantScale, const HierarchicalCombineGroup<StageSlots>& group,
                                              int localWorkerIdx, int nLocalWorkers) {
  constexpr int NHiddenVectors = Hidden / mscclpp::f32x8::Size;
  constexpr int MaxVectorsPerThread = configCellDiv(NHiddenVectors, HierarchicalCombineGroupThreads);
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  const int nExpectedRecvTokens = hierarchicalCtx.dispatchScratch_->nExpectedCombineRecvTokens;
  const int laneIdx = getLaneId();

  auto flushPending = [&] {
    const int nPending = group.control.nPendingTokens;
    for (int idx = 0; idx < nPending; ++idx) {
      combineFinalize<Hidden>(output, group.control.pendingTokens[idx], context, gateway, group);
    }
    if (nPending > 0 && group.threadIdx == 0) group.control.nPendingTokens = 0;
  };

  for (int tokenIdx = localWorkerIdx; tokenIdx < workload.numTokens_; tokenIdx += nLocalWorkers) {
    const bool hasNextToken = tokenIdx + nLocalWorkers < workload.numTokens_;
    const bool overlapRemote = hasNextToken || group.control.nPendingTokens > 0;
    const IntraDomainRoute laneRoute =
        group.warpIdx == 0
            ? resolveLocalRoute<Mode>(tokenIdx, laneIdx, topkIndices, topkWeights, workload, context, workspace)
            : IntraDomainRoute{};
    mscclpp::f32x8 tokenSum[MaxVectorsPerThread];
    reduceIntraDomainToken<Mode, Hidden, DispatchType, MaxNTopk>(
        tokenSum, context->rank_, laneRoute, expertOutput, workload, transport, workspace, flag, dequantScale, group,
        [&] {
          if (overlapRemote) {
            const int remoteTokenIdx = hierarchicalCtx.combineRemoteTokenIndices_[tokenIdx];
            group.control.interDomainTokenReady =
                remoteTokenIdx < 0 || pollCombineRemoteToken(context, gateway, remoteTokenIdx, nExpectedRecvTokens);
          }
        });

    if (overlapRemote && !group.control.interDomainTokenReady) {
      // Remote RDMA partial is still in flight; stash local FP32 sum so earlier pending tokens or the next local token
      // can proceed without blocking on this RDMA chunk.
      auto* localScratch = reinterpret_cast<mscclpp::f32x8*>(hierarchicalCtx.combineLocalBuffer_ +
                                                             static_cast<size_t>(tokenIdx) * Hidden);
#pragma unroll
      for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
        const int vectorIdx = group.threadIdx + stepIdx * HierarchicalCombineGroupThreads;
        if (vectorIdx < NHiddenVectors) localScratch[vectorIdx] = tokenSum[stepIdx];
      }
      if (group.threadIdx == 0) group.control.pendingTokens[group.control.nPendingTokens++] = tokenIdx;
      group.sync();
      if (group.control.nPendingTokens == HierarchicalCombineMaxPendingTokens) {
        flushPending();
        group.sync();
      }
      continue;
    }

    const int remoteTokenIdx = hierarchicalCtx.combineRemoteTokenIndices_[tokenIdx];
    if (!overlapRemote && remoteTokenIdx >= 0) {
      if (group.threadIdx == 0) waitCombineRemoteToken(context, gateway, remoteTokenIdx, nExpectedRecvTokens);
      group.sync();
    }
#pragma unroll
    for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
      const int vectorIdx = group.threadIdx + stepIdx * HierarchicalCombineGroupThreads;
      if (vectorIdx < NHiddenVectors) {
        combineStoreFinalVector<Hidden>(output, tokenSum[stepIdx], tokenIdx, remoteTokenIdx, vectorIdx, context);
      }
    }
    if (hasNextToken) group.sync();
  }
  flushPending();
}

MSCCLPP_DEVICE_INLINE void combineControl(const DeviceContext* context, const TransportView& transport,
                                          const WorkspaceView& workspace, uint32_t flag, bool streamMode = false) {
  const int peerIdx = threadIdx.x;
  const int nRanks = context->numRanks_;
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  if (peerIdx < nRanks && transport.isIntraDomainPeer(peerIdx)) {
    if (!transport.isSelf(peerIdx)) {
      transport.baseMemoryChannels_[peerIdx].signal();
      transport.baseMemoryChannels_[peerIdx].wait(-1);
    }
    mscclpp::atomicStore<uint32_t, mscclpp::scopeDevice>(workspace.combineRankReadyFlags_ + peerIdx, flag,
                                                         mscclpp::memoryOrderRelease);
  }
  // Combine resets the dispatch send counters and waits for the peer to finish forwarding this round.
  for (int idx = threadIdx.x; idx < nRanks; idx += blockDim.x) {
    workspace.dispatchRankPayloadSlots_[idx] = 0;
    workspace.dispatchRankPayloadCompletions_[idx] = 0;
  }
  if (threadIdx.x == 0) {
    const int rawRemoteTokens = hierarchicalCtx.dispatchScratch_->nRemoteTokens;
    hierarchicalCtx.dispatchScratch_->nExpectedCombineRecvTokens =
        rawRemoteTokens < 0 ? 0
                            : (rawRemoteTokens > hierarchicalCtx.maxTokensPerRank_ ? hierarchicalCtx.maxTokensPerRank_
                                                                                   : rawRemoteTokens);
    hierarchicalCtx.dispatchScratch_->nCompletedProducers = 0;
    hierarchicalCtx.dispatchScratch_->nCompletedForwarders = 0;
    hierarchicalCtx.dispatchScratch_->forwardComplete = 0;
    if (!streamMode) {
      hierarchicalCtx.dispatchScratch_->nRemoteTokens = 0;
      hierarchicalCtx.dispatchScratch_->nCompletedCombineFinalizers = 0;
    }
  }
  const Gateway dispatchGateway(
      transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_, 0, hierarchicalCtx.dispatchSendBuffer_,
      hierarchicalCtx.dispatchRecvBuffer_, hierarchicalCtx.dispatchControl_->qpSignals,
      hierarchicalCtx.dispatchScratch_->chunkReadySignals, &hierarchicalCtx.dispatchControl_->completionSignal);
  dispatchGateway.reset<Gateway::Scope::ThreadGroup>(hierarchicalCtx.maxTokensPerRank_, static_cast<int>(threadIdx.x),
                                                     static_cast<int>(blockDim.x), /*resetRecv=*/false);
  if (threadIdx.x == 0 && !hierarchicalCtx.mrc_) dispatchGateway.waitForwardComplete();
}

#endif

template <CombineMode Mode, int Hidden, DispatchDataType DispatchType, int ScaleBlockSize, DispatchLayout Layout,
          int MaxNTopk>
__global__ __launch_bounds__(CombineNThreads, 1) void hierarchicalCombineKernel(
    void* output, const void* expertOutput, const int64_t* topkIndices, const float* topkWeights, const int* srcInfo,
    const int64_t* layoutRange, Workload workload, void* combineRecvBuffer, const void* dispatchRecvBuffer,
    const DeviceContext* context) {
#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && MSCCLPP_BULK_AVAILABLE
  if constexpr (Layout == DispatchLayout::RANK_MAJOR &&
                (DispatchType == DispatchDataType::BF16 || DispatchType == DispatchDataType::FP8_E4M3_STATIC)) {
    extern __shared__ __align__(128) uint8_t sharedMemory[];
    const TransportView transport(context);
    const auto& hierarchicalCtx = context->hierarchicalCtx_;
    const size_t wireElemBytes = useBf16InterDomainCombine(hierarchicalCtx) ? sizeof(Bf16) : sizeof(float);
    Gateway gateway(transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_,
                    static_cast<size_t>(Hidden) * wireElemBytes, hierarchicalCtx.combineSendBuffer_,
                    hierarchicalCtx.combineRecvBuffer_, hierarchicalCtx.combineControl_->qpSignals,
                    hierarchicalCtx.combineChunkReady_, nullptr, hierarchicalCtx.combineChunkLoadReady_);
    const WorkspaceView workspace(context->workspace_, context->numRanks_, workload.numExperts_);
    const uint32_t flag = getDispatchFlag(workspace);
    constexpr int StageSlots = hierarchicalCombineGroupStageSlots<Hidden, DispatchType, MaxNTopk>();
    constexpr size_t TokensBytes = static_cast<size_t>(StageSlots) * Hidden * sizeof(DispatchElementType<DispatchType>);
    constexpr size_t GroupSharedBytes = hierarchicalCombineGroupSharedBytesForSlots<Hidden, DispatchType, StageSlots>();
    const int warpIdx = static_cast<int>(threadIdx.x) / WARP_SIZE;
    const int groupIdx = warpIdx / HierarchicalCombineGroupWarps;
    const int groupWarpIdx = warpIdx % HierarchicalCombineGroupWarps;
    const int warpGroupThreadIdx = groupWarpIdx * WARP_SIZE + getLaneId();
    // Named barrier 0 is reserved for CTA-wide __syncthreads().
    const int warpGroupBarrierId = groupIdx + 1;
    uint8_t* groupShared = sharedMemory + static_cast<size_t>(groupIdx) * GroupSharedBytes;
    auto& groupControl = *reinterpret_cast<HierarchicalCombineGroupControl<StageSlots>*>(groupShared + TokensBytes);
    const float dequantScale = DispatchType == DispatchDataType::FP8_E4M3_STATIC ? 1.0f / workload.combineScale_ : 1.0f;
    uint32_t phase = 0;
    const HierarchicalCombineGroup<StageSlots> group{groupShared,  groupControl,       phase,
                                                     groupWarpIdx, warpGroupThreadIdx, warpGroupBarrierId};

#if defined(MSCCLPP_GPUNETIO_SDK)
    if (hierarchicalCtx.mrc_ && workload.gatewayStage_ == 2 && blockIdx.x == 0) {
      exchangeMrcCombineGatewayDirect(context);
      return;
    }
#endif
    if (group.threadIdx == 0) {
      group.control.barrier.init();
      group.control.nPendingTokens = 0;
      group.control.interDomainTokenReady = false;
    }
    group.sync();

#if defined(MSCCLPP_GPUNETIO_SDK)
    if (hierarchicalCtx.mrc_) {
      switch (workload.gatewayStage_) {
        case 0:
          combineControl(context, transport, workspace, flag);
          break;
        case 1: {
          const GatewayWorker worker(static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x), groupIdx,
                                     HierarchicalCombineNWarpGroups);
          // No concurrent exchange/local work needs priority; retain old pacing only for the one-CTA fallback.
          gateway.reduce<Gateway::Scope::ThreadGroup>(
              worker.first, worker.stride, *hierarchicalCtx.nIncomingTokens_, group.threadIdx,
              HierarchicalCombineGroupThreads, [&] { group.sync(); },
              [&](uint8_t* dst, int idx, auto&& markLoadReady) {
                combineGatewayToken<Mode, Hidden, DispatchType, MaxNTopk>(dst, expertOutput, idx, workload, context,
                                                                          transport, gateway, workspace, flag,
                                                                          dequantScale, group, markLoadReady);
              },
              /*paceLoads=*/gridDim.x == 1);
          break;
        }
        case 2: {
          // Co-resident fused combine: CTA 0 runs RDMA exchange while CTAs 1..gridDim.x-1
          // overlap intra-domain local reductions and wait on qpSignals only at finalize.
          const GatewayWorker worker(static_cast<int>(blockIdx.x) - 1, static_cast<int>(gridDim.x) - 1, groupIdx,
                                     HierarchicalCombineNWarpGroups);
          combineLocalTokens<Mode, Hidden, DispatchType, MaxNTopk>(
              output, expertOutput, topkIndices, topkWeights, workload, context, transport, gateway, workspace, flag,
              dequantScale, group, worker.first, worker.stride);
          break;
        }
        case 3: {
          const GatewayWorker worker(static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x), groupIdx,
                                     HierarchicalCombineNWarpGroups);
          combineLocalTokens<Mode, Hidden, DispatchType, MaxNTopk>(
              output, expertOutput, topkIndices, topkWeights, workload, context, transport, gateway, workspace, flag,
              dequantScale, group, worker.first, worker.stride);
          break;
        }
        case GatewayStageCombineControlRemoteReduce: {
          if (gridDim.x == 1) {
            combineControl(context, transport, workspace, flag);
            __syncthreads();
            const GatewayWorker worker(0, 1, groupIdx, HierarchicalCombineNWarpGroups);
            gateway.reduce<Gateway::Scope::ThreadGroup>(
                worker.first, worker.stride, *hierarchicalCtx.nIncomingTokens_, group.threadIdx,
                HierarchicalCombineGroupThreads, [&] { group.sync(); },
                [&](uint8_t* dst, int idx, auto&& markLoadReady) {
                  combineGatewayToken<Mode, Hidden, DispatchType, MaxNTopk>(dst, expertOutput, idx, workload, context,
                                                                            transport, gateway, workspace, flag,
                                                                            dequantScale, group, markLoadReady);
                },
                /*paceLoads=*/true);
          } else if (blockIdx.x == 0) {
            combineControl(context, transport, workspace, flag);
          } else {
            const int nRemoteBlocks = static_cast<int>(gridDim.x) - 1;
            const GatewayWorker worker(static_cast<int>(blockIdx.x) - 1, nRemoteBlocks, groupIdx,
                                       HierarchicalCombineNWarpGroups);
            gateway.reduce<Gateway::Scope::ThreadGroup>(
                worker.first, worker.stride, *hierarchicalCtx.nIncomingTokens_, group.threadIdx,
                HierarchicalCombineGroupThreads, [&] { group.sync(); },
                [&](uint8_t* dst, int idx, auto&& markLoadReady) {
                  combineGatewayToken<Mode, Hidden, DispatchType, MaxNTopk>(dst, expertOutput, idx, workload, context,
                                                                            transport, gateway, workspace, flag,
                                                                            dequantScale, group, markLoadReady);
                },
                /*paceLoads=*/nRemoteBlocks == 1);
          }
          break;
        }
        default:
          EP_DEVICE_ASSERT(false);
      }
      __syncthreads();
      if (group.threadIdx == 0) group.control.barrier.invalidate();
      return;
    }
#endif
    if (blockIdx.x == 0) {
      combineControl(context, transport, workspace, flag);
      const int chanId = warpIdx - configCellDiv(context->numRanks_, WARP_SIZE);
      const int nQps = transport.portChannelCtx_->numQpsPerPeer;
      if (chanId >= 0 && chanId < nQps && getLaneId() == 0) {
        gateway.postChunks(chanId, *hierarchicalCtx.nIncomingTokens_, /*flushChannel=*/true);
      }
      __syncthreads();
    } else {
      // Reserve block 0 for control and QP posting; stripe each warp group across the remaining blocks first.
      const int nGatewayBlocks = static_cast<int>(gridDim.x) - 1;
      const int tokenIdx = groupIdx * nGatewayBlocks + (static_cast<int>(blockIdx.x) - 1);
      const int tokenStride = nGatewayBlocks * HierarchicalCombineNWarpGroups;
      gateway.reduce<Gateway::Scope::ThreadGroup>(
          tokenIdx, tokenStride, *hierarchicalCtx.nIncomingTokens_, group.threadIdx, HierarchicalCombineGroupThreads,
          [&] { group.sync(); },
          [&](uint8_t* dst, int idx, auto&& markLoadReady) {
            combineGatewayToken<Mode, Hidden, DispatchType, MaxNTopk>(dst, expertOutput, idx, workload, context,
                                                                      transport, gateway, workspace, flag, dequantScale,
                                                                      group, markLoadReady);
          });
    }

    // Assign local workers in reverse group/block order so small-T local work lands on idle groups/SMs first and
    // block 0 / gateway tail workers sit at the end of the range.
    const int nLocalBlocks = static_cast<int>(gridDim.x);
    const int nLocalWorkers = nLocalBlocks * HierarchicalCombineNWarpGroups;
    const int revBlockIdx = blockIdx.x == 0 ? nLocalBlocks - 1 : nLocalBlocks - 1 - static_cast<int>(blockIdx.x);
    const int localWorkerIdx = (HierarchicalCombineNWarpGroups - 1 - groupIdx) * nLocalBlocks + revBlockIdx;
    combineLocalTokens<Mode, Hidden, DispatchType, MaxNTopk>(output, expertOutput, topkIndices, topkWeights, workload,
                                                             context, transport, gateway, workspace, flag, dequantScale,
                                                             group, localWorkerIdx, nLocalWorkers);
    __syncthreads();
    if (group.threadIdx == 0) group.control.barrier.invalidate();
  }
#endif
}

template <CombineMode Mode, int Hidden, DispatchDataType DispatchType, int ScaleBlockSize, DispatchLayout Layout,
          int MaxNTopk>
__global__ __launch_bounds__(CombineSingleGroupNThreads, 1) void hierarchicalCombineKernelSingleGroup(
    void* output, const void* expertOutput, const int64_t* topkIndices, const float* topkWeights, const int* srcInfo,
    const int64_t* layoutRange, Workload workload, void* combineRecvBuffer, const void* dispatchRecvBuffer,
    const DeviceContext* context) {
#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && MSCCLPP_BULK_AVAILABLE && defined(MSCCLPP_GPUNETIO_SDK)
  if constexpr (Layout == DispatchLayout::RANK_MAJOR &&
                (DispatchType == DispatchDataType::BF16 || DispatchType == DispatchDataType::FP8_E4M3_STATIC)) {
    extern __shared__ __align__(128) uint8_t sharedMemory[];
    const TransportView transport(context);
    const auto& hierarchicalCtx = context->hierarchicalCtx_;
    const size_t wireElemBytes = useBf16InterDomainCombine(hierarchicalCtx) ? sizeof(Bf16) : sizeof(float);
    Gateway gateway(transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_,
                    static_cast<size_t>(Hidden) * wireElemBytes, hierarchicalCtx.combineSendBuffer_,
                    hierarchicalCtx.combineRecvBuffer_, hierarchicalCtx.combineControl_->qpSignals,
                    hierarchicalCtx.combineChunkReady_, nullptr, hierarchicalCtx.combineChunkLoadReady_);
    const WorkspaceView workspace(context->workspace_, context->numRanks_, workload.numExperts_);
    const uint32_t flag = getDispatchFlag(workspace);
    constexpr int StageSlots = hierarchicalCombineSingleGroupStageSlots<Hidden, DispatchType, MaxNTopk>();
    constexpr size_t TokensBytes = static_cast<size_t>(StageSlots) * Hidden * sizeof(DispatchElementType<DispatchType>);
    const int warpIdx = static_cast<int>(threadIdx.x) / WARP_SIZE;
    auto& groupControl = *reinterpret_cast<HierarchicalCombineGroupControl<StageSlots>*>(sharedMemory + TokensBytes);
    const float dequantScale = DispatchType == DispatchDataType::FP8_E4M3_STATIC ? 1.0f / workload.combineScale_ : 1.0f;
    uint32_t phase = 0;
    const HierarchicalCombineGroup<StageSlots> group{
        sharedMemory, groupControl, phase, warpIdx, static_cast<int>(threadIdx.x), 1};

    if (group.threadIdx == 0) {
      group.control.barrier.init();
      group.control.nPendingTokens = 0;
      group.control.interDomainTokenReady = false;
    }
    group.sync();

    switch (workload.gatewayStage_) {
      case GatewayStageCombineControlRemoteReduce: {
        const size_t tokenBytes = static_cast<size_t>(Hidden) * wireElemBytes;
        auto* sendBase = static_cast<uint8_t*>(hierarchicalCtx.combineSendBuffer_);
        if (gridDim.x == 1) {
          combineControl(context, transport, workspace, flag);
          __syncthreads();
          const int nIncoming = *hierarchicalCtx.nIncomingTokens_;
          for (int tokenIdx = 0; tokenIdx < nIncoming; ++tokenIdx) {
            combineGatewayToken<Mode, Hidden, DispatchType, MaxNTopk>(
                sendBase + static_cast<size_t>(tokenIdx) * tokenBytes, expertOutput, tokenIdx, workload, context,
                transport, gateway, workspace, flag, dequantScale, group, [] {});
            if (tokenIdx + 1 < nIncoming) group.sync();
          }
        } else if (blockIdx.x == 0) {
          combineControl(context, transport, workspace, flag);
        } else {
          const int nIncoming = *hierarchicalCtx.nIncomingTokens_;
          const int nRemoteBlocks = static_cast<int>(gridDim.x) - 1;
          for (int tokenIdx = static_cast<int>(blockIdx.x) - 1; tokenIdx < nIncoming; tokenIdx += nRemoteBlocks) {
            combineGatewayToken<Mode, Hidden, DispatchType, MaxNTopk>(
                sendBase + static_cast<size_t>(tokenIdx) * tokenBytes, expertOutput, tokenIdx, workload, context,
                transport, gateway, workspace, flag, dequantScale, group, [] {});
            if (tokenIdx + nRemoteBlocks < nIncoming) group.sync();
          }
        }
        __syncthreads();
        if (group.threadIdx == 0) group.control.barrier.invalidate();
        break;
      }
      case GatewayStageCombineLocalFinish:
      case GatewayStageCombineExchangeLocalFinish: {
        const bool directFused = (workload.gatewayStage_ == GatewayStageCombineExchangeLocalFinish);
        if (directFused && blockIdx.x == 0) {
          if (group.threadIdx == 0) group.control.barrier.invalidate();
          exchangeMrcCombineGatewayDirect(context);
        } else {
          constexpr int NHiddenVectors = Hidden / mscclpp::f32x8::Size;
          constexpr int MaxVectorsPerThread = configCellDiv(NHiddenVectors, CombineSingleGroupNThreads);
          const int laneIdx = getLaneId();
          const int nExpectedRecvTokens = hierarchicalCtx.dispatchScratch_->nExpectedCombineRecvTokens;
          const int workerIdx = directFused ? static_cast<int>(blockIdx.x) - 1 : static_cast<int>(blockIdx.x);
          const int nWorkers = directFused ? static_cast<int>(gridDim.x) - 1 : static_cast<int>(gridDim.x);
          for (int tokenIdx = workerIdx; tokenIdx < workload.numTokens_; tokenIdx += nWorkers) {
            const IntraDomainRoute laneRoute =
                group.warpIdx == 0
                    ? resolveLocalRoute<Mode>(tokenIdx, laneIdx, topkIndices, topkWeights, workload, context, workspace)
                    : IntraDomainRoute{};
            mscclpp::f32x8 tokenSum[MaxVectorsPerThread];
            reduceIntraDomainToken<Mode, Hidden, DispatchType, MaxNTopk>(
                tokenSum, context->rank_, laneRoute, expertOutput, workload, transport, workspace, flag, dequantScale,
                group, [] {}, /*skipReadyPoll=*/true);

            const int remoteTokenIdx = hierarchicalCtx.combineRemoteTokenIndices_[tokenIdx];
            if (remoteTokenIdx < 0) {
              auto* tokenOutput =
                  static_cast<mscclpp::bf16x8*>(output) + static_cast<size_t>(tokenIdx) * NHiddenVectors;
#pragma unroll
              for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
                const int vectorIdx = group.threadIdx + stepIdx * CombineSingleGroupNThreads;
                if (vectorIdx < NHiddenVectors)
                  tokenOutput[vectorIdx] = mscclpp::to<mscclpp::bf16x8>(tokenSum[stepIdx]);
              }
            } else {
              if (directFused) {
                if (group.threadIdx == 0) {
                  waitCombineRemoteToken(context, gateway, remoteTokenIdx, nExpectedRecvTokens);
                }
                group.sync();
              }
#pragma unroll
              for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
                const int vectorIdx = group.threadIdx + stepIdx * CombineSingleGroupNThreads;
                if (vectorIdx < NHiddenVectors) {
                  combineStoreFinalVector<Hidden>(output, tokenSum[stepIdx], tokenIdx, remoteTokenIdx, vectorIdx,
                                                  context);
                }
              }
            }
            if (tokenIdx + nWorkers < workload.numTokens_) group.sync();
          }
          __syncthreads();
          if (group.threadIdx == 0) group.control.barrier.invalidate();
        }
        __syncthreads();
        __shared__ bool isLastFinalizer;
        if (threadIdx.x == 0) {
          isLastFinalizer = mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(
                                &hierarchicalCtx.dispatchScratch_->nCompletedCombineFinalizers, 1,
                                mscclpp::memoryOrderAcqRel) == static_cast<int>(gridDim.x) - 1;
          if (isLastFinalizer) {
            hierarchicalCtx.dispatchScratch_->nCompletedCombineFinalizers = 0;
          }
        }
        __syncthreads();
        if (isLastFinalizer) {
          const int tid = static_cast<int>(threadIdx.x);
          const int nQps = transport.portChannelCtx_->numQpsPerPeer;
          if (tid < WARP_SIZE) {
            for (int peer = tid; peer < transport.numRanks_; peer += WARP_SIZE) {
              if (!transport.isSelf(peer) && transport.isIntraDomainPeer(peer)) {
                transport.baseMemoryChannels_[peer].signal();
              }
            }
            for (int peer = tid; peer < transport.numRanks_; peer += WARP_SIZE) {
              if (!transport.isSelf(peer) && transport.isIntraDomainPeer(peer)) {
                transport.baseMemoryChannels_[peer].wait();
              }
            }
          } else if (tid < 2 * WARP_SIZE) {
            // Overlap qpSignals reset and deferred SQ CQE flush on warp 1 concurrently with warp 0's IPC barrier.
            for (int q = tid - WARP_SIZE; q < nQps; q += WARP_SIZE) {
              hierarchicalCtx.combineControl_->qpSignals[q] = 0;
              if (hierarchicalCtx.mrcDirectExchange_) {
                transport.portChannelCtx_->mrcChannels[hierarchicalCtx.gatewayRank_ * nQps + q].flush();
              }
            }
          }
          if (hierarchicalCtx.mrcFinishRdmaBarrier_) {
            __syncthreads();
            if (threadIdx.x == 0) {
              auto channel = transport.portChannelCtx_
                                 ->mrcChannels[hierarchicalCtx.gatewayRank_ * transport.portChannelCtx_->numQpsPerPeer];
              channel.signal();
              channel.wait();
              channel.flush();
            }
          }
        }
        break;
      }
      default:
        EP_DEVICE_ASSERT(false);
    }
  }
#endif
}

// Single-kernel pipelined streaming Combine (MSCCLPP_EP_MRC_COMBINE_STREAM=1):
// CTA 0 runs intra-domain control and per-QP pipelined RDMA exchange (each QP fires as soon as
// its token slice is packed into combineSendBuffer_ and release-publishes qpSignals[q] immediately
// upon adapter.wait(q)). Worker CTAs 1..gridDim.x-1 pack remote-reduce tokens, release-signal
// combineQpReady[q], immediately transition to local-reduce + per-QP finalization, and the last
// finalizer resets per-epoch signals, synchronizes intra-domain peers, and flushes deferred SQ CQEs.
template <CombineMode Mode, int Hidden, DispatchDataType DispatchType, int ScaleBlockSize, DispatchLayout Layout,
          int MaxNTopk>
__global__ __launch_bounds__(CombineSingleGroupNThreads, 1) void hierarchicalCombineKernelStream(
    void* output, const void* expertOutput, const int64_t* topkIndices, const float* topkWeights, const int* srcInfo,
    const int64_t* layoutRange, Workload workload, void* combineRecvBuffer, const void* dispatchRecvBuffer,
    const DeviceContext* context) {
#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && MSCCLPP_BULK_AVAILABLE && defined(MSCCLPP_GPUNETIO_SDK)
  if constexpr (Layout == DispatchLayout::RANK_MAJOR &&
                (DispatchType == DispatchDataType::BF16 || DispatchType == DispatchDataType::FP8_E4M3_STATIC)) {
    extern __shared__ __align__(128) uint8_t sharedMemory[];
    const TransportView transport(context);
    const auto& hierarchicalCtx = context->hierarchicalCtx_;
    const size_t wireElemBytes = useBf16InterDomainCombine(hierarchicalCtx) ? sizeof(Bf16) : sizeof(float);
    const size_t tokenBytes = static_cast<size_t>(Hidden) * wireElemBytes;
    Gateway gateway(transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_, tokenBytes,
                    hierarchicalCtx.combineSendBuffer_, hierarchicalCtx.combineRecvBuffer_,
                    hierarchicalCtx.combineControl_->qpSignals, hierarchicalCtx.combineChunkReady_, nullptr,
                    hierarchicalCtx.combineChunkLoadReady_);
    const WorkspaceView workspace(context->workspace_, context->numRanks_, workload.numExperts_);
    const uint32_t flag = getDispatchFlag(workspace);
    const int nQps = transport.portChannelCtx_->numQpsPerPeer;
    const int waveSplits =
        (workload.gatewayStage_ & GatewayStageCombineStreamWaveSplitsMask) >> GatewayStageCombineStreamWaveSplitsShift;
    const int baseGatewayStage = workload.gatewayStage_ & ~GatewayStageCombineStreamWaveSplitsMask;
    const int nGatewayBlocks =
        baseGatewayStage >= GatewayStageCombineStream ? (baseGatewayStage - GatewayStageCombineStream + 1) : 1;
    const int nWorkersTotal = static_cast<int>(gridDim.x) - nGatewayBlocks;
    constexpr int TotalAlignedBlocks = mrcCombineWaveP1AlignedBlocks(Hidden, sizeof(DispatchElementType<DispatchType>));
    constexpr int VecAlign = mrcCombineWaveP1VecAlign(sizeof(DispatchElementType<DispatchType>));
    const int rawSubWaves =
        hierarchicalCtx.mrcCombineSubWaves_ > 0 ? hierarchicalCtx.mrcCombineSubWaves_ : MrcCombineRawStreamSubWaves;
    CombinePhaseProfileRing* const profRing = hierarchicalCtx.combineProfileRing_;
    CombinePhaseProfileRecord* const profRec =
        profRing != nullptr ? (profRing->records + (profRing->writeCount % CombineProfileRingSize)) : nullptr;

    if (static_cast<int>(blockIdx.x) < nGatewayBlocks) {
      // Warp-specialized RDMA gateway in CTA 0:
      // - Warps 0..3 (MaxQpsPerPeer warps): warp q, lane 0 exclusively owns QP q so all active QPs
      //   execute flush, wait, post (BlueFlame on warp 0 / Doorbell on warps 1..3), and recv wait
      //   in parallel across 4 SM sub-partitions with zero single-warp serialization.
      // - Warps 4..7 (MaxNumRanks threads): overlap per-peer polling startBar AND end-of-Combine
      //   intra-domain release wait (ipcW) behind RDMA.
      // - Warps 8..15 (256 threads): reset local dispatch scratch and join the early release counter.
      constexpr int kGatewayThreads = MaxQpsPerPeer * WARP_SIZE;
      static_assert(CombineSingleGroupNThreads >= kGatewayThreads + MaxNumRanks + WARP_SIZE);
      const int tid = static_cast<int>(threadIdx.x);
      if (tid < kGatewayThreads) {
        if (blockIdx.x == 0 && profRec != nullptr && tid == 0) {
          profRec->gwEntry = readCombineGlobalTimerNs();
          profRec->numLocalTokens = workload.numTokens_;
        }
        if (hierarchicalCtx.mrcCombineCodec_) {
          if (tid < WARP_SIZE) {
            exchangeMrcCombineCodecDirectNoInline(context, flag);
            if (profRec != nullptr && tid == 0) {
              profRec->gwDone = readCombineGlobalTimerNs();
            }
          }
        } else {
          exchangeMrcCombineDirectStreamNoInline(context, flag, profRec, waveSplits, nWorkersTotal, TotalAlignedBlocks);
        }
      } else if (blockIdx.x == 0 && tid < kGatewayThreads + MaxNumRanks) {
        const int peerIdx = tid - kGatewayThreads;
        const bool isIntraPeer = (peerIdx < context->numRanks_) && transport.isIntraDomainPeer(peerIdx);
        bool waitingPeer = false;
        if (isIntraPeer) {
          if (transport.isSelf(peerIdx)) {
            mscclpp::atomicStore<uint32_t, mscclpp::scopeDevice>(workspace.combineRankReadyFlags_ + peerIdx, flag,
                                                                 mscclpp::memoryOrderRelease);
          } else {
            transport.baseMemoryChannels_[peerIdx].signal();
            waitingPeer = true;
          }
        }
        // Poll each intra-domain peer independently and publish combineRankReadyFlags_[peerIdx]
        // immediately on arrival instead of waiting for warp reconvergence after the slowest peer,
        // letting workers start Phase 1 NVLink TMA loads from self and early peers during startBar.
        while (__any_sync(0xffffffffu, waitingPeer)) {
          if (waitingPeer && transport.baseMemoryChannels_[peerIdx].poll()) {
            mscclpp::atomicStore<uint32_t, mscclpp::scopeDevice>(workspace.combineRankReadyFlags_ + peerIdx, flag,
                                                                 mscclpp::memoryOrderRelease);
            waitingPeer = false;
          }
        }
        syncNamedBarrier(1, MaxNumRanks);
        if (peerIdx == 0) {
          mscclpp::atomicStore<uint32_t, mscclpp::scopeDevice>(
              &hierarchicalCtx.dispatchScratch_->combineAllPeersReadyFlag, flag, mscclpp::memoryOrderRelease);
          if (profRec != nullptr) profRec->gwStartBarrierDone = readCombineGlobalTimerNs();
        }
        // Wait until the gateway warps finish posting all RDMA WQEs before starting the end-of-Combine
        // intra-domain release wait (ipcW) so warps 4..7 do not contend with gateway
        // fence.sc.sys + BlueFlame/Doorbell MMIO submission inside CTA 0; ipcW still overlaps 100%
        // behind the inter-domain RDMA wire transfer.
        if (!hierarchicalCtx.mrcCombineCodec_) {
          if (peerIdx == 0) {
            while (!pollEqual<mscclpp::scopeDevice>(&hierarchicalCtx.dispatchScratch_->combineRdmaPostedFlag, flag)) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
              __nanosleep(64);
#endif
            }
          }
          syncNamedBarrier(1, MaxNumRanks);
        }
        if (peerIdx < context->numRanks_ && transport.isIntraDomainPeer(peerIdx) && !transport.isSelf(peerIdx)) {
          transport.baseMemoryChannels_[peerIdx].wait(-1);
        }
      } else if (blockIdx.x == 0) {
        const int resetTid = tid - (kGatewayThreads + MaxNumRanks);
        const int resetThreads = CombineSingleGroupNThreads - (kGatewayThreads + MaxNumRanks);
        for (int idx = resetTid; idx < context->numRanks_; idx += resetThreads) {
          workspace.dispatchRankPayloadSlots_[idx] = 0;
          workspace.dispatchRankPayloadCompletions_[idx] = 0;
        }
        if (resetTid == 0) {
          const int rawRemoteTokens = hierarchicalCtx.dispatchScratch_->nRemoteTokens;
          hierarchicalCtx.dispatchScratch_->nExpectedCombineRecvTokens =
              rawRemoteTokens < 0
                  ? 0
                  : (rawRemoteTokens > hierarchicalCtx.maxTokensPerRank_ ? hierarchicalCtx.maxTokensPerRank_
                                                                         : rawRemoteTokens);
          hierarchicalCtx.dispatchScratch_->nCompletedProducers = 0;
          hierarchicalCtx.dispatchScratch_->nCompletedForwarders = 0;
          hierarchicalCtx.dispatchScratch_->forwardComplete = 0;
        }
        const Gateway dispatchGateway(transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_, 0,
                                      hierarchicalCtx.dispatchSendBuffer_, hierarchicalCtx.dispatchRecvBuffer_,
                                      hierarchicalCtx.dispatchControl_->qpSignals,
                                      hierarchicalCtx.dispatchScratch_->chunkReadySignals,
                                      &hierarchicalCtx.dispatchControl_->completionSignal);
        dispatchGateway.reset<Gateway::Scope::ThreadGroup>(hierarchicalCtx.maxTokensPerRank_, resetTid, resetThreads,
                                                           /*resetRecv=*/false);
        // Once all local dispatch scratch resets finish, join the early intra-domain release
        // counter (nWorkersTotal worker CTAs + 1 reset participant) so peers can be released as soon
        // as all expertOutput reads and scratch resets complete, overlapping the IPC barrier
        // behind inter-domain RDMA.
        syncNamedBarrier(2, resetThreads);
        __shared__ bool resetIsLastExpertReader;
        if (resetTid == 0) {
          if (profRec != nullptr) profRec->gwResetDone = readCombineGlobalTimerNs();
          resetIsLastExpertReader = mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(
                                        &hierarchicalCtx.dispatchScratch_->nCompletedCombineExpertReads, 1,
                                        mscclpp::memoryOrderAcqRel) == nWorkersTotal;
          if (resetIsLastExpertReader) {
            hierarchicalCtx.dispatchScratch_->nCompletedCombineExpertReads = 0;
            if (!hierarchicalCtx.mrcCombineCodec_) {
              hierarchicalCtx.dispatchScratch_->nRemoteTokens = 0;
            }
          }
        }
        syncNamedBarrier(2, resetThreads);
        if (resetIsLastExpertReader && resetTid < WARP_SIZE) {
          for (int peer = resetTid; peer < transport.numRanks_; peer += WARP_SIZE) {
            if (!transport.isSelf(peer) && transport.isIntraDomainPeer(peer)) {
              transport.baseMemoryChannels_[peer].signal();
            }
          }
        }
      }
    } else {
      constexpr int StageSlots = hierarchicalCombineSingleGroupStageSlots<Hidden, DispatchType, MaxNTopk>();
      constexpr size_t TokensBytes =
          static_cast<size_t>(StageSlots) * Hidden * sizeof(DispatchElementType<DispatchType>);
      constexpr int NHiddenVectors = Hidden / mscclpp::f32x8::Size;
      constexpr int MaxVectorsPerThread = configCellDiv(NHiddenVectors, CombineSingleGroupNThreads);
      const int warpIdx = static_cast<int>(threadIdx.x) / WARP_SIZE;
      auto& groupControl = *reinterpret_cast<HierarchicalCombineGroupControl<StageSlots>*>(sharedMemory + TokensBytes);
      const float dequantScale =
          DispatchType == DispatchDataType::FP8_E4M3_STATIC ? 1.0f / workload.combineScale_ : 1.0f;
      uint32_t phase = 0;
      const HierarchicalCombineGroup<StageSlots> group{
          sharedMemory, groupControl, phase, warpIdx, static_cast<int>(threadIdx.x), 1};

      if (group.threadIdx == 0) {
        group.control.barrier.init();
        group.control.nPendingTokens = 0;
        group.control.interDomainTokenReady = false;
      }
      group.sync();

      const int workerIdx = static_cast<int>(blockIdx.x) - nGatewayBlocks;
      const int nWorkers = nWorkersTotal;
      const int profWorkerSlot = (profRec == nullptr)          ? -1
                                 : (workerIdx == 0)            ? 0
                                 : (workerIdx == nWorkers / 2) ? 1
                                 : (workerIdx == nWorkers - 1) ? 2
                                                               : -1;
      if (profWorkerSlot >= 0 && group.threadIdx == 0) {
        profRec->wEntry[profWorkerSlot] = readCombineGlobalTimerNs();
        profRec->wPhase2Done[profWorkerSlot] = 0;
        profRec->wEarlyRelDone[profWorkerSlot] = 0;
        profRec->wRdmaWaitDone[profWorkerSlot] = 0;
      }
      const int rawIncoming = *hierarchicalCtx.nIncomingTokens_;
      const int activeSendTokens =
          rawIncoming < 0
              ? 0
              : (rawIncoming > hierarchicalCtx.maxTokensPerRank_ ? hierarchicalCtx.maxTokensPerRank_ : rawIncoming);
      const int rawExpected = hierarchicalCtx.dispatchScratch_->nRemoteTokens;
      const int nExpectedRecvTokens =
          rawExpected < 0
              ? 0
              : (rawExpected > hierarchicalCtx.maxTokensPerRank_ ? hierarchicalCtx.maxTokensPerRank_ : rawExpected);

      // Phase 1: Pack remote-reduce tokens in sub-wave-major, QP-minor order so Wave 1
      // saturates ALL active QPs immediately (~5 us) while Wave 2 overlaps behind sub-wave 0 RDMA.
      auto* sendBase = static_cast<uint8_t*>(hierarchicalCtx.combineSendBuffer_);
      if (hierarchicalCtx.mrcCombineCodec_) {
        const size_t rawTokenBytes = static_cast<size_t>(Hidden) * sizeof(float);
        const int sendQps = effectiveMrcDirectQps(static_cast<size_t>(activeSendTokens) * rawTokenBytes, nQps);
        const size_t subSlotCap = static_cast<size_t>(hierarchicalCtx.combineCodecFrameCap_);
        for (int linearIdx = workerIdx; linearIdx < activeSendTokens; linearIdx += nWorkers) {
          const MrcStreamTokenTarget target =
              mrcCombineStreamTokenTarget(linearIdx, activeSendTokens, sendQps, MrcCombineStreamSubWaves);
          const MrcTokenSlice qpSlice = computeMrcTokenSlice(activeSendTokens, target.qp, sendQps);
          const MrcTokenSlice subSlice = computeMrcSubWaveSlice(qpSlice, target.subWave, MrcCombineStreamSubWaves);
          const int subSlot = target.qp * MrcCombineStreamSubWaves + target.subWave;
          combineGatewayCodecToken<Mode, Hidden, DispatchType, MaxNTopk, StageSlots>(
              sendBase + static_cast<size_t>(subSlot) * subSlotCap,
              hierarchicalCtx.dispatchScratch_->combineCodecPayloadCursor + subSlot, expertOutput, target.tokenIdx,
              target.tokenIdx - subSlice.offset, subSlice.count, TokensBytes, workload, context, transport, gateway,
              workspace, flag, dequantScale, group);
          // Join all 512 writers before thread 0 release-signals this token's owning (QP, sub-wave).
          group.sync();
          if (group.threadIdx == 0) {
            int* readyCounter = target.subWave == 0 ? (hierarchicalCtx.dispatchScratch_->combineQpReady + target.qp)
                                                    : (hierarchicalCtx.dispatchScratch_->combineQpSubReady + target.qp);
            atomicAddReleaseDevice(readyCounter, 1);
          }
        }
      } else {
        const int sendQps = effectiveMrcDirectQps(static_cast<size_t>(activeSendTokens) * tokenBytes, nQps);
        const int p1LaneIdx = getLaneId();
        bool allPeersReady = false;
        bool sendBufFlushed = false;
        auto refreshAllPeersReady = [&] {
          if (!allPeersReady && group.warpIdx == 0) {
            bool ready = false;
            if (p1LaneIdx == 0) {
              ready =
                  pollEqual<mscclpp::scopeDevice>(&hierarchicalCtx.dispatchScratch_->combineAllPeersReadyFlag, flag);
            }
            allPeersReady = __shfl_sync(0xffffffffu, ready, 0);
          }
        };
        auto waitSendBufFlushed = [&] {
          if (!sendBufFlushed) {
            waitEqual<mscclpp::scopeDevice>(&hierarchicalCtx.dispatchScratch_->combineSendBufFlushedFlag, flag);
            sendBufFlushed = true;
          }
        };
        if (useMrcCombineWaveP1(waveSplits, rawSubWaves, sendQps, activeSendTokens)) {
          // 2-CTA-per-token wave-pipelined Phase 1 (waveSplits == 2): Stage A packs QPs 0+1
          // (each CTA handling a disjoint 16B-aligned slice of Hidden, zero inter-CTA sync needed),
          // release-incrementing combineQpWaveReady[qp * 4] so Gateway Warps 0+1 post immediately
          // while Stage B packs QPs 2+3 without barriers.
          const int totalTasks =
              mrcCombineWaveP1TotalTasks(activeSendTokens, sendQps, nWorkers, TotalAlignedBlocks, waveSplits);
          for (int linearTask = workerIdx; linearTask < totalTasks; linearTask += nWorkers) {
            const MrcWaveP1TaskTarget task = mrcCombineWaveP1TaskTarget(linearTask, activeSendTokens, sendQps, nWorkers,
                                                                        TotalAlignedBlocks, waveSplits);
            const MrcTokenSlice vecSlice =
                computeMrcHiddenVecSlice(NHiddenVectors, VecAlign, task.splitIdx, task.numSplits);
            refreshAllPeersReady();
            combineGatewayToken<Mode, Hidden, DispatchType, MaxNTopk, StageSlots, /*Sliced=*/true>(
                sendBase + static_cast<size_t>(task.tokenIdx) * tokenBytes, expertOutput, task.tokenIdx, workload,
                context, transport, gateway, workspace, flag, dequantScale, group, waitSendBufFlushed, allPeersReady,
                vecSlice.offset, vecSlice.count);
            // Join all 512 writers before thread 0 release-signals this slice's owning QP.
            group.sync();
            if (group.threadIdx == 0) {
              int* readyCounter =
                  hierarchicalCtx.dispatchScratch_->combineQpWaveReady + task.qp * MrcCombineRawStreamSubWaves;
              atomicAddReleaseDevice(readyCounter, 1);
            }
          }
        } else {
          for (int linearIdx = workerIdx; linearIdx < activeSendTokens; linearIdx += nWorkers) {
            const MrcStreamTokenTarget target =
                mrcCombineStreamTokenTarget(linearIdx, activeSendTokens, sendQps, rawSubWaves);
            if (rawSubWaves > 1 && target.subWave > 0) {
              // Gate Wave 1+ on combineQpReady[target.qp] so Wave 0 gets exclusive NVLink bandwidth.
              if (group.threadIdx == 0) {
                while (!pollEqual<mscclpp::scopeDevice>(hierarchicalCtx.dispatchScratch_->combineQpReady + target.qp,
                                                        flag)) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                  __nanosleep(32);
#endif
                }
              }
              group.sync();
            }
            refreshAllPeersReady();
            combineGatewayToken<Mode, Hidden, DispatchType, MaxNTopk>(
                sendBase + static_cast<size_t>(target.tokenIdx) * tokenBytes, expertOutput, target.tokenIdx, workload,
                context, transport, gateway, workspace, flag, dequantScale, group, waitSendBufFlushed, allPeersReady);
            // Join all 512 writers before thread 0 release-signals this token's owning (QP, sub-wave).
            group.sync();
            if (group.threadIdx == 0) {
              int* readyCounter = hierarchicalCtx.dispatchScratch_->combineQpWaveReady +
                                  target.qp * MrcCombineRawStreamSubWaves + target.subWave;
              atomicAddReleaseDevice(readyCounter, 1);
            }
          }
        }
      }
      if (profWorkerSlot >= 0 && group.threadIdx == 0) {
        profRec->wPhase1Done[profWorkerSlot] = readCombineGlobalTimerNs();
      }

      // Phase 1 + RDMA-post NVLink priority barrier: hold Phase 2 local NVLink gathers until CTA 0
      // has finished posting all RDMA WQEs (combineRdmaPostedFlag == flag) when Phase 1 is large
      // enough to contend with NVLink/PCIe (>8 tokens). For tiny batches (<=8 tokens), Phase 1 is
      // already finished and holding Phase 2 would push Phase 2 + early release past RDMA arrival,
      // so workers only wait for combineSendBufFlushedFlag (which orders qpSignals reset).
      if (!hierarchicalCtx.mrcCombineCodec_) {
        if (group.threadIdx == 0) {
          const uint32_t* gateFlag = activeSendTokens > 8
                                         ? &hierarchicalCtx.dispatchScratch_->combineRdmaPostedFlag
                                         : &hierarchicalCtx.dispatchScratch_->combineSendBufFlushedFlag;
          while (!pollEqual<mscclpp::scopeDevice>(gateFlag, flag)) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
          }
        }
        group.sync();
      }

      // Phase 2: Immediately transition to local intra-domain reductions and per-QP finalization.
      // When a worker owns multiple tokens (numTokens > nWorkers), stash any in-flight remote token's
      // local FP32 partial into combineLocalBuffer_ so subsequent local reductions run 100% overlapped
      // behind RDMA instead of stalling in the post-RDMA tail.
      __shared__ int readyPendingIdx;
      auto flushPending = [&] {
        int remaining = group.control.nPendingTokens;
        while (remaining > 0) {
          if (group.threadIdx == 0) {
            int chosen = 0;
            if (remaining == 1) {
              const int rIdx = hierarchicalCtx.combineRemoteTokenIndices_[group.control.pendingTokens[0]];
              if (rIdx >= 0) waitCombineRemoteToken(context, gateway, rIdx, nExpectedRecvTokens);
            } else {
              // Ready-first per-QP release: when multiple pending tokens span different QPs,
              // finalize whichever QP arrives first instead of blocking head-of-line on a slower QP.
              chosen = -1;
              while (chosen < 0) {
                for (int idx = 0; idx < remaining; ++idx) {
                  const int rIdx = hierarchicalCtx.combineRemoteTokenIndices_[group.control.pendingTokens[idx]];
                  if (rIdx < 0 || pollCombineRemoteToken(context, gateway, rIdx, nExpectedRecvTokens)) {
                    chosen = idx;
                    break;
                  }
                }
              }
            }
            readyPendingIdx = chosen;
          }
          group.sync();
          const int pendingTokenIdx = group.control.pendingTokens[readyPendingIdx];
          const int pendingRemoteIdx = hierarchicalCtx.combineRemoteTokenIndices_[pendingTokenIdx];
          const auto* local = reinterpret_cast<const mscclpp::f32x8*>(hierarchicalCtx.combineLocalBuffer_ +
                                                                      static_cast<size_t>(pendingTokenIdx) * Hidden);
          if (hierarchicalCtx.mrcCombineCodec_ && pendingRemoteIdx >= 0) {
            mscclpp::f32x8 localSum[MaxVectorsPerThread];
#pragma unroll
            for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
              const int vectorIdx = group.threadIdx + stepIdx * CombineSingleGroupNThreads;
              if (vectorIdx < NHiddenVectors) localSum[stepIdx] = local[vectorIdx];
            }
            combineStoreFinalCodecToken<Hidden, MaxVectorsPerThread, StageSlots>(
                output, localSum, pendingTokenIdx, pendingRemoteIdx, nExpectedRecvTokens, flag, context, group);
          } else {
#pragma unroll
            for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
              const int vectorIdx = group.threadIdx + stepIdx * CombineSingleGroupNThreads;
              if (vectorIdx < NHiddenVectors) {
                combineStoreFinalVector<Hidden>(output, local[vectorIdx], pendingTokenIdx, pendingRemoteIdx, vectorIdx,
                                                context);
              }
            }
          }
          if (remaining > 1) {
            group.sync();
            if (group.threadIdx == 0 && readyPendingIdx != remaining - 1) {
              group.control.pendingTokens[readyPendingIdx] = group.control.pendingTokens[remaining - 1];
            }
            group.sync();
          }
          --remaining;
        }
        if (group.threadIdx == 0 && group.control.nPendingTokens > 0) group.control.nPendingTokens = 0;
      };

      // Early intra-domain release helper: called as soon as this worker CTA completes its last
      // peer expertOutput read (before waiting on inter-domain RDMA) so the 8-rank IPC release
      // signal overlaps 100% behind RDMA. Uses warp-0 shuffle (zero 512-thread barriers) since
      // all TMA bulkLoads already completed before reduceIntraDomainToken's group.sync().
      const int laneIdx = getLaneId();
      bool signaledExpertReadsDone = false;
      auto notifyExpertReadsDone = [&] {
        if (signaledExpertReadsDone) return;
        signaledExpertReadsDone = true;
        if (group.warpIdx == 0) {
          bool isLast = false;
          if (laneIdx == 0) {
            // All TMA bulkLoads (Phase 1 + Phase 2) are complete; invalidate the shared mbarrier
            // here (overlapped behind RDMA) so the raw-stream exit needs no trailing __syncthreads().
            if (!hierarchicalCtx.mrcCombineCodec_ && !hierarchicalCtx.mrcFinishRdmaBarrier_) {
              group.control.barrier.invalidate();
            }
            isLast = mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(
                         &hierarchicalCtx.dispatchScratch_->nCompletedCombineExpertReads, 1,
                         mscclpp::memoryOrderAcqRel) == nWorkers;
            if (isLast) {
              hierarchicalCtx.dispatchScratch_->nCompletedCombineExpertReads = 0;
              if (!hierarchicalCtx.mrcCombineCodec_) {
                hierarchicalCtx.dispatchScratch_->nRemoteTokens = 0;
              }
            }
          }
          isLast = __shfl_sync(0xffffffffu, isLast, 0);
          if (isLast) {
            for (int peer = laneIdx; peer < transport.numRanks_; peer += WARP_SIZE) {
              if (!transport.isSelf(peer) && transport.isIntraDomainPeer(peer)) {
                transport.baseMemoryChannels_[peer].signal();
              }
            }
          }
          if (profWorkerSlot >= 0 && laneIdx == 0) {
            profRec->wEarlyRelDone[profWorkerSlot] = readCombineGlobalTimerNs();
          }
        }
      };

      bool p2AllPeersReady = false;
      for (int tokenIdx = workerIdx; tokenIdx < workload.numTokens_; tokenIdx += nWorkers) {
        const bool hasNextToken = tokenIdx + nWorkers < workload.numTokens_;
        if (!p2AllPeersReady && group.warpIdx == 0) {
          bool ready = false;
          if (laneIdx == 0) {
            ready = pollEqual<mscclpp::scopeDevice>(&hierarchicalCtx.dispatchScratch_->combineAllPeersReadyFlag, flag);
          }
          p2AllPeersReady = __shfl_sync(0xffffffffu, ready, 0);
        }
        const IntraDomainRoute laneRoute =
            group.warpIdx == 0
                ? resolveLocalRoute<Mode>(tokenIdx, laneIdx, topkIndices, topkWeights, workload, context, workspace)
                : IntraDomainRoute{};
        mscclpp::f32x8 tokenSum[MaxVectorsPerThread];
        reduceIntraDomainToken<Mode, Hidden, DispatchType, MaxNTopk>(
            tokenSum, context->rank_, laneRoute, expertOutput, workload, transport, workspace, flag, dequantScale,
            group,
            [&] {
              if (hasNextToken) {
                const int rIdx = hierarchicalCtx.combineRemoteTokenIndices_[tokenIdx];
                group.control.interDomainTokenReady =
                    rIdx < 0 || pollCombineRemoteToken(context, gateway, rIdx, nExpectedRecvTokens);
              }
            },
            p2AllPeersReady);
        if (!hasNextToken) {
          if (profWorkerSlot >= 0 && group.threadIdx == 0) {
            profRec->wPhase2Done[profWorkerSlot] = readCombineGlobalTimerNs();
          }
          notifyExpertReadsDone();
        }

        const int remoteTokenIdx = hierarchicalCtx.combineRemoteTokenIndices_[tokenIdx];
        if (remoteTokenIdx < 0) {
          auto* tokenOutput = static_cast<mscclpp::bf16x8*>(output) + static_cast<size_t>(tokenIdx) * NHiddenVectors;
#pragma unroll
          for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
            const int vectorIdx = group.threadIdx + stepIdx * CombineSingleGroupNThreads;
            if (vectorIdx < NHiddenVectors) tokenOutput[vectorIdx] = mscclpp::to<mscclpp::bf16x8>(tokenSum[stepIdx]);
          }
        } else if (hasNextToken && !group.control.interDomainTokenReady) {
          auto* localScratch = reinterpret_cast<mscclpp::f32x8*>(hierarchicalCtx.combineLocalBuffer_ +
                                                                 static_cast<size_t>(tokenIdx) * Hidden);
#pragma unroll
          for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
            const int vectorIdx = group.threadIdx + stepIdx * CombineSingleGroupNThreads;
            if (vectorIdx < NHiddenVectors) localScratch[vectorIdx] = tokenSum[stepIdx];
          }
          if (group.threadIdx == 0) group.control.pendingTokens[group.control.nPendingTokens++] = tokenIdx;
          group.sync();
          if (group.control.nPendingTokens == HierarchicalCombineMaxPendingTokens) {
            flushPending();
            group.sync();
          }
          continue;
        } else {
          if (!hasNextToken) {
            if (group.threadIdx == 0) {
              waitCombineRemoteToken(context, gateway, remoteTokenIdx, nExpectedRecvTokens);
              if (profWorkerSlot >= 0) profRec->wRdmaWaitDone[profWorkerSlot] = readCombineGlobalTimerNs();
            }
            group.sync();
          }
          if (hierarchicalCtx.mrcCombineCodec_) {
            combineStoreFinalCodecToken<Hidden, MaxVectorsPerThread, StageSlots>(
                output, tokenSum, tokenIdx, remoteTokenIdx, nExpectedRecvTokens, flag, context, group);
          } else {
#pragma unroll
            for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
              const int vectorIdx = group.threadIdx + stepIdx * CombineSingleGroupNThreads;
              if (vectorIdx < NHiddenVectors) {
                combineStoreFinalVector<Hidden>(output, tokenSum[stepIdx], tokenIdx, remoteTokenIdx, vectorIdx,
                                                context);
              }
            }
          }
        }
        if (hasNextToken) group.sync();
      }
      notifyExpertReadsDone();
      flushPending();
      if (profWorkerSlot >= 0) {
        group.sync();
        if (group.threadIdx == 0) {
          const uint64_t tFin = readCombineGlobalTimerNs();
          profRec->wFinalizeDone[profWorkerSlot] = tFin;
          if (profRec->wPhase2Done[profWorkerSlot] == 0) profRec->wPhase2Done[profWorkerSlot] = tFin;
          if (profRec->wRdmaWaitDone[profWorkerSlot] == 0) profRec->wRdmaWaitDone[profWorkerSlot] = tFin;
        }
      }
    }

    if (!hierarchicalCtx.mrcCombineCodec_ && !hierarchicalCtx.mrcFinishRdmaBarrier_) {
      // Raw-stream zero-barrier fast exit:
      // - combineQpWaveReady was cleared per sub-wave inside CTA 0's waitSubWaveFn (behind RDMA)
      // - nRemoteTokens was cleared by the last Phase-2 expert reader (behind RDMA)
      // - worker mbarrier was invalidated in notifyExpertReadsDone() (behind RDMA)
      // - qpSignals[q] and SQ CQEs are reset/flushed in parallel by CTA 0 warps 0..3 at next entry
      // Production runs (profRec == nullptr) return immediately with zero trailing __syncthreads()
      // and zero 129-CTA nCompletedCombineFinalizers atomic contention.
      if (profRec != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0 && mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(
                                    &hierarchicalCtx.dispatchScratch_->nCompletedCombineFinalizers, 1,
                                    mscclpp::memoryOrderAcqRel) == static_cast<int>(gridDim.x) - 1) {
          hierarchicalCtx.dispatchScratch_->nCompletedCombineFinalizers = 0;
          const uint64_t tLast = readCombineGlobalTimerNs();
          profRec->endLastEntry = tLast;
          profRec->endIpcWaitDone = tLast;
          profRec->endDone = tLast;
          profRing->writeCount += 1u;
        }
      }
      return;
    }

    __syncthreads();

    __shared__ bool isLastFinalizer;
    if (threadIdx.x == 0) {
      if (static_cast<int>(blockIdx.x) >= nGatewayBlocks) {
        constexpr int StageSlots = hierarchicalCombineSingleGroupStageSlots<Hidden, DispatchType, MaxNTopk>();
        constexpr size_t TokensBytes =
            static_cast<size_t>(StageSlots) * Hidden * sizeof(DispatchElementType<DispatchType>);
        reinterpret_cast<HierarchicalCombineGroupControl<StageSlots>*>(sharedMemory + TokensBytes)
            ->barrier.invalidate();
      }
      isLastFinalizer = mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(
                            &hierarchicalCtx.dispatchScratch_->nCompletedCombineFinalizers, 1,
                            mscclpp::memoryOrderAcqRel) == static_cast<int>(gridDim.x) - 1;
      if (isLastFinalizer) {
        hierarchicalCtx.dispatchScratch_->nCompletedCombineFinalizers = 0;
        hierarchicalCtx.dispatchScratch_->nRemoteTokens = 0;
        if (profRec != nullptr) {
          const uint64_t tLast = readCombineGlobalTimerNs();
          profRec->endLastEntry = tLast;
          profRec->endIpcWaitDone = tLast;
        }
      }
    }
    __syncthreads();
    if (isLastFinalizer) {
      const int tid = static_cast<int>(threadIdx.x);
      if (tid < WARP_SIZE) {
        // Both intra-domain release wait (CTA 0 warps 4..7) and raw-stream QP SQ CQE flush
        // (gateway CTA(s) warps 0..3) already completed overlapped behind RDMA and worker finalization.
        // Only reset QP signal/ready counters here (and flush only on the codec path).
        for (int q = tid; q < nQps; q += WARP_SIZE) {
          hierarchicalCtx.combineControl_->qpSignals[q] = 0;
          hierarchicalCtx.dispatchScratch_->combineQpReady[q] = 0;
          hierarchicalCtx.dispatchScratch_->combineQpSubReady[q] = 0;
          if (hierarchicalCtx.mrcCombineCodec_) {
            transport.portChannelCtx_->mrcChannels[hierarchicalCtx.gatewayRank_ * nQps + q].flush();
          }
        }
        __syncwarp();
        if (profRec != nullptr && tid == 0 && hierarchicalCtx.mrcCombineCodec_) {
          profRec->endFlushDone = readCombineGlobalTimerNs();
        }
      }
      if (hierarchicalCtx.mrcFinishRdmaBarrier_) {
        __syncthreads();
        if (threadIdx.x == 0) {
          auto channel = transport.portChannelCtx_->mrcChannels[hierarchicalCtx.gatewayRank_ * nQps];
          channel.signal();
          channel.wait();
          channel.flush();
        }
      }
      if (profRing != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) {
          profRec->endDone = readCombineGlobalTimerNs();
          profRing->writeCount += 1u;
        }
      }
    }
  }
#endif
}

template <CombineMode Mode>
struct HierarchicalCombineKernelSelector {
  template <int Hidden, DispatchDataType DispatchType, int ScaleBlockSize, DispatchLayout Layout, int MaxNTopk>
  static auto get() {
    return hierarchicalCombineKernel<Mode, Hidden, DispatchType, ScaleBlockSize, Layout, MaxNTopk>;
  }

  template <int Hidden, DispatchDataType DispatchType, int ScaleBlockSize, DispatchLayout Layout, int MaxNTopk>
  static auto getSingleGroup() {
    return hierarchicalCombineKernelSingleGroup<Mode, Hidden, DispatchType, ScaleBlockSize, Layout, MaxNTopk>;
  }

  template <int Hidden, DispatchDataType DispatchType, int ScaleBlockSize, DispatchLayout Layout, int MaxNTopk>
  static auto getStream() {
    return hierarchicalCombineKernelStream<Mode, Hidden, DispatchType, ScaleBlockSize, Layout, MaxNTopk>;
  }
};

void hierarchicalCombine(void* output, const void* input, const int64_t* topkIdx, const float* topkWeights,
                         const Workload& workload, CombineMode combineMode, void* recvBuffer, void* dispatchRecvBuffer,
                         const DeviceContext& context, int numBlocks, cudaStream_t stream) {
  EP_HOST_ASSERT(context.hierarchicalCtx_.portChannelCtx_ != nullptr && workload.numTopk_ <= MaxNumTopk);
  EP_HOST_ASSERT(workload.outputLayout_ == DispatchLayout::RANK_MAJOR);
  EP_HOST_ASSERT(workload.dispatchDataType_ == DispatchDataType::BF16 ||
                 workload.dispatchDataType_ == DispatchDataType::FP8_E4M3_STATIC ||
                 workload.dispatchDataType_ == DispatchDataType::MXFP8_E4M3);
  EP_HOST_ASSERT(isSupportedCombineDataType(workload.combineDataType_));
  if (combineMode == CombineMode::DIRECT_SEND) {
    combineAlgorithm<CombineMode::DIRECT_SEND, HierarchicalCombineKernelSelector<CombineMode::DIRECT_SEND>, true>(
        output, input, topkIdx, topkWeights, nullptr, nullptr, workload, recvBuffer, dispatchRecvBuffer, context,
        numBlocks, stream);
  } else {
    EP_HOST_ASSERT(combineMode == CombineMode::RANK_LOCAL_REDUCE);
    combineAlgorithm<CombineMode::RANK_LOCAL_REDUCE, HierarchicalCombineKernelSelector<CombineMode::RANK_LOCAL_REDUCE>,
                     true>(output, input, topkIdx, nullptr, nullptr, nullptr, workload, recvBuffer, dispatchRecvBuffer,
                           context, numBlocks, stream);
  }
}

}  // namespace mscclpp::ep
