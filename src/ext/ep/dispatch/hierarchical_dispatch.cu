// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "codec/epcd_fused_codec.cuh"
#include "common/gateway.cuh"
#include "common/mrc.cuh"
#include "common/quantization.cuh"
#include "dispatch/common.cuh"

namespace mscclpp::ep {

#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && MSCCLPP_BULK_AVAILABLE

MSCCLPP_DEVICE_INLINE int hierarchicalNumForwardBlocks(int nGridBlocks) {
  const int nForwardBlocks = (nGridBlocks - 1) / 2;
  return nForwardBlocks < HierarchicalMaxForwardBlocks ? nForwardBlocks : HierarchicalMaxForwardBlocks;
}

MSCCLPP_DEVICE_INLINE void dispatchCountRoutes(const int64_t* routes, const Workload& workload,
                                               const TransportView& transport, int* rankTokenCounts,
                                               int& nRemoteTokens) {
  static_assert(WARP_SIZE % MaxNumTopk == 0);
  constexpr int NTokensPerWarp = WARP_SIZE / MaxNumTopk;
  const int laneIdx = getLaneId();
  const int warpIdx = static_cast<int>(threadIdx.x) / WARP_SIZE;
  const int subWarpIdx = laneIdx / MaxNumTopk;
  const int subLaneIdx = laneIdx % MaxNumTopk;
  const unsigned int subWarpMask = ((1u << MaxNumTopk) - 1u) << (subWarpIdx * MaxNumTopk);
  const int nLocalExperts = workload.numExperts_ / transport.numRanks_;
  for (int tokenBase = warpIdx * NTokensPerWarp; tokenBase < workload.numTokens_;
       tokenBase += DispatchNWarps * NTokensPerWarp) {
    const int tokenIdx = tokenBase + subWarpIdx;
    const int64_t rawExpertIdx = tokenIdx < workload.numTokens_ && subLaneIdx < workload.numTopk_
                                     ? routes[tokenIdx * workload.numTopk_ + subLaneIdx]
                                     : -1;
    const int expertIdx =
        rawExpertIdx >= 0 && rawExpertIdx < workload.numExperts_ ? static_cast<int>(rawExpertIdx) : -1;
    const int dstRank = expertIdx >= 0 ? expertIdx / nLocalExperts : -1;
    const unsigned int sameRankMask = __match_any_sync(0xffffffff, dstRank) & subWarpMask;
    if (dstRank >= 0 && (__ffs(sameRankMask) - 1 == laneIdx)) atomicAdd_block(rankTokenCounts + dstRank, 1);
    const unsigned int remoteMask =
        __ballot_sync(0xffffffff, dstRank >= 0 && !transport.isIntraDomainPeer(dstRank)) & subWarpMask;
    if (subLaneIdx == 0 && remoteMask != 0) atomicAdd_block(&nRemoteTokens, 1);
  }
}

// Write per-token top-k IDs and weights for all intra-domain leader lanes in leaderMask.
MSCCLPP_DEVICE_INLINE void sendTokenMetaIntraDomain(const TransportView& transport, int* outputTopkIdx,
                                                    float* outputTopkWeights, int sourceRank, int dstRank,
                                                    int destinationSlot, int candidateExpert, float candidateWeight,
                                                    unsigned int leaderMask, int nTopk, int maxTokensPerRank,
                                                    int invalidTokenExpertId) {
  const int laneId = getLaneId();
  const int totalEntries = __popc(leaderMask) * nTopk;
  const bool pow2Topk = (nTopk & (nTopk - 1)) == 0;
  const int topkShift = __ffs(nTopk) - 1;
  const int topkMask = nTopk - 1;
  const size_t idxOff = transport.symmetricOffset(outputTopkIdx);
  const size_t wgtOff = transport.symmetricOffset(outputTopkWeights);
  for (int begin = 0; begin < totalEntries; begin += WARP_SIZE) {
    const int index = begin + laneId;
    const bool valid = index < totalEntries;
    const int destination = valid ? (pow2Topk ? (index >> topkShift) : (index / nTopk)) : 0;
    const int routeSlot = valid ? (pow2Topk ? (index & topkMask) : (index % nTopk)) : 0;
    unsigned int mask = leaderMask;
    for (int i = 0; i < destination; ++i) mask &= mask - 1;
    const int leaderLane = __ffs(mask) - 1;
    const int peerRank = __shfl_sync(0xffffffff, dstRank, leaderLane);
    const int peerSlot = __shfl_sync(0xffffffff, destinationSlot, leaderLane);
    const int routeRank = __shfl_sync(0xffffffff, dstRank, routeSlot);
    const int routeExpert = __shfl_sync(0xffffffff, candidateExpert, routeSlot);
    const float routeWeight = __shfl_sync(0xffffffff, candidateWeight, routeSlot);
    if (valid) {
      const size_t outputIdx = (static_cast<size_t>(sourceRank) * maxTokensPerRank + peerSlot) * nTopk + routeSlot;
      const bool selfPeer = transport.isSelf(peerRank);
      auto* peerBase = selfPeer ? nullptr : static_cast<uint8_t*>(transport.peerMappedBufferBases_[peerRank]);
      auto* dstIds = selfPeer ? outputTopkIdx : reinterpret_cast<int*>(peerBase + idxOff);
      auto* dstWeights = selfPeer ? outputTopkWeights : reinterpret_cast<float*>(peerBase + wgtOff);
      dstIds[outputIdx] = routeRank == peerRank ? routeExpert : invalidTokenExpertId;
      dstWeights[outputIdx] = routeRank == peerRank ? routeWeight : 0.0f;
    }
  }
}

// One warp stores a staged token, optional MXFP8 scales, and masked top-k metadata to intra-domain destinations.
template <int Hidden, DispatchDataType DataType>
MSCCLPP_DEVICE_INLINE void sendTokenIntraDomain(void* output, void* outputScales, int* outputIds, float* outputWeights,
                                                const void* staged, int sourceRank, int dstRank, int slotIdx,
                                                int expertIdx, float weight, bool isLocalLeader,
                                                const Workload& workload, const TransportView& transport) {
  constexpr size_t HiddenBytes = static_cast<size_t>(Hidden) * sizeof(DispatchElementType<DataType>);
  const int nLocalExperts = workload.numExperts_ / transport.numRanks_;
  if (isLocalLeader) {
    EP_DEVICE_ASSERT(slotIdx >= 0 && slotIdx < workload.maxTokensPerRank_);
    auto* dstBuffer = static_cast<uint8_t*>(transport.mappedBuffer(output, dstRank));
    const size_t dstTokenIdx = static_cast<size_t>(sourceRank) * workload.maxTokensPerRank_ + slotIdx;
    mscclpp::bulkStore(dstBuffer + dstTokenIdx * HiddenBytes, staged, HiddenBytes);
    if constexpr (DataType == DispatchDataType::MXFP8_E4M3) {
      constexpr size_t ScaleBytes = Hidden / 32;
      auto* dstScales = static_cast<uint8_t*>(transport.mappedBuffer(outputScales, dstRank)) + dstTokenIdx * ScaleBytes;
      const auto* stagedScales = static_cast<const uint8_t*>(staged) + HiddenBytes;
      if constexpr (ScaleBytes % 16 == 0) {
        mscclpp::bulkStore(dstScales, stagedScales, ScaleBytes);
      } else {
        // Preserve contiguous scale rows for widths such as 4352, whose 136B scale row is not TMA-aligned.
        static_assert(ScaleBytes % sizeof(uint64_t) == 0);
        for (size_t i = 0; i < ScaleBytes / sizeof(uint64_t); ++i) {
          reinterpret_cast<uint64_t*>(dstScales)[i] = reinterpret_cast<const uint64_t*>(stagedScales)[i];
        }
      }
    }
    mscclpp::bulkStoreCommit();
  }
  const unsigned int leaderMask = __ballot_sync(0xffffffff, isLocalLeader);
  if (leaderMask != 0u) {
    const int outputExpertIdx = workload.emitLocalExpertIds_ && expertIdx >= 0 ? expertIdx % nLocalExperts : expertIdx;
    sendTokenMetaIntraDomain(transport, outputIds, outputWeights, sourceRank, dstRank, slotIdx, outputExpertIdx, weight,
                             leaderMask, workload.numTopk_, workload.maxTokensPerRank_, workload.invalidTokenExpertId_);
  }
  if (isLocalLeader) mscclpp::bulkStoreWait();
  __syncwarp();
}

// Producer blocks: quantize or TMA-load input tokens with SM-first token striding, prioritize inter-domain
// enqueuing into dispatchSendBuffer_ so RDMA chunks post early, and then send intra-domain tokens.
template <int Hidden, DispatchDataType DataType>
MSCCLPP_DEVICE_INLINE void dispatchProduce(void* output, void* outputScales, int* outputIds, float* outputWeights,
                                           const void* input, const int64_t* routes, const float* weights,
                                           const Workload& workload, const DeviceContext* context,
                                           const TransportView& transport, const Gateway& gateway,
                                           uint8_t* sharedMemory, int producerIdx, int nProducers) {
  constexpr int MaxProduceGroups = hierarchicalMaxProduceGroups<Hidden, DataType>();
  static_assert(DispatchNWarps % MaxProduceGroups == 0);
  const int nGroups = hierarchicalNumProduceGroups<MaxProduceGroups>(workload.numTokens_, nProducers);
  const int nWarpsPerGroup = DispatchNWarps / nGroups;
  const int nGroupThreads = nWarpsPerGroup * WARP_SIZE;
  const int warpIdx = static_cast<int>(threadIdx.x) / WARP_SIZE;
  const int laneIdx = getLaneId();
  const int groupIdx = warpIdx / nWarpsPerGroup;
  const int subWarpIdx = warpIdx % nWarpsPerGroup;
  const int groupThreadIdx = subWarpIdx * WARP_SIZE + laneIdx;
  const int groupBarrierId = DispatchWarpGroupBarrierBase + groupIdx;

  using ElementType = DispatchElementType<DataType>;
  constexpr size_t HiddenBytes = static_cast<size_t>(Hidden) * sizeof(ElementType);
  constexpr size_t ScaleBytes = DataType == DispatchDataType::MXFP8_E4M3 ? Hidden / 32 : 0;
  constexpr size_t PayloadBytes = InterDomainDispatchPayload::payloadBytes(Hidden, sizeof(ElementType), ScaleBytes);
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  const int nTopk = workload.numTopk_;
  const int nLocalExperts = workload.numExperts_ / context->numRanks_;
  auto* workspaces = reinterpret_cast<WarpForwardWorkspace<HiddenBytes, ScaleBytes>*>(
      sharedMemory + dispatchSharedControlBytes(context->numRanks_, true));
  auto* staged = workspaces[groupIdx].staged;
  auto& barrier = workspaces[groupIdx].barrier;
  __shared__ int groupRemoteTokenIndices[MaxProduceGroups];
  const bool quantizeInput =
      DataType == DispatchDataType::MXFP8_E4M3 ||
      (DataType == DispatchDataType::FP8_E4M3_STATIC && workload.inputMode_ == QuantConfig::InputMode::QUANTIZE);
  // Stripe tokens across producer blocks first to spread small workloads across SMs.
  const GatewayWorker worker(producerIdx, nProducers, groupIdx, nGroups);
  const int firstTokenIdx = worker.first;
  const int tokenStride = worker.stride;
  if (firstTokenIdx >= workload.numTokens_) return;
  if (!quantizeInput && groupThreadIdx == 0) barrier.init();
  syncNamedBarrier(groupBarrierId, nGroupThreads);

  uint32_t phase = 0;
  WorkspaceView workspace(context->workspace_, context->numRanks_, workload.numExperts_);
  for (int tokenIdx = firstTokenIdx; tokenIdx < workload.numTokens_; tokenIdx += tokenStride) {
    if (quantizeInput) {
      if constexpr (DataType == DispatchDataType::FP8_E4M3_STATIC || DataType == DispatchDataType::MXFP8_E4M3) {
        constexpr int NHiddenVectors = Hidden / mscclpp::bf16x8::Size;
        const auto* inputTokens =
            static_cast<const mscclpp::bf16x8*>(input) + static_cast<size_t>(tokenIdx) * NHiddenVectors;
        auto* stagedTokens = reinterpret_cast<mscclpp::f8_e4m3x8*>(staged);
        for (int vectorIdx = groupThreadIdx; vectorIdx < NHiddenVectors; vectorIdx += nGroupThreads) {
          if constexpr (DataType == DispatchDataType::MXFP8_E4M3) {
            uint8_t scale = 0;
            stagedTokens[vectorIdx] = quantizeBf16x8ToMxfp8(inputTokens[vectorIdx], scale, laneIdx);
            if (laneIdx % 4 == 0) staged[HiddenBytes + vectorIdx / 4] = scale;
          } else {
            stagedTokens[vectorIdx] = quantizeBf16x8ToStaticFp8(inputTokens[vectorIdx], workload.dispatchScale_);
          }
        }
        if constexpr (DataType == DispatchDataType::MXFP8_E4M3 && ScaleBytes % 16 != 0) {
          if (groupThreadIdx == 0) *reinterpret_cast<uint64_t*>(staged + HiddenBytes + ScaleBytes) = 0;
        }
      }
    } else if (groupThreadIdx == 0) {
      barrier.arriveAndExpect(HiddenBytes);
      mscclpp::bulkLoad(staged, static_cast<const uint8_t*>(input) + static_cast<size_t>(tokenIdx) * HiddenBytes,
                        HiddenBytes, barrier);
    }

    RankMajorRoute route{-1, -1, false, -1};
    float weight = 0.0f;
    bool isRemote = false;
    if (subWarpIdx == 0) {
      route = prepareRankMajorRoute(workspace, routes, tokenIdx, nTopk, nLocalExperts, workload.maxTokensPerRank_,
                                    laneIdx, workload.numExperts_);
      weight = route.expertIdx >= 0 ? (weights == nullptr ? 1.0f : weights[tokenIdx * nTopk + laneIdx]) : 0.0f;
      isRemote = route.dstRank >= 0 && !transport.isIntraDomainPeer(route.dstRank);
      const bool hasRemote = __any_sync(0xffffffff, isRemote);
      int remoteTokenIdx = -1;
      if (laneIdx == 0 && hasRemote) remoteTokenIdx = atomicAdd(&hierarchicalCtx.dispatchScratch_->nRemoteTokens, 1);
      remoteTokenIdx = __shfl_sync(0xffffffff, remoteTokenIdx, 0);
      if (laneIdx == 0) {
        hierarchicalCtx.combineRemoteTokenIndices_[tokenIdx] = remoteTokenIdx;
        groupRemoteTokenIndices[groupIdx] = remoteTokenIdx;
      }
      if (hasRemote && laneIdx < nTopk && !hierarchicalCtx.mrcDispatchCodec_) {
        EP_DEVICE_ASSERT(remoteTokenIdx < hierarchicalCtx.maxTokensPerRank_);
        auto* sendToken = static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_) +
                          static_cast<size_t>(remoteTokenIdx) * gateway.tokenBytes();
        const InterDomainDispatchPayload payload(sendToken, Hidden, nTopk, sizeof(ElementType), ScaleBytes);
        payload.expertIds_[laneIdx] = route.expertIdx;
        payload.topkWeights_[laneIdx] = weight;
        payload.dstSlots_[laneIdx] = route.destinationSlot;
      }
    }

    if (!quantizeInput && groupThreadIdx == 0) barrier.wait(phase);
    mscclpp::bulkFence();
    syncNamedBarrier(groupBarrierId, nGroupThreads);

    if (hierarchicalCtx.mrcDispatchCodec_) {
      if (subWarpIdx == 0 && groupRemoteTokenIndices[groupIdx] >= 0) {
        static_assert(PayloadBytes % sizeof(uint16_t) == 0);
        constexpr int CodecHiddenU16 = static_cast<int>(PayloadBytes / sizeof(uint16_t));
        codec::epcdFusedEncodeTokenWarp<CodecHiddenU16>(
            reinterpret_cast<const uint16_t*>(staged), static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_),
            &hierarchicalCtx.dispatchScratch_->codecPayloadCursor,
            static_cast<uint32_t>(groupRemoteTokenIndices[groupIdx]), static_cast<uint32_t>(workload.numTokens_),
            static_cast<uint32_t>(nTopk), static_cast<uint32_t>(context->numRanks_), route.expertIdx, weight,
            route.destinationSlot, static_cast<uint32_t>(laneIdx));
      }
    } else {
      gateway.enqueue<Gateway::Scope::ThreadGroup, PayloadBytes>(
          groupRemoteTokenIndices[groupIdx], staged, groupThreadIdx, nGroupThreads,
          [&] { syncNamedBarrier(groupBarrierId, nGroupThreads); });
    }

    if (subWarpIdx == 0) {
      const bool isLocalLeader = route.dstRank >= 0 && route.isLeader && !isRemote;
      sendTokenIntraDomain<Hidden, DataType>(output, outputScales, outputIds, outputWeights, staged, transport.rank_,
                                             route.dstRank, route.destinationSlot, route.expertIdx, weight,
                                             isLocalLeader, workload, transport);
      if (isLocalLeader) {
        (void)mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(
            workspace.dispatchRankPayloadCompletions_ + route.dstRank, 1, mscclpp::memoryOrderRelease);
      }
    }
    if (tokenIdx + tokenStride < workload.numTokens_) {
      syncNamedBarrier(groupBarrierId, nGroupThreads);
    }
  }
  if (subWarpIdx == 0 && hierarchicalCtx.mrc_) __threadfence_system();
  if (!quantizeInput && groupThreadIdx == 0) barrier.invalidate();
}

// One-warp-per-token TMA-enqueued producer for non-quantizing fused MRC dispatch: fuses local
// dispatchSendBuffer_ TMA bulkStore and intra-domain NVLink TMA bulkStores into one TMA batch
// overlapped with sendTokenMetaIntraDomain, eliminating gateway.enqueue's manual copy and group barriers.
template <int Hidden, DispatchDataType DataType>
MSCCLPP_DEVICE_INLINE void dispatchProduceWarp(void* output, int* outputIds, float* outputWeights, const void* input,
                                               const int64_t* routes, const float* weights, const Workload& workload,
                                               const DeviceContext* context, const TransportView& transport,
                                               const Gateway& gateway, uint8_t* sharedMemory, int producerIdx,
                                               int nProducers, int nProduceWarps) {
  static_assert(DataType != DispatchDataType::MXFP8_E4M3);
  using ElementType = DispatchElementType<DataType>;
  constexpr size_t HiddenBytes = static_cast<size_t>(Hidden) * sizeof(ElementType);
  constexpr size_t PayloadBytes = InterDomainDispatchPayload::payloadBytes(Hidden, sizeof(ElementType), 0);
  const int warpIdx = static_cast<int>(threadIdx.x) / WARP_SIZE;
  if (warpIdx >= nProduceWarps) return;
  const int laneIdx = getLaneId();
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  const int nTopk = workload.numTopk_;
  const int nLocalExperts = workload.numExperts_ / context->numRanks_;
  auto* workspaces = reinterpret_cast<WarpForwardWorkspace<HiddenBytes, 0>*>(
      sharedMemory + dispatchSharedControlBytes(context->numRanks_, true));
  auto& ws = workspaces[warpIdx];
  const GatewayWorker worker(producerIdx, nProducers, warpIdx, nProduceWarps);
  const int firstTokenIdx = worker.first;
  const int tokenStride = worker.stride;
  if (firstTokenIdx >= workload.numTokens_) return;

  if (laneIdx == 0) ws.barrier.init();
  uint32_t phase = 0;
  WorkspaceView workspace(context->workspace_, context->numRanks_, workload.numExperts_);
  for (int tokenIdx = firstTokenIdx; tokenIdx < workload.numTokens_; tokenIdx += tokenStride) {
    if (laneIdx == 0) {
      ws.barrier.arriveAndExpect(HiddenBytes);
      mscclpp::bulkLoad(ws.staged, static_cast<const uint8_t*>(input) + static_cast<size_t>(tokenIdx) * HiddenBytes,
                        HiddenBytes, ws.barrier);
    }

    const RankMajorRoute route = prepareRankMajorRoute(workspace, routes, tokenIdx, nTopk, nLocalExperts,
                                                       workload.maxTokensPerRank_, laneIdx, workload.numExperts_);
    const float weight =
        route.expertIdx >= 0 ? (weights == nullptr ? 1.0f : weights[tokenIdx * nTopk + laneIdx]) : 0.0f;
    const bool isRemote = route.dstRank >= 0 && !transport.isIntraDomainPeer(route.dstRank);
    const bool hasRemote = __any_sync(0xffffffff, isRemote);
    int remoteTokenIdx = -1;
    if (laneIdx == 0 && hasRemote) remoteTokenIdx = atomicAdd(&hierarchicalCtx.dispatchScratch_->nRemoteTokens, 1);
    remoteTokenIdx = __shfl_sync(0xffffffff, remoteTokenIdx, 0);
    if (laneIdx == 0) hierarchicalCtx.combineRemoteTokenIndices_[tokenIdx] = remoteTokenIdx;
    const bool useCodec = hierarchicalCtx.mrcDispatchCodec_;
    uint8_t* sendToken = nullptr;
    if (hasRemote) {
      EP_DEVICE_ASSERT(remoteTokenIdx >= 0 && remoteTokenIdx < hierarchicalCtx.maxTokensPerRank_);
      if (!useCodec) {
        sendToken = static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_) +
                    static_cast<size_t>(remoteTokenIdx) * gateway.tokenBytes();
        if (laneIdx < nTopk) {
          const InterDomainDispatchPayload payload(sendToken, Hidden, nTopk, sizeof(ElementType), 0);
          payload.expertIds_[laneIdx] = route.expertIdx;
          payload.topkWeights_[laneIdx] = weight;
          payload.dstSlots_[laneIdx] = route.destinationSlot;
        }
      }
    }

    if (laneIdx == 0) ws.barrier.wait(phase);
    __syncwarp();
    mscclpp::bulkFence();

    const bool enqueueRemote = (laneIdx == 0) && hasRemote && !useCodec;
    const bool isLocalLeader = route.dstRank >= 0 && route.isLeader && !isRemote;
    if (enqueueRemote) {
      mscclpp::bulkStore(sendToken, ws.staged, PayloadBytes);
    }
    if (isLocalLeader) {
      EP_DEVICE_ASSERT(route.destinationSlot >= 0 && route.destinationSlot < workload.maxTokensPerRank_);
      auto* dstBuffer = static_cast<uint8_t*>(transport.mappedBuffer(output, route.dstRank));
      const size_t dstTokenIdx =
          static_cast<size_t>(transport.rank_) * workload.maxTokensPerRank_ + route.destinationSlot;
      mscclpp::bulkStore(dstBuffer + dstTokenIdx * HiddenBytes, ws.staged, HiddenBytes);
    }
    if (enqueueRemote || isLocalLeader) {
      mscclpp::bulkStoreCommit();
    }
    const unsigned int leaderMask = __ballot_sync(0xffffffff, isLocalLeader);
    const int outputExpertIdx =
        workload.emitLocalExpertIds_ && route.expertIdx >= 0 ? route.expertIdx % nLocalExperts : route.expertIdx;
    sendTokenMetaIntraDomain(transport, outputIds, outputWeights, transport.rank_, route.dstRank, route.destinationSlot,
                             outputExpertIdx, weight, leaderMask, nTopk, workload.maxTokensPerRank_,
                             workload.invalidTokenExpertId_);
    if (useCodec && hasRemote) {
      static_assert(PayloadBytes % sizeof(uint16_t) == 0);
      constexpr int CodecHiddenU16 = static_cast<int>(PayloadBytes / sizeof(uint16_t));
      codec::epcdFusedEncodeTokenWarp<CodecHiddenU16>(
          reinterpret_cast<const uint16_t*>(ws.staged), static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_),
          &hierarchicalCtx.dispatchScratch_->codecPayloadCursor, static_cast<uint32_t>(remoteTokenIdx),
          static_cast<uint32_t>(workload.numTokens_), static_cast<uint32_t>(nTopk),
          static_cast<uint32_t>(context->numRanks_), route.expertIdx, weight, route.destinationSlot,
          static_cast<uint32_t>(laneIdx));
    }
    if (enqueueRemote || isLocalLeader) {
      mscclpp::bulkStoreWait();
    }
    __syncwarp();
  }
  // Ensure this warp's intra-domain IPC metadata writes are visible before the last CTA signals peers.
  __threadfence_system();
  if (laneIdx == 0) ws.barrier.invalidate();
}

// Warps after the QP posters publish intra-domain token counts and signal peers once local TMA stores complete.
MSCCLPP_DEVICE_INLINE void dispatchPublishIntraDomain(void* recvBuffer, const int* rankTokenCounts,
                                                      const TransportView& transport, const WorkspaceView& workspace,
                                                      int nQps, uint32_t flag) {
  const int dstRank = static_cast<int>(threadIdx.x) - nQps * WARP_SIZE;
  if (dstRank < 0 || dstRank >= transport.numRanks_ || !transport.isIntraDomainPeer(dstRank)) return;

  const int nTokens = rankTokenCounts[dstRank];
  auto* counts = static_cast<mscclpp::LL8Packet*>(transport.mappedBuffer(recvBuffer, dstRank));
  counts[transport.rank_].write(nTokens, flag);
  if (nTokens == 0) return;

  waitAtLeast<mscclpp::scopeDevice>(workspace.dispatchRankPayloadCompletions_ + dstRank, nTokens);
  if (transport.isSelf(dstRank)) {
    workspace.dispatchLocalPayloadReady_->release();
  } else {
    transport.baseMemoryChannels_[dstRank].signal();
  }
}

// Block 0 counts routes, publishes intra-domain readiness, and posts gateway RDMA transfers concurrently.
MSCCLPP_DEVICE_INLINE void dispatchControl(const int64_t* routes, const Workload& workload, void* recvBuffer,
                                           const DeviceContext* context, const TransportView& transport,
                                           Gateway& gateway, uint32_t flag, int* rankTokenCounts) {
  const int nRanks = context->numRanks_;
  const int laneIdx = getLaneId();
  const int warpIdx = static_cast<int>(threadIdx.x) / WARP_SIZE;
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  auto* state = hierarchicalCtx.dispatchControl_;
  const int nQps = transport.portChannelCtx_->numQpsPerPeer;
  __shared__ int nRemoteTokens;
  WorkspaceView workspace(context->workspace_, nRanks, workload.numExperts_);
  const Gateway combineGateway(transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_, 0,
                               hierarchicalCtx.combineSendBuffer_, hierarchicalCtx.combineRecvBuffer_,
                               hierarchicalCtx.combineControl_->qpSignals, hierarchicalCtx.combineChunkReady_, nullptr,
                               hierarchicalCtx.combineChunkLoadReady_);

  for (int peerIdx = threadIdx.x; peerIdx < nRanks; peerIdx += blockDim.x) rankTokenCounts[peerIdx] = 0;
  if (threadIdx.x == 0) nRemoteTokens = 0;
  combineGateway.reset<Gateway::Scope::ThreadGroup>(hierarchicalCtx.maxTokensPerRank_, static_cast<int>(threadIdx.x),
                                                    static_cast<int>(blockDim.x));
  __syncthreads();
  dispatchCountRoutes(routes, workload, transport, rankTokenCounts, nRemoteTokens);
  __syncthreads();

  for (int peerIdx = threadIdx.x; peerIdx < nRanks; peerIdx += blockDim.x) {
    state->sendHeader.nTokensPerRank[peerIdx].write(rankTokenCounts[peerIdx], flag);
  }
  if (threadIdx.x == 0) {
    state->sendHeader.nRemoteTokens.write(nRemoteTokens, flag);
  }
  __syncthreads();

  dispatchPublishIntraDomain(recvBuffer, rankTokenCounts, transport, workspace, nQps, flag);
  if (hierarchicalCtx.mrc_) return;
  if (warpIdx < nQps && laneIdx == 0) {
    const int chanId = warpIdx;
    const bool isControlChan = chanId == HierarchicalDispatchControlChanId;
    if (isControlChan) {
      gateway.postPackets(chanId, state->recvHeader.packets(), state->sendHeader.packets(),
                          InterDomainDispatchHeader::nPackets(nRanks));
    }
    gateway.postChunks(chanId, nRemoteTokens, /*flushChannel=*/!isControlChan);
    if (isControlChan) {
      gateway.waitForward();
      gateway.signalForwardComplete(chanId);
    }
  }
}

// Last-CTA control handoff for fused MRC dispatch: reuse exact route counts already accumulated by dispatchProduce.
MSCCLPP_DEVICE_INLINE void dispatchControlFromScratch(const Workload& workload, void* recvBuffer,
                                                      const DeviceContext* context, const TransportView& transport,
                                                      uint32_t flag, bool resetCombineGateway = true,
                                                      uint32_t codecHiddenU16 = 0) {
  const int nRanks = context->numRanks_;
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  auto* state = hierarchicalCtx.dispatchControl_;
  WorkspaceView workspace(context->workspace_, nRanks, workload.numExperts_);
  if (resetCombineGateway) {
    const Gateway combineGateway(transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_, 0,
                                 hierarchicalCtx.combineSendBuffer_, hierarchicalCtx.combineRecvBuffer_,
                                 hierarchicalCtx.combineControl_->qpSignals, hierarchicalCtx.combineChunkReady_,
                                 nullptr, hierarchicalCtx.combineChunkLoadReady_);
    combineGateway.reset<Gateway::Scope::ThreadGroup>(hierarchicalCtx.maxTokensPerRank_, static_cast<int>(threadIdx.x),
                                                      static_cast<int>(blockDim.x));
  }
  for (int peerIdx = static_cast<int>(threadIdx.x); peerIdx < nRanks; peerIdx += static_cast<int>(blockDim.x)) {
    const int nTokens = workspace.dispatchRankPayloadSlots_[peerIdx];
    if (hierarchicalCtx.mrcDispatchCodec_) {
      auto* rankCounts = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_) +
                                                    codec::EpcdHeaderBytes);
      rankCounts[peerIdx] = nTokens;
    } else {
      state->sendHeader.nTokensPerRank[peerIdx].write(nTokens, flag);
    }
    if (transport.isIntraDomainPeer(peerIdx)) {
      auto* counts = static_cast<mscclpp::LL8Packet*>(transport.mappedBuffer(recvBuffer, peerIdx));
      counts[transport.rank_].write(nTokens, flag);
      if (nTokens > 0) {
        if (transport.isSelf(peerIdx)) {
          workspace.dispatchLocalPayloadReady_->release();
        } else {
          transport.baseMemoryChannels_[peerIdx].signal();
        }
      }
    }
  }
  if (hierarchicalCtx.mrcDispatchCodec_) {
    const uint32_t nRemote = static_cast<uint32_t>(hierarchicalCtx.dispatchScratch_->nRemoteTokens);
    codec::epcdFusedFinalizeFrame(
        static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_),
        &hierarchicalCtx.dispatchScratch_->codecPayloadCursor, &hierarchicalCtx.dispatchScratch_->codecSendBytes,
        nRemote, static_cast<uint32_t>(workload.numTokens_), codecHiddenU16, static_cast<uint32_t>(workload.numTopk_),
        static_cast<uint32_t>(nRanks), static_cast<uint64_t>(flag), static_cast<uint32_t>(transport.rank_),
        static_cast<uint32_t>(hierarchicalCtx.gatewayRank_), hierarchicalCtx.dispatchCodecFrameCap_,
        static_cast<uint32_t>(threadIdx.x), static_cast<uint32_t>(blockDim.x));
    __syncthreads();
    if (threadIdx.x == 0) __threadfence_system();
  } else if (threadIdx.x == 0) {
    state->sendHeader.nRemoteTokens.write(hierarchicalCtx.dispatchScratch_->nRemoteTokens, flag);
  }
}

// Block-cooperative (256-thread) MRC producer for D#0 (hierarchicalDispatchKernelMrc):
// - CTA 0 overlaps combineGateway.reset() on Warps 1..7 with Warp 0's TMA bulkLoad + route prep.
// - Fires async NVLink TMA bulkStore BEFORE epcdFusedEncodeTokenBlock so NVLink DMA overlaps 100%
//   with the 256-thread RLE encode.
// - Issues exactly 1 __threadfence_system() per CTA (tid == 0) instead of 32 lanes per CTA.
template <int Hidden, DispatchDataType DataType, int NThreads>
MSCCLPP_DEVICE_INLINE void dispatchProduceBlock(void* output, int* outputIds, float* outputWeights, const void* input,
                                                const int64_t* routes, const float* weights, const Workload& workload,
                                                const DeviceContext* context, const TransportView& transport,
                                                const Gateway& gateway, uint8_t* sharedMemory, int producerIdx,
                                                int nProducers) {
  static_assert(DataType == DispatchDataType::BF16 || DataType == DispatchDataType::FP8_E4M3_STATIC);
  static_assert(NThreads >= 64 && NThreads % WARP_SIZE == 0);
  using ElementType = DispatchElementType<DataType>;
  constexpr size_t HiddenBytes = static_cast<size_t>(Hidden) * sizeof(ElementType);
  constexpr size_t PayloadBytes = InterDomainDispatchPayload::payloadBytes(Hidden, sizeof(ElementType), 0);
  const int tid = static_cast<int>(threadIdx.x);
  const int laneIdx = getLaneId();
  const int warpIdx = tid / WARP_SIZE;
  const int nTopk = workload.numTopk_;
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  const int nLocalExperts = workload.numExperts_ / context->numRanks_;
  auto* workspaces = reinterpret_cast<WarpForwardWorkspace<HiddenBytes, 0>*>(
      sharedMemory + dispatchSharedControlBytes(context->numRanks_, true));
  auto& ws = workspaces[0];
  WorkspaceView workspace(context->workspace_, context->numRanks_, workload.numExperts_);

  if (producerIdx >= workload.numTokens_) {
    if (producerIdx == 0) {
      const Gateway combineGateway(transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_, 0,
                                   hierarchicalCtx.combineSendBuffer_, hierarchicalCtx.combineRecvBuffer_,
                                   hierarchicalCtx.combineControl_->qpSignals, hierarchicalCtx.combineChunkReady_,
                                   nullptr, hierarchicalCtx.combineChunkLoadReady_);
      combineGateway.reset<Gateway::Scope::ThreadGroup>(hierarchicalCtx.maxTokensPerRank_, tid, NThreads);
      __syncthreads();
    }
    return;
  }

  __shared__ bool sHasRemote;
  __shared__ bool sHasLocal;
  __shared__ int sRemoteTokenIdx;
  if (tid == 0) {
    ws.barrier.init();
    sHasLocal = false;
  }
  __syncthreads();
  uint32_t phase = 0;
  const bool useCodec = hierarchicalCtx.mrcDispatchCodec_;

  for (int tokenIdx = producerIdx; tokenIdx < workload.numTokens_; tokenIdx += nProducers) {
    RankMajorRoute route{-1, -1, false, -1};
    float weight = 0.0f;
    bool isRemote = false;
    bool hasRemote = false;
    int remoteTokenIdx = -1;
    uint8_t* sendToken = nullptr;

    if (warpIdx == 0) {
      if (laneIdx == 0) {
        ws.barrier.arriveAndExpect(HiddenBytes);
        mscclpp::bulkLoad(ws.staged, static_cast<const uint8_t*>(input) + static_cast<size_t>(tokenIdx) * HiddenBytes,
                          HiddenBytes, ws.barrier);
      }
      route = prepareRankMajorRoute(workspace, routes, tokenIdx, nTopk, nLocalExperts, workload.maxTokensPerRank_,
                                    laneIdx, workload.numExperts_);
      weight = route.expertIdx >= 0 ? (weights == nullptr ? 1.0f : weights[tokenIdx * nTopk + laneIdx]) : 0.0f;
      isRemote = route.dstRank >= 0 && !transport.isIntraDomainPeer(route.dstRank);
      hasRemote = __any_sync(0xffffffff, isRemote);
      if (laneIdx == 0 && hasRemote) remoteTokenIdx = atomicAdd(&hierarchicalCtx.dispatchScratch_->nRemoteTokens, 1);
      remoteTokenIdx = __shfl_sync(0xffffffff, remoteTokenIdx, 0);
      if (laneIdx == 0) {
        hierarchicalCtx.combineRemoteTokenIndices_[tokenIdx] = remoteTokenIdx;
        sHasRemote = hasRemote;
        sRemoteTokenIdx = remoteTokenIdx;
      }
      if (hasRemote) {
        EP_DEVICE_ASSERT(remoteTokenIdx >= 0 && remoteTokenIdx < hierarchicalCtx.maxTokensPerRank_);
        if (!useCodec) {
          sendToken = static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_) +
                      static_cast<size_t>(remoteTokenIdx) * gateway.tokenBytes();
          if (laneIdx < nTopk) {
            const InterDomainDispatchPayload payload(sendToken, Hidden, nTopk, sizeof(ElementType), 0);
            payload.expertIds_[laneIdx] = route.expertIdx;
            payload.topkWeights_[laneIdx] = weight;
            payload.dstSlots_[laneIdx] = route.destinationSlot;
          }
        }
      }
      if (laneIdx == 0) ws.barrier.wait(phase);
    } else if (producerIdx == 0 && tokenIdx == producerIdx) {
      // Overlap combineGateway.reset() on Warps 1..7 behind Warp 0's first TMA bulkLoad.
      const Gateway combineGateway(transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_, 0,
                                   hierarchicalCtx.combineSendBuffer_, hierarchicalCtx.combineRecvBuffer_,
                                   hierarchicalCtx.combineControl_->qpSignals, hierarchicalCtx.combineChunkReady_,
                                   nullptr, hierarchicalCtx.combineChunkLoadReady_);
      combineGateway.reset<Gateway::Scope::ThreadGroup>(hierarchicalCtx.maxTokensPerRank_, tid - WARP_SIZE,
                                                        NThreads - WARP_SIZE);
    }

    __syncthreads();
    mscclpp::bulkFence();

    // Immediately fire async NVLink TMA bulkStore on Warp 0 so it overlaps with 256-thread EPC-D encode.
    const bool enqueueRemote = (warpIdx == 0) && (laneIdx == 0) && hasRemote && !useCodec;
    const bool isLocalLeader = (warpIdx == 0) && route.dstRank >= 0 && route.isLeader && !isRemote;
    if (warpIdx == 0) {
      if (enqueueRemote) {
        mscclpp::bulkStore(sendToken, ws.staged, PayloadBytes);
      }
      if (isLocalLeader) {
        EP_DEVICE_ASSERT(route.destinationSlot >= 0 && route.destinationSlot < workload.maxTokensPerRank_);
        auto* dstBuffer = static_cast<uint8_t*>(transport.mappedBuffer(output, route.dstRank));
        const size_t dstTokenIdx =
            static_cast<size_t>(transport.rank_) * workload.maxTokensPerRank_ + route.destinationSlot;
        mscclpp::bulkStore(dstBuffer + dstTokenIdx * HiddenBytes, ws.staged, HiddenBytes);
      }
      if (enqueueRemote || isLocalLeader) {
        mscclpp::bulkStoreCommit();
      }
    }

    if (useCodec && sHasRemote) {
      static_assert(PayloadBytes % sizeof(uint16_t) == 0);
      constexpr int CodecHiddenU16 = static_cast<int>(PayloadBytes / sizeof(uint16_t));
      codec::epcdFusedEncodeTokenBlock<CodecHiddenU16, NThreads>(
          reinterpret_cast<const uint16_t*>(ws.staged), static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_),
          &hierarchicalCtx.dispatchScratch_->codecPayloadCursor, static_cast<uint32_t>(sRemoteTokenIdx),
          static_cast<uint32_t>(workload.numTokens_), static_cast<uint32_t>(nTopk),
          static_cast<uint32_t>(context->numRanks_), route.expertIdx, weight, route.destinationSlot,
          static_cast<uint32_t>(tid));
    }

    if (warpIdx == 0) {
      const unsigned int leaderMask = __ballot_sync(0xffffffff, isLocalLeader);
      if (leaderMask != 0u) {
        if (laneIdx == 0) sHasLocal = true;
        const int outputExpertIdx =
            workload.emitLocalExpertIds_ && route.expertIdx >= 0 ? route.expertIdx % nLocalExperts : route.expertIdx;
        sendTokenMetaIntraDomain(transport, outputIds, outputWeights, transport.rank_, route.dstRank,
                                 route.destinationSlot, outputExpertIdx, weight, leaderMask, nTopk,
                                 workload.maxTokensPerRank_, workload.invalidTokenExpertId_);
      }
      if (enqueueRemote || isLocalLeader) {
        mscclpp::bulkStoreWait();
      }
    }
    __syncthreads();
  }

  // Ensure this CTA's intra-domain IPC metadata writes are visible before the last CTA signals peers.
  if (warpIdx == 0 && sHasLocal) {
    __threadfence_system();
    __syncwarp();
  }
  if (tid == 0) {
    ws.barrier.invalidate();
  }
}

// Phase-1A/Phase-1B PDL producer for D#0 (numTokens <= gridDim.x):
// - Phase 1A: TMA bulkLoad + route prep + non-blocking NVLink TMA bulkStore enqueue + 256-thread EPC-D encode.
//   Last CTA finalizes the RDMA frame, fences, sets dispatchSendReady = 1, and every CTA triggers PDL
//   so D#1 launches immediately (~5 us into D#0) without waiting for NVLink bulkStoreWait or metadata writes!
// - Phase 1B (overlapped 100% with D#1 RDMA): intra-domain metadata writes, NVLink bulkStoreWait, and
//   intra-domain LL8Packet count + IPC signal publication.
template <int Hidden, DispatchDataType DataType, int NThreads>
MSCCLPP_DEVICE_INLINE void dispatchProduceBlockPdl(void* output, int* outputIds, float* outputWeights,
                                                   const void* input, const int64_t* routes, const float* weights,
                                                   const Workload& workload, void* recvBuffer,
                                                   const DeviceContext* context, const TransportView& transport,
                                                   const Gateway& gateway, uint32_t flag, uint8_t* sharedMemory,
                                                   int producerIdx, int nProducers) {
  static_assert(DataType == DispatchDataType::BF16 || DataType == DispatchDataType::FP8_E4M3_STATIC);
  static_assert(NThreads >= 64 && NThreads % WARP_SIZE == 0);
  using ElementType = DispatchElementType<DataType>;
  constexpr size_t HiddenBytes = static_cast<size_t>(Hidden) * sizeof(ElementType);
  constexpr size_t PayloadBytes = InterDomainDispatchPayload::payloadBytes(Hidden, sizeof(ElementType), 0);
  static_assert(PayloadBytes % sizeof(uint16_t) == 0);
  constexpr uint32_t CodecHiddenU16 = static_cast<uint32_t>(PayloadBytes / sizeof(uint16_t));
  const int tid = static_cast<int>(threadIdx.x);
  const int laneIdx = getLaneId();
  const int warpIdx = tid / WARP_SIZE;
  const int nTopk = workload.numTopk_;
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  const int nLocalExperts = workload.numExperts_ / context->numRanks_;
  auto* workspaces = reinterpret_cast<WarpForwardWorkspace<HiddenBytes, 0>*>(
      sharedMemory + dispatchSharedControlBytes(context->numRanks_, true));
  auto& ws = workspaces[0];
  WorkspaceView workspace(context->workspace_, context->numRanks_, workload.numExperts_);
  const bool useCodec = hierarchicalCtx.mrcDispatchCodec_;
  const bool hasToken = producerIdx < workload.numTokens_;
  uint64_t* prof = (tid == 0 && hierarchicalCtx.dispatchProfileBuffer_ != nullptr)
                       ? dispatchProfileSlot(hierarchicalCtx.dispatchProfileBuffer_, static_cast<uint64_t>(flag))
                       : nullptr;
  uint64_t tEntry = 0u;
  uint64_t tLoadDone = 0u;
  uint64_t tEncodeDone = 0u;
  uint64_t tAtomicDone = 0u;
  if (prof != nullptr) {
    tEntry = readGlobalTimerNs();
    if (producerIdx == 0) {
      mscclpp::atomicStore<uint64_t, mscclpp::scopeDevice>(&hierarchicalCtx.dispatchProfileBuffer_[0],
                                                           static_cast<uint64_t>(flag), mscclpp::memoryOrderRelease);
      prof[kProfEpoch] = static_cast<uint64_t>(flag);
      prof[kProfD0Cta0Entry] = tEntry;
    }
  }

  __shared__ bool sHasRemote;
  __shared__ int sRemoteTokenIdx;
  RankMajorRoute route{-1, -1, false, -1};
  float weight = 0.0f;
  bool isRemote = false;
  bool isLocalLeader = false;

  if (hasToken) {
    if (tid == 0) {
      ws.barrier.init();
    }
    uint32_t phase = 0;
    bool hasRemote = false;
    int remoteTokenIdx = -1;
    uint8_t* sendToken = nullptr;

    if (warpIdx == 0) {
      if (laneIdx == 0) {
        ws.barrier.arriveAndExpect(HiddenBytes);
        mscclpp::bulkLoad(ws.staged,
                          static_cast<const uint8_t*>(input) + static_cast<size_t>(producerIdx) * HiddenBytes,
                          HiddenBytes, ws.barrier);
      }
      route = prepareRankMajorRoute(workspace, routes, producerIdx, nTopk, nLocalExperts, workload.maxTokensPerRank_,
                                    laneIdx, workload.numExperts_);
      weight = route.expertIdx >= 0 ? (weights == nullptr ? 1.0f : weights[producerIdx * nTopk + laneIdx]) : 0.0f;
      isRemote = route.dstRank >= 0 && !transport.isIntraDomainPeer(route.dstRank);
      hasRemote = __any_sync(0xffffffff, isRemote);
      if (laneIdx == 0 && hasRemote) remoteTokenIdx = atomicAdd(&hierarchicalCtx.dispatchScratch_->nRemoteTokens, 1);
      remoteTokenIdx = __shfl_sync(0xffffffff, remoteTokenIdx, 0);
      if (laneIdx == 0) {
        hierarchicalCtx.combineRemoteTokenIndices_[producerIdx] = remoteTokenIdx;
        sHasRemote = hasRemote;
        sRemoteTokenIdx = remoteTokenIdx;
      }
      if (hasRemote && !useCodec) {
        EP_DEVICE_ASSERT(remoteTokenIdx >= 0 && remoteTokenIdx < hierarchicalCtx.maxTokensPerRank_);
        sendToken = static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_) +
                    static_cast<size_t>(remoteTokenIdx) * gateway.tokenBytes();
        if (laneIdx < nTopk) {
          const InterDomainDispatchPayload payload(sendToken, Hidden, nTopk, sizeof(ElementType), 0);
          payload.expertIds_[laneIdx] = route.expertIdx;
          payload.topkWeights_[laneIdx] = weight;
          payload.dstSlots_[laneIdx] = route.destinationSlot;
        }
      }
      if (laneIdx == 0) ws.barrier.wait(phase);
    }

    __syncthreads();
    mscclpp::bulkFence();
    if (prof != nullptr) {
      tLoadDone = readGlobalTimerNs();
      if (producerIdx == 0) prof[kProfD0Cta0LoadDone] = tLoadDone;
    }
    // Trigger D#1 right after token load (~2.4 us) instead of t=0: D#1's ~2.2 us hardware launch
    // still finishes before D#0_last finalizes the frame (~5.2-5.5 us), while avoiding 7 us of
    // unthrottled D#1 L2 spin contention during D#0 load + encode.
    pdlTriggerLaunchCompletion();

    isLocalLeader = (warpIdx == 0) && route.dstRank >= 0 && route.isLeader && !isRemote;
    if (warpIdx == 0 && !useCodec && laneIdx == 0 && hasRemote) {
      // Non-codec path must complete local HBM sendToken TMA store before Phase 1A triggers D#1.
      mscclpp::bulkStore(sendToken, ws.staged, PayloadBytes);
      mscclpp::bulkStoreCommit();
      mscclpp::bulkStoreWait();
    }

    // Keep Phase 1A free of intra-domain NVLink TMA traffic so D#0_last finalizes the tiny EPC-D
    // frame (~15 KiB) quickly. epcdFusedEncodeTokenBlock guarantees all CTA remote-frame writes are
    // visible to tid == 0 on return (without needing an extra trailing __syncthreads() on 1-run RLE).
    if (useCodec && sHasRemote) {
      codec::epcdFusedEncodeTokenBlock<static_cast<int>(CodecHiddenU16), NThreads>(
          reinterpret_cast<const uint16_t*>(ws.staged), static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_),
          &hierarchicalCtx.dispatchScratch_->codecPayloadCursor, static_cast<uint32_t>(sRemoteTokenIdx),
          static_cast<uint32_t>(workload.numTokens_), static_cast<uint32_t>(nTopk),
          static_cast<uint32_t>(context->numRanks_), route.expertIdx, weight, route.destinationSlot,
          static_cast<uint32_t>(tid));
    }
    if (prof != nullptr) {
      tEncodeDone = readGlobalTimerNs();
      if (producerIdx == 0) prof[kProfD0Cta0EncodeDone] = tEncodeDone;
    }
  } else {
    pdlTriggerLaunchCompletion();
  }

  // Phase 1A completion: warp 0 atomically tracks remote-pack completion and broadcasts isLast via
  // __shfl_sync (avoiding a full-CTA __syncthreads() on the D#0_last critical path). D#1 spins on
  // dispatchSendReady (Acquire, device scope) and executes SYNC_SCOPE_SYS inside DOCA submit_bf/db.
  bool isLastRemotePack = false;
  if (warpIdx == 0) {
    if (laneIdx == 0) {
      isLastRemotePack =
          mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(&hierarchicalCtx.dispatchScratch_->nCompletedRemotePack, 1,
                                                             mscclpp::memoryOrderAcqRel) == nProducers - 1;
      if (prof != nullptr) {
        tAtomicDone = readGlobalTimerNs();
        if (producerIdx == 0) prof[kProfD0Cta0AtomicDone] = tAtomicDone;
        if (isLastRemotePack) {
          prof[kProfD0LastEntry] = tEntry;
          prof[kProfD0LastLoadDone] = tLoadDone;
          prof[kProfD0LastEncodeDone] = tEncodeDone;
          prof[kProfD0LastAtomicDone] = tAtomicDone;
        }
      }
    }
    isLastRemotePack = __shfl_sync(0xffffffff, isLastRemotePack, 0);
    if (prof != nullptr) {
      const uint64_t tTrig = readGlobalTimerNs();
      if (producerIdx == 0) prof[kProfD0Cta0PdlTrig] = tTrig;
      if (isLastRemotePack) prof[kProfD0LastPdlTrig] = tTrig;
    }
    if (isLastRemotePack) {
      if (laneIdx == 0) hierarchicalCtx.dispatchScratch_->nCompletedRemotePack = 0;
      const int nRanks = context->numRanks_;
      auto* state = hierarchicalCtx.dispatchControl_;
      for (int peerIdx = laneIdx; peerIdx < nRanks; peerIdx += WARP_SIZE) {
        const int nTokens = workspace.dispatchRankPayloadSlots_[peerIdx];
        if (useCodec) {
          auto* rankCounts = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_) +
                                                        codec::EpcdHeaderBytes);
#if defined(MSCCLPP_DEVICE_CUDA)
          asm volatile("st.global.cg.s32 [%0], %1;" : : "l"(rankCounts + peerIdx), "r"(nTokens) : "memory");
#else
          rankCounts[peerIdx] = nTokens;
#endif
        } else {
          state->sendHeader.nTokensPerRank[peerIdx].write(nTokens, flag);
        }
      }
      uint32_t outBytes = 0u;
      if (useCodec) {
        const uint32_t nRemote = static_cast<uint32_t>(hierarchicalCtx.dispatchScratch_->nRemoteTokens);
        outBytes = codec::epcdFusedFinalizeFrame(
            static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_),
            &hierarchicalCtx.dispatchScratch_->codecPayloadCursor, &hierarchicalCtx.dispatchScratch_->codecSendBytes,
            nRemote, static_cast<uint32_t>(workload.numTokens_), CodecHiddenU16, static_cast<uint32_t>(nTopk),
            static_cast<uint32_t>(nRanks), static_cast<uint64_t>(flag), static_cast<uint32_t>(transport.rank_),
            static_cast<uint32_t>(hierarchicalCtx.gatewayRank_), hierarchicalCtx.dispatchCodecFrameCap_,
            static_cast<uint32_t>(laneIdx), static_cast<uint32_t>(WARP_SIZE), /*deferCursorReset=*/true);
      } else if (laneIdx == 0) {
        state->sendHeader.nRemoteTokens.write(hierarchicalCtx.dispatchScratch_->nRemoteTokens, flag);
      }
      __syncwarp();
      if (laneIdx == 0) {
        // Piggyback outBytes (>= EpcdHeaderBytes > 0) in dispatchSendReady for codec mode so D#1
        // avoids a second global load on the critical path; reset payloadCursor after signalling D#1.
        const int readyVal = useCodec ? static_cast<int>(outBytes) : 1;
        mscclpp::atomicStore<int, mscclpp::scopeDevice>(&hierarchicalCtx.dispatchScratch_->dispatchSendReady, readyVal,
                                                        mscclpp::memoryOrderRelease);
        if (useCodec) {
          hierarchicalCtx.dispatchScratch_->codecPayloadCursor = 0u;
        }
        if (prof != nullptr) prof[kProfD0LastFenceDone] = readGlobalTimerNs();
      }
    }
  }

  // Phase 1B (overlapped with D#1 RDMA): intra-domain NVLink TMA bulkStore, metadata writes,
  // combineGateway reset (only needed by Combine after D#2), bulkStoreWait, and IPC signal.
  if (hasToken) {
    if (warpIdx == 0) {
      if (isLocalLeader) {
        EP_DEVICE_ASSERT(route.destinationSlot >= 0 && route.destinationSlot < workload.maxTokensPerRank_);
        auto* dstBuffer = static_cast<uint8_t*>(transport.mappedBuffer(output, route.dstRank));
        const size_t dstTokenIdx =
            static_cast<size_t>(transport.rank_) * workload.maxTokensPerRank_ + route.destinationSlot;
        mscclpp::bulkStore(dstBuffer + dstTokenIdx * HiddenBytes, ws.staged, HiddenBytes);
        mscclpp::bulkStoreCommit();
      }
      const unsigned int leaderMask = __ballot_sync(0xffffffff, isLocalLeader);
      if (leaderMask != 0u) {
        const int outputExpertIdx =
            workload.emitLocalExpertIds_ && route.expertIdx >= 0 ? route.expertIdx % nLocalExperts : route.expertIdx;
        sendTokenMetaIntraDomain(transport, outputIds, outputWeights, transport.rank_, route.dstRank,
                                 route.destinationSlot, outputExpertIdx, weight, leaderMask, nTopk,
                                 workload.maxTokensPerRank_, workload.invalidTokenExpertId_);
      }
      if (isLocalLeader) {
        mscclpp::bulkStoreWait();
      }
      __syncwarp();
      __threadfence_system();
    } else if (producerIdx == 0) {
      const Gateway combineGateway(transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_, 0,
                                   hierarchicalCtx.combineSendBuffer_, hierarchicalCtx.combineRecvBuffer_,
                                   hierarchicalCtx.combineControl_->qpSignals, hierarchicalCtx.combineChunkReady_,
                                   nullptr, hierarchicalCtx.combineChunkLoadReady_);
      combineGateway.reset<Gateway::Scope::ThreadGroup>(hierarchicalCtx.maxTokensPerRank_, tid - WARP_SIZE,
                                                        NThreads - WARP_SIZE);
    }
    __syncthreads();
    if (tid == 0) {
      ws.barrier.invalidate();
    }
  } else if (producerIdx == 0) {
    const Gateway combineGateway(transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_, 0,
                                 hierarchicalCtx.combineSendBuffer_, hierarchicalCtx.combineRecvBuffer_,
                                 hierarchicalCtx.combineControl_->qpSignals, hierarchicalCtx.combineChunkReady_,
                                 nullptr, hierarchicalCtx.combineChunkLoadReady_);
    combineGateway.reset<Gateway::Scope::ThreadGroup>(hierarchicalCtx.maxTokensPerRank_, tid, NThreads);
    __syncthreads();
  }

  __shared__ bool sIsLastProducer;
  if (tid == 0) {
    sIsLastProducer =
        mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(&hierarchicalCtx.dispatchScratch_->nCompletedProducers, 1,
                                                           mscclpp::memoryOrderAcqRel) == nProducers - 1;
  }
  __syncthreads();
  if (sIsLastProducer) {
    const int nRanks = context->numRanks_;
    for (int peerIdx = tid; peerIdx < nRanks; peerIdx += NThreads) {
      if (transport.isIntraDomainPeer(peerIdx)) {
        const int nTokens = workspace.dispatchRankPayloadSlots_[peerIdx];
        auto* counts = static_cast<mscclpp::LL8Packet*>(transport.mappedBuffer(recvBuffer, peerIdx));
        counts[transport.rank_].write(nTokens, flag);
        if (nTokens > 0) {
          if (transport.isSelf(peerIdx)) {
            workspace.dispatchLocalPayloadReady_->release();
          } else {
            transport.baseMemoryChannels_[peerIdx].signal();
          }
        }
      }
    }
  }
  if (prof != nullptr) {
    const uint64_t tP1b = readGlobalTimerNs();
    if (producerIdx == 0) prof[kProfD0Cta0Phase1bDone] = tP1b;
    if (isLastRemotePack) prof[kProfD0LastPhase1bDone] = tP1b;
  }
}

// Block-cooperative (256-thread) EPC-D forwarder for D#2 (hierarchicalDispatchKernelMrc).
// When outputCount != nullptr, warp 1 overlaps inter-domain RecvSource count reads and tail metadata
// padding behind warp 0's NVLink TMA bulkStoreWait() so post-forward RecvSource only waits on payloadReady.
template <int Hidden, DispatchDataType DataType, int NThreads>
MSCCLPP_DEVICE_INLINE void dispatchForwardCodecBlock(void* output, [[maybe_unused]] void* outputScales, int* outputIds,
                                                     float* outputWeights, int* outputCount, const Workload& workload,
                                                     void* recvBuffer, const DeviceContext* context,
                                                     const TransportView& transport, const Gateway& gateway,
                                                     uint32_t flag, uint8_t* sharedMemory, int forwarderIdx,
                                                     int nForwarders) {
  static_assert(DataType == DispatchDataType::BF16 || DataType == DispatchDataType::FP8_E4M3_STATIC);
  static_assert(NThreads >= 96 && NThreads % WARP_SIZE == 0);
  using ElementType = DispatchElementType<DataType>;
  constexpr size_t HiddenBytes = static_cast<size_t>(Hidden) * sizeof(ElementType);
  constexpr size_t PayloadBytes = InterDomainDispatchPayload::payloadBytes(Hidden, sizeof(ElementType), 0);
  static_assert(PayloadBytes % sizeof(uint16_t) == 0);
  constexpr int CodecHiddenU16 = static_cast<int>(PayloadBytes / sizeof(uint16_t));
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  auto* state = hierarchicalCtx.dispatchControl_;
  const int tid = static_cast<int>(threadIdx.x);
  const int laneIdx = getLaneId();
  const int warpIdx = tid / WARP_SIZE;
  const int nTopk = workload.numTopk_;
  const int nLocalExperts = workload.numExperts_ / context->numRanks_;
  auto* workspaces = reinterpret_cast<WarpForwardWorkspace<HiddenBytes, 0>*>(
      sharedMemory + dispatchSharedControlBytes(context->numRanks_, true));
  auto& ws = workspaces[0];

  const auto* recvFrame = static_cast<const uint8_t*>(hierarchicalCtx.dispatchRecvBuffer_);
  const auto* hdr = reinterpret_cast<const codec::EpcdFusedHeader*>(recvFrame);
  const int codecIncomingTokens = static_cast<int>(hdr->nRemoteTokens);
  const uint32_t metaOffset = hdr->metaOffset;
  const uint32_t dirOffset = hdr->dirOffset;
  const uint32_t payloadOffset = hdr->payloadOffset;
  const uint32_t payloadBytes = hdr->payloadBytes;

  // Decouple header validation + intra-domain rankCounts NVLink broadcast onto warp 1 of CTA 0
  // after token 0 decode so warp 0 never stalls CTA 0's decode/TMA behind 8 NVLink st.release.sys.
  auto broadcastRankCountsAndValidateWarp = [&]() {
    if (laneIdx == 0) {
      const codec::EpcdStatus st = codec::validateEpcdFusedHeader(
          *hdr, static_cast<uint64_t>(flag), static_cast<uint32_t>(gateway.peerRank()),
          static_cast<uint32_t>(transport.rank_), static_cast<uint32_t>(CodecHiddenU16), static_cast<uint32_t>(nTopk),
          static_cast<uint32_t>(context->numRanks_), static_cast<uint32_t>(workload.maxTokensPerRank_),
          hierarchicalCtx.dispatchCodecFrameCap_);
      EP_DEVICE_ASSERT(st == codec::EpcdStatus::Ok);
      *hierarchicalCtx.nIncomingTokens_ = codecIncomingTokens;
    }
    const auto* rankCounts = reinterpret_cast<const int32_t*>(recvFrame + codec::EpcdHeaderBytes);
    for (int peerIdx = laneIdx; peerIdx < context->numRanks_; peerIdx += WARP_SIZE) {
      if (transport.isIntraDomainPeer(peerIdx)) {
        auto* counts = static_cast<mscclpp::LL8Packet*>(transport.mappedBuffer(recvBuffer, peerIdx));
        counts[gateway.peerRank()].write(rankCounts[peerIdx], flag);
      }
    }
  };

  // Parallelize inter-domain RecvSource count read + tail padding across warps 2..7 (192 threads)
  // using named barrier 1 so padding overlaps completely behind warp 0's bulkStoreWait().
  __shared__ int sPadRankTokens;
  auto padInterDomainWorkers = [&]() {
    if (outputCount == nullptr) return;
    constexpr int kPadThreads = NThreads - 2 * WARP_SIZE;
    static_assert(kPadThreads >= WARP_SIZE && kPadThreads % WARP_SIZE == 0);
    const int padTid = tid - 2 * WARP_SIZE;
    const int nMetadataEntries = workload.maxTokensPerRank_ * nTopk;
    auto* rankTokenCounts = static_cast<mscclpp::LL8Packet*>(recvBuffer);
    for (int source = forwarderIdx; source < context->numRanks_; source += nForwarders) {
      if (transport.isIntraDomainPeer(source)) continue;
      if (padTid == 0) {
        const int nRankTokens = static_cast<int>(rankTokenCounts[source].read(flag, -1));
        outputCount[source] = nRankTokens;
        sPadRankTokens = nRankTokens;
      }
      syncNamedBarrier(1, kPadThreads);
      const int nRankTokens = sPadRankTokens;
      for (int metadataIdx = nRankTokens * nTopk + padTid; metadataIdx < nMetadataEntries; metadataIdx += kPadThreads) {
        const size_t outputIdx = static_cast<size_t>(source) * nMetadataEntries + metadataIdx;
        outputIds[outputIdx] = workload.invalidTokenExpertId_;
        outputWeights[outputIdx] = 0.0f;
      }
      if (source + nForwarders < context->numRanks_) {
        syncNamedBarrier(1, kPadThreads);
      }
    }
  };

  const uint32_t metaPerTok = codec::epcdMetaBytesPerToken(static_cast<uint32_t>(nTopk));
  const auto* dirBase = reinterpret_cast<const codec::EpcdFusedDirEntry*>(recvFrame + dirOffset);
  uint32_t phase = 0;
  bool barrierInited = false;

  if (forwarderIdx < codecIncomingTokens) {
    for (int tokenIdx = forwarderIdx; tokenIdx < codecIncomingTokens; tokenIdx += nForwarders) {
      const codec::EpcdFusedDirEntry dirEntry = dirBase[tokenIdx];
      if (codec::epcdIsSingleRunDirEntry(dirEntry, payloadBytes)) {
        // Fast path: warps 1..7 (224 threads) fill ws.staged while warp 0 concurrently preloads
        // cold RDMA routing metadata, mappedBuffer pointers, and combineRoutes_ stores.
        int expertIdx = -1;
        float weight = 0.0f;
        int slotIdx = -1;
        int dstRank = -1;
        bool isLocalLeader = false;
        unsigned int leaderMask = 0u;
        uint8_t* dstBuffer = nullptr;
        if (warpIdx == 0) {
          const uint8_t* m = recvFrame + metaOffset + static_cast<size_t>(tokenIdx) * metaPerTok;
          const auto* expPtr = reinterpret_cast<const int32_t*>(m);
          const auto* wgtPtr = reinterpret_cast<const float*>(expPtr + nTopk);
          const auto* slotPtr = reinterpret_cast<const int32_t*>(wgtPtr + nTopk);
          expertIdx = laneIdx < nTopk ? expPtr[laneIdx] : -1;
          weight = laneIdx < nTopk ? wgtPtr[laneIdx] : 0.0f;
          slotIdx = laneIdx < nTopk ? slotPtr[laneIdx] : -1;
          dstRank = expertIdx >= 0 ? expertIdx / nLocalExperts : -1;
          EP_DEVICE_ASSERT(dstRank < 0 || !transport.isIntraDomainPeer(dstRank) ||
                           (slotIdx >= 0 && slotIdx < workload.maxTokensPerRank_));
          const unsigned int sameRankMask = __match_any_sync(0xffffffff, dstRank);
          isLocalLeader = dstRank >= 0 && transport.isIntraDomainPeer(dstRank) && (__ffs(sameRankMask) - 1 == laneIdx);
          leaderMask = __ballot_sync(0xffffffff, isLocalLeader);
          if (isLocalLeader) {
            EP_DEVICE_ASSERT(slotIdx >= 0 && slotIdx < workload.maxTokensPerRank_);
            dstBuffer = static_cast<uint8_t*>(transport.mappedBuffer(output, dstRank));
          }
          if (laneIdx < nTopk) {
            hierarchicalCtx.combineRoutes_[static_cast<size_t>(tokenIdx) * nTopk + laneIdx] = {expertIdx, slotIdx,
                                                                                               weight};
          }
        } else {
          const bool ok = codec::epcdFusedDecodeSingleRun<CodecHiddenU16, NThreads - WARP_SIZE>(
              recvFrame, dirEntry, payloadOffset, reinterpret_cast<uint16_t*>(ws.staged),
              static_cast<uint32_t>(tid - WARP_SIZE));
          EP_DEVICE_ASSERT(ok);
        }
        __syncthreads();
        if (warpIdx == 0) {
          if (leaderMask != 0u) {
            mscclpp::bulkFence();
            if (isLocalLeader) {
              const size_t dstTokenIdx = static_cast<size_t>(gateway.peerRank()) * workload.maxTokensPerRank_ + slotIdx;
              mscclpp::bulkStore(dstBuffer + dstTokenIdx * HiddenBytes, ws.staged, HiddenBytes);
              mscclpp::bulkStoreCommit();
            }
            const int outputExpertIdx =
                workload.emitLocalExpertIds_ && expertIdx >= 0 ? expertIdx % nLocalExperts : expertIdx;
            sendTokenMetaIntraDomain(transport, outputIds, outputWeights, gateway.peerRank(), dstRank, slotIdx,
                                     outputExpertIdx, weight, leaderMask, nTopk, workload.maxTokensPerRank_,
                                     workload.invalidTokenExpertId_);
            if (isLocalLeader) mscclpp::bulkStoreWait();
            __syncwarp();
          }
        } else if (warpIdx == 1 && forwarderIdx == 0 && tokenIdx == 0) {
          broadcastRankCountsAndValidateWarp();
        } else if (warpIdx >= 2 && tokenIdx == forwarderIdx) {
          padInterDomainWorkers();
        }
      } else {
        if ((dirEntry.desc & codec::EpcdTokenFlagDense) != 0u && !barrierInited) {
          if (tid == 0) ws.barrier.init();
          __syncthreads();
          barrierInited = true;
        }
        const bool ok = codec::epcdFusedDecodeTokenBlock<CodecHiddenU16, NThreads>(
            recvFrame, dirEntry, payloadOffset, payloadBytes, reinterpret_cast<uint16_t*>(ws.staged), ws.barrier, phase,
            static_cast<uint32_t>(tid));
        EP_DEVICE_ASSERT(ok);
        if (warpIdx == 0) {
          const uint8_t* m = recvFrame + metaOffset + static_cast<size_t>(tokenIdx) * metaPerTok;
          const auto* expPtr = reinterpret_cast<const int32_t*>(m);
          const auto* wgtPtr = reinterpret_cast<const float*>(expPtr + nTopk);
          const auto* slotPtr = reinterpret_cast<const int32_t*>(wgtPtr + nTopk);
          const int expertIdx = laneIdx < nTopk ? expPtr[laneIdx] : -1;
          const float weight = laneIdx < nTopk ? wgtPtr[laneIdx] : 0.0f;
          const int slotIdx = laneIdx < nTopk ? slotPtr[laneIdx] : -1;
          const int dstRank = expertIdx >= 0 ? expertIdx / nLocalExperts : -1;
          EP_DEVICE_ASSERT(dstRank < 0 || !transport.isIntraDomainPeer(dstRank) ||
                           (slotIdx >= 0 && slotIdx < workload.maxTokensPerRank_));
          const unsigned int sameRankMask = __match_any_sync(0xffffffff, dstRank);
          const bool isLocalLeader =
              dstRank >= 0 && transport.isIntraDomainPeer(dstRank) && (__ffs(sameRankMask) - 1 == laneIdx);
          const unsigned int leaderMask = __ballot_sync(0xffffffff, isLocalLeader);
          if (leaderMask != 0u) {
            if (isLocalLeader) {
              EP_DEVICE_ASSERT(slotIdx >= 0 && slotIdx < workload.maxTokensPerRank_);
              auto* dstBuffer = static_cast<uint8_t*>(transport.mappedBuffer(output, dstRank));
              const size_t dstTokenIdx = static_cast<size_t>(gateway.peerRank()) * workload.maxTokensPerRank_ + slotIdx;
              mscclpp::bulkStore(dstBuffer + dstTokenIdx * HiddenBytes, ws.staged, HiddenBytes);
              mscclpp::bulkStoreCommit();
            }
            if (laneIdx < nTopk) {
              hierarchicalCtx.combineRoutes_[static_cast<size_t>(tokenIdx) * nTopk + laneIdx] = {expertIdx, slotIdx,
                                                                                                 weight};
            }
            const int outputExpertIdx =
                workload.emitLocalExpertIds_ && expertIdx >= 0 ? expertIdx % nLocalExperts : expertIdx;
            sendTokenMetaIntraDomain(transport, outputIds, outputWeights, gateway.peerRank(), dstRank, slotIdx,
                                     outputExpertIdx, weight, leaderMask, nTopk, workload.maxTokensPerRank_,
                                     workload.invalidTokenExpertId_);
            if (isLocalLeader) mscclpp::bulkStoreWait();
            __syncwarp();
          } else if (laneIdx < nTopk) {
            hierarchicalCtx.combineRoutes_[static_cast<size_t>(tokenIdx) * nTopk + laneIdx] = {expertIdx, slotIdx,
                                                                                               weight};
          }
        } else if (warpIdx == 1 && forwarderIdx == 0 && tokenIdx == 0) {
          broadcastRankCountsAndValidateWarp();
        } else if (warpIdx >= 2 && tokenIdx == forwarderIdx) {
          padInterDomainWorkers();
        }
      }
      if (tokenIdx + nForwarders < codecIncomingTokens) {
        __syncthreads();
      }
    }
    __syncthreads();
    if (tid == 0 && barrierInited) {
      ws.barrier.invalidate();
    }
  } else {
    if (warpIdx == 1 && forwarderIdx == 0) {
      broadcastRankCountsAndValidateWarp();
    } else if (warpIdx >= 2) {
      padInterDomainWorkers();
    }
  }
  __threadfence_system();
  __syncthreads();
  if (warpIdx == 0) {
    gateway.signalIntraDomain<Gateway::Scope::Warp>(&hierarchicalCtx.dispatchScratch_->nCompletedForwarders,
                                                    nForwarders, state->payloadReady, flag);
  }
}

// Forwarder blocks: receive header, forward incoming gateway tokens within the domain, and signal intra-domain workers.
template <int Hidden, DispatchDataType DataType>
MSCCLPP_DEVICE_INLINE void dispatchForward(void* output, void* outputScales, int* outputIds, float* outputWeights,
                                           const Workload& workload, void* recvBuffer, const DeviceContext* context,
                                           const TransportView& transport, const Gateway& gateway, uint32_t flag,
                                           uint8_t* sharedMemory, int forwarderIdx, int nForwarders,
                                           int requestedForwardWarps = 0) {
  using ElementType = DispatchElementType<DataType>;
  constexpr size_t HiddenBytes = static_cast<size_t>(Hidden) * sizeof(ElementType);
  constexpr size_t ScaleBytes = DataType == DispatchDataType::MXFP8_E4M3 ? Hidden / 32 : 0;
  constexpr size_t PayloadBytes = InterDomainDispatchPayload::payloadBytes(Hidden, sizeof(ElementType), ScaleBytes);
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  auto* state = hierarchicalCtx.dispatchControl_;
  const int laneIdx = getLaneId();
  const int nTopk = workload.numTopk_;
  const int nLocalExperts = workload.numExperts_ / context->numRanks_;
  auto* workspaces = reinterpret_cast<WarpForwardWorkspace<HiddenBytes, ScaleBytes>*>(
      sharedMemory + dispatchSharedControlBytes(context->numRanks_, true));

  if (hierarchicalCtx.mrcDispatchCodec_) {
    const auto* recvFrame = static_cast<const uint8_t*>(hierarchicalCtx.dispatchRecvBuffer_);
    const auto* hdr = reinterpret_cast<const codec::EpcdFusedHeader*>(recvFrame);
    static_assert(PayloadBytes % sizeof(uint16_t) == 0);
    constexpr int CodecHiddenU16 = static_cast<int>(PayloadBytes / sizeof(uint16_t));
    __shared__ int codecIncomingTokens;
    __shared__ uint32_t metaOffset;
    __shared__ uint32_t dirOffset;
    __shared__ uint32_t payloadOffset;
    __shared__ uint32_t payloadBytes;
    if (threadIdx.x == 0) {
      const codec::EpcdStatus st = codec::validateEpcdFusedHeader(
          *hdr, static_cast<uint64_t>(flag), static_cast<uint32_t>(gateway.peerRank()),
          static_cast<uint32_t>(transport.rank_), static_cast<uint32_t>(CodecHiddenU16), static_cast<uint32_t>(nTopk),
          static_cast<uint32_t>(context->numRanks_), static_cast<uint32_t>(workload.maxTokensPerRank_),
          hierarchicalCtx.dispatchCodecFrameCap_);
      EP_DEVICE_ASSERT(st == codec::EpcdStatus::Ok);
      codecIncomingTokens = static_cast<int>(hdr->nRemoteTokens);
      metaOffset = hdr->metaOffset;
      dirOffset = hdr->dirOffset;
      payloadOffset = hdr->payloadOffset;
      payloadBytes = hdr->payloadBytes;
      if (forwarderIdx == 0) *hierarchicalCtx.nIncomingTokens_ = codecIncomingTokens;
    }
    if (forwarderIdx == 0) {
      const auto* rankCounts = reinterpret_cast<const int32_t*>(recvFrame + codec::EpcdHeaderBytes);
      for (int peerIdx = static_cast<int>(threadIdx.x); peerIdx < context->numRanks_;
           peerIdx += static_cast<int>(blockDim.x)) {
        if (transport.isIntraDomainPeer(peerIdx)) {
          auto* counts = static_cast<mscclpp::LL8Packet*>(transport.mappedBuffer(recvBuffer, peerIdx));
          counts[gateway.peerRank()].write(rankCounts[peerIdx], flag);
        }
      }
    }
    __syncthreads();

    constexpr int MaxForwardWarps = hierarchicalForwardWarps<Hidden, DataType>();
    static_assert(MaxForwardWarps * WARP_SIZE <= DispatchNThreads);
    const int nForwardWarps =
        requestedForwardWarps > 0 && requestedForwardWarps <= MaxForwardWarps ? requestedForwardWarps : MaxForwardWarps;
    const int nWarpGroupThreads = nForwardWarps * WARP_SIZE;
    const int warpGroupThreadIdx = static_cast<int>(threadIdx.x);
    if (warpGroupThreadIdx < nWarpGroupThreads) {
      constexpr int warpGroupBarrierId = DispatchWarpGroupBarrierBase;
      const int warpIdx = warpGroupThreadIdx / WARP_SIZE;
      const GatewayWorker worker(forwarderIdx, nForwarders, warpIdx, nForwardWarps);
      const uint32_t metaPerTok = codec::epcdMetaBytesPerToken(static_cast<uint32_t>(nTopk));
      const auto* dirBase = reinterpret_cast<const codec::EpcdFusedDirEntry*>(recvFrame + dirOffset);
      auto& ws = workspaces[warpIdx];
      if (laneIdx == 0) ws.barrier.init();
      uint32_t phase = 0;
      for (int tokenIdx = worker.first; tokenIdx < codecIncomingTokens; tokenIdx += worker.stride) {
        const uint8_t* m = recvFrame + metaOffset + static_cast<size_t>(tokenIdx) * metaPerTok;
        const auto* expPtr = reinterpret_cast<const int32_t*>(m);
        const auto* wgtPtr = reinterpret_cast<const float*>(expPtr + nTopk);
        const auto* slotPtr = reinterpret_cast<const int32_t*>(wgtPtr + nTopk);
        const int expertIdx = laneIdx < nTopk ? expPtr[laneIdx] : -1;
        const float weight = laneIdx < nTopk ? wgtPtr[laneIdx] : 0.0f;
        const int slotIdx = laneIdx < nTopk ? slotPtr[laneIdx] : -1;
        if (laneIdx < nTopk) {
          hierarchicalCtx.combineRoutes_[static_cast<size_t>(tokenIdx) * nTopk + laneIdx] = {expertIdx, slotIdx,
                                                                                             weight};
        }
        const int dstRank = expertIdx >= 0 ? expertIdx / nLocalExperts : -1;
        EP_DEVICE_ASSERT(dstRank < 0 || !transport.isIntraDomainPeer(dstRank) ||
                         (slotIdx >= 0 && slotIdx < workload.maxTokensPerRank_));
        const unsigned int sameRankMask = __match_any_sync(0xffffffff, dstRank);
        const bool isLocalLeader =
            dstRank >= 0 && transport.isIntraDomainPeer(dstRank) && (__ffs(sameRankMask) - 1 == laneIdx);
        const bool ok = codec::epcdFusedDecodeTokenWarp<CodecHiddenU16>(
            recvFrame, dirBase[tokenIdx], payloadOffset, payloadBytes, reinterpret_cast<uint16_t*>(ws.staged),
            ws.barrier, phase, static_cast<uint32_t>(laneIdx));
        EP_DEVICE_ASSERT(ok);
        sendTokenIntraDomain<Hidden, DataType>(output, outputScales, outputIds, outputWeights, ws.staged,
                                               gateway.peerRank(), dstRank, slotIdx, expertIdx, weight, isLocalLeader,
                                               workload, transport);
      }
      if (laneIdx == 0) ws.barrier.invalidate();
      __threadfence_system();
      if (nForwardWarps > 1) {
        syncNamedBarrier(warpGroupBarrierId, nWarpGroupThreads);
      } else {
        __syncwarp();
      }
      if (warpIdx == 0) {
        gateway.signalIntraDomain<Gateway::Scope::Warp>(&hierarchicalCtx.dispatchScratch_->nCompletedForwarders,
                                                        nForwarders, state->payloadReady, flag);
      }
    }
    return;
  }

  __shared__ int nIncomingTokens;
  if (threadIdx.x == 0) {
    nIncomingTokens = state->recvHeader.nRemoteTokens.read(flag, -1);
    if (forwarderIdx == 0) *hierarchicalCtx.nIncomingTokens_ = nIncomingTokens;
  }
  if (forwarderIdx == 0) {
    for (int peerIdx = threadIdx.x; peerIdx < context->numRanks_; peerIdx += blockDim.x) {
      if (transport.isIntraDomainPeer(peerIdx)) {
        auto* counts = static_cast<mscclpp::LL8Packet*>(transport.mappedBuffer(recvBuffer, peerIdx));
        counts[gateway.peerRank()].write(state->recvHeader.nTokensPerRank[peerIdx].read(flag, -1), flag);
      }
    }
  }
  __syncthreads();

  constexpr int MaxForwardWarps = hierarchicalForwardWarps<Hidden, DataType>();
  static_assert(MaxForwardWarps * WARP_SIZE <= DispatchNThreads);
  const int nForwardWarps =
      requestedForwardWarps > 0 && requestedForwardWarps <= MaxForwardWarps ? requestedForwardWarps : MaxForwardWarps;
  const int nWarpGroupThreads = nForwardWarps * WARP_SIZE;
  const int warpGroupThreadIdx = static_cast<int>(threadIdx.x);
  if (warpGroupThreadIdx < nWarpGroupThreads) {
    constexpr int warpGroupBarrierId = DispatchWarpGroupBarrierBase;
    const int warpIdx = warpGroupThreadIdx / WARP_SIZE;
    // Stripe tokens across forwarder blocks first to spread small workloads across SMs.
    const GatewayWorker worker(forwarderIdx, nForwarders, warpIdx, nForwardWarps);
    const int firstTokenIdx = worker.first;
    const int tokenStride = worker.stride;
    int expertIdx = -1;
    int slotIdx = -1;
    float weight = 0.0f;
    gateway.forward<Gateway::Scope::Warp, HiddenBytes, ScaleBytes>(
        firstTokenIdx, tokenStride, nIncomingTokens, workspaces[warpIdx], output, outputScales,
        [&](int tokenIdx, void* landing) {
          const InterDomainDispatchPayload payload(landing, Hidden, nTopk, sizeof(ElementType), ScaleBytes);
          expertIdx = laneIdx < nTopk ? payload.expertIds_[laneIdx] : -1;
          slotIdx = laneIdx < nTopk ? payload.dstSlots_[laneIdx] : -1;
          weight = laneIdx < nTopk ? payload.topkWeights_[laneIdx] : 0.0f;
          if (laneIdx < nTopk) {
            // Preserve routes for combine before releasing recvBuffer for the next dispatch round.
            hierarchicalCtx.combineRoutes_[static_cast<size_t>(tokenIdx) * nTopk + laneIdx] = {expertIdx, slotIdx,
                                                                                               weight};
          }
          const int dstRank = expertIdx >= 0 ? expertIdx / nLocalExperts : -1;
          EP_DEVICE_ASSERT(dstRank < 0 || !transport.isIntraDomainPeer(dstRank) ||
                           (slotIdx >= 0 && slotIdx < workload.maxTokensPerRank_));
          const size_t dstSlotIndex =
              static_cast<size_t>(gateway.peerRank()) * workload.maxTokensPerRank_ + max(0, slotIdx);
          return Gateway::ForwardRoute{dstRank, dstSlotIndex};
        },
        [&](int, const Gateway::ForwardRoute& route, unsigned int leaderMask) {
          const int outputExpertIdx =
              workload.emitLocalExpertIds_ && expertIdx >= 0 ? expertIdx % nLocalExperts : expertIdx;
          sendTokenMetaIntraDomain(transport, outputIds, outputWeights, gateway.peerRank(), route.dstRank, slotIdx,
                                   outputExpertIdx, weight, leaderMask, nTopk, workload.maxTokensPerRank_,
                                   workload.invalidTokenExpertId_);
        },
        /*skipWait=*/hierarchicalCtx.mrc_);
    // Every forwarding lane's IPC metadata must be visible before the last CTA publishes peer readiness.
    if (hierarchicalCtx.mrc_) __threadfence_system();
    if (nForwardWarps > 1) {
      syncNamedBarrier(warpGroupBarrierId, nWarpGroupThreads);
    } else {
      __syncwarp();
    }
    if (warpIdx == 0) {
      gateway.signalIntraDomain<Gateway::Scope::Warp>(&hierarchicalCtx.dispatchScratch_->nCompletedForwarders,
                                                      nForwarders, state->payloadReady, flag);
    }
  }
}

#endif

template <int Hidden, DispatchDataType DataType, int ScaleBlockSize>
__global__ __launch_bounds__(DispatchNThreads, 1) void hierarchicalDispatchKernel(
    void* output, void* outputScales, int* outputSrcInfo, int* outputIds, float* outputWeights, int64_t* outputLayout,
    int* outputCount, const int64_t* routes, const float* weights, const void* input, Workload workload,
    void* recvBuffer, const DeviceContext* context) {
#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && MSCCLPP_BULK_AVAILABLE
  static_assert(DataType == DispatchDataType::BF16 || DataType == DispatchDataType::FP8_E4M3_STATIC ||
                DataType == DispatchDataType::MXFP8_E4M3);
  constexpr size_t ScaleBytes = DataType == DispatchDataType::MXFP8_E4M3 ? Hidden / 32 : 0;
  extern __shared__ __align__(128) uint8_t sharedMemory[];
  WorkspaceView workspace(context->workspace_, context->numRanks_, workload.numExperts_);
  const uint32_t flag = getDispatchFlag(workspace) + 1;
  const TransportView transport(context);
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  const size_t stride =
      InterDomainDispatchPayload::stride(Hidden, workload.numTopk_, sizeof(DispatchElementType<DataType>), ScaleBytes);
  Gateway gateway(transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_, stride,
                  hierarchicalCtx.dispatchSendBuffer_, hierarchicalCtx.dispatchRecvBuffer_,
                  hierarchicalCtx.dispatchControl_->qpSignals, hierarchicalCtx.dispatchScratch_->chunkReadySignals,
                  &hierarchicalCtx.dispatchControl_->completionSignal, nullptr,
                  &hierarchicalCtx.dispatchScratch_->forwardComplete);
#if defined(MSCCLPP_GPUNETIO_SDK)
  if (hierarchicalCtx.mrc_) {
    switch (workload.gatewayStage_) {
      case 0:
        dispatchProduce<Hidden, DataType>(output, outputScales, outputIds, outputWeights, input, routes, weights,
                                          workload, context, transport, gateway, sharedMemory,
                                          static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x));
        break;
      case 1:
        dispatchControl(routes, workload, recvBuffer, context, transport, gateway, flag,
                        reinterpret_cast<int*>(sharedMemory));
        break;
      case 3:
        dispatchForward<Hidden, DataType>(output, outputScales, outputIds, outputWeights, workload, recvBuffer, context,
                                          transport, gateway, flag, sharedMemory, static_cast<int>(blockIdx.x),
                                          static_cast<int>(gridDim.x));
        break;
      case 4:
        for (int source = 0; source < context->numRanks_; ++source) {
          __syncthreads();
          dispatchRankMajorRecvSource(outputIds, outputWeights, outputCount, transport, workspace, source,
                                      workload.numTopk_, workload.maxTokensPerRank_, workload.invalidTokenExpertId_,
                                      recvBuffer, flag, reinterpret_cast<int*>(sharedMemory),
                                      hierarchicalCtx.dispatchControl_->payloadReady);
        }
        updateDispatchFlag(workspace, flag);
        break;
      case GatewayStageDispatchPackControl: {
        if (blockIdx.x == 0) {
          const Gateway combineGateway(transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_, 0,
                                       hierarchicalCtx.combineSendBuffer_, hierarchicalCtx.combineRecvBuffer_,
                                       hierarchicalCtx.combineControl_->qpSignals, hierarchicalCtx.combineChunkReady_,
                                       nullptr, hierarchicalCtx.combineChunkLoadReady_);
          combineGateway.reset<Gateway::Scope::ThreadGroup>(
              hierarchicalCtx.maxTokensPerRank_, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
        }
        dispatchProduce<Hidden, DataType>(output, outputScales, outputIds, outputWeights, input, routes, weights,
                                          workload, context, transport, gateway, sharedMemory,
                                          static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x));
        __syncthreads();
        __shared__ bool isLastProducer;
        if (threadIdx.x == 0) {
          isLastProducer = mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(
                               &hierarchicalCtx.dispatchScratch_->nCompletedProducers, 1, mscclpp::memoryOrderAcqRel) ==
                           static_cast<int>(gridDim.x) - 1;
        }
        __syncthreads();
        if (isLastProducer) {
          constexpr size_t PayloadBytes =
              InterDomainDispatchPayload::payloadBytes(Hidden, sizeof(DispatchElementType<DataType>), ScaleBytes);
          dispatchControlFromScratch(workload, recvBuffer, context, transport, flag, /*resetCombineGateway=*/false,
                                     static_cast<uint32_t>(PayloadBytes / sizeof(uint16_t)));
        }
        break;
      }
      case GatewayStageDispatchForwardMetadata:
        dispatchForward<Hidden, DataType>(output, outputScales, outputIds, outputWeights, workload, recvBuffer, context,
                                          transport, gateway, flag, sharedMemory, static_cast<int>(blockIdx.x),
                                          static_cast<int>(gridDim.x), workload.gatewayForwardWarps_);
        for (int source = static_cast<int>(blockIdx.x); source < context->numRanks_;
             source += static_cast<int>(gridDim.x)) {
          __syncthreads();
          dispatchRankMajorRecvSource(outputIds, outputWeights, outputCount, transport, workspace, source,
                                      workload.numTopk_, workload.maxTokensPerRank_, workload.invalidTokenExpertId_,
                                      recvBuffer, flag, reinterpret_cast<int*>(sharedMemory),
                                      hierarchicalCtx.dispatchControl_->payloadReady);
        }
        updateDispatchFlag(workspace, flag);
        break;
      default:
        EP_DEVICE_ASSERT(false);
    }
    return;
  }
#endif
  if (blockIdx.x == 0) {
    dispatchControl(routes, workload, recvBuffer, context, transport, gateway, flag,
                    reinterpret_cast<int*>(sharedMemory));
  } else {
    const int nGridBlocks = static_cast<int>(gridDim.x);
    const int nWorkers = nGridBlocks - 1;
    const int nForwarders = hierarchicalNumForwardBlocks(nGridBlocks);
    const int workerIdx = static_cast<int>(blockIdx.x) - 1;
    if (workerIdx < nForwarders) {
      dispatchForward<Hidden, DataType>(output, outputScales, outputIds, outputWeights, workload, recvBuffer, context,
                                        transport, gateway, flag, sharedMemory, workerIdx, nForwarders);
    } else {
      const int producerIdx = workerIdx - nForwarders;
      const int nProducers = nWorkers - nForwarders;
      if (producerIdx < workload.numTokens_) {
        dispatchProduce<Hidden, DataType>(output, outputScales, outputIds, outputWeights, input, routes, weights,
                                          workload, context, transport, gateway, sharedMemory, producerIdx, nProducers);
      }
    }
    for (int sourceRank = workerIdx; sourceRank < context->numRanks_; sourceRank += nWorkers) {
      __syncthreads();
      dispatchRankMajorRecvSource(outputIds, outputWeights, outputCount, transport, workspace, sourceRank,
                                  workload.numTopk_, workload.maxTokensPerRank_, workload.invalidTokenExpertId_,
                                  recvBuffer, flag, reinterpret_cast<int*>(sharedMemory),
                                  context->hierarchicalCtx_.dispatchControl_->payloadReady);
    }
  }
  updateDispatchFlag(workspace, flag);
#endif
}

template <int Hidden, DispatchDataType DataType, int ScaleBlockSize>
__global__ __launch_bounds__(DispatchMrcNThreads, 1) void hierarchicalDispatchKernelMrc(
    void* output, void* outputScales, int* outputSrcInfo, int* outputIds, float* outputWeights, int64_t* outputLayout,
    int* outputCount, const int64_t* routes, const float* weights, const void* input, Workload workload,
    void* recvBuffer, const DeviceContext* context) {
#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && MSCCLPP_BULK_AVAILABLE && defined(MSCCLPP_GPUNETIO_SDK)
  static_assert(DataType == DispatchDataType::BF16 || DataType == DispatchDataType::FP8_E4M3_STATIC ||
                DataType == DispatchDataType::MXFP8_E4M3);
  constexpr size_t ScaleBytes = DataType == DispatchDataType::MXFP8_E4M3 ? Hidden / 32 : 0;
  extern __shared__ __align__(128) uint8_t sharedMemory[];
  WorkspaceView workspace(context->workspace_, context->numRanks_, workload.numExperts_);
  const uint32_t flag = getDispatchFlag(workspace) + 1;
  const TransportView transport(context);
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  const size_t stride =
      InterDomainDispatchPayload::stride(Hidden, workload.numTopk_, sizeof(DispatchElementType<DataType>), ScaleBytes);
  Gateway gateway(transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_, stride,
                  hierarchicalCtx.dispatchSendBuffer_, hierarchicalCtx.dispatchRecvBuffer_,
                  hierarchicalCtx.dispatchControl_->qpSignals, hierarchicalCtx.dispatchScratch_->chunkReadySignals,
                  &hierarchicalCtx.dispatchControl_->completionSignal, nullptr,
                  &hierarchicalCtx.dispatchScratch_->forwardComplete);
  switch (workload.gatewayStage_) {
    case GatewayStageDispatchPackControl: {
      if constexpr (DataType != DispatchDataType::MXFP8_E4M3) {
        if (hierarchicalCtx.mrcDispatchPdl_ && workload.numTokens_ <= static_cast<int>(gridDim.x)) {
          dispatchProduceBlockPdl<Hidden, DataType, DispatchMrcNThreads>(
              output, outputIds, outputWeights, input, routes, weights, workload, recvBuffer, context, transport,
              gateway, flag, sharedMemory, static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x));
        } else {
          if (hierarchicalCtx.mrcDispatchPdl_) {
            pdlTriggerLaunchCompletion();
          }
          dispatchProduceBlock<Hidden, DataType, DispatchMrcNThreads>(
              output, outputIds, outputWeights, input, routes, weights, workload, context, transport, gateway,
              sharedMemory, static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x));
          __shared__ bool isLastProducer;
          if (threadIdx.x == 0) {
            isLastProducer = mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(
                                 &hierarchicalCtx.dispatchScratch_->nCompletedProducers, 1,
                                 mscclpp::memoryOrderAcqRel) == static_cast<int>(gridDim.x) - 1;
          }
          __syncthreads();
          if (isLastProducer) {
            constexpr size_t PayloadBytes =
                InterDomainDispatchPayload::payloadBytes(Hidden, sizeof(DispatchElementType<DataType>), 0);
            dispatchControlFromScratch(workload, recvBuffer, context, transport, flag, /*resetCombineGateway=*/false,
                                       static_cast<uint32_t>(PayloadBytes / sizeof(uint16_t)));
            if (hierarchicalCtx.mrcDispatchPdl_) {
              __syncthreads();
              if (threadIdx.x == 0) {
                const int readyVal = hierarchicalCtx.mrcDispatchCodec_
                                         ? static_cast<int>(hierarchicalCtx.dispatchScratch_->codecSendBytes)
                                         : 1;
                mscclpp::atomicStore<int, mscclpp::scopeDevice>(&hierarchicalCtx.dispatchScratch_->dispatchSendReady,
                                                                readyVal, mscclpp::memoryOrderRelease);
              }
            }
          }
        }
      } else {
        EP_DEVICE_ASSERT(false);
      }
      break;
    }
    case GatewayStageDispatchForwardMetadata: {
      const bool usePdl = hierarchicalCtx.mrcDispatchPdl_;
      const bool isProfCta0 = blockIdx.x == 0;
      const int profCtaN = gridDim.x > 8 ? 8 : static_cast<int>(gridDim.x) - 1;
      const bool isProfCtaN = static_cast<int>(blockIdx.x) == profCtaN;
      uint64_t* prof =
          (threadIdx.x == 0 && (isProfCta0 || isProfCtaN) && hierarchicalCtx.dispatchProfileBuffer_ != nullptr)
              ? dispatchProfileSlot(hierarchicalCtx.dispatchProfileBuffer_, static_cast<uint64_t>(flag))
              : nullptr;
      if (prof != nullptr) {
        const uint64_t t = readGlobalTimerNs();
        if (isProfCta0) prof[kProfD2Cta0Entry] = t;
        if (isProfCtaN) prof[kProfD2CtaNEntry] = t;
      }
      if (usePdl) {
        // Overlap intra-domain RecvSource (counts + padding + local NVLink waits) with D#1 RDMA
        // before synchronizing on D#1 completion via PDL.
        for (int source = static_cast<int>(blockIdx.x); source < context->numRanks_;
             source += static_cast<int>(gridDim.x)) {
          if (transport.isIntraDomainPeer(source)) {
            dispatchRankMajorRecvSource(outputIds, outputWeights, outputCount, transport, workspace, source,
                                        workload.numTopk_, workload.maxTokensPerRank_, workload.invalidTokenExpertId_,
                                        recvBuffer, flag, reinterpret_cast<int*>(sharedMemory),
                                        hierarchicalCtx.dispatchControl_->payloadReady);
            __syncthreads();
          }
        }
        if (prof != nullptr) {
          const uint64_t t = readGlobalTimerNs();
          if (isProfCta0) prof[kProfD2Cta0IntraRecvDone] = t;
          if (isProfCtaN) prof[kProfD2CtaNIntraRecvDone] = t;
        }
        pdlGridDependencySynchronize();
        if (prof != nullptr) {
          const uint64_t t = readGlobalTimerNs();
          if (isProfCta0) prof[kProfD2Cta0PdlSyncDone] = t;
          if (isProfCtaN) prof[kProfD2CtaNPdlSyncDone] = t;
        }
      }
      bool interDomainPadded = false;
      if constexpr (DataType != DispatchDataType::MXFP8_E4M3) {
        if (hierarchicalCtx.mrcDispatchCodec_) {
          interDomainPadded = true;
          dispatchForwardCodecBlock<Hidden, DataType, DispatchMrcNThreads>(
              output, outputScales, outputIds, outputWeights, outputCount, workload, recvBuffer, context, transport,
              gateway, flag, sharedMemory, static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x));
        } else {
          dispatchForward<Hidden, DataType>(
              output, outputScales, outputIds, outputWeights, workload, recvBuffer, context, transport, gateway, flag,
              sharedMemory, static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x), workload.gatewayForwardWarps_);
        }
      } else {
        dispatchForward<Hidden, DataType>(output, outputScales, outputIds, outputWeights, workload, recvBuffer, context,
                                          transport, gateway, flag, sharedMemory, static_cast<int>(blockIdx.x),
                                          static_cast<int>(gridDim.x), workload.gatewayForwardWarps_);
      }
      if (prof != nullptr) {
        const uint64_t t = readGlobalTimerNs();
        if (isProfCta0) prof[kProfD2Cta0ForwardDone] = t;
        if (isProfCtaN) prof[kProfD2CtaNForwardDone] = t;
      }
      for (int source = static_cast<int>(blockIdx.x); source < context->numRanks_;
           source += static_cast<int>(gridDim.x)) {
        if (usePdl && transport.isIntraDomainPeer(source)) continue;
        if (interDomainPadded && !transport.isIntraDomainPeer(source)) {
          if (threadIdx.x == 0) {
            Gateway::waitIntraDomain(hierarchicalCtx.dispatchControl_->payloadReady, source, flag);
          }
          continue;
        }
        __syncthreads();
        dispatchRankMajorRecvSource(outputIds, outputWeights, outputCount, transport, workspace, source,
                                    workload.numTopk_, workload.maxTokensPerRank_, workload.invalidTokenExpertId_,
                                    recvBuffer, flag, reinterpret_cast<int*>(sharedMemory),
                                    hierarchicalCtx.dispatchControl_->payloadReady);
      }
      if (prof != nullptr) {
        const uint64_t t = readGlobalTimerNs();
        if (isProfCta0) prof[kProfD2Cta0InterRecvDone] = t;
        if (isProfCtaN) prof[kProfD2CtaNInterRecvDone] = t;
      }
      updateDispatchFlag(workspace, flag);
      break;
    }
    default:
      EP_DEVICE_ASSERT(false);
  }
#endif
}

#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && MSCCLPP_BULK_AVAILABLE && defined(MSCCLPP_GPUNETIO_SDK)
// 4-warp parallel MRC direct gateway exchange for co-resident single-kernel Dispatch (CTA 0, warps 0..3):
// - Preloads MrcDirectGatewayAdapter and symmetric offsets at t = 0 while worker CTAs run Phase 1A.
// - Each QP q in [0, sendQps) is owned exclusively by warp q, lane 0 (BlueFlame SMEM slot 0 for q=0,
//   31 + q for q > 0), eliminating SIMT serialization across 4 QPs on dense (> 64 KiB) frames.
// - Releases dispatchRemoteReady = 1 once all incoming QPs complete (workers overlap Phase 1B NVLink
//   TMA + intra-domain RecvSource concurrently with RDMA posting and RTT without blocking).
MSCCLPP_DEVICE_INLINE void exchangeMrcDispatchDirectStream4WarpNoInline(const DeviceContext* context, uint32_t flag) {
  constexpr int kExchangeWarps = 4;
  constexpr int kExchangeThreads = kExchangeWarps * WARP_SIZE;
  const auto& gateway = context->hierarchicalCtx_;
  const TransportView transport(context);
  const int numChannels = gateway.portChannelCtx_->numQpsPerPeer;
  EP_DEVICE_ASSERT(numChannels > 0 && numChannels <= kExchangeWarps);
  const int tid = static_cast<int>(threadIdx.x);
  const int q = tid / WARP_SIZE;
  const int laneIdx = getLaneId();
  const bool useCodec = gateway.mrcDispatchCodec_;
  const size_t minBytesPerQp = static_cast<size_t>(gateway.mrcDispatchMinBytesPerQp_);

  __shared__ size_t sFrameBytes;
  __shared__ size_t sRecvBytes;
  __shared__ int sSendQps;
  __shared__ int sRecvQps;
  __shared__ uint32_t sNeedFlush[MaxQpsPerPeer];

  uint64_t* prof = nullptr;
  if (q == 0 && laneIdx == 0 && gateway.dispatchProfileBuffer_ != nullptr) {
    mscclpp::atomicStore<uint64_t, mscclpp::scopeDevice>(&gateway.dispatchProfileBuffer_[0],
                                                         static_cast<uint64_t>(flag), mscclpp::memoryOrderRelease);
    prof = dispatchProfileSlot(gateway.dispatchProfileBuffer_, static_cast<uint64_t>(flag));
    if (prof != nullptr) {
      prof[kProfEpoch] = static_cast<uint64_t>(flag);
      prof[kProfD1Entry] = readGlobalTimerNs();
    }
  }

  MrcDirectGatewayAdapter adapter{gateway.portChannelCtx_->mrcChannels + gateway.gatewayRank_ * numChannels,
                                  numChannels};
  const size_t dst = transport.symmetricOffset(gateway.dispatchRecvBuffer_);
  const size_t src = transport.symmetricOffset(gateway.dispatchSendBuffer_);

  if (q == 0 && laneIdx == 0) {
    waitAtLeast<mscclpp::scopeDevice>(&gateway.dispatchScratch_->dispatchSendReady, 1);
    gateway.dispatchScratch_->dispatchSendReady = 0;
    if (prof != nullptr) prof[kProfD1SpinDone] = readGlobalTimerNs();
    for (int i = 0; i < MaxQpsPerPeer; ++i) {
      sNeedFlush[i] = 0u;
    }
    if (useCodec) {
      const size_t frameBytes = static_cast<size_t>(gateway.dispatchScratch_->codecSendBytes);
      sFrameBytes = frameBytes;
      sSendQps = adaptiveMrcDirectQps(frameBytes, numChannels, minBytesPerQp);
    } else {
      const size_t tokenBytes = InterDomainDispatchPayload::stride(gateway.hidden_, gateway.topk_);
      const int rawTokens = gateway.dispatchScratch_->nRemoteTokens;
      const int activeTokens =
          rawTokens < 0 ? 0 : (rawTokens > gateway.maxTokensPerRank_ ? gateway.maxTokensPerRank_ : rawTokens);
      sFrameBytes = static_cast<size_t>(activeTokens) * tokenBytes;
      sSendQps = numChannels;
    }
  }
  syncNamedBarrier(1, kExchangeThreads);

  const size_t frameBytes = sFrameBytes;
  auto* ll16Rings = gateway.portChannelCtx_->mrcLl16Rings;
  const bool useDispatchLl16 = useCodec && (ll16Rings != nullptr) && (gateway.dispatchCodecFrameCap_ > 0u) &&
                               ll16Rings[gateway.gatewayRank_].useLl16(gateway.dispatchCodecFrameCap_);
  if (useDispatchLl16) {
    static_assert(offsetof(codec::EpcdFusedHeader, frameBytes) == 8u,
                  "EpcdFusedHeader::frameBytes must reside at byte offset 8 (LL16 packet 1)");
    const size_t clampedSendBytes =
        frameBytes <= gateway.dispatchCodecFrameCap_ ? frameBytes : static_cast<size_t>(gateway.dispatchCodecFrameCap_);
    const size_t alignedSendBytes = (clampedSendBytes + 7u) & ~size_t(7u);
    ll16Rings[gateway.gatewayRank_].putLl16Cooperative(src, alignedSendBytes, static_cast<uint32_t>(tid),
                                                       static_cast<uint32_t>(kExchangeThreads),
                                                       [] { syncNamedBarrier(1, kExchangeThreads); });
    if (q == 0 && laneIdx == 0) {
      if (prof != nullptr) prof[kProfD1PostAndPdlTrig] = readGlobalTimerNs();
      const uint2 hdrPkt1 = ll16Rings[gateway.gatewayRank_].peekLl16RecvPacket(1u);
      const uint32_t rawRecvBytes = hdrPkt1.x;
      const uint32_t clampedRecvBytes =
          rawRecvBytes <= gateway.dispatchCodecFrameCap_ ? rawRecvBytes : gateway.dispatchCodecFrameCap_;
      sRecvBytes = (static_cast<size_t>(clampedRecvBytes) + 7u) & ~size_t(7u);
    }
    syncNamedBarrier(1, kExchangeThreads);
    ll16Rings[gateway.gatewayRank_].recvLl16Cooperative(dst, sRecvBytes, static_cast<uint32_t>(tid),
                                                        static_cast<uint32_t>(kExchangeThreads),
                                                        [] { syncNamedBarrier(1, kExchangeThreads); });
    if (q == 0 && laneIdx == 0) {
      if (prof != nullptr) prof[kProfD1WaitDone] = readGlobalTimerNs();
      mscclpp::atomicStore<int, mscclpp::scopeDevice>(&gateway.dispatchScratch_->dispatchRemoteReady, 1,
                                                      mscclpp::memoryOrderRelease);
    }
    return;
  }
  const int sendQps = sSendQps;
  bool bfPending = false;
  if (laneIdx == 0 && q < sendQps) {
    if (useCodec) {
      const MrcSlice slice = computeMrcSlice(frameBytes, q, sendQps);
      if (q == 0) {
        bfPending = postMrcDirectSliceMetaDeferredBf(adapter, q, dst, src, slice, static_cast<uint32_t>(sendQps - 1),
                                                     MrcDirectMaxWqeBytes);
      } else {
        bfPending = postMrcDirectSliceDeferredBf(adapter, q, dst, src, slice, MrcDirectMaxWqeBytes);
      }
    } else {
      const size_t headerDst = transport.symmetricOffset(&gateway.dispatchControl_->recvHeader);
      const size_t headerSrc = transport.symmetricOffset(&gateway.dispatchControl_->sendHeader);
      const MrcSlice slice = computeMrcSlice(frameBytes, q, numChannels);
      postMrcDirectSlice(adapter, q, headerDst, headerSrc, sizeof(InterDomainDispatchHeader), dst, src, slice,
                         MrcDirectMaxWqeBytes);
    }
  }
  syncNamedBarrier(1, kExchangeThreads);

  if (q == 0 && laneIdx == 0) {
    if (prof != nullptr) prof[kProfD1PostAndPdlTrig] = readGlobalTimerNs();
  }

  if (useCodec) {
    if (q == 0 && laneIdx == 0) {
      uint32_t recvMeta = 0u;
      sNeedFlush[0] = adapter.waitWithoutFlushWithMeta(0, &recvMeta) ? 1u : 0u;
      const int rawRecvQps =
          static_cast<int>((recvMeta & mscclpp::detail::GpuNetIoImmediateDeviceHandle::signalMetaValueMask) + 1u);
      sRecvQps = rawRecvQps > numChannels ? numChannels : rawRecvQps;
    }
    syncNamedBarrier(1, kExchangeThreads);
    const int recvQps = sRecvQps;
    if (laneIdx == 0) {
      if (q > 0 && q < recvQps) {
        sNeedFlush[q] = adapter.waitWithoutFlush(q) ? 1u : 0u;
      }
      if (q > 0) {
        MrcDirectGatewayAdapter::waitBlueFlameSource(bfPending);
        bfPending = false;
      }
    }
    syncNamedBarrier(1, kExchangeThreads);
    if (q == 0 && laneIdx == 0) {
      bool anyFlush = false;
      for (int i = 0; i < recvQps; ++i) {
        anyFlush = anyFlush || (sNeedFlush[i] != 0u);
      }
      if (bfPending) {
        MrcDirectGatewayAdapter::waitBlueFlameSource(true);
        bfPending = false;
      }
      if (anyFlush) {
        auto dma = adapter.postReceiveVisibility(0);
        adapter.waitReceiveVisibility(0, dma);
      }
    }
  } else {
    if (laneIdx == 0 && q < numChannels) {
      sNeedFlush[q] = adapter.waitWithoutFlush(q) ? 1u : 0u;
    }
    syncNamedBarrier(1, kExchangeThreads);
    if (q == 0 && laneIdx == 0) {
      bool anyFlush = false;
      for (int i = 0; i < numChannels; ++i) {
        anyFlush = anyFlush || (sNeedFlush[i] != 0u);
      }
      if (anyFlush) {
        adapter.completeReceiveVisibility(0);
      }
    }
    syncNamedBarrier(1, kExchangeThreads);
    if (laneIdx == 0 && q < numChannels) {
      const int chunks = configCellDiv(gateway.maxTokensPerRank_, gateway.nTokensPerChunk_);
      mscclpp::atomicStore<uint64_t, mscclpp::scopeSystem>(gateway.dispatchControl_->qpSignals + q,
                                                           configCellDiv(chunks > q ? chunks - q : 0, numChannels),
                                                           mscclpp::memoryOrderRelease);
    }
    syncNamedBarrier(1, kExchangeThreads);
  }

  if (q == 0 && laneIdx == 0) {
    if (prof != nullptr) prof[kProfD1WaitDone] = readGlobalTimerNs();
    mscclpp::atomicStore<int, mscclpp::scopeDevice>(&gateway.dispatchScratch_->dispatchRemoteReady, 1,
                                                    mscclpp::memoryOrderRelease);
  }
}
#endif

template <int Hidden, DispatchDataType DataType, int ScaleBlockSize>
__global__ __launch_bounds__(DispatchStreamNThreads, 1) void hierarchicalDispatchKernelStream(
    void* output, void* outputScales, int* outputSrcInfo, int* outputIds, float* outputWeights, int64_t* outputLayout,
    int* outputCount, const int64_t* routes, const float* weights, const void* input, Workload workload,
    void* recvBuffer, const DeviceContext* context) {
#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && MSCCLPP_BULK_AVAILABLE && defined(MSCCLPP_GPUNETIO_SDK)
  static_assert(DataType == DispatchDataType::BF16 || DataType == DispatchDataType::FP8_E4M3_STATIC);
  using ElementType = DispatchElementType<DataType>;
  constexpr size_t HiddenBytes = static_cast<size_t>(Hidden) * sizeof(ElementType);
  constexpr size_t PayloadBytes = InterDomainDispatchPayload::payloadBytes(Hidden, sizeof(ElementType), 0);
  static_assert(PayloadBytes % sizeof(uint16_t) == 0);
  constexpr int CodecHiddenU16 = static_cast<int>(PayloadBytes / sizeof(uint16_t));
  extern __shared__ __align__(128) uint8_t sharedMemory[];
  WorkspaceView workspace(context->workspace_, context->numRanks_, workload.numExperts_);
  const uint32_t flag = getDispatchFlag(workspace) + 1;
  const TransportView transport(context);
  const auto& hierarchicalCtx = context->hierarchicalCtx_;
  const size_t stride = InterDomainDispatchPayload::stride(Hidden, workload.numTopk_, sizeof(ElementType), 0);
  Gateway gateway(transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_, stride,
                  hierarchicalCtx.dispatchSendBuffer_, hierarchicalCtx.dispatchRecvBuffer_,
                  hierarchicalCtx.dispatchControl_->qpSignals, hierarchicalCtx.dispatchScratch_->chunkReadySignals,
                  &hierarchicalCtx.dispatchControl_->completionSignal, nullptr,
                  &hierarchicalCtx.dispatchScratch_->forwardComplete);

  if (blockIdx.x == 0) {
    // Warp-specialized CTA 0 (co-resident at t = 0 with all nWorkers worker CTAs):
    // - Warps 0..3 (tid < 128): 4-warp parallel BlueFlame WQE posting + completion wait.
    // - Warps 4..7 (tid >= 128): concurrently reset combineGateway signals while warps 0..3 wait.
    constexpr int kExchangeThreads = 4 * WARP_SIZE;
    if (static_cast<int>(threadIdx.x) < kExchangeThreads) {
      exchangeMrcDispatchDirectStream4WarpNoInline(context, flag);
    } else {
      const Gateway combineGateway(transport, hierarchicalCtx.gatewayRank_, hierarchicalCtx.nTokensPerChunk_, 0,
                                   hierarchicalCtx.combineSendBuffer_, hierarchicalCtx.combineRecvBuffer_,
                                   hierarchicalCtx.combineControl_->qpSignals, hierarchicalCtx.combineChunkReady_,
                                   nullptr, hierarchicalCtx.combineChunkLoadReady_);
      combineGateway.reset<Gateway::Scope::ThreadGroup>(hierarchicalCtx.maxTokensPerRank_,
                                                        static_cast<int>(threadIdx.x) - kExchangeThreads,
                                                        static_cast<int>(blockDim.x) - kExchangeThreads);
    }
    return;
  }

  const int workerIdx = static_cast<int>(blockIdx.x) - 1;
  const int nWorkers = static_cast<int>(gridDim.x) - 1;
  const int tid = static_cast<int>(threadIdx.x);
  const int warpIdx = tid / WARP_SIZE;
  const int laneIdx = getLaneId();
  const int nTopk = workload.numTopk_;
  const int nRanks = context->numRanks_;
  const int nLocalExperts = workload.numExperts_ / nRanks;
  const bool useCodec = hierarchicalCtx.mrcDispatchCodec_;
  auto* state = hierarchicalCtx.dispatchControl_;
  auto* workspaces =
      reinterpret_cast<WarpForwardWorkspace<HiddenBytes, 0>*>(sharedMemory + dispatchSharedControlBytes(nRanks, true));
  auto& ws = workspaces[0];

  const int profCtaN = nWorkers > 8 ? 8 : (nWorkers - 1);
  const bool isProfCta0 = (workerIdx == 0);
  const bool isProfCtaN = (workerIdx == profCtaN);
  uint64_t* prof = (tid == 0 && hierarchicalCtx.dispatchProfileBuffer_ != nullptr)
                       ? dispatchProfileSlot(hierarchicalCtx.dispatchProfileBuffer_, static_cast<uint64_t>(flag))
                       : nullptr;
  uint64_t tEntry = 0u;
  uint64_t tLoad = 0u;
  uint64_t tEnc = 0u;
  uint64_t tAtom = 0u;
  if (prof != nullptr) {
    tEntry = readGlobalTimerNs();
    if (isProfCta0) prof[kProfD0Cta0Entry] = tEntry;
  }

  __shared__ int sHasRemote;
  __shared__ int sRemoteTokenIdx;
  __shared__ bool sIsLastRemotePack;
  __shared__ bool sIsLastLocalPack;
  __shared__ bool sIsLastStreamWorker;

  if (workload.numTokens_ <= nWorkers) {
    // Fast path (1 token per 256-thread worker CTA):
    // 1. Phase 1A: TMA bulkLoad token into ws.staged + route prep + 256-thread EPC-D encode (no
    //    NVLink TMA traffic yet). Last CTA finalizes frame on warp 0 and wakes CTA 0 immediately.
    // 2. Phase 1B + intra-domain RecvSource: fire NVLink TMA bulkStores, local metadata, peer
    //    signals, and intra-domain RecvSource immediately in parallel with CTA 0's RDMA post + RTT.
    // 3. Phase 2: wait for dispatchRemoteReady == 1, then 256-thread decode + forward.
    const bool hasToken = workerIdx < workload.numTokens_;
    RankMajorRoute route{-1, -1, false, -1};
    float weight = 0.0f;
    bool isLocalLeader = false;
    uint8_t* sendToken = nullptr;
    uint32_t phase = 0;

    if (hasToken) {
      if (tid == 0) {
        ws.barrier.init();
        ws.barrier.arriveAndExpect(HiddenBytes);
        mscclpp::bulkLoad(ws.staged, static_cast<const uint8_t*>(input) + static_cast<size_t>(workerIdx) * HiddenBytes,
                          HiddenBytes, ws.barrier);
      }
      if (warpIdx == 0) {
        route = prepareRankMajorRoute(workspace, routes, workerIdx, nTopk, nLocalExperts, workload.maxTokensPerRank_,
                                      laneIdx, workload.numExperts_);
        weight = route.expertIdx >= 0 ? (weights == nullptr ? 1.0f : weights[workerIdx * nTopk + laneIdx]) : 0.0f;
        const bool isRemote = route.dstRank >= 0 && !transport.isIntraDomainPeer(route.dstRank);
        const bool hasRemote = __any_sync(0xffffffff, isRemote);
        int remoteTokenIdx = -1;
        if (laneIdx == 0 && hasRemote) remoteTokenIdx = atomicAdd(&hierarchicalCtx.dispatchScratch_->nRemoteTokens, 1);
        remoteTokenIdx = __shfl_sync(0xffffffff, remoteTokenIdx, 0);
        if (laneIdx == 0) {
          hierarchicalCtx.combineRemoteTokenIndices_[workerIdx] = remoteTokenIdx;
          sHasRemote = hasRemote ? 1 : 0;
          sRemoteTokenIdx = remoteTokenIdx;
        }
        isLocalLeader = route.dstRank >= 0 && route.isLeader && !isRemote;
        if (hasRemote) {
          EP_DEVICE_ASSERT(remoteTokenIdx >= 0 && remoteTokenIdx < hierarchicalCtx.maxTokensPerRank_);
          if (!useCodec) {
            sendToken = static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_) +
                        static_cast<size_t>(remoteTokenIdx) * gateway.tokenBytes();
            if (laneIdx < nTopk) {
              const InterDomainDispatchPayload payload(sendToken, Hidden, nTopk, sizeof(ElementType), 0);
              payload.expertIds_[laneIdx] = route.expertIdx;
              payload.topkWeights_[laneIdx] = weight;
              payload.dstSlots_[laneIdx] = route.destinationSlot;
            }
          }
        }
      }

      if (tid == 0) ws.barrier.wait(phase);
      __syncthreads();
      mscclpp::bulkFence();
      if (prof != nullptr) {
        tLoad = readGlobalTimerNs();
        if (isProfCta0) prof[kProfD0Cta0LoadDone] = tLoad;
      }

      if (sHasRemote) {
        if (useCodec) {
          codec::epcdFusedEncodeTokenBlock<CodecHiddenU16, DispatchStreamNThreads>(
              reinterpret_cast<const uint16_t*>(ws.staged), static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_),
              &hierarchicalCtx.dispatchScratch_->codecPayloadCursor, static_cast<uint32_t>(sRemoteTokenIdx),
              static_cast<uint32_t>(workload.numTokens_), static_cast<uint32_t>(nTopk), static_cast<uint32_t>(nRanks),
              route.expertIdx, weight, route.destinationSlot, static_cast<uint32_t>(tid));
        } else {
          if (warpIdx == 0) mscclpp::bulkFence();
          if (tid == 0) {
            mscclpp::bulkStore(sendToken, ws.staged, PayloadBytes);
            mscclpp::bulkStoreCommit();
            mscclpp::bulkStoreWait();
          }
        }
      }
      __syncthreads();
      if (prof != nullptr) {
        tEnc = readGlobalTimerNs();
        if (isProfCta0) prof[kProfD0Cta0EncodeDone] = tEnc;
      }
    }

    // Last Phase-1A worker finalizes the remote frame on warp 0 & wakes CTA 0 immediately.
    // No __threadfence_system() here: CTA 0's submit_bf<SYNC_SCOPE_SYS> flushes to the NIC.
    if (tid == 0) {
      sIsLastRemotePack =
          mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(&hierarchicalCtx.dispatchScratch_->nCompletedRemotePack, 1,
                                                             mscclpp::memoryOrderAcqRel) == nWorkers - 1;
      if (prof != nullptr) {
        tAtom = readGlobalTimerNs();
        if (isProfCta0) prof[kProfD0Cta0AtomicDone] = tAtom;
      }
    }
    __syncthreads();
    if (sIsLastRemotePack && warpIdx == 0) {
      if (laneIdx == 0) hierarchicalCtx.dispatchScratch_->nCompletedRemotePack = 0;
      for (int peerIdx = laneIdx; peerIdx < nRanks; peerIdx += WARP_SIZE) {
        const int nTokens = workspace.dispatchRankPayloadSlots_[peerIdx];
        if (useCodec) {
          auto* rankCounts = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_) +
                                                        codec::EpcdHeaderBytes);
          rankCounts[peerIdx] = nTokens;
        } else {
          state->sendHeader.nTokensPerRank[peerIdx].write(nTokens, flag);
        }
      }
      if (useCodec) {
        const uint32_t nRemote = static_cast<uint32_t>(hierarchicalCtx.dispatchScratch_->nRemoteTokens);
        codec::epcdFusedFinalizeFrame(
            static_cast<uint8_t*>(hierarchicalCtx.dispatchSendBuffer_),
            &hierarchicalCtx.dispatchScratch_->codecPayloadCursor, &hierarchicalCtx.dispatchScratch_->codecSendBytes,
            nRemote, static_cast<uint32_t>(workload.numTokens_), static_cast<uint32_t>(CodecHiddenU16),
            static_cast<uint32_t>(nTopk), static_cast<uint32_t>(nRanks), static_cast<uint64_t>(flag),
            static_cast<uint32_t>(transport.rank_), static_cast<uint32_t>(hierarchicalCtx.gatewayRank_),
            hierarchicalCtx.dispatchCodecFrameCap_, static_cast<uint32_t>(laneIdx), static_cast<uint32_t>(WARP_SIZE));
      } else if (laneIdx == 0) {
        state->sendHeader.nRemoteTokens.write(hierarchicalCtx.dispatchScratch_->nRemoteTokens, flag);
      }
      __syncwarp();
      if (laneIdx == 0) {
        const uint64_t tFin = prof != nullptr ? readGlobalTimerNs() : 0u;
        mscclpp::atomicStore<int, mscclpp::scopeDevice>(&hierarchicalCtx.dispatchScratch_->dispatchSendReady, 1,
                                                        mscclpp::memoryOrderRelease);
        if (prof != nullptr) {
          prof[kProfD0LastEntry] = tEntry;
          prof[kProfD0LastLoadDone] = tLoad;
          prof[kProfD0LastEncodeDone] = tEnc;
          prof[kProfD0LastAtomicDone] = tAtom;
          prof[kProfD0LastFenceDone] = tFin;
          prof[kProfD0LastPdlTrig] = readGlobalTimerNs();
        }
      }
    }
    if (prof != nullptr && isProfCta0) prof[kProfD0Cta0PdlTrig] = readGlobalTimerNs();

    // Phase 1B: Fire intra-domain NVLink TMA bulkStore + metadata + peer signals immediately in
    // parallel with CTA 0's RDMA post and RTT (never stall Phase 1B behind RDMA doorbell posting).
    if (hasToken && warpIdx == 0) {
      mscclpp::bulkFence();
      const unsigned int leaderMask = __ballot_sync(0xffffffff, isLocalLeader);
      if (isLocalLeader) {
        EP_DEVICE_ASSERT(route.destinationSlot >= 0 && route.destinationSlot < workload.maxTokensPerRank_);
        auto* dstBuffer = static_cast<uint8_t*>(transport.mappedBuffer(output, route.dstRank));
        const size_t dstTokenIdx =
            static_cast<size_t>(transport.rank_) * workload.maxTokensPerRank_ + route.destinationSlot;
        mscclpp::bulkStore(dstBuffer + dstTokenIdx * HiddenBytes, ws.staged, HiddenBytes);
        mscclpp::bulkStoreCommit();
      }
      const int outputExpertIdx =
          workload.emitLocalExpertIds_ && route.expertIdx >= 0 ? route.expertIdx % nLocalExperts : route.expertIdx;
      sendTokenMetaIntraDomain(transport, outputIds, outputWeights, transport.rank_, route.dstRank,
                               route.destinationSlot, outputExpertIdx, weight, leaderMask, nTopk,
                               workload.maxTokensPerRank_, workload.invalidTokenExpertId_);
      if (isLocalLeader) {
        mscclpp::bulkStoreWait();
      }
      __syncwarp();
      __threadfence_system();
      __syncwarp();
      if (laneIdx == 0) {
        ws.barrier.invalidate();
      }
    }

    // Last Phase-1B worker publishes intra-domain counts & peer signals.
    if (tid == 0) {
      sIsLastLocalPack =
          mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(&hierarchicalCtx.dispatchScratch_->nCompletedProducers, 1,
                                                             mscclpp::memoryOrderAcqRel) == nWorkers - 1;
    }
    __syncthreads();
    if (sIsLastLocalPack) {
      for (int peerIdx = tid; peerIdx < nRanks; peerIdx += DispatchStreamNThreads) {
        if (transport.isIntraDomainPeer(peerIdx)) {
          const int nTokens = workspace.dispatchRankPayloadSlots_[peerIdx];
          auto* counts = static_cast<mscclpp::LL8Packet*>(transport.mappedBuffer(recvBuffer, peerIdx));
          counts[transport.rank_].write(nTokens, flag);
          if (nTokens > 0) {
            if (transport.isSelf(peerIdx)) {
              workspace.dispatchLocalPayloadReady_->release();
            } else {
              transport.baseMemoryChannels_[peerIdx].signal();
            }
          }
        }
      }
    }
    if (prof != nullptr) {
      const uint64_t tP1b = readGlobalTimerNs();
      if (isProfCta0) prof[kProfD0Cta0Phase1bDone] = tP1b;
      if (sIsLastRemotePack) prof[kProfD0LastPhase1bDone] = tP1b;
    }
  } else {
    // General fallback when numTokens > nWorkers (e.g., 256+ tokens or small worker limit).
    dispatchProduceWarp<Hidden, DataType>(output, outputIds, outputWeights, input, routes, weights, workload, context,
                                          transport, gateway, sharedMemory, workerIdx, nWorkers, 1);
    __syncthreads();
    if (tid == 0) {
      sIsLastLocalPack =
          mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(&hierarchicalCtx.dispatchScratch_->nCompletedProducers, 1,
                                                             mscclpp::memoryOrderAcqRel) == nWorkers - 1;
    }
    __syncthreads();
    if (sIsLastLocalPack) {
      dispatchControlFromScratch(workload, recvBuffer, context, transport, flag, /*resetCombineGateway=*/false,
                                 static_cast<uint32_t>(CodecHiddenU16));
      __syncthreads();
      if (tid == 0) {
        __threadfence_system();
        mscclpp::atomicStore<int, mscclpp::scopeDevice>(&hierarchicalCtx.dispatchScratch_->dispatchSendReady, 1,
                                                        mscclpp::memoryOrderRelease);
      }
    }
    __syncthreads();
  }

  // Overlapped intra-domain RecvSource (runs behind CTA 0's RDMA wait!).
  if (prof != nullptr) {
    const uint64_t t = readGlobalTimerNs();
    if (isProfCta0) prof[kProfD2Cta0Entry] = t;
    if (isProfCtaN) prof[kProfD2CtaNEntry] = t;
  }
  for (int source = workerIdx; source < nRanks; source += nWorkers) {
    if (!transport.isIntraDomainPeer(source)) continue;
    __syncthreads();
    dispatchRankMajorRecvSource(outputIds, outputWeights, outputCount, transport, workspace, source, nTopk,
                                workload.maxTokensPerRank_, workload.invalidTokenExpertId_, recvBuffer, flag,
                                reinterpret_cast<int*>(sharedMemory), hierarchicalCtx.dispatchControl_->payloadReady);
  }
  if (prof != nullptr) {
    const uint64_t t = readGlobalTimerNs();
    if (isProfCta0) prof[kProfD2Cta0IntraRecvDone] = t;
    if (isProfCtaN) prof[kProfD2CtaNIntraRecvDone] = t;
  }

  // Phase 2: Wait for CTA 0's RDMA arrival, then 256-thread decode + forward.
  if (tid == 0) {
    waitAtLeast<mscclpp::scopeDevice>(&hierarchicalCtx.dispatchScratch_->dispatchRemoteReady, 1);
  }
  __syncthreads();
  if (prof != nullptr) {
    const uint64_t t = readGlobalTimerNs();
    if (isProfCta0) prof[kProfD2Cta0PdlSyncDone] = t;
    if (isProfCtaN) prof[kProfD2CtaNPdlSyncDone] = t;
  }

  if (useCodec) {
    dispatchForwardCodecBlock<Hidden, DataType, DispatchStreamNThreads>(
        output, outputScales, outputIds, outputWeights, outputCount, workload, recvBuffer, context, transport, gateway,
        flag, sharedMemory, workerIdx, nWorkers);
  } else {
    dispatchForward<Hidden, DataType>(output, outputScales, outputIds, outputWeights, workload, recvBuffer, context,
                                      transport, gateway, flag, sharedMemory, workerIdx, nWorkers,
                                      /*requestedForwardWarps=*/1);
  }
  if (prof != nullptr) {
    const uint64_t t = readGlobalTimerNs();
    if (isProfCta0) prof[kProfD2Cta0ForwardDone] = t;
    if (isProfCtaN) prof[kProfD2CtaNForwardDone] = t;
  }

  // Phase 3: Inter-domain RecvSource completion (codec mode already read counts & padded tails on
  // warp 1 inside dispatchForwardCodecBlock, so only the payloadReady wait remains).
  for (int source = workerIdx; source < nRanks; source += nWorkers) {
    if (transport.isIntraDomainPeer(source)) continue;
    if (useCodec) {
      if (tid == 0) {
        Gateway::waitIntraDomain(hierarchicalCtx.dispatchControl_->payloadReady, source, flag);
      }
      continue;
    }
    __syncthreads();
    dispatchRankMajorRecvSource(outputIds, outputWeights, outputCount, transport, workspace, source, nTopk,
                                workload.maxTokensPerRank_, workload.invalidTokenExpertId_, recvBuffer, flag,
                                reinterpret_cast<int*>(sharedMemory), hierarchicalCtx.dispatchControl_->payloadReady);
  }
  if (prof != nullptr) {
    const uint64_t t = readGlobalTimerNs();
    if (isProfCta0) prof[kProfD2Cta0InterRecvDone] = t;
    if (isProfCtaN) prof[kProfD2CtaNInterRecvDone] = t;
  }

  // Clean per-epoch reset on the last exiting worker CTA (guarantees no worker is still polling
  // dispatchRemoteReady or running warp-1 padding before flags are cleared/updated).
  __syncthreads();
  if (tid == 0) {
    sIsLastStreamWorker =
        mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(&hierarchicalCtx.dispatchScratch_->nCompletedDispatchStream,
                                                           1, mscclpp::memoryOrderAcqRel) == nWorkers - 1;
  }
  __syncthreads();
  if (sIsLastStreamWorker) {
    if (tid == 0) {
      hierarchicalCtx.dispatchScratch_->nCompletedDispatchStream = 0;
      hierarchicalCtx.dispatchScratch_->nCompletedProducers = 0;
      hierarchicalCtx.dispatchScratch_->dispatchSendReady = 0;
      hierarchicalCtx.dispatchScratch_->dispatchRemoteReady = 0;
    }
    for (int slot = tid; slot < DispatchFlagSlots; slot += DispatchStreamNThreads) {
      workspace.dispatchFlags_[slot] = flag;
    }
  }
#endif
}

struct HierarchicalDispatchKernelSelector {
  template <int Hidden, DispatchDataType DataType, int ScaleBlockSize>
  static auto get() {
    return hierarchicalDispatchKernel<Hidden, DataType, ScaleBlockSize>;
  }

  template <int Hidden, DispatchDataType DataType, int ScaleBlockSize>
  static auto getMrc() {
    return hierarchicalDispatchKernelMrc<Hidden, DataType, ScaleBlockSize>;
  }

  template <int Hidden, DispatchDataType DataType, int ScaleBlockSize>
  static auto getStream() {
    return hierarchicalDispatchKernelStream<Hidden, DataType, ScaleBlockSize>;
  }
};

void hierarchicalDispatch(void* output, void* outputScales, int* outputTopkIdx, float* outputTopkWeights,
                          int* outputCount, const void* input, const int64_t* topkIdx, const float* topkWeights,
                          const Workload& workload, void* recvBuffer, const DeviceContext& context, int numBlocks,
                          cudaStream_t stream) {
  EP_HOST_ASSERT(context.hierarchicalCtx_.portChannelCtx_ != nullptr);
  dispatchAlgorithm<DispatchLayout::RANK_MAJOR, HierarchicalDispatchKernelSelector, true>(
      output, outputScales, nullptr, outputTopkIdx, outputTopkWeights, nullptr, outputCount, input, topkIdx,
      topkWeights, workload, recvBuffer, context, numBlocks, stream);
}

}  // namespace mscclpp::ep
