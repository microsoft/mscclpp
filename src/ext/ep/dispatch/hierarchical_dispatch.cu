// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "common/gateway.cuh"
#include "common/quantization.cuh"
#include "dispatch/common.cuh"

namespace mscclpp::ep {

#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && MSCCLPP_BULK_AVAILABLE

MSCCLPP_DEVICE_INLINE int hierarchicalNumForwardBlocks(int nGridBlocks) {
  const int nForwardBlocks = (nGridBlocks - 1) / 2;
  return nForwardBlocks < HierarchicalMaxForwardBlocks ? nForwardBlocks : HierarchicalMaxForwardBlocks;
}

template <int MaxGroups>
MSCCLPP_DEVICE_INLINE int hierarchicalNumProduceGroups(int nTokens, int nProducers) {
  static_assert(MaxGroups == 1 || MaxGroups == 2 || MaxGroups == 4);
  if constexpr (MaxGroups == 1) return 1;
  if constexpr (MaxGroups == 2) return nTokens <= nProducers ? 1 : 2;
  return nTokens <= nProducers ? 1 : (nTokens <= 2 * nProducers ? 2 : 4);
}

// Count tokens per destination rank and, per connection, tokens with at least one route into that connection's remote
// domain.
MSCCLPP_DEVICE_INLINE void dispatchCountRoutes(const int64_t* routes, const Workload& workload,
                                               const TransportView& transport,
                                               const HierarchicalDeviceContext& hierarchicalCtx, int* rankTokenCounts,
                                               int* connectionTokenCounts) {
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
    const int dstDomain = dstRank >= 0 ? dstRank / hierarchicalCtx.nRanksPerDomain_ : -1;
    const int remoteDomain = dstDomain != hierarchicalCtx.domainIdx_ ? dstDomain : -1;
    const unsigned int sameDomainMask = __match_any_sync(0xffffffff, remoteDomain) & subWarpMask;
    if (remoteDomain >= 0 && (__ffs(sameDomainMask) - 1 == laneIdx)) {
      atomicAdd_block(connectionTokenCounts + hierarchicalCtx.domainConnIdx(remoteDomain), 1);
    }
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
  for (int begin = 0; begin < totalEntries; begin += WARP_SIZE) {
    const int index = begin + laneId;
    const bool valid = index < totalEntries;
    const int destination = valid ? index / nTopk : 0;
    const int routeSlot = valid ? index % nTopk : 0;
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
      static_cast<int*>(transport.mappedBuffer(outputTopkIdx, peerRank))[outputIdx] =
          routeRank == peerRank ? routeExpert : invalidTokenExpertId;
      static_cast<float*>(transport.mappedBuffer(outputTopkWeights, peerRank))[outputIdx] =
          routeRank == peerRank ? routeWeight : 0.0f;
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
  const int outputExpertIdx = workload.emitLocalExpertIds_ && expertIdx >= 0 ? expertIdx % nLocalExperts : expertIdx;
  sendTokenMetaIntraDomain(transport, outputIds, outputWeights, sourceRank, dstRank, slotIdx, outputExpertIdx, weight,
                           leaderMask, workload.numTopk_, workload.maxTokensPerRank_, workload.invalidTokenExpertId_);
  if (isLocalLeader) mscclpp::bulkStoreWait();
  __syncwarp();
}

// Producer blocks: quantize or TMA-load input tokens with SM-first token striding, prioritize inter-domain
// enqueuing into each target connection's send buffer so RDMA chunks post early, and then send intra-domain tokens.
template <int Hidden, DispatchDataType DataType>
MSCCLPP_DEVICE_INLINE void dispatchProduce(void* output, void* outputScales, int* outputIds, float* outputWeights,
                                           const void* input, const int64_t* routes, const float* weights,
                                           const Workload& workload, const DeviceContext* context,
                                           const TransportView& transport, size_t tokenBytes, uint8_t* sharedMemory,
                                           int producerIdx, int nProducers) {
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
  // Register copy: reading fields through `context` after barriers or atomics reloads them from global memory on the
  // critical path.
  const HierarchicalDeviceContext hierarchicalCtx = context->hierarchicalCtx_;
  const int nConnections = hierarchicalCtx.nConnections();
  const int nTopk = workload.numTopk_;
  const int nLocalExperts = workload.numExperts_ / context->numRanks_;
  auto* workspaces = reinterpret_cast<WarpForwardWorkspace<HiddenBytes, ScaleBytes>*>(
      sharedMemory + dispatchSharedControlBytes(context->numRanks_, true));
  auto* staged = workspaces[groupIdx].staged;
  auto& barrier = workspaces[groupIdx].barrier;
  // The token's compact slot on each connection, broadcast to the group's enqueuing threads. Producer blocks use the
  // shared control region for receiving only after the receive loop's __syncthreads().
  static_assert(MaxProduceGroups * HierarchicalMaxRemoteDomains * sizeof(int) <= dispatchSharedControlBytes(0, true));
  int* groupRemoteTokenIndices = reinterpret_cast<int*>(sharedMemory) + groupIdx * HierarchicalMaxRemoteDomains;
  const bool quantizeInput =
      DataType == DispatchDataType::MXFP8_E4M3 ||
      (DataType == DispatchDataType::FP8_E4M3_STATIC && workload.inputMode_ == QuantConfig::InputMode::QUANTIZE);
  // Stripe tokens across producer blocks first to spread small workloads across SMs.
  const int firstTokenIdx = groupIdx * nProducers + producerIdx;
  const int tokenStride = nProducers * nGroups;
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
      const int dstDomain = route.dstRank >= 0 ? route.dstRank / hierarchicalCtx.nRanksPerDomain_ : -1;
      const int remoteDomain = dstDomain != hierarchicalCtx.domainIdx_ ? dstDomain : -1;
      isRemote = remoteDomain >= 0;
      // The first lane routed to each remote domain reserves the token's compact slot on that domain's connection.
      const unsigned int sameDomainMask = __match_any_sync(0xffffffff, remoteDomain);
      const bool isDomainLeader = isRemote && __ffs(sameDomainMask) - 1 == laneIdx;
      const int connIdx = isRemote ? hierarchicalCtx.domainConnIdx(remoteDomain) : -1;
      int connectionTokenIdx = -1;
      if (isDomainLeader) connectionTokenIdx = atomicAdd(&hierarchicalCtx.dispatchScratch_->nRemoteTokens[connIdx], 1);
      int laneConnectionTokenIdx = -1;
      for (unsigned int leaderMask = __ballot_sync(0xffffffff, isDomainLeader); leaderMask != 0;
           leaderMask &= leaderMask - 1) {
        const int leaderLane = __ffs(leaderMask) - 1;
        const int leaderConnIdx = __shfl_sync(0xffffffff, connIdx, leaderLane);
        const int leaderTokenIdx = __shfl_sync(0xffffffff, connectionTokenIdx, leaderLane);
        EP_DEVICE_ASSERT(leaderTokenIdx >= 0 && leaderTokenIdx < hierarchicalCtx.maxTokensPerRank_);
        if (laneIdx == leaderConnIdx) laneConnectionTokenIdx = leaderTokenIdx;
        if (laneIdx < nTopk) {
          auto* sendToken =
              hierarchicalCtx.dispatchSendBuffer(leaderConnIdx) + static_cast<size_t>(leaderTokenIdx) * tokenBytes;
          const InterDomainDispatchPayload payload(sendToken, Hidden, nTopk, sizeof(ElementType), ScaleBytes);
          payload.expertIds_[laneIdx] = route.expertIdx;
          payload.topkWeights_[laneIdx] = weight;
          payload.dstSlots_[laneIdx] = route.destinationSlot;
        }
      }
      // Lane l records the token's compact slot on connection l, or -1, for enqueuing and for combine.
      if (laneIdx < nConnections) {
        hierarchicalCtx.combineRemoteTokenIndices(tokenIdx)[laneIdx] = laneConnectionTokenIdx;
        groupRemoteTokenIndices[laneIdx] = laneConnectionTokenIdx;
      }
    }

    if (!quantizeInput && groupThreadIdx == 0) barrier.wait(phase);
    mscclpp::bulkFence();
    syncNamedBarrier(groupBarrierId, nGroupThreads);

    for (int connIdx = 0; connIdx < nConnections; ++connIdx) {
      const int remoteTokenIdx = groupRemoteTokenIndices[connIdx];
      if (remoteTokenIdx < 0) continue;
      makeDispatchGateway(transport, hierarchicalCtx, connIdx, tokenBytes)
          .enqueue<Gateway::Scope::ThreadGroup, PayloadBytes>(remoteTokenIdx, staged, groupThreadIdx, nGroupThreads,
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
  if (!quantizeInput && groupThreadIdx == 0) barrier.invalidate();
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

// Block 0 counts routes, publishes intra-domain readiness, and posts every connection's RDMA transfers concurrently:
// lane l of warp chanId posts connection l's channel chanId.
MSCCLPP_DEVICE_INLINE void dispatchControl(const int64_t* routes, const Workload& workload, void* recvBuffer,
                                           const DeviceContext* context, const TransportView& transport,
                                           size_t tokenBytes, uint32_t flag, int* rankTokenCounts) {
  const int nRanks = context->numRanks_;
  const int laneIdx = getLaneId();
  const int warpIdx = static_cast<int>(threadIdx.x) / WARP_SIZE;
  // Register copy: reading fields through `context` after barriers or atomics reloads them from global memory on the
  // critical path.
  const HierarchicalDeviceContext hierarchicalCtx = context->hierarchicalCtx_;
  const int nConnections = hierarchicalCtx.nConnections();
  const int nRanksPerDomain = hierarchicalCtx.nRanksPerDomain_;
  auto* controls = hierarchicalCtx.dispatchControl_;
  const int nQps = transport.portChannelCtx_->numQpsPerPeer;
  int* connectionTokenCounts = rankTokenCounts + nRanks;
  WorkspaceView workspace(context->workspace_, nRanks, workload.numExperts_);
  // Lane l of each posting warp drives connection l. Build its gateway and header endpoints before the barriers so the
  // header post does not wait on context loads.
  const int postConnIdx = laneIdx < nConnections ? laneIdx : 0;
  auto gateway = makeDispatchGateway(transport, hierarchicalCtx, postConnIdx, tokenBytes);
  auto* remoteRecvHeader = controls[hierarchicalCtx.reverseConnIdx(postConnIdx)].recvHeader.packets();
  const auto* sendHeader = controls[postConnIdx].sendHeader.packets();

  for (int idx = threadIdx.x; idx < nRanks + nConnections; idx += blockDim.x) rankTokenCounts[idx] = 0;
  for (int connIdx = 0; connIdx < nConnections; ++connIdx) {
    makeCombineGateway(transport, hierarchicalCtx, connIdx, 0)
        .reset<Gateway::Scope::ThreadGroup>(hierarchicalCtx.maxTokensPerRank_, static_cast<int>(threadIdx.x),
                                            static_cast<int>(blockDim.x));
  }
  __syncthreads();
  dispatchCountRoutes(routes, workload, transport, hierarchicalCtx, rankTokenCounts, connectionTokenCounts);
  __syncthreads();

  // Each connection's header carries its remote token count, then per-rank counts of the connection's domain by local
  // index.
  const int nHeaderPackets = static_cast<int>(InterDomainDispatchHeader::nPackets(nRanksPerDomain));
  for (int idx = threadIdx.x; idx < nConnections * nHeaderPackets; idx += blockDim.x) {
    const int connIdx = idx / nHeaderPackets;
    const int packetIdx = idx % nHeaderPackets;
    const int count =
        packetIdx == 0 ? connectionTokenCounts[connIdx]
                       : rankTokenCounts[hierarchicalCtx.connectionDomain(connIdx) * nRanksPerDomain + packetIdx - 1];
    controls[connIdx].sendHeader.packets()[packetIdx].write(count, flag);
  }
  __syncthreads();

  dispatchPublishIntraDomain(recvBuffer, rankTokenCounts, transport, workspace, nQps, flag);
  if (warpIdx < nQps && laneIdx < nConnections) {
    const int chanId = warpIdx;
    const bool isControlChan = chanId == HierarchicalDispatchControlChanId;
    if (isControlChan) gateway.postPackets(chanId, remoteRecvHeader, sendHeader, nHeaderPackets);
    gateway.postChunks(chanId, connectionTokenCounts[postConnIdx], /*flushChannel=*/!isControlChan);
    if (isControlChan) {
      gateway.waitForward();
      gateway.signalForwardComplete(chanId);
    }
  }
}

// Forwarder blocks: each connection's forwarder warps receive its header, forward the tokens its rail peer sent within
// the domain, and signal intra-domain receivers once the connection finishes forwarding.
template <int Hidden, DispatchDataType DataType>
MSCCLPP_DEVICE_INLINE void dispatchForward(void* output, void* outputScales, int* outputIds, float* outputWeights,
                                           const Workload& workload, void* recvBuffer, const DeviceContext* context,
                                           const TransportView& transport, size_t tokenBytes, uint32_t flag,
                                           uint8_t* sharedMemory, int forwarderIdx, int nForwarders) {
  using ElementType = DispatchElementType<DataType>;
  constexpr size_t HiddenBytes = static_cast<size_t>(Hidden) * sizeof(ElementType);
  constexpr size_t ScaleBytes = DataType == DispatchDataType::MXFP8_E4M3 ? Hidden / 32 : 0;
  // Register copy: reading fields through `context` after barriers or atomics reloads them from global memory on the
  // critical path.
  const HierarchicalDeviceContext hierarchicalCtx = context->hierarchicalCtx_;
  auto* controls = hierarchicalCtx.dispatchControl_;
  const int nConnections = hierarchicalCtx.nConnections();
  const int nRanksPerDomain = hierarchicalCtx.nRanksPerDomain_;
  const int domainBase = hierarchicalCtx.domainIdx_ * nRanksPerDomain;
  const int laneIdx = getLaneId();
  const int nTopk = workload.numTopk_;
  const int nLocalExperts = workload.numExperts_ / context->numRanks_;
  auto* workspaces = reinterpret_cast<WarpForwardWorkspace<HiddenBytes, ScaleBytes>*>(
      sharedMemory + dispatchSharedControlBytes(context->numRanks_, true));

  constexpr int NForwardWarps = hierarchicalForwardWarps<Hidden, DataType>();
  constexpr int NWarpGroupThreads = NForwardWarps * WARP_SIZE;
  static_assert(NWarpGroupThreads <= DispatchNThreads);
  const int warpGroupThreadIdx = static_cast<int>(threadIdx.x);
  if (warpGroupThreadIdx < NWarpGroupThreads) {
    const int warpIdx = warpGroupThreadIdx / WARP_SIZE;
    // Stripe warps across forwarder blocks first, then deal them round-robin to connections: connection c gets the
    // warps whose global index is c modulo nConnections, so every connection drains concurrently and its tokens spread
    // across SMs. With fewer warps than connections, each warp forwards several connections in turn.
    const int globalWarpIdx = warpIdx * nForwarders + forwarderIdx;
    const int nTotalWarps = nForwarders * NForwardWarps;
    const int firstTokenIdx = globalWarpIdx / nConnections;
    for (int connIdx = globalWarpIdx % nConnections; connIdx < nConnections; connIdx += nTotalWarps) {
      const int nConnectionWarps = nTotalWarps < nConnections ? 1 : (nTotalWarps - 1 - connIdx) / nConnections + 1;
      // Only the warps that signal this connection's completion read its header: once every one of them has signaled,
      // the rail peer may overwrite the header in its next round.
      const auto& header = controls[connIdx].recvHeader;
      int nIncomingTokens = laneIdx == 0 ? header.nRemoteTokens.read(flag, -1) : 0;
      nIncomingTokens = __shfl_sync(0xffffffffu, nIncomingTokens, 0);
      if (firstTokenIdx == 0) {
        // The connection's leader warp records its token count for combine and relays the rail peer's per-rank token
        // counts to the intra-domain receivers.
        if (laneIdx == 0) hierarchicalCtx.nIncomingTokens_[connIdx] = nIncomingTokens;
        for (int localIdx = laneIdx; localIdx < nRanksPerDomain; localIdx += WARP_SIZE) {
          auto* counts = static_cast<mscclpp::LL8Packet*>(transport.mappedBuffer(recvBuffer, domainBase + localIdx));
          counts[hierarchicalCtx.connectionPeerRank(connIdx)].write(header.nTokensPerRank[localIdx].read(flag, -1),
                                                                    flag);
        }
      }
      const Gateway gateway = makeDispatchGateway(transport, hierarchicalCtx, connIdx, tokenBytes);
      int expertIdx = -1;
      int slotIdx = -1;
      float weight = 0.0f;
      gateway.forward<Gateway::Scope::Warp, HiddenBytes, ScaleBytes>(
          firstTokenIdx, nConnectionWarps, nIncomingTokens, workspaces[warpIdx], output, outputScales,
          [&](int tokenIdx, void* landing) {
            const InterDomainDispatchPayload payload(landing, Hidden, nTopk, sizeof(ElementType), ScaleBytes);
            expertIdx = laneIdx < nTopk ? payload.expertIds_[laneIdx] : -1;
            slotIdx = laneIdx < nTopk ? payload.dstSlots_[laneIdx] : -1;
            weight = laneIdx < nTopk ? payload.topkWeights_[laneIdx] : 0.0f;
            if (laneIdx < nTopk) {
              // Preserve routes for combine before releasing the landing buffer for the next dispatch round.
              hierarchicalCtx.combineRoutes(connIdx, tokenIdx, nTopk)[laneIdx] = {expertIdx, slotIdx, weight};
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
          });
      gateway.signalIntraDomain<Gateway::Scope::Warp>(hierarchicalCtx.dispatchScratch_->nCompletedForwarders + connIdx,
                                                      nConnectionWarps, hierarchicalCtx.dispatchPayloadReady_, flag);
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
  const size_t tokenBytes =
      InterDomainDispatchPayload::stride(Hidden, workload.numTopk_, sizeof(DispatchElementType<DataType>), ScaleBytes);
  if (blockIdx.x == 0) {
    dispatchControl(routes, workload, recvBuffer, context, transport, tokenBytes, flag,
                    reinterpret_cast<int*>(sharedMemory));
  } else {
    const int nGridBlocks = static_cast<int>(gridDim.x);
    const int nWorkers = nGridBlocks - 1;
    const int nForwarders = hierarchicalNumForwardBlocks(nGridBlocks);
    const int workerIdx = static_cast<int>(blockIdx.x) - 1;
    if (workerIdx < nForwarders) {
      dispatchForward<Hidden, DataType>(output, outputScales, outputIds, outputWeights, workload, recvBuffer, context,
                                        transport, tokenBytes, flag, sharedMemory, workerIdx, nForwarders);
    } else {
      const int producerIdx = workerIdx - nForwarders;
      const int nProducers = nWorkers - nForwarders;
      if (producerIdx < workload.numTokens_) {
        dispatchProduce<Hidden, DataType>(output, outputScales, outputIds, outputWeights, input, routes, weights,
                                          workload, context, transport, tokenBytes, sharedMemory, producerIdx,
                                          nProducers);
      }
    }
    for (int sourceRank = workerIdx; sourceRank < context->numRanks_; sourceRank += nWorkers) {
      __syncthreads();
      dispatchRankMajorRecvSource(outputIds, outputWeights, outputCount, transport, workspace, sourceRank,
                                  workload.numTopk_, workload.maxTokensPerRank_, workload.invalidTokenExpertId_,
                                  recvBuffer, flag, reinterpret_cast<int*>(sharedMemory),
                                  hierarchicalCtx.dispatchPayloadReady_);
    }
  }
  updateDispatchFlag(workspace, flag);
#endif
}

struct HierarchicalDispatchKernelSelector {
  template <int Hidden, DispatchDataType DataType, int ScaleBlockSize>
  static auto get() {
    return hierarchicalDispatchKernel<Hidden, DataType, ScaleBlockSize>;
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
