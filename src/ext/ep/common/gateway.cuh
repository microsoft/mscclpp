// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_COMMON_GATEWAY_CUH_
#define MSCCLPP_EP_COMMON_GATEWAY_CUH_

#include <mscclpp/bulk_device.hpp>
#include <mscclpp/gpu_data_types.hpp>
#include <mscclpp/packet_device.hpp>

#include "common/device_helpers.cuh"
#include "config.hpp"
#include "device_context.hpp"

namespace mscclpp {
namespace ep {

// Per-warp shared-memory staging workspace (128B-aligned payload + mbarrier) for Gateway::forward.
template <size_t PrimaryBytes, size_t AuxBytes = 0>
struct alignas(BufferAlignmentBytes) WarpForwardWorkspace {
  static constexpr size_t LoadBytes = configAlign<size_t>(PrimaryBytes + AuxBytes, 16);
  uint8_t staged[LoadBytes];
  mscclpp::BulkBarrier barrier;
};

#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && MSCCLPP_BULK_AVAILABLE

// Cross-domain two-hop gateway channel over device-initiated RDMA PortChannels and intra-domain peers. One Gateway
// serves one connection (remote domain): it RDMA-writes compact tokens to the connection's rail peer and forwards or
// polls tokens that the rail peer wrote into this rank's per-connection landing buffers.
class Gateway {
 public:
  enum class Scope : uint8_t {
    Thread,
    Warp,
    ThreadGroup,
  };

  struct ForwardRoute {
    int dstRank = -1;
    size_t dstSlotIndex = 0;
  };

  // Endpoint buffers of one connection. Local buffers are this rank's per-connection buffers for the connection. Remote
  // targets are this rank's own symmetric buffers at the rail peer's connection index for this rank, which the
  // symmetric offset maps to the rail peer's buffers for this rank.
  struct Connection {
    int peerRank = -1;
    // First per-block BlueFlame WQE slot of this connection; posting channel chanId uses wqeSlotBase + chanId.
    int wqeSlotBase = 0;
    void* sendBuffer = nullptr;
    void* recvBuffer = nullptr;
    uint64_t* qpSignals = nullptr;
    uint64_t* completionSignal = nullptr;
    void* remoteRecvBuffer = nullptr;
    uint64_t* remoteQpSignals = nullptr;
    uint64_t* remoteCompletionSignal = nullptr;
  };

  MSCCLPP_DEVICE_INLINE Gateway(const TransportView& transport, const Connection& connection, int nTokensPerChunk,
                                size_t tokenBytes, int* chunkReadySignals, int* chunkLoadReadySignals = nullptr,
                                int* forwardComplete = nullptr)
      : transport_(transport),
        connection_(connection),
        nTokensPerChunk_(nTokensPerChunk),
        tokenBytes_(tokenBytes),
        chunkReadySignals_(chunkReadySignals),
        chunkLoadReadySignals_(chunkLoadReadySignals),
        forwardComplete_(forwardComplete) {}

  MSCCLPP_DEVICE_INLINE int peerRank() const { return connection_.peerRank; }
  MSCCLPP_DEVICE_INLINE size_t tokenBytes() const { return tokenBytes_; }

  // ---------------------------------------------------------------------------
  // Single-thread operations (Scope::Thread)
  // ---------------------------------------------------------------------------

  // Post an unmediated RDMA write for self-validating packets (LL8Packet / LL16Packet) without qpSignals.
  template <Scope Mode = Scope::Thread, typename Packet>
  MSCCLPP_DEVICE_INLINE void postPackets(int chanId, Packet* dst, const Packet* src, size_t nPackets = 1) {
    static_assert(Mode == Scope::Thread);
    static_assert(std::is_same_v<Packet, mscclpp::LL8Packet> || std::is_same_v<Packet, mscclpp::LL16Packet>);
    auto& channel = getChannel(chanId);
    constexpr auto kExclusive = PortChannelDeviceHandle::Concurrency::Exclusive;
    channel.put<kExclusive, MaxQpsPerPeer>(transport_.symmetricOffset(dst), transport_.symmetricOffset(src),
                                           nPackets * sizeof(Packet), wqeSlot(chanId));
  }

  // Post this channel's ready chunks from [0, nTokens) in order: chanId, chanId + nQps, ... (the order poll expects).
  // When flushChannel is true, drain prior-round SQ completions before waiting for the first chunk.
  template <Scope Mode = Scope::Thread>
  MSCCLPP_DEVICE_INLINE void postChunks(int chanId, int nTokens, bool flushChannel = false) {
    static_assert(Mode == Scope::Thread);
    const int nQps = transport_.portChannelCtx_->numQpsPerPeer;
    EP_DEVICE_ASSERT(chanId >= 0 && chanId < nQps && nTokensPerChunk_ > 0 && nTokens >= 0);
    const int firstTokenIdx = chanId * nTokensPerChunk_;
    const int tokenStride = nQps * nTokensPerChunk_;
    auto& channel = getChannel(chanId);
    constexpr auto kExclusive = PortChannelDeviceHandle::Concurrency::Exclusive;
    const uint64_t dstOffset = transport_.symmetricOffset(connection_.remoteRecvBuffer);
    const uint64_t srcOffset = transport_.symmetricOffset(connection_.sendBuffer);
    const uint64_t flagOffset = transport_.symmetricOffset(connection_.remoteQpSignals + chanId);
    if (flushChannel && firstTokenIdx < nTokens) {
      channel.flush<kExclusive>(-1);
    }
    for (int chunkIdx = chanId, tokenBegin = firstTokenIdx; tokenBegin < nTokens;
         chunkIdx += nQps, tokenBegin += tokenStride) {
      const int nChunkTokens = min(nTokensPerChunk_, nTokens - tokenBegin);
      const uint64_t byteOffset = static_cast<uint64_t>(tokenBegin) * tokenBytes_;
      putWithAccumulateAfter<MaxQpsPerPeer>(
          channel, dstOffset + byteOffset, srcOffset + byteOffset, static_cast<uint64_t>(nChunkTokens) * tokenBytes_,
          flagOffset, 1, wqeSlot(chanId),
          [&] { waitAtLeast<mscclpp::scopeDevice>(chunkReadySignals_ + chunkIdx, nChunkTokens); });
    }
  }

  // Wait for forwarders on this GPU to finish intra-domain forwarding and resetting every connection's qpSignals.
  template <Scope Mode = Scope::Thread>
  MSCCLPP_DEVICE_INLINE void waitForward() const {
    static_assert(Mode == Scope::Thread);
    EP_DEVICE_ASSERT(forwardComplete_ != nullptr);
    waitAtLeast<mscclpp::scopeDevice>(forwardComplete_, 1);
  }

  // Notify the rail peer that local forwarding is complete so the next round can reuse this connection's landing
  // buffer.
  template <Scope Mode = Scope::Thread>
  MSCCLPP_DEVICE_INLINE void signalForwardComplete(int chanId) {
    static_assert(Mode == Scope::Thread);
    EP_DEVICE_ASSERT(connection_.remoteCompletionSignal != nullptr);
    auto& channel = getChannel(chanId);
    const uint64_t signalOffset = transport_.symmetricOffset(connection_.remoteCompletionSignal);
    constexpr auto kExclusive = PortChannelDeviceHandle::Concurrency::Exclusive;
    channel.accumulate<kExclusive, MaxQpsPerPeer>(signalOffset, 1, wqeSlot(chanId));
  }

  // Wait for and consume the rail peer's forward-completion signal before starting the next round.
  template <Scope Mode = Scope::Thread>
  MSCCLPP_DEVICE_INLINE void waitForwardComplete() const {
    static_assert(Mode == Scope::Thread);
    EP_DEVICE_ASSERT(connection_.completionSignal != nullptr);
    waitAtLeast<mscclpp::scopeSystem>(connection_.completionSignal, 1);
    *connection_.completionSignal = 0;
  }

  // 1-dst RDMA receiver poll/wait.
  template <Scope Mode = Scope::Thread>
  MSCCLPP_DEVICE_INLINE bool poll(int tokenIdx) const {
    static_assert(Mode == Scope::Thread);
    const int nQps = transport_.portChannelCtx_->numQpsPerPeer;
    const int chunkIdx = tokenIdx / nTokensPerChunk_;
    const int chanId = chunkIdx % nQps;
    return pollAtLeast<mscclpp::scopeSystem>(connection_.qpSignals + chanId, chunkIdx / nQps + 1);
  }

  template <Scope Mode = Scope::Thread>
  MSCCLPP_DEVICE_INLINE void wait(int tokenIdx) const {
    static_assert(Mode == Scope::Thread);
    while (!poll(tokenIdx)) {
    }
  }

  // Intra-domain poll/wait (paired with signalIntraDomain).
  template <Scope Mode = Scope::Thread>
  MSCCLPP_DEVICE_INLINE static bool pollIntraDomain(const uint32_t* peerReadyFlags, int sourceRank, uint32_t flag) {
    static_assert(Mode == Scope::Thread);
    return pollEqual<mscclpp::scopeSystem>(peerReadyFlags + sourceRank, flag);
  }

  template <Scope Mode = Scope::Thread>
  MSCCLPP_DEVICE_INLINE static void waitIntraDomain(const uint32_t* peerReadyFlags, int sourceRank, uint32_t flag) {
    static_assert(Mode == Scope::Thread);
    waitEqual<mscclpp::scopeSystem>(peerReadyFlags + sourceRank, flag);
  }

  // ---------------------------------------------------------------------------
  // Warp-cooperative operations (Scope::Warp, 32 convergent lanes)
  // ---------------------------------------------------------------------------

  // Multi-dst intra-domain forward of every connection's incoming tokens: all 32 lanes pass the same (tokenIdx,
  // tokenStride) and per-warp workspace. Connections' tokens are interleaved into one virtual sequence
  // v = idx * nConnections + slot, where slot serves connection (firstConnection + slot) % nConnections, so warps drain
  // every connection at once. makeGatewayFn(connection) returns the connection's Gateway and nTokens[connection] its
  // token count. Per token, lane 0 waits for the incoming RDMA chunk and TMA-loads the token, lanes resolve
  // destinations during bulkLoad via resolveRoute(connection, gateway, idx, landing), unique intra-domain leaders
  // TMA-store payload (and optional AuxBytes), and overlapFn(connection, gateway, idx, route, leaderMask) runs while
  // bulkStore is in flight.
  template <Scope Mode, size_t PrimaryBytes, size_t AuxBytes = 0, typename MakeGatewayFn, typename ResolveRouteFn,
            typename OverlapFn>
  MSCCLPP_DEVICE_INLINE static void forward(int tokenIdx, int tokenStride, int nConnections, int firstConnection,
                                            const int* nTokens, WarpForwardWorkspace<PrimaryBytes, AuxBytes>& workspace,
                                            void* dstBuffer, void* dstAuxBuffer, MakeGatewayFn&& makeGatewayFn,
                                            ResolveRouteFn&& resolveRoute, OverlapFn&& overlapFn) {
    static_assert(Mode == Scope::Warp);
    static_assert(PrimaryBytes > 0 && PrimaryBytes % 16 == 0);
    EP_DEVICE_ASSERT(__activemask() == 0xffffffffu);
    EP_DEVICE_ASSERT(tokenIdx >= 0 && tokenStride > 0 && nConnections > 0);
    EP_DEVICE_ASSERT(firstConnection >= 0 && firstConnection < nConnections);
    EP_DEVICE_ASSERT(__shfl_sync(0xffffffffu, tokenIdx, 0) == tokenIdx &&
                     __shfl_sync(0xffffffffu, tokenStride, 0) == tokenStride);
    constexpr size_t LoadBytes = WarpForwardWorkspace<PrimaryBytes, AuxBytes>::LoadBytes;
    const int laneIdx = getLaneId();
    int maxTokens = 0;
    for (int connection = 0; connection < nConnections; ++connection) maxTokens = max(maxTokens, nTokens[connection]);
    const int nVirtualTokens = maxTokens * nConnections;
    if (laneIdx == 0) workspace.barrier.init();
    uint32_t phase = 0;
    for (int virtualIdx = tokenIdx; virtualIdx < nVirtualTokens; virtualIdx += tokenStride) {
      const int idx = virtualIdx / nConnections;
      const int connection = (firstConnection + virtualIdx - idx * nConnections) % nConnections;
      // Connections with fewer tokens leave holes in the virtual sequence; the skip is uniform across the warp.
      if (idx >= nTokens[connection]) continue;
      const Gateway gateway = makeGatewayFn(connection);
      if (laneIdx == 0) gateway.wait(idx);
      __syncwarp();

      auto* landing =
          static_cast<uint8_t*>(gateway.connection_.recvBuffer) + static_cast<size_t>(idx) * gateway.tokenBytes_;
      if (laneIdx == 0) {
        workspace.barrier.arriveAndExpect(LoadBytes);
        mscclpp::bulkLoad(workspace.staged, landing, LoadBytes, workspace.barrier);
      }
      const ForwardRoute route = resolveRoute(connection, gateway, idx, landing);
      const auto& transport = gateway.transport_;
      const bool isLeader = isFirstLaneForRank(route.dstRank, laneIdx);
      const bool isLocalLeader = route.dstRank >= 0 && transport.isIntraDomainPeer(route.dstRank) && isLeader;
      if (laneIdx == 0) workspace.barrier.wait(phase);
      __syncwarp();
      mscclpp::bulkFence();

      if (isLocalLeader) {
        auto* dstPrimary = static_cast<uint8_t*>(transport.mappedBuffer(dstBuffer, route.dstRank));
        mscclpp::bulkStore(dstPrimary + route.dstSlotIndex * PrimaryBytes, workspace.staged, PrimaryBytes);
        if constexpr (AuxBytes > 0) {
          auto* dstAux = static_cast<uint8_t*>(transport.mappedBuffer(dstAuxBuffer, route.dstRank)) +
                         route.dstSlotIndex * AuxBytes;
          const auto* stagedAux = workspace.staged + PrimaryBytes;
          if constexpr (AuxBytes % 16 == 0) {
            mscclpp::bulkStore(dstAux, stagedAux, AuxBytes);
          } else {
            static_assert(AuxBytes % sizeof(uint64_t) == 0);
            for (size_t i = 0; i < AuxBytes / sizeof(uint64_t); ++i) {
              reinterpret_cast<uint64_t*>(dstAux)[i] = reinterpret_cast<const uint64_t*>(stagedAux)[i];
            }
          }
        }
        mscclpp::bulkStoreCommit();
      }
      const unsigned int leaderMask = __ballot_sync(0xffffffff, isLocalLeader);
      overlapFn(connection, gateway, idx, route, leaderMask);
      if (isLocalLeader) mscclpp::bulkStoreWait();
      __syncwarp();
    }
    if (laneIdx == 0) workspace.barrier.invalidate();
  }

  // Intra-domain completion signal shared by every connection: the last forwarder resets every connection's incoming QP
  // counters, marks local forwarding complete, and notifies intra-domain receivers that each rail peer's tokens have
  // landed.
  template <Scope Mode>
  MSCCLPP_DEVICE_INLINE static void signalIntraDomain(const TransportView& transport,
                                                      const HierarchicalDeviceContext& ctx, int nForwarders,
                                                      uint32_t flag) {
    static_assert(Mode == Scope::Warp);
    EP_DEVICE_ASSERT(__activemask() == 0xffffffffu);
    EP_DEVICE_ASSERT(nForwarders > 0 && ctx.dispatchScratch_ != nullptr && ctx.dispatchControl_ != nullptr &&
                     ctx.dispatchPayloadReady_ != nullptr);
    const int laneIdx = getLaneId();
    const int nConnections = ctx.numConnections();
    const int nRanksPerDomain = ctx.numRanksPerDomain_;
    const int nQps = transport.portChannelCtx_->numQpsPerPeer;
    auto* scratch = ctx.dispatchScratch_;
    bool isLast = false;
    if (laneIdx == 0) {
      const int nCompleted = mscclpp::atomicFetchAdd<int, mscclpp::scopeDevice>(&scratch->nCompletedForwarders, 1,
                                                                                mscclpp::memoryOrderAcqRel);
      isLast = nCompleted == nForwarders - 1;
      if (isLast) {
        for (int connection = 0; connection < nConnections; ++connection) {
          for (int chanId = 0; chanId < nQps; ++chanId) ctx.dispatchControl_[connection].qpSignals[chanId] = 0;
        }
        mscclpp::atomicStore<int, mscclpp::scopeDevice>(&scratch->forwardComplete, 1, mscclpp::memoryOrderRelease);
      }
    }
    if (__shfl_sync(0xffffffffu, isLast, 0)) {
      // Transfer lane 0's AcqRel ordering on nCompletedForwarders to all warp lanes before publishing readiness.
      __syncwarp();
      const int domainBase = ctx.domainIdx_ * nRanksPerDomain;
      for (int idx = laneIdx; idx < nConnections * nRanksPerDomain; idx += WARP_SIZE) {
        const int connection = idx / nRanksPerDomain;
        auto* target = static_cast<uint32_t*>(
            transport.mappedBuffer(ctx.dispatchPayloadReady_, domainBase + idx % nRanksPerDomain));
        mscclpp::atomicStore<uint32_t, mscclpp::scopeSystem>(target + ctx.connectionPeerRank(connection), flag,
                                                             mscclpp::memoryOrderRelease);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Thread-group-cooperative operations (Scope::ThreadGroup, tid in [0, nThreads))
  // ---------------------------------------------------------------------------

  // Reset per-round chunk counters and, when requested, the incoming QP counters.
  template <Scope Mode>
  MSCCLPP_DEVICE_INLINE void reset(int maxTokens, int tid, int nThreads, bool resetRecv = true) const {
    static_assert(Mode == Scope::ThreadGroup);
    EP_DEVICE_ASSERT(nThreads > 0 && tid >= 0 && tid < nThreads);
    if (resetRecv) resetRecvSignals(tid, nThreads);
    resetSendSignals(maxTokens, tid, nThreads);
  }

  // Copy payload into this connection's send-buffer slot and enqueue it for RDMA chunk transmission.
  template <Scope Mode, size_t PayloadBytes, typename SyncFn>
  MSCCLPP_DEVICE_INLINE void enqueue(int tokenIdx, const void* staged, int tid, int nThreads,
                                     SyncFn&& threadBarrierFn) const {
    static_assert(Mode == Scope::ThreadGroup);
    static_assert(PayloadBytes % sizeof(mscclpp::u32x4) == 0);
    if (tokenIdx < 0) return;
    EP_DEVICE_ASSERT(nThreads > 0 && tid >= 0 && tid < nThreads);
    EP_DEVICE_ASSERT(PayloadBytes <= tokenBytes_);
    auto* sendToken = static_cast<uint8_t*>(connection_.sendBuffer) + static_cast<size_t>(tokenIdx) * tokenBytes_;
    for (int vectorIdx = tid; vectorIdx < static_cast<int>(PayloadBytes / sizeof(mscclpp::u32x4));
         vectorIdx += nThreads) {
      reinterpret_cast<mscclpp::u32x4*>(sendToken)[vectorIdx] =
          reinterpret_cast<const mscclpp::u32x4*>(staged)[vectorIdx];
    }
    threadBarrierFn();
    if (tid == 0) ready(tokenIdx);
  }

  // Cooperative reduction into every connection's send buffer: all nThreads threads pass the same (tokenIdx,
  // tokenStride). Connections' tokens are interleaved into one virtual sequence v = idx * nConnections + slot, where
  // slot serves connection (firstConnection + slot) % nConnections, so groups reduce every connection at once instead
  // of draining connections one by one. makeGatewayFn(connection) returns the connection's Gateway and
  // nTokens[connection] its token count; intra-domain TMA loads are wave-paced per connection, threads synchronize via
  // threadBarrierFn, and ready chunks are published per connection.
  template <Scope Mode, typename MakeGatewayFn, typename SyncFn, typename ReduceTokenFn>
  MSCCLPP_DEVICE_INLINE static void reduce(int tokenIdx, int tokenStride, int nConnections, int firstConnection,
                                           const int* nTokens, int tid, int nThreads, MakeGatewayFn&& makeGatewayFn,
                                           SyncFn&& threadBarrierFn, ReduceTokenFn&& reduceTokenFn) {
    static_assert(Mode == Scope::ThreadGroup);
    EP_DEVICE_ASSERT(tokenIdx >= 0 && tokenStride > 0 && nConnections > 0);
    EP_DEVICE_ASSERT(firstConnection >= 0 && firstConnection < nConnections);
    EP_DEVICE_ASSERT(nThreads > 0 && nThreads % WARP_SIZE == 0 && static_cast<int>(blockDim.x) >= nThreads);
    EP_DEVICE_ASSERT(tid >= 0 && tid < nThreads);
    EP_DEVICE_ASSERT(__activemask() == 0xffffffffu);
    EP_DEVICE_ASSERT(__shfl_sync(0xffffffffu, tokenIdx, 0) == tokenIdx &&
                     __shfl_sync(0xffffffffu, tokenStride, 0) == tokenStride);
    int maxTokens = 0;
    for (int connection = 0; connection < nConnections; ++connection) maxTokens = max(maxTokens, nTokens[connection]);
    const int nVirtualTokens = maxTokens * nConnections;
    const int nGroupsPerBlock = static_cast<int>(blockDim.x) / nThreads;
    const int nWorkerBlocks = max(1, tokenStride / nGroupsPerBlock);
    for (int virtualIdx = tokenIdx; virtualIdx < nVirtualTokens; virtualIdx += tokenStride) {
      const int idx = virtualIdx / nConnections;
      const int connection = (firstConnection + virtualIdx - idx * nConnections) % nConnections;
      // Connections with fewer tokens leave holes in the virtual sequence; the skip is uniform across the group.
      if (idx >= nTokens[connection]) continue;
      const Gateway gateway = makeGatewayFn(connection);
      EP_DEVICE_ASSERT(gateway.chunkLoadReadySignals_ != nullptr);
      const int nTokensPerChunk = gateway.nTokensPerChunk_;
      const int chunkIdx = idx / nTokensPerChunk;
      if (chunkIdx > 0) {
        if (tid == 0) {
          // Launch every connection's chunk 0 uncontested to kick off RDMA immediately, then pace connections so that
          // together they keep about one 1-CTA-per-SM grid wave of loads in flight.
          const int loadWindowChunks = max(1, nWorkerBlocks / (nConnections * nTokensPerChunk));
          const int prevLoadChunk = max(0, chunkIdx - loadWindowChunks);
          waitAtLeast<mscclpp::scopeDevice>(gateway.chunkLoadReadySignals_ + prevLoadChunk, nTokensPerChunk);
        }
        threadBarrierFn();
      }
      auto markLoadReady = [&] { gateway.ready(gateway.chunkLoadReadySignals_, idx); };
      reduceTokenFn(
          connection, gateway,
          static_cast<uint8_t*>(gateway.connection_.sendBuffer) + static_cast<size_t>(idx) * gateway.tokenBytes_, idx,
          markLoadReady);
      // Join all writers in the group before tid 0 publishes chunk readiness.
      threadBarrierFn();
      if (tid == 0) gateway.ready(idx);
    }
    // Wait for priority gateway TMA loads before local reductions compete intra-domain, skipping any partial tail wave
    // of the virtual sequence. A connection's priority tokens are those whose virtual index falls in the full waves.
    if (tid == 0) {
      const bool singleWave = nVirtualTokens <= tokenStride;
      const int nPriorityVirtualTokens = singleWave ? nVirtualTokens : (nVirtualTokens / tokenStride) * tokenStride;
      for (int slot = 0; slot < nConnections && slot < nPriorityVirtualTokens; ++slot) {
        const int connection = (firstConnection + slot) % nConnections;
        const int nConnectionTokens = nTokens[connection];
        const int nPriorityTokens = min(nConnectionTokens, configCellDiv(nPriorityVirtualTokens - slot, nConnections));
        const Gateway gateway = makeGatewayFn(connection);
        const int nTokensPerChunk = gateway.nTokensPerChunk_;
        for (int tokenBegin = 0; tokenBegin < nPriorityTokens; tokenBegin += nTokensPerChunk) {
          if (!singleWave && tokenBegin + nTokensPerChunk > nPriorityTokens) break;
          const int nChunkTokens = min(nTokensPerChunk, nConnectionTokens - tokenBegin);
          waitAtLeast<mscclpp::scopeDevice>(gateway.chunkLoadReadySignals_ + tokenBegin / nTokensPerChunk,
                                            nChunkTokens);
        }
      }
    }
    threadBarrierFn();
  }

 private:
  MSCCLPP_DEVICE_INLINE int wqeSlot(int chanId) const { return connection_.wqeSlotBase + chanId; }

  MSCCLPP_DEVICE_INLINE PortChannelDeviceHandle& getChannel(int chanId) {
    if (cachedChanId_ != chanId) {
      cachedChannel_ = transport_.portChannelCtx_->channel(connection_.peerRank, chanId);
      cachedChanId_ = chanId;
    }
    return cachedChannel_;
  }

  MSCCLPP_DEVICE_INLINE void resetRecvSignals(int tid, int nThreads) const {
    const int nQps = transport_.portChannelCtx_->numQpsPerPeer;
    for (int chanId = tid; chanId < nQps; chanId += nThreads) {
      connection_.qpSignals[chanId] = 0;
    }
  }

  MSCCLPP_DEVICE_INLINE void resetSendSignals(int maxTokens, int tid, int nThreads) const {
    const int nChunks = configCellDiv(maxTokens, nTokensPerChunk_);
    for (int chunkIdx = tid; chunkIdx < nChunks; chunkIdx += nThreads) {
      chunkReadySignals_[chunkIdx] = 0;
      if (chunkLoadReadySignals_ != nullptr) chunkLoadReadySignals_[chunkIdx] = 0;
    }
  }

  MSCCLPP_DEVICE_INLINE void ready(int* chunkSignals, int tokenIdx) const {
    atomicAddReleaseDevice(chunkSignals + tokenIdx / nTokensPerChunk_, 1);
  }

  MSCCLPP_DEVICE_INLINE void ready(int tokenIdx) const { ready(chunkReadySignals_, tokenIdx); }

  const TransportView& transport_;
  Connection connection_;
  int nTokensPerChunk_;
  size_t tokenBytes_;
  int* chunkReadySignals_;
  int* chunkLoadReadySignals_;
  int* forwardComplete_;
  PortChannelDeviceHandle cachedChannel_{};
  int cachedChanId_ = -1;
};

// Dispatch gateway of @p connection: sends compact tokens from this rank's send slab to the connection's rail peer and
// forwards the tokens that the rail peer sends to this rank within this domain.
MSCCLPP_DEVICE_INLINE Gateway makeDispatchGateway(const TransportView& transport, const HierarchicalDeviceContext& ctx,
                                                  int connection, size_t tokenBytes) {
  EP_DEVICE_ASSERT(connection >= 0 && connection < ctx.numConnections());
  const int reverseConnection = ctx.reverseConnection(connection);
  const Gateway::Connection endpoint{
      .peerRank = ctx.connectionPeerRank(connection),
      .wqeSlotBase = connection * transport.portChannelCtx_->numQpsPerPeer,
      .sendBuffer = ctx.dispatchSendSlab(connection),
      .recvBuffer = ctx.dispatchRecvSlab(connection),
      .qpSignals = ctx.dispatchControl_[connection].qpSignals,
      .completionSignal = &ctx.dispatchControl_[connection].completionSignal,
      .remoteRecvBuffer = ctx.dispatchRecvSlab(reverseConnection),
      .remoteQpSignals = ctx.dispatchControl_[reverseConnection].qpSignals,
      .remoteCompletionSignal = &ctx.dispatchControl_[reverseConnection].completionSignal,
  };
  return Gateway(transport, endpoint, ctx.nTokensPerChunk_, tokenBytes,
                 ctx.dispatchScratch_->chunkReadySignals + static_cast<size_t>(connection) * ctx.numChunks(), nullptr,
                 &ctx.dispatchScratch_->forwardComplete);
}

// Combine gateway of @p connection: sends this domain's partial sums for tokens received from the connection's rail
// peer back to it and polls the partial sums that the rail peer returns for this rank's tokens.
MSCCLPP_DEVICE_INLINE Gateway makeCombineGateway(const TransportView& transport, const HierarchicalDeviceContext& ctx,
                                                 int connection, size_t tokenBytes) {
  EP_DEVICE_ASSERT(connection >= 0 && connection < ctx.numConnections());
  const int reverseConnection = ctx.reverseConnection(connection);
  const size_t chunkOffset = static_cast<size_t>(connection) * ctx.numChunks();
  const Gateway::Connection endpoint{
      .peerRank = ctx.connectionPeerRank(connection),
      .wqeSlotBase = connection * transport.portChannelCtx_->numQpsPerPeer,
      .sendBuffer = ctx.combineSendSlab(connection),
      .recvBuffer = ctx.combineRecvSlab(connection),
      .qpSignals = ctx.combineControl_[connection].qpSignals,
      .remoteRecvBuffer = ctx.combineRecvSlab(reverseConnection),
      .remoteQpSignals = ctx.combineControl_[reverseConnection].qpSignals,
  };
  return Gateway(transport, endpoint, ctx.nTokensPerChunk_, tokenBytes, ctx.combineChunkReady_ + chunkOffset,
                 ctx.combineChunkLoadReady_ + chunkOffset);
}

#endif  // defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && MSCCLPP_BULK_AVAILABLE

}  // namespace ep
}  // namespace mscclpp

#endif  // MSCCLPP_EP_COMMON_GATEWAY_CUH_
