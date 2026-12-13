// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_COMMON_MRC_CUH_
#define MSCCLPP_EP_COMMON_MRC_CUH_

#include "common/device_helpers.cuh"
#include "config.hpp"
#include "device_context.hpp"
#include "mrc_exchange.hpp"

namespace mscclpp::ep {

#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && defined(MSCCLPP_GPUNETIO_SDK)
struct MrcGatewayAdapter {
  static_assert(MrcMaxWindowDepth <= detail::GpuNetIoImmediateDeviceHandle::compactWindow);
  MrcChannelDeviceHandle* channels;
  int numChannels;
  uint64_t* received;
  uint64_t* completed;
  size_t counterOffset;
  uint64_t pending[MaxQpsPerPeer] = {};

  MSCCLPP_DEVICE_INLINE int width() const { return numChannels; }
  MSCCLPP_DEVICE_INLINE void begin() {
    channels[0].signal();
    channels[0].wait();
    channels[0].flush();
  }
  MSCCLPP_DEVICE_INLINE void post(int q, size_t destination, size_t source, size_t bytes) {
    detail::immediateRequire(pending[q] < MrcMaxWindowDepth && completed[q] < UINT64_MAX - pending[q],
                             "MRC gateway sequence/depth exhausted");
    channels[q].putWithAccumulate(destination, source, bytes, counterOffset + q * sizeof(uint64_t), 1);
    ++pending[q];
  }
  MSCCLPP_DEVICE_INLINE void progress() {
    for (int q = 0; q < numChannels; ++q) channels[q].pollAccumulates();
  }
  MSCCLPP_DEVICE_INLINE void finish(int count) {
    int64_t spins = 0;
    while (true) {
      bool ready = true;
      for (int q = 0; q < count; ++q) {
        const bool acknowledged = channels[q].pollAccumulates();
        const bool visible =
            atomicLoad<uint64_t, scopeSystem>(received + q, memoryOrderAcquire) >= completed[q] + pending[q];
        ready = ready && acknowledged && visible;
      }
      if (ready) break;
      detail::immediateRequire(++spins != 100000000, "MRC gateway receive timeout");
    }
    for (int q = 0; q < count; ++q) {
      channels[q].flushAccumulates();
      completed[q] += pending[q];
      pending[q] = 0;
    }
  }
};

// Only thread zero owns every QP (including consistency QPs). Both peers post
// identical bounded windows over disjoint fixed-capacity slices. Per-QP monotonic
// counters prevent faster QPs/future windows from satisfying a slower QP.
MSCCLPP_DEVICE_INLINE void exchangeMrcGateway(const DeviceContext* context, bool dispatch) {
  const auto& gateway = context->hierarchicalCtx_;
  const TransportView transport(context);
  auto* received = gateway.dispatchControl_->mrcReceived;
  const int numChannels = gateway.portChannelCtx_->numQpsPerPeer;
  MrcGatewayAdapter adapter{gateway.portChannelCtx_->mrcChannels + gateway.gatewayRank_ * numChannels, numChannels,
                            received, gateway.mrcCompleted_, transport.symmetricOffset(received)};
  if (dispatch) {
    exchangeMrcBatches(adapter, transport.symmetricOffset(&gateway.dispatchControl_->recvHeader),
                       transport.symmetricOffset(&gateway.dispatchControl_->sendHeader),
                       sizeof(InterDomainDispatchHeader));
  }
  const size_t tokenBytes =
      dispatch ? InterDomainDispatchPayload::stride(gateway.hidden_, gateway.topk_)
               : mrcCombineWireTokenBytes(gateway.hidden_, gateway.combineInterDomainDtype_ == DataType::BFLOAT16);
  exchangeMrcBatches(adapter,
                     transport.symmetricOffset(dispatch ? gateway.dispatchRecvBuffer_ : gateway.combineRecvBuffer_),
                     transport.symmetricOffset(dispatch ? gateway.dispatchSendBuffer_ : gateway.combineSendBuffer_),
                     static_cast<size_t>(gateway.maxTokensPerRank_) * tokenBytes, gateway.mrcWindowDepth_);
  auto* signals = dispatch ? gateway.dispatchControl_->qpSignals : gateway.combineControl_->qpSignals;
  const int chunks = configCellDiv(gateway.maxTokensPerRank_, gateway.nTokensPerChunk_);
  for (int q = 0; q < numChannels; ++q) {
    atomicStore<uint64_t, scopeSystem>(signals + q, configCellDiv(chunks > q ? chunks - q : 0, numChannels),
                                       memoryOrderRelease);
  }
}

struct MrcDirectGatewayAdapter {
  MrcChannelDeviceHandle* channels;
  int numChannels;

  MSCCLPP_DEVICE_INLINE int width() const { return numChannels; }
  MSCCLPP_DEVICE_INLINE void put(int q, size_t destination, size_t source, size_t bytes) {
    channels[q].put(destination, source, bytes);
  }
  MSCCLPP_DEVICE_INLINE void putWithSignal(int q, size_t destination, size_t source, size_t bytes) {
    channels[q].putWithSignal(destination, source, bytes);
  }
  MSCCLPP_DEVICE_INLINE void signal(int q) { channels[q].signal(); }
  MSCCLPP_DEVICE_INLINE void wait(int q) { channels[q].wait(); }
  MSCCLPP_DEVICE_INLINE void flush(int q) { channels[q].flush(); }
};

// Each active lane q in [0, numChannels) exclusively owns channels[q].
// Piggybacks the dispatch header onto QP 0, stripes payloadBytes evenly across
// all QPs with zero application ACKs and zero redundant entry barriers, and
// supports asymmetric variable-length payloads (sparse batches or compressed frames).
MSCCLPP_DEVICE_INLINE void exchangeMrcGatewayDirectBytes(const DeviceContext* context, bool dispatch,
                                                         size_t payloadBytes, bool piggybackHeader = true) {
  const auto& gateway = context->hierarchicalCtx_;
  const TransportView transport(context);
  const int numChannels = gateway.portChannelCtx_->numQpsPerPeer;
  const int lane = static_cast<int>(threadIdx.x);
  if (lane < numChannels) {
    MrcDirectGatewayAdapter adapter{gateway.portChannelCtx_->mrcChannels + gateway.gatewayRank_ * numChannels,
                                    numChannels};
    const bool sendHeader = dispatch && piggybackHeader;
    const size_t headerDst = sendHeader ? transport.symmetricOffset(&gateway.dispatchControl_->recvHeader) : 0;
    const size_t headerSrc = sendHeader ? transport.symmetricOffset(&gateway.dispatchControl_->sendHeader) : 0;
    const size_t headerBytes = sendHeader ? sizeof(InterDomainDispatchHeader) : 0;
    const size_t dst = transport.symmetricOffset(dispatch ? gateway.dispatchRecvBuffer_ : gateway.combineRecvBuffer_);
    const size_t src = transport.symmetricOffset(dispatch ? gateway.dispatchSendBuffer_ : gateway.combineSendBuffer_);
    // Defer local SQ CQE flush to finishMrcGateway / fused combine finish, keeping the
    // reverse IB RC ACK off both dispatch and combine exchange critical paths.
    exchangeMrcDirectLane(adapter, lane, headerDst, headerSrc, headerBytes, dst, src, payloadBytes,
                          MrcDirectMaxWqeBytes, /*deferFlush=*/true);
    __syncwarp((1u << numChannels) - 1u);
    auto* signals = dispatch ? gateway.dispatchControl_->qpSignals : gateway.combineControl_->qpSignals;
    const int chunks = configCellDiv(gateway.maxTokensPerRank_, gateway.nTokensPerChunk_);
    atomicStore<uint64_t, scopeSystem>(signals + lane, configCellDiv(chunks > lane ? chunks - lane : 0, numChannels),
                                       memoryOrderRelease);
  }
}

template <bool Pdl = false>
MSCCLPP_DEVICE_INLINE void exchangeMrcGatewayDirectDispatchCodec(const DeviceContext* context) {
  const auto& gateway = context->hierarchicalCtx_;
  const TransportView transport(context);
  const int numChannels = gateway.portChannelCtx_->numQpsPerPeer;
  const int lane = static_cast<int>(threadIdx.x);
  MrcDirectGatewayAdapter adapter{gateway.portChannelCtx_->mrcChannels + gateway.gatewayRank_ * numChannels,
                                  numChannels};
  const size_t dst = transport.symmetricOffset(gateway.dispatchRecvBuffer_);
  const size_t src = transport.symmetricOffset(gateway.dispatchSendBuffer_);
  if constexpr (Pdl) {
    if (lane == 0) {
      waitAtLeast<scopeDevice>(&gateway.dispatchScratch_->dispatchSendReady, 1);
      gateway.dispatchScratch_->dispatchSendReady = 0;
    }
    __syncwarp();
  }
  const uint32_t rawBytes = gateway.dispatchScratch_->codecSendBytes;
  const size_t frameBytes = rawBytes <= gateway.dispatchCodecFrameCap_
                                ? static_cast<size_t>(rawBytes)
                                : static_cast<size_t>(gateway.dispatchCodecFrameCap_);
  // Self-describing EPC-D frame in dispatchSendBuffer_ carries header + rankCounts + payload in 1 RTT.
  // Single-QP tiny-frame fast path: frames <= 64 KiB post 1 WQE on QP 0 and skip QPs 1..N-1.
  // D#2 (dispatchForwardBlock) reads dispatchRecvBuffer_ directly and never polls dispatchControl_->qpSignals.
  if constexpr (Pdl) {
    // Trigger D#2 launch before posting RDMA WQE(s) so D#2's hardware launch + intra-domain
    // RecvSource overlap with both WQE posting and the RDMA RTT before pdlGridDependencySynchronize().
    pdlTriggerLaunchCompletion();
    const int sendQps = effectiveMrcDirectQps(frameBytes, numChannels, MrcDirectTinyFrameBytes);
    if (lane < sendQps) {
      const MrcSlice slice = computeMrcSlice(frameBytes, lane, sendQps);
      postMrcDirectSlice(adapter, lane, 0, 0, 0, dst, src, slice, MrcDirectMaxWqeBytes);
    }
    __syncwarp();
    if (lane < numChannels) {
      const unsigned activeMask = (1u << numChannels) - 1u;
      int recvQps = 1;
      if (lane == 0) {
        adapter.wait(0);
        const auto* hdr = reinterpret_cast<const codec::EpcdFusedHeader*>(gateway.dispatchRecvBuffer_);
        const size_t recvBytes = static_cast<size_t>(
            atomicLoad<uint32_t, scopeSystem>(const_cast<uint32_t*>(&hdr->frameBytes), memoryOrderAcquire));
        recvQps = effectiveMrcDirectQps(recvBytes, numChannels, MrcDirectTinyFrameBytes);
      }
      recvQps = __shfl_sync(activeMask, recvQps, 0);
      if (lane > 0 && lane < recvQps) {
        adapter.wait(lane);
      }
    }
    // No trailing pdlGridDependencySynchronize() here: D#0 Phase 1B writes only to local-rank
    // slices (disjoint from D#2's gateway.peerRank() slices), D#2's intra-domain RecvSource
    // synchronizes explicitly via LL8Packet + baseMemoryChannels_, and Combine (non-PDL) waits
    // on stream completion of D#0/D#1/D#2.
  } else if (lane < numChannels) {
    const unsigned activeMask = (1u << numChannels) - 1u;
    exchangeMrcDirectSelfDescribingLane(
        adapter, lane, dst, src, frameBytes,
        [&]() -> size_t {
          const auto* hdr = reinterpret_cast<const codec::EpcdFusedHeader*>(gateway.dispatchRecvBuffer_);
          return static_cast<size_t>(
              atomicLoad<uint32_t, scopeSystem>(const_cast<uint32_t*>(&hdr->frameBytes), memoryOrderAcquire));
        },
        [&](int, int recvQps) -> int { return __shfl_sync(activeMask, recvQps, 0); }, MrcDirectMaxWqeBytes,
        /*deferFlush=*/true);
  }
}

MSCCLPP_DEVICE_INLINE void exchangeMrcGatewayDirectDispatchPdl(const DeviceContext* context) {
  const auto& gateway = context->hierarchicalCtx_;
  const TransportView transport(context);
  const int numChannels = gateway.portChannelCtx_->numQpsPerPeer;
  const int lane = static_cast<int>(threadIdx.x);
  MrcDirectGatewayAdapter adapter{gateway.portChannelCtx_->mrcChannels + gateway.gatewayRank_ * numChannels,
                                  numChannels};
  const size_t headerDst = transport.symmetricOffset(&gateway.dispatchControl_->recvHeader);
  const size_t headerSrc = transport.symmetricOffset(&gateway.dispatchControl_->sendHeader);
  const size_t headerBytes = sizeof(InterDomainDispatchHeader);
  const size_t dst = transport.symmetricOffset(gateway.dispatchRecvBuffer_);
  const size_t src = transport.symmetricOffset(gateway.dispatchSendBuffer_);
  if (lane == 0) {
    waitAtLeast<scopeDevice>(&gateway.dispatchScratch_->dispatchSendReady, 1);
    gateway.dispatchScratch_->dispatchSendReady = 0;
  }
  __syncwarp();
  const size_t tokenBytes = InterDomainDispatchPayload::stride(gateway.hidden_, gateway.topk_);
  const int rawTokens = gateway.dispatchScratch_->nRemoteTokens;
  const int activeTokens =
      rawTokens < 0 ? 0 : (rawTokens > gateway.maxTokensPerRank_ ? gateway.maxTokensPerRank_ : rawTokens);
  const size_t payloadBytes = static_cast<size_t>(activeTokens) * tokenBytes;
  pdlTriggerLaunchCompletion();
  if (lane < numChannels) {
    const MrcSlice slice = computeMrcSlice(payloadBytes, lane, numChannels);
    postMrcDirectSlice(adapter, lane, headerDst, headerSrc, headerBytes, dst, src, slice, MrcDirectMaxWqeBytes);
  }
  __syncwarp();
  if (lane < numChannels) {
    adapter.wait(lane);
    __syncwarp((1u << numChannels) - 1u);
    const int chunks = configCellDiv(gateway.maxTokensPerRank_, gateway.nTokensPerChunk_);
    atomicStore<uint64_t, scopeSystem>(gateway.dispatchControl_->qpSignals + lane,
                                       configCellDiv(chunks > lane ? chunks - lane : 0, numChannels),
                                       memoryOrderRelease);
  }
}

MSCCLPP_DEVICE_INLINE void exchangeMrcGatewayDirect(const DeviceContext* context, bool dispatch) {
  const auto& gateway = context->hierarchicalCtx_;
  if (dispatch && gateway.mrcDispatchCodec_) {
    exchangeMrcGatewayDirectDispatchCodec(context);
    return;
  }
  const size_t tokenBytes =
      dispatch ? InterDomainDispatchPayload::stride(gateway.hidden_, gateway.topk_)
               : mrcCombineWireTokenBytes(gateway.hidden_, gateway.combineInterDomainDtype_ == DataType::BFLOAT16);
  const int rawTokens = dispatch ? gateway.dispatchScratch_->nRemoteTokens : *gateway.nIncomingTokens_;
  const int activeTokens =
      rawTokens < 0 ? 0 : (rawTokens > gateway.maxTokensPerRank_ ? gateway.maxTokensPerRank_ : rawTokens);
  if (dispatch) {
    exchangeMrcGatewayDirectBytes(context, true, static_cast<size_t>(activeTokens) * tokenBytes);
    return;
  }
  // Combine direct exchange: partition by tokens (computeMrcTokenSlice) and publish each
  // qpSignals[q] with release semantics immediately upon adapter.wait(q) with NO __syncthreads(),
  // allowing worker CTAs to finalize each QP's tokens as soon as that QP arrives.
  // Tiny payloads (<= 64 KiB) use QP 0 only on the corresponding send/recv direction.
  const TransportView transport(context);
  const int numChannels = gateway.portChannelCtx_->numQpsPerPeer;
  const int lane = static_cast<int>(threadIdx.x);
  if (lane < numChannels) {
    const int rawRecvTokens = gateway.dispatchScratch_->nExpectedCombineRecvTokens;
    const int activeRecvTokens =
        rawRecvTokens < 0 ? 0 : (rawRecvTokens > gateway.maxTokensPerRank_ ? gateway.maxTokensPerRank_ : rawRecvTokens);
    const int sendQps = effectiveMrcDirectQps(static_cast<size_t>(activeTokens) * tokenBytes, numChannels);
    const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(activeRecvTokens) * tokenBytes, numChannels);
    MrcDirectGatewayAdapter adapter{gateway.portChannelCtx_->mrcChannels + gateway.gatewayRank_ * numChannels,
                                    numChannels};
    const MrcTokenSlice tokenSlice = computeMrcTokenSlice(activeTokens, lane, sendQps);
    const MrcSlice slice{static_cast<size_t>(tokenSlice.offset) * tokenBytes,
                         static_cast<size_t>(tokenSlice.count) * tokenBytes};
    const size_t dst = transport.symmetricOffset(gateway.combineRecvBuffer_);
    const size_t src = transport.symmetricOffset(gateway.combineSendBuffer_);
    exchangeMrcDirectStreamLaneAsym(
        adapter, lane, sendQps, recvQps, dst, src, slice, [] {},
        [&](int q) {
          atomicStore<uint64_t, scopeSystem>(gateway.combineControl_->qpSignals + q, 1, memoryOrderRelease);
        },
        MrcDirectMaxWqeBytes, /*deferFlush=*/true);
  }
}

// Co-resident 1-kernel streaming Dispatch direct exchange (CTA 0 of hierarchicalDispatchKernelStream):
// waits for worker CTAs to finish Phase-1A remote packing/encoding (dispatchSendReady >= 1), fires
// the 1-RTT RDMA exchange immediately (overlapping with worker Phase 1B/2 intra-domain NVLink TMA),
// and release-publishes dispatchRemoteReady = 1 for Phase-3 decode/forward.
MSCCLPP_DEVICE_INLINE void exchangeMrcDispatchDirectStream(const DeviceContext* context) {
  const auto& gateway = context->hierarchicalCtx_;
  if (threadIdx.x == 0) {
    waitAtLeast<mscclpp::scopeDevice>(&gateway.dispatchScratch_->dispatchSendReady, 1);
  }
  __syncwarp();
  exchangeMrcGatewayDirect(context, /*dispatch=*/true);
  __syncwarp();
  if (threadIdx.x == 0) {
    mscclpp::atomicStore<int, mscclpp::scopeDevice>(&gateway.dispatchScratch_->dispatchRemoteReady, 1,
                                                    mscclpp::memoryOrderRelease);
  }
}

static __device__ __noinline__ void exchangeMrcGatewayDirectNoInline(const DeviceContext* context, bool dispatch) {
  exchangeMrcGatewayDirect(context, dispatch);
}

static __device__ __noinline__ void exchangeMrcDispatchDirectStreamNoInline(const DeviceContext* context) {
  exchangeMrcDispatchDirectStream(context);
}

MSCCLPP_DEVICE_INLINE void finishMrcGateway(const DeviceContext* context) {
  const TransportView transport(context);
  const int tid = static_cast<int>(threadIdx.x);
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
  } else if (tid < 2 * WARP_SIZE && context->hierarchicalCtx_.mrcDirectExchange_) {
    // Overlap deferred dispatch+combine SQ CQE drain on warp 1 concurrently with warp 0's IPC barrier.
    const auto& gateway = context->hierarchicalCtx_;
    const int numChannels = gateway.portChannelCtx_->numQpsPerPeer;
    for (int q = tid - WARP_SIZE; q < numChannels; q += WARP_SIZE) {
      gateway.portChannelCtx_->mrcChannels[gateway.gatewayRank_ * numChannels + q].flush();
    }
  }
  if (context->hierarchicalCtx_.mrcDirectExchange_) return;
  __syncthreads();
  if (threadIdx.x == 0) {
    auto channel = transport.portChannelCtx_
                       ->mrcChannels[context->hierarchicalCtx_.gatewayRank_ * transport.portChannelCtx_->numQpsPerPeer];
    channel.signal();
    channel.wait();
    channel.flush();
  }
}
#endif

}  // namespace mscclpp::ep

#endif  // MSCCLPP_EP_COMMON_MRC_CUH_
