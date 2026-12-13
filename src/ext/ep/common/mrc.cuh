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
  bool deferBf = false;
  bool bfPending = false;

  MSCCLPP_DEVICE_INLINE int width() const { return numChannels; }
  MSCCLPP_DEVICE_INLINE void waitBlueFlame() {
    if (bfPending) {
      MrcChannelDeviceHandle::waitBlueFlameSource(true);
      bfPending = false;
    }
  }
  MSCCLPP_DEVICE_INLINE void put(int q, size_t destination, size_t source, size_t bytes) {
    waitBlueFlame();
    channels[q].put(destination, source, bytes);
  }
  MSCCLPP_DEVICE_INLINE void putWithSignal(int q, size_t destination, size_t source, size_t bytes) {
    waitBlueFlame();
    if (deferBf) {
      bfPending = channels[q].putWithSignalDeferredBf(destination, source, bytes);
    } else {
      channels[q].putWithSignal(destination, source, bytes);
    }
  }
  MSCCLPP_DEVICE_INLINE void signal(int q) {
    waitBlueFlame();
    channels[q].signal();
  }
  MSCCLPP_DEVICE_INLINE bool putWithSignalDeferredBf(int q, size_t destination, size_t source, size_t bytes) {
    waitBlueFlame();
    return channels[q].putWithSignalDeferredBf(destination, source, bytes);
  }
  MSCCLPP_DEVICE_INLINE static void waitBlueFlameSource(bool pending) {
    MrcChannelDeviceHandle::waitBlueFlameSource(pending);
  }
  MSCCLPP_DEVICE_INLINE void wait(int q) { channels[q].wait(); }
  MSCCLPP_DEVICE_INLINE void flush(int q) {
    waitBlueFlame();
    channels[q].flush();
  }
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
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int nWarps = static_cast<int>(blockDim.x >> 5);
  const size_t minBytesPerQp = static_cast<size_t>(gateway.mrcDispatchMinBytesPerQp_);
  MrcDirectGatewayAdapter adapter{gateway.portChannelCtx_->mrcChannels + gateway.gatewayRank_ * numChannels,
                                  numChannels};
  const size_t dst = transport.symmetricOffset(gateway.dispatchRecvBuffer_);
  const size_t src = transport.symmetricOffset(gateway.dispatchSendBuffer_);
  __shared__ uint32_t sFrameBytes;
  __shared__ int sRecvQps;

  uint64_t tProfEntry = 0u;
  if (threadIdx.x == 0 && gateway.dispatchProfileBuffer_ != nullptr) {
    tProfEntry = readGlobalTimerNs();
  }
  // Pre-warm QP channel metadata in L1 while waiting for D#0 to finish packing.
  if (lane == 0 && warp < numChannels) {
    const auto* chanPtr = reinterpret_cast<const uint64_t*>(adapter.channels + warp);
    asm volatile("prefetch.global.L1 [%0];" : : "l"(chanPtr));
    asm volatile("prefetch.global.L1 [%0];" : : "l"(chanPtr + 16));
  }
  uint32_t rawBytes = 0u;
  if constexpr (Pdl) {
    if (threadIdx.x == 0) {
      // D#0_last piggybacks outBytes (>= EpcdHeaderBytes > 0) directly in dispatchSendReady,
      // eliminating a separate global read of codecSendBytes on the critical path.
      rawBytes = static_cast<uint32_t>(waitAtLeastValue<scopeDevice>(&gateway.dispatchScratch_->dispatchSendReady, 1));
      sFrameBytes = rawBytes <= gateway.dispatchCodecFrameCap_ ? rawBytes : gateway.dispatchCodecFrameCap_;
    }
    __syncthreads();
  } else {
    if (threadIdx.x == 0) {
      rawBytes = gateway.dispatchScratch_->codecSendBytes;
      sFrameBytes = rawBytes <= gateway.dispatchCodecFrameCap_ ? rawBytes : gateway.dispatchCodecFrameCap_;
    }
    __syncthreads();
  }
  uint64_t* prof = nullptr;
  if (threadIdx.x == 0 && gateway.dispatchProfileBuffer_ != nullptr) {
    const uint64_t epoch = atomicLoad<uint64_t, scopeDevice>(&gateway.dispatchProfileBuffer_[0], memoryOrderAcquire);
    prof = dispatchProfileSlot(gateway.dispatchProfileBuffer_, epoch);
    if (prof != nullptr) {
      prof[kProfD1Entry] = tProfEntry;
      prof[kProfD1SpinDone] = readGlobalTimerNs();
    }
  }
  const size_t frameBytes = static_cast<size_t>(sFrameBytes);
  // Self-describing EPC-D frame in dispatchSendBuffer_ carries header + rankCounts + payload in 1 RTT.
  // Adaptive QP count (MSCCLPP_EP_MRC_DISPATCH_MIN_BYTES_PER_QP, default 64 KiB): small frames post
  // 1 WQE on QP 0 (avoiding 3 extra BlueFlame MMIO submits), while larger frames post in parallel
  // across 1 warp per QP using disjoint BlueFlame SMEM slots and deferred TMA source waits.
  if constexpr (Pdl) {
    // Trigger D#2 launch BEFORE posting RDMA WQE(s) so D#2's hardware launch + intra-domain
    // RecvSource overlap with both WQE posting (~7.4 us system fence) and the RDMA RTT before
    // pdlGridDependencySynchronize().
    pdlTriggerLaunchCompletion();
    if (threadIdx.x == 0) {
      gateway.dispatchScratch_->dispatchSendReady = 0;
    }
  }
  const int sendQps = adaptiveMrcDirectQps(frameBytes, numChannels, minBytesPerQp);
  bool bfPending = false;
  if (lane == 0) {
    for (int q = warp; q < sendQps; q += nWarps) {
      if (bfPending) {
        MrcDirectGatewayAdapter::waitBlueFlameSource(true);
        bfPending = false;
      }
      const MrcSlice slice = computeMrcSlice(frameBytes, q, sendQps);
      bfPending = postMrcDirectSliceDeferredBf(adapter, q, dst, src, slice, MrcDirectMaxWqeBytes);
    }
  }
  if (sendQps > 1) {
    __syncthreads();
  }
  if constexpr (Pdl) {
    if (threadIdx.x == 0 && prof != nullptr) {
      prof[kProfD1PostAndPdlTrig] = readGlobalTimerNs();
    }
  }
  if (threadIdx.x == 0) {
    adapter.wait(0);
    const auto* hdr = reinterpret_cast<const codec::EpcdFusedHeader*>(gateway.dispatchRecvBuffer_);
    const size_t recvBytes = static_cast<size_t>(
        atomicLoad<uint32_t, scopeSystem>(const_cast<uint32_t*>(&hdr->frameBytes), memoryOrderAcquire));
    sRecvQps = adaptiveMrcDirectQps(recvBytes, numChannels, minBytesPerQp);
  }
  __syncthreads();
  const int recvQps = sRecvQps;
  if (lane == 0) {
    for (int q = warp; q < recvQps; q += nWarps) {
      if (q > 0) {
        adapter.wait(q);
      }
    }
    MrcDirectGatewayAdapter::waitBlueFlameSource(bfPending);
  }
  __syncthreads();
  if (threadIdx.x == 0 && prof != nullptr) prof[kProfD1WaitDone] = readGlobalTimerNs();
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
  uint64_t tProfEntry = 0u;
  if (lane == 0 && gateway.dispatchProfileBuffer_ != nullptr) {
    tProfEntry = readGlobalTimerNs();
  }
  if (lane == 0) {
    waitAtLeast<scopeDevice>(&gateway.dispatchScratch_->dispatchSendReady, 1);
    gateway.dispatchScratch_->dispatchSendReady = 0;
  }
  __syncwarp();
  uint64_t* prof = nullptr;
  if (lane == 0 && gateway.dispatchProfileBuffer_ != nullptr) {
    const uint64_t epoch = atomicLoad<uint64_t, scopeDevice>(&gateway.dispatchProfileBuffer_[0], memoryOrderAcquire);
    prof = dispatchProfileSlot(gateway.dispatchProfileBuffer_, epoch);
    if (prof != nullptr) {
      prof[kProfD1Entry] = tProfEntry;
      prof[kProfD1SpinDone] = readGlobalTimerNs();
    }
  }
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
  if (lane == 0 && prof != nullptr) prof[kProfD1PostAndPdlTrig] = readGlobalTimerNs();
  if (lane < numChannels) {
    adapter.wait(lane);
    __syncwarp((1u << numChannels) - 1u);
    const int chunks = configCellDiv(gateway.maxTokensPerRank_, gateway.nTokensPerChunk_);
    atomicStore<uint64_t, scopeSystem>(gateway.dispatchControl_->qpSignals + lane,
                                       configCellDiv(chunks > lane ? chunks - lane : 0, numChannels),
                                       memoryOrderRelease);
  }
  if (lane == 0 && prof != nullptr) prof[kProfD1WaitDone] = readGlobalTimerNs();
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

MSCCLPP_DEVICE_INLINE uint64_t readCombineGlobalTimerNs() {
#if defined(__CUDA_ARCH__)
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
#else
  return 0;
#endif
}

// Pipelined streaming Combine direct exchange: dedicates one CTA-0 warp per QP
// (warp q, lane 0 exclusively owns QP q for q in [0, numChannels)), eliminating
// single-warp 4-lane BlueFlame serialization and cross-QP pre-post barriers so
// each QP posts RDMA WRITE_WITH_IMM immediately as its own sub-wave tokens finish
// Phase 1. Splits each active QP q into subWaves (1, 2, or 4) contiguous sub-waves,
// release-publishing qpSignals[q] = 1..subWaves on each sub-wave arrival and
// clearing combineQpWaveReady[q * 4 + sw] = 0 inline behind RDMA.
// Drains deferred SQ CQEs in parallel at Combine entry (hidden inside the startBar +
// Phase 1 NVLink pack window) and removes flush from the Combine exit critical path.
// Tiny payloads (<= 64 KiB) use QP 0 only.
// Must be called collectively by all MaxQpsPerPeer * WARP_SIZE threads of warps 0..3.
MSCCLPP_DEVICE_INLINE void exchangeMrcCombineDirectStream(const DeviceContext* context, uint32_t flag,
                                                          CombinePhaseProfileRecord* profRec = nullptr,
                                                          int waveSplits = 1, int nWorkers = 0,
                                                          int totalAlignedBlocks = 1) {
  const auto& gateway = context->hierarchicalCtx_;
  const TransportView transport(context);
  const int numChannels = gateway.portChannelCtx_->numQpsPerPeer;
  const int tid = static_cast<int>(threadIdx.x);
  const int warpIdx = tid / WARP_SIZE;
  const int laneIdx = tid % WARP_SIZE;
  const bool isQpOwner = (laneIdx == 0) && (warpIdx < numChannels);
  const int qp = warpIdx;
  const size_t tokenBytes =
      mrcCombineWireTokenBytes(gateway.hidden_, gateway.combineInterDomainDtype_ == DataType::BFLOAT16);
  const int subWaves = gateway.mrcCombineSubWaves_ > 0 ? gateway.mrcCombineSubWaves_ : MrcCombineRawStreamSubWaves;
  const int rawTokens = *gateway.nIncomingTokens_;
  const int activeTokens =
      rawTokens < 0 ? 0 : (rawTokens > gateway.maxTokensPerRank_ ? gateway.maxTokensPerRank_ : rawTokens);
  const int rawRecvTokens = gateway.dispatchScratch_->nRemoteTokens;
  const int activeRecvTokens =
      rawRecvTokens < 0 ? 0 : (rawRecvTokens > gateway.maxTokensPerRank_ ? gateway.maxTokensPerRank_ : rawRecvTokens);
  const int sendQps = effectiveMrcDirectQps(static_cast<size_t>(activeTokens) * tokenBytes, numChannels);
  const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(activeRecvTokens) * tokenBytes, numChannels);

  __shared__ int smemPostedQps;
  if (tid == 0) {
    smemPostedQps = 0;
    if (profRec != nullptr) {
      profRec->subWaves = subWaves;
      profRec->activeSendTokens = activeTokens;
      profRec->activeRecvTokens = activeRecvTokens;
      for (int sw = 0; sw < CombineProfileMaxWaves; ++sw) {
        profRec->gwSwWaitReady[sw] = 0;
        profRec->gwSwPosted[sw] = 0;
        profRec->gwSwRecvDone[sw] = 0;
      }
    }
  }
  MrcDirectGatewayAdapter adapter{gateway.portChannelCtx_->mrcChannels + gateway.gatewayRank_ * numChannels,
                                  numChannels, /*deferBf=*/true};
  // Drain any deferred SQ CQEs from the previous Dispatch + previous Combine at t = 0
  // in parallel across dedicated QP owner warps, 100% overlapped behind workers'
  // startBar + Phase 1 NVLink TMA loads, reset qpSignals[qp] = 0 here (happens-before
  // worker Phase 2 via combineRdmaPostedFlag so the exit path needs no 129-CTA barrier),
  // and release-signal combineSendBufFlushedFlag so workers can safely overwrite
  // combineSendBuffer_ even on back-to-back Combine calls.
  if (isQpOwner) {
    gateway.combineControl_->qpSignals[qp] = 0;
    adapter.flush(qp);
  }
  syncNamedBarrier(3, MaxQpsPerPeer * WARP_SIZE);
  if (tid == 0) {
    atomicStore<uint32_t, scopeDevice>(&gateway.dispatchScratch_->combineSendBufFlushedFlag, flag, memoryOrderRelease);
    if (profRec != nullptr) {
      profRec->endFlushDone = readCombineGlobalTimerNs();
    }
  }

  if (isQpOwner) {
    const bool useWaveP1 = useMrcCombineWaveP1(waveSplits, subWaves, sendQps, activeTokens);
    const MrcTokenSlice sendSlice = computeMrcTokenSlice(activeTokens, qp, sendQps);
    const MrcTokenSlice recvSlice = computeMrcTokenSlice(activeRecvTokens, qp, recvQps);
    const int nSendWaves = mrcSubWaveSignalCount(sendSlice, subWaves > 1 ? subWaves : 1);
    const size_t dst = transport.symmetricOffset(gateway.combineRecvBuffer_);
    const size_t src = transport.symmetricOffset(gateway.combineSendBuffer_);
    exchangeMrcDirectMultiSubWaveStreamLaneAsymRuntime(
        adapter, qp, sendQps, recvQps, subWaves, dst, src, sendSlice, recvSlice, tokenBytes,
        [&](int sw, int count) {
          int* waveReady = gateway.dispatchScratch_->combineQpWaveReady + qp * MrcCombineRawStreamSubWaves + sw;
          const int waitCount =
              useWaveP1 ? (count * mrcCombineWaveP1Splits(count, nWorkers, totalAlignedBlocks, waveSplits)) : count;
          waitAtLeast<mscclpp::scopeDevice>(waveReady, waitCount);
          *waveReady = 0;
          if (subWaves > 1 && sw == 0) {
            // Wave 0 for QP qp is packed; immediately release Wave 1+ workers for QP qp
            // to pack in parallel with Wave 0's RDMA WQE posting and wire serialization.
            atomicStore<int, scopeDevice>(gateway.dispatchScratch_->combineQpReady + qp, static_cast<int>(flag),
                                          memoryOrderRelease);
          }
          if (profRec != nullptr && qp == 0 && sw < CombineProfileMaxWaves) {
            profRec->gwSwWaitReady[sw] = readCombineGlobalTimerNs();
          }
        },
        [&](int q, int sw) {
          if (profRec != nullptr && q == 0 && sw < CombineProfileMaxWaves) {
            profRec->gwSwPosted[sw] = readCombineGlobalTimerNs();
          }
          if (sw + 1 == nSendWaves) {
            // Each active QP q < sendQps executes its final wave (sw + 1 == nSendWaves)
            // exactly once regardless of token count (including 0-token or unequal per-QP
            // wave counts). The last QP warp releases Phase 2 workers and CTA 0 ipcW.
            if (atomicAdd(&smemPostedQps, 1) == sendQps - 1) {
              atomicStore<uint32_t, scopeDevice>(&gateway.dispatchScratch_->combineRdmaPostedFlag, flag,
                                                 memoryOrderRelease);
            }
          }
        },
        [&](int q, int waveDone) {
          atomicStore<uint64_t, scopeDevice>(gateway.combineControl_->qpSignals + q, static_cast<uint64_t>(waveDone),
                                             memoryOrderRelease);
          if (profRec != nullptr && q == 0 && waveDone > 0 && waveDone <= CombineProfileMaxWaves) {
            profRec->gwSwRecvDone[waveDone - 1] = readCombineGlobalTimerNs();
          }
        },
        MrcDirectMaxWqeBytes, /*deferFlush=*/true);
    // Complete any deferred BlueFlame TMA source wait (overlapped behind RDMA wire time)
    // before CTA 0 exits and releases its shared WQE staging slot.
    adapter.waitBlueFlame();
  }
  if (profRec != nullptr) {
    syncNamedBarrier(3, MaxQpsPerPeer * WARP_SIZE);
    if (tid == 0) {
      profRec->gwDone = readCombineGlobalTimerNs();
    }
  }
}

// Keep DOCA GPUNetIO register usage isolated from multi-CTA fused combine workers.
// Runs on Warp 0 only inside warp-specialized CTA 0 (no __syncthreads(), no cross-QP __syncwarp()).
// Splits each active QP lane q into MrcCombineStreamSubWaves (2) contiguous EPC-C-EX16 sub-frames:
// sub-wave 0 fires via RDMA WRITE (no signal) immediately after Wave 1 (~16 tokens/QP across ALL 4 QPs),
// saturating the NIC ~6-10 us earlier; sub-wave 1 fires via RDMA WRITE_WITH_IMM once Wave 2 completes.
// Receiver still waits once per QP (RC in-order delivery). Tiny batches (<= 64 KiB raw) use QP 0 only.
MSCCLPP_DEVICE_INLINE void exchangeMrcCombineCodecDirect(const DeviceContext* context, uint32_t flag) {
  const auto& gateway = context->hierarchicalCtx_;
  const TransportView transport(context);
  const int numChannels = gateway.portChannelCtx_->numQpsPerPeer;
  const int lane = static_cast<int>(threadIdx.x);
  if (lane < numChannels) {
    const size_t rawTokenBytes = static_cast<size_t>(gateway.hidden_) * sizeof(float);
    const int rawTokens = *gateway.nIncomingTokens_;
    const int activeSendTokens =
        rawTokens < 0 ? 0 : (rawTokens > gateway.maxTokensPerRank_ ? gateway.maxTokensPerRank_ : rawTokens);
    const int rawRecvTokens = gateway.dispatchScratch_->nRemoteTokens;
    const int activeRecvTokens =
        rawRecvTokens < 0 ? 0 : (rawRecvTokens > gateway.maxTokensPerRank_ ? gateway.maxTokensPerRank_ : rawRecvTokens);
    const int sendQps = effectiveMrcDirectQps(static_cast<size_t>(activeSendTokens) * rawTokenBytes, numChannels);
    const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(activeRecvTokens) * rawTokenBytes, numChannels);
    const size_t subSlotCap = static_cast<size_t>(gateway.combineCodecFrameCap_);
    MrcDirectGatewayAdapter adapter{gateway.portChannelCtx_->mrcChannels + gateway.gatewayRank_ * numChannels,
                                    numChannels};
    const size_t dst = transport.symmetricOffset(gateway.combineRecvBuffer_);
    const size_t src = transport.symmetricOffset(gateway.combineSendBuffer_);
    if (lane < sendQps) {
      const MrcTokenSlice tokenSlice = computeMrcTokenSlice(activeSendTokens, lane, sendQps);
      const MrcTokenSlice sub0 = computeMrcSubWaveSlice(tokenSlice, 0, MrcCombineStreamSubWaves);
      const MrcTokenSlice sub1 = computeMrcSubWaveSlice(tokenSlice, 1, MrcCombineStreamSubWaves);
      const int slot0 = lane * MrcCombineStreamSubWaves;
      const int slot1 = slot0 + 1;
      auto* sendBase = static_cast<uint8_t*>(gateway.combineSendBuffer_);
      if (sub0.count > 0 && sub1.count > 0) {
        waitAtLeast<mscclpp::scopeDevice>(gateway.dispatchScratch_->combineQpReady + lane, sub0.count);
        const uint32_t frameBytes0 = codec::epccFusedFinalizeQpFrame(
            sendBase + static_cast<size_t>(slot0) * subSlotCap,
            gateway.dispatchScratch_->combineCodecPayloadCursor + slot0, static_cast<uint32_t>(sub0.count),
            static_cast<uint32_t>(gateway.hidden_), static_cast<uint64_t>(flag), static_cast<uint32_t>(context->rank_),
            static_cast<uint32_t>(gateway.gatewayRank_), gateway.combineCodecFrameCap_);
        gateway.dispatchScratch_->combineCodecSendBytes[slot0] = frameBytes0;
        __threadfence_system();
        const size_t sub0Offset = static_cast<size_t>(slot0) * subSlotCap;
        const size_t sub0Bytes = static_cast<size_t>(frameBytes0);
        for (size_t off = 0; off < sub0Bytes; off += MrcDirectMaxWqeBytes) {
          const size_t chunk = (sub0Bytes - off) < MrcDirectMaxWqeBytes ? (sub0Bytes - off) : MrcDirectMaxWqeBytes;
          adapter.put(lane, dst + sub0Offset + off, src + sub0Offset + off, chunk);
        }

        waitAtLeast<mscclpp::scopeDevice>(gateway.dispatchScratch_->combineQpSubReady + lane, sub1.count);
        const uint32_t frameBytes1 = codec::epccFusedFinalizeQpFrame(
            sendBase + static_cast<size_t>(slot1) * subSlotCap,
            gateway.dispatchScratch_->combineCodecPayloadCursor + slot1, static_cast<uint32_t>(sub1.count),
            static_cast<uint32_t>(gateway.hidden_), static_cast<uint64_t>(flag), static_cast<uint32_t>(context->rank_),
            static_cast<uint32_t>(gateway.gatewayRank_), gateway.combineCodecFrameCap_);
        gateway.dispatchScratch_->combineCodecSendBytes[slot1] = frameBytes1;
        __threadfence_system();
        const MrcSlice slice1{static_cast<size_t>(slot1) * subSlotCap, static_cast<size_t>(frameBytes1)};
        postMrcDirectSlice(adapter, lane, 0, 0, 0, dst, src, slice1, MrcDirectMaxWqeBytes);
      } else {
        if (sub0.count > 0) {
          waitAtLeast<mscclpp::scopeDevice>(gateway.dispatchScratch_->combineQpReady + lane, sub0.count);
        }
        const uint32_t frameBytes0 = codec::epccFusedFinalizeQpFrame(
            sendBase + static_cast<size_t>(slot0) * subSlotCap,
            gateway.dispatchScratch_->combineCodecPayloadCursor + slot0, static_cast<uint32_t>(sub0.count),
            static_cast<uint32_t>(gateway.hidden_), static_cast<uint64_t>(flag), static_cast<uint32_t>(context->rank_),
            static_cast<uint32_t>(gateway.gatewayRank_), gateway.combineCodecFrameCap_);
        gateway.dispatchScratch_->combineCodecSendBytes[slot0] = frameBytes0;
        __threadfence_system();
        const MrcSlice slice0{static_cast<size_t>(slot0) * subSlotCap, static_cast<size_t>(frameBytes0)};
        postMrcDirectSlice(adapter, lane, 0, 0, 0, dst, src, slice0, MrcDirectMaxWqeBytes);
      }
    }
    if (lane < recvQps) {
      adapter.wait(lane);
      atomicStore<uint64_t, scopeSystem>(gateway.combineControl_->qpSignals + lane, 1, memoryOrderRelease);
    }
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

static __device__ __noinline__ void exchangeMrcCombineDirectStreamNoInline(const DeviceContext* context, uint32_t flag,
                                                                           CombinePhaseProfileRecord* profRec = nullptr,
                                                                           int waveSplits = 1, int nWorkers = 0,
                                                                           int totalAlignedBlocks = 1) {
  exchangeMrcCombineDirectStream(context, flag, profRec, waveSplits, nWorkers, totalAlignedBlocks);
}

static __device__ __noinline__ void exchangeMrcCombineCodecDirectNoInline(const DeviceContext* context, uint32_t flag) {
  exchangeMrcCombineCodecDirect(context, flag);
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
