// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_DEVICE_CONTEXT_HPP_
#define MSCCLPP_EP_DEVICE_CONTEXT_HPP_

#include <mscclpp/gpu_data_types.hpp>
#include <mscclpp/memory_channel_device.hpp>
#include <mscclpp/port_channel_device.hpp>

#if defined(USE_IBVERBS)
#include "common/mrc_ll16_ring.cuh"
#endif

namespace mscclpp {
namespace ep {

using PortChannelDeviceHandle = mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::Device>;
using MrcChannelDeviceHandle = mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>;

struct ChannelCtx {
  PortChannelDeviceHandle* channels;
  int numPeers;
  int numQpsPerPeer;
  MrcChannelDeviceHandle* mrcChannels = nullptr;
#if defined(USE_IBVERBS)
  MrcLl16RingDeviceHandle* mrcLl16Rings = nullptr;
#endif

#if defined(MSCCLPP_DEVICE_COMPILE)
  MSCCLPP_DEVICE_INLINE PortChannelDeviceHandle channel(int peer, int queue) const {
    MSCCLPP_ASSERT_DEVICE(channels != nullptr && peer >= 0 && peer < numPeers && queue >= 0 && queue < numQpsPerPeer,
                          "Invalid PortChannel index");
    return channels[static_cast<size_t>(peer) * numQpsPerPeer + queue];
  }
#endif
};

struct HierarchicalDispatchControl;
struct HierarchicalCombineControl;
struct HierarchicalDispatchScratch;
struct HierarchicalCombineRoute;
struct CombinePhaseProfileRing;

inline constexpr uint32_t DispatchProfileCapacity = 64u;
enum DispatchProfileField : uint32_t {
  kProfEpoch = 0,
  // D#0 CTA 0
  kProfD0Cta0Entry,
  kProfD0Cta0LoadDone,
  kProfD0Cta0EncodeDone,
  kProfD0Cta0AtomicDone,
  kProfD0Cta0PdlTrig,
  kProfD0Cta0Phase1bDone,
  // D#0 critical-path last remote-pack CTA (finalizes EPC-D & wakes D#1)
  kProfD0LastEntry,
  kProfD0LastLoadDone,
  kProfD0LastEncodeDone,
  kProfD0LastAtomicDone,
  kProfD0LastFenceDone,
  kProfD0LastPdlTrig,
  kProfD0LastPhase1bDone,
  // D#1 (lane 0)
  kProfD1Entry,
  kProfD1SpinDone,
  kProfD1PostAndPdlTrig,
  kProfD1WaitDone,
  // D#2 CTA 0
  kProfD2Cta0Entry,
  kProfD2Cta0IntraRecvDone,
  kProfD2Cta0PdlSyncDone,
  kProfD2Cta0ForwardDone,
  kProfD2Cta0InterRecvDone,
  // D#2 last CTA (blockIdx.x == gridDim.x - 1)
  kProfD2CtaNEntry,
  kProfD2CtaNIntraRecvDone,
  kProfD2CtaNPdlSyncDone,
  kProfD2CtaNForwardDone,
  kProfD2CtaNInterRecvDone,
  kProfNumFields
};

MSCCLPP_HOST_DEVICE_INLINE uint64_t* dispatchProfileSlot(uint64_t* profileBuf, uint64_t epoch) {
  if (profileBuf == nullptr || epoch == 0u) return nullptr;
  return profileBuf + 1u + ((epoch - 1u) % DispatchProfileCapacity) * static_cast<uint64_t>(kProfNumFields);
}

struct HierarchicalDeviceContext {
  /// Cross-domain PortChannel context for peers outside this rank's NVLink/IPC domain,
  /// or nullptr when every peer is intra-domain mapped.
  ChannelCtx* portChannelCtx_ = nullptr;
  /// Tokens per hierarchical dispatch/combine RDMA chunk.
  int nTokensPerChunk_ = 0;
  int gatewayRank_ = -1;
  int maxTokensPerRank_ = 0;
  void* dispatchSendBuffer_ = nullptr;
  void* dispatchRecvBuffer_ = nullptr;
  HierarchicalDispatchControl* dispatchControl_ = nullptr;
  HierarchicalDispatchScratch* dispatchScratch_ = nullptr;
  int* combineRemoteTokenIndices_ = nullptr;
  int* nIncomingTokens_ = nullptr;
  /// Private [compact token, topk] routing cache, never exposed to remote writes.
  HierarchicalCombineRoute* combineRoutes_ = nullptr;
  float* combineLocalBuffer_ = nullptr;
  /// Independent registered RDMA send/landing tokens (FP32 or BF16), indexed by compact remote token.
  void* combineSendBuffer_ = nullptr;
  void* combineRecvBuffer_ = nullptr;
  HierarchicalCombineControl* combineControl_ = nullptr;
  /// Private completed-token and TMA-load counters, reset during dispatch.
  int* combineChunkReady_ = nullptr;
  int* combineChunkLoadReady_ = nullptr;
  mscclpp::DataType combineInterDomainDtype_ = mscclpp::DataType::FLOAT32;
  bool mrc_ = false;
  bool mrcDirectExchange_ = false;
  bool mrcDirectFused_ = false;
  bool mrcFused_ = false;
  bool mrcFinishRdmaBarrier_ = false;
  bool mrcCombineStream_ = false;
  bool mrcDispatchStream_ = false;
  bool mrcDispatchPdl_ = false;
  int mrcWorkerBlocks_ = 0;
  int mrcCombineWorkers_ = 0;
  int mrcCombineSubWaves_ = 0;
  int mrcCombineWaveSplits_ = 1;
  int mrcNumQpsPerPeer_ = 1;
  CombinePhaseProfileRing* combineProfileRing_ = nullptr;
  bool mrcDispatchCodec_ = false;
  uint32_t mrcDispatchMinBytesPerQp_ = 65536u;
  uint32_t dispatchCodecFrameCap_ = 0;
  bool mrcCombineCodec_ = false;
  uint32_t combineCodecFrameCap_ = 0;
  uint64_t* mrcCompleted_ = nullptr;
  int mrcWindowDepth_ = 1;
  int hidden_ = 0;
  int topk_ = 0;
  /// Opt-in device %globaltimer ring buffer (nullptr when MSCCLPP_EP_MRC_DISPATCH_PROFILE != 1).
  uint64_t* dispatchProfileBuffer_ = nullptr;
};

/// Persistent device resources shared by every dispatch and combine algorithm.
struct DeviceContext {
  /// Local base used to translate local buffer addresses into peer mappings.
  void* localBufferBase_;
  /// Peer mappings of the same symmetric allocation.
  void* const* peerBufferBases_;
  /// Peer synchronization channels.
  mscclpp::BaseMemoryChannelDeviceHandle* channels_;
  /// Optional algorithm workspace.
  void* workspace_;
  /// Maximum dynamic shared memory available to one block.
  int maxSharedMemoryPerBlock_;
  /// Number of SMs on the device.
  int numSms_;
  /// CUDA device ID.
  int deviceId_;
  /// Local rank.
  int rank_;
  /// Number of ranks.
  int numRanks_;
  /// Persistent device copy used by kernel launches. Host launch code only.
  DeviceContext* devicePtr_ = nullptr;
  /// Cross-domain resources for hierarchical dispatch and combine.
  HierarchicalDeviceContext hierarchicalCtx_{};
};

struct TransportView {
  void* symmetricBufferBase_;
  void* const* peerMappedBufferBases_;
  mscclpp::BaseMemoryChannelDeviceHandle* baseMemoryChannels_;
  int rank_;
  int numRanks_;
  ChannelCtx* portChannelCtx_;

  MSCCLPP_HOST_DEVICE_INLINE explicit TransportView(const DeviceContext* context)
      : symmetricBufferBase_(context->localBufferBase_),
        peerMappedBufferBases_(context->peerBufferBases_),
        baseMemoryChannels_(context->channels_),
        rank_(context->rank_),
        numRanks_(context->numRanks_),
        portChannelCtx_(context->hierarchicalCtx_.portChannelCtx_) {}

  MSCCLPP_HOST_DEVICE_INLINE bool isSelf(int peerRank) const { return peerRank == rank_; }

  // Byte offset of a symmetric-buffer pointer from this rank's base; the same
  // offset addresses the identical region on any peer.
  MSCCLPP_HOST_DEVICE_INLINE uint64_t symmetricOffset(const void* ptr) const {
    return static_cast<uint64_t>(reinterpret_cast<const uint8_t*>(ptr) -
                                 reinterpret_cast<const uint8_t*>(symmetricBufferBase_));
  }

  // A peer is intra-domain (IPC/NVLink) reachable if it is self or its symmetric
  // buffer is directly mapped; otherwise it is an inter-domain peer served over PortChannel.
  MSCCLPP_HOST_DEVICE_INLINE bool isIntraDomainPeer(int peerRank) const {
    return isSelf(peerRank) || peerMappedBufferBases_[peerRank] != nullptr;
  }

  MSCCLPP_HOST_DEVICE_INLINE void* mappedBuffer(void* localBuffer, int peerRank) const {
    if (isSelf(peerRank)) return localBuffer;
    const auto offset = reinterpret_cast<uint8_t*>(localBuffer) - reinterpret_cast<uint8_t*>(symmetricBufferBase_);
    return reinterpret_cast<uint8_t*>(peerMappedBufferBases_[peerRank]) + offset;
  }
};

}  // namespace ep
}  // namespace mscclpp

#endif  // MSCCLPP_EP_DEVICE_CONTEXT_HPP_
