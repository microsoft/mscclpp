// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_DEVICE_CONTEXT_HPP_
#define MSCCLPP_EP_DEVICE_CONTEXT_HPP_

#include <mscclpp/gpu_data_types.hpp>
#include <mscclpp/memory_channel_device.hpp>
#include <mscclpp/port_channel_device.hpp>

#include "config.hpp"

namespace mscclpp {
namespace ep {

using PortChannelDeviceHandle = mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::Device>;

struct ChannelCtx {
  PortChannelDeviceHandle* channels;
  int numPeers;
  int numQpsPerPeer;

#if defined(MSCCLPP_DEVICE_COMPILE)
  MSCCLPP_DEVICE_INLINE PortChannelDeviceHandle channel(int peer, int queue) const {
    MSCCLPP_ASSERT_DEVICE(channels != nullptr && peer >= 0 && peer < numPeers && queue >= 0 && queue < numQpsPerPeer,
                          "Invalid PortChannel index");
    return channels[static_cast<size_t>(peer) * numQpsPerPeer + queue];
  }
#endif
};

/// Cross-domain resources for hierarchical EP over equal, contiguous IPC domains. Each rank has one connection per
/// remote domain, served by its rail peer there (the rank with the same local index). Connections enumerate remote
/// domains in ascending order, and per-connection buffers are laid out as [connection][...].
struct HierarchicalDeviceContext {
  /// Cross-domain PortChannel context for rail peers, or nullptr when every peer is intra-domain mapped.
  ChannelCtx* portChannelCtx_ = nullptr;
  /// Tokens per hierarchical dispatch/combine RDMA chunk.
  int nTokensPerChunk_ = 0;
  int numDomains_ = 0;
  int numRanksPerDomain_ = 0;
  /// This rank's domain and its index within the domain.
  int domainIdx_ = 0;
  int localIdx_ = 0;
  int maxTokensPerRank_ = 0;
  /// Bytes per connection in the dispatch and combine RDMA send/landing buffers.
  size_t dispatchSlabBytes_ = 0;
  size_t combineSlabBytes_ = 0;
  /// Registered RDMA send/landing slabs, indexed by [connection][compact remote token].
  void* dispatchSendBuffer_ = nullptr;
  void* dispatchRecvBuffer_ = nullptr;
  /// Symmetric per-connection control blocks.
  HierarchicalDispatchControl* dispatchControl_ = nullptr;
  /// Symmetric intra-domain payload-ready flags, indexed by source rank.
  uint32_t* dispatchPayloadReady_ = nullptr;
  HierarchicalDispatchScratch* dispatchScratch_ = nullptr;
  /// Private [local token][connection] compact index in each connection's send slab, or -1 when the token skips the
  /// connection's domain.
  int* combineRemoteTokenIndices_ = nullptr;
  /// Private per-connection count of tokens received from the rail peer.
  int* nIncomingTokens_ = nullptr;
  /// Private [connection][compact token][topk] routing cache, never exposed to remote writes.
  HierarchicalCombineRoute* combineRoutes_ = nullptr;
  float* combineLocalBuffer_ = nullptr;
  /// Independent registered RDMA send/landing slabs (FP32 or BF16), indexed by [connection][compact remote token].
  void* combineSendBuffer_ = nullptr;
  void* combineRecvBuffer_ = nullptr;
  /// Symmetric per-connection control blocks.
  HierarchicalCombineControl* combineControl_ = nullptr;
  /// Private [connection][chunk] completed-token and TMA-load counters, reset during dispatch.
  int* combineChunkReady_ = nullptr;
  int* combineChunkLoadReady_ = nullptr;
  mscclpp::DataType combineInterDomainDtype_ = mscclpp::DataType::FLOAT32;

  MSCCLPP_HOST_DEVICE_INLINE int numConnections() const { return numDomains_ - 1; }

  MSCCLPP_HOST_DEVICE_INLINE int numChunks() const { return configCellDiv(maxTokensPerRank_, nTokensPerChunk_); }

  /// Remote domain served by @p connection.
  MSCCLPP_HOST_DEVICE_INLINE int connectionDomain(int connection) const {
    return connection < domainIdx_ ? connection : connection + 1;
  }

  /// Connection serving remote domain @p domain.
  MSCCLPP_HOST_DEVICE_INLINE int domainConnection(int domain) const {
    return domain < domainIdx_ ? domain : domain - 1;
  }

  /// Rail peer that serves @p connection.
  MSCCLPP_HOST_DEVICE_INLINE int connectionPeerRank(int connection) const {
    return connectionDomain(connection) * numRanksPerDomain_ + localIdx_;
  }

  /// Connection index that the rail peer of @p connection uses for this rank. RDMA writes over @p connection target
  /// this rank's own per-connection buffers at that index, which the symmetric offset maps to the peer's buffers for
  /// this rank.
  MSCCLPP_HOST_DEVICE_INLINE int reverseConnection(int connection) const {
    return domainIdx_ < connectionDomain(connection) ? domainIdx_ : domainIdx_ - 1;
  }

  MSCCLPP_HOST_DEVICE_INLINE uint8_t* dispatchSendSlab(int connection) const {
    return static_cast<uint8_t*>(dispatchSendBuffer_) + static_cast<size_t>(connection) * dispatchSlabBytes_;
  }

  MSCCLPP_HOST_DEVICE_INLINE uint8_t* dispatchRecvSlab(int connection) const {
    return static_cast<uint8_t*>(dispatchRecvBuffer_) + static_cast<size_t>(connection) * dispatchSlabBytes_;
  }

  MSCCLPP_HOST_DEVICE_INLINE uint8_t* combineSendSlab(int connection) const {
    return static_cast<uint8_t*>(combineSendBuffer_) + static_cast<size_t>(connection) * combineSlabBytes_;
  }

  MSCCLPP_HOST_DEVICE_INLINE uint8_t* combineRecvSlab(int connection) const {
    return static_cast<uint8_t*>(combineRecvBuffer_) + static_cast<size_t>(connection) * combineSlabBytes_;
  }

  MSCCLPP_HOST_DEVICE_INLINE int* combineRemoteTokenIndices(int tokenIdx) const {
    return combineRemoteTokenIndices_ + static_cast<size_t>(tokenIdx) * numConnections();
  }

  MSCCLPP_HOST_DEVICE_INLINE HierarchicalCombineRoute* combineRoutes(int connection, int tokenIdx, int numTopk) const {
    return combineRoutes_ + (static_cast<size_t>(connection) * maxTokensPerRank_ + tokenIdx) * numTopk;
  }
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
