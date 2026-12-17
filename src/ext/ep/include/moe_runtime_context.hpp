// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_MOE_RUNTIME_CONTEXT_HPP_
#define MSCCLPP_EP_MOE_RUNTIME_CONTEXT_HPP_

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <mscclpp/core.hpp>
#include <mscclpp/ext/ep/moe_runtime.hpp>
#include <mscclpp/gpu_utils.hpp>
#include <mscclpp/memory_channel.hpp>
#include <mscclpp/port_channel.hpp>
#include <utility>
#include <variant>
#include <vector>

#include "config.hpp"
#include "device_context.hpp"

namespace mscclpp {
namespace ep {

struct Workload;

struct PrepareHandle::Impl {
  Impl(std::weak_ptr<ThroughputRuntimeContext> owner, uint64_t routingEpoch, const PrepareRequest& request)
      : owner_(std::move(owner)),
        routingEpoch_(routingEpoch),
        topkIdx_(request.topkIdx),
        numTokens_(request.numTokens),
        maxTokensPerRank_(request.maxTokensPerRank),
        numBlocks_(request.numBlocks),
        stream_(request.stream) {}

  std::weak_ptr<ThroughputRuntimeContext> owner_;
  // Snapshot of the routing workspace epoch; a new prepare invalidates this handle.
  uint64_t routingEpoch_;
  const int64_t* topkIdx_;
  int numTokens_;
  int maxTokensPerRank_;
  int numBlocks_;
  cudaStream_t stream_;
};

struct DispatchHandle::Impl {
  struct LatencyMetadata {
    const int64_t* topkIdx_;
    const float* topkWeights_;
    const int* srcInfo_;
    const int64_t* layoutRange_;
  };

  struct ThroughputMetadata {
    uint64_t routingEpoch_;
  };

  Impl(std::weak_ptr<void> owner, uint32_t epoch, const LatencyDispatchRequest& request)
      : owner_(std::move(owner)),
        epoch_(epoch),
        numTokens_(request.numTokens),
        maxTokensPerRank_(request.maxTokensPerRank),
        dispatchDataType_(request.quant.dispatchDataType),
        combineDataType_(request.quant.combineDataType),
        scale_{request.quant.dispatchScale, request.quant.combineScale.value_or(request.quant.dispatchScale)},
        metadata_(
            LatencyMetadata{request.topkIdx, request.topkWeights, request.outputSrcInfo, request.outputLayoutRange}) {}

  Impl(std::weak_ptr<void> owner, uint64_t routingEpoch, const ThroughputDispatchRequest& request)
      : owner_(std::move(owner)),
        numTokens_(request.numTokens),
        maxTokensPerRank_(request.maxTokensPerRank),
        dispatchDataType_(request.dispatchDataType),
        metadata_(ThroughputMetadata{routingEpoch}) {}

  std::weak_ptr<void> owner_;
  // Latency handle epoch; packet flags are maintained on the device.
  uint32_t epoch_ = 0;
  int numTokens_;
  int maxTokensPerRank_;
  DispatchDataType dispatchDataType_;
  DispatchDataType combineDataType_ = DispatchDataType::BF16;
  std::pair<float, float> scale_ = {1.0f, 1.0f};
  // Latency borrows caller metadata; throughput's inverse routing lives in its workspace.
  std::variant<LatencyMetadata, ThroughputMetadata> metadata_;
};

// Mode-specific contexts owned by MoERuntime.
struct LatencyRuntimeContext {
  LatencyRuntimeContext(mscclpp::Communicator& communicator, int rank, int numRanks, int numRanksPerIpcDomain,
                        int maxTokensPerRank, int hidden, int numExperts, int numTopk, DispatchLayout outputLayout,
                        CombineMode combineMode, int qpsPerPeer = 4, int nTokensPerChunk = 8,
                        mscclpp::DataType combineInterDomainDtype = mscclpp::DataType::FLOAT32);
  ~LatencyRuntimeContext() noexcept(false);

 private:
  friend class MoERuntime;

  void initialize();
  void close(bool collective = false);
  LatencyStorageLayout storageLayout() const;

  int rank_;
  int numRanks_;
  int numRanksPerIpcDomain_;
  bool available_ = false;
  bool initialized_ = false;
  bool closed_ = false;
  int deviceId_;
  int maxTokensPerRank_;
  int hidden_;
  int numExperts_;
  int numTopk_;
  DispatchLayout outputLayout_;
  CombineMode combineMode_;
  int qpsPerPeer_ = 4;
  int nTokensPerChunk_ = 8;
  mscclpp::DataType combineInterDomainDtype_ = mscclpp::DataType::FLOAT32;
  bool isHierarchical_ = false;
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
  bool mrcCombineProfile_ = false;
  bool mrcDispatchCodec_ = false;
  uint32_t mrcDispatchMinBytesPerQp_ = 65536u;
  bool mrcCombineCodec_ = false;
  uint64_t mrcLl16ThresholdBytes_ = 24576ULL;
  mscclpp::ReceiveVisibility mrcReceiveVisibility_ = mscclpp::ReceiveVisibility::Explicit;
  int mrcWindowDepth_ = 1;
  cudaStream_t mrcStream_ = nullptr;
  bool mrcStreamBound_ = false;
  bool mrcDispatchOutstanding_ = false;
  int64_t symmetricBufferBytes_;
  size_t workspaceBytes_;
  uint32_t epoch_ = 1;
  mscclpp::detail::UniqueGpuPhysicalPtr<uint8_t> symmetricBuffer_;
  void* workspace_ = nullptr;
  DeviceContext deviceContext_{};
  mscclpp::Communicator& communicator_;
  std::vector<void*> peerMappedBufferBases_;
  std::vector<mscclpp::RegisteredMemory> peerBufferMemories_;
  mscclpp::RegisteredMemory rdmaLocalMemory_;
  void** peerMappedBufferBasesGpu_ = nullptr;
  std::vector<mscclpp::BaseMemoryChannel> baseMemoryChannels_;
  std::shared_ptr<mscclpp::BaseMemoryChannelDeviceHandle> baseMemoryChannelHandles_;
  std::vector<mscclpp::PortChannel> portChannels_;
  std::shared_ptr<PortChannelDeviceHandle> portChannelHandles_;
  std::shared_ptr<MrcChannelDeviceHandle> mrcChannelHandles_;
#if defined(USE_IBVERBS)
  std::vector<mscclpp::PortChannel> mrcLl16ScratchChannels_;
  std::vector<std::shared_ptr<MrcLl16RingState>> mrcLl16RingStates_;
  std::shared_ptr<mscclpp::LL16Packet> mrcLl16Scratch_;
  mscclpp::RegisteredMemory rdmaLl16ScratchMemory_;
  std::shared_ptr<MrcLl16RingDeviceHandle> mrcLl16RingHandles_;
#endif
  std::shared_ptr<uint64_t> mrcCompleted_;
  std::shared_ptr<ChannelCtx> portChannelCtx_;
  std::shared_ptr<int> hierarchicalDispatchScratch_;
  std::shared_ptr<uint64_t> hierarchicalDispatchProfile_;
  std::shared_ptr<int> hierarchicalCombineMetadata_;
  std::shared_ptr<HierarchicalCombineRoute> hierarchicalCombineRoutes_;
  std::shared_ptr<float> hierarchicalCombineLocal_;
  std::shared_ptr<int> hierarchicalCombineChunkReady_;
  std::shared_ptr<CombinePhaseProfileRing> hierarchicalCombineProfile_;
};

struct ThroughputRuntimeContext {
  ThroughputRuntimeContext(mscclpp::Communicator& communicator, int rank, int numRanks, int numRanksPerIpcDomain,
                           int maxTokensPerRank, int hidden, int numExperts, int numTopk, DispatchLayout outputLayout);
  ~ThroughputRuntimeContext() noexcept(false);

 private:
  friend class MoERuntime;

  void initialize();
  void close();
  bool fitsReceiveBuffer(int maxTokensPerRank) const;
  ThroughputStorageLayout storageLayout() const;
  void validatePrepareRequest(const PrepareRequest& request) const;
  Workload makeWorkload(int numTokens, int maxTokensPerRank, DispatchDataType dataType = DispatchDataType::BF16) const;

  int rank_;
  int numRanks_;
  int numRanksPerIpcDomain_;
  bool available_ = false;
  bool closed_ = false;
  int deviceId_ = -1;
  int maxTokensPerRank_;
  int hidden_;
  int numExperts_;
  int numTopk_;
  DispatchLayout outputLayout_;
  size_t symmetricBufferBytes_ = 0;
  size_t workspaceBytes_ = 0;
  mscclpp::Communicator& communicator_;
  // Epoch zero means no routing has been prepared; prepared routing remains reusable
  // across dispatch/combine pairs until the next preparation.
  uint64_t routingEpoch_ = 0;
  mscclpp::detail::UniqueGpuPhysicalPtr<uint8_t> symmetricBuffer_;
  void* workspace_ = nullptr;
  std::vector<void*> peerMappedBufferBases_;
  std::vector<mscclpp::RegisteredMemory> peerBufferMemories_;
  // Device copy of the peer pointer table, not another payload allocation.
  void** peerMappedBufferBasesGpu_ = nullptr;
  std::vector<mscclpp::BaseMemoryChannel> baseMemoryChannels_;
  std::shared_ptr<mscclpp::BaseMemoryChannelDeviceHandle> baseMemoryChannelHandles_;
  DeviceContext deviceContext_{};
};

}  // namespace ep
}  // namespace mscclpp

#endif  // MSCCLPP_EP_MOE_RUNTIME_CONTEXT_HPP_
