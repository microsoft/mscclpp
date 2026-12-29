// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <cuda.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <mscclpp/concurrency_device.hpp>
#include <mscclpp/ext/ep/moe_runtime.hpp>
#include <string>

#include "exception.hpp"
#include "kernels.hpp"
#include "moe_runtime_context.hpp"

namespace mscclpp {
namespace ep {

LatencyRuntimeContext::LatencyRuntimeContext(mscclpp::Communicator& communicator, int rank, int numRanks,
                                             int numRanksPerIpcDomain, int maxTokensPerRank, int hidden, int numExperts,
                                             int numTopk, DispatchLayout outputLayout, CombineMode combineMode,
                                             int qpsPerPeer, int nTokensPerChunk,
                                             mscclpp::DataType combineInterDomainDtype)
    : rank_(rank),
      numRanks_(numRanks),
      numRanksPerIpcDomain_(numRanksPerIpcDomain),
      maxTokensPerRank_(maxTokensPerRank),
      hidden_(hidden),
      numExperts_(numExperts),
      numTopk_(numTopk),
      outputLayout_(outputLayout),
      combineMode_(combineMode),
      qpsPerPeer_(qpsPerPeer),
      nTokensPerChunk_(nTokensPerChunk),
      combineInterDomainDtype_(combineInterDomainDtype),
      symmetricBufferBytes_(0),
      workspaceBytes_(0),
      communicator_(communicator) {
  EP_HOST_ASSERT(maxTokensPerRank > 0);
  EP_HOST_ASSERT(numExperts > 0 && numExperts % numRanks_ == 0);
  EP_HOST_ASSERT(numTopk > 0 && numTopk <= MaxNumTopk);
  EP_HOST_ASSERT(outputLayout == DispatchLayout::EXPERT_MAJOR || outputLayout == DispatchLayout::RANK_MAJOR);
  EP_HOST_ASSERT(combineMode == CombineMode::RANK_LOCAL_REDUCE || combineMode == CombineMode::DIRECT_SEND);
  EP_HOST_ASSERT(numRanks_ % numRanksPerIpcDomain_ == 0);
  if (combineInterDomainDtype != mscclpp::DataType::FLOAT32 && combineInterDomainDtype != mscclpp::DataType::BFLOAT16) {
    EP_THROW("Unsupported combineInterDomainDtype: expected FLOAT32 or BFLOAT16");
  }
  MSCCLPP_CUDATHROW(cudaGetDevice(&deviceId_));

  isHierarchical_ = isHierarchical(numRanks_, numRanksPerIpcDomain_, outputLayout);
  if (!isSupportedHidden(hidden)) {
    EP_THROW("Unsupported latency hidden size: " + std::to_string(hidden));
  }
  symmetricBufferBytes_ = static_cast<int64_t>(storageLayout().totalBytes_);
  workspaceBytes_ = workspaceSize(numRanks_, numExperts, maxTokensPerRank, numTopk);
  EP_HOST_ASSERT(symmetricBufferBytes_ % BufferAlignmentBytes == 0);
  available_ = isSupportedRanks(numRanks_, isHierarchical_) &&
               (!isHierarchical_ ? numRanksPerIpcDomain_ >= numRanks_
                                 : isSupportedHierarchicalTopology(numRanks_, numRanksPerIpcDomain_));
}

LatencyRuntimeContext::~LatencyRuntimeContext() noexcept(false) {
  CudaDeviceGuard deviceGuard(deviceId_);
  portChannelCtx_.reset();
  portChannelHandles_.reset();
  portChannels_.clear();
  baseMemoryChannels_.clear();
  rdmaLocalMemory_ = {};
  peerBufferMemories_.clear();
  if (deviceContext_.devicePtr_ != nullptr) MSCCLPP_CUDATHROW(cudaFree(deviceContext_.devicePtr_));
  if (peerMappedBufferBasesGpu_ != nullptr) MSCCLPP_CUDATHROW(cudaFree(peerMappedBufferBasesGpu_));
  if (workspace_ != nullptr) MSCCLPP_CUDATHROW(cudaFree(workspace_));
  symmetricBuffer_.reset();
}

LatencyStorageLayout LatencyRuntimeContext::storageLayout() const {
  return LatencyStorageLayout(symmetricBuffer_.get(), maxTokensPerRank_, hidden_, numRanks_, numRanksPerIpcDomain_,
                              numExperts_, numTopk_, outputLayout_, combineMode_, combineInterDomainDtype_);
}

void LatencyRuntimeContext::initialize() {
  EP_HOST_ASSERT(available_);
  EP_HOST_ASSERT(symmetricBuffer_ == nullptr);
  AvoidCudaGraphCaptureGuard captureGuard;

  static constexpr std::array<mscclpp::Transport, 8> RdmaTransports = {
      mscclpp::Transport::RDMA0, mscclpp::Transport::RDMA1, mscclpp::Transport::RDMA2, mscclpp::Transport::RDMA3,
      mscclpp::Transport::RDMA4, mscclpp::Transport::RDMA5, mscclpp::Transport::RDMA6, mscclpp::Transport::RDMA7,
  };

  if (isHierarchical_) {
    if (!isSupportedHierarchicalTopology(numRanks_, numRanksPerIpcDomain_)) {
      EP_THROW("Hierarchical dispatch requires 2-" + std::to_string(HierarchicalMaxDomains) +
               " equal, fully IPC-mapped domains with at most " + std::to_string(MaxSingleDomainRanks) +
               " ranks each and at most " + std::to_string(MaxNumRanks) + " ranks in total");
    }
    if (deviceId_ < 0 || deviceId_ >= static_cast<int>(RdmaTransports.size())) {
      EP_THROW("CUDA device ID " + std::to_string(deviceId_) + " exceeds supported RDMA transports (RDMA0-RDMA7)");
    }
    if (qpsPerPeer_ < 1 || qpsPerPeer_ > MaxQpsPerPeer) {
      EP_THROW("Hierarchical dispatch requires qpsPerPeer in [1, 4]");
    }
    if (nTokensPerChunk_ < 1 || nTokensPerChunk_ > 128) {
      EP_THROW("Hierarchical EP requires nTokensPerChunk in [1, 128]");
    }
    if (numTopk_ > MaxNumTopk) {
      EP_THROW("Hierarchical combine requires topk <= 16");
    }
  }

  workspace_ = mscclpp::detail::gpuCalloc(workspaceBytes_);

  const auto ipcTransport = mscclpp::Transport::CudaIpc;
  const size_t allocationGranularity = mscclpp::detail::getCuAllocationGranularity(CU_MEM_ALLOC_GRANULARITY_MINIMUM);
  symmetricBuffer_ = mscclpp::detail::gpuCallocPhysicalUnique<uint8_t>(static_cast<size_t>(symmetricBufferBytes_),
                                                                       allocationGranularity, allocationGranularity);

  const mscclpp::EndpointConfig ipcConfig(ipcTransport);
  const int ipcDomainSize = numRanksPerIpcDomain_;
  auto isMappedPeer = [&](int peer) {
    return peer != rank_ && ipcDomainSize > 1 && rank_ / ipcDomainSize == peer / ipcDomainSize;
  };

  constexpr int MemoryTag = 1;
  constexpr int ConnectTagBase = 2;
  peerBufferMemories_.resize(numRanks_);
  peerBufferMemories_[rank_] =
      communicator_.registerMemory(symmetricBuffer_.get(), symmetricBufferBytes_, ipcTransport);
  mscclpp::Transport rdmaTransport = mscclpp::Transport::Unknown;
  if (isHierarchical_) {
    rdmaTransport = RdmaTransports[static_cast<size_t>(deviceId_)];
    rdmaLocalMemory_ = communicator_.registerMemory(symmetricBuffer_.get(), symmetricBufferBytes_, rdmaTransport);
  }
  // Inter-domain traffic flows only between rail peers: ranks with the same local index in different domains.
  auto isRailPeer = [&](int peer) {
    return isHierarchical_ && peer % ipcDomainSize == rank_ % ipcDomainSize &&
           peer / ipcDomainSize != rank_ / ipcDomainSize;
  };
  std::vector<std::shared_future<mscclpp::RegisteredMemory>> remoteFutures(numRanks_);
  std::vector<std::shared_future<mscclpp::Connection>> ipcConnectionFutures(numRanks_);
  std::vector<std::vector<std::shared_future<mscclpp::Connection>>> rdmaConnectionFutures(numRanks_);
  for (int r = 0; r < numRanks_; ++r) {
    if (r == rank_) continue;
    if (isMappedPeer(r)) {
      communicator_.sendMemory(peerBufferMemories_[rank_], r, MemoryTag);
      remoteFutures[r] = communicator_.recvMemory(r, MemoryTag);
      ipcConnectionFutures[r] = communicator_.connect(ipcConfig, r, ConnectTagBase);
    } else if (isRailPeer(r)) {
      communicator_.sendMemory(rdmaLocalMemory_, r, MemoryTag);
      remoteFutures[r] = communicator_.recvMemory(r, MemoryTag);
      for (int q = 0; q < qpsPerPeer_; ++q) {
        mscclpp::EndpointConfig rdmaConfig(rdmaTransport, {mscclpp::DeviceType::GPU, deviceId_});
        rdmaConfig.ib.mode = mscclpp::EndpointConfig::Ib::Mode::Device;
        rdmaConnectionFutures[r].push_back(communicator_.connect(rdmaConfig, r, ConnectTagBase + q));
      }
    }
  }

  peerMappedBufferBases_.assign(numRanks_, nullptr);
  peerMappedBufferBases_[rank_] = symmetricBuffer_.get();
  std::vector<mscclpp::BaseMemoryChannelDeviceHandle> baseMemoryChannelHandles(numRanks_);
  std::vector<PortChannelDeviceHandle> portChannelHandles(isHierarchical_ ? static_cast<size_t>(numRanks_) * qpsPerPeer_
                                                                          : 0);
  for (int r = 0; r < numRanks_; ++r) {
    if (r == rank_) continue;
    if (isMappedPeer(r)) {
      peerBufferMemories_[r] = remoteFutures[r].get();
      peerMappedBufferBases_[r] = peerBufferMemories_[r].data();
      auto semaphore =
          std::make_shared<mscclpp::MemoryDevice2DeviceSemaphore>(communicator_, ipcConnectionFutures[r].get());
      baseMemoryChannels_.emplace_back(semaphore);
      baseMemoryChannelHandles[r] = baseMemoryChannels_.back().deviceHandle();
    } else if (isRailPeer(r)) {
      peerBufferMemories_[r] = remoteFutures[r].get();
      for (int q = 0; q < qpsPerPeer_; ++q) {
        auto semaphore =
            std::make_shared<mscclpp::PortDevice2DeviceSemaphore>(communicator_, rdmaConnectionFutures[r][q].get());
        portChannels_.emplace_back(semaphore, peerBufferMemories_[r], rdmaLocalMemory_);
        portChannelHandles[static_cast<size_t>(r) * qpsPerPeer_ + q] =
            portChannels_.back().deviceHandle<mscclpp::PortChannelBackend::Device>();
      }
    }
  }

  peerMappedBufferBasesGpu_ =
      static_cast<void**>(mscclpp::detail::gpuCalloc(sizeof(void*) * static_cast<size_t>(numRanks_)));
  mscclpp::gpuMemcpy<void*>(peerMappedBufferBasesGpu_, peerMappedBufferBases_.data(), numRanks_,
                            cudaMemcpyHostToDevice);
  baseMemoryChannelHandles_ = mscclpp::detail::gpuCallocShared<mscclpp::BaseMemoryChannelDeviceHandle>(numRanks_);
  mscclpp::gpuMemcpy<mscclpp::BaseMemoryChannelDeviceHandle>(
      baseMemoryChannelHandles_.get(), baseMemoryChannelHandles.data(), numRanks_, cudaMemcpyHostToDevice);

  int maxSharedMemoryPerBlock;
  int numSms;
  MSCCLPP_CUDATHROW(
      cudaDeviceGetAttribute(&maxSharedMemoryPerBlock, cudaDevAttrMaxSharedMemoryPerBlockOptin, deviceId_));
  MSCCLPP_CUDATHROW(cudaDeviceGetAttribute(&numSms, cudaDevAttrMultiProcessorCount, deviceId_));
  deviceContext_ = {.localBufferBase_ = symmetricBuffer_.get(),
                    .peerBufferBases_ = peerMappedBufferBasesGpu_,
                    .channels_ = baseMemoryChannelHandles_.get(),
                    .workspace_ = workspace_,
                    .maxSharedMemoryPerBlock_ = maxSharedMemoryPerBlock,
                    .numSms_ = numSms,
                    .deviceId_ = deviceId_,
                    .rank_ = rank_,
                    .numRanks_ = numRanks_};
  if (isHierarchical_) {
    portChannelHandles_ = mscclpp::GpuBuffer<PortChannelDeviceHandle>(portChannelHandles.size()).memory();
    mscclpp::gpuMemcpy<PortChannelDeviceHandle>(portChannelHandles_.get(), portChannelHandles.data(),
                                                portChannelHandles.size(), cudaMemcpyHostToDevice);
    const ChannelCtx portChannelCtx{portChannelHandles_.get(), numRanks_, qpsPerPeer_};
    portChannelCtx_ = mscclpp::GpuBuffer<ChannelCtx>(1).memory();
    mscclpp::gpuMemcpy<ChannelCtx>(portChannelCtx_.get(), &portChannelCtx, 1, cudaMemcpyHostToDevice);
    const int nDomains = numRanks_ / numRanksPerIpcDomain_;
    const int nConnections = nDomains - 1;
    hierarchicalDispatchScratch_ = mscclpp::detail::gpuCallocShared<int>(
        HierarchicalDispatchScratch::numInts(maxTokensPerRank_, nTokensPerChunk_, nConnections));
    const auto storage = storageLayout();
    const int maxChunksPerConnection = configCellDiv(maxTokensPerRank_, nTokensPerChunk_);
    const size_t nTotalTokenSlots = static_cast<size_t>(nConnections) * maxTokensPerRank_;
    const size_t nTotalChunkSlots = static_cast<size_t>(nConnections) * maxChunksPerConnection;
    // [nIncomingTokens: int[nConnections]][combineRemoteTokenIndices: int[maxTokensPerRank][nConnections]]
    hierarchicalCombineMetadata_ = mscclpp::detail::gpuCallocShared<int>(nConnections + nTotalTokenSlots);
    hierarchicalCombineRoutes_ =
        mscclpp::detail::gpuCallocShared<HierarchicalCombineRoute>(nTotalTokenSlots * numTopk_);
    hierarchicalCombineLocal_ =
        mscclpp::detail::gpuCallocShared<float>(static_cast<size_t>(maxTokensPerRank_) * hidden_);
    hierarchicalCombineChunkReady_ = mscclpp::detail::gpuCallocShared<int>(2 * nTotalChunkSlots);
    deviceContext_.hierarchicalCtx_ = {
        .portChannelCtx_ = portChannelCtx_.get(),
        .nTokensPerChunk_ = nTokensPerChunk_,
        .nDomains_ = nDomains,
        .nRanksPerDomain_ = numRanksPerIpcDomain_,
        .domainIdx_ = rank_ / numRanksPerIpcDomain_,
        .localIdx_ = rank_ % numRanksPerIpcDomain_,
        .maxTokensPerRank_ = maxTokensPerRank_,
        .dispatchBufferBytes_ = storage.hierarchicalDispatchBufferBytes_,
        .combineBufferBytes_ = storage.hierarchicalCombineBufferBytes_,
        .dispatchSendBuffer_ = storage.hierarchicalDispatchSendBuffer_,
        .dispatchRecvBuffer_ = storage.hierarchicalDispatchRecvBuffer_,
        .dispatchControl_ = storage.hierarchicalDispatchControl_,
        .dispatchPayloadReady_ = storage.hierarchicalDispatchPayloadReady_,
        .dispatchScratch_ = reinterpret_cast<HierarchicalDispatchScratch*>(hierarchicalDispatchScratch_.get()),
        .combineRemoteTokenIndices_ = hierarchicalCombineMetadata_.get() + nConnections,
        .nIncomingTokens_ = hierarchicalCombineMetadata_.get(),
        .combineRoutes_ = hierarchicalCombineRoutes_.get(),
        .combineLocalBuffer_ = hierarchicalCombineLocal_.get(),
        .combineSendBuffer_ = storage.hierarchicalCombineSendBuffer_,
        .combineRecvBuffer_ = storage.hierarchicalCombineRecvBuffer_,
        .combineControl_ = storage.hierarchicalCombineControl_,
        .combineChunkReady_ = hierarchicalCombineChunkReady_.get(),
        .combineChunkLoadReady_ = hierarchicalCombineChunkReady_.get() + nTotalChunkSlots,
        .combineInterDomainDtype_ = combineInterDomainDtype_};
  }
  deviceContext_.devicePtr_ = static_cast<DeviceContext*>(mscclpp::detail::gpuCalloc(sizeof(DeviceContext)));
  mscclpp::gpuMemcpy<DeviceContext>(deviceContext_.devicePtr_, &deviceContext_, 1, cudaMemcpyHostToDevice);
}

DispatchHandle MoERuntime::launchLatencyDispatch(const LatencyDispatchRequest& request) {
  auto& context = *latencyContext_;
  void* output = request.output;
  void* outputScales = request.outputScales;
  int* outputSrcInfo = request.outputSrcInfo;
  int* outputTopkIdx = request.outputTopkIdx;
  float* outputTopkWeights = request.outputTopkWeights;
  int64_t* outputLayout = request.outputLayoutRange;
  int* outputCount = request.outputCount;
  const void* input = request.input;
  const int64_t* topkIdx = request.topkIdx;
  const float* topkWeights = request.topkWeights;
  const int numTokens = request.numTokens;
  const int hidden = context.hidden_;
  const int numTopk = context.numTopk_;
  const int maxTokensPerRank = request.maxTokensPerRank;
  const int numExperts = context.numExperts_;
  const int invalidTokenExpertId = request.invalidTokenExpertId;
  const bool emitLocalExpertIds = request.emitLocalExpertIds;
  const DispatchLayout dispatchLayout = context.outputLayout_;
  const DispatchDataType dispatchDataType = request.quant.dispatchDataType;
  const float dispatchScale = request.quant.scale.first;
  const QuantConfig::InputMode inputMode = request.quant.inputMode;
  const DispatchDataType combineDataType = request.quant.combineDataType;
  const float combineScale = request.quant.scale.second.value_or(dispatchScale);
  const int numBlocks = request.numBlocks == 0 ? DefaultLatencyDispatchBlocks : request.numBlocks;
  const cudaStream_t stream = request.stream;

  EP_HOST_ASSERT(context.available_);
  EP_HOST_ASSERT(context.deviceContext_.devicePtr_ != nullptr);
  if (maxTokensPerRank <= 0 || maxTokensPerRank > context.maxTokensPerRank_ || numTokens < 0 ||
      numTokens > maxTokensPerRank) {
    EP_THROW("Latency requests require 0 <= numTokens <= maxTokensPerRank <= runtime capacity");
  }
  EP_HOST_ASSERT(invalidTokenExpertId < 0 || invalidTokenExpertId >= numExperts);
  if (emitLocalExpertIds && dispatchLayout != DispatchLayout::RANK_MAJOR) {
    EP_THROW("Local expert IDs are supported only by latency RANK_MAJOR dispatch");
  }
  EP_HOST_ASSERT(numBlocks - DispatchControlBlocks >= numRanks_ && numBlocks <= MaxDispatchBlocks);
  const bool staticFp8RankMajor =
      dispatchLayout == DispatchLayout::RANK_MAJOR && dispatchDataType == DispatchDataType::FP8_E4M3_STATIC;
  if (inputMode != QuantConfig::InputMode::PREQUANTIZED && inputMode != QuantConfig::InputMode::QUANTIZE) {
    EP_THROW("Unsupported static FP8 input mode");
  }
  if (staticFp8RankMajor) {
    if (!std::isfinite(dispatchScale) || dispatchScale <= 0.0f) {
      EP_THROW("Latency RANK_MAJOR static FP8 requires a finite positive quantization scale");
    }
    EP_HOST_ASSERT(outputScales == nullptr);
    if (inputMode == QuantConfig::InputMode::QUANTIZE) {
      EP_HOST_ASSERT(reinterpret_cast<uintptr_t>(input) % alignof(mscclpp::bf16x8) == 0);
    }
  } else if (dispatchScale != 1.0f) {
    EP_THROW("A scalar quantization scale is supported only by FP8_E4M3_STATIC");
  } else if (inputMode != QuantConfig::InputMode::PREQUANTIZED) {
    EP_THROW("Static FP8 input mode is supported only by FP8_E4M3_STATIC");
  }
  if (dispatchDataType == DispatchDataType::FP8_E4M3 && dispatchLayout == DispatchLayout::RANK_MAJOR) {
    EP_THROW("Latency RANK_MAJOR block-scaled FP8 is unsupported; use FP8_E4M3_STATIC");
  }
  if (dispatchDataType == DispatchDataType::FP8_E4M3_STATIC && dispatchLayout != DispatchLayout::RANK_MAJOR) {
    EP_THROW("FP8_E4M3_STATIC dispatch requires latency RANK_MAJOR");
  }
  if (dispatchDataType == DispatchDataType::MXFP8_E4M3 && dispatchLayout != DispatchLayout::RANK_MAJOR) {
    EP_THROW("MXFP8 dispatch requires RANK_MAJOR layout");
  }
  if (!isSupportedCombineDataType(combineDataType)) {
    EP_THROW("Combine input supports only BF16 or FP8_E4M3_STATIC");
  }
  if (combineDataType == DispatchDataType::FP8_E4M3_STATIC && !staticFp8RankMajor) {
    EP_THROW("FP8_E4M3_STATIC combine input requires matching static FP8 dispatch");
  }
  if (combineDataType == DispatchDataType::FP8_E4M3_STATIC) {
    if (!std::isfinite(combineScale) || combineScale <= 0.0f || !std::isfinite(1.0f / combineScale)) {
      EP_THROW("Static FP8 combine requires a finite positive quantization scale with a finite reciprocal");
    }
  } else if (request.quant.scale.second.has_value()) {
    EP_THROW("A combine scale is supported only by FP8_E4M3_STATIC combine input");
  }

  const Workload workload{.numTokens_ = numTokens,
                          .hidden_ = hidden,
                          .numTopk_ = numTopk,
                          .numExperts_ = numExperts,
                          .invalidTokenExpertId_ = invalidTokenExpertId,
                          .maxTokensPerRank_ = maxTokensPerRank,
                          .outputLayout_ = dispatchLayout,
                          .dispatchDataType_ = dispatchDataType,
                          .combineDataType_ = combineDataType,
                          .dispatchScale_ = dispatchScale,
                          .combineScale_ = combineScale,
                          .emitLocalExpertIds_ = emitLocalExpertIds,
                          .inputMode_ = inputMode};
  const auto allocationLayout = context.storageLayout();
  EP_HOST_ASSERT(allocationLayout.totalBytes_ <= static_cast<size_t>(context.symmetricBufferBytes_));
  const size_t workspaceBytes = workspaceSize(context.numRanks_, numExperts, maxTokensPerRank, numTopk);
  EP_HOST_ASSERT(workspaceBytes <= context.workspaceBytes_);
  if (dispatchLayout == DispatchLayout::RANK_MAJOR) {
    EP_HOST_ASSERT(output == allocationLayout.dispatchOutputBuffer_);
    EP_HOST_ASSERT(outputTopkIdx == allocationLayout.rankMajorTopkIdsBuffer_);
    EP_HOST_ASSERT(outputTopkWeights == allocationLayout.rankMajorTopkWeightsBuffer_);
    if (dispatchDataType == DispatchDataType::MXFP8_E4M3) {
      EP_HOST_ASSERT(outputScales == allocationLayout.rankMajorScalesBuffer_);
      EP_HOST_ASSERT(reinterpret_cast<uintptr_t>(input) % alignof(mscclpp::bf16x8) == 0);
    }
  }
  if (context.isHierarchical_) {
    if (dispatchDataType != DispatchDataType::BF16 && dispatchDataType != DispatchDataType::FP8_E4M3_STATIC &&
        dispatchDataType != DispatchDataType::MXFP8_E4M3) {
      EP_THROW("Hierarchical latency dispatch supports BF16, FP8_E4M3_STATIC, and MXFP8_E4M3 only");
    }
    DispatchHandle handle(std::make_shared<const DispatchHandle::Impl>(latencyContext_, context.epoch_, request));
    hierarchicalDispatch(output, outputScales, outputTopkIdx, outputTopkWeights, outputCount, input, topkIdx,
                         topkWeights, workload, allocationLayout.dispatchRecvBuffer_, context.deviceContext_, numBlocks,
                         stream);
    return handle;
  }

  void* dispatchRecvBuffer = allocationLayout.dispatchRecvBuffer_;

  DispatchHandle handle(std::make_shared<const DispatchHandle::Impl>(latencyContext_, context.epoch_, request));
  if (dispatchLayout == DispatchLayout::RANK_MAJOR) {
    rankMajorDispatch(output, outputScales, outputSrcInfo, outputTopkIdx, outputTopkWeights, outputLayout, outputCount,
                      input, topkIdx, topkWeights, workload, dispatchRecvBuffer, context.deviceContext_, numBlocks,
                      stream);
  } else {
    expertMajorDispatch(output, outputScales, outputSrcInfo, outputTopkIdx, outputTopkWeights, outputLayout,
                        outputCount, input, topkIdx, topkWeights, workload, dispatchRecvBuffer, context.deviceContext_,
                        numBlocks, stream);
  }
  return handle;
}

void MoERuntime::launchLatencyCombine(const LatencyCombineRequest& request) {
  auto& context = *latencyContext_;
  if (!request.handle.impl_) {
    EP_THROW("Invalid or expired dispatch handle");
  }
  const auto& handle = *request.handle.impl_;
  const auto owner = handle.owner_.lock();
  if (!owner) {
    EP_THROW("Invalid or expired dispatch handle");
  }
  if (owner != latencyContext_) {
    EP_THROW("Dispatch handle belongs to a different runtime");
  }
  if (handle.epoch_ != context.epoch_) {
    EP_THROW("Stale dispatch handle: its dispatch has already been combined");
  }

  const auto* metadata = std::get_if<DispatchHandle::Impl::LatencyMetadata>(&handle.metadata_);
  if (metadata == nullptr) {
    EP_THROW("Dispatch handle does not contain latency metadata");
  }

  void* output = request.output;
  const void* input = request.input;
  const int64_t* topkIdx = metadata->topkIdx_;
  const float* topkWeights = request.applyRouterWeights ? metadata->topkWeights_ : nullptr;
  const int* srcInfo = metadata->srcInfo_;
  const int64_t* layoutRange = metadata->layoutRange_;
  const int numTokens = handle.numTokens_;
  const int hidden = context.hidden_;
  const int numTopk = context.numTopk_;
  const int maxTokensPerRank = handle.maxTokensPerRank_;
  const int numExperts = context.numExperts_;
  const DispatchLayout dispatchLayout = context.outputLayout_;
  const DispatchDataType dispatchDataType = handle.dispatchDataType_;
  const DispatchDataType combineDataType = handle.combineDataType_;
  const float dispatchScale = handle.scale_.first;
  const float combineScale = handle.scale_.second;
  const CombineMode mode = context.combineMode_;
  const int numBlocks = request.numBlocks == 0 ? DefaultLatencyCombineBlocks : request.numBlocks;
  const cudaStream_t stream = request.stream;

  EP_HOST_ASSERT(context.available_);
  EP_HOST_ASSERT(context.deviceContext_.devicePtr_ != nullptr);
  const Workload workload{.numTokens_ = numTokens,
                          .hidden_ = hidden,
                          .numTopk_ = numTopk,
                          .numExperts_ = numExperts,
                          .invalidTokenExpertId_ = numExperts,
                          .maxTokensPerRank_ = maxTokensPerRank,
                          .outputLayout_ = dispatchLayout,
                          .dispatchDataType_ = dispatchDataType,
                          .combineDataType_ = combineDataType,
                          .dispatchScale_ = dispatchScale,
                          .combineScale_ = combineScale,
                          .emitLocalExpertIds_ = false,
                          .applyRouterWeights_ = request.applyRouterWeights,
                          .inputMode_ = QuantConfig::InputMode::PREQUANTIZED};
  const int minCombineBlocks = dispatchLayout == DispatchLayout::RANK_MAJOR ? 2 : 1;
  EP_HOST_ASSERT(numBlocks >= minCombineBlocks && numBlocks <= MaxWorkerBlocks);

  const auto allocationLayout = context.storageLayout();
  EP_HOST_ASSERT(allocationLayout.totalBytes_ <= static_cast<size_t>(context.symmetricBufferBytes_));
  if (context.isHierarchical_) {
    EP_HOST_ASSERT(numBlocks >= context.numRanks_);
    EP_HOST_ASSERT(input == allocationLayout.combineBuffer_);
    hierarchicalCombine(output, input, topkIdx, topkWeights, workload, mode, allocationLayout.combineBuffer_,
                        allocationLayout.dispatchRecvBuffer_, context.deviceContext_, numBlocks, stream);
    ++context.epoch_;
    return;
  }

  void* combineBuffer = allocationLayout.combineBuffer_;
  void* dispatchRecvBuffer = allocationLayout.dispatchRecvBuffer_;
  if (dispatchLayout == DispatchLayout::RANK_MAJOR) EP_HOST_ASSERT(input == combineBuffer);

  if (dispatchLayout == DispatchLayout::RANK_MAJOR) {
    if (mode == CombineMode::DIRECT_SEND) {
      rankMajorDirectSendCombine(output, input, topkIdx, topkWeights, workload, combineBuffer, dispatchRecvBuffer,
                                 context.deviceContext_, numBlocks, stream);
    } else {
      EP_HOST_ASSERT(mode == CombineMode::RANK_LOCAL_REDUCE);
      rankMajorGatherReduceCombine(output, input, topkIdx, workload, combineBuffer, dispatchRecvBuffer,
                                   context.deviceContext_, numBlocks, stream);
    }
  } else if (mode == CombineMode::DIRECT_SEND) {
    expertMajorDirectSendCombine(output, input, topkIdx, topkWeights, srcInfo, layoutRange, workload, combineBuffer,
                                 dispatchRecvBuffer, context.deviceContext_, numBlocks, stream);
  } else {
    expertMajorLocalReduceCombine(output, input, topkIdx, topkWeights, srcInfo, layoutRange, workload, combineBuffer,
                                  dispatchRecvBuffer, context.deviceContext_, numBlocks, stream);
  }
  ++context.epoch_;
}

}  // namespace ep
}  // namespace mscclpp
