// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_COMMON_LATENCY_CUH_
#define MSCCLPP_EP_COMMON_LATENCY_CUH_

#include <cstdint>
#include <mscclpp/bulk_device.hpp>
#include <mscclpp/concurrency_device.hpp>
#include <mscclpp/gpu_data_types.hpp>
#include <mscclpp/memory_channel_device.hpp>

#include "common/gateway.cuh"
#include "config.hpp"
#include "device_context.hpp"
#include "device_helpers.cuh"
#include "kernels.hpp"

namespace mscclpp {
namespace ep {

constexpr int DispatchNWarps = 16;
constexpr int DispatchMinNWarpsPerGroup = 8;

MSCCLPP_HOST_DEVICE_INLINE constexpr int dispatchNWarpsPerGroup(int nTokens, int nBlocks) {
  return nTokens <= nBlocks ? DispatchNWarps
                            : (nTokens <= 2 * nBlocks ? DispatchNWarps / 2 : DispatchMinNWarpsPerGroup);
}

constexpr int DispatchMaxNWarpGroups = DispatchNWarps / DispatchMinNWarpsPerGroup;
constexpr int DispatchNThreads = DispatchNWarps * WARP_SIZE;
constexpr int DispatchMaxNRecvTmaWorkers = DispatchNWarps;
constexpr int DispatchWarpGroupBarrierBase = 1;
constexpr int DispatchSchedulerPrefixBarrier = DispatchWarpGroupBarrierBase + DispatchMaxNWarpGroups;
constexpr int DispatchSchedulerReadyBarrier = DispatchSchedulerPrefixBarrier + 1;
// Fixed logical-block flag slots shared by latency dispatch and rank-major combine.
constexpr int DispatchFlagSlots = 256;
constexpr size_t OptimizedDynamicSharedMemoryBytes = 226 * 1024;
// Static shared memory of the BlueFlame WQE slots in every kernel that posts through a Gateway. Hierarchical kernels
// carve it out of their dynamic shared-memory budget.
constexpr size_t HierarchicalWqeSlotSharedBytes =
    static_cast<size_t>(HierarchicalMaxWqeSlots) * sizeof(mscclpp::detail::GpuNetIoWqeSlot) +
    mscclpp::detail::GpuNetIoWqeSlotSkewBytes;
constexpr size_t TmaWorkerControlBytes = DispatchMaxNWarpGroups * WARP_SIZE * sizeof(int);
static_assert(DispatchNWarps % DispatchMinNWarpsPerGroup == 0);
static_assert(DispatchFlagSlots >= MaxDispatchBlocks);
static_assert(DispatchFlagSlots >= MaxWorkerBlocks);
static_assert(DispatchFlagSlots <= DispatchNThreads);
static_assert(sizeof(mscclpp::DeviceSemaphore) == sizeof(int));
static_assert(alignof(mscclpp::DeviceSemaphore) <= alignof(int));
static_assert(sizeof(mscclpp::DeviceSyncer) % sizeof(int) == 0);
static_assert(alignof(mscclpp::DeviceSyncer) <= alignof(int));

MSCCLPP_HOST_DEVICE_INLINE size_t dispatchMetadataBytes(int nRanks, int nExperts) {
  return configAlign<size_t>(static_cast<size_t>(nRanks + nExperts) * sizeof(mscclpp::LL8Packet), BufferAlignmentBytes);
}

template <DispatchDataType DataType>
struct DispatchDataTypeTraits;

template <>
struct DispatchDataTypeTraits<DispatchDataType::BF16> {
  using ElementType = Bf16;
  using ScaleType = void;
};

template <>
struct DispatchDataTypeTraits<DispatchDataType::FP8_E4M3> {
  using ElementType = Fp8E4M3;
  using ScaleType = float;
};

template <>
struct DispatchDataTypeTraits<DispatchDataType::MXFP8_E4M3> {
  using ElementType = Fp8E4M3;
  using ScaleType = uint8_t;
};

template <>
struct DispatchDataTypeTraits<DispatchDataType::FP8_E4M3_STATIC> {
  using ElementType = Fp8E4M3;
  using ScaleType = void;
};

template <DispatchDataType DataType>
using DispatchElementType = typename DispatchDataTypeTraits<DataType>::ElementType;

template <DispatchDataType DataType>
using DispatchScaleType = typename DispatchDataTypeTraits<DataType>::ScaleType;

template <DispatchDataType DataType>
using DispatchPayloadView = LatencyPayloadView<DispatchElementType<DataType>, DispatchScaleType<DataType>>;

template <DispatchDataType DataType>
MSCCLPP_HOST_DEVICE_INLINE size_t dispatchPayloadStride(int hidden, int nTopk, int scaleBlockSize) {
  return configAlign<size_t>(DispatchPayloadView<DataType>(hidden, nTopk, scaleBlockSize).numBytes_,
                             BufferAlignmentBytes);
}

struct RecvTask {
  int sourceRank_;
  int tokenBegin_;
  int tokenEnd_;
};
static_assert(sizeof(RecvTask) % sizeof(int) == 0);
static_assert(alignof(RecvTask) <= alignof(int));

struct WorkspaceView {
  uint32_t* dispatchFlags_;
  int* dispatchRankPayloadSlots_;
  int* dispatchRankPayloadCompletions_;
  mscclpp::DeviceSemaphore* dispatchLocalPayloadReady_;
  int* dispatchExpertCopiedCounts_;
  uint32_t* dispatchRankReadyFlags_;
  RecvTask* dispatchRecvTasks_;
  uint32_t* dispatchTasksReadyFlag_;
  int* dispatchNumRecvTasks_;
  uint32_t* combineRankReadyFlags_;
  mscclpp::DeviceSyncer* combineSyncer_;
  int* rankMajorSendIndices_;

  MSCCLPP_HOST_DEVICE_INLINE WorkspaceView(void* workspace, int nRanks, int nExperts) {
    auto* cursor = reinterpret_cast<int*>(workspace);
    dispatchFlags_ = reinterpret_cast<uint32_t*>(cursor);
    cursor += DispatchFlagSlots;
    dispatchRankPayloadSlots_ = cursor;
    cursor += nRanks;
    dispatchRankPayloadCompletions_ = cursor;
    cursor += nRanks;
    dispatchLocalPayloadReady_ = reinterpret_cast<mscclpp::DeviceSemaphore*>(cursor++);
    dispatchExpertCopiedCounts_ = cursor;
    cursor += nExperts;
    dispatchRankReadyFlags_ = reinterpret_cast<uint32_t*>(cursor);
    cursor += nRanks;
    dispatchRecvTasks_ = reinterpret_cast<RecvTask*>(cursor);
    cursor += static_cast<size_t>(MaxWorkerBlocks) * sizeof(RecvTask) / sizeof(int);
    dispatchTasksReadyFlag_ = reinterpret_cast<uint32_t*>(cursor++);
    dispatchNumRecvTasks_ = cursor++;
    combineRankReadyFlags_ = reinterpret_cast<uint32_t*>(cursor);
    cursor += nRanks;
    combineSyncer_ = reinterpret_cast<mscclpp::DeviceSyncer*>(cursor);
    cursor += sizeof(mscclpp::DeviceSyncer) / sizeof(int);
    rankMajorSendIndices_ = cursor;
  }

  MSCCLPP_HOST_DEVICE_INLINE static size_t numBytes(int nRanks, int nExperts, int maxTokensPerRank, int nTopk) {
    return static_cast<size_t>(DispatchFlagSlots) * sizeof(uint32_t) +  // dispatchFlags_
           static_cast<size_t>(nRanks) * sizeof(int) +                  // dispatchRankPayloadSlots_
           static_cast<size_t>(nRanks) * sizeof(int) +                  // dispatchRankPayloadCompletions_
           sizeof(mscclpp::DeviceSemaphore) +                           // dispatchLocalPayloadReady_
           static_cast<size_t>(nExperts) * sizeof(int) +                // dispatchExpertCopiedCounts_
           static_cast<size_t>(nRanks) * sizeof(uint32_t) +             // dispatchRankReadyFlags_
           static_cast<size_t>(MaxWorkerBlocks) * sizeof(RecvTask) + sizeof(uint32_t) +  // dispatchTasksReadyFlag_
           sizeof(int) +                                                                 // dispatchNumRecvTasks_
           static_cast<size_t>(nRanks) * sizeof(uint32_t) +                              // combineRankReadyFlags_
           sizeof(mscclpp::DeviceSyncer) +                                               // combineSyncer_
           static_cast<size_t>(maxTokensPerRank) * nTopk * sizeof(int);                  // rankMajorSendIndices_
  }
};

#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE uint32_t getDispatchFlag(const WorkspaceView& workspaceView) {
  return workspaceView.dispatchFlags_[static_cast<int>(blockIdx.x)];
}

MSCCLPP_DEVICE_INLINE void updateDispatchFlag(WorkspaceView& workspaceView, uint32_t flag) {
  // Every thread snapshots its block's slot before reaching this barrier, so
  // thread 0 cannot publish the next value while a late warp is still loading.
  __syncthreads();

  const int block = static_cast<int>(blockIdx.x);
  const int thread = static_cast<int>(threadIdx.x);
  if (thread == 0) {
    workspaceView.dispatchFlags_[block] = flag;
  }
  if (block == 0 && thread >= static_cast<int>(gridDim.x) && thread < DispatchFlagSlots) {
    workspaceView.dispatchFlags_[thread] = flag;
  }
}
#endif  // defined(MSCCLPP_DEVICE_COMPILE)

MSCCLPP_HOST_DEVICE_INLINE size_t workspaceBytes(int nRanks, int nExperts, int maxTokensPerRank, int nTopk) {
  return WorkspaceView::numBytes(nRanks, nExperts, maxTokensPerRank, nTopk);
}

MSCCLPP_HOST_DEVICE_INLINE int dispatchSharedSendSlots(int nRanks) {
  constexpr int NSendSlots = DispatchMaxNWarpGroups * WARP_SIZE;
  return nRanks > NSendSlots ? nRanks : NSendSlots;
}

MSCCLPP_HOST_DEVICE_INLINE constexpr size_t dispatchSharedControlBytes(int nRanks, bool hierarchical = false) {
  constexpr int NSendSlots = DispatchMaxNWarpGroups * WARP_SIZE;
  // Hierarchical dispatch appends per-connection remote token counts after the per-rank counts. Its producers also
  // reuse the region before receiving, as per-group scratch for each token's remote indices.
  constexpr int NProduceScratchSlots = HierarchicalMaxProduceGroups * HierarchicalMaxRemoteDomains;
  const int counts = nRanks + (hierarchical ? HierarchicalMaxRemoteDomains : 0);
  int nSlots = counts > NSendSlots ? counts : NSendSlots;
  if (hierarchical && nSlots < NProduceScratchSlots) nSlots = NProduceScratchSlots;
  return configAlign<size_t>(static_cast<size_t>(nSlots) * sizeof(int), BufferAlignmentBytes);
}

template <int Hidden, DispatchDataType DataType, int ScaleBlockSize>
MSCCLPP_HOST_DEVICE_INLINE size_t dispatchSendTmaBytes(int nTopk) {
  return DispatchMaxNWarpGroups *
         (dispatchPayloadStride<DataType>(Hidden, nTopk, ScaleBlockSize) + sizeof(mscclpp::BulkBarrier));
}

template <int Hidden, typename ElementType, int MaxWorkers>
MSCCLPP_HOST_DEVICE_INLINE constexpr int tmaWorkerCount() {
  static_assert(Hidden % 128 == 0);
  constexpr size_t workerBytes = static_cast<size_t>(Hidden) * sizeof(ElementType) + sizeof(mscclpp::BulkBarrier);
  constexpr int nWorkers = static_cast<int>((OptimizedDynamicSharedMemoryBytes - TmaWorkerControlBytes) / workerBytes);
  return nWorkers < MaxWorkers ? nWorkers : MaxWorkers;
}

template <int Hidden, DispatchDataType DataType>
MSCCLPP_HOST_DEVICE_INLINE size_t dispatchRecvTmaBytes() {
  using ElementType = DispatchElementType<DataType>;
  constexpr int NWorkers = tmaWorkerCount<Hidden, ElementType, DispatchMaxNRecvTmaWorkers>();
  constexpr size_t tileBytes = static_cast<size_t>(Hidden) * sizeof(ElementType);
  return static_cast<size_t>(NWorkers) * (tileBytes + sizeof(mscclpp::BulkBarrier));
}

template <int Hidden, DispatchDataType DataType>
MSCCLPP_HOST_DEVICE_INLINE constexpr int hierarchicalForwardWarps() {
  static_assert(Hidden % 128 == 0);
  constexpr size_t HiddenBytes = static_cast<size_t>(Hidden) * sizeof(DispatchElementType<DataType>);
  constexpr size_t ScaleBytes = DataType == DispatchDataType::MXFP8_E4M3 ? Hidden / 32 : 0;
  // The BlueFlame WQE slots plus 1 KiB for the kernel's other static shared arrays.
  constexpr size_t StaticSharedHeadroomBytes = HierarchicalWqeSlotSharedBytes + 1024;
  constexpr size_t AvailableBytes = OptimizedDynamicSharedMemoryBytes - StaticSharedHeadroomBytes -
                                    dispatchSharedControlBytes(MaxNumRanks, /*hierarchical=*/true);
  constexpr int MaxSlots = static_cast<int>(AvailableBytes / sizeof(WarpForwardWorkspace<HiddenBytes, ScaleBytes>));
  static_assert(MaxSlots >= 1);
  return MaxSlots < DispatchNWarps ? MaxSlots : DispatchNWarps;
}

template <int Hidden, DispatchDataType DataType>
MSCCLPP_HOST_DEVICE_INLINE constexpr int hierarchicalMaxProduceGroups() {
  constexpr int NSlots = hierarchicalForwardWarps<Hidden, DataType>();
  int nGroups = HierarchicalMaxProduceGroups;
  while (nGroups > 1 && (nGroups > NSlots || DispatchNWarps % nGroups != 0)) {
    nGroups /= 2;
  }
  return nGroups;
}

template <int Hidden, DispatchDataType DataType>
MSCCLPP_HOST_DEVICE_INLINE constexpr size_t hierarchicalDispatchTmaBytes() {
  static_assert(Hidden % 128 == 0);
  constexpr size_t HiddenBytes = static_cast<size_t>(Hidden) * sizeof(DispatchElementType<DataType>);
  constexpr size_t ScaleBytes = DataType == DispatchDataType::MXFP8_E4M3 ? Hidden / 32 : 0;
  return static_cast<size_t>(hierarchicalForwardWarps<Hidden, DataType>()) *
         sizeof(WarpForwardWorkspace<HiddenBytes, ScaleBytes>);
}

template <int Hidden, DispatchDataType DataType, int ScaleBlockSize, bool Hierarchical = false>
MSCCLPP_HOST_DEVICE_INLINE size_t dispatchSharedBytes(int nRanks, int nExperts, int nTopk) {
  const size_t controlBytes = dispatchSharedControlBytes(nRanks, Hierarchical);
  const size_t sendBytes = Hierarchical ? hierarchicalDispatchTmaBytes<Hidden, DataType>()
                                        : dispatchSendTmaBytes<Hidden, DataType, ScaleBlockSize>(nTopk);
  const size_t recvBytes = Hierarchical ? 0 : dispatchRecvTmaBytes<Hidden, DataType>();
  const size_t tmaBytes = controlBytes + (sendBytes > recvBytes ? sendBytes : recvBytes);
  const size_t metadataBytes = static_cast<size_t>(nRanks + nExperts) * sizeof(int);
  return tmaBytes > metadataBytes ? tmaBytes : metadataBytes;
}

#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && MSCCLPP_BULK_AVAILABLE

// Dispatch gateway of connection @p connIdx: sends compact tokens from this rank's send buffer to the connection's rail
// peer and forwards the tokens that the rail peer sends to this rank within this domain.
MSCCLPP_DEVICE_INLINE Gateway makeDispatchGateway(const TransportView& transport, const HierarchicalDeviceContext& ctx,
                                                  int connIdx, size_t tokenBytes) {
  EP_DEVICE_ASSERT(connIdx >= 0 && connIdx < ctx.nConnections());
  const int reverseConnIdx = ctx.reverseConnIdx(connIdx);
  const Gateway::Connection endpoint{
      .peerRank = ctx.connectionPeerRank(connIdx),
      .connIdx = connIdx,
      .sendBuffer = ctx.dispatchSendBuffer(connIdx),
      .recvBuffer = ctx.dispatchRecvBuffer(connIdx),
      .qpSignals = ctx.dispatchControl_[connIdx].qpSignals,
      .completionSignal = &ctx.dispatchControl_[connIdx].completionSignal,
      .remoteRecvBuffer = ctx.dispatchRecvBuffer(reverseConnIdx),
      .remoteQpSignals = ctx.dispatchControl_[reverseConnIdx].qpSignals,
      .remoteCompletionSignal = &ctx.dispatchControl_[reverseConnIdx].completionSignal,
  };
  return Gateway(transport, endpoint, ctx.nTokensPerChunk_, tokenBytes,
                 ctx.dispatchScratch_->chunkReadySignals + static_cast<size_t>(connIdx) * ctx.nChunks(), nullptr,
                 &ctx.dispatchScratch_->forwardComplete[connIdx]);
}

// Combine gateway of connection @p connIdx: sends this domain's partial sums for tokens received from the connection's
// rail peer back to it and polls the partial sums that the rail peer returns for this rank's tokens.
MSCCLPP_DEVICE_INLINE Gateway makeCombineGateway(const TransportView& transport, const HierarchicalDeviceContext& ctx,
                                                 int connIdx, size_t tokenBytes) {
  EP_DEVICE_ASSERT(connIdx >= 0 && connIdx < ctx.nConnections());
  const int reverseConnIdx = ctx.reverseConnIdx(connIdx);
  const size_t chunkOffset = static_cast<size_t>(connIdx) * ctx.nChunks();
  const Gateway::Connection endpoint{
      .peerRank = ctx.connectionPeerRank(connIdx),
      .connIdx = connIdx,
      .sendBuffer = ctx.combineSendBuffer(connIdx),
      .recvBuffer = ctx.combineRecvBuffer(connIdx),
      .qpSignals = ctx.combineControl_[connIdx].qpSignals,
      .remoteRecvBuffer = ctx.combineRecvBuffer(reverseConnIdx),
      .remoteQpSignals = ctx.combineControl_[reverseConnIdx].qpSignals,
  };
  return Gateway(transport, endpoint, ctx.nTokensPerChunk_, tokenBytes, ctx.combineChunkReady_ + chunkOffset,
                 ctx.combineChunkLoadReady_ + chunkOffset);
}

#endif  // defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && MSCCLPP_BULK_AVAILABLE

}  // namespace ep
}  // namespace mscclpp

#endif  // MSCCLPP_EP_COMMON_LATENCY_CUH_
