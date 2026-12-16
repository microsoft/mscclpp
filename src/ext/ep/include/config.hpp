// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_CONFIG_HPP_
#define MSCCLPP_EP_CONFIG_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mscclpp/concurrency_device.hpp>
#include <mscclpp/device.hpp>
#include <mscclpp/ext/ep/types.hpp>
#include <mscclpp/gpu_data_types.hpp>
#include <mscclpp/packet_device.hpp>
#include <type_traits>

#include "codec/epcc_fused_codec.cuh"
#include "codec/epcd_fused_codec.cuh"
#include "exception.hpp"

namespace mscclpp {
namespace ep {

inline constexpr size_t BufferAlignmentBytes = 128;
inline constexpr int MaxNumTopk = 16;
inline constexpr int MaxSingleDomainRanks = 64;
inline constexpr int MaxNumRanks = 128;

inline constexpr int MaxQpsPerPeer = 4;
inline constexpr int HierarchicalMaxForwardBlocks = 16;
inline constexpr int HierarchicalMaxProduceGroups = 4;

inline constexpr bool isSupportedRanks(int numRanks, bool hierarchical = false) {
  return numRanks > 0 && numRanks <= (hierarchical ? MaxNumRanks : MaxSingleDomainRanks);
}

MSCCLPP_HOST_DEVICE_INLINE constexpr bool isHierarchical(int numRanks, int numRanksPerIpcDomain,
                                                         DispatchLayout outputLayout) {
#if (defined(MSCCLPP_USE_CUDA) || defined(MSCCLPP_DEVICE_CUDA)) && defined(USE_IBVERBS)
  return numRanksPerIpcDomain < numRanks && outputLayout == DispatchLayout::RANK_MAJOR;
#else
  (void)numRanks;
  (void)numRanksPerIpcDomain;
  (void)outputLayout;
  return false;
#endif
}

template <typename dtype_t>
MSCCLPP_HOST_DEVICE_INLINE constexpr dtype_t configCellDiv(dtype_t a, dtype_t b) {
  return (a + b - 1) / b;
}

template <typename dtype_t>
MSCCLPP_HOST_DEVICE_INLINE constexpr dtype_t configAlign(dtype_t a, dtype_t b) {
  return configCellDiv<dtype_t>(a, b) * b;
}

// Inter-domain (hierarchical) dispatch RDMA payload layout per compact remote token:
//
//   [data: ElementType[hidden]]
//   [optional scales: uint8_t[hidden / 32], padded to 16 bytes for TMA]
//   [expertIds: int[topk]]
//   [topkWeights: float[topk]]
//   [dstSlots: int[topk] (compact token index on each destination rank)]
//
// Each token payload is 128-byte aligned (BufferAlignmentBytes) for TMA bulkLoad.
struct InterDomainDispatchPayload {
  int* expertIds_;
  float* topkWeights_;
  int* dstSlots_;

  MSCCLPP_HOST_DEVICE_INLINE static constexpr size_t payloadBytes(int hidden, size_t elementBytes = sizeof(uint16_t),
                                                                  size_t scaleBytes = 0) {
    return configAlign<size_t>(static_cast<size_t>(hidden) * elementBytes + scaleBytes, 16);
  }

  MSCCLPP_HOST_DEVICE_INLINE static constexpr size_t stride(int hidden, int topk,
                                                            size_t elementBytes = sizeof(uint16_t),
                                                            size_t scaleBytes = 0) {
    const size_t metadataBytes = static_cast<size_t>(topk) * (sizeof(int) + sizeof(float) + sizeof(int));
    return configAlign<size_t>(payloadBytes(hidden, elementBytes, scaleBytes) + metadataBytes, BufferAlignmentBytes);
  }

  MSCCLPP_HOST_DEVICE_INLINE InterDomainDispatchPayload(void* token, int hidden, int topk,
                                                        size_t elementBytes = sizeof(uint16_t), size_t scaleBytes = 0)
      : expertIds_(
            reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(token) + payloadBytes(hidden, elementBytes, scaleBytes))),
        topkWeights_(reinterpret_cast<float*>(expertIds_ + topk)),
        dstSlots_(reinterpret_cast<int*>(topkWeights_ + topk)) {}
};

// Per-(token, topk) cached routing metadata written by hierarchical dispatch and read by hierarchical combine.
struct HierarchicalCombineRoute {
  int expertIdx;
  int dstSlot;
  float weight;
};

struct alignas(BufferAlignmentBytes) InterDomainDispatchHeader {
  mscclpp::LL8Packet nRemoteTokens;
  mscclpp::LL8Packet nTokensPerRank[MaxNumRanks];

  MSCCLPP_HOST_DEVICE_INLINE mscclpp::LL8Packet* packets() { return &nRemoteTokens; }
  MSCCLPP_HOST_DEVICE_INLINE const mscclpp::LL8Packet* packets() const { return &nRemoteTokens; }

  MSCCLPP_HOST_DEVICE_INLINE static constexpr size_t nPackets(int nRanks) { return static_cast<size_t>(1 + nRanks); }
};
static_assert(offsetof(InterDomainDispatchHeader, nTokensPerRank) == sizeof(mscclpp::LL8Packet));

struct HierarchicalDispatchScratch {
  int nRemoteTokens;
  int nExpectedCombineRecvTokens;
  int nCompletedProducers;
  int nCompletedForwarders;
  int nCompletedCombineFinalizers;
  int nCompletedCombineExpertReads;
  uint32_t combineAllPeersReadyFlag;
  uint32_t combineSendBufFlushedFlag;
  uint32_t combineRdmaPostedFlag;
  int forwardComplete;
  int combineQpReady[MaxQpsPerPeer];
  int combineQpSubReady[MaxQpsPerPeer];
  int combineQpWaveReady[MaxQpsPerPeer * 4];
  uint32_t codecPayloadCursor;
  uint32_t codecSendBytes;
  uint32_t combineCodecPayloadCursor[MaxQpsPerPeer * 2];
  uint32_t combineCodecSendBytes[MaxQpsPerPeer * 2];
  int nCompletedRemotePack;
  int nCompletedDispatchStream;
  // Isolate cross-kernel spin flags onto dedicated 128-byte cache lines so 128 D#0 CTAs
  // atomically incrementing nCompletedRemotePack never false-share the L2 sector polled by D#1.
  alignas(BufferAlignmentBytes) int dispatchSendReady;
  alignas(BufferAlignmentBytes) int dispatchRemoteReady;
  alignas(BufferAlignmentBytes) int chunkReadySignals[1];

  MSCCLPP_HOST_DEVICE_INLINE static constexpr size_t numInts(int maxTokensPerRank, int nTokensPerChunk) {
    return offsetof(HierarchicalDispatchScratch, chunkReadySignals) / sizeof(int) +
           static_cast<size_t>(configCellDiv(maxTokensPerRank, nTokensPerChunk));
  }
};

constexpr int HierarchicalDispatchControlChanId = 0;

struct alignas(BufferAlignmentBytes) HierarchicalDispatchControl {
  uint64_t qpSignals[MaxQpsPerPeer];
  uint64_t completionSignal;
  uint64_t mrcReceived[MaxQpsPerPeer];
  alignas(BufferAlignmentBytes) uint32_t payloadReady[MaxNumRanks];
  InterDomainDispatchHeader sendHeader;
  InterDomainDispatchHeader recvHeader;
};

struct alignas(BufferAlignmentBytes) HierarchicalCombineControl {
  uint64_t qpSignals[MaxQpsPerPeer];
};

inline constexpr int CombineProfileRingSize = 16;
inline constexpr int CombineProfileMaxWaves = 4;
inline constexpr int CombineProfileSampledWorkers = 3;

struct CombinePhaseProfileRecord {
  // CTA 0 (gateway warp 0 + start barrier warps 1..4 + scratch reset warps 5..15)
  uint64_t gwEntry;
  uint64_t gwStartBarrierDone;
  uint64_t gwResetDone;
  uint64_t gwSwWaitReady[CombineProfileMaxWaves];
  uint64_t gwSwPosted[CombineProfileMaxWaves];
  uint64_t gwSwRecvDone[CombineProfileMaxWaves];
  uint64_t gwDone;
  // Sampled worker CTAs: 0 = worker 0 (CTA 1), 1 = mid worker, 2 = last worker
  uint64_t wEntry[CombineProfileSampledWorkers];
  uint64_t wPhase1Done[CombineProfileSampledWorkers];
  uint64_t wPhase2Done[CombineProfileSampledWorkers];
  uint64_t wEarlyRelDone[CombineProfileSampledWorkers];
  uint64_t wRdmaWaitDone[CombineProfileSampledWorkers];
  uint64_t wFinalizeDone[CombineProfileSampledWorkers];
  // Last finalizer CTA (end-of-Combine IPC wait + flush)
  uint64_t endLastEntry;
  uint64_t endIpcWaitDone;
  uint64_t endFlushDone;
  uint64_t endDone;
  int32_t subWaves;
  int32_t activeSendTokens;
  int32_t activeRecvTokens;
  int32_t numLocalTokens;
};

struct CombinePhaseProfileRing {
  uint32_t writeCount;
  CombinePhaseProfileRecord records[CombineProfileRingSize];
};

using Bf16 = typename mscclpp::bf16x2::ElementType;
using Fp8E4M3 = typename mscclpp::f8_e4m3x2::ElementType;

MSCCLPP_HOST_DEVICE_INLINE constexpr int dispatchElementBytes(DispatchDataType dispatchDataType) {
  return dispatchDataType == DispatchDataType::BF16 ? static_cast<int>(sizeof(Bf16))
                                                    : static_cast<int>(sizeof(Fp8E4M3));
}

MSCCLPP_HOST_DEVICE_INLINE constexpr int dispatchElementsPerScale(DispatchDataType dispatchDataType) {
  return dispatchDataType == DispatchDataType::MXFP8_E4M3 ? 32
         : dispatchDataType == DispatchDataType::FP8_E4M3 ? 128
                                                          : 0;
}

MSCCLPP_HOST_DEVICE_INLINE constexpr int dispatchNumScales(DispatchDataType dispatchDataType, int hidden) {
  const int blockSize = dispatchElementsPerScale(dispatchDataType);
  return blockSize == 0 ? 0 : hidden / blockSize;
}

MSCCLPP_HOST_DEVICE_INLINE constexpr bool isSupportedDispatchDataType(DispatchDataType dataType) {
  return dataType == DispatchDataType::BF16 || dataType == DispatchDataType::FP8_E4M3 ||
         dataType == DispatchDataType::MXFP8_E4M3 || dataType == DispatchDataType::FP8_E4M3_STATIC;
}

MSCCLPP_HOST_DEVICE_INLINE constexpr bool isSupportedCombineDataType(DispatchDataType dataType) {
  return dataType == DispatchDataType::BF16 || dataType == DispatchDataType::FP8_E4M3_STATIC;
}

// Latency rank-deduplicated dispatch payload layout:
//
//   [data: DataType[hidden]]
//   [optional scales: ScaleType[hidden / format scale block size]]
//   [topKIndices: int[topK]]
//   [topKValues: float[topK]]
//   [srcTokenGlobalIdx: int]
//
// The payload is 32-byte aligned as a whole.
template <typename DataType, typename ScaleType = void>
struct LatencyPayloadView {
  static constexpr bool HasScales = !std::is_void_v<ScaleType>;

  int topK_;
  size_t scaleOffset_;
  size_t metadataOffset_;
  size_t numBytes_;

  MSCCLPP_HOST_DEVICE_INLINE static int numScales([[maybe_unused]] int hidden, [[maybe_unused]] int scaleBlockSize) {
    if constexpr (HasScales) {
      return hidden / scaleBlockSize;
    }
    return 0;
  }

  MSCCLPP_HOST_DEVICE_INLINE static size_t hiddenBytes(int hidden) {
    return static_cast<size_t>(hidden) * sizeof(DataType);
  }

  MSCCLPP_HOST_DEVICE_INLINE static size_t scaleOffset(int hidden) {
    if constexpr (HasScales) {
      return configAlign<size_t>(hiddenBytes(hidden), alignof(ScaleType));
    }
    return 0;
  }

  MSCCLPP_HOST_DEVICE_INLINE static size_t scaleBytes([[maybe_unused]] int hidden,
                                                      [[maybe_unused]] int scaleBlockSize) {
    if constexpr (HasScales) {
      return static_cast<size_t>(numScales(hidden, scaleBlockSize)) * sizeof(ScaleType);
    }
    return 0;
  }

  MSCCLPP_HOST_DEVICE_INLINE static size_t metadataOffset(int hidden, int scaleBlockSize) {
    if constexpr (HasScales) {
      return configAlign<size_t>(scaleOffset(hidden) + scaleBytes(hidden, scaleBlockSize), alignof(int));
    }
    return configAlign<size_t>(hiddenBytes(hidden), alignof(int));
  }

  MSCCLPP_HOST_DEVICE_INLINE static size_t metadataBytes(int topK) {
    return static_cast<size_t>(topK) * sizeof(int) + static_cast<size_t>(topK) * sizeof(float) + sizeof(int);
  }

  MSCCLPP_HOST_DEVICE_INLINE static size_t numBytes(int hidden, int topK, int scaleBlockSize) {
    return configAlign<size_t>(metadataOffset(hidden, scaleBlockSize) + metadataBytes(topK), 32);
  }

  MSCCLPP_HOST_DEVICE_INLINE LatencyPayloadView(int hidden, int topK, int scaleBlockSize = (HasScales ? 128 : 0))
      : topK_(topK),
        scaleOffset_(scaleOffset(hidden)),
        metadataOffset_(metadataOffset(hidden, scaleBlockSize)),
        numBytes_(numBytes(hidden, topK, scaleBlockSize)) {}

  template <typename T>
  MSCCLPP_HOST_DEVICE_INLINE T* data(void* base) const {
    return reinterpret_cast<T*>(base);
  }

  MSCCLPP_HOST_DEVICE_INLINE ScaleType* scaleFactors(void* base) const {
    static_assert(HasScales, "Payload has no scale factors");
    return reinterpret_cast<ScaleType*>(reinterpret_cast<uint8_t*>(base) + scaleOffset_);
  }

  MSCCLPP_HOST_DEVICE_INLINE const ScaleType* scaleFactors(const void* base) const {
    static_assert(HasScales, "Payload has no scale factors");
    return reinterpret_cast<const ScaleType*>(reinterpret_cast<const uint8_t*>(base) + scaleOffset_);
  }

  MSCCLPP_HOST_DEVICE_INLINE int* topKIndices(void* base) const {
    return reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(base) + metadataOffset_);
  }

  MSCCLPP_HOST_DEVICE_INLINE const int* topKIndices(const void* base) const {
    return reinterpret_cast<const int*>(reinterpret_cast<const uint8_t*>(base) + metadataOffset_);
  }

  MSCCLPP_HOST_DEVICE_INLINE float* topKValues(void* base) const {
    return reinterpret_cast<float*>(topKIndices(base) + topK_);
  }

  MSCCLPP_HOST_DEVICE_INLINE const float* topKValues(const void* base) const {
    return reinterpret_cast<const float*>(topKIndices(base) + topK_);
  }

  MSCCLPP_HOST_DEVICE_INLINE int* srcTokenGlobalIdx(void* base) const {
    return reinterpret_cast<int*>(topKValues(base) + topK_);
  }

  MSCCLPP_HOST_DEVICE_INLINE const int* srcTokenGlobalIdx(const void* base) const {
    return reinterpret_cast<const int*>(topKValues(base) + topK_);
  }
};

MSCCLPP_HOST_DEVICE_INLINE size_t rankMajorTopkIdsOffset(int numRanks, int numExperts) {
  return configAlign<size_t>(static_cast<size_t>(numRanks + numExperts) * sizeof(uint64_t), BufferAlignmentBytes);
}

MSCCLPP_HOST_DEVICE_INLINE size_t rankMajorTopkWeightsOffset(int numRanks, int numExperts, int maxTokensPerRank,
                                                             int numTopk) {
  const size_t numEntries = static_cast<size_t>(numRanks) * maxTokensPerRank * numTopk;
  return configAlign<size_t>(rankMajorTopkIdsOffset(numRanks, numExperts) + numEntries * sizeof(int),
                             BufferAlignmentBytes);
}

MSCCLPP_HOST_DEVICE_INLINE size_t rankMajorTokenOffset(int numRanks, int numExperts, int maxTokensPerRank,
                                                       int numTopk) {
  const size_t numEntries = static_cast<size_t>(numRanks) * maxTokensPerRank * numTopk;
  return configAlign<size_t>(
      rankMajorTopkWeightsOffset(numRanks, numExperts, maxTokensPerRank, numTopk) + numEntries * sizeof(float), 128);
}

struct LatencyStorageLayout {
  size_t totalBytes_;
  size_t hierarchicalDispatchBufferBytes_ = 0;
  size_t hierarchicalCombineBufferBytes_ = 0;
  void* hierarchicalDispatchSendBuffer_ = nullptr;
  void* hierarchicalDispatchRecvBuffer_ = nullptr;
  HierarchicalDispatchControl* hierarchicalDispatchControl_ = nullptr;
  void* hierarchicalCombineSendBuffer_ = nullptr;
  void* hierarchicalCombineRecvBuffer_ = nullptr;
  HierarchicalCombineControl* hierarchicalCombineControl_ = nullptr;
  void* dispatchRecvBuffer_ = nullptr;
  // Rank-major expert input or expert-major receive staging.
  void* combineBuffer_ = nullptr;
  void* rankMajorTopkIdsBuffer_ = nullptr;
  void* rankMajorTopkWeightsBuffer_ = nullptr;
  void* rankMajorScalesBuffer_ = nullptr;
  void* dispatchOutputBuffer_ = nullptr;

  LatencyStorageLayout(void* symmetricBuffer, int maxTokensPerRank, int hidden, int numRanks, int numRanksPerIpcDomain,
                       int numExperts, int numTopk, DispatchLayout outputLayout, CombineMode combineMode,
                       mscclpp::DataType combineInterDomainDtype = mscclpp::DataType::FLOAT32,
                       bool enableDispatchCodec = false, bool enableCombineCodec = false,
                       int qpsPerPeer = MaxQpsPerPeer) {
    const bool hierarchical = isHierarchical(numRanks, numRanksPerIpcDomain, outputLayout);
    const bool rankMajor = outputLayout == DispatchLayout::RANK_MAJOR;
    const bool rankMajorDirectSend = rankMajor && combineMode == CombineMode::DIRECT_SEND;
    const bool rankMajorLocalReduce = rankMajor && combineMode == CombineMode::RANK_LOCAL_REDUCE;
    const LatencyPayloadView<Bf16> bf16Payload(hidden, numTopk);
    const LatencyPayloadView<Fp8E4M3, float> fp8Payload128(hidden, numTopk, 128);
    const size_t dispatchMetadataBytes =
        configAlign<size_t>(static_cast<size_t>(numRanks + numExperts) * sizeof(uint64_t), BufferAlignmentBytes);
    const size_t dispatchPayloadStride =
        configAlign<size_t>(std::max(bf16Payload.numBytes_, fp8Payload128.numBytes_), BufferAlignmentBytes);
    const size_t dispatchBufferBytes =
        dispatchMetadataBytes + static_cast<size_t>(numRanks) * maxTokensPerRank * dispatchPayloadStride;
    const size_t rankMajorTokenOffsetBytes = rankMajorTokenOffset(numRanks, numExperts, maxTokensPerRank, numTopk);
    const size_t rankMajorDispatchOutputBytes =
        static_cast<size_t>(numRanks) * maxTokensPerRank * hidden * sizeof(Bf16);
    const size_t rankMajorScalesOffset =
        configAlign<size_t>(rankMajorTokenOffsetBytes + rankMajorDispatchOutputBytes, BufferAlignmentBytes);
    const size_t rankMajorScalesBytes =
        static_cast<size_t>(numRanks) * maxTokensPerRank * dispatchNumScales(DispatchDataType::MXFP8_E4M3, hidden);
    const size_t rankMajorDirectSendCombineInputBytes = rankMajorDispatchOutputBytes * numTopk;
    const size_t expertMajorDispatchOutputBytes =
        static_cast<size_t>(numExperts) * maxTokensPerRank * hidden * sizeof(Bf16);
    const size_t rankLocalReduceCombineRecvBytes =
        static_cast<size_t>(numRanks) * maxTokensPerRank * hidden * sizeof(Bf16);
    const size_t rankMajorDispatchBufferBytes = rankMajorScalesOffset + (rankMajor ? rankMajorScalesBytes : 0);
    const size_t dispatchOutputBytes = rankMajor ? rankMajorDispatchOutputBytes : expertMajorDispatchOutputBytes;
    const size_t dispatchRecvBufferBytes =
        std::max({dispatchBufferBytes, rankMajorDispatchBufferBytes, dispatchOutputBytes});
    const size_t combineBufferBytes = rankMajorDirectSend    ? rankMajorDirectSendCombineInputBytes
                                      : rankMajorLocalReduce ? rankMajorDispatchOutputBytes
                                      : combineMode == CombineMode::RANK_LOCAL_REDUCE ? rankLocalReduceCombineRecvBytes
                                                                                      : expertMajorDispatchOutputBytes;
    const size_t alignedDispatchRecvBufferBytes = configAlign<size_t>(dispatchRecvBufferBytes, BufferAlignmentBytes);
    const size_t alignedCombineBufferBytes = configAlign<size_t>(combineBufferBytes, BufferAlignmentBytes);
    totalBytes_ = alignedDispatchRecvBufferBytes + alignedCombineBufferBytes +
                  (rankMajor ? 0 : configAlign<size_t>(dispatchOutputBytes, BufferAlignmentBytes));

    const size_t hierarchicalDispatchOffset = totalBytes_;
    size_t hierarchicalDispatchBytes =
        hierarchical ? static_cast<size_t>(maxTokensPerRank) * InterDomainDispatchPayload::stride(hidden, numTopk) : 0;
    if (hierarchical && enableDispatchCodec) {
      const size_t codecMaxBytes = configAlign<size_t>(
          codec::epcdFusedMaxFrameBytes(static_cast<uint32_t>(maxTokensPerRank), static_cast<uint32_t>(hidden),
                                        static_cast<uint32_t>(numTopk), static_cast<uint32_t>(numRanks)),
          BufferAlignmentBytes);
      if (codecMaxBytes > hierarchicalDispatchBytes) hierarchicalDispatchBytes = codecMaxBytes;
    }
    hierarchicalDispatchBufferBytes_ = hierarchicalDispatchBytes;
    if (hierarchical) totalBytes_ += 2 * hierarchicalDispatchBytes + sizeof(HierarchicalDispatchControl);
    const size_t hierarchicalCombineOffset = totalBytes_;
    const size_t hierarchicalCombineElemBytes =
        combineInterDomainDtype == mscclpp::DataType::BFLOAT16 ? sizeof(Bf16) : sizeof(float);
    size_t hierarchicalCombineBytes =
        hierarchical
            ? configAlign<size_t>(static_cast<size_t>(maxTokensPerRank) * hidden * hierarchicalCombineElemBytes,
                                  BufferAlignmentBytes)
            : 0;
    if (hierarchical && enableCombineCodec) {
      const uint32_t codecQps = static_cast<uint32_t>(qpsPerPeer > 0 ? qpsPerPeer : 1);
      const size_t combineCodecMaxBytes =
          configAlign<size_t>(codec::epccFusedTotalSubFrameBufferBytes(static_cast<uint32_t>(maxTokensPerRank),
                                                                       static_cast<uint32_t>(hidden), codecQps, 2u,
                                                                       static_cast<uint32_t>(BufferAlignmentBytes)),
                              BufferAlignmentBytes);
      if (combineCodecMaxBytes > hierarchicalCombineBytes) hierarchicalCombineBytes = combineCodecMaxBytes;
    }
    hierarchicalCombineBufferBytes_ = hierarchicalCombineBytes;
    if (hierarchical) totalBytes_ += 2 * hierarchicalCombineBytes + sizeof(HierarchicalCombineControl);

    if (symmetricBuffer != nullptr) {
      auto* base = reinterpret_cast<uint8_t*>(symmetricBuffer);
      dispatchRecvBuffer_ = base;
      rankMajorTopkIdsBuffer_ = base + rankMajorTopkIdsOffset(numRanks, numExperts);
      rankMajorTopkWeightsBuffer_ = base + rankMajorTopkWeightsOffset(numRanks, numExperts, maxTokensPerRank, numTopk);
      rankMajorScalesBuffer_ = rankMajor ? base + rankMajorScalesOffset : nullptr;
      dispatchOutputBuffer_ = rankMajor ? base + rankMajorTokenOffsetBytes
                                        : base + alignedDispatchRecvBufferBytes + alignedCombineBufferBytes;
      combineBuffer_ = base + alignedDispatchRecvBufferBytes;
      if (hierarchical) {
        hierarchicalDispatchSendBuffer_ = base + hierarchicalDispatchOffset;
        hierarchicalDispatchRecvBuffer_ = base + hierarchicalDispatchOffset + hierarchicalDispatchBytes;
        hierarchicalDispatchControl_ = reinterpret_cast<HierarchicalDispatchControl*>(
            base + hierarchicalDispatchOffset + 2 * hierarchicalDispatchBytes);
        hierarchicalCombineSendBuffer_ = base + hierarchicalCombineOffset;
        hierarchicalCombineRecvBuffer_ = base + hierarchicalCombineOffset + hierarchicalCombineBytes;
        hierarchicalCombineControl_ = reinterpret_cast<HierarchicalCombineControl*>(base + hierarchicalCombineOffset +
                                                                                    2 * hierarchicalCombineBytes);
      }
    }
  }
};

inline size_t latencyStorageSize(int maxTokensPerRank, int hidden, int numRanks, int numRanksPerIpcDomain,
                                 int numExperts, int numTopk, DispatchLayout outputLayout, CombineMode combineMode,
                                 mscclpp::DataType combineInterDomainDtype = mscclpp::DataType::FLOAT32,
                                 bool enableDispatchCodec = false, bool enableCombineCodec = false,
                                 int qpsPerPeer = MaxQpsPerPeer) {
  const auto numBytes = LatencyStorageLayout(nullptr, maxTokensPerRank, hidden, numRanks, numRanksPerIpcDomain,
                                             numExperts, numTopk, outputLayout, combineMode, combineInterDomainDtype,
                                             enableDispatchCodec, enableCombineCodec, qpsPerPeer)
                            .totalBytes_;
  return configAlign<size_t>(numBytes, BufferAlignmentBytes);
}

// Peer-visible token and metadata slabs within recvBuffer_.
// TOKEN_MAJOR is compact; RANK_MAJOR reserves source-rank ranges.
// maxRows is capacity; private routing state lives in ThroughputWorkspaceLayout.
//
// TOKEN_MAJOR: one dense tensor, with no gaps between source-rank batches.
//   [dense data: DataType[numRecvTokens][hidden]]
//   [unused data capacity]
//   [topKIndices: int[maxRows][topK]]
//   [topKValues: float[maxRows][topK]]
//   [FP8 scales: float[maxRows][hidden / 128]]
struct ThroughputPayloadView {
  int topK_;
  int numScales_;
  size_t topKIndicesOffset_;
  size_t topKValuesOffset_;
  size_t scaleFactorsOffset_;
  size_t numBytes_;

  MSCCLPP_HOST_DEVICE_INLINE ThroughputPayloadView(size_t maxRows, int hidden, int topK)
      : topK_(topK),
        numScales_(dispatchNumScales(DispatchDataType::FP8_E4M3, hidden)),
        topKIndicesOffset_(
            configAlign<size_t>(maxRows * static_cast<size_t>(hidden) * sizeof(Bf16), BufferAlignmentBytes)),
        topKValuesOffset_(configAlign<size_t>(topKIndicesOffset_ + maxRows * static_cast<size_t>(topK_) * sizeof(int),
                                              BufferAlignmentBytes)),
        scaleFactorsOffset_(configAlign<size_t>(
            topKValuesOffset_ + maxRows * static_cast<size_t>(topK_) * sizeof(float), BufferAlignmentBytes)),
        numBytes_(configAlign<size_t>(scaleFactorsOffset_ + maxRows * static_cast<size_t>(numScales_) * sizeof(float),
                                      BufferAlignmentBytes)) {}

  template <typename T>
  MSCCLPP_HOST_DEVICE_INLINE T* data(void* base) const {
    return static_cast<T*>(base);
  }

  template <typename T>
  MSCCLPP_HOST_DEVICE_INLINE const T* data(const void* base) const {
    return static_cast<const T*>(base);
  }

  MSCCLPP_HOST_DEVICE_INLINE int* topKIndices(void* base, int64_t row) const {
    return reinterpret_cast<int*>(static_cast<uint8_t*>(base) + topKIndicesOffset_) + row * topK_;
  }

  MSCCLPP_HOST_DEVICE_INLINE const int* topKIndices(const void* base, int64_t row) const {
    return reinterpret_cast<const int*>(static_cast<const uint8_t*>(base) + topKIndicesOffset_) + row * topK_;
  }

  MSCCLPP_HOST_DEVICE_INLINE float* topKValues(void* base, int64_t row) const {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(base) + topKValuesOffset_) + row * topK_;
  }

  MSCCLPP_HOST_DEVICE_INLINE const float* topKValues(const void* base, int64_t row) const {
    return reinterpret_cast<const float*>(static_cast<const uint8_t*>(base) + topKValuesOffset_) + row * topK_;
  }

  MSCCLPP_HOST_DEVICE_INLINE float* scaleFactors(void* base, int64_t row) const {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(base) + scaleFactorsOffset_) + row * numScales_;
  }

  MSCCLPP_HOST_DEVICE_INLINE const float* scaleFactors(const void* base, int64_t row) const {
    return reinterpret_cast<const float*>(static_cast<const uint8_t*>(base) + scaleFactorsOffset_) + row * numScales_;
  }
};

struct ThroughputStorageLayout {
  // Peer-visible storage: count scratch, dispatch payload, and combine rows.
  ThroughputPayloadView payload_;
  size_t totalBytes_;
  void* recvBuffer_ = nullptr;
  void* combineBuffer_ = nullptr;
  int* outputTopkIdsBuffer_ = nullptr;
  float* outputTopkWeightsBuffer_ = nullptr;
  float* outputScalesBuffer_ = nullptr;

  ThroughputStorageLayout(void* symmetricBuffer, int maxTokensPerRank, int hidden, int numRanks, int numExperts,
                          int numTopk)
      : payload_(static_cast<size_t>(numRanks) * maxTokensPerRank, hidden, numTopk) {
    EP_HOST_ASSERT(isSupportedRanks(numRanks));
    EP_HOST_ASSERT(maxTokensPerRank > 0 && hidden > 0 && numExperts > 0 && numExperts % numRanks == 0);
    EP_HOST_ASSERT(numTopk > 0 && numTopk <= MaxNumTopk);

    const size_t ranks = static_cast<size_t>(numRanks);
    const size_t prefixBytes = ranks * ranks * sizeof(int);
    const size_t expertScratchBytes = static_cast<size_t>(numExperts) * sizeof(int);
    const size_t recvOffset = configAlign<size_t>(prefixBytes + expertScratchBytes, BufferAlignmentBytes);
    const size_t recvBytes = configAlign<size_t>(payload_.numBytes_, BufferAlignmentBytes);
    const size_t combineOffset = recvOffset + recvBytes;
    const size_t maxRows = ranks * static_cast<size_t>(maxTokensPerRank);
    const size_t combineBytes =
        configAlign<size_t>(maxRows * static_cast<size_t>(hidden) * sizeof(Bf16), BufferAlignmentBytes);
    totalBytes_ = combineOffset + combineBytes;
    if (symmetricBuffer != nullptr) {
      recvBuffer_ = static_cast<uint8_t*>(symmetricBuffer) + recvOffset;
      combineBuffer_ = static_cast<uint8_t*>(symmetricBuffer) + combineOffset;
      outputTopkIdsBuffer_ = payload_.topKIndices(recvBuffer_, 0);
      outputTopkWeightsBuffer_ = payload_.topKValues(recvBuffer_, 0);
      outputScalesBuffer_ = payload_.scaleFactors(recvBuffer_, 0);
    }
  }
};

struct alignas(8) ThroughputTokenRoute {
  int rank_;
  // Stable token offset within this source rank's receive range.
  int offset_;
};

// Local-only routing state produced by prepare() and consumed by dispatch/combine.
struct ThroughputWorkspaceLayout {
  size_t totalBytes_;
  // Local route counts by destination rank and global expert.
  int* numTokensPerRank_ = nullptr;
  int* numTokensPerExpert_ = nullptr;
  // This source rank's compact receive offset on each destination rank.
  int* rankOffsets_ = nullptr;
  // Distinct destination ranks and stable offsets for each local token.
  ThroughputTokenRoute* tokenRoutes_ = nullptr;
  // Active TOKEN_MAJOR rows received by this rank.
  int* numRecvTokens_ = nullptr;
  // Counts by local expert (TOKEN_MAJOR) or source rank (RANK_MAJOR).
  int* recvCounts_ = nullptr;
  // Local software grid barrier.
  mscclpp::DeviceSyncer* syncer_ = nullptr;

  ThroughputWorkspaceLayout(void* workspace, int maxTokensPerRank, int numRanks, int numExperts, int numTopk) {
    size_t offset = 0;
    auto place = [&](size_t bytes, size_t alignment) -> void* {
      offset = configAlign<size_t>(offset, alignment);
      void* ptr = workspace == nullptr ? nullptr : reinterpret_cast<uint8_t*>(workspace) + offset;
      offset += bytes;
      return ptr;
    };

    numTokensPerRank_ = static_cast<int*>(place(static_cast<size_t>(numRanks) * sizeof(int), alignof(int)));
    numTokensPerExpert_ = static_cast<int*>(place(static_cast<size_t>(numExperts) * sizeof(int), alignof(int)));
    rankOffsets_ = static_cast<int*>(place(static_cast<size_t>(numRanks) * sizeof(int), alignof(int)));
    tokenRoutes_ = static_cast<ThroughputTokenRoute*>(place(
        static_cast<size_t>(maxTokensPerRank) * numTopk * sizeof(ThroughputTokenRoute), alignof(ThroughputTokenRoute)));
    numRecvTokens_ = static_cast<int*>(place(sizeof(int), alignof(int)));
    recvCounts_ = static_cast<int*>(
        place(static_cast<size_t>(std::max(numRanks, numExperts / numRanks)) * sizeof(int), alignof(int)));
    syncer_ = static_cast<mscclpp::DeviceSyncer*>(place(sizeof(mscclpp::DeviceSyncer), alignof(mscclpp::DeviceSyncer)));
    totalBytes_ = configAlign<size_t>(offset, BufferAlignmentBytes);
  }

  MSCCLPP_HOST_DEVICE_INLINE int recvTokenIndex(const ThroughputTokenRoute& route) const {
    return route.offset_ < 0 ? -1 : rankOffsets_[route.rank_] + route.offset_;
  }
};

inline size_t throughputWorkspaceSize(int maxTokensPerRank, int numRanks, int numExperts, int numTopk) {
  return ThroughputWorkspaceLayout(nullptr, maxTokensPerRank, numRanks, numExperts, numTopk).totalBytes_;
}

}  // namespace ep
}  // namespace mscclpp

#endif  // MSCCLPP_EP_CONFIG_HPP_
