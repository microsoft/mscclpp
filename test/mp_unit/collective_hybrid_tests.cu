// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <mscclpp/hybrid_port_channel.hpp>
#include <string>
#include <vector>

#include "mp_unit_tests.hpp"

class CollectiveHybridTest : public CommunicatorTestBase {
 protected:
  void SetUp() override {
    // Use all available MPI ranks (scales seamlessly from 2 nodes up to 8+ nodes).
    CommunicatorTestBase::SetUp();
  }

  void TearDown() override { CommunicatorTestBase::TearDown(); }

#if defined(MSCCLPP_GPUNETIO_SDK)
  enum class CollectiveMode {
    BaselinePerPeerWait = 0,
    M6CoalescedExplicit = 1,
    M7HybridExplicit = 2,
  };

  struct CollectivePeerGroup {
    int rank = 0;
    int worldSize = 0;
    int numPeers = 0;
    std::shared_ptr<uint8_t> dataBuff;
    mscclpp::RegisteredMemory localDataMem;
    std::vector<mscclpp::RegisteredMemory> remoteDataMems;
    std::vector<std::shared_ptr<mscclpp::LL16Packet>> scratchBuffs;
    std::vector<mscclpp::RegisteredMemory> localScratchMems;
    std::vector<mscclpp::RegisteredMemory> remoteScratchMems;
    std::vector<mscclpp::HybridPortChannel> channels;
    mscclpp::GpuBuffer<mscclpp::HybridPortChannelDeviceHandle> devHandles;

    explicit CollectivePeerGroup(int nPeers) : numPeers(nPeers), devHandles(static_cast<size_t>(nPeers)) {}
  };

  std::unique_ptr<CollectivePeerGroup> setupPeerMesh(size_t dataBytes, uint64_t thresholdBytes, uint32_t numSlots,
                                                     int tagBase) {
    const int rank = communicator->bootstrap()->getRank();
    const int worldSize = communicator->bootstrap()->getNranks();
    const int numPeers = worldSize - 1;

    auto group = std::make_unique<CollectivePeerGroup>(numPeers);
    group->rank = rank;
    group->worldSize = worldSize;
    group->dataBuff = mscclpp::GpuBuffer<uint8_t>(dataBytes).memory();
    MSCCLPP_CUDATHROW(cudaMemset(group->dataBuff.get(), 0, dataBytes));
    group->localDataMem = communicator->registerMemory(group->dataBuff.get(), dataBytes, ibTransport);

    group->remoteDataMems.resize(numPeers);
    group->scratchBuffs.resize(numPeers);
    group->localScratchMems.resize(numPeers);
    group->remoteScratchMems.resize(numPeers);

    std::vector<std::shared_future<mscclpp::Connection>> connFutures(numPeers);
    std::vector<std::shared_future<mscclpp::RegisteredMemory>> remoteDataFutures(numPeers);
    std::vector<std::shared_future<mscclpp::RegisteredMemory>> remoteScratchFutures(numPeers);

    const size_t scratchBytes = mscclpp::HybridPortChannel::scratchBufferBytes(thresholdBytes, numSlots);

    for (int p = 0; p < numPeers; ++p) {
      const int peerRank = (p < rank) ? p : (p + 1);
      mscclpp::EndpointConfig cfg;
      cfg.transport = ibTransport;
      cfg.ib.gidIndex = std::stoi(gEnv->args["ib_gid_index"]);
      cfg.ib.mode = IbMode::DeviceNoAtomic;
      cfg.ib.receiveVisibility = ReceiveVisibility::Explicit;

      connFutures[p] = communicator->connect(cfg, peerRank, tagBase);
      communicator->sendMemory(group->localDataMem, peerRank, tagBase + 1);
      remoteDataFutures[p] = communicator->recvMemory(peerRank, tagBase + 1);

      if (scratchBytes > 0) {
        group->scratchBuffs[p] = mscclpp::HybridPortChannel::allocateScratchBuffer(thresholdBytes, numSlots);
        group->localScratchMems[p] =
            communicator->registerMemory(group->scratchBuffs[p].get(), scratchBytes, ibTransport);
        communicator->sendMemory(group->localScratchMems[p], peerRank, tagBase + 2);
        remoteScratchFutures[p] = communicator->recvMemory(peerRank, tagBase + 2);
      }
    }

    // Ensure cudaMemset of local data and scratch rings finishes before any peer writes.
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());

    std::vector<mscclpp::HybridPortChannelDeviceHandle> hostHandles;
    hostHandles.reserve(numPeers);
    for (int p = 0; p < numPeers; ++p) {
      const int peerRank = (p < rank) ? p : (p + 1);
      auto conn = connFutures[p].get();
      group->remoteDataMems[p] = remoteDataFutures[p].get();
      if (scratchBytes > 0) group->remoteScratchMems[p] = remoteScratchFutures[p].get();
      auto sema = communicator->buildSemaphore(conn, peerRank, tagBase + 3).get();
      group->channels.emplace_back(std::make_shared<mscclpp::PortDevice2DeviceSemaphore>(sema),
                                   group->remoteDataMems[p], group->localDataMem, group->remoteScratchMems[p],
                                   group->localScratchMems[p], thresholdBytes, numSlots);
      hostHandles.push_back(group->channels.back().deviceHandle());
    }

    MSCCLPP_CUDATHROW(cudaMemcpy(group->devHandles.data(), hostHandles.data(),
                                 numPeers * sizeof(mscclpp::HybridPortChannelDeviceHandle), cudaMemcpyHostToDevice));
    communicator->bootstrap()->barrier();
    return group;
  }

  void runAlltoAllCurvePerf(CollectiveMode mode);
  void runEpDispatchCombinePerf(CollectiveMode mode);
#endif
};

namespace {

#if defined(MSCCLPP_GPUNETIO_SDK)

__device__ __forceinline__ uint8_t collPatternByte(int srcRank, int dstRank, int iter, uint64_t byteIdx) {
  return static_cast<uint8_t>(((srcRank * 73) ^ (dstRank * 41) ^ (iter * 19) ^ static_cast<int>(byteIdx * 13 + 7)) &
                              0xff);
}

__device__ __forceinline__ uint8_t expertTransformByte(uint8_t inByte, int expertRank) {
  return static_cast<uint8_t>((inByte ^ 0x5AU) + static_cast<uint8_t>(expertRank * 11 + 3));
}

template <mscclpp::HybridReceiveMode Mode>
__global__ void kernelAlltoAllUniformVerify(mscclpp::HybridPortChannelDeviceHandle* peerChans, int rank, int worldSize,
                                            uint64_t srcBaseOffset, uint64_t dstBaseOffset, uint64_t peerStride,
                                            uint64_t perPeerBytes, int iterBase, int nIters, int* errors) {
  const int numPeers = worldSize - 1;
  uint8_t* dataBase = peerChans[0].localSrcData_;

  for (int it = 0; it < nIters; ++it) {
    const int iter = iterBase + it;
    const uint64_t iterSrcBase =
        srcBaseOffset + static_cast<uint64_t>(it & 1) * static_cast<uint64_t>(worldSize) * peerStride;
    const uint64_t iterDstBase =
        dstBaseOffset + static_cast<uint64_t>(it & 1) * static_cast<uint64_t>(worldSize) * peerStride;

    for (int dstRank = 0; dstRank < worldSize; ++dstRank) {
      uint8_t* src = dataBase + iterSrcBase + static_cast<uint64_t>(dstRank) * peerStride;
      for (uint64_t i = threadIdx.x; i < perPeerBytes; i += blockDim.x) {
        src[i] = collPatternByte(rank, dstRank, iter, i);
      }
    }
    __syncthreads();

    mscclpp::hybridAlltoAllUniformWaveBlock<Mode>(peerChans, rank, worldSize, iterSrcBase, iterDstBase, peerStride,
                                                  perPeerBytes);

    int localErr = 0;
    for (int srcRank = 0; srcRank < worldSize; ++srcRank) {
      const uint8_t* dst = dataBase + iterDstBase + static_cast<uint64_t>(srcRank) * peerStride;
      for (uint64_t i = threadIdx.x; i < perPeerBytes; i += blockDim.x) {
        if (dst[i] != collPatternByte(srcRank, rank, iter, i)) ++localErr;
      }
    }
    if (localErr != 0) atomicAdd(errors, localErr);
    __syncthreads();
  }

  const uint32_t warpId = threadIdx.x / 32U;
  const uint32_t lane = threadIdx.x % 32U;
  const uint32_t numWarps = blockDim.x / 32U;
  for (int p = static_cast<int>(warpId); p < numPeers; p += static_cast<int>(numWarps)) {
    if (lane == 0) peerChans[p].flush();
  }
}

struct EpMetadataHeader {
  uint64_t payloadBytes;
  uint64_t srcRank;
  uint64_t dstRank;
  uint64_t iter;
  uint64_t pad[4];
};
static_assert(sizeof(EpMetadataHeader) == 64, "EpMetadataHeader must be 64 bytes");

struct EpLayout {
  uint64_t metaSendOff;
  uint64_t metaRecvOff0;
  uint64_t metaRecvOff1;
  uint64_t dispSendOff;
  uint64_t dispRecvOff0;
  uint64_t dispRecvOff1;
  uint64_t combSendOff;
  uint64_t combRecvOff0;
  uint64_t combRecvOff1;
  uint64_t peerStride;
  uint64_t totalBytes;
};

inline EpLayout makeEpLayout(int worldSize, uint64_t maxPerPeerBytes) {
  const uint64_t metaStride = sizeof(EpMetadataHeader);
  const uint64_t metaRegion = static_cast<uint64_t>(worldSize) * metaStride;
  const uint64_t peerStride = ((maxPerPeerBytes + 63ULL) / 64ULL) * 64ULL;
  const uint64_t dataRegion = static_cast<uint64_t>(worldSize) * peerStride;

  EpLayout l{};
  l.peerStride = peerStride;
  l.metaSendOff = 0;
  l.metaRecvOff0 = metaRegion;
  l.metaRecvOff1 = 2ULL * metaRegion;
  uint64_t cursor = ((3ULL * metaRegion + 63ULL) / 64ULL) * 64ULL;
  l.dispSendOff = cursor;
  cursor += dataRegion;
  l.dispRecvOff0 = cursor;
  cursor += dataRegion;
  l.dispRecvOff1 = cursor;
  cursor += dataRegion;
  l.combSendOff = cursor;
  cursor += dataRegion;
  l.combRecvOff0 = cursor;
  cursor += dataRegion;
  l.combRecvOff1 = cursor;
  cursor += dataRegion;
  l.totalBytes = cursor;
  return l;
}

template <mscclpp::HybridReceiveMode Mode>
__global__ void kernelEpDispatchCombineVerify(mscclpp::HybridPortChannelDeviceHandle* peerChans, int rank,
                                              int worldSize, EpLayout layout, const uint64_t* dispSendSizes,
                                              const uint64_t* dispRecvSizes, uint64_t selfBytes, int iterBase,
                                              int nIters, int* errors) {
  const int numPeers = worldSize - 1;
  uint8_t* dataBase = peerChans[0].localSrcData_;

  // Per-peer offset arrays in shared memory (supports up to 64 peers).
  __shared__ uint64_t sDispDstOff[64];
  __shared__ uint64_t sDispSrcOff[64];
  __shared__ uint64_t sDispRecvOff[64];
  __shared__ uint64_t sCombDstOff[64];
  __shared__ uint64_t sCombSrcOff[64];
  __shared__ uint64_t sCombRecvOff[64];

  for (int it = 0; it < nIters; ++it) {
    const int iter = iterBase + it;
    const uint64_t metaRecvOff = (it & 1) ? layout.metaRecvOff1 : layout.metaRecvOff0;
    const uint64_t dispRecvBase = (it & 1) ? layout.dispRecvOff1 : layout.dispRecvOff0;
    const uint64_t combRecvBase = (it & 1) ? layout.combRecvOff1 : layout.combRecvOff0;

    // Prepare 64 B routing metadata headers for all ranks.
    if (threadIdx.x < static_cast<uint32_t>(worldSize)) {
      const int dstRank = static_cast<int>(threadIdx.x);
      uint64_t sz = selfBytes;
      if (dstRank != rank) {
        const int p = (dstRank < rank) ? dstRank : (dstRank - 1);
        sz = dispSendSizes[p];
      }
      auto* hdr = reinterpret_cast<EpMetadataHeader*>(dataBase + layout.metaSendOff) + dstRank;
      hdr->payloadBytes = sz;
      hdr->srcRank = static_cast<uint64_t>(rank);
      hdr->dstRank = static_cast<uint64_t>(dstRank);
      hdr->iter = static_cast<uint64_t>(iter);
      hdr->pad[0] = 0;
      hdr->pad[1] = 0;
      hdr->pad[2] = 0;
      hdr->pad[3] = 0;
    }

    // Prepare per-peer dispatch offsets and populate dispatch send payload.
    if (threadIdx.x < static_cast<uint32_t>(numPeers)) {
      const int p = static_cast<int>(threadIdx.x);
      const int peerRank = (p < rank) ? p : (p + 1);
      sDispDstOff[p] = dispRecvBase + static_cast<uint64_t>(rank) * layout.peerStride;
      sDispSrcOff[p] = layout.dispSendOff + static_cast<uint64_t>(peerRank) * layout.peerStride;
      sDispRecvOff[p] = dispRecvBase + static_cast<uint64_t>(peerRank) * layout.peerStride;
      sCombDstOff[p] = combRecvBase + static_cast<uint64_t>(rank) * layout.peerStride;
      sCombSrcOff[p] = layout.combSendOff + static_cast<uint64_t>(peerRank) * layout.peerStride;
      sCombRecvOff[p] = combRecvBase + static_cast<uint64_t>(peerRank) * layout.peerStride;
    }

    for (int dstRank = 0; dstRank < worldSize; ++dstRank) {
      uint64_t sz = selfBytes;
      if (dstRank != rank) {
        const int p = (dstRank < rank) ? dstRank : (dstRank - 1);
        sz = dispSendSizes[p];
      }
      uint8_t* src = dataBase + layout.dispSendOff + static_cast<uint64_t>(dstRank) * layout.peerStride;
      for (uint64_t i = threadIdx.x; i < sz; i += blockDim.x) {
        src[i] = collPatternByte(rank, dstRank, iter, i);
      }
    }
    __syncthreads();

    // Phase 1: Small 64 B metadata AlltoAll (always LL16 in M7 Hybrid: 0 RQ CQE, 0 DUMP).
    mscclpp::hybridAlltoAllUniformWaveBlock<Mode>(peerChans, rank, worldSize, layout.metaSendOff, metaRecvOff,
                                                  sizeof(EpMetadataHeader), sizeof(EpMetadataHeader));

    // Verify metadata headers from all ranks.
    if (threadIdx.x < static_cast<uint32_t>(worldSize)) {
      const int srcRank = static_cast<int>(threadIdx.x);
      uint64_t expectedSz = selfBytes;
      if (srcRank != rank) {
        const int p = (srcRank < rank) ? srcRank : (srcRank - 1);
        expectedSz = dispRecvSizes[p];
      }
      const auto* hdr = reinterpret_cast<const EpMetadataHeader*>(dataBase + metaRecvOff) + srcRank;
      if (hdr->payloadBytes != expectedSz || hdr->srcRank != static_cast<uint64_t>(srcRank) ||
          hdr->dstRank != static_cast<uint64_t>(rank) || hdr->iter != static_cast<uint64_t>(iter)) {
        atomicAdd(errors, 1);
      }
    }
    __syncthreads();

    // Phase 2: Dispatch AlltoAllv (variable per-peer token payloads, self-copy overlapped).
    uint8_t* dispSelfDst = dataBase + dispRecvBase + static_cast<uint64_t>(rank) * layout.peerStride;
    const uint8_t* dispSelfSrc = dataBase + layout.dispSendOff + static_cast<uint64_t>(rank) * layout.peerStride;
    mscclpp::hybridAlltoAllWaveBlock<Mode>(peerChans, numPeers, sDispDstOff, sDispSrcOff, dispSendSizes, sDispRecvOff,
                                           dispRecvSizes, dispSelfDst, dispSelfSrc, selfBytes);

    // Verify dispatched tokens and simulate local expert FFN transform into combine send buffer.
    int localErr = 0;
    for (int srcRank = 0; srcRank < worldSize; ++srcRank) {
      uint64_t sz = selfBytes;
      if (srcRank != rank) {
        const int p = (srcRank < rank) ? srcRank : (srcRank - 1);
        sz = dispRecvSizes[p];
      }
      const uint8_t* recvPtr = dataBase + dispRecvBase + static_cast<uint64_t>(srcRank) * layout.peerStride;
      uint8_t* combSrcPtr = dataBase + layout.combSendOff + static_cast<uint64_t>(srcRank) * layout.peerStride;
      for (uint64_t i = threadIdx.x; i < sz; i += blockDim.x) {
        const uint8_t b = recvPtr[i];
        if (b != collPatternByte(srcRank, rank, iter, i)) ++localErr;
        combSrcPtr[i] = expertTransformByte(b, rank);
      }
    }
    if (localErr != 0) atomicAdd(errors, localErr);
    __syncthreads();

    // Phase 3: Combine AlltoAllv (return transformed tokens to source ranks).
    // Note: combine send sizes == dispRecvSizes; combine recv sizes == dispSendSizes.
    uint8_t* combSelfDst = dataBase + combRecvBase + static_cast<uint64_t>(rank) * layout.peerStride;
    const uint8_t* combSelfSrc = dataBase + layout.combSendOff + static_cast<uint64_t>(rank) * layout.peerStride;
    mscclpp::hybridAlltoAllWaveBlock<Mode>(peerChans, numPeers, sCombDstOff, sCombSrcOff, dispRecvSizes, sCombRecvOff,
                                           dispSendSizes, combSelfDst, combSelfSrc, selfBytes);

    // Verify combined tokens returned from every expert rank.
    int combErr = 0;
    for (int expertRank = 0; expertRank < worldSize; ++expertRank) {
      uint64_t sz = selfBytes;
      if (expertRank != rank) {
        const int p = (expertRank < rank) ? expertRank : (expertRank - 1);
        sz = dispSendSizes[p];
      }
      const uint8_t* combDstPtr = dataBase + combRecvBase + static_cast<uint64_t>(expertRank) * layout.peerStride;
      for (uint64_t i = threadIdx.x; i < sz; i += blockDim.x) {
        const uint8_t expected = expertTransformByte(collPatternByte(rank, expertRank, iter, i), expertRank);
        if (combDstPtr[i] != expected) ++combErr;
      }
    }
    if (combErr != 0) atomicAdd(errors, combErr);
    __syncthreads();
  }

  const uint32_t warpId = threadIdx.x / 32U;
  const uint32_t lane = threadIdx.x % 32U;
  const uint32_t numWarps = blockDim.x / 32U;
  for (int p = static_cast<int>(warpId); p < numPeers; p += static_cast<int>(numWarps)) {
    if (lane == 0) peerChans[p].flush();
  }
}

template <mscclpp::HybridReceiveMode Mode>
__global__ void kernelAlltoAllUniformPerf(mscclpp::HybridPortChannelDeviceHandle* peerChans, int rank, int worldSize,
                                          uint64_t peerStride, uint64_t perPeerBytes, int nIters) {
  const int numPeers = worldSize - 1;
  const uint64_t regionBytes = static_cast<uint64_t>(worldSize) * peerStride;
  for (int it = 0; it < nIters; ++it) {
    const uint64_t dstBase = regionBytes + static_cast<uint64_t>(it & 1) * regionBytes;
    mscclpp::hybridAlltoAllUniformWaveBlock<Mode>(peerChans, rank, worldSize, /*srcBaseOffset=*/0, dstBase, peerStride,
                                                  perPeerBytes);
  }
  const uint32_t warpId = threadIdx.x / 32U;
  const uint32_t lane = threadIdx.x % 32U;
  const uint32_t numWarps = blockDim.x / 32U;
  for (int p = static_cast<int>(warpId); p < numPeers; p += static_cast<int>(numWarps)) {
    if (lane == 0) peerChans[p].flush();
  }
}

template <mscclpp::HybridReceiveMode Mode>
__global__ void kernelEpDispatchCombinePerf(mscclpp::HybridPortChannelDeviceHandle* peerChans, int rank, int worldSize,
                                            EpLayout layout, const uint64_t* dispSendSizes,
                                            const uint64_t* dispRecvSizes, uint64_t selfBytes, int nIters) {
  const int numPeers = worldSize - 1;
  uint8_t* dataBase = peerChans[0].localSrcData_;

  __shared__ uint64_t sDispDstOff[2][64];
  __shared__ uint64_t sDispSrcOff[64];
  __shared__ uint64_t sDispRecvOff[2][64];
  __shared__ uint64_t sCombDstOff[2][64];
  __shared__ uint64_t sCombSrcOff[64];
  __shared__ uint64_t sCombRecvOff[2][64];

  if (threadIdx.x < static_cast<uint32_t>(numPeers)) {
    const int p = static_cast<int>(threadIdx.x);
    const int peerRank = (p < rank) ? p : (p + 1);
    sDispSrcOff[p] = layout.dispSendOff + static_cast<uint64_t>(peerRank) * layout.peerStride;
    sCombSrcOff[p] = layout.combSendOff + static_cast<uint64_t>(peerRank) * layout.peerStride;
    for (int s = 0; s < 2; ++s) {
      const uint64_t dispRecvBase = s ? layout.dispRecvOff1 : layout.dispRecvOff0;
      const uint64_t combRecvBase = s ? layout.combRecvOff1 : layout.combRecvOff0;
      sDispDstOff[s][p] = dispRecvBase + static_cast<uint64_t>(rank) * layout.peerStride;
      sDispRecvOff[s][p] = dispRecvBase + static_cast<uint64_t>(peerRank) * layout.peerStride;
      sCombDstOff[s][p] = combRecvBase + static_cast<uint64_t>(rank) * layout.peerStride;
      sCombRecvOff[s][p] = combRecvBase + static_cast<uint64_t>(peerRank) * layout.peerStride;
    }
  }
  __syncthreads();

  for (int it = 0; it < nIters; ++it) {
    const int s = it & 1;
    const uint64_t metaRecvOff = s ? layout.metaRecvOff1 : layout.metaRecvOff0;
    const uint64_t dispRecvBase = s ? layout.dispRecvOff1 : layout.dispRecvOff0;
    const uint64_t combRecvBase = s ? layout.combRecvOff1 : layout.combRecvOff0;

    // Phase 1: 64 B Metadata AlltoAll.
    mscclpp::hybridAlltoAllUniformWaveBlock<Mode>(peerChans, rank, worldSize, layout.metaSendOff, metaRecvOff,
                                                  sizeof(EpMetadataHeader), sizeof(EpMetadataHeader));

    // Phase 2: Dispatch AlltoAllv.
    uint8_t* dispSelfDst = dataBase + dispRecvBase + static_cast<uint64_t>(rank) * layout.peerStride;
    const uint8_t* dispSelfSrc = dataBase + layout.dispSendOff + static_cast<uint64_t>(rank) * layout.peerStride;
    mscclpp::hybridAlltoAllWaveBlock<Mode>(peerChans, numPeers, sDispDstOff[s], sDispSrcOff, dispSendSizes,
                                           sDispRecvOff[s], dispRecvSizes, dispSelfDst, dispSelfSrc, selfBytes);

    // Phase 3: Combine AlltoAllv.
    uint8_t* combSelfDst = dataBase + combRecvBase + static_cast<uint64_t>(rank) * layout.peerStride;
    const uint8_t* combSelfSrc = dataBase + layout.combSendOff + static_cast<uint64_t>(rank) * layout.peerStride;
    mscclpp::hybridAlltoAllWaveBlock<Mode>(peerChans, numPeers, sCombDstOff[s], sCombSrcOff, dispRecvSizes,
                                           sCombRecvOff[s], dispSendSizes, combSelfDst, combSelfSrc, selfBytes);
  }

  const uint32_t warpId = threadIdx.x / 32U;
  const uint32_t lane = threadIdx.x % 32U;
  const uint32_t numWarps = blockDim.x / 32U;
  for (int p = static_cast<int>(warpId); p < numPeers; p += static_cast<int>(numWarps)) {
    if (lane == 0) peerChans[p].flush();
  }
}

std::string formatCollBytesLabel(uint64_t bytes) {
  if (bytes >= 1024ULL * 1024ULL) return std::to_string(bytes / (1024ULL * 1024ULL)) + " MB";
  if (bytes >= 1024ULL) return std::to_string(bytes / 1024ULL) + " KB";
  return std::to_string(bytes) + " B";
}

#endif  // defined(MSCCLPP_GPUNETIO_SDK)

}  // namespace

#if defined(MSCCLPP_GPUNETIO_SDK)

void CollectiveHybridTest::runAlltoAllCurvePerf(CollectiveMode mode) {
  if (gEnv->worldSize < 2) SKIP_TEST() << "CollectiveHybridTest requires at least 2 ranks.";
  if (gEnv->rank >= numRanksToUse) return;

  const int rank = communicator->bootstrap()->getRank();
  const int worldSize = communicator->bootstrap()->getNranks();
  const int numPeers = worldSize - 1;

  constexpr uint64_t kMaxPerPeerBytes = 4ULL * 1024ULL * 1024ULL;
  const size_t totalDataBytes = static_cast<size_t>(3ULL * static_cast<uint64_t>(worldSize) * kMaxPerPeerBytes);

  const uint64_t thresholdBytes = (mode == CollectiveMode::M7HybridExplicit)
                                      ? mscclpp::defaultPerQpLl16Threshold(static_cast<size_t>(numPeers))
                                      : 0ULL;
  const int tagBase = 1100 + static_cast<int>(mode) * 10;
  auto group = setupPeerMesh(totalDataBytes, thresholdBytes, mscclpp::kDefaultLl16RingSlots, tagBase);

  const std::vector<uint64_t> perPeerSizes = {
      64ULL,           256ULL,           1024ULL,           4ULL * 1024ULL,           16ULL * 1024ULL,
      64ULL * 1024ULL, 256ULL * 1024ULL, 1024ULL * 1024ULL, 4ULL * 1024ULL * 1024ULL,
  };

  const int blockThreads = std::max(1, std::min(numPeers, 32)) * 32;
  const std::string modeLabel =
      (mode == CollectiveMode::M7HybridExplicit
           ? "M7-Hybrid"
           : (mode == CollectiveMode::M6CoalescedExplicit ? "M6-Coalesced" : "Baseline-PerPeer")) +
      (" " + std::to_string(worldSize) + "R");

  auto launch = [&](uint64_t perPeerBytes, int iters) {
    if (mode == CollectiveMode::BaselinePerPeerWait) {
      kernelAlltoAllUniformPerf<mscclpp::HybridReceiveMode::PerPeerWait>
          <<<1, blockThreads>>>(group->devHandles.data(), rank, worldSize, kMaxPerPeerBytes, perPeerBytes, iters);
    } else {
      kernelAlltoAllUniformPerf<mscclpp::HybridReceiveMode::CoalescedWave>
          <<<1, blockThreads>>>(group->devHandles.data(), rank, worldSize, kMaxPerPeerBytes, perPeerBytes, iters);
    }
    MSCCLPP_CUDATHROW(cudaGetLastError());
  };

  for (uint64_t perPeerBytes : perPeerSizes) {
    const uint64_t remoteBytes = static_cast<uint64_t>(numPeers) * perPeerBytes;
    const int warmupIters = (remoteBytes <= 64ULL * 1024ULL)            ? 50
                            : (remoteBytes <= 1024ULL * 1024ULL)        ? 20
                            : (remoteBytes <= 8ULL * 1024ULL * 1024ULL) ? 10
                                                                        : 5;
    const int measureIters = (remoteBytes <= 64ULL * 1024ULL)            ? 500
                             : (remoteBytes <= 1024ULL * 1024ULL)        ? 200
                             : (remoteBytes <= 8ULL * 1024ULL * 1024ULL) ? 80
                                                                         : 30;

    launch(perPeerBytes, warmupIters);
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    communicator->bootstrap()->barrier();

    mscclpp::Timer timer;
    launch(perPeerBytes, measureIters);
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    const double elapsedUs = timer.elapsed();
    communicator->bootstrap()->barrier();

    if (rank == 0) {
      const double usPerIter = elapsedUs / static_cast<double>(measureIters);
      const double gbps = (static_cast<double>(remoteBytes) / usPerIter) * 1e-3;
      const std::string sz = formatCollBytesLabel(perPeerBytes) + "/peer";
      ::mscclpp::test::reportPerfResult(sz + " (" + modeLabel + ") latency", usPerIter, "us");
      ::mscclpp::test::reportPerfResult(sz + " (" + modeLabel + ") remote-bw", gbps, "GB/s");
    }
  }
}

void CollectiveHybridTest::runEpDispatchCombinePerf(CollectiveMode mode) {
  if (gEnv->worldSize < 2) SKIP_TEST() << "CollectiveHybridTest requires at least 2 ranks.";
  if (gEnv->rank >= numRanksToUse) return;

  const int rank = communicator->bootstrap()->getRank();
  const int worldSize = communicator->bootstrap()->getNranks();
  const int numPeers = worldSize - 1;
  if (numPeers > 64) SKIP_TEST() << "EP Dispatch/Combine perf kernel supports up to 64 peers.";

  constexpr uint64_t kMaxPerPeerBytes = 1024ULL * 1024ULL;
  const EpLayout layout = makeEpLayout(worldSize, kMaxPerPeerBytes);

  const uint64_t thresholdBytes = (mode == CollectiveMode::M7HybridExplicit)
                                      ? mscclpp::defaultPerQpLl16Threshold(static_cast<size_t>(numPeers))
                                      : 0ULL;
  const int tagBase = 1200 + static_cast<int>(mode) * 10;
  auto group =
      setupPeerMesh(static_cast<size_t>(layout.totalBytes), thresholdBytes, mscclpp::kDefaultLl16RingSlots, tagBase);

  const int blockThreads = std::max(1, std::min(numPeers, 32)) * 32;
  const std::string modeLabel =
      (mode == CollectiveMode::M7HybridExplicit
           ? "M7-Hybrid"
           : (mode == CollectiveMode::M6CoalescedExplicit ? "M6-Coalesced" : "Baseline-PerPeer")) +
      (" " + std::to_string(worldSize) + "R");

  struct EpCase {
    std::string label;
    bool skewed;
    uint64_t uniformBytes;
  };
  const std::vector<EpCase> cases = {
      {"256 B/peer", false, 256ULL},           {"1 KB/peer", false, 1024ULL},
      {"4 KB/peer", false, 4ULL * 1024ULL},    {"16 KB/peer", false, 16ULL * 1024ULL},
      {"64 KB/peer", false, 64ULL * 1024ULL},  {"256 KB/peer", false, 256ULL * 1024ULL},
      {"1 MB/peer", false, 1024ULL * 1024ULL}, {"Skewed-HotExpert", true, 0ULL},
  };

  mscclpp::GpuBuffer<uint64_t> devSendSizes(numPeers);
  mscclpp::GpuBuffer<uint64_t> devRecvSizes(numPeers);

  auto launch = [&](uint64_t selfBytes, int iters) {
    if (mode == CollectiveMode::BaselinePerPeerWait) {
      kernelEpDispatchCombinePerf<mscclpp::HybridReceiveMode::PerPeerWait>
          <<<1, blockThreads>>>(group->devHandles.data(), rank, worldSize, layout, devSendSizes.data(),
                                devRecvSizes.data(), selfBytes, iters);
    } else {
      kernelEpDispatchCombinePerf<mscclpp::HybridReceiveMode::CoalescedWave>
          <<<1, blockThreads>>>(group->devHandles.data(), rank, worldSize, layout, devSendSizes.data(),
                                devRecvSizes.data(), selfBytes, iters);
    }
    MSCCLPP_CUDATHROW(cudaGetLastError());
  };

  for (const auto& c : cases) {
    std::vector<uint64_t> hostSend(numPeers, c.uniformBytes);
    std::vector<uint64_t> hostRecv(numPeers, c.uniformBytes);
    uint64_t selfBytes = c.uniformBytes;

    if (c.skewed) {
      // Hot expert rank 1 receives 256 KB bulk from rank 0 (and from all ranks when worldSize > 2);
      // all other transfers are 1 KB small token payloads.
      constexpr uint64_t kHotBytes = 256ULL * 1024ULL;
      constexpr uint64_t kColdBytes = 1024ULL;
      selfBytes = kColdBytes;
      for (int p = 0; p < numPeers; ++p) {
        const int peerRank = (p < rank) ? p : (p + 1);
        hostSend[p] = (peerRank == 1) ? kHotBytes : kColdBytes;
        hostRecv[p] = (rank == 1) ? kHotBytes : kColdBytes;
      }
    }

    MSCCLPP_CUDATHROW(
        cudaMemcpy(devSendSizes.data(), hostSend.data(), numPeers * sizeof(uint64_t), cudaMemcpyHostToDevice));
    MSCCLPP_CUDATHROW(
        cudaMemcpy(devRecvSizes.data(), hostRecv.data(), numPeers * sizeof(uint64_t), cudaMemcpyHostToDevice));

    uint64_t remoteDispBytes = 0;
    for (uint64_t s : hostSend) remoteDispBytes += s;
    // Dispatch + Combine + 64B metadata per peer.
    const uint64_t totalRemoteBytes =
        2ULL * remoteDispBytes + static_cast<uint64_t>(numPeers) * sizeof(EpMetadataHeader);
    // Use a rank-invariant reference byte count so all ranks execute identical warmup/measure iterations.
    const uint64_t refTotalBytes = c.skewed
                                       ? (2ULL * (256ULL * 1024ULL + static_cast<uint64_t>(numPeers - 1) * 1024ULL))
                                       : (2ULL * static_cast<uint64_t>(numPeers) * c.uniformBytes);
    const int warmupIters = (refTotalBytes <= 128ULL * 1024ULL)           ? 40
                            : (refTotalBytes <= 2ULL * 1024ULL * 1024ULL) ? 15
                                                                          : 8;
    const int measureIters = (refTotalBytes <= 128ULL * 1024ULL)           ? 300
                             : (refTotalBytes <= 2ULL * 1024ULL * 1024ULL) ? 120
                                                                           : 40;

    launch(selfBytes, warmupIters);
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    communicator->bootstrap()->barrier();

    mscclpp::Timer timer;
    launch(selfBytes, measureIters);
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    const double elapsedUs = timer.elapsed();
    communicator->bootstrap()->barrier();

    if (rank == 0) {
      const double usPerIter = elapsedUs / static_cast<double>(measureIters);
      const double gbps = (static_cast<double>(totalRemoteBytes) / usPerIter) * 1e-3;
      ::mscclpp::test::reportPerfResult("EP " + c.label + " (" + modeLabel + ") latency", usPerIter, "us");
      ::mscclpp::test::reportPerfResult("EP " + c.label + " (" + modeLabel + ") remote-bw", gbps, "GB/s");
    }
  }
}

#endif  // defined(MSCCLPP_GPUNETIO_SDK)

TEST(CollectiveHybridTest, ReceiveModeAndThresholdScaling) {
  EXPECT_EQ(static_cast<uint32_t>(mscclpp::HybridReceiveMode::PerPeerWait), 0U);
  EXPECT_EQ(static_cast<uint32_t>(mscclpp::HybridReceiveMode::CoalescedWave), 1U);

  const int64_t envThreshold = mscclpp::env()->gpunetioLl16Threshold;
  if (envThreshold < 0) {
    // 2 nodes (1 peer) -> 32 KB; 8 nodes (7 peers) -> 16 KB / 7 = 2340 B per peer.
    EXPECT_EQ(mscclpp::defaultPerQpLl16Threshold(1), 32768ULL);
    EXPECT_EQ(mscclpp::defaultPerQpLl16Threshold(7), 16384ULL / 7ULL);
  }
}

#if defined(MSCCLPP_GPUNETIO_SDK)

TEST(CollectiveHybridTest, IbAlltoAllUniformBoundaryAndUnaligned) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->worldSize < 2) SKIP_TEST() << "CollectiveHybridTest requires at least 2 ranks.";
  if (gEnv->rank >= numRanksToUse) return;

  const int rank = communicator->bootstrap()->getRank();
  const int worldSize = communicator->bootstrap()->getNranks();
  const int numPeers = worldSize - 1;

  constexpr uint64_t kThreshold = 4096;
  constexpr uint64_t kMaxSize = 256 * 1024;
  constexpr uint64_t kPeerStride = kMaxSize + 64;
  const uint64_t regionBytes = static_cast<uint64_t>(worldSize) * kPeerStride;
  // 4 regions: [0..2)=double-buffered src, [2..4)=double-buffered dst
  const size_t totalBytes = static_cast<size_t>(4ULL * regionBytes + 64);

  const std::vector<uint64_t> sizes = {0, 1, 7, 13, 64, 1024, kThreshold - 1, kThreshold, kThreshold + 1, kMaxSize};
  const int blockThreads = std::max(1, std::min(numPeers, 32)) * 32;

  mscclpp::GpuBuffer<int> errors(1);
  MSCCLPP_CUDATHROW(cudaMemset(errors.data(), 0, sizeof(int)));

  for (CollectiveMode mode :
       {CollectiveMode::BaselinePerPeerWait, CollectiveMode::M6CoalescedExplicit, CollectiveMode::M7HybridExplicit}) {
    const uint64_t chThresh = (mode == CollectiveMode::M7HybridExplicit) ? kThreshold : 0ULL;
    auto group = setupPeerMesh(totalBytes, chThresh, /*numSlots=*/4, 1000 + static_cast<int>(mode) * 10);

    int iterBase = 0;
    for (bool unaligned : {false, true}) {
      const uint64_t srcBase = unaligned ? 3ULL : 0ULL;
      const uint64_t dstBase = 2ULL * regionBytes + (unaligned ? 5ULL : 0ULL);
      for (uint64_t sz : sizes) {
        const int nIters = (sz <= kThreshold) ? 8 : 2;
        if (mode == CollectiveMode::BaselinePerPeerWait) {
          kernelAlltoAllUniformVerify<mscclpp::HybridReceiveMode::PerPeerWait>
              <<<1, blockThreads>>>(group->devHandles.data(), rank, worldSize, srcBase, dstBase, kPeerStride, sz,
                                    iterBase, nIters, errors.data());
        } else {
          kernelAlltoAllUniformVerify<mscclpp::HybridReceiveMode::CoalescedWave>
              <<<1, blockThreads>>>(group->devHandles.data(), rank, worldSize, srcBase, dstBase, kPeerStride, sz,
                                    iterBase, nIters, errors.data());
        }
        MSCCLPP_CUDATHROW(cudaGetLastError());
        iterBase += nIters;
        MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
        communicator->bootstrap()->barrier();
      }
    }
  }

  int hostErrors = 0;
  MSCCLPP_CUDATHROW(cudaMemcpy(&hostErrors, errors.data(), sizeof(int), cudaMemcpyDeviceToHost));
  EXPECT_EQ(hostErrors, 0);
}

TEST(CollectiveHybridTest, IbEpDispatchCombineMetadataSkewedAndBulk) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->worldSize < 2) SKIP_TEST() << "CollectiveHybridTest requires at least 2 ranks.";
  if (gEnv->rank >= numRanksToUse) return;

  const int rank = communicator->bootstrap()->getRank();
  const int worldSize = communicator->bootstrap()->getNranks();
  const int numPeers = worldSize - 1;
  if (numPeers > 64) SKIP_TEST() << "EP Dispatch/Combine verify kernel supports up to 64 peers.";

  constexpr uint64_t kThreshold = 4096;
  constexpr uint64_t kMaxSize = 256 * 1024;
  const EpLayout layout = makeEpLayout(worldSize, kMaxSize);
  const int blockThreads = std::max(1, std::min(numPeers, 32)) * 32;

  mscclpp::GpuBuffer<int> errors(1);
  MSCCLPP_CUDATHROW(cudaMemset(errors.data(), 0, sizeof(int)));
  mscclpp::GpuBuffer<uint64_t> devSendSizes(numPeers);
  mscclpp::GpuBuffer<uint64_t> devRecvSizes(numPeers);

  for (CollectiveMode mode :
       {CollectiveMode::BaselinePerPeerWait, CollectiveMode::M6CoalescedExplicit, CollectiveMode::M7HybridExplicit}) {
    const uint64_t chThresh = (mode == CollectiveMode::M7HybridExplicit) ? kThreshold : 0ULL;
    auto group = setupPeerMesh(static_cast<size_t>(layout.totalBytes), chThresh, /*numSlots=*/4,
                               1050 + static_cast<int>(mode) * 10);

    // 3 regimes: (0) all small LL16, (1) all bulk M6, (2) skewed hot-expert mixed LL16 + M6 in same wave.
    int iterBase = 0;
    for (int regime = 0; regime < 3; ++regime) {
      std::vector<uint64_t> hostSend(numPeers);
      std::vector<uint64_t> hostRecv(numPeers);
      uint64_t selfBytes = 512;

      for (int p = 0; p < numPeers; ++p) {
        const int peerRank = (p < rank) ? p : (p + 1);
        auto sizeForPair = [&](int src, int dst) -> uint64_t {
          if (regime == 0) {
            return static_cast<uint64_t>(128 + ((src * 31 + dst * 17) % 1024));  // Pure LL16
          }
          if (regime == 1) {
            return static_cast<uint64_t>(kThreshold + 1024 + ((src * 97 + dst * 53) % 32768));  // Pure M6 bulk
          }
          // Skewed hot-expert mix: rank 1 is a hot expert receiving bulk tokens, others receive small tokens.
          return (dst == 1) ? (128ULL * 1024ULL + static_cast<uint64_t>(src * 13))
                            : static_cast<uint64_t>(257 + ((src * 19 + dst * 7) % 1024));
        };
        hostSend[p] = sizeForPair(rank, peerRank);
        hostRecv[p] = sizeForPair(peerRank, rank);
      }

      MSCCLPP_CUDATHROW(
          cudaMemcpy(devSendSizes.data(), hostSend.data(), numPeers * sizeof(uint64_t), cudaMemcpyHostToDevice));
      MSCCLPP_CUDATHROW(
          cudaMemcpy(devRecvSizes.data(), hostRecv.data(), numPeers * sizeof(uint64_t), cudaMemcpyHostToDevice));

      const int nIters = (regime == 0) ? 10 : 6;
      if (mode == CollectiveMode::BaselinePerPeerWait) {
        kernelEpDispatchCombineVerify<mscclpp::HybridReceiveMode::PerPeerWait>
            <<<1, blockThreads>>>(group->devHandles.data(), rank, worldSize, layout, devSendSizes.data(),
                                  devRecvSizes.data(), selfBytes, iterBase, nIters, errors.data());
      } else {
        kernelEpDispatchCombineVerify<mscclpp::HybridReceiveMode::CoalescedWave>
            <<<1, blockThreads>>>(group->devHandles.data(), rank, worldSize, layout, devSendSizes.data(),
                                  devRecvSizes.data(), selfBytes, iterBase, nIters, errors.data());
      }
      MSCCLPP_CUDATHROW(cudaGetLastError());
      iterBase += nIters;
      MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
      communicator->bootstrap()->barrier();
    }
  }

  int hostErrors = 0;
  MSCCLPP_CUDATHROW(cudaMemcpy(&hostErrors, errors.data(), sizeof(int), cudaMemcpyDeviceToHost));
  EXPECT_EQ(hostErrors, 0);
}

PERF_TEST(CollectiveHybridTest, IbAlltoAllCurveM7HybridExplicit) {
  REQUIRE_GPUNETIO_SDK;
  runAlltoAllCurvePerf(CollectiveMode::M7HybridExplicit);
}

PERF_TEST(CollectiveHybridTest, IbAlltoAllCurveM6CoalescedExplicit) {
  REQUIRE_GPUNETIO_SDK;
  runAlltoAllCurvePerf(CollectiveMode::M6CoalescedExplicit);
}

PERF_TEST(CollectiveHybridTest, IbAlltoAllCurveBaselinePerPeerWait) {
  REQUIRE_GPUNETIO_SDK;
  runAlltoAllCurvePerf(CollectiveMode::BaselinePerPeerWait);
}

PERF_TEST(CollectiveHybridTest, IbEpDispatchCombineM7HybridExplicit) {
  REQUIRE_GPUNETIO_SDK;
  runEpDispatchCombinePerf(CollectiveMode::M7HybridExplicit);
}

PERF_TEST(CollectiveHybridTest, IbEpDispatchCombineM6CoalescedExplicit) {
  REQUIRE_GPUNETIO_SDK;
  runEpDispatchCombinePerf(CollectiveMode::M6CoalescedExplicit);
}

PERF_TEST(CollectiveHybridTest, IbEpDispatchCombineBaselinePerPeerWait) {
  REQUIRE_GPUNETIO_SDK;
  runEpDispatchCombinePerf(CollectiveMode::BaselinePerPeerWait);
}

#endif  // defined(MSCCLPP_GPUNETIO_SDK)
