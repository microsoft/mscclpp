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

class HybridPortChannelTest : public CommunicatorTestBase {
 protected:
  void SetUp() override {
    if (gEnv->worldSize < 2) SKIP_TEST() << "HybridPortChannelTest requires at least 2 ranks.";
    setNumRanksToUse(2);
    CommunicatorTestBase::SetUp();
  }

  void TearDown() override { CommunicatorTestBase::TearDown(); }

#if defined(MSCCLPP_GPUNETIO_SDK)
  struct HybridChannelGroup {
    std::vector<std::shared_ptr<uint8_t>> dataBuffs;
    std::vector<std::shared_ptr<mscclpp::LL16Packet>> scratchBuffs;
    std::vector<mscclpp::RegisteredMemory> localDataMems;
    std::vector<mscclpp::RegisteredMemory> remoteDataMems;
    std::vector<mscclpp::RegisteredMemory> localScratchMems;
    std::vector<mscclpp::RegisteredMemory> remoteScratchMems;
    std::vector<mscclpp::HybridPortChannel> channels;
    mscclpp::GpuBuffer<mscclpp::HybridPortChannelDeviceHandle> devHandles;

    explicit HybridChannelGroup(int numQps) : devHandles(static_cast<size_t>(numQps)) {}
  };

  std::unique_ptr<HybridChannelGroup> setupHybridChannels(int numQps, size_t dataBytesPerQp, uint64_t thresholdBytes,
                                                          uint32_t numSlots, int tagBase) {
    const int peer = 1 - communicator->bootstrap()->getRank();
    auto group = std::make_unique<HybridChannelGroup>(numQps);
    group->dataBuffs.resize(numQps);
    group->scratchBuffs.resize(numQps);
    group->localDataMems.resize(numQps);
    group->remoteDataMems.resize(numQps);
    group->localScratchMems.resize(numQps);
    group->remoteScratchMems.resize(numQps);

    std::vector<std::shared_future<mscclpp::Connection>> connFutures(numQps);
    std::vector<std::shared_future<mscclpp::RegisteredMemory>> remoteDataFutures(numQps);
    std::vector<std::shared_future<mscclpp::RegisteredMemory>> remoteScratchFutures(numQps);

    const size_t scratchBytes = mscclpp::HybridPortChannel::scratchBufferBytes(thresholdBytes, numSlots);

    for (int q = 0; q < numQps; ++q) {
      group->dataBuffs[q] = mscclpp::GpuBuffer<uint8_t>(dataBytesPerQp).memory();
      MSCCLPP_CUDATHROW(cudaMemset(group->dataBuffs[q].get(), 0, dataBytesPerQp));
      group->localDataMems[q] = communicator->registerMemory(group->dataBuffs[q].get(), dataBytesPerQp, ibTransport);

      mscclpp::EndpointConfig cfg;
      cfg.transport = ibTransport;
      cfg.ib.gidIndex = std::stoi(gEnv->args["ib_gid_index"]);
      cfg.ib.mode = IbMode::DeviceNoAtomic;
      cfg.ib.receiveVisibility = ReceiveVisibility::Explicit;

      connFutures[q] = communicator->connect(cfg, peer, tagBase + q);
      communicator->sendMemory(group->localDataMems[q], peer, tagBase + numQps + q);
      remoteDataFutures[q] = communicator->recvMemory(peer, tagBase + numQps + q);

      if (scratchBytes > 0) {
        group->scratchBuffs[q] = mscclpp::HybridPortChannel::allocateScratchBuffer(thresholdBytes, numSlots);
        group->localScratchMems[q] =
            communicator->registerMemory(group->scratchBuffs[q].get(), scratchBytes, ibTransport);
        communicator->sendMemory(group->localScratchMems[q], peer, tagBase + 2 * numQps + q);
        remoteScratchFutures[q] = communicator->recvMemory(peer, tagBase + 2 * numQps + q);
      }
    }

    // Ensure cudaMemset of local scratch rings completes before peers can write into them.
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());

    std::vector<mscclpp::HybridPortChannelDeviceHandle> hostHandles;
    hostHandles.reserve(numQps);
    for (int q = 0; q < numQps; ++q) {
      auto conn = connFutures[q].get();
      group->remoteDataMems[q] = remoteDataFutures[q].get();
      if (scratchBytes > 0) group->remoteScratchMems[q] = remoteScratchFutures[q].get();
      auto sema = communicator->buildSemaphore(conn, peer, tagBase + 3 * numQps + q).get();
      group->channels.emplace_back(std::make_shared<mscclpp::PortDevice2DeviceSemaphore>(sema),
                                   group->remoteDataMems[q], group->localDataMems[q], group->remoteScratchMems[q],
                                   group->localScratchMems[q], thresholdBytes, numSlots);
      hostHandles.push_back(group->channels.back().deviceHandle());
    }

    MSCCLPP_CUDATHROW(cudaMemcpy(group->devHandles.data(), hostHandles.data(),
                                 numQps * sizeof(mscclpp::HybridPortChannelDeviceHandle), cudaMemcpyHostToDevice));
    communicator->bootstrap()->barrier();
    return group;
  }

  void runHybridCurvePerf(int numQps, bool enableLl16);
#endif
};

namespace {

#if defined(MSCCLPP_GPUNETIO_SDK)

__device__ __forceinline__ uint8_t patternByte(int senderRank, int qpIdx, int iter, uint64_t byteIdx) {
  return static_cast<uint8_t>(((senderRank * 73) ^ (qpIdx * 37) ^ (iter * 19) ^ static_cast<int>(byteIdx * 13 + 7)) &
                              0xff);
}

__global__ void kernelHybridSingleQpVerify(mscclpp::HybridPortChannelDeviceHandle* chans, uint64_t dstOffset,
                                           uint64_t srcOffset, uint64_t size, int rank, int iter, bool cooperative,
                                           int* errors) {
  auto chan = chans[0];
  const int peer = 1 - rank;
  uint8_t* src = chan.localSrcData_ + srcOffset;
  uint8_t* dst = chan.localDstData_ + dstOffset;

  for (uint64_t i = threadIdx.x; i < size; i += blockDim.x) {
    src[i] = patternByte(rank, 0, iter, i);
  }
  if (threadIdx.x == 0) {
    dst[-1] = 0xA5;
    dst[size] = 0xA5;
  }
  __syncthreads();

  if (cooperative) {
    chan.putBlock(dstOffset, srcOffset, size);
    chan.recvBlock(dstOffset, size);
  } else if (threadIdx.x == 0) {
    chan.put(dstOffset, srcOffset, size);
    chan.recv(dstOffset, size);
  }
  __syncthreads();

  int localErr = 0;
  for (uint64_t i = threadIdx.x; i < size; i += blockDim.x) {
    if (dst[i] != patternByte(peer, 0, iter, i)) ++localErr;
  }
  if (threadIdx.x == 0) {
    if (dst[-1] != 0xA5 || dst[size] != 0xA5) ++localErr;
  }
  if (localErr != 0) atomicAdd(errors, localErr);
  __syncthreads();
  if (threadIdx.x == 0) chan.flush();
}

__global__ void kernelHybridUnidirectionalStream(mscclpp::HybridPortChannelDeviceHandle* chans, int rank,
                                                 int senderRank, int numMsgs, const uint64_t* sizes, int* errors) {
  auto chan = chans[0];
  constexpr uint64_t kRecvOff = 8192;
  uint8_t* src = chan.localSrcData_;
  uint8_t* dst = chan.localDstData_ + kRecvOff;

  for (int m = 0; m < numMsgs; ++m) {
    const uint64_t size = sizes[m];
    if (rank == senderRank) {
      for (uint64_t i = threadIdx.x; i < size; i += blockDim.x) {
        src[i] = patternByte(senderRank, 0, m, i);
      }
      __syncthreads();
      chan.putBlock(kRecvOff, 0, size);
      __syncthreads();
    } else {
      chan.recvBlock(kRecvOff, size);
      int localErr = 0;
      for (uint64_t i = threadIdx.x; i < size; i += blockDim.x) {
        if (dst[i] != patternByte(senderRank, 0, m, i)) ++localErr;
      }
      if (localErr != 0) atomicAdd(errors, localErr);
      __syncthreads();
    }
  }
  if (threadIdx.x == 0) chan.flush();
}

__global__ void kernelHybridMultiQpVerify(mscclpp::HybridPortChannelDeviceHandle* chans, int numQps,
                                          const uint64_t* qpSizes, uint64_t sliceStride, int rank, int nIters,
                                          int* errors) {
  const uint32_t warpId = threadIdx.x / 32U;
  const uint32_t lane = threadIdx.x % 32U;
  if (static_cast<int>(warpId) >= numQps) return;
  auto chan = chans[warpId];
  const uint64_t size = qpSizes[warpId];
  const int peer = 1 - rank;

  for (int it = 0; it < nIters; ++it) {
    const uint64_t srcOff = static_cast<uint64_t>(it & 1) * sliceStride;
    const uint64_t dstOff = (2ULL + static_cast<uint64_t>(it & 1)) * sliceStride;
    uint8_t* src = chan.localSrcData_ + srcOff;
    uint8_t* dst = chan.localDstData_ + dstOff;
    for (uint64_t i = lane; i < size; i += 32U) {
      src[i] = patternByte(rank, static_cast<int>(warpId), it, i);
    }
    __syncwarp(0xffffffffU);

    chan.putWarp(dstOff, srcOff, size, lane, 32U, 0xffffffffU);
    const bool needsFlush = chan.recvWarpWithoutFlush(dstOff, size, lane, 32U, 0xffffffffU);
    mscclpp::completeMultiQpReceiveVisibilityBlock(chan, needsFlush, threadIdx.x == 0);

    int localErr = 0;
    for (uint64_t i = lane; i < size; i += 32U) {
      if (dst[i] != patternByte(peer, static_cast<int>(warpId), it, i)) ++localErr;
    }
    if (localErr != 0) atomicAdd(errors, localErr);
    __syncthreads();
  }
  if (lane == 0) chan.flush();
}

__global__ void kernelHybridSingleQpPerf(mscclpp::HybridPortChannelDeviceHandle* chans, uint64_t recvStride,
                                         uint64_t size, int nIters) {
  auto chan = chans[0];
  for (int it = 0; it < nIters; ++it) {
    const uint64_t dstOff = recvStride + (static_cast<uint64_t>(it & 1) * recvStride);
    chan.putBlock(dstOff, 0, size);
    chan.recvBlock(dstOff, size);
  }
  if (threadIdx.x == 0) chan.flush();
}

__global__ void kernelHybridMultiQpPerf(mscclpp::HybridPortChannelDeviceHandle* chans, int numQps, uint64_t recvStride,
                                        uint64_t perQpSize, int nIters) {
  const uint32_t warpId = threadIdx.x / 32U;
  const uint32_t lane = threadIdx.x % 32U;
  if (static_cast<int>(warpId) >= numQps) return;
  auto chan = chans[warpId];
  for (int it = 0; it < nIters; ++it) {
    const uint64_t dstOff = recvStride + (static_cast<uint64_t>(it & 1) * recvStride);
    chan.putWarp(dstOff, 0, perQpSize, lane, 32U, 0xffffffffU);
    const bool needsFlush = chan.recvWarpWithoutFlush(dstOff, perQpSize, lane, 32U, 0xffffffffU);
    mscclpp::completeMultiQpReceiveVisibilityBlock(chan, needsFlush, threadIdx.x == 0);
  }
  if (lane == 0) chan.flush();
}

std::string formatBytesLabel(uint64_t bytes) {
  if (bytes >= 1024ULL * 1024ULL) return std::to_string(bytes / (1024ULL * 1024ULL)) + " MB";
  if (bytes >= 1024ULL) return std::to_string(bytes / 1024ULL) + " KB";
  return std::to_string(bytes) + " B";
}

#endif  // defined(MSCCLPP_GPUNETIO_SDK)

}  // namespace

#if defined(MSCCLPP_GPUNETIO_SDK)

void HybridPortChannelTest::runHybridCurvePerf(int numQps, bool enableLl16) {
  if (gEnv->rank >= numRanksToUse) return;
  const int rank = communicator->bootstrap()->getRank();

  constexpr uint64_t kMaxTotalBytes = 64ULL * 1024ULL * 1024ULL;
  const uint64_t maxPerQpBytes = kMaxTotalBytes / static_cast<uint64_t>(numQps);
  // 3 slices per QP: [0]=src, [1]=recvSlot0, [2]=recvSlot1
  const size_t dataBytesPerQp = static_cast<size_t>(3ULL * maxPerQpBytes);

  const uint64_t perQpThreshold = enableLl16 ? mscclpp::defaultPerQpLl16Threshold(static_cast<size_t>(numQps)) : 0ULL;

  auto group = setupHybridChannels(numQps, dataBytesPerQp, perQpThreshold, mscclpp::kDefaultLl16RingSlots,
                                   /*tagBase=*/enableLl16 ? 800 : 900);

  const std::vector<uint64_t> totalSizes = {
      4ULL,
      64ULL,
      1024ULL,
      4ULL * 1024ULL,
      16ULL * 1024ULL,
      64ULL * 1024ULL,
      256ULL * 1024ULL,
      1024ULL * 1024ULL,
      4ULL * 1024ULL * 1024ULL,
      16ULL * 1024ULL * 1024ULL,
      64ULL * 1024ULL * 1024ULL,
  };

  const int blockThreads = (numQps == 1) ? 256 : (numQps * 32);
  const std::string modeLabel =
      (enableLl16 ? "M7-Hybrid " : "M6-Explicit ") + std::to_string(numQps) + (numQps == 1 ? "QP" : "QPs");

  for (uint64_t totalBytes : totalSizes) {
    const uint64_t perQpBytes = totalBytes / static_cast<uint64_t>(numQps);
    const int warmupIters = (totalBytes <= 64ULL * 1024ULL)             ? 50
                            : (totalBytes <= 1024ULL * 1024ULL)         ? 20
                            : (totalBytes <= 16ULL * 1024ULL * 1024ULL) ? 10
                                                                        : 5;
    const int measureIters = (totalBytes <= 64ULL * 1024ULL)             ? 1000
                             : (totalBytes <= 1024ULL * 1024ULL)         ? 400
                             : (totalBytes <= 16ULL * 1024ULL * 1024ULL) ? 100
                                                                         : 50;

    if (numQps == 1) {
      kernelHybridSingleQpPerf<<<1, blockThreads>>>(group->devHandles.data(), maxPerQpBytes, perQpBytes, warmupIters);
    } else {
      kernelHybridMultiQpPerf<<<1, blockThreads>>>(group->devHandles.data(), numQps, maxPerQpBytes, perQpBytes,
                                                   warmupIters);
    }
    MSCCLPP_CUDATHROW(cudaGetLastError());
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    communicator->bootstrap()->barrier();

    mscclpp::Timer timer;
    if (numQps == 1) {
      kernelHybridSingleQpPerf<<<1, blockThreads>>>(group->devHandles.data(), maxPerQpBytes, perQpBytes, measureIters);
    } else {
      kernelHybridMultiQpPerf<<<1, blockThreads>>>(group->devHandles.data(), numQps, maxPerQpBytes, perQpBytes,
                                                   measureIters);
    }
    MSCCLPP_CUDATHROW(cudaGetLastError());
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    const double elapsedUs = timer.elapsed();
    communicator->bootstrap()->barrier();

    if (rank == 0) {
      const double usPerIter = elapsedUs / static_cast<double>(measureIters);
      const double gbps = (static_cast<double>(totalBytes) / usPerIter) * 1e-3;
      const std::string sz = formatBytesLabel(totalBytes);
      ::mscclpp::test::reportPerfResult(sz + " (" + modeLabel + ") latency", usPerIter, "us");
      ::mscclpp::test::reportPerfResult(sz + " (" + modeLabel + ") bw", gbps, "GB/s");
    }
  }
}

#endif  // defined(MSCCLPP_GPUNETIO_SDK)

TEST(HybridPortChannelTest, ThresholdDefaultsAndScratchSizing) {
  EXPECT_EQ(mscclpp::kDefaultSingleQpLl16Threshold, 32768ULL);
  EXPECT_EQ(mscclpp::kDefaultMultiQpLl16Threshold, 16384ULL);

  const int64_t envThreshold = mscclpp::env()->gpunetioLl16Threshold;
  if (envThreshold < 0) {
    EXPECT_EQ(mscclpp::defaultLl16Threshold(1), 32768ULL);
    EXPECT_EQ(mscclpp::defaultLl16Threshold(4), 16384ULL);
    EXPECT_EQ(mscclpp::defaultPerQpLl16Threshold(1), 32768ULL);
    EXPECT_EQ(mscclpp::defaultPerQpLl16Threshold(4), 4096ULL);
  } else {
    EXPECT_EQ(mscclpp::defaultLl16Threshold(1), static_cast<uint64_t>(envThreshold));
    EXPECT_EQ(mscclpp::defaultLl16Threshold(4), static_cast<uint64_t>(envThreshold));
    EXPECT_EQ(mscclpp::defaultPerQpLl16Threshold(1), static_cast<uint64_t>(envThreshold));
    EXPECT_EQ(mscclpp::defaultPerQpLl16Threshold(4), static_cast<uint64_t>(envThreshold) / 4ULL);
  }

  EXPECT_EQ(mscclpp::HybridPortChannelDeviceHandle::nextFlag(1U), 2U);
  EXPECT_EQ(mscclpp::HybridPortChannelDeviceHandle::nextFlag(0xfffffffeU), 0xffffffffU);
  EXPECT_EQ(mscclpp::HybridPortChannelDeviceHandle::nextFlag(0xffffffffU), 1U);

  EXPECT_EQ(mscclpp::HybridPortChannel::scratchBufferBytes(0, 4), 0U);
  EXPECT_EQ(mscclpp::HybridPortChannel::scratchBufferBytes(32768, 4),
            2ULL * (1ULL + 4ULL * 4096ULL) * sizeof(mscclpp::LL16Packet));

  mscclpp::HybridPortChannelDeviceHandle h{};
  h.thresholdBytes_ = 32768;
  h.slotPayloadBytes_ = 32768;
  EXPECT_TRUE(h.useLl16(0));
  EXPECT_TRUE(h.useLl16(4));
  EXPECT_TRUE(h.useLl16(32767));
  EXPECT_TRUE(h.useLl16(32768));
  EXPECT_FALSE(h.useLl16(32769));
  EXPECT_FALSE(h.useLl16(32768, /*thresholdOverride=*/0));
  EXPECT_TRUE(h.useLl16(4096, /*thresholdOverride=*/4096));
  EXPECT_FALSE(h.useLl16(4097, /*thresholdOverride=*/4096));
}

#if defined(MSCCLPP_GPUNETIO_SDK)

__global__ void kernelHybridMultiCtaWaveVerify(mscclpp::HybridPortChannelDeviceHandle* handles, const uint64_t* sizes,
                                               uint64_t sliceStride, int rank, int nIters, int* errors) {
  const int q = static_cast<int>(blockIdx.x);
  const uint32_t lane = threadIdx.x;
  const uint64_t sz = sizes[q];
  auto& ch = handles[q];
  const int peer = 1 - rank;
  for (int iter = 0; iter < nIters; ++iter) {
    const uint64_t srcOff = static_cast<uint64_t>(iter & 1) * sliceStride;
    const uint64_t dstOff = (2ULL + static_cast<uint64_t>(iter & 1)) * sliceStride;
    for (uint64_t i = lane; i < sz; i += blockDim.x) {
      ch.localSrcData_[srcOff + i] = patternByte(rank, q, iter, i);
    }
    __syncthreads();
    ch.putBlock(dstOff, srcOff, sz);
    ch.recvBlock(dstOff, sz);
    for (uint64_t i = lane; i < sz; i += blockDim.x) {
      if (ch.localDstData_[dstOff + i] != patternByte(peer, q, iter, i)) {
        atomicAdd(errors, 1);
      }
    }
    __syncthreads();
  }
  if (lane == 0) ch.flush();
}

TEST(HybridPortChannelTest, IbConstructorValidationErrors) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;
  const int peer = 1 - communicator->bootstrap()->getRank();

  mscclpp::EndpointConfig config(ibTransport);
  config.ib.gidIndex = std::stoi(gEnv->args["ib_gid_index"]);
  config.ib.mode = mscclpp::EndpointConfig::Ib::Mode::DeviceNoAtomic;
  config.ib.receiveVisibility = mscclpp::ReceiveVisibility::Explicit;
  auto conn = communicator->connect(config, peer, /*tag=*/590).get();
  auto rawSem = communicator->buildSemaphore(conn, peer, /*tag=*/591).get();
  auto sem = std::make_shared<mscclpp::PortDevice2DeviceSemaphore>(rawSem);

  auto dataBuf = mscclpp::GpuBuffer<uint8_t>(4096).memory();
  auto smallScratchBuf = mscclpp::GpuBuffer<mscclpp::LL16Packet>(4).memory();
  mscclpp::RegisteredMemory localDataMem;
  mscclpp::RegisteredMemory remoteDataMem;
  mscclpp::RegisteredMemory localSmallScratch;
  mscclpp::RegisteredMemory remoteSmallScratch;
  registerMemoryPair(dataBuf.get(), 4096, ibTransport, /*tag=*/592, peer, localDataMem, remoteDataMem);
  registerMemoryPair(smallScratchBuf.get(), 4 * sizeof(mscclpp::LL16Packet), ibTransport, /*tag=*/593, peer,
                     localSmallScratch, remoteSmallScratch);

  // Reject numSlots < 2 when thresholdBytes > 0.
  bool threwSmallSlots = false;
  try {
    mscclpp::HybridPortChannel badSlots(sem, remoteDataMem, localDataMem, remoteSmallScratch, localSmallScratch,
                                        /*thresholdBytes=*/4096, /*numSlots=*/1);
    (void)badSlots;
  } catch (const mscclpp::Error&) {
    threwSmallSlots = true;
  }
  EXPECT_TRUE(threwSmallSlots);

  // Reject undersized scratch RegisteredMemory when thresholdBytes > 0.
  bool threwSmallScratch = false;
  try {
    mscclpp::HybridPortChannel badScratch(sem, remoteDataMem, localDataMem, remoteSmallScratch, localSmallScratch,
                                          /*thresholdBytes=*/4096, /*numSlots=*/4);
    (void)badScratch;
  } catch (const mscclpp::Error&) {
    threwSmallScratch = true;
  }
  EXPECT_TRUE(threwSmallScratch);

  // Zero threshold allows empty scratch RegisteredMemory.
  mscclpp::HybridPortChannel bulkOnly(sem, remoteDataMem, localDataMem, mscclpp::RegisteredMemory{},
                                      mscclpp::RegisteredMemory{}, /*thresholdBytes=*/0, /*numSlots=*/4);
  EXPECT_EQ(bulkOnly.thresholdBytes(), 0ULL);
}

TEST(HybridPortChannelTest, IbSingleQpBoundarySizesAndUnaligned) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;
  const int rank = communicator->bootstrap()->getRank();

  constexpr uint64_t kThreshold = 65536;
  constexpr uint64_t kMaxSize = 1024 * 1024;
  constexpr uint64_t kRecvBase = kMaxSize + 64;
  constexpr size_t kBufBytes = static_cast<size_t>(2 * kMaxSize + 256);

  auto group = setupHybridChannels(/*numQps=*/1, kBufBytes, kThreshold, /*numSlots=*/4, /*tagBase=*/600);
  mscclpp::GpuBuffer<int> errors(1);
  MSCCLPP_CUDATHROW(cudaMemset(errors.data(), 0, sizeof(int)));

  const std::vector<uint64_t> sizes = {
      0, 1, 4, 7, 8, 13, 64, 1024, 4096, 16384, kThreshold - 1, kThreshold, kThreshold + 1, kMaxSize};
  int iter = 0;
  for (bool cooperative : {false, true}) {
    const int threads = cooperative ? 128 : 1;
    for (bool unaligned : {false, true}) {
      const uint64_t srcOff = unaligned ? 3ULL : 0ULL;
      const uint64_t dstOff = kRecvBase + (unaligned ? 5ULL : 0ULL);
      for (uint64_t sz : sizes) {
        kernelHybridSingleQpVerify<<<1, threads>>>(group->devHandles.data(), dstOff, srcOff, sz, rank, iter++,
                                                   cooperative, errors.data());
        MSCCLPP_CUDATHROW(cudaGetLastError());
        MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
        communicator->bootstrap()->barrier();
      }
    }
  }

  int hostErrors = 0;
  MSCCLPP_CUDATHROW(cudaMemcpy(&hostErrors, errors.data(), sizeof(int), cudaMemcpyDeviceToHost));
  EXPECT_EQ(hostErrors, 0);
}

TEST(HybridPortChannelTest, IbRingWrapAroundEpochWrapAndUnidirectionalCreditSafety) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;
  const int rank = communicator->bootstrap()->getRank();

  constexpr uint64_t kThreshold = 4096;
  constexpr uint32_t kNumSlots = 4;
  constexpr int kNumMsgs = 64;

  auto group = setupHybridChannels(/*numQps=*/1, /*dataBytesPerQp=*/16384, kThreshold, kNumSlots, /*tagBase=*/650);

  // Seed epoch flags near 0xffffffff to directly test uint32_t wrap-around (0xffffffff -> 1, never 0).
  mscclpp::HybridPortChannelState seeded{};
  seeded.sendSeq = 0;
  seeded.recvSeq = 0;
  seeded.cachedAck = 0;
  seeded.sendFlag = 0xfffffffcU;
  seeded.recvFlag = 0xfffffffcU;
  seeded.ackFlag = 0xfffffffcU;
  seeded.reserved = 0;
  MSCCLPP_CUDATHROW(cudaMemcpy(group->channels[0].statePtr(), &seeded, sizeof(seeded), cudaMemcpyHostToDevice));
  communicator->bootstrap()->barrier();

  const std::vector<uint64_t> pattern = {4, 13, 257, 4095, 4096};
  std::vector<uint64_t> hostSizes(kNumMsgs);
  for (int i = 0; i < kNumMsgs; ++i) hostSizes[i] = pattern[i % pattern.size()];
  mscclpp::GpuBuffer<uint64_t> devSizes(kNumMsgs);
  MSCCLPP_CUDATHROW(cudaMemcpy(devSizes.data(), hostSizes.data(), kNumMsgs * sizeof(uint64_t), cudaMemcpyHostToDevice));

  mscclpp::GpuBuffer<int> errors(1);
  MSCCLPP_CUDATHROW(cudaMemset(errors.data(), 0, sizeof(int)));

  // Direction 0 -> 1: 64 back-to-back unidirectional messages (16x ring wrap-around + flag wrap-around).
  kernelHybridUnidirectionalStream<<<1, 128>>>(group->devHandles.data(), rank, /*senderRank=*/0, kNumMsgs,
                                               devSizes.data(), errors.data());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  communicator->bootstrap()->barrier();

  // Direction 1 -> 0: another 64 back-to-back unidirectional messages.
  kernelHybridUnidirectionalStream<<<1, 128>>>(group->devHandles.data(), rank, /*senderRank=*/1, kNumMsgs,
                                               devSizes.data(), errors.data());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  communicator->bootstrap()->barrier();

  int hostErrors = 0;
  MSCCLPP_CUDATHROW(cudaMemcpy(&hostErrors, errors.data(), sizeof(int), cudaMemcpyDeviceToHost));
  EXPECT_EQ(hostErrors, 0);
}

TEST(HybridPortChannelTest, IbMultiQpHybridSmallBulkAndMixed) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;
  const int rank = communicator->bootstrap()->getRank();

  constexpr int kNumQps = 4;
  constexpr uint64_t kPerQpThreshold = 65536;  // 256 KB aggregate across 4 QPs
  constexpr uint64_t kSliceStride = 1024 * 1024;
  // 4 slices per QP: [0]=src0, [1]=src1, [2]=dst0, [3]=dst1
  constexpr size_t kBufBytes = 4 * kSliceStride;
  constexpr int kIters = 16;

  auto group = setupHybridChannels(kNumQps, kBufBytes, kPerQpThreshold, /*numSlots=*/4, /*tagBase=*/700);
  mscclpp::GpuBuffer<int> errors(1);
  MSCCLPP_CUDATHROW(cudaMemset(errors.data(), 0, sizeof(int)));
  mscclpp::GpuBuffer<uint64_t> devSizes(kNumQps);

  const std::vector<std::vector<uint64_t>> cases = {
      {4, 13, 16384, kPerQpThreshold},                     // All LL16 (0 DUMP)
      {kPerQpThreshold + 1, 262144, 524288, 1024 * 1024},  // All M6 bulk (1 coalesced DUMP)
      {13, kPerQpThreshold + 17, 16384, 524288},           // Mixed LL16 + M6 bulk in same wave
  };

  for (const auto& hostSizes : cases) {
    MSCCLPP_CUDATHROW(
        cudaMemcpy(devSizes.data(), hostSizes.data(), kNumQps * sizeof(uint64_t), cudaMemcpyHostToDevice));
    kernelHybridMultiQpVerify<<<1, kNumQps * 32>>>(group->devHandles.data(), kNumQps, devSizes.data(), kSliceStride,
                                                   rank, kIters, errors.data());
    MSCCLPP_CUDATHROW(cudaGetLastError());
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    communicator->bootstrap()->barrier();
  }

  int hostErrors = 0;
  MSCCLPP_CUDATHROW(cudaMemcpy(&hostErrors, errors.data(), sizeof(int), cudaMemcpyDeviceToHost));
  EXPECT_EQ(hostErrors, 0);
}

TEST(HybridPortChannelTest, IbMultiCtaHybridSharedConsistencyWave) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;
  const int rank = communicator->bootstrap()->getRank();

  constexpr int kNumQps = 4;
  constexpr uint64_t kPerQpThreshold = 16384;
  constexpr uint64_t kSliceStride = 256 * 1024;
  // 4 slices per QP: [0]=src0, [1]=src1, [2]=dst0, [3]=dst1
  constexpr size_t kBufBytes = 4 * kSliceStride;
  constexpr int kIters = 16;

  auto group = setupHybridChannels(kNumQps, kBufBytes, kPerQpThreshold, /*numSlots=*/4, /*tagBase=*/760);
  mscclpp::GpuBuffer<int> errors(1);
  MSCCLPP_CUDATHROW(cudaMemset(errors.data(), 0, sizeof(int)));
  mscclpp::GpuBuffer<uint64_t> devSizes(kNumQps);

  const std::vector<std::vector<uint64_t>> cases = {
      {13, kPerQpThreshold + 17, 4096, 131072},          // Mixed LL16 + M6 bulk across independent CTAs
      {kPerQpThreshold + 1, 65536, 131072, 200 * 1024},  // All M6 bulk exercising concurrent shared consistencyQp DUMP
  };

  for (const auto& hostSizes : cases) {
    MSCCLPP_CUDATHROW(
        cudaMemcpy(devSizes.data(), hostSizes.data(), kNumQps * sizeof(uint64_t), cudaMemcpyHostToDevice));
    kernelHybridMultiCtaWaveVerify<<<kNumQps, 32>>>(group->devHandles.data(), devSizes.data(), kSliceStride, rank,
                                                    kIters, errors.data());
    MSCCLPP_CUDATHROW(cudaGetLastError());
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    communicator->bootstrap()->barrier();
  }

  int hostErrors = 0;
  MSCCLPP_CUDATHROW(cudaMemcpy(&hostErrors, errors.data(), sizeof(int), cudaMemcpyDeviceToHost));
  EXPECT_EQ(hostErrors, 0);
}

PERF_TEST(HybridPortChannelTest, IbSingleQpCurveM7HybridExplicit) {
  REQUIRE_GPUNETIO_SDK;
  runHybridCurvePerf(/*numQps=*/1, /*enableLl16=*/true);
}

PERF_TEST(HybridPortChannelTest, IbSingleQpCurveM6Explicit) {
  REQUIRE_GPUNETIO_SDK;
  runHybridCurvePerf(/*numQps=*/1, /*enableLl16=*/false);
}

PERF_TEST(HybridPortChannelTest, IbMultiQpCurveM7HybridExplicit) {
  REQUIRE_GPUNETIO_SDK;
  runHybridCurvePerf(/*numQps=*/4, /*enableLl16=*/true);
}

PERF_TEST(HybridPortChannelTest, IbMultiQpCurveM6Explicit) {
  REQUIRE_GPUNETIO_SDK;
  runHybridCurvePerf(/*numQps=*/4, /*enableLl16=*/false);
}

#endif  // defined(MSCCLPP_GPUNETIO_SDK)
