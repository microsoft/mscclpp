// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <cuda.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <mscclpp/concurrency_device.hpp>
#include <mscclpp/ext/ep/moe_runtime.hpp>
#include <string>
#include <vector>

#include "exception.hpp"
#include "kernels.hpp"
#include "moe_runtime_context.hpp"
#include "mrc.hpp"
#include "mrc_exchange.hpp"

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
  symmetricBufferBytes_ = static_cast<int64_t>(configAlign<size_t>(storageLayout().totalBytes_, BufferAlignmentBytes));
  workspaceBytes_ = workspaceSize(numRanks_, numExperts, maxTokensPerRank, numTopk);
  EP_HOST_ASSERT(symmetricBufferBytes_ % BufferAlignmentBytes == 0);
  available_ = isSupportedRanks(numRanks_, isHierarchical_) &&
               (!isHierarchical_ ? numRanksPerIpcDomain_ >= numRanks_
                                 : (numRanks_ > 1 && numRanks_ == 2 * numRanksPerIpcDomain_ &&
                                    numRanksPerIpcDomain_ <= MaxSingleDomainRanks));
}

LatencyRuntimeContext::~LatencyRuntimeContext() noexcept(false) { close(/*collective=*/false); }

void LatencyRuntimeContext::close(bool collective) {
  if (closed_) return;
  closed_ = true;
  const bool wasInitialized = initialized_;
  initialized_ = false;
  CudaDeviceGuard deviceGuard(deviceId_);
  if (hierarchicalDispatchProfile_ != nullptr) {
    if (wasInitialized) {
      (void)cudaDeviceSynchronize();
      constexpr size_t kTotalU64 = 1u + static_cast<size_t>(DispatchProfileCapacity) * kProfNumFields;
      std::vector<uint64_t> hostBuf(kTotalU64, 0u);
      if (cudaMemcpy(hostBuf.data(), hierarchicalDispatchProfile_.get(), kTotalU64 * sizeof(uint64_t),
                     cudaMemcpyDeviceToHost) == cudaSuccess) {
        // Collect valid slots sorted by epoch and summarize the steady-state second half (skipping warmup).
        std::vector<std::pair<uint64_t, const uint64_t*>> samples;
        samples.reserve(DispatchProfileCapacity);
        for (uint32_t s = 0; s < DispatchProfileCapacity; ++s) {
          const uint64_t* row = hostBuf.data() + 1u + static_cast<size_t>(s) * kProfNumFields;
          if (row[kProfEpoch] > 0u && row[kProfD0Cta0Entry] > 0u &&
              row[kProfD2Cta0InterRecvDone] >= row[kProfD0Cta0Entry]) {
            samples.emplace_back(row[kProfEpoch], row);
          }
        }
        std::sort(samples.begin(), samples.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        const size_t startIdx = samples.size() > 8u ? samples.size() / 4u : 0u;
        const size_t count = samples.size() - startIdx;
        if (count > 0u) {
          std::array<double, kProfNumFields> meanUs{};
          for (size_t i = startIdx; i < samples.size(); ++i) {
            const uint64_t* row = samples[i].second;
            const uint64_t t0 = row[kProfD0Cta0Entry];
            for (uint32_t f = 1; f < kProfNumFields; ++f) {
              if (row[f] > 0u) {
                meanUs[f] += static_cast<double>(static_cast<int64_t>(row[f] - t0)) * 1e-3;
              }
            }
          }
          for (uint32_t f = 1; f < kProfNumFields; ++f) {
            meanUs[f] /= static_cast<double>(count);
          }
          std::fprintf(stderr,
                       "[MSCCLPP_DISPATCH_PROFILE] rank=%d n=%zu | "
                       "D0_cta0(load=%.2f enc=%.2f atom=%.2f trig=%.2f p1b=%.2f) | "
                       "D0_last(ent=%.2f load=%.2f enc=%.2f atom=%.2f fence=%.2f trig=%.2f p1b=%.2f) | "
                       "D1(ent=%.2f spin=%.2f post_trig=%.2f wait=%.2f) | "
                       "D2_cta0(ent=%.2f intra=%.2f pdl=%.2f fwd=%.2f end=%.2f) | "
                       "D2_ctaN(ent=%.2f intra=%.2f pdl=%.2f fwd=%.2f end=%.2f)\n",
                       rank_, count, meanUs[kProfD0Cta0LoadDone], meanUs[kProfD0Cta0EncodeDone],
                       meanUs[kProfD0Cta0AtomicDone], meanUs[kProfD0Cta0PdlTrig], meanUs[kProfD0Cta0Phase1bDone],
                       meanUs[kProfD0LastEntry], meanUs[kProfD0LastLoadDone], meanUs[kProfD0LastEncodeDone],
                       meanUs[kProfD0LastAtomicDone], meanUs[kProfD0LastFenceDone], meanUs[kProfD0LastPdlTrig],
                       meanUs[kProfD0LastPhase1bDone], meanUs[kProfD1Entry], meanUs[kProfD1SpinDone],
                       meanUs[kProfD1PostAndPdlTrig], meanUs[kProfD1WaitDone], meanUs[kProfD2Cta0Entry],
                       meanUs[kProfD2Cta0IntraRecvDone], meanUs[kProfD2Cta0PdlSyncDone], meanUs[kProfD2Cta0ForwardDone],
                       meanUs[kProfD2Cta0InterRecvDone], meanUs[kProfD2CtaNEntry], meanUs[kProfD2CtaNIntraRecvDone],
                       meanUs[kProfD2CtaNPdlSyncDone], meanUs[kProfD2CtaNForwardDone],
                       meanUs[kProfD2CtaNInterRecvDone]);
          std::fflush(stderr);
        }
      }
    }
    hierarchicalDispatchProfile_.reset();
  }
  if (hierarchicalCombineProfile_ != nullptr) {
    if (wasInitialized) {
      (void)cudaDeviceSynchronize();
      CombinePhaseProfileRing hostRing{};
      if (cudaMemcpy(&hostRing, hierarchicalCombineProfile_.get(), sizeof(hostRing), cudaMemcpyDeviceToHost) ==
              cudaSuccess &&
          hostRing.writeCount > 0) {
        const uint32_t totalIters = hostRing.writeCount;
        const uint32_t nSample = std::min<uint32_t>(totalIters, 8u);
        auto deltaUs = [](uint64_t t, uint64_t t0) -> double {
          return (t > t0) ? static_cast<double>(t - t0) * 1e-3 : 0.0;
        };
        double gwStartBar = 0.0, gwReset = 0.0, gwDone = 0.0;
        double sw0Rdy = 0.0, sw0Post = 0.0, sw0Rx = 0.0;
        double swLRdy = 0.0, swLPost = 0.0, swLRx = 0.0;
        double wP1[3]{}, wP2[3]{}, wRel[3]{}, wRdma[3]{}, wFin[3]{};
        double endEntry = 0.0, endIpc = 0.0, endFlush = 0.0, endDone = 0.0;
        int32_t lastSw = 0, lastSend = 0, lastRecv = 0, lastLoc = 0;
        for (uint32_t i = 0; i < nSample; ++i) {
          const uint32_t slot = (totalIters - 1u - i) % CombineProfileRingSize;
          const auto& r = hostRing.records[slot];
          uint64_t t0 = r.gwEntry;
          if (r.wEntry[0] > 0 && (t0 == 0 || r.wEntry[0] < t0)) t0 = r.wEntry[0];
          if (t0 == 0) continue;
          lastSw = r.subWaves;
          lastSend = r.activeSendTokens;
          lastRecv = r.activeRecvTokens;
          lastLoc = r.numLocalTokens;
          const int lastWaveIdx = std::max(0, std::min(r.subWaves - 1, CombineProfileMaxWaves - 1));
          gwStartBar += deltaUs(r.gwStartBarrierDone, t0);
          gwReset += deltaUs(r.gwResetDone, t0);
          gwDone += deltaUs(r.gwDone, t0);
          sw0Rdy += deltaUs(r.gwSwWaitReady[0], t0);
          sw0Post += deltaUs(r.gwSwPosted[0], t0);
          sw0Rx += deltaUs(r.gwSwRecvDone[0], t0);
          swLRdy += deltaUs(r.gwSwWaitReady[lastWaveIdx], t0);
          swLPost += deltaUs(r.gwSwPosted[lastWaveIdx], t0);
          swLRx += deltaUs(r.gwSwRecvDone[lastWaveIdx], t0);
          for (int w = 0; w < CombineProfileSampledWorkers; ++w) {
            wP1[w] += deltaUs(r.wPhase1Done[w], t0);
            wP2[w] += deltaUs(r.wPhase2Done[w], t0);
            wRel[w] += deltaUs(r.wEarlyRelDone[w], t0);
            wRdma[w] += deltaUs(r.wRdmaWaitDone[w], t0);
            wFin[w] += deltaUs(r.wFinalizeDone[w], t0);
          }
          endEntry += deltaUs(r.endLastEntry, t0);
          endIpc += deltaUs(r.endIpcWaitDone, t0);
          endFlush += deltaUs(r.endFlushDone, t0);
          endDone += deltaUs(r.endDone, t0);
        }
        const double inv = 1.0 / static_cast<double>(nSample);
        std::fprintf(stderr,
                     "[COMBINE_PROFILE rank=%d iters=%u avg=%u sw=%d send=%d recv=%d loc=%d] "
                     "gw(startBar=%.1f reset=%.1f sw0=%.1f/%.1f/%.1f swL=%.1f/%.1f/%.1f done=%.1f) | "
                     "w0(p1=%.1f p2=%.1f rel=%.1f rdma=%.1f fin=%.1f) "
                     "wMid(p1=%.1f p2=%.1f rel=%.1f rdma=%.1f fin=%.1f) "
                     "wLast(p1=%.1f p2=%.1f rel=%.1f rdma=%.1f fin=%.1f) | "
                     "end(entry=%.1f ipcW=%.1f flush=%.1f total=%.1f) us\n",
                     rank_, totalIters, nSample, lastSw, lastSend, lastRecv, lastLoc, gwStartBar * inv, gwReset * inv,
                     sw0Rdy * inv, sw0Post * inv, sw0Rx * inv, swLRdy * inv, swLPost * inv, swLRx * inv, gwDone * inv,
                     wP1[0] * inv, wP2[0] * inv, wRel[0] * inv, wRdma[0] * inv, wFin[0] * inv, wP1[1] * inv,
                     wP2[1] * inv, wRel[1] * inv, wRdma[1] * inv, wFin[1] * inv, wP1[2] * inv, wP2[2] * inv,
                     wRel[2] * inv, wRdma[2] * inv, wFin[2] * inv, endEntry * inv, endIpc * inv, endFlush * inv,
                     endDone * inv);
        std::fflush(stderr);
      }
    }
    hierarchicalCombineProfile_.reset();
  }
  if (collective && wasInitialized && available_ && mrc_ && symmetricBuffer_ != nullptr) {
    // Ensure every rank has completed all in-flight deferred-flush RDMA exchanges before tearing
    // down QPs and freeing symmetricBuffer_.
    (void)cudaDeviceSynchronize();
    communicator_.bootstrap()->barrier();
  }
  DeviceContext* devicePtr = deviceContext_.devicePtr_;
  deviceContext_ = {};
  portChannelCtx_.reset();
  portChannelHandles_.reset();
  mrcChannelHandles_.reset();
#if defined(USE_IBVERBS)
  mrcLl16RingHandles_.reset();
  mrcLl16ScratchChannels_.clear();
  mrcLl16RingStates_.clear();
  rdmaLl16ScratchMemory_ = {};
  mrcLl16Scratch_.reset();
#endif
  portChannels_.clear();
  baseMemoryChannelHandles_.reset();
  baseMemoryChannels_.clear();
  rdmaLocalMemory_ = {};
  peerBufferMemories_.clear();
  peerMappedBufferBases_.clear();
  mrcCompleted_.reset();
  hierarchicalDispatchScratch_.reset();
  hierarchicalCombineMetadata_.reset();
  hierarchicalCombineRoutes_.reset();
  hierarchicalCombineLocal_.reset();
  hierarchicalCombineChunkReady_.reset();
  if (devicePtr != nullptr) mscclpp::detail::gpuFree(devicePtr);
  if (peerMappedBufferBasesGpu_ != nullptr) {
    mscclpp::detail::gpuFree(peerMappedBufferBasesGpu_);
    peerMappedBufferBasesGpu_ = nullptr;
  }
  if (workspace_ != nullptr) {
    mscclpp::detail::gpuFree(workspace_);
    workspace_ = nullptr;
  }
  symmetricBuffer_.reset();
  available_ = false;
}

LatencyStorageLayout LatencyRuntimeContext::storageLayout() const {
  return LatencyStorageLayout(symmetricBuffer_.get(), maxTokensPerRank_, hidden_, numRanks_, numRanksPerIpcDomain_,
                              numExperts_, numTopk_, outputLayout_, combineMode_, combineInterDomainDtype_,
                              mrcDispatchCodec_, mrcCombineCodec_, qpsPerPeer_);
}

void LatencyRuntimeContext::initialize() {
  EP_HOST_ASSERT(available_);
  EP_HOST_ASSERT(symmetricBuffer_ == nullptr);
  AvoidCudaGraphCaptureGuard captureGuard;
  symmetricBufferBytes_ = static_cast<int64_t>(configAlign<size_t>(storageLayout().totalBytes_, BufferAlignmentBytes));
  EP_HOST_ASSERT(symmetricBufferBytes_ % BufferAlignmentBytes == 0);

  static constexpr std::array<mscclpp::Transport, 8> RdmaTransports = {
      mscclpp::Transport::RDMA0, mscclpp::Transport::RDMA1, mscclpp::Transport::RDMA2, mscclpp::Transport::RDMA3,
      mscclpp::Transport::RDMA4, mscclpp::Transport::RDMA5, mscclpp::Transport::RDMA6, mscclpp::Transport::RDMA7,
  };

  if (isHierarchical_) {
    if (numRanks_ <= 1 || numRanks_ > MaxNumRanks || numRanks_ % 2 != 0 || numRanks_ != 2 * numRanksPerIpcDomain_) {
      EP_THROW("Hierarchical dispatch requires exactly two equal, fully IPC-mapped domains");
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

  const auto ipcTransport = mscclpp::Transport::CudaIpc;
  const mscclpp::EndpointConfig ipcConfig(ipcTransport);
  const int ipcDomainSize = numRanksPerIpcDomain_;
  auto isMappedPeer = [&](int peer) {
    return peer != rank_ && ipcDomainSize > 1 && rank_ / ipcDomainSize == peer / ipcDomainSize;
  };

  constexpr int MemoryTag = 1;
  constexpr int ConnectTagBase = 2;
#if defined(USE_IBVERBS)
  constexpr int Ll16ScratchMemoryTag = ConnectTagBase + MaxQpsPerPeer;
  const uint64_t ll16Threshold = (mrc_ && mrcReceiveVisibility_ == mscclpp::ReceiveVisibility::Explicit)
                                     ? std::min<uint64_t>(mrcLl16ThresholdBytes_, MrcDirectTinyFrameBytes)
                                     : 0;
#endif
  peerBufferMemories_.resize(numRanks_);
  mscclpp::Transport rdmaTransport = mscclpp::Transport::Unknown;
  const int gatewayRank = isHierarchical_ ? (rank_ + ipcDomainSize) % numRanks_ : -1;
  std::vector<std::vector<mscclpp::Endpoint>> endpoints(numRanks_);
  gatewayStage(communicator_, mrc_, "resources", [&] {
    workspace_ = mscclpp::detail::gpuCalloc(workspaceBytes_);
    const size_t granularity = mscclpp::detail::getCuAllocationGranularity(CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    symmetricBuffer_ = mscclpp::detail::gpuCallocPhysicalUnique<uint8_t>(static_cast<size_t>(symmetricBufferBytes_),
                                                                         granularity, granularity);
    peerBufferMemories_[rank_] =
        communicator_.registerMemory(symmetricBuffer_.get(), symmetricBufferBytes_, ipcTransport);
    if (isHierarchical_) {
      if (deviceId_ < 0 || (!mrc_ && deviceId_ >= static_cast<int>(RdmaTransports.size()))) {
        EP_THROW("CUDA device ID " + std::to_string(deviceId_) + " exceeds supported RDMA transports (RDMA0-RDMA7)");
      }
      // SDK selection uses the configured local HCA list, not CUDA ordinal == NIC ordinal.
      rdmaTransport = mrc_ ? mscclpp::Transport::RDMA0 : RdmaTransports[static_cast<size_t>(deviceId_)];
      rdmaLocalMemory_ = communicator_.registerMemory(symmetricBuffer_.get(), symmetricBufferBytes_, rdmaTransport);
#if defined(USE_IBVERBS)
      if (ll16Threshold > 0) {
        const size_t scratchBytes =
            static_cast<size_t>(MrcLl16RingDeviceHandle::scratchBufferBytes(ll16Threshold, EpLl16RingDefaultSlots));
        mrcLl16Scratch_ = mscclpp::GpuBuffer<mscclpp::LL16Packet>(scratchBytes / sizeof(mscclpp::LL16Packet)).memory();
        rdmaLl16ScratchMemory_ = communicator_.registerMemory(mrcLl16Scratch_.get(), scratchBytes, rdmaTransport);
      }
#endif
    }
    if (mrc_) mrcCompleted_ = mscclpp::detail::gpuCallocShared<uint64_t>(qpsPerPeer_);
    bool needsInitSync = mrc_;
#if defined(USE_IBVERBS)
    needsInitSync = needsInitSync || static_cast<bool>(mrcLl16Scratch_);
#endif
    if (needsInitSync) {
      // Ensure async zero-initialization of LL16 scratch and MRC completion counters finishes
      // before exchanging MRs or allowing remote peers to write from non-default streams.
      MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    }
    for (int r = 0; r < numRanks_; ++r) {
      if (isMappedPeer(r)) {
        endpoints[r].push_back(communicator_.context()->createEndpoint(ipcConfig));
      } else if (r == gatewayRank) {
        for (int q = 0; q < qpsPerPeer_; ++q) {
          mscclpp::EndpointConfig config(rdmaTransport, {mscclpp::DeviceType::GPU, deviceId_});
          config.ib.mode =
              mrc_ ? mscclpp::EndpointConfig::Ib::Mode::DeviceNoAtomic : mscclpp::EndpointConfig::Ib::Mode::Device;
          config.ib.receiveVisibility = mrc_ ? mrcReceiveVisibility_ : mscclpp::ReceiveVisibility::Explicit;
          config.ib.dedicatedConsistencyQp = (mrc_ && q == 0);
          endpoints[r].push_back(communicator_.context()->createEndpoint(config));
        }
      }
    }
  });
  std::vector<std::shared_future<mscclpp::RegisteredMemory>> remoteFutures(numRanks_);
#if defined(USE_IBVERBS)
  std::shared_future<mscclpp::RegisteredMemory> remoteLl16ScratchFuture;
#endif
  std::vector<std::shared_future<mscclpp::Connection>> ipcConnectionFutures(numRanks_);
  std::vector<std::vector<std::shared_future<mscclpp::Connection>>> rdmaConnectionFutures(numRanks_);
  for (int r = 0; r < numRanks_; ++r) {
    if (r == rank_) continue;
    if (isMappedPeer(r)) {
      communicator_.sendMemory(peerBufferMemories_[rank_], r, MemoryTag);
      remoteFutures[r] = communicator_.recvMemory(r, MemoryTag);
      ipcConnectionFutures[r] = communicator_.connect(endpoints[r][0], r, ConnectTagBase);
    } else if (r == gatewayRank) {
      communicator_.sendMemory(rdmaLocalMemory_, r, MemoryTag);
      remoteFutures[r] = communicator_.recvMemory(r, MemoryTag);
#if defined(USE_IBVERBS)
      if (ll16Threshold > 0) {
        communicator_.sendMemory(rdmaLl16ScratchMemory_, r, Ll16ScratchMemoryTag);
        remoteLl16ScratchFuture = communicator_.recvMemory(r, Ll16ScratchMemoryTag);
      }
#endif
      for (int q = 0; q < qpsPerPeer_; ++q) {
        rdmaConnectionFutures[r].push_back(communicator_.connect(endpoints[r][q], r, ConnectTagBase + q));
      }
    }
  }

  peerMappedBufferBases_.assign(numRanks_, nullptr);
  peerMappedBufferBases_[rank_] = symmetricBuffer_.get();
  std::vector<mscclpp::BaseMemoryChannelDeviceHandle> baseMemoryChannelHandles(numRanks_);
  std::vector<PortChannelDeviceHandle> portChannelHandles(isHierarchical_ ? static_cast<size_t>(numRanks_) * qpsPerPeer_
                                                                          : 0);
  std::vector<MrcChannelDeviceHandle> mrcHandles(mrc_ ? static_cast<size_t>(numRanks_) * qpsPerPeer_ : 0);
#if defined(USE_IBVERBS)
  std::vector<MrcLl16RingDeviceHandle> mrcLl16Handles(
      (isHierarchical_ && ll16Threshold > 0) ? static_cast<size_t>(numRanks_) : 0);
#endif
  gatewayStage(communicator_, mrc_, "connections", [&] {
    for (int r = 0; r < numRanks_; ++r) {
      if (isMappedPeer(r)) {
        (void)ipcConnectionFutures[r].get();
      } else if (r == gatewayRank) {
        for (const auto& future : rdmaConnectionFutures[r]) (void)future.get();
      }
    }
  });
  gatewayStage(communicator_, mrc_, "channels", [&] {
    for (int r = 0; r < numRanks_; ++r) {
      if (r == rank_) continue;
      if (isMappedPeer(r)) {
        peerBufferMemories_[r] = remoteFutures[r].get();
        peerMappedBufferBases_[r] = peerBufferMemories_[r].data();
        auto semaphore =
            std::make_shared<mscclpp::MemoryDevice2DeviceSemaphore>(communicator_, ipcConnectionFutures[r].get());
        baseMemoryChannels_.emplace_back(semaphore);
        baseMemoryChannelHandles[r] = baseMemoryChannels_.back().deviceHandle();
      } else if (r == gatewayRank) {
        peerBufferMemories_[r] = remoteFutures[r].get();
        for (int q = 0; q < qpsPerPeer_; ++q) {
          auto semaphore =
              std::make_shared<mscclpp::PortDevice2DeviceSemaphore>(communicator_, rdmaConnectionFutures[r][q].get());
          portChannels_.emplace_back(semaphore, peerBufferMemories_[r], rdmaLocalMemory_);
          if (mrc_) {
            mrcHandles[static_cast<size_t>(r) * qpsPerPeer_ + q] =
                portChannels_.back().deviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>();
#if defined(USE_IBVERBS)
            if (q == 0 && ll16Threshold > 0) {
              auto remoteLl16Scratch = remoteLl16ScratchFuture.get();
              mrcLl16ScratchChannels_.emplace_back(semaphore, std::move(remoteLl16Scratch), rdmaLl16ScratchMemory_);
              auto state = mscclpp::GpuBuffer<MrcLl16RingState>(1).memory();
              const MrcLl16RingState initState{0, 0, 0, 1, 1, 1, 0};
              mscclpp::gpuMemcpy<MrcLl16RingState>(state.get(), &initState, 1, cudaMemcpyHostToDevice);
              mrcLl16RingStates_.push_back(state);
              mrcLl16Handles[static_cast<size_t>(r)] = MrcLl16RingDeviceHandle::make(
                  mrcLl16ScratchChannels_.back().deviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>(),
                  mrcLl16Scratch_.get(), static_cast<uint8_t*>(rdmaLocalMemory_.data()),
                  static_cast<uint8_t*>(rdmaLocalMemory_.data()), state.get(), ll16Threshold, EpLl16RingDefaultSlots);
            }
#endif
          } else {
            portChannelHandles[static_cast<size_t>(r) * qpsPerPeer_ + q] =
                portChannels_.back().deviceHandle<mscclpp::PortChannelBackend::Device>();
          }
        }
      }
    }
  });

  peerMappedBufferBasesGpu_ =
      static_cast<void**>(mscclpp::detail::gpuCalloc(sizeof(void*) * static_cast<size_t>(numRanks_)));
  mscclpp::gpuMemcpy<void*>(peerMappedBufferBasesGpu_, peerMappedBufferBases_.data(), numRanks_,
                            cudaMemcpyHostToDevice);
  baseMemoryChannelHandles_ = mscclpp::detail::gpuCallocShared<mscclpp::BaseMemoryChannelDeviceHandle>(numRanks_);
  mscclpp::gpuMemcpy<mscclpp::BaseMemoryChannelDeviceHandle>(
      baseMemoryChannelHandles_.get(), baseMemoryChannelHandles.data(), numRanks_, cudaMemcpyHostToDevice);

  int maxSharedMemoryPerBlock;
  int numSms;
  int computeCapabilityMajor = 0;
  MSCCLPP_CUDATHROW(
      cudaDeviceGetAttribute(&maxSharedMemoryPerBlock, cudaDevAttrMaxSharedMemoryPerBlockOptin, deviceId_));
  MSCCLPP_CUDATHROW(cudaDeviceGetAttribute(&numSms, cudaDevAttrMultiProcessorCount, deviceId_));
  MSCCLPP_CUDATHROW(cudaDeviceGetAttribute(&computeCapabilityMajor, cudaDevAttrComputeCapabilityMajor, deviceId_));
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
    if (mrc_) {
      mrcChannelHandles_ = mscclpp::GpuBuffer<MrcChannelDeviceHandle>(mrcHandles.size()).memory();
      mscclpp::gpuMemcpy<MrcChannelDeviceHandle>(mrcChannelHandles_.get(), mrcHandles.data(), mrcHandles.size(),
                                                 cudaMemcpyHostToDevice);
#if defined(USE_IBVERBS)
      if (!mrcLl16Handles.empty()) {
        mrcLl16RingHandles_ = mscclpp::GpuBuffer<MrcLl16RingDeviceHandle>(mrcLl16Handles.size()).memory();
        mscclpp::gpuMemcpy<MrcLl16RingDeviceHandle>(mrcLl16RingHandles_.get(), mrcLl16Handles.data(),
                                                    mrcLl16Handles.size(), cudaMemcpyHostToDevice);
      }
#endif
    }
    ChannelCtx portChannelCtx{portChannelHandles_.get(), numRanks_, qpsPerPeer_, mrcChannelHandles_.get()};
#if defined(USE_IBVERBS)
    portChannelCtx.mrcLl16Rings = mrcLl16RingHandles_.get();
#endif
    portChannelCtx_ = mscclpp::GpuBuffer<ChannelCtx>(1).memory();
    mscclpp::gpuMemcpy<ChannelCtx>(portChannelCtx_.get(), &portChannelCtx, 1, cudaMemcpyHostToDevice);
    hierarchicalDispatchScratch_ = mscclpp::detail::gpuCallocShared<int>(
        HierarchicalDispatchScratch::numInts(maxTokensPerRank_, nTokensPerChunk_));
    if (const char* profEnv = std::getenv("MSCCLPP_EP_MRC_DISPATCH_PROFILE");
        profEnv != nullptr && std::string(profEnv) == "1") {
      hierarchicalDispatchProfile_ = mscclpp::detail::gpuCallocShared<uint64_t>(
          1u + static_cast<size_t>(DispatchProfileCapacity) * kProfNumFields);
    }
    const auto storage = storageLayout();
    const int maxCombineChunks = configCellDiv(maxTokensPerRank_, nTokensPerChunk_);
    hierarchicalCombineMetadata_ = mscclpp::detail::gpuCallocShared<int>(1 + static_cast<size_t>(maxTokensPerRank_));
    hierarchicalCombineRoutes_ =
        mscclpp::detail::gpuCallocShared<HierarchicalCombineRoute>(static_cast<size_t>(maxTokensPerRank_) * numTopk_);
    hierarchicalCombineLocal_ =
        mscclpp::detail::gpuCallocShared<float>(static_cast<size_t>(maxTokensPerRank_) * hidden_);
    hierarchicalCombineChunkReady_ = mscclpp::detail::gpuCallocShared<int>(2 * static_cast<size_t>(maxCombineChunks));
    if (mrcCombineProfile_) {
      hierarchicalCombineProfile_ = mscclpp::detail::gpuCallocShared<CombinePhaseProfileRing>(1);
    }
    deviceContext_.hierarchicalCtx_ = {
        .portChannelCtx_ = portChannelCtx_.get(),
        .nTokensPerChunk_ = nTokensPerChunk_,
        .gatewayRank_ = gatewayRank,
        .maxTokensPerRank_ = maxTokensPerRank_,
        .dispatchSendBuffer_ = storage.hierarchicalDispatchSendBuffer_,
        .dispatchRecvBuffer_ = storage.hierarchicalDispatchRecvBuffer_,
        .dispatchControl_ = storage.hierarchicalDispatchControl_,
        .dispatchScratch_ = reinterpret_cast<HierarchicalDispatchScratch*>(hierarchicalDispatchScratch_.get()),
        .combineRemoteTokenIndices_ = hierarchicalCombineMetadata_.get() + 1,
        .nIncomingTokens_ = hierarchicalCombineMetadata_.get(),
        .combineRoutes_ = hierarchicalCombineRoutes_.get(),
        .combineLocalBuffer_ = hierarchicalCombineLocal_.get(),
        .combineSendBuffer_ = storage.hierarchicalCombineSendBuffer_,
        .combineRecvBuffer_ = storage.hierarchicalCombineRecvBuffer_,
        .combineControl_ = storage.hierarchicalCombineControl_,
        .combineChunkReady_ = hierarchicalCombineChunkReady_.get(),
        .combineChunkLoadReady_ = hierarchicalCombineChunkReady_.get() + maxCombineChunks,
        .combineInterDomainDtype_ = combineInterDomainDtype_,
        .mrc_ = mrc_,
        .mrcDirectExchange_ = mrcDirectExchange_,
        .mrcDirectFused_ = mrcDirectFused_,
        .mrcFused_ = mrcFused_,
        .mrcFinishRdmaBarrier_ = mrcFinishRdmaBarrier_,
        .mrcCombineStream_ = mrcCombineStream_,
        .mrcDispatchStream_ = mrcDispatchStream_,
        .mrcDispatchPdl_ = mrcDispatchPdl_ && (computeCapabilityMajor >= 9),
        .mrcWorkerBlocks_ = mrcWorkerBlocks_,
        .mrcCombineWorkers_ = mrcCombineWorkers_,
        .mrcCombineSubWaves_ = mrcCombineSubWaves_,
        .mrcCombineWaveSplits_ = mrcCombineWaveSplits_,
        .mrcNumQpsPerPeer_ = qpsPerPeer_,
        .combineProfileRing_ = hierarchicalCombineProfile_.get(),
        .mrcDispatchCodec_ = mrcDispatchCodec_,
        .mrcDispatchMinBytesPerQp_ = mrcDispatchMinBytesPerQp_,
        .dispatchCodecFrameCap_ = static_cast<uint32_t>(storage.hierarchicalDispatchBufferBytes_),
        .mrcCombineCodec_ = mrcCombineCodec_,
        .combineCodecFrameCap_ =
            mrcCombineCodec_ ? codec::epccFusedSubFrameSlotCapBytes(
                                   static_cast<uint32_t>(maxTokensPerRank_), static_cast<uint32_t>(hidden_),
                                   static_cast<uint32_t>(qpsPerPeer_), 2u, static_cast<uint32_t>(BufferAlignmentBytes))
                             : static_cast<uint32_t>(storage.hierarchicalCombineBufferBytes_),
        .mrcCompleted_ = mrcCompleted_.get(),
        .mrcWindowDepth_ = mrcWindowDepth_,
        .hidden_ = hidden_,
        .topk_ = numTopk_,
        .dispatchProfileBuffer_ = hierarchicalDispatchProfile_.get()};
  }
  deviceContext_.devicePtr_ = static_cast<DeviceContext*>(mscclpp::detail::gpuCalloc(sizeof(DeviceContext)));
  mscclpp::gpuMemcpy<DeviceContext>(deviceContext_.devicePtr_, &deviceContext_, 1, cudaMemcpyHostToDevice);
  initialized_ = true;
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
  const float dispatchScale = request.quant.dispatchScale;
  const QuantConfig::InputMode inputMode = request.quant.inputMode;
  const DispatchDataType combineDataType = request.quant.combineDataType;
  const float combineScale = request.quant.combineScale.value_or(dispatchScale);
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
  } else if (request.quant.combineScale.has_value()) {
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
    if (context.mrc_) {
      cudaStreamCaptureStatus capture;
      MSCCLPP_CUDATHROW(cudaStreamIsCapturing(stream, &capture));
      const int defaultDispatchBlocks = std::min(DefaultLatencyDispatchBlocks, context.deviceContext_.numSms_);
      if (capture != cudaStreamCaptureStatusNone || dispatchDataType != DispatchDataType::BF16 ||
          combineDataType != DispatchDataType::BF16 || maxTokensPerRank != context.maxTokensPerRank_ ||
          (request.numBlocks != 0 && request.numBlocks != DefaultLatencyDispatchBlocks &&
           request.numBlocks != defaultDispatchBlocks) ||
          context.mrcDispatchOutstanding_ || (context.mrcStreamBound_ && stream != context.mrcStream_)) {
        EP_THROW("MRC EP requires eager BF16, fixed capacity, default blocks, one stream and dispatch/combine pairs");
      }
    }
    if (dispatchDataType != DispatchDataType::BF16 && dispatchDataType != DispatchDataType::FP8_E4M3_STATIC &&
        dispatchDataType != DispatchDataType::MXFP8_E4M3) {
      EP_THROW("Hierarchical latency dispatch supports BF16, FP8_E4M3_STATIC, and MXFP8_E4M3 only");
    }
    DispatchHandle handle(std::make_shared<const DispatchHandle::Impl>(latencyContext_, context.epoch_, request));
    hierarchicalDispatch(output, outputScales, outputTopkIdx, outputTopkWeights, outputCount, input, topkIdx,
                         topkWeights, workload, allocationLayout.dispatchRecvBuffer_, context.deviceContext_, numBlocks,
                         stream);
    if (context.mrc_) {
      context.mrcStream_ = stream;
      context.mrcStreamBound_ = true;
      context.mrcDispatchOutstanding_ = true;
    }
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
    if (context.mrc_) {
      cudaStreamCaptureStatus capture;
      MSCCLPP_CUDATHROW(cudaStreamIsCapturing(stream, &capture));
      const int defaultCombineBlocks = std::min(DefaultLatencyCombineBlocks, context.deviceContext_.numSms_);
      if (capture != cudaStreamCaptureStatusNone || !context.mrcDispatchOutstanding_ || stream != context.mrcStream_ ||
          (request.numBlocks != 0 && request.numBlocks != DefaultLatencyCombineBlocks &&
           request.numBlocks != defaultCombineBlocks)) {
        EP_THROW("MRC EP combine requires the dispatch stream, default blocks and an outstanding eager dispatch");
      }
    }
    EP_HOST_ASSERT(numBlocks >= context.numRanks_);
    EP_HOST_ASSERT(input == allocationLayout.combineBuffer_);
    hierarchicalCombine(output, input, topkIdx, topkWeights, workload, mode, allocationLayout.combineBuffer_,
                        allocationLayout.dispatchRecvBuffer_, context.deviceContext_, numBlocks, stream);
    ++context.epoch_;
    if (context.mrc_) context.mrcDispatchOutstanding_ = false;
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
