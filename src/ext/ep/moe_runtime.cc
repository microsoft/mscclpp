// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <mscclpp/ext/ep/moe_runtime.hpp>

#include "exception.hpp"
#include "moe_runtime_context.hpp"
#include "mrc.hpp"
#include "mrc_settings.hpp"

namespace mscclpp {
namespace ep {

MoERuntime::MoERuntime(mscclpp::Communicator& communicator, MoEMode mode, int maxTokensPerRank, int hidden,
                       int numExperts, int numTopk, DispatchLayout outputLayout, CombineMode combineMode)
    : MoERuntime(communicator, mode, maxTokensPerRank, hidden, numExperts, numTopk, outputLayout, combineMode, 4, 8,
                 mscclpp::DataType::FLOAT32) {}

MoERuntime::MoERuntime(mscclpp::Communicator& communicator, MoEMode mode, int maxTokensPerRank, int hidden,
                       int numExperts, int numTopk, DispatchLayout outputLayout, CombineMode combineMode,
                       int qpsPerPeer, int nTokensPerChunk, mscclpp::DataType combineInterDomainDtype)
    : communicator_(communicator),
      mode_(mode),
      rank_(communicator_.bootstrap()->getRank()),
      numRanks_(communicator_.bootstrap()->getNranks()),
      numRanksPerIpcDomain_(std::min(numRanks_, communicator_.bootstrap()->getNranksPerIpcDomain())) {
  EP_HOST_ASSERT(rank_ >= 0 && rank_ < numRanks_);
  EP_HOST_ASSERT(numRanksPerIpcDomain_ > 0);

  switch (mode_) {
    case MoEMode::LATENCY:
      latencyContext_ = std::make_shared<LatencyRuntimeContext>(
          communicator_, rank_, numRanks_, numRanksPerIpcDomain_, maxTokensPerRank, hidden, numExperts, numTopk,
          outputLayout, combineMode, qpsPerPeer, nTokensPerChunk, combineInterDomainDtype);
      available_ = latencyContext_->available_;
      numRanksPerIpcDomain_ = latencyContext_->numRanksPerIpcDomain_;
      break;
    case MoEMode::THROUGHPUT:
      throughputContext_ =
          std::make_shared<ThroughputRuntimeContext>(communicator_, rank_, numRanks_, numRanksPerIpcDomain_,
                                                     maxTokensPerRank, hidden, numExperts, numTopk, outputLayout);
      available_ = throughputContext_->available_;
      break;
    default:
      EP_THROW("Unsupported MoE runtime mode");
  }
}

MoERuntime::~MoERuntime() noexcept(false) {
  if (latencyContext_) latencyContext_->close(/*collective=*/false);
  if (throughputContext_) throughputContext_->close();
  available_ = false;
}

void MoERuntime::close(bool collective) {
  if (latencyContext_) latencyContext_->close(collective);
  if (throughputContext_) throughputContext_->close();
  available_ = false;
}

void MoERuntime::requireMode(MoEMode expected) const {
  if (mode_ != expected) {
    EP_THROW(expected == MoEMode::LATENCY ? "MoE runtime was not created with MoEMode::LATENCY"
                                          : "MoE runtime was not created with MoEMode::THROUGHPUT");
  }
}

void MoERuntime::initialize() {
  struct Selection {
    int enabled;
    int valid;
    int visibility;
    int windowDepth;
    int exchangeMode;
    int fused;
    int finishRdmaBarrier;
    int combineStream;
    int dispatchStream;
    int dispatchPdl;
    int workerBlocks;
    int combineWorkers;
    int dispatchCodec;
    int dispatchMinBytesPerQp;
    int combineCodec;
    int combineBf16;
    int combineSubWaves;
    int combineWaveSplits;
    int combineProfile;
    int ll16Threshold;
  };
  const char* setting = std::getenv("MSCCLPP_EP_MRC");
  Selection local{setting != nullptr && std::strcmp(setting, "0") != 0,
                  setting == nullptr || std::strcmp(setting, "0") == 0 || std::strcmp(setting, "1") == 0,
                  parseMrcReceiveVisibility(std::getenv("MSCCLPP_EP_MRC_RECEIVE_VISIBILITY")),
                  parseMrcWindowDepth(std::getenv("MSCCLPP_EP_MRC_WINDOW_DEPTH")),
                  parseMrcExchangeMode(std::getenv("MSCCLPP_EP_MRC_EXCHANGE_MODE")),
                  parseMrcFused(std::getenv("MSCCLPP_EP_MRC_FUSED")),
                  parseMrcFinishRdmaBarrier(std::getenv("MSCCLPP_EP_MRC_FINISH_RDMA_BARRIER")),
                  parseMrcCombineStream(std::getenv("MSCCLPP_EP_MRC_COMBINE_STREAM")),
                  parseMrcDispatchStream(std::getenv("MSCCLPP_EP_MRC_DISPATCH_STREAM")),
                  parseMrcDispatchPdl(std::getenv("MSCCLPP_EP_MRC_DISPATCH_PDL")),
                  parseMrcWorkerBlocks(std::getenv("MSCCLPP_EP_MRC_WORKER_BLOCKS")),
                  parseMrcCombineWorkers(std::getenv("MSCCLPP_EP_MRC_COMBINE_WORKERS")),
                  parseMrcDispatchCodec(std::getenv("MSCCLPP_EP_MRC_DISPATCH_CODEC")),
                  parseMrcDispatchMinBytesPerQp(std::getenv("MSCCLPP_EP_MRC_DISPATCH_MIN_BYTES_PER_QP")),
                  parseMrcCombineCodec(std::getenv("MSCCLPP_EP_MRC_COMBINE_CODEC")),
                  parseMrcCombineBf16(std::getenv("MSCCLPP_EP_MRC_COMBINE_BF16")),
                  parseMrcCombineSubWaves(std::getenv("MSCCLPP_EP_MRC_COMBINE_SUBWAVES")),
                  parseMrcCombineWaveSplits(std::getenv("MSCCLPP_EP_MRC_COMBINE_WAVE_SPLITS")),
                  parseMrcCombineProfile(std::getenv("MSCCLPP_EP_MRC_COMBINE_PROFILE")),
                  parseMrcLl16Threshold(std::getenv("MSCCLPP_EP_MRC_LL16_THRESHOLD"))};
  std::vector<Selection> selections(numRanks_);
  selections[rank_] = local;
  communicator_.bootstrap()->allGather(selections.data(), sizeof(local));
  for (const auto& selection : selections) {
    if (!selection.valid || selection.enabled != local.enabled) {
      EP_THROW("MSCCLPP_EP_MRC must be 0 or 1 and agree on every rank");
    }
    if (selection.visibility < 0 || selection.visibility != local.visibility ||
        (!selection.enabled && selection.visibility != 0)) {
      EP_THROW(
          "MSCCLPP_EP_MRC_RECEIVE_VISIBILITY must be explicit or implicit and agree on every rank; "
          "implicit requires MSCCLPP_EP_MRC=1");
    }
    if (selection.windowDepth < 1 || selection.windowDepth != local.windowDepth ||
        (!selection.enabled && selection.windowDepth != 1)) {
      EP_THROW("MSCCLPP_EP_MRC_WINDOW_DEPTH must be 1..8 and agree on every rank; depth>1 requires MSCCLPP_EP_MRC=1");
    }
    if (selection.exchangeMode < 0 || selection.exchangeMode != local.exchangeMode ||
        (!selection.enabled && selection.exchangeMode != 0)) {
      EP_THROW(
          "MSCCLPP_EP_MRC_EXCHANGE_MODE must be windowed, direct, or direct-fused and agree on every rank; "
          "direct modes require MSCCLPP_EP_MRC=1");
    }
    if (selection.fused < 0 || selection.fused != local.fused || (!selection.enabled && selection.fused != 0)) {
      EP_THROW("MSCCLPP_EP_MRC_FUSED must be 0 or 1 and agree on every rank; fused=1 requires MSCCLPP_EP_MRC=1");
    }
    if (selection.finishRdmaBarrier < 0 || selection.finishRdmaBarrier != local.finishRdmaBarrier ||
        (selection.fused == 0 && selection.finishRdmaBarrier != 0)) {
      EP_THROW(
          "MSCCLPP_EP_MRC_FINISH_RDMA_BARRIER must be 0 or 1 and agree on every rank; "
          "requires MSCCLPP_EP_MRC_FUSED=1");
    }
    if (selection.combineStream < 0 || selection.combineStream != local.combineStream ||
        (selection.combineStream == 1 && (selection.fused == 0 || selection.exchangeMode < 1))) {
      EP_THROW(
          "MSCCLPP_EP_MRC_COMBINE_STREAM must be 0 or 1 and agree on every rank; "
          "requires MSCCLPP_EP_MRC_FUSED=1 and direct or direct-fused exchange mode");
    }
    if (selection.dispatchStream < 0 || selection.dispatchStream != local.dispatchStream ||
        (selection.dispatchStream == 1 && (!selection.enabled || selection.fused == 0 || selection.exchangeMode < 1))) {
      EP_THROW(
          "MSCCLPP_EP_MRC_DISPATCH_STREAM must be 0 or 1 and agree on every rank; "
          "requires MSCCLPP_EP_MRC=1, MSCCLPP_EP_MRC_FUSED=1, and direct or direct-fused exchange mode");
    }
    if (selection.dispatchPdl < 0 || selection.dispatchPdl != local.dispatchPdl ||
        (selection.dispatchPdl == 1 &&
         (!selection.enabled || selection.fused == 0 || selection.exchangeMode < 1 || selection.dispatchStream == 1))) {
      EP_THROW(
          "MSCCLPP_EP_MRC_DISPATCH_PDL must be 0 or 1 and agree on every rank; "
          "requires MSCCLPP_EP_MRC=1, MSCCLPP_EP_MRC_FUSED=1, direct or direct-fused exchange mode, "
          "and MSCCLPP_EP_MRC_DISPATCH_STREAM=0");
    }
    if (selection.workerBlocks < 0 || selection.workerBlocks != local.workerBlocks ||
        (!selection.enabled && selection.workerBlocks != 0)) {
      EP_THROW(
          "MSCCLPP_EP_MRC_WORKER_BLOCKS must be an integer in [1,128] and agree on every rank; "
          "requires MSCCLPP_EP_MRC=1");
    }
    if (selection.combineWorkers < 0 || selection.combineWorkers != local.combineWorkers ||
        (!selection.enabled && selection.combineWorkers != 0)) {
      EP_THROW(
          "MSCCLPP_EP_MRC_COMBINE_WORKERS must be an integer in [1,128] and agree on every rank; "
          "requires MSCCLPP_EP_MRC=1");
    }
    if (selection.dispatchCodec < 0 || selection.dispatchCodec != local.dispatchCodec ||
        (selection.dispatchCodec == 1 && (!selection.enabled || selection.exchangeMode < 1 || selection.fused == 0))) {
      EP_THROW(
          "MSCCLPP_EP_MRC_DISPATCH_CODEC must be 0 or 1 and agree on every rank; "
          "requires MSCCLPP_EP_MRC=1, direct/direct-fused exchange, and MSCCLPP_EP_MRC_FUSED=1");
    }
    if (selection.dispatchMinBytesPerQp < 0 || selection.dispatchMinBytesPerQp != local.dispatchMinBytesPerQp) {
      EP_THROW("MSCCLPP_EP_MRC_DISPATCH_MIN_BYTES_PER_QP must be an integer in [0, 1<<30] and agree on every rank");
    }
    if (selection.combineCodec < 0 || selection.combineCodec != local.combineCodec ||
        (selection.combineCodec == 1 &&
         (!selection.enabled || selection.exchangeMode < 1 || selection.fused == 0 || selection.combineStream == 0)) ||
        (selection.combineCodec == 2 && !selection.enabled)) {
      EP_THROW(
          "MSCCLPP_EP_MRC_COMBINE_CODEC must be 0, 1/ex16, or bf16 and agree on every rank; "
          "1/ex16 requires MSCCLPP_EP_MRC=1, direct/direct-fused exchange, MSCCLPP_EP_MRC_FUSED=1, and "
          "MSCCLPP_EP_MRC_COMBINE_STREAM=1; bf16 requires MSCCLPP_EP_MRC=1");
    }
    if (selection.combineBf16 < 0 || selection.combineBf16 != local.combineBf16 ||
        (selection.combineBf16 == 1 && !selection.enabled)) {
      EP_THROW("MSCCLPP_EP_MRC_COMBINE_BF16 must be 0 or 1 and agree on every rank; requires MSCCLPP_EP_MRC=1");
    }
    if (selection.combineCodec == 1 && selection.combineBf16 == 1) {
      EP_THROW("MSCCLPP_EP_MRC_COMBINE_CODEC=1 cannot be combined with MSCCLPP_EP_MRC_COMBINE_BF16=1");
    }
    if (selection.combineSubWaves < 0 || selection.combineSubWaves != local.combineSubWaves ||
        (!selection.enabled && selection.combineSubWaves != 0)) {
      EP_THROW(
          "MSCCLPP_EP_MRC_COMBINE_SUBWAVES must be 0/auto, 1, 2, or 4 and agree on every rank; "
          "requires MSCCLPP_EP_MRC=1");
    }
    if (selection.combineWaveSplits < 0 || selection.combineWaveSplits != local.combineWaveSplits ||
        (!selection.enabled && selection.combineWaveSplits != 1)) {
      EP_THROW(
          "MSCCLPP_EP_MRC_COMBINE_WAVE_SPLITS must be 0, 1, or 2 and agree on every rank; "
          "requires MSCCLPP_EP_MRC=1");
    }
    if (selection.combineProfile < 0 || selection.combineProfile != local.combineProfile ||
        (!selection.enabled && selection.combineProfile != 0)) {
      EP_THROW("MSCCLPP_EP_MRC_COMBINE_PROFILE must be 0 or 1 and agree on every rank; requires MSCCLPP_EP_MRC=1");
    }
    if (selection.ll16Threshold < 0 || selection.ll16Threshold != local.ll16Threshold) {
      EP_THROW("MSCCLPP_EP_MRC_LL16_THRESHOLD must be an integer in [0, 65536] and agree on every rank");
    }
  }
  if (local.enabled) {
    gatewayStage(communicator_, true, "configuration", [&] {
#if !defined(MSCCLPP_GPUNETIO_SDK) || !defined(USE_IBVERBS)
      EP_THROW("MSCCLPP_EP_MRC requires the CUDA+IB DOCA SDK provider");
#endif
      if (mode_ != MoEMode::LATENCY) EP_THROW("MRC EP requires LATENCY mode");
      const auto& context = *latencyContext_;
      if (local.visibility == 1 && !context.isHierarchical_) {
        EP_THROW("Implicit MRC receive visibility requires two IPC domains");
      }
      if (local.windowDepth > 1 && !context.isHierarchical_) {
        EP_THROW("MRC window depth>1 requires two IPC domains");
      }
      if (local.exchangeMode >= 1 && !context.isHierarchical_) {
        EP_THROW("Direct MRC exchange mode requires two IPC domains");
      }
      if (local.fused == 1 && !context.isHierarchical_) {
        EP_THROW("MSCCLPP_EP_MRC_FUSED=1 requires two IPC domains");
      }
      if (local.dispatchCodec == 1 && !context.isHierarchical_) {
        EP_THROW("MSCCLPP_EP_MRC_DISPATCH_CODEC=1 requires two IPC domains");
      }
      if (local.combineCodec == 1 && !context.isHierarchical_) {
        EP_THROW("MSCCLPP_EP_MRC_COMBINE_CODEC=1 requires two IPC domains");
      }
      if ((local.combineCodec == 2 || local.combineBf16 == 1) && !context.isHierarchical_) {
        EP_THROW("BF16 inter-domain combine requires two IPC domains");
      }
      if (local.combineCodec == 1 && context.combineInterDomainDtype_ != mscclpp::DataType::FLOAT32) {
        EP_THROW("MSCCLPP_EP_MRC_COMBINE_CODEC=1 requires FLOAT32 inter-domain combine dtype");
      }
      if ((!context.isHierarchical_ && numRanks_ != numRanksPerIpcDomain_) ||
          (context.isHierarchical_ && numRanks_ != 2 * numRanksPerIpcDomain_) ||
          numRanksPerIpcDomain_ > MaxSingleDomainRanks || context.qpsPerPeer_ < 1 ||
          context.qpsPerPeer_ > MaxQpsPerPeer || context.maxTokensPerRank_ > 4096) {
        EP_THROW("MRC EP requires one IPC domain or two equal domains, qpsPerPeer in [1,4], capacity<=4096");
      }
    });
#if defined(MSCCLPP_GPUNETIO_SDK) && defined(USE_IBVERBS)
    if (resolveMrcCombineInterDomainBf16(latencyContext_->combineInterDomainDtype_ == mscclpp::DataType::BFLOAT16,
                                         local.combineCodec, local.combineBf16)) {
      latencyContext_->combineInterDomainDtype_ = mscclpp::DataType::BFLOAT16;
    }
    struct Configuration {
      std::array<int, 11> values;
      std::array<char, 256> hostname;
      cudaUUID_t uuid;
    };
    Configuration configuration{};
    gatewayStage(communicator_, true, "device identity", [&] {
      const auto& context = *latencyContext_;
      configuration.values = {static_cast<int>(mode_),
                              numRanksPerIpcDomain_,
                              context.maxTokensPerRank_,
                              context.hidden_,
                              context.numExperts_,
                              context.numTopk_,
                              static_cast<int>(context.outputLayout_),
                              static_cast<int>(context.combineMode_),
                              context.nTokensPerChunk_,
                              static_cast<int>(context.combineInterDomainDtype_),
                              context.qpsPerPeer_};
      if (gethostname(configuration.hostname.data(), configuration.hostname.size()) != 0) {
        EP_THROW("Cannot identify MRC EP physical node");
      }
      cudaDeviceProp properties{};
      MSCCLPP_CUDATHROW(cudaGetDeviceProperties(&properties, context.deviceId_));
      configuration.uuid = properties.uuid;
    });
    std::vector<Configuration> configurations(numRanks_);
    configurations[rank_] = configuration;
    communicator_.bootstrap()->allGather(configurations.data(), sizeof(configuration));
    gatewayStage(communicator_, true, "topology", [&] {
      for (int rank = 0; rank < numRanks_; ++rank) {
        const auto& peer = configurations[rank];
        if (peer.values != configuration.values) EP_THROW("MRC EP dimensions and modes must agree on every rank");
        const bool sameDomain = rank / numRanksPerIpcDomain_ == rank_ / numRanksPerIpcDomain_;
        const bool sameNode = peer.hostname == configuration.hostname;
        if (sameNode && !sameDomain) EP_THROW("MRC EP cannot split a physical node across IPC domains");
        if (rank != rank_ && std::memcmp(&configuration.uuid, &peer.uuid, sizeof(peer.uuid)) == 0) {
          EP_THROW("MRC EP requires distinct physical GPUs");
        }
        if (rank == rank_ || !sameNode) continue;
        int count = 0;
        MSCCLPP_CUDATHROW(cudaGetDeviceCount(&count));
        bool accessible = false;
        for (int device = 0; device < count; ++device) {
          cudaDeviceProp properties{};
          MSCCLPP_CUDATHROW(cudaGetDeviceProperties(&properties, device));
          if (std::memcmp(&properties.uuid, &peer.uuid, sizeof(peer.uuid)) != 0) continue;
          if (device == latencyContext_->deviceId_) EP_THROW("MRC EP requires distinct physical GPUs");
          int canAccess = 0;
          MSCCLPP_CUDATHROW(cudaDeviceCanAccessPeer(&canAccess, latencyContext_->deviceId_, device));
          accessible = canAccess != 0;
        }
        if (!accessible) EP_THROW("MRC EP requires visible IPC-accessible local peers");
      }
    });
    latencyContext_->mrc_ = latencyContext_->isHierarchical_;
    latencyContext_->mrcDirectExchange_ = latencyContext_->isHierarchical_ && local.exchangeMode >= 1;
    latencyContext_->mrcDirectFused_ = latencyContext_->isHierarchical_ && local.exchangeMode == 2;
    latencyContext_->mrcFused_ = latencyContext_->mrc_ && local.fused == 1;
    latencyContext_->mrcFinishRdmaBarrier_ = latencyContext_->mrcFused_ && local.finishRdmaBarrier == 1;
    latencyContext_->mrcCombineStream_ =
        latencyContext_->mrcFused_ && latencyContext_->mrcDirectExchange_ && local.combineStream == 1;
    latencyContext_->mrcDispatchStream_ =
        latencyContext_->mrcFused_ && latencyContext_->mrcDirectExchange_ && local.dispatchStream == 1;
    latencyContext_->mrcDispatchPdl_ =
        latencyContext_->mrcFused_ && latencyContext_->mrcDirectExchange_ && local.dispatchPdl == 1;
    latencyContext_->mrcWorkerBlocks_ = local.workerBlocks;
    latencyContext_->mrcCombineWorkers_ = local.combineWorkers;
    latencyContext_->mrcCombineSubWaves_ = resolveMrcCombineSubWaves(
        local.combineSubWaves, latencyContext_->combineInterDomainDtype_ == mscclpp::DataType::BFLOAT16);
    latencyContext_->mrcCombineWaveSplits_ = local.combineWaveSplits;
    latencyContext_->mrcCombineProfile_ = latencyContext_->mrcCombineStream_ && local.combineProfile == 1;
    latencyContext_->mrcDispatchCodec_ =
        latencyContext_->mrcDirectExchange_ && latencyContext_->mrcFused_ && local.dispatchCodec == 1;
    latencyContext_->mrcDispatchMinBytesPerQp_ = static_cast<uint32_t>(local.dispatchMinBytesPerQp);
    latencyContext_->mrcCombineCodec_ = latencyContext_->mrcCombineStream_ && local.combineCodec == 1;
    latencyContext_->mrcLl16ThresholdBytes_ = static_cast<uint64_t>(local.ll16Threshold);
    latencyContext_->mrcReceiveVisibility_ =
        local.visibility == 1 ? ReceiveVisibility::Implicit : ReceiveVisibility::Explicit;
    latencyContext_->mrcWindowDepth_ = local.windowDepth;
#endif
  }
  switch (mode_) {
    case MoEMode::LATENCY:
      latencyContext_->initialize();
      return;
    case MoEMode::THROUGHPUT:
      throughputContext_->initialize();
      return;
    default:
      EP_THROW("Unsupported MoE runtime mode");
  }
}

void* MoERuntime::outputTopkIdsBuffer() const {
  if (mode_ == MoEMode::THROUGHPUT) {
    const auto& context = *throughputContext_;
    EP_HOST_ASSERT(context.deviceContext_.devicePtr_ != nullptr);
    return context.storageLayout().outputTopkIdsBuffer_;
  }
  requireMode(MoEMode::LATENCY);
  const auto& context = *latencyContext_;
  EP_HOST_ASSERT(context.outputLayout_ == DispatchLayout::RANK_MAJOR);
  EP_HOST_ASSERT(context.symmetricBuffer_ != nullptr);
  return context.storageLayout().rankMajorTopkIdsBuffer_;
}

void* MoERuntime::outputTopkWeightsBuffer() const {
  if (mode_ == MoEMode::THROUGHPUT) {
    const auto& context = *throughputContext_;
    EP_HOST_ASSERT(context.deviceContext_.devicePtr_ != nullptr);
    return context.storageLayout().outputTopkWeightsBuffer_;
  }
  requireMode(MoEMode::LATENCY);
  const auto& context = *latencyContext_;
  EP_HOST_ASSERT(context.outputLayout_ == DispatchLayout::RANK_MAJOR);
  EP_HOST_ASSERT(context.symmetricBuffer_ != nullptr);
  return context.storageLayout().rankMajorTopkWeightsBuffer_;
}

void* MoERuntime::outputScalesBuffer() const {
  if (mode_ == MoEMode::THROUGHPUT) {
    const auto& context = *throughputContext_;
    EP_HOST_ASSERT(context.deviceContext_.devicePtr_ != nullptr);
    return context.storageLayout().outputScalesBuffer_;
  }
  requireMode(MoEMode::LATENCY);
  const auto& context = *latencyContext_;
  EP_HOST_ASSERT(context.outputLayout_ == DispatchLayout::RANK_MAJOR);
  EP_HOST_ASSERT(context.symmetricBuffer_ != nullptr);
  return context.storageLayout().rankMajorScalesBuffer_;
}

void* MoERuntime::dispatchOutputBuffer() const {
  switch (mode_) {
    case MoEMode::LATENCY: {
      const auto& context = *latencyContext_;
      EP_HOST_ASSERT(context.symmetricBuffer_ != nullptr);
      return context.storageLayout().dispatchOutputBuffer_;
    }
    case MoEMode::THROUGHPUT: {
      const auto& context = *throughputContext_;
      EP_HOST_ASSERT(context.deviceContext_.devicePtr_ != nullptr);
      return context.storageLayout().recvBuffer_;
    }
    default:
      EP_THROW("Unsupported MoE runtime mode");
  }
}

void* MoERuntime::combineInputBuffer() const {
  switch (mode_) {
    case MoEMode::LATENCY: {
      const auto& context = *latencyContext_;
      EP_HOST_ASSERT(context.outputLayout_ == DispatchLayout::RANK_MAJOR);
      EP_HOST_ASSERT(context.symmetricBuffer_ != nullptr);
      return context.storageLayout().combineBuffer_;
    }
    case MoEMode::THROUGHPUT: {
      const auto& context = *throughputContext_;
      EP_HOST_ASSERT(context.deviceContext_.devicePtr_ != nullptr);
      return context.storageLayout().combineBuffer_;
    }
    default:
      EP_THROW("Unsupported MoE runtime mode");
  }
}

DispatchHandle MoERuntime::dispatch(const DispatchRequest& request) {
  switch (mode_) {
    case MoEMode::LATENCY: {
      const auto* latencyRequest = std::get_if<LatencyDispatchRequest>(&request.value_);
      if (latencyRequest == nullptr) {
        EP_THROW("Latency runtime requires a latency dispatch request");
      }
      return launchLatencyDispatch(*latencyRequest);
    }
    case MoEMode::THROUGHPUT: {
      const auto* throughputRequest = std::get_if<ThroughputDispatchRequest>(&request.value_);
      if (throughputRequest == nullptr) {
        EP_THROW("Throughput runtime requires a throughput dispatch request");
      }
      return launchThroughputDispatch(*throughputRequest);
    }
    default:
      EP_THROW("Unsupported MoE runtime mode");
  }
}

void MoERuntime::combine(const CombineRequest& request) {
  switch (mode_) {
    case MoEMode::LATENCY: {
      const auto* latencyRequest = std::get_if<LatencyCombineRequest>(&request.value_);
      if (latencyRequest == nullptr) {
        EP_THROW("Latency runtime requires a latency combine request");
      }
      launchLatencyCombine(*latencyRequest);
      return;
    }
    case MoEMode::THROUGHPUT: {
      const auto* throughputRequest = std::get_if<ThroughputCombineRequest>(&request.value_);
      if (throughputRequest == nullptr) {
        EP_THROW("Throughput runtime requires a throughput combine request");
      }
      launchThroughputCombine(*throughputRequest);
      return;
    }
    default:
      EP_THROW("Unsupported MoE runtime mode");
  }
}

std::shared_ptr<MoERuntime> createMoERuntime(mscclpp::Communicator& communicator, MoEMode mode, int maxTokensPerRank,
                                             int hidden, int numExperts, int numTopk, DispatchLayout outputLayout,
                                             CombineMode combineMode) {
  return createMoERuntime(communicator, mode, maxTokensPerRank, hidden, numExperts, numTopk, outputLayout, combineMode,
                          4, 8, mscclpp::DataType::FLOAT32);
}

std::shared_ptr<MoERuntime> createMoERuntime(mscclpp::Communicator& communicator, MoEMode mode, int maxTokensPerRank,
                                             int hidden, int numExperts, int numTopk, DispatchLayout outputLayout,
                                             CombineMode combineMode, int qpsPerPeer, int nTokensPerChunk,
                                             mscclpp::DataType combineInterDomainDtype) {
  return std::make_shared<MoERuntime>(communicator, mode, maxTokensPerRank, hidden, numExperts, numTopk, outputLayout,
                                      combineMode, qpsPerPeer, nTokensPerChunk, combineInterDomainDtype);
}

}  // namespace ep
}  // namespace mscclpp
