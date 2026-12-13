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

MoERuntime::~MoERuntime() noexcept(false) { close(); }

void MoERuntime::close() {
  if (latencyContext_) latencyContext_->close();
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
  };
  const char* setting = std::getenv("MSCCLPP_EP_MRC");
  Selection local{setting != nullptr && std::strcmp(setting, "0") != 0,
                  setting == nullptr || std::strcmp(setting, "0") == 0 || std::strcmp(setting, "1") == 0,
                  parseMrcReceiveVisibility(std::getenv("MSCCLPP_EP_MRC_RECEIVE_VISIBILITY")),
                  parseMrcWindowDepth(std::getenv("MSCCLPP_EP_MRC_WINDOW_DEPTH"))};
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
      if ((!context.isHierarchical_ && numRanks_ != numRanksPerIpcDomain_) ||
          (context.isHierarchical_ && numRanks_ != 2 * numRanksPerIpcDomain_) ||
          numRanksPerIpcDomain_ > MaxSingleDomainRanks || context.qpsPerPeer_ < 1 ||
          context.qpsPerPeer_ > MaxQpsPerPeer || context.maxTokensPerRank_ > 4096) {
        EP_THROW("MRC EP requires one IPC domain or two equal domains, qpsPerPeer in [1,4], capacity<=4096");
      }
    });
#if defined(MSCCLPP_GPUNETIO_SDK) && defined(USE_IBVERBS)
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
                                             CombineMode combineMode, int qpsPerPeer, int nTokensPerChunk,
                                             mscclpp::DataType combineInterDomainDtype) {
  return std::make_shared<MoERuntime>(communicator, mode, maxTokensPerRank, hidden, numExperts, numTopk, outputLayout,
                                      combineMode, qpsPerPeer, nTokensPerChunk, combineInterDomainDtype);
}

}  // namespace ep
}  // namespace mscclpp
