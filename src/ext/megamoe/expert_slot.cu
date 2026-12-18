// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <cuda.h>

#include <atomic>
#include <bitset>
#include <chrono>
#include <cstdio>
#include <exception>
#include <mscclpp/gpu_utils.hpp>
#include <mscclpp/port_channel_device.hpp>
#include <mscclpp/proxy.hpp>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "megamoe.hpp"

namespace mscclpp::megamoe {
namespace {

constexpr auto ProxyDrainTimeout = std::chrono::seconds(30);
constexpr size_t MaxPayloadBytes = (size_t{1} << TriggerBitsSize) - 1;
constexpr size_t MaxSources = size_t{1} << TriggerBitsMemoryId;
constexpr MemoryId StagingId = 0;

__global__ void triggerC2CTransfer(BasePortChannelDeviceHandle<> channel, MemoryId sourceId, uint32_t bytes,
                                   const uint8_t* assigned, const bool* enabled, ExpertSlotState* state) {
  const bool transfer = assigned[sourceId] && (!enabled || *enabled);
  state->target = transfer ? ++state->issued : 0;
  // The following kernel can start independent work while this thread posts the request.
  cudaTriggerProgrammaticLaunchCompletion();
  if (transfer) channel.put(StagingId, sourceId, /*offset=*/0, bytes);
}

}  // namespace

struct ExpertSlot::Impl {
  Config config;
  int device;
  std::array<size_t, 4> sizes;
  size_t fc1Bytes, fc2Bytes;
  mscclpp::detail::UniqueGpuPtr<uint8_t> staging;
  mscclpp::detail::UniqueGpuPtr<uint8_t> assigned;
  mscclpp::detail::UniqueGpuPtr<ExpertSlotState> state;
  std::bitset<MaxSources> registered;
  std::array<mscclpp::detail::UniqueGpuHostPtr<uint8_t>, MaxSources> sources;
  CudaStreamWithFlags copyStream{cudaStreamNonBlocking};
  std::atomic<uint64_t> submitted{0};
  std::atomic<bool> failed{false};
  std::exception_ptr error;
  std::mutex sourceMutex;
  std::unique_ptr<Proxy> proxy;
  BasePortChannelDeviceHandle<> channel;

  size_t bytes() const { return fc1Bytes + fc2Bytes; }

  void copyProjection(const uint8_t* source, size_t offset, size_t size, uint64_t* ready, uint64_t ticket) {
    MSCCLPP_CUDATHROW(
        cudaMemcpyAsync(staging.get() + offset, source + offset, size, cudaMemcpyHostToDevice, copyStream));
    MSCCLPP_CUTHROW(
        cuStreamWriteValue64(copyStream, reinterpret_cast<CUdeviceptr>(ready), ticket, CU_STREAM_WRITE_VALUE_DEFAULT));
  }

  ProxyHandlerResult handleTransfer(ProxyTrigger msg) {
    try {
      std::lock_guard lock(sourceMutex);
      const auto sourceId = msg.fields.srcMemoryId;
      if (msg.fields.type != TriggerPut || msg.fields.dstMemoryId != StagingId || msg.fields.size != bytes() ||
          !sources[sourceId])
        throw std::runtime_error("Invalid MegaMoE expert transfer request");
      const auto* src = sources[sourceId].get();
      const uint64_t ticket = submitted.load() + 1;
      copyProjection(src, 0, fc1Bytes, &state->fc1Ready, ticket);
      copyProjection(src, fc1Bytes, fc2Bytes, &state->fc2Ready, ticket);
      submitted.store(ticket);
    } catch (const std::runtime_error&) {
      error = std::current_exception();
      failed.store(true);
      return ProxyHandlerResult::Stop;
    }
    return ProxyHandlerResult::Continue;
  }

  void checkError() const {
    if (failed.load()) std::rethrow_exception(error);
  }

  void drain() {
    // A rank can post a request but receive no routes, so kernel completion alone is insufficient.
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    uint64_t issued;
    MSCCLPP_CUDATHROW(cudaMemcpy(&issued, &state->issued, sizeof(issued), cudaMemcpyDeviceToHost));
    const auto deadline = std::chrono::steady_clock::now() + ProxyDrainTimeout;
    while (submitted.load() != issued) {
      checkError();
      if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("Timed out draining MegaMoE C2C posts");
      std::this_thread::yield();
    }
    MSCCLPP_CUDATHROW(cudaStreamSynchronize(copyStream));
  }
};

ExpertSlot::ExpertSlot(const Config& config) {
  validateConfig(config);
  const bool localExpert = config.worldSize == 1 && config.numExperts == 1 && !config.combineRouteWeights;
  if (config.computeOnly || localExpert) throw std::invalid_argument("ExpertSlot requires routed MegaMoE");
  const auto sizes = packedWeightBytes(config.weightDtype, config.hidden, config.intermediate, 1);
  const auto [fc1, fc1Scale, fc2, fc2Scale] = sizes;
  const size_t bytes = fc1 + fc1Scale + fc2 + fc2Scale;
  if (bytes > MaxPayloadBytes) throw std::invalid_argument("MegaMoE C2C expert exceeds the PortChannel payload limit");
  impl_ = std::make_unique<Impl>();
  auto& p = *impl_;
  MSCCLPP_CUDATHROW(cudaGetDevice(&p.device));
  p.config = config;
  p.sizes = sizes;
  p.fc1Bytes = fc1 + fc1Scale;
  p.fc2Bytes = fc2 + fc2Scale;
  p.staging = mscclpp::detail::gpuCallocUnique<uint8_t>(bytes);
  p.state = mscclpp::detail::gpuCallocUnique<ExpertSlotState>();
  // Registration must never relocate the flags referenced by captured trigger kernels.
  p.assigned = mscclpp::detail::gpuCallocUnique<uint8_t>(MaxSources);
  p.proxy = std::make_unique<Proxy>([&p](ProxyTrigger msg) { return p.handleTransfer(msg); });
  p.channel = BasePortChannelDeviceHandle<>(0, {}, p.proxy->fifo()->deviceHandle(), nullptr);
  p.proxy->start(true);
}

ExpertSlot::~ExpertSlot() {
  CudaDeviceGuard guard(impl_->device);
  impl_->proxy->stop();
  (void)cudaStreamSynchronize(impl_->copyStream);
  impl_.reset();
}

void ExpertSlot::validate(const Config& config, int device) const {
  const auto& slot = impl_->config;
  if (device != impl_->device || config.rank != slot.rank || config.worldSize != slot.worldSize ||
      config.numExperts != slot.numExperts || config.computeOnly || config.hidden != slot.hidden ||
      config.intermediate != slot.intermediate || config.weightDtype != slot.weightDtype ||
      config.mxfp8QuantFastMath != slot.mxfp8QuantFastMath)
    throw std::invalid_argument("ExpertSlot must match the rank, device and packed weight layout");
}

Weights ExpertSlot::weights() const {
  const auto [fc1Bytes, fc1ScaleBytes, fc2Bytes, fc2ScaleBytes] = impl_->sizes;
  auto* fc1 = impl_->staging.get();
  auto* fc2 = fc1 + fc1Bytes + fc1ScaleBytes;
  return {fc1, fc1 + fc1Bytes, fc2, fc2 + fc2Bytes};
}

std::array<size_t, 4> ExpertSlot::weightBytes() const { return impl_->sizes; }

ExpertSlotState* ExpertSlot::state() const { return impl_->state.get(); }

uint64_t ExpertSlot::submitted() const {
  impl_->checkError();
  return impl_->submitted.load();
}

Replica::Replica(std::shared_ptr<ExpertSlot> slot) : slot_(std::move(slot)) {
  if (!slot_) throw std::invalid_argument("A replica requires an ExpertSlot");
  auto& p = *slot_->impl_;
  std::lock_guard lock(p.sourceMutex);
  for (MemoryId id = 0; id < MaxSources; ++id) {
    if (p.registered.test(id)) continue;
    p.registered.set(id);
    sourceId_ = id;
    return;
  }
  throw std::runtime_error("ExpertSlot exhausted the PortChannel source ID space");
}

Replica::~Replica() {
  auto& p = *slot_->impl_;
  try {
    if (p.sources[sourceId_]) setWeights(nullptr);
    std::lock_guard lock(p.sourceMutex);
    p.registered.reset(sourceId_);
  } catch (const std::runtime_error& error) {
    // Never recycle an ID whose previous DMA may still be reading the source.
    std::fprintf(stderr, "MegaMoE could not release replica source %u: %s\n", sourceId_, error.what());
  }
}

void Replica::setWeights(const Weights* packed) {
  auto& p = *slot_->impl_;
  CudaDeviceGuard guard(p.device);
  p.drain();
  mscclpp::detail::UniqueGpuHostPtr<uint8_t> snapshot;
  if (packed) {
    snapshot = mscclpp::detail::gpuCallocHostUnique<uint8_t>(p.bytes());
    auto* dst = snapshot.get();
    const std::array parts{packed->fc1, packed->fc1Scale, packed->fc2, packed->fc2Scale};
    for (size_t i = 0; i < parts.size(); ++i) {
      MSCCLPP_CUDATHROW(cudaMemcpy(dst, parts[i], p.sizes[i], cudaMemcpyDefault));
      dst += p.sizes[i];
    }
  }
  std::lock_guard lock(p.sourceMutex);
  MSCCLPP_CUDATHROW(cudaMemsetAsync(p.assigned.get() + sourceId_, packed ? 1 : 0, 1, p.copyStream));
  MSCCLPP_CUDATHROW(cudaStreamSynchronize(p.copyStream));
  p.sources[sourceId_] = std::move(snapshot);
}

void Replica::launchTransfer(const bool* enabled, cudaStream_t stream) const {
  auto& p = *slot_->impl_;
  p.checkError();
  triggerC2CTransfer<<<1, 1, 0, stream>>>(p.channel, sourceId_, uint32_t(p.bytes()), p.assigned.get(), enabled,
                                          p.state.get());
  MSCCLPP_CUDATHROW(cudaGetLastError());
}

}  // namespace mscclpp::megamoe
