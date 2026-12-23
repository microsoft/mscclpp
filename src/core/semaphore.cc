// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

#include <mscclpp/gpu_utils.hpp>
#include <mscclpp/semaphore.hpp>

#include "api.h"
#include "atomic.hpp"
#include "connection.hpp"
#include "context.hpp"
#include "logger.hpp"
#include "registered_memory.hpp"
#include "serialization.hpp"

namespace mscclpp {

struct SemaphoreStub::Impl {
  Impl(const Connection& connection);

  Impl(const RegisteredMemory& idMemory, const Device& device);

  Impl(const std::vector<char>& data);

  std::shared_ptr<uint64_t> gpuCallocToken(std::shared_ptr<Context> context);

  Connection connection_;
  std::shared_ptr<uint64_t> token_;
  RegisteredMemory idMemory_;
  Device device_;
};

std::shared_ptr<uint64_t> SemaphoreStub::Impl::gpuCallocToken([[maybe_unused]] std::shared_ptr<Context> context) {
#if (CUDA_NVLS_API_AVAILABLE)
  if (isNvlsSupported()) {
    return context->pimpl_->getToken();
  }
#endif  // CUDA_NVLS_API_AVAILABLE
#if defined(MSCCLPP_USE_ROCM)
  return detail::gpuCallocUncachedShared<uint64_t>();
#else   // !defined(MSCCLPP_USE_ROCM)
  return detail::gpuCallocShared<uint64_t>();
#endif  // !defined(MSCCLPP_USE_ROCM)
}

SemaphoreStub::Impl::Impl(const Connection& connection) : connection_(connection) {
  // Allocate a semaphore ID on the local device
  const Device& localDevice = connection_.localDevice();
  if (localDevice.type == DeviceType::CPU) {
    token_ = std::make_shared<uint64_t>(0);
  } else if (localDevice.type == DeviceType::GPU) {
    if (localDevice.id < 0) {
      THROW(CONN, Error, ErrorCode::InvalidUsage, "Local GPU ID is not provided");
    }
    CudaDeviceGuard deviceGuard(localDevice.id);
    if (BaseConnection::getImpl(connection_)->isImmediateBackend()) {
      token_ = detail::gpuCallocShared<uint64_t>(sizeof(detail::ImmediateMailbox) / sizeof(uint64_t));
    } else {
      token_ = gpuCallocToken(connection_.context());
    }
  } else {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "Unsupported local device type");
  }
  const size_t bytes =
      BaseConnection::getImpl(connection_)->isImmediateBackend() ? sizeof(detail::ImmediateMailbox) : sizeof(uint64_t);
  idMemory_ = std::move(connection_.context()->registerMemory(token_.get(), bytes, connection_.transport()));
}

SemaphoreStub::Impl::Impl(const RegisteredMemory& idMemory, const Device& device)
    : idMemory_(idMemory), device_(device) {}

SemaphoreStub::SemaphoreStub(std::shared_ptr<Impl> pimpl) : pimpl_(std::move(pimpl)) {}

MSCCLPP_API_CPP SemaphoreStub::SemaphoreStub(const Connection& connection)
    : pimpl_(std::make_shared<Impl>(connection)) {}

MSCCLPP_API_CPP std::vector<char> SemaphoreStub::serialize() const {
  auto data = pimpl_->idMemory_.serialize();
  detail::serialize(data, pimpl_->device_);
  return data;
}

MSCCLPP_API_CPP SemaphoreStub SemaphoreStub::deserialize(const std::vector<char>& data) {
  Device device;
  auto memEnd = data.end() - sizeof(device);
  RegisteredMemory idMemory(std::make_shared<RegisteredMemory::Impl>(data.begin(), memEnd));
  auto it = detail::deserialize(memEnd, device);
  if (it != data.end()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "SemaphoreStub deserialize failed");
  }
  return SemaphoreStub(std::make_shared<Impl>(std::move(idMemory), device));
}

MSCCLPP_API_CPP const RegisteredMemory& SemaphoreStub::memory() const { return pimpl_->idMemory_; }

struct Semaphore::Impl {
  Impl(const SemaphoreStub& localStub, const RegisteredMemory& remoteStubMemory)
      : localStub_(localStub), remoteStubMemory_(remoteStubMemory) {}

  SemaphoreStub localStub_;
  RegisteredMemory remoteStubMemory_;
};

Semaphore::Semaphore(const SemaphoreStub& localStub, const SemaphoreStub& remoteStub) {
  auto remoteMemImpl = remoteStub.memory().pimpl_;
  if (remoteMemImpl->hostHash == getHostHash() && remoteMemImpl->pidHash == getPidHash()) {
    pimpl_ = std::make_shared<Impl>(localStub, RegisteredMemory::deserialize(remoteStub.memory().serialize()));
  } else {
    pimpl_ = std::make_shared<Impl>(localStub, remoteStub.memory());
  }
}

MSCCLPP_API_CPP Connection& Semaphore::connection() { return pimpl_->localStub_.pimpl_->connection_; }

MSCCLPP_API_CPP const RegisteredMemory& Semaphore::localMemory() const { return pimpl_->localStub_.memory(); }

MSCCLPP_API_CPP const RegisteredMemory& Semaphore::remoteMemory() const { return pimpl_->remoteStubMemory_; }

static Semaphore buildSemaphoreFromConnection(Communicator& communicator, const Connection& connection) {
  auto semaphoreFuture =
      communicator.buildSemaphore(connection, communicator.remoteRankOf(connection), communicator.tagOf(connection));
  return semaphoreFuture.get();
}

MSCCLPP_API_CPP Host2DeviceSemaphore::Host2DeviceSemaphore(const Semaphore& semaphore)
    : semaphore_(semaphore),
      expectedInboundToken_(detail::gpuCallocUnique<uint64_t>()),
      outboundToken_(std::make_unique<uint64_t>()) {
  if (connection().localDevice().type != DeviceType::GPU) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "Local endpoint device type of Host2DeviceSemaphore should be GPU");
  }
  auto connImpl = BaseConnection::getImpl(connection());
  if (connImpl->isImmediateBackend()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage,
          "Host2DeviceSemaphore does not support DeviceNoAtomic connections; use PortDevice2DeviceSemaphore with "
          "BasePortChannel::deviceHandle<PortChannelBackend::DeviceNoAtomic>() or "
          "PortChannel::deviceHandle<PortChannelBackend::DeviceNoAtomic>()");
  }
  if (connImpl->isSignalForwarding()) {
    // Signal forwarding (HostNoAtomic): the receiver's recv thread polls the recv CQ for
    // WRITE_WITH_IMM completions, then forwards the token to inboundToken_ via GDRCopy.
    CudaDeviceGuard deviceGuard(connection().localDevice().id);
#if defined(MSCCLPP_USE_ROCM)
    inboundToken_ = detail::gpuCallocUncachedShared<uint64_t>();
#else
    inboundToken_ = detail::gpuCallocShared<uint64_t>();
#endif
    connImpl->startSignalForwarding(inboundToken_);
  }
  // When isSignalForwarding() is false (atomic mode), inboundToken_ stays null
  // and the GPU polls the SemaphoreStub token directly (the NIC atomic target).
}

MSCCLPP_API_CPP Host2DeviceSemaphore::Host2DeviceSemaphore(Communicator& communicator, const Connection& connection)
    : Host2DeviceSemaphore(buildSemaphoreFromConnection(communicator, connection)) {}

MSCCLPP_API_CPP Host2DeviceSemaphore::~Host2DeviceSemaphore() {
  if (inboundToken_) {
    // Clear the connection's signal forwarding destination (and GdrMap)
    // before inboundToken_ is freed, to avoid use-after-free on the pinned GPU memory.
    BaseConnection::getImpl(connection())->stopSignalForwarding();
  }
}

MSCCLPP_API_CPP Connection& Host2DeviceSemaphore::connection() { return semaphore_.connection(); }

MSCCLPP_API_CPP void Host2DeviceSemaphore::signal() {
  connection().updateAndSync(semaphore_.remoteMemory(), 0, outboundToken_.get(), *outboundToken_ + 1);
}

MSCCLPP_API_CPP Host2DeviceSemaphore::DeviceHandle Host2DeviceSemaphore::deviceHandle() const {
  Host2DeviceSemaphore::DeviceHandle device;
  // If inboundToken_ is allocated (signal forwarding mode), the GPU polls it.
  // Otherwise (atomic mode), the GPU polls the SemaphoreStub token directly,
  // which is the same address targeted by the NIC's atomic operation.
  device.inboundToken =
      inboundToken_ ? inboundToken_.get() : reinterpret_cast<uint64_t*>(semaphore_.localMemory().data());
  device.expectedInboundToken = expectedInboundToken_.get();
  return device;
}

MSCCLPP_API_CPP Host2HostSemaphore::Host2HostSemaphore(const Semaphore& semaphore)
    : semaphore_(semaphore),
      expectedInboundToken_(std::make_unique<uint64_t>()),
      outboundToken_(std::make_unique<uint64_t>()) {
  if (connection().transport() == Transport::CudaIpc) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "Host2HostSemaphore cannot be used with CudaIpc transport");
  }
  if (connection().localDevice().type != DeviceType::CPU) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "Local endpoint device type of Host2HostSemaphore should be CPU");
  }
  auto connImpl = BaseConnection::getImpl(connection());
  if (connImpl->isImmediateBackend()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "Host2HostSemaphore does not support DeviceNoAtomic connections");
  }
  if (connImpl->isSignalForwarding()) {
    // Signal forwarding mode: tell the recv thread where to write the incoming token.
    // Non-owning shared_ptr: Host2HostSemaphore outlives the connection, so the memory stays valid.
    auto token =
        std::shared_ptr<uint64_t>(reinterpret_cast<uint64_t*>(semaphore_.localMemory().data()), [](uint64_t*) {});
    connImpl->startSignalForwarding(std::move(token));
  }
}

MSCCLPP_API_CPP Host2HostSemaphore::Host2HostSemaphore(Communicator& communicator, const Connection& connection)
    : Host2HostSemaphore(buildSemaphoreFromConnection(communicator, connection)) {}

MSCCLPP_API_CPP Connection& Host2HostSemaphore::connection() { return semaphore_.connection(); }

MSCCLPP_API_CPP void Host2HostSemaphore::signal() {
  connection().updateAndSync(semaphore_.remoteMemory(), 0, outboundToken_.get(), *outboundToken_ + 1);
}

MSCCLPP_API_CPP bool Host2HostSemaphore::poll() {
  bool signaled = (atomicLoad(reinterpret_cast<uint64_t*>(semaphore_.localMemory().data()), memoryOrderAcquire) >
                   (*expectedInboundToken_));
  if (signaled) (*expectedInboundToken_) += 1;
  return signaled;
}

MSCCLPP_API_CPP void Host2HostSemaphore::wait(int64_t maxSpinCount) {
  (*expectedInboundToken_) += 1;
  int64_t spinCount = 0;
  while (atomicLoad(reinterpret_cast<uint64_t*>(semaphore_.localMemory().data()), memoryOrderAcquire) <
         (*expectedInboundToken_)) {
    if (maxSpinCount >= 0 && spinCount++ == maxSpinCount) {
      THROW(CONN, Error, ErrorCode::Timeout, "Host2HostSemaphore::wait timed out");
    }
  }
}

MSCCLPP_API_CPP MemoryDevice2DeviceSemaphore::MemoryDevice2DeviceSemaphore(const Semaphore& semaphore)
    : semaphore_(semaphore), expectedInboundToken_(detail::gpuCallocUnique<uint64_t>()) {
  if (connection().localDevice().type != DeviceType::GPU) {
    THROW(CONN, Error, ErrorCode::InvalidUsage,
          "Local endpoint device type of MemoryDevice2DeviceSemaphore should be GPU");
  }
  if (BaseConnection::getImpl(connection())->isImmediateBackend()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage,
          "MemoryDevice2DeviceSemaphore does not support DeviceNoAtomic connections; use PortDevice2DeviceSemaphore "
          "with BasePortChannel::deviceHandle<PortChannelBackend::DeviceNoAtomic>() or "
          "PortChannel::deviceHandle<PortChannelBackend::DeviceNoAtomic>()");
  }
}

MSCCLPP_API_CPP MemoryDevice2DeviceSemaphore::MemoryDevice2DeviceSemaphore(Communicator& communicator,
                                                                           const Connection& connection)
    : MemoryDevice2DeviceSemaphore(buildSemaphoreFromConnection(communicator, connection)) {}

MSCCLPP_API_CPP Connection& MemoryDevice2DeviceSemaphore::connection() { return semaphore_.connection(); }

MSCCLPP_API_CPP MemoryDevice2DeviceSemaphore::DeviceHandle MemoryDevice2DeviceSemaphore::deviceHandle() const {
  MemoryDevice2DeviceSemaphore::DeviceHandle device;
  device.remoteInboundToken = reinterpret_cast<uint64_t*>(semaphore_.remoteMemory().data());
  device.inboundToken = reinterpret_cast<uint64_t*>(semaphore_.localMemory().data());
  device.expectedInboundToken = expectedInboundToken_.get();
  return device;
};

MSCCLPP_API_CPP PortDevice2DeviceSemaphore::PortDevice2DeviceSemaphore(const Semaphore& semaphore)
    : semaphore_(semaphore) {
  if (connection().localDevice().type != DeviceType::GPU) {
    THROW(CONN, Error, ErrorCode::InvalidUsage,
          "Local endpoint device type of PortDevice2DeviceSemaphore should be GPU");
  }
  auto& conn = BaseConnection::getImpl(connection());
  if (!conn->isDeviceBackend()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage,
          "PortDevice2DeviceSemaphore requires a PortChannel device-mode connection");
  }
  remoteInboundToken_ = conn->getDeviceMemoryInfo(semaphore_.remoteMemory());
  if (remoteInboundToken_.addr == 0 || remoteInboundToken_.addr % sizeof(uint64_t) != 0) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "remote semaphore token is not addressable in PortChannel device mode");
  }
  if (conn->isImmediateBackend() && (semaphore_.localMemory().size() != sizeof(detail::ImmediateMailbox) ||
                                     semaphore_.remoteMemory().size() != sizeof(detail::ImmediateMailbox))) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "DeviceNoAtomic requires matching command mailboxes");
  }
  CudaDeviceGuard deviceGuard(connection().localDevice().id);
  expectedInboundToken_ = detail::gpuCallocUnique<uint64_t>(conn->isImmediateBackend() ? 2 : 1);
  conn->bindDeviceSemaphore();
}

MSCCLPP_API_CPP PortDevice2DeviceSemaphore::PortDevice2DeviceSemaphore(Communicator& communicator,
                                                                       const Connection& connection)
    : PortDevice2DeviceSemaphore(buildSemaphoreFromConnection(communicator, connection)) {}

MSCCLPP_API_CPP Connection& PortDevice2DeviceSemaphore::connection() { return semaphore_.connection(); }

MSCCLPP_API_CPP PortDevice2DeviceSemaphore::DeviceHandle PortDevice2DeviceSemaphore::deviceHandle() const {
  if (!expectedInboundToken_) THROW(CONN, Error, ErrorCode::InvalidUsage, "PortDevice2DeviceSemaphore was moved from");
  if (BaseConnection::getImpl(const_cast<Semaphore&>(semaphore_).connection())->isImmediateBackend()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage,
          "PortDevice2DeviceSemaphore::deviceHandle() is not supported for DeviceNoAtomic; use "
          "BasePortChannel::deviceHandle<PortChannelBackend::DeviceNoAtomic>() or "
          "PortChannel::deviceHandle<PortChannelBackend::DeviceNoAtomic>()");
  }
  PortDevice2DeviceSemaphore::DeviceHandle device;
  device.inboundToken = reinterpret_cast<uint64_t*>(semaphore_.localMemory().data());
  device.expectedInboundToken = expectedInboundToken_.get();
  device.remoteInboundToken = remoteInboundToken_;
  return device;
}

MSCCLPP_API_CPP detail::GpuNetIoImmediateDeviceHandle PortDevice2DeviceSemaphore::immediateDeviceHandle() {
  if (!expectedInboundToken_) THROW(CONN, Error, ErrorCode::InvalidUsage, "PortDevice2DeviceSemaphore was moved from");
  auto& conn = BaseConnection::getImpl(connection());
  if (semaphore_.localMemory().size() != sizeof(detail::ImmediateMailbox) ||
      semaphore_.remoteMemory().size() != sizeof(detail::ImmediateMailbox)) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "DeviceNoAtomic requires matching command mailboxes");
  }
  auto handle = conn->getImmediateBackendInfo();
  handle.counters = expectedInboundToken_.get();
  handle.localControl = conn->getDeviceMemoryInfo(semaphore_.localMemory());
  handle.remoteControl = remoteInboundToken_;
  return handle;
}

}  // namespace mscclpp
