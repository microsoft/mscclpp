// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "endpoint.hpp"

#include "api.h"
#include "context.hpp"
#include "ib.hpp"
#include "logger.hpp"
#include "serialization.hpp"
#include "socket.h"
#include "utils_internal.hpp"

namespace mscclpp {

Endpoint::Impl::Impl(const EndpointConfig& config, Context::Impl& contextImpl)
    : config_(config), hostHash_(getHostHash()), pidHash_(getPidHash()) {
  detail::validateReceiveVisibility(config_);
  if (getRdmaTransports().has(config_.transport)) {
    using Mode = EndpointConfig::Ib::Mode;
#if defined(MSCCLPP_GPUNETIO_SDK)
    if (config_.ib.mode == Mode::Device) {
      THROW(NET, Error, ErrorCode::InvalidUsage, "Atomic Device mode requires the default OSS provider");
    }
#else
    if (config_.ib.mode == Mode::DeviceNoAtomic) {
      THROW(NET, Error, ErrorCode::InvalidUsage, "DeviceNoAtomic requires the opt-in SDK provider");
    }
#endif
  }
  if (config_.device.type == DeviceType::GPU && config_.device.id < 0) {
    MSCCLPP_CUDATHROW(cudaGetDevice(&(config_.device.id)));
  }
  if (getRdmaTransports().has(config_.transport)) {
    rdmaEndpoint_ = contextImpl.getRdmaProvider(config_.transport)->createEndpoint(config_);
  } else if (config_.transport == Transport::Ethernet) {
    // Configuring Ethernet Interfaces
    abortFlag_ = 0;
    int ret = FindInterfaces(netIfName_, &socketAddress_, MAX_IF_NAME_SIZE, 1);
    if (ret <= 0) throw Error("Failed to find network interfaces", ErrorCode::InternalError);

    // Starting Server Socket
    socket_ = std::make_unique<Socket>(&socketAddress_, MSCCLPP_SOCKET_MAGIC, SocketTypeBootstrap, abortFlag_);
    socket_->bindAndListen();
    socketAddress_ = socket_->getAddr();
  }
}

Endpoint::Impl::Impl(const std::vector<char>& serialization) {
  constexpr size_t kMinHeaderSize =
      detail::endpointModeWireOffset + sizeof(EndpointConfig::Ib::Mode) + sizeof(hostHash_) + sizeof(pidHash_);
  if (serialization.size() < kMinHeaderSize) {
    throw Error("Endpoint deserialization failed: truncated buffer", ErrorCode::Aborted);
  }
  auto it = serialization.begin();
  it = detail::deserialize(it, config_);
  it = detail::deserialize(it, hostHash_);
  it = detail::deserialize(it, pidHash_);
  if (getRdmaTransports().has(config_.transport)) {
    using Mode = EndpointConfig::Ib::Mode;
    const size_t remaining = static_cast<size_t>(serialization.end() - it);
    if (config_.ib.mode == Mode::DeviceNoAtomic) {
      if (config_.device.type != DeviceType::GPU || config_.device.id < 0) {
        THROW(CONN, Error, ErrorCode::InvalidUsage, "DeviceNoAtomic peer requires a resolved GPU device");
      }
      if (remaining != sizeof(IbQpInfo) + sizeof(bool) + sizeof(uint32_t)) {
        THROW(CONN, Error, ErrorCode::InvalidUsage, "Invalid DeviceNoAtomic protocol record length");
      }
    } else if (remaining != sizeof(IbQpInfo) + sizeof(bool)) {
      throw Error("Endpoint deserialization failed: invalid RDMA record length", ErrorCode::Aborted);
    }
    it = detail::deserialize(it, config_, rdmaEndpoint_);
  } else if (config_.transport == Transport::Ethernet) {
    if (static_cast<size_t>(serialization.end() - it) != sizeof(socketAddress_)) {
      throw Error("Endpoint deserialization failed: invalid Ethernet record length", ErrorCode::Aborted);
    }
    it = detail::deserialize(it, socketAddress_);
  }
  if (it != serialization.end()) {
    throw Error("Endpoint deserialization failed", ErrorCode::Aborted);
  }
}

MSCCLPP_API_CPP Endpoint::Endpoint(std::shared_ptr<Endpoint::Impl> pimpl) : pimpl_(pimpl) {}

MSCCLPP_API_CPP const EndpointConfig& Endpoint::config() const { return pimpl_->config_; }

MSCCLPP_API_CPP Transport Endpoint::transport() const { return pimpl_->config_.transport; }

MSCCLPP_API_CPP const Device& Endpoint::device() const { return pimpl_->config_.device; }

MSCCLPP_API_CPP uint64_t Endpoint::hostHash() const { return pimpl_->hostHash_; }

MSCCLPP_API_CPP uint64_t Endpoint::pidHash() const { return pimpl_->pidHash_; }

MSCCLPP_API_CPP int Endpoint::maxWriteQueueSize() const { return pimpl_->config_.maxWriteQueueSize; }

MSCCLPP_API_CPP std::vector<char> Endpoint::serialize() const {
  std::vector<char> data;
  detail::serialize(data, pimpl_->config_);
  detail::serialize(data, pimpl_->hostHash_);
  detail::serialize(data, pimpl_->pidHash_);
  if (getRdmaTransports().has(pimpl_->config_.transport)) {
    detail::serialize(data, *pimpl_->rdmaEndpoint_);
  } else if (pimpl_->config_.transport == Transport::Ethernet) {
    detail::serialize(data, pimpl_->socketAddress_);
  }
  return data;
}

MSCCLPP_API_CPP Endpoint Endpoint::deserialize(const std::vector<char>& data) {
  return Endpoint(std::make_shared<Impl>(data));
}

}  // namespace mscclpp
