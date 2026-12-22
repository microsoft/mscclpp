// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "rdma_provider.hpp"

#include "logger.hpp"
#include "verbs.hpp"

namespace mscclpp {

// Classification includes metadata imports even when a local backend is disabled.
TransportFlags getRdmaTransports() { return AllRDMATransports; }

bool areRdmaTransportsCompatible(Transport local, Transport remote) {
  return AllRDMATransports.has(local) && AllRDMATransports.has(remote);
}

void validateRdmaEndpointConfig(const EndpointConfig& config) {
  using Mode = EndpointConfig::RdmaOptions::Mode;
  if (config.rdma.mode != Mode::Default && config.rdma.mode != Mode::Host && config.rdma.mode != Mode::Device) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Unsupported RDMA execution mode");
  }
  if (config.rdma.protocol == RdmaProtocol::MRC) {
    if (config.rdma.mode == Mode::Device) {
      THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC does not support Device mode");
    }
#if !defined(MSCCLPP_USE_MRC)
    THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC support is not enabled");
#endif
  } else if (config.rdma.protocol != RdmaProtocol::IB) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Unsupported RDMA protocol");
  }
}

std::shared_ptr<RdmaProvider> createRdmaProvider(Transport transport) {
  if (!AllRDMATransports.has(transport)) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Unsupported RDMA transport: ", transport);
  }
#if defined(MSCCLPP_USE_IB)
  return std::make_shared<VerbsProvider>(transport);
#else
  THROW(NET, Error, ErrorCode::InvalidUsage, "IB support is not enabled");
#endif
}

namespace detail {

void serialize(std::vector<char>& buffer, const RdmaEndpoint& endpoint) { endpoint.serialize(buffer); }

void serialize(std::vector<char>& buffer, const RdmaMemory& memory) { memory.serialize(buffer); }

std::vector<char>::const_iterator deserialize(const std::vector<char>::const_iterator& pos,
                                              const EndpointConfig& config, std::shared_ptr<RdmaEndpoint>& endpoint) {
  if (AllRDMATransports.has(config.transport)) {
    return deserializeVerbsEndpoint(pos, endpoint);
  }
  THROW(NET, Error, ErrorCode::InvalidUsage, "Unsupported RDMA transport: ", config.transport);
}

std::vector<char>::const_iterator deserialize(const std::vector<char>::const_iterator& pos, Transport transport,
                                              std::shared_ptr<RdmaMemory>& memory) {
  if (getRdmaTransports().has(transport)) {
    return deserializeVerbsMemory(pos, memory);
  }
  THROW(NET, Error, ErrorCode::InvalidUsage, "Unsupported RDMA transport: ", transport);
}

}  // namespace detail

}  // namespace mscclpp
