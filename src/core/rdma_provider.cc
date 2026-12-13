// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "rdma_provider.hpp"

#include "ib.hpp"
#include "logger.hpp"

namespace mscclpp {

// Classification includes metadata imports even when a local backend is disabled.
TransportFlags getRdmaTransports() { return AllRDMATransports | AllMRCTransports; }

bool areRdmaTransportsCompatible(Transport local, Transport remote) {
  return (AllRDMATransports.has(local) && AllRDMATransports.has(remote)) ||
         (AllMRCTransports.has(local) && AllMRCTransports.has(remote));
}

std::shared_ptr<RdmaProvider> createRdmaProvider(Transport transport) {
  if (AllRDMATransports.has(transport)) {
#if defined(MSCCLPP_USE_IB)
    return std::make_shared<IbProvider>(transport);
#else
    THROW(NET, Error, ErrorCode::InvalidUsage, "IB support is not enabled");
#endif
  }
  if (AllMRCTransports.has(transport)) {
#if defined(MSCCLPP_USE_MRC)
    return std::make_shared<MrcProvider>(transport);
#else
    THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC support is not enabled");
#endif
  }
  THROW(NET, Error, ErrorCode::InvalidUsage, "Unsupported RDMA transport: ", transport);
}

namespace detail {

void serialize(std::vector<char>& buffer, const RdmaEndpoint& endpoint) { endpoint.serialize(buffer); }

void serialize(std::vector<char>& buffer, const RdmaMemory& memory) { memory.serialize(buffer); }

std::vector<char>::const_iterator deserialize(const std::vector<char>::const_iterator& pos,
                                              const EndpointConfig& config, std::shared_ptr<RdmaEndpoint>& endpoint) {
  if (AllRDMATransports.has(config.transport)) {
    return deserializeIbEndpoint(pos, endpoint);
  }
  if (AllMRCTransports.has(config.transport)) {
    return deserializeMrcEndpoint(pos, endpoint);
  }
  THROW(NET, Error, ErrorCode::InvalidUsage, "Unsupported RDMA transport: ", config.transport);
}

std::vector<char>::const_iterator deserialize(const std::vector<char>::const_iterator& pos, Transport transport,
                                              std::shared_ptr<RdmaMemory>& memory) {
  if (getRdmaTransports().has(transport)) {
    return deserializeIbMemory(pos, memory);
  }
  THROW(NET, Error, ErrorCode::InvalidUsage, "Unsupported RDMA transport: ", transport);
}

}  // namespace detail

}  // namespace mscclpp
