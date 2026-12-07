// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "rdma_provider.hpp"

#include "ib.hpp"
#include "logger.hpp"

namespace mscclpp {

// Classification includes metadata imports even when local IB support is disabled.
TransportFlags getRdmaTransports() { return AllRDMATransports; }

bool areRdmaTransportsCompatible(Transport local, Transport remote) {
  return AllRDMATransports.has(local) && AllRDMATransports.has(remote);
}

std::shared_ptr<RdmaProvider> createRdmaProvider(Transport transport) {
  if (AllRDMATransports.has(transport)) {
#if defined(MSCCLPP_USE_IB)
    return std::make_shared<IbProvider>(transport);
#else
    THROW(NET, Error, ErrorCode::InvalidUsage, "IB support is not enabled");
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
    using Mode = EndpointConfig::Ib::Mode;
    return deserializeIbEndpoint(
        pos, endpoint, config.ib.mode == Mode::DeviceNoAtomic || config.ib.mode == Mode::DeviceNoAtomicNative);
  }
  THROW(NET, Error, ErrorCode::InvalidUsage, "Unsupported RDMA transport: ", config.transport);
}

std::vector<char>::const_iterator deserialize(const std::vector<char>::const_iterator& pos, Transport transport,
                                              std::shared_ptr<RdmaMemory>& memory) {
  if (AllRDMATransports.has(transport)) {
    return deserializeIbMemory(pos, memory);
  }
  THROW(NET, Error, ErrorCode::InvalidUsage, "Unsupported RDMA transport: ", transport);
}

}  // namespace detail

}  // namespace mscclpp
