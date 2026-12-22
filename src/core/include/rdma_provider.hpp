// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_RDMA_PROVIDER_HPP_
#define MSCCLPP_RDMA_PROVIDER_HPP_

#include <memory>
#include <mscclpp/core.hpp>
#include <utility>
#include <vector>

namespace mscclpp {

class RdmaProvider;

class RdmaMemory {
 public:
  virtual ~RdmaMemory() = default;
  virtual bool isLocal() const = 0;
  virtual void serialize(std::vector<char>& data) const = 0;

 protected:
  explicit RdmaMemory(std::shared_ptr<RdmaProvider> provider = {}) : provider_(std::move(provider)) {}

 private:
  std::shared_ptr<RdmaProvider> provider_;
};

class RdmaEndpoint {
 public:
  virtual ~RdmaEndpoint() = default;
  virtual RdmaProtocol protocol() const = 0;
  virtual bool isLocal() const = 0;
  virtual void serialize(std::vector<char>& data) const = 0;
  virtual std::shared_ptr<BaseConnection> createConnection(std::shared_ptr<Context> context, const Endpoint& local,
                                                           const Endpoint& remote) const = 0;

 protected:
  explicit RdmaEndpoint(std::shared_ptr<RdmaProvider> provider = {}) : provider_(std::move(provider)) {}

 private:
  std::shared_ptr<RdmaProvider> provider_;
};

class RdmaProvider : public std::enable_shared_from_this<RdmaProvider> {
 public:
  virtual ~RdmaProvider() = default;
  virtual std::shared_ptr<RdmaEndpoint> createEndpoint(EndpointConfig& config) = 0;
  virtual std::shared_ptr<RdmaMemory> registerMemory(void* data, size_t size) = 0;
};

TransportFlags getRdmaTransports();
bool areRdmaTransportsCompatible(Transport local, Transport remote);

void validateRdmaEndpointConfig(const EndpointConfig& config);
std::shared_ptr<RdmaProvider> createRdmaProvider(Transport transport);

namespace detail {

void serialize(std::vector<char>& buffer, const RdmaEndpoint& endpoint);
void serialize(std::vector<char>& buffer, const RdmaMemory& memory);

std::vector<char>::const_iterator deserialize(const std::vector<char>::const_iterator& pos,
                                              const EndpointConfig& config, std::shared_ptr<RdmaEndpoint>& endpoint);
std::vector<char>::const_iterator deserialize(const std::vector<char>::const_iterator& pos, Transport transport,
                                              std::shared_ptr<RdmaMemory>& memory);

}  // namespace detail

}  // namespace mscclpp

#endif  // MSCCLPP_RDMA_PROVIDER_HPP_
