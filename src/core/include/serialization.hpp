// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_SERIALIZATION_HPP_
#define MSCCLPP_SERIALIZATION_HPP_

#include <algorithm>
#include <mscclpp/core.hpp>
#include <type_traits>
#include <vector>

namespace mscclpp::detail {

template <typename T>
void serialize(std::vector<char>& buffer, const T& value) {
  static_assert(std::is_trivially_copyable_v<T>, "Raw serialization requires a trivially copyable type");
  const char* data = reinterpret_cast<const char*>(&value);
  std::copy_n(data, sizeof(T), std::back_inserter(buffer));
}

template <typename T>
std::vector<char>::const_iterator deserialize(const std::vector<char>::const_iterator& pos, T& value) {
  static_assert(std::is_trivially_copyable_v<T>, "Raw deserialization requires a trivially copyable type");
  std::copy_n(pos, sizeof(T), reinterpret_cast<char*>(&value));
  return pos + sizeof(T);
}

// Keep the legacy header. The protocol follows the QP metadata, and hints are local to the sender.
inline void serialize(std::vector<char>& buffer, const EndpointConfig& config) {
  serialize(buffer, config.transport);
  serialize(buffer, config.device);
  serialize(buffer, config.maxWriteQueueSize);
  serialize(buffer, config.rdma.deviceIndex);
  serialize(buffer, config.rdma.port);
  serialize(buffer, config.rdma.gidIndex);
  serialize(buffer, config.rdma.maxCqSize);
  serialize(buffer, config.rdma.maxCqPollNum);
  serialize(buffer, config.rdma.maxSendWr);
  serialize(buffer, config.rdma.maxRecvWr);
  serialize(buffer, config.rdma.maxWrPerSend);
  serialize(buffer, config.rdma.mode);
}

inline std::vector<char>::const_iterator deserialize(std::vector<char>::const_iterator pos, EndpointConfig& config) {
  pos = deserialize(pos, config.transport);
  pos = deserialize(pos, config.device);
  pos = deserialize(pos, config.maxWriteQueueSize);
  pos = deserialize(pos, config.rdma.deviceIndex);
  pos = deserialize(pos, config.rdma.port);
  pos = deserialize(pos, config.rdma.gidIndex);
  pos = deserialize(pos, config.rdma.maxCqSize);
  pos = deserialize(pos, config.rdma.maxCqPollNum);
  pos = deserialize(pos, config.rdma.maxSendWr);
  pos = deserialize(pos, config.rdma.maxRecvWr);
  pos = deserialize(pos, config.rdma.maxWrPerSend);
  config.rdma.protocol = RdmaProtocol::IB;
  config.mrc = {};
  return deserialize(pos, config.rdma.mode);
}

}  // namespace mscclpp::detail

#endif  // MSCCLPP_SERIALIZATION_HPP_
