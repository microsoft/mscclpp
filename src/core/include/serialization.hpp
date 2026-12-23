// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_SERIALIZATION_HPP_
#define MSCCLPP_SERIALIZATION_HPP_

#include <algorithm>
#include <cstddef>
#include <cstring>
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

inline void validateReceiveVisibility(const EndpointConfig& config) {
  if (static_cast<size_t>(config.transport) >= static_cast<size_t>(Transport::NumTransports)) {
    throw Error("Invalid transport in EndpointConfig", ErrorCode::InvalidUsage);
  }
  using Mode = EndpointConfig::Ib::Mode;
  switch (config.ib.mode) {
    case Mode::Default:
    case Mode::Host:
    case Mode::HostNoAtomic:
    case Mode::Device:
    case Mode::DeviceNoAtomic:
      break;
    default:
      throw Error("Invalid IB endpoint mode", ErrorCode::InvalidUsage);
  }
  if (config.ib.receiveVisibility != ReceiveVisibility::Explicit &&
      config.ib.receiveVisibility != ReceiveVisibility::Implicit) {
    throw Error("Invalid receive visibility policy", ErrorCode::InvalidUsage);
  }
  if (config.ib.receiveVisibility == ReceiveVisibility::Implicit &&
      (!AllRDMATransports.has(config.transport) || config.ib.mode != Mode::DeviceNoAtomic)) {
    throw Error("Implicit receive visibility requires RDMA DeviceNoAtomic mode", ErrorCode::InvalidUsage);
  }
}

// Keep the original EndpointConfig wire prefix; mode value 5 previously encoded implicit DeviceNoAtomic.
inline constexpr auto implicitReceiveModeWire = static_cast<EndpointConfig::Ib::Mode>(5);
inline constexpr size_t endpointModeWireOffset = offsetof(EndpointConfig, ib) + offsetof(EndpointConfig::Ib, mode);
static_assert(offsetof(EndpointConfig::Ib, receiveVisibility) ==
              offsetof(EndpointConfig::Ib, mode) + sizeof(EndpointConfig::Ib::Mode));
static_assert(sizeof(EndpointConfig::Ib) ==
              offsetof(EndpointConfig::Ib, receiveVisibility) + sizeof(EndpointConfig::Ib::receiveVisibility));
static_assert(sizeof(EndpointConfig) == offsetof(EndpointConfig, ib) + sizeof(EndpointConfig::Ib));

inline void serialize(std::vector<char>& buffer, const EndpointConfig& config) {
  validateReceiveVisibility(config);
  std::copy_n(reinterpret_cast<const char*>(&config), endpointModeWireOffset, std::back_inserter(buffer));
  serialize(buffer,
            config.ib.receiveVisibility == ReceiveVisibility::Implicit ? implicitReceiveModeWire : config.ib.mode);
}

inline std::vector<char>::const_iterator deserialize(const std::vector<char>::const_iterator& pos,
                                                     EndpointConfig& config) {
  std::copy_n(pos, endpointModeWireOffset, reinterpret_cast<char*>(&config));
  const auto end = deserialize(pos + endpointModeWireOffset, config.ib.mode);
  if (static_cast<size_t>(config.transport) >= static_cast<size_t>(Transport::NumTransports)) {
    throw Error("Invalid transport in serialized EndpointConfig", ErrorCode::InvalidUsage);
  }
  config.ib.receiveVisibility =
      config.ib.mode == implicitReceiveModeWire ? ReceiveVisibility::Implicit : ReceiveVisibility::Explicit;
  if (config.ib.mode == implicitReceiveModeWire) config.ib.mode = EndpointConfig::Ib::Mode::DeviceNoAtomic;
  validateReceiveVisibility(config);
  return end;
}

}  // namespace mscclpp::detail

#endif  // MSCCLPP_SERIALIZATION_HPP_
