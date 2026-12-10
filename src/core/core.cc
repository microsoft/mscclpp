// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <mscclpp/core.hpp>
#include <sstream>

#include "api.h"

namespace mscclpp {

MSCCLPP_API_CPP std::string version() {
  std::stringstream ss;
  ss << MSCCLPP_MAJOR << "." << MSCCLPP_MINOR << "." << MSCCLPP_PATCH;
  return ss.str();
}

MSCCLPP_API_CPP TransportFlags::TransportFlags(Transport transport)
    : detail::TransportFlagsBase(1 << static_cast<size_t>(transport)) {}

MSCCLPP_API_CPP bool TransportFlags::has(Transport transport) const {
  return detail::TransportFlagsBase::test(static_cast<size_t>(transport));
}

MSCCLPP_API_CPP bool TransportFlags::none() const { return detail::TransportFlagsBase::none(); }

MSCCLPP_API_CPP bool TransportFlags::any() const { return detail::TransportFlagsBase::any(); }

MSCCLPP_API_CPP bool TransportFlags::all() const { return detail::TransportFlagsBase::all(); }

MSCCLPP_API_CPP size_t TransportFlags::count() const { return detail::TransportFlagsBase::count(); }

MSCCLPP_API_CPP TransportFlags& TransportFlags::operator|=(TransportFlags other) {
  detail::TransportFlagsBase::operator|=(other);
  return *this;
}

MSCCLPP_API_CPP TransportFlags TransportFlags::operator|(TransportFlags other) const {
  return TransportFlags(*this) |= other;
}

MSCCLPP_API_CPP TransportFlags TransportFlags::operator|(Transport transport) const {
  return *this | TransportFlags(transport);
}

MSCCLPP_API_CPP TransportFlags& TransportFlags::operator&=(TransportFlags other) {
  detail::TransportFlagsBase::operator&=(other);
  return *this;
}

MSCCLPP_API_CPP TransportFlags TransportFlags::operator&(TransportFlags other) const {
  return TransportFlags(*this) &= other;
}

MSCCLPP_API_CPP TransportFlags TransportFlags::operator&(Transport transport) const {
  return *this & TransportFlags(transport);
}

MSCCLPP_API_CPP TransportFlags& TransportFlags::operator^=(TransportFlags other) {
  detail::TransportFlagsBase::operator^=(other);
  return *this;
}

MSCCLPP_API_CPP TransportFlags TransportFlags::operator^(TransportFlags other) const {
  return TransportFlags(*this) ^= other;
}

MSCCLPP_API_CPP TransportFlags TransportFlags::operator^(Transport transport) const {
  return *this ^ TransportFlags(transport);
}

MSCCLPP_API_CPP TransportFlags TransportFlags::operator~() const { return TransportFlags(*this).flip(); }

MSCCLPP_API_CPP bool TransportFlags::operator==(TransportFlags other) const {
  return detail::TransportFlagsBase::operator==(other);
}

MSCCLPP_API_CPP bool TransportFlags::operator!=(TransportFlags other) const {
  return !detail::TransportFlagsBase::operator==(other);
}

MSCCLPP_API_CPP detail::TransportFlagsBase TransportFlags::toBitset() const { return *this; }

TransportFlags::TransportFlags(detail::TransportFlagsBase bitset) : detail::TransportFlagsBase(bitset) {}

const TransportFlags NoTransports = TransportFlags();

const TransportFlags AllRDMATransports = Transport::RDMA0 | Transport::RDMA1 | Transport::RDMA2 | Transport::RDMA3 |
                                         Transport::RDMA4 | Transport::RDMA5 | Transport::RDMA6 | Transport::RDMA7;

const TransportFlags AllMRCTransports = Transport::MRC0 | Transport::MRC1 | Transport::MRC2 | Transport::MRC3 |
                                        Transport::MRC4 | Transport::MRC5 | Transport::MRC6 | Transport::MRC7;

// Retain the legacy data symbol for binary compatibility, without a public source alias.
extern const TransportFlags AllIBTransports = AllRDMATransports;

const TransportFlags AllTransports = AllRDMATransports | AllMRCTransports | Transport::CudaIpc | Transport::Ethernet;

std::ostream& operator<<(std::ostream& os, const TransportFlags& transportFlags) {
  os << '{';
  const char* delimiter = "";
  for (size_t i = 0; i < static_cast<size_t>(Transport::NumTransports); i++) {
    auto transport = static_cast<Transport>(i);
    if (transportFlags.has(transport)) {
      os << delimiter << transport;
      delimiter = ", ";
    }
  }
  return os << '}';
}

std::ostream& operator<<(std::ostream& os, const Transport& transport) {
  static const std::string TransportNames[] = {"UNK",   "IPC",   "RDMA0", "RDMA1", "RDMA2", "RDMA3", "RDMA4",
                                               "RDMA5", "RDMA6", "RDMA7", "ETH",   "MRC0",  "MRC1",  "MRC2",
                                               "MRC3",  "MRC4",  "MRC5",  "MRC6",  "MRC7",  "NUM"};
  os << TransportNames[static_cast<size_t>(transport)];
  return os;
}

std::ostream& operator<<(std::ostream& os, const DeviceType& deviceType) {
  static const std::string DeviceTypeNames[] = {"Unknown", "CPU", "GPU"};
  os << DeviceTypeNames[static_cast<size_t>(deviceType)];
  return os;
}

std::ostream& operator<<(std::ostream& os, const Device& device) {
  os << "Device(type=" << device.type << ", id=" << device.id << ")";
  return os;
}

}  // namespace mscclpp
