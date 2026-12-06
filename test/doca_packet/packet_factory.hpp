// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_TEST_DOCA_PACKET_FACTORY_HPP_
#define MSCCLPP_TEST_DOCA_PACKET_FACTORY_HPP_

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

struct doca_gpu_dev_verbs_qp;

namespace mscclpp::test {

void checkCuda(cudaError_t status, const char* operation);
std::shared_ptr<void> allocatePacketBuffer(size_t bytes);

struct PacketPeer {
  std::array<uint8_t, 16> gid{};
  uint32_t qpn = 0;
  uint32_t mtu = 0;
  uint16_t lid = 0;
  uint8_t linkLayer = 0;
  uint64_t address = 0;
  uint64_t bytes = 0;
  uint32_t key = 0;
};

struct PacketHandle {
  doca_gpu_dev_verbs_qp* qp = nullptr;
  uint64_t source = 0;
  uint64_t destination = 0;
  uint64_t bytes = 0;
  uint32_t sourceKey = 0;
  uint32_t destinationKey = 0;
  bool blueFlame = false;
};

class PacketFactory {
 public:
  PacketFactory(const std::string& nic, int port, int gidIndex, std::shared_ptr<void> source,
                std::shared_ptr<void> destination, size_t bytes, bool blueFlame, bool relaxedOrdering = true);
  ~PacketFactory();
  PacketFactory(const PacketFactory&) = delete;
  PacketFactory& operator=(const PacketFactory&) = delete;
  PacketPeer peer() const;
  PacketHandle connect(const PacketPeer& remote);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mscclpp::test

#endif  // MSCCLPP_TEST_DOCA_PACKET_FACTORY_HPP_
