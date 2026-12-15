// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_SDK_QUEUE_PAIR_HPP_
#define MSCCLPP_SDK_QUEUE_PAIR_HPP_

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

struct doca_gpu_dev_verbs_qp;
struct ibv_pd;

namespace mscclpp::detail {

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

class SdkQueuePair {
 public:
  SdkQueuePair(const std::string& nic, int port, int gidIndex, std::shared_ptr<void> source,
               std::shared_ptr<void> destination, size_t bytes, bool blueFlame, bool relaxedOrdering = true);
  SdkQueuePair(ibv_pd* pd, int gpuId, int port, int gidIndex, bool blueFlame, bool hostBackedRing = true);
  ~SdkQueuePair();
  SdkQueuePair(const SdkQueuePair&) = delete;
  SdkQueuePair& operator=(const SdkQueuePair&) = delete;
  PacketPeer peer() const;
  PacketHandle connect(const PacketPeer& remote);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mscclpp::detail

#endif  // MSCCLPP_SDK_QUEUE_PAIR_HPP_
