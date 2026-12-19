// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_SDK_QUEUE_PAIR_HPP_
#define MSCCLPP_SDK_QUEUE_PAIR_HPP_

#if defined(MSCCLPP_GPUNETIO_SDK)
#include <array>
#include <cstdint>
#include <memory>

struct doca_gpu_dev_verbs_qp;
struct ibv_pd;

namespace mscclpp::detail {

struct PacketPeer {
  std::array<uint8_t, 16> gid{};
  uint32_t qpn = 0;
  uint32_t mtu = 0;
  uint16_t lid = 0;
  uint8_t linkLayer = 0;
};

struct PacketHandle {
  doca_gpu_dev_verbs_qp* qp = nullptr;
};

class SdkQueuePair {
 public:
  static constexpr uint32_t kDefaultDepth = 1024;
  SdkQueuePair(ibv_pd* pd, int gpuId, int port, int gidIndex, uint32_t depth = kDefaultDepth,
               bool recvCqInGpuMem = false);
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
#endif  // defined(MSCCLPP_GPUNETIO_SDK)

#endif  // MSCCLPP_SDK_QUEUE_PAIR_HPP_
