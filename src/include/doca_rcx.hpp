// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_DOCA_RCX_HPP_
#define MSCCLPP_DOCA_RCX_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

struct ibv_pd;
struct doca_gpu_dev_verbs_qp;

namespace mscclpp::detail {

struct DocaRcxConfig {
  uint32_t queueDepth = 256;
  uint8_t port = 1;
  uint8_t gidIndex = 3;
};

struct DocaRcxAddress {
  std::array<uint8_t, 16> gid{};
  uint32_t qpn = 0;
  uint32_t mtu = 0;
  uint16_t lid = 0;
  uint8_t linkLayer = 0;
};

struct DocaRcxMemoryView {
  uint64_t address = 0;
  size_t bytes = 0;
  uint32_t lkey = 0;
  uint32_t rkey = 0;
};

// Payload registration on the same caller-owned PD imported by DocaRcxQp.
// Retains the CUDA allocation owner; the caller must keep the PD/context alive.
// Quiesce GPU/NIC use before closing or destroying the registration.
class DocaRcxMemory {
 public:
  DocaRcxMemory(ibv_pd* pd, std::shared_ptr<void> allocationOwner, size_t offset, size_t bytes);
  ~DocaRcxMemory();
  DocaRcxMemory(const DocaRcxMemory&) = delete;
  DocaRcxMemory& operator=(const DocaRcxMemory&) = delete;

  DocaRcxMemoryView view(size_t offset, size_t bytes) const;
  void close();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// SDK-only resources; never combine with the OSS GPUNetIO backend in one process.
// The imported PD/context must outlive this object. Keep its CUDA device current through teardown.
class DocaRcxQp {
 public:
  DocaRcxQp(ibv_pd* pd, const DocaRcxConfig& config);
  ~DocaRcxQp();
  DocaRcxQp(const DocaRcxQp&) = delete;
  DocaRcxQp& operator=(const DocaRcxQp&) = delete;

  DocaRcxAddress address() const;
  void connect(const DocaRcxAddress& remote);
  void verifyReady() const;
  doca_gpu_dev_verbs_qp* gpuHandle() const;
  // Checked teardown; destruction fails fast if resource release fails.
  void close();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mscclpp::detail

#endif  // MSCCLPP_DOCA_RCX_HPP_
