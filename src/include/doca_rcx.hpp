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
  uint32_t maxOutstanding = 1;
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

struct DocaRcxProgress {
  uint64_t posted = 0;
  uint64_t completed = 0;
  uint64_t received = 0;
  int32_t error = 0;
  uint32_t receiveInitialized = 0;
};

struct DocaRcxSignalState {
  uint64_t value = 0;
};

// One exclusive GPU thread owns each posting or receive path.
#ifdef __CUDACC__
#define MSCCLPP_DOCA_DEVICE __device__
#else
#define MSCCLPP_DOCA_DEVICE
#endif
struct DocaRcxDeviceHandle {
  doca_gpu_dev_verbs_qp* qp = nullptr;
  DocaRcxProgress* progress = nullptr;
  uint32_t maxOutstanding = 1;

  MSCCLPP_DOCA_DEVICE int initializeReceive() const;
  MSCCLPP_DOCA_DEVICE int put(DocaRcxMemoryView local, size_t sourceOffset, DocaRcxMemoryView remote,
                              size_t destinationOffset, size_t bytes, uint32_t immediate) const;
  MSCCLPP_DOCA_DEVICE int flush(uint64_t timeoutNs) const;
  MSCCLPP_DOCA_DEVICE int receive(uint32_t immediate, uint64_t timeoutNs) const;
  MSCCLPP_DOCA_DEVICE int receiveBatch(uint32_t firstImmediate, uint32_t count, uint64_t timeoutNs) const;
  MSCCLPP_DOCA_DEVICE int signal(DocaRcxMemoryView local, size_t sourceOffset, DocaRcxMemoryView remote,
                                 size_t destinationOffset) const;
  MSCCLPP_DOCA_DEVICE int receiveSignal(DocaRcxMemoryView mailbox, size_t offset, uint64_t expected,
                                        DocaRcxSignalState* state, uint64_t timeoutNs) const;
  MSCCLPP_DOCA_DEVICE int accumulate(DocaRcxMemoryView local, size_t sourceOffset, DocaRcxMemoryView remote,
                                     size_t destinationOffset) const;
  MSCCLPP_DOCA_DEVICE int receiveAccumulation(DocaRcxMemoryView mailbox, size_t offset, DocaRcxSignalState* accumulator,
                                              uint64_t timeoutNs) const;
};
MSCCLPP_DOCA_DEVICE int waitDocaRcxSignal(DocaRcxSignalState* state, uint64_t expected, uint64_t timeoutNs);
#undef MSCCLPP_DOCA_DEVICE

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
  DocaRcxDeviceHandle deviceHandle() const;
  DocaRcxProgress progress() const;
  // Checked teardown; destruction fails fast if resource release fails.
  void close();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mscclpp::detail

#endif  // MSCCLPP_DOCA_RCX_HPP_
