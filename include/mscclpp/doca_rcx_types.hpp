// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_DOCA_RCX_TYPES_HPP_
#define MSCCLPP_DOCA_RCX_TYPES_HPP_

#include <array>
#include <cstddef>
#include <cstdint>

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

struct DocaRcxControlAddress {
  DocaRcxMemoryView commands{};
  DocaRcxMemoryView acknowledgments{};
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

#ifdef __CUDACC__
#define MSCCLPP_DOCA_DEVICE __device__
#else
#define MSCCLPP_DOCA_DEVICE
#endif
// One exclusive GPU thread owns each handle and services both posting and receive progress.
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
  MSCCLPP_DOCA_DEVICE int pollSend() const;
  MSCCLPP_DOCA_DEVICE int pollReceive(uint32_t* immediate) const;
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

}  // namespace mscclpp::detail

#endif  // MSCCLPP_DOCA_RCX_TYPES_HPP_
