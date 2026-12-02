// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_DOCA_RCX_HPP_
#define MSCCLPP_DOCA_RCX_HPP_

#include <memory>
#include <mscclpp/doca_rcx_types.hpp>

struct ibv_pd;

namespace mscclpp::detail {

std::shared_ptr<void> allocateDocaRcxBuffer(size_t bytes);
void initializeDocaRcxReceive(DocaRcxDeviceHandle handle);

// Payload registration on the same caller-owned PD imported by DocaRcxQp.
// Retains the CUDA allocation owner; the caller must keep the PD/context alive.
// Quiesce GPU/NIC use before closing or destroying the registration.
class DocaRcxMemory {
 public:
  DocaRcxMemory(ibv_pd* pd, std::shared_ptr<void> allocationOwner, size_t offset, size_t bytes);
  // RegisteredMemory borrows user buffers; their lifetime remains the caller's responsibility.
  static std::unique_ptr<DocaRcxMemory> borrow(ibv_pd* pd, void* address, size_t bytes);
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
// MSCCLPP_DOCA_MRC_QP_FACTORY selects doca (default) or the opt-in experimental mrc export path.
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
