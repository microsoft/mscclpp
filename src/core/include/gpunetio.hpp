// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_GPUNETIO_HPP_
#define MSCCLPP_GPUNETIO_HPP_

#include <atomic>
#include <memory>
#include <mscclpp/core.hpp>
#include <mscclpp/semaphore.hpp>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "connection.hpp"
#include "context.hpp"
#include "ib.hpp"
#if defined(MSCCLPP_GPUNETIO_SDK)
#include "sdk_queue_pair.hpp"
#endif

#if defined(MSCCLPP_USE_CUDA) && defined(USE_IBVERBS) && !defined(MSCCLPP_GPUNETIO_SDK)
extern "C" {
#include "host/doca_gpunetio.h"
#include "host/doca_gpunetio_high_level.h"
#include "host/doca_verbs.h"
}
#endif

namespace mscclpp {

/// DOCA GPUNetIO handles opened on the protection domain of an IB device and shared by the GPUNetIO QPs created on
/// it. Owned by the IbCtx; see IbCtx::gpuNetIoDevice().
struct GpuNetIoDevice {
  explicit GpuNetIoDevice(IbCtx& ibCtx);
  ~GpuNetIoDevice();

#if defined(MSCCLPP_USE_CUDA) && defined(USE_IBVERBS) && !defined(MSCCLPP_GPUNETIO_SDK)
  doca_gpu_t* gpu(int gpuId);

  std::mutex mutex_;
  doca_dev_t* dev_ = nullptr;
  std::unordered_map<int, doca_gpu_t*> gpus_;
#endif
};

/// A GPU-initiated RC queue pair (DOCA GPUNetIO) created on a Context's IB device and protection domain, so memory
/// registered through the same Context is directly addressable by it.
class GpuNetIoQp {
 public:
  /// @param ibCtx The IB device context whose protection domain the QP is created on. It must outlive the QP.
  GpuNetIoQp(IbCtx& ibCtx, int gpuId, int port, int gidIndex, bool dedicatedConsistencyQp = false);
  ~GpuNetIoQp();

  /// Addressing info that the remote endpoint needs to connect to this QP.
  const IbQpInfo& info() const { return info_; }

  /// Transition the QP to RTS, connected to the given remote QP.
  void connect(const IbQpInfo& remote);

  /// The GPU-resident QP (`doca_gpu_dev_verbs_qp*`) used by device code.
  void* deviceQp() const { return deviceQp_; }
  void* consistencyQp() const { return consistencyQp_; }
  detail::ImmediateConsistencyState* consistencyState() const { return consistencyState_; }

 private:
  GpuNetIoDevice* device_ = nullptr;
#if defined(MSCCLPP_GPUNETIO_SDK)
  std::unique_ptr<detail::SdkQueuePair> sdkQp_;
  std::shared_ptr<void> sdkConsistencyQp_;
#elif defined(MSCCLPP_USE_CUDA) && defined(USE_IBVERBS)
  doca_gpu_verbs_qp_hl* qp_ = nullptr;
#endif
  void* deviceQp_ = nullptr;
  void* consistencyQp_ = nullptr;
  detail::ImmediateConsistencyState* consistencyState_ = nullptr;
  int gpuId_ = 0;
  int port_ = 0;
  int gidIndex_ = 0;
  IbQpInfo info_{};
};

/// A connection whose operations are posted directly by GPU threads through PortChannel device handles.
/// Host-side Connection operations are rejected.
class GpuNetIoConnection : public BaseConnection {
 public:
  GpuNetIoConnection(std::shared_ptr<Context> context, const Endpoint& localEndpoint, const Endpoint& remoteEndpoint);
  ~GpuNetIoConnection() = default;

  Transport transport() const override { return transport_; }

  Transport remoteTransport() const override { return remoteTransport_; }

  bool isDeviceBackend() const override { return true; }
  bool isImmediateBackend() const override { return immediate_; }
  void bindDeviceSemaphore() override;
  detail::GpuNetIoImmediateDeviceHandle getImmediateBackendInfo() const override;

  DeviceBackendHandle getDeviceBackendInfo() const override;

  DeviceMemoryHandle getDeviceMemoryInfo(const RegisteredMemory& memory) const override;

  void write(RegisteredMemory dst, uint64_t dstOffset, RegisteredMemory src, uint64_t srcOffset,
             uint64_t size) override;
  void updateAndSync(RegisteredMemory dst, uint64_t dstOffset, uint64_t* src, uint64_t newValue) override;
  void accumulate(RegisteredMemory dst, uint64_t dstOffset, int64_t value) override;
  void flush(int64_t timeoutUsec) override;

 private:
  Transport transport_;
  Transport remoteTransport_;
  std::shared_ptr<GpuNetIoQp> qp_;
  std::shared_ptr<uint64_t> atomicFetchBuff_;
  RegisteredMemory atomicFetchMem_;
  bool immediate_ = false;
  bool implicitVisibility_ = false;
  std::atomic<bool> semaphoreBound_{false};
#if defined(MSCCLPP_GPUNETIO_SDK)
  struct ImmediateRegistry {
    std::vector<detail::ImmediateRegion> regions;
    std::shared_ptr<detail::ImmediateRegion> deviceRegions;
  };
  mutable std::mutex immediateRegistryMutex_;
  // Device handles borrow these immutable GPU region tables without pinning IbMemory lifetimes.
  mutable std::vector<ImmediateRegistry> immediateRegistries_;
#endif
};

}  // namespace mscclpp

#endif  // MSCCLPP_GPUNETIO_HPP_
