// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifdef MSCCLPP_USE_DOCA_MRC

#include <cstring>
#include <mscclpp/gpu_utils.hpp>

#include "doca_rcx.hpp"
#include "endpoint.hpp"
#include "gpunetio.hpp"
#include "logger.hpp"
#include "registered_memory.hpp"

namespace mscclpp {

GpuNetIoDevice::GpuNetIoDevice(IbCtx&) {}
GpuNetIoDevice::~GpuNetIoDevice() = default;

struct GpuNetIoQp::Impl {
  IbCtx& context;
  int gpuId;
  std::unique_ptr<detail::DocaRcxQp> qp;
  std::unique_ptr<detail::DocaRcxQp> consistencyQp;
  std::shared_ptr<void> controlAllocation;
  std::unique_ptr<detail::DocaRcxMemory> controlMemory;
  detail::DocaRcxControlAddress remoteControl{};
  std::shared_ptr<void> registry;
  uint64_t registryVersion = 0;
  uint32_t regionCount = 0;

  Impl(IbCtx& context, int gpuId, int port, int gidIndex) : context(context), gpuId(gpuId) {
    CudaDeviceGuard guard(gpuId);
    detail::DocaRcxConfig config;
    config.maxOutstanding = detail::rcxCommandSlots;
    config.port = static_cast<uint8_t>(port);
    config.gidIndex = static_cast<uint8_t>(gidIndex);
    qp = std::make_unique<detail::DocaRcxQp>(context.getPd(), config);
    auto consistencyConfig = config;
    consistencyConfig.queueDepth = detail::rcxCommandSlots;
    consistencyConfig.maxOutstanding = 1;
    consistencyQp = std::make_unique<detail::DocaRcxQp>(context.getPd(), consistencyConfig);
    // Only local DUMPs use this queue; never let receive visibility wait behind network SQ/RNR progress.
    consistencyQp->connect(consistencyQp->address());
    controlAllocation = detail::allocateDocaRcxBuffer(detail::rcxControlBytes);
    controlMemory =
        std::make_unique<detail::DocaRcxMemory>(context.getPd(), controlAllocation, 0, detail::rcxControlBytes);
  }

  ~Impl() {
    CudaDeviceGuard guard(gpuId);
    consistencyQp.reset();
    qp.reset();
    controlMemory.reset();
    registry.reset();
    controlAllocation.reset();
  }
};

GpuNetIoQp::GpuNetIoQp(IbCtx& context, int gpuId, int port, int gidIndex) : gpuId_(gpuId) {
  context.getPortInfo(port, gidIndex);
  if (port <= 0 || port > UINT8_MAX || gidIndex < 0 || gidIndex > UINT8_MAX) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "DocaMrc port/GID index exceeds the SDK range");
  }
  impl_ = std::make_unique<Impl>(context, gpuId, port, gidIndex);
  const auto address = impl_->qp->address();
  info_.lid = address.lid;
  info_.linkLayer = address.linkLayer;
  info_.qpn = address.qpn;
  info_.mtu = address.mtu;
  std::memcpy(&info_.spn, address.gid.data(), sizeof(info_.spn));
  std::memcpy(&info_.iid, address.gid.data() + sizeof(info_.spn), sizeof(info_.iid));
  info_.isGrh = true;
}

GpuNetIoQp::~GpuNetIoQp() = default;

detail::DocaRcxControlAddress GpuNetIoQp::controlAddress() const {
  return {impl_->controlMemory->view(detail::rcxRingBytes, detail::rcxRingBytes),
          impl_->controlMemory->view(detail::rcxReceiveAck, detail::rcxAckBytes)};
}

void GpuNetIoQp::connectControl(const detail::DocaRcxControlAddress& remote) {
  if (!remote.commands.address || remote.commands.address % alignof(detail::DocaRcxCommand) ||
      remote.commands.bytes != detail::rcxRingBytes || !remote.acknowledgments.address ||
      remote.acknowledgments.address % detail::rcxAckStride || remote.acknowledgments.bytes != detail::rcxAckBytes) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "Invalid DocaMrc control mailbox");
  }
  impl_->remoteControl = remote;
}

void GpuNetIoQp::connect(const IbQpInfo& remote) {
  CudaDeviceGuard guard(gpuId_);
  detail::DocaRcxAddress address{};
  address.lid = remote.lid;
  address.linkLayer = remote.linkLayer;
  address.qpn = remote.qpn;
  address.mtu = remote.mtu;
  std::memcpy(address.gid.data(), &remote.spn, sizeof(remote.spn));
  std::memcpy(address.gid.data() + sizeof(remote.spn), &remote.iid, sizeof(remote.iid));
  impl_->qp->connect(address);
  detail::initializeDocaRcxReceive(impl_->qp->deviceHandle());
  deviceQp_ = impl_->qp->gpuHandle();
}

DeviceBackendHandle GpuNetIoQp::sdkHandle() const {
  CudaDeviceGuard guard(gpuId_);
  auto [version, regions] = impl_->context.sdkMemorySnapshot(gpuId_);
  if (impl_->registry && version != impl_->registryVersion) {
    THROW(CONN, Error, ErrorCode::InvalidUsage,
          "DocaMrc registration set changed after handle publication; retain registrations and publish handles last");
  }
  if (!impl_->registry) {
    if (regions.empty() || regions.size() > 4096)
      THROW(CONN, Error, ErrorCode::InvalidUsage, "DocaMrc requires 1-4096 live GPU registrations");
    const size_t bytes = regions.size() * sizeof(detail::DocaRcxMemoryView);
    impl_->registry = detail::allocateDocaRcxBuffer(bytes);
    MSCCLPP_CUDATHROW(cudaMemcpy(impl_->registry.get(), regions.data(), bytes, cudaMemcpyHostToDevice));
    impl_->registryVersion = version;
    impl_->regionCount = static_cast<uint32_t>(regions.size());
  }
  DeviceBackendHandle handle{};
  handle.primitive = impl_->qp->deviceHandle();
  handle.consistency = impl_->consistencyQp->deviceHandle();
  handle.localControl = impl_->controlMemory->view(0, detail::rcxControlBytes);
  handle.remoteControl = impl_->remoteControl;
  handle.control = reinterpret_cast<detail::DocaRcxControlState*>(handle.localControl.address + detail::rcxStateOffset);
  handle.regions = static_cast<const detail::DocaRcxMemoryView*>(impl_->registry.get());
  handle.regionCount = impl_->regionCount;
  return handle;
}

GpuNetIoConnection::GpuNetIoConnection(std::shared_ptr<Context> context, const Endpoint& local, const Endpoint& remote)
    : BaseConnection(context, local),
      transport_(local.transport()),
      remoteTransport_(remote.transport()),
      qp_(getImpl(local).gpuNetIoQp_) {
  if (!qp_ || local.config().ib.mode != EndpointConfig::Ib::Mode::DocaMrc ||
      remote.config().ib.mode != EndpointConfig::Ib::Mode::DocaMrc) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "DocaMrc requires matching SDK-only GPU endpoints");
  }
  qp_->connectControl(getImpl(remote).rcxControl_);
  qp_->connect(getImpl(remote).ibQpInfo_);
}

DeviceBackendHandle GpuNetIoConnection::getDeviceBackendInfo() const { return qp_->sdkHandle(); }

DeviceMemoryHandle GpuNetIoConnection::getDeviceMemoryInfo(const RegisteredMemory& memory) const {
  const auto& impl = getImpl(memory);
  if (impl.transports.has(transport_)) {
    const auto& info = impl.getTransportInfo(transport_);
    if (info.ibLocal) {
      if (!info.ibMrInfo.gpuDataDirect || detail::gpuIdFromAddress(impl.originalDataPtr) != localDevice().id)
        THROW(CONN, Error, ErrorCode::InvalidUsage, "DocaMrc requires Data Direct memory on the endpoint GPU");
      return {info.ibMrInfo.addr, info.ibMr->getLkey(), impl.size};
    }
  }
  if (impl.transports.has(remoteTransport_)) {
    const auto& info = impl.getTransportInfo(remoteTransport_);
    if (!info.ibLocal) {
      if (!info.ibMrInfo.gpuDataDirect)
        THROW(CONN, Error, ErrorCode::InvalidUsage, "DocaMrc requires remote Data Direct GPU memory");
      return {info.ibMrInfo.addr, info.ibMrInfo.rkey, impl.size};
    }
  }
  THROW(CONN, Error, ErrorCode::InvalidUsage, "RegisteredMemory does not support this DocaMrc connection");
}

static const char* hostOperationError = "DocaMrc supports only GPU-initiated PortChannel operations";
void GpuNetIoConnection::write(RegisteredMemory, uint64_t, RegisteredMemory, uint64_t, uint64_t) {
  THROW(CONN, Error, ErrorCode::InvalidUsage, hostOperationError);
}
void GpuNetIoConnection::updateAndSync(RegisteredMemory, uint64_t, uint64_t*, uint64_t) {
  THROW(CONN, Error, ErrorCode::InvalidUsage, hostOperationError);
}
void GpuNetIoConnection::accumulate(RegisteredMemory, uint64_t, int64_t) {
  THROW(CONN, Error, ErrorCode::InvalidUsage, hostOperationError);
}
void GpuNetIoConnection::flush(int64_t) { THROW(CONN, Error, ErrorCode::InvalidUsage, hostOperationError); }

}  // namespace mscclpp
#endif  // MSCCLPP_USE_DOCA_MRC
