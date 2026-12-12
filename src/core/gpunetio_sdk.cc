// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#if defined(MSCCLPP_GPUNETIO_SDK)
#include <cstring>
#include <mscclpp/gpu_utils.hpp>
#include <stdexcept>

#include "gpunetio.hpp"
#include "logger.hpp"

namespace mscclpp {
void initializeSdkReceives(void* qp);

namespace {
template <typename F>
decltype(auto) sdkCall(F&& operation) {
  try {
    return operation();
  } catch (const std::invalid_argument& error) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "SDK queue pair: ", std::string(error.what()));
  } catch (const std::runtime_error& error) {
    THROW(NET, Error, ErrorCode::SystemError, "SDK queue pair: ", std::string(error.what()));
  }
}
}  // namespace

GpuNetIoDevice::GpuNetIoDevice(IbCtx&) {}
GpuNetIoDevice::~GpuNetIoDevice() = default;

GpuNetIoDevice& IbCtx::gpuNetIoDevice() {
  THROW(NET, Error, ErrorCode::InvalidUsage, "OSS GPUNetIO device handles are unavailable in the SDK-provider build");
}

GpuNetIoQp::GpuNetIoQp(IbCtx& ibCtx, int gpuId, int port, int gidIndex)
    : gpuId_(gpuId), gidIndex_(gidIndex < 0 ? 0 : gidIndex) {
  if (!ibCtx.isDataDirect() || !ibCtx.isMlx5()) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "DeviceNoAtomic requires an mlx5 Data Direct protection domain");
  }
  info_ = ibCtx.getPortInfo(port, gidIndex_);
  port_ = port;
  int major = 0;
  MSCCLPP_CUDATHROW(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, gpuId_));
  if (major < 9) THROW(NET, Error, ErrorCode::InvalidUsage, "DeviceNoAtomic BlueFlame requires Hopper or newer");
  CudaDeviceGuard guard(gpuId_);
  sdkCall([&] {
    sdkQp_ = std::make_unique<detail::SdkQueuePair>(ibCtx.getPd(), gpuId_, port_, gidIndex_, true);
    sdkConsistencyQp_ = std::make_unique<detail::SdkQueuePair>(ibCtx.getPd(), gpuId_, port_, gidIndex_, false);
  });
  const auto local = sdkQp_->peer();
  info_.qpn = local.qpn;
  std::memcpy(&info_.spn, local.gid.data(), sizeof(info_.spn));
  std::memcpy(&info_.iid, local.gid.data() + sizeof(info_.spn), sizeof(info_.iid));
  info_.isGrh = true;
  consistencyQp_ = sdkCall([&] { return sdkConsistencyQp_->connect(sdkConsistencyQp_->peer()).qp; });
}

GpuNetIoQp::~GpuNetIoQp() {
  CudaDeviceGuard guard(gpuId_);
  sdkQp_.reset();
  sdkConsistencyQp_.reset();
}

void GpuNetIoQp::connect(const IbQpInfo& remote) {
  detail::PacketPeer peer{};
  std::memcpy(peer.gid.data(), &remote.spn, sizeof(remote.spn));
  std::memcpy(peer.gid.data() + sizeof(remote.spn), &remote.iid, sizeof(remote.iid));
  peer.qpn = remote.qpn;
  peer.mtu = 128U << remote.mtu;
  peer.lid = remote.lid;
  peer.linkLayer = remote.linkLayer;
  CudaDeviceGuard guard(gpuId_);
  deviceQp_ = sdkCall([&] { return sdkQp_->connect(peer).qp; });
  initializeSdkReceives(deviceQp_);
}

}  // namespace mscclpp
#endif
