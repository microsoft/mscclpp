// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#if defined(MSCCLPP_GPUNETIO_SDK)
#include <infiniband/verbs.h>

#include <cstring>
#include <memory>
#include <mscclpp/gpu_utils.hpp>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include "gpunetio.hpp"
#include "logger.hpp"

namespace mscclpp {
void initializeSdkReceives(void* qp);

namespace {
class NoThrowCudaDeviceGuard {
 public:
  explicit NoThrowCudaDeviceGuard(int device) noexcept {
    if (cudaGetDevice(&prevDevice_) == cudaSuccess && prevDevice_ != device) {
      if (cudaSetDevice(device) == cudaSuccess) {
        switched_ = true;
      }
    }
  }
  ~NoThrowCudaDeviceGuard() noexcept {
    if (switched_) {
      (void)cudaSetDevice(prevDevice_);
    }
  }
  NoThrowCudaDeviceGuard(const NoThrowCudaDeviceGuard&) = delete;
  NoThrowCudaDeviceGuard& operator=(const NoThrowCudaDeviceGuard&) = delete;

 private:
  int prevDevice_ = -1;
  bool switched_ = false;
};

template <typename F>
decltype(auto) sdkCall(F&& operation) {
  try {
    return operation();
  } catch (const std::invalid_argument& error) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "SDK queue pair: ", error.what());
  } catch (const std::runtime_error& error) {
    THROW(NET, Error, ErrorCode::SystemError, "SDK queue pair: ", error.what());
  }
}

struct ConsistencyQpKey {
  ibv_pd* pd;
  int gpuId;
  int port;
  int gidIndex;
  bool operator==(const ConsistencyQpKey& other) const = default;
};

struct ConsistencyQpKeyHash {
  size_t operator()(const ConsistencyQpKey& k) const noexcept {
    size_t h = std::hash<void*>{}(k.pd);
    h ^= std::hash<int>{}(k.gpuId) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(k.port) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(k.gidIndex) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

struct SharedConsistencyQp {
  int gpuId;
  bool shared = false;
  std::unique_ptr<detail::SdkQueuePair> sdkQp;
  std::shared_ptr<detail::ImmediateConsistencyState> state;
  void* deviceQp = nullptr;
  ~SharedConsistencyQp() {
    NoThrowCudaDeviceGuard guard(gpuId);
    state.reset();
    sdkQp.reset();
  }
};

// Note: ImmediateConsistencyState::shared transitions monotonically 0 -> 1 at host setup time;
// all QPs sharing a (pd, gpuId, port, gidIndex) must be constructed before launching kernels on them.
std::shared_ptr<SharedConsistencyQp> getOrCreateSharedConsistencyQp(ibv_pd* pd, int gpuId, int port, int gidIndex) {
  static std::mutex mutex;
  static std::unordered_map<ConsistencyQpKey, std::weak_ptr<SharedConsistencyQp>, ConsistencyQpKeyHash> cache;
  const ConsistencyQpKey key{pd, gpuId, port, gidIndex};
  std::lock_guard<std::mutex> lock(mutex);
  if (auto it = cache.find(key); it != cache.end()) {
    if (auto existing = it->second.lock()) {
      if (!existing->shared) {
        CudaDeviceGuard guard(gpuId);
        const uint32_t one = 1;
        MSCCLPP_CUDATHROW(cudaMemcpy(&existing->state->shared, &one, sizeof(one), cudaMemcpyHostToDevice));
        existing->shared = true;
      }
      return existing;
    }
    cache.erase(it);
  }
  for (auto it = cache.begin(); it != cache.end();) {
    if (it->second.expired()) {
      it = cache.erase(it);
    } else {
      ++it;
    }
  }
  auto shared = std::make_shared<SharedConsistencyQp>();
  shared->gpuId = gpuId;
  shared->state = detail::gpuCallocShared<detail::ImmediateConsistencyState>();
  sdkCall([&] {
    shared->sdkQp = std::make_unique<detail::SdkQueuePair>(pd, gpuId, port, gidIndex, /*depth=*/256);
    shared->deviceQp = shared->sdkQp->connect(shared->sdkQp->peer()).qp;
  });
  cache[key] = shared;
  return shared;
}
}  // namespace

GpuNetIoDevice::GpuNetIoDevice(IbCtx&) {}
GpuNetIoDevice::~GpuNetIoDevice() = default;

GpuNetIoDevice& IbCtx::gpuNetIoDevice() {
  THROW(NET, Error, ErrorCode::InvalidUsage, "OSS GPUNetIO device handles are unavailable in the SDK-provider build");
}

GpuNetIoQp::GpuNetIoQp(IbCtx& ibCtx, int gpuId, int port, int gidIndex, bool implicitReceiveVisibility)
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
  std::unique_ptr<detail::SdkQueuePair> sdkQp;
  sdkCall([&] {
    sdkQp = std::make_unique<detail::SdkQueuePair>(ibCtx.getPd(), gpuId_, port_, gidIndex_,
                                                   detail::SdkQueuePair::kDefaultDepth, implicitReceiveVisibility);
  });
  auto sharedConsistency = getOrCreateSharedConsistencyQp(ibCtx.getPd(), gpuId_, port_, gidIndex_);
  sdkQp_ = std::move(sdkQp);
  consistencyQp_ = sharedConsistency->deviceQp;
  consistencyState_ = sharedConsistency->state.get();
  sdkConsistencyQp_ = std::move(sharedConsistency);
  const auto local = sdkQp_->peer();
  info_.qpn = local.qpn;
  std::memcpy(&info_.spn, local.gid.data(), sizeof(info_.spn));
  std::memcpy(&info_.iid, local.gid.data() + sizeof(info_.spn), sizeof(info_.iid));
  info_.isGrh = true;
}

GpuNetIoQp::~GpuNetIoQp() {
  NoThrowCudaDeviceGuard guard(gpuId_);
  sdkQp_.reset();
  sdkConsistencyQp_.reset();
}

void GpuNetIoQp::connect(const IbQpInfo& remote) {
  if (remote.mtu < IBV_MTU_256 || remote.mtu > IBV_MTU_4096) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Invalid remote IB MTU enum value: ", static_cast<int>(remote.mtu));
  }
  detail::PacketPeer peer{};
  std::memcpy(peer.gid.data(), &remote.spn, sizeof(remote.spn));
  std::memcpy(peer.gid.data() + sizeof(remote.spn), &remote.iid, sizeof(remote.iid));
  peer.qpn = remote.qpn;
  peer.mtu = 128U << static_cast<uint32_t>(remote.mtu);
  peer.lid = remote.lid;
  peer.linkLayer = remote.linkLayer;
  CudaDeviceGuard guard(gpuId_);
  void* qp = sdkCall([&] { return sdkQp_->connect(peer); }).qp;
  initializeSdkReceives(qp);
  deviceQp_ = qp;
}

}  // namespace mscclpp
#endif
