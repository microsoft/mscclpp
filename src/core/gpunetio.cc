// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "gpunetio.hpp"

#include <endian.h>

#include <algorithm>
#include <cstring>
#include <mscclpp/gpu_utils.hpp>
#include <string>

#include "endpoint.hpp"
#include "logger.hpp"
#include "registered_memory.hpp"

#if defined(MSCCLPP_USE_CUDA) && defined(USE_IBVERBS) && !defined(MSCCLPP_GPUNETIO_SDK)
#include <infiniband/verbs.h>

#include "common/doca_gpunetio_verbs_dev.h"

#define MSCCLPP_DOCA_THROW(expr)                                                                            \
  do {                                                                                                      \
    doca_error_t status__ = (expr);                                                                         \
    if (status__ != DOCA_SUCCESS) {                                                                         \
      THROW(NET, Error, ErrorCode::SystemError, "DOCA GPUNetIO call failed: ", #expr, " (", status__, ")"); \
    }                                                                                                       \
  } while (0)
#elif defined(MSCCLPP_GPUNETIO_SDK)
#include <doca_gpunetio_verbs_def.h>
#endif  // defined(MSCCLPP_USE_CUDA) && defined(USE_IBVERBS)

namespace mscclpp {

#if defined(MSCCLPP_USE_CUDA) && defined(USE_IBVERBS) && !defined(MSCCLPP_GPUNETIO_SDK)

GpuNetIoDevice::GpuNetIoDevice(IbCtx& ibCtx) {
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_dev_open(ibCtx.getPd(), &dev_));
}

GpuNetIoDevice::~GpuNetIoDevice() {
  for (auto& [id, gpu] : gpus_) (void)GpuNetIo::doca_gpu_destroy(gpu);
  if (dev_) (void)GpuNetIo::doca_verbs_dev_close(dev_);
}

doca_gpu_t* GpuNetIoDevice::gpu(int gpuId) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = gpus_.find(gpuId);
  if (it != gpus_.end()) return it->second;
  char pciBusId[32] = {};
  MSCCLPP_CUDATHROW(cudaDeviceGetPCIBusId(pciBusId, sizeof(pciBusId), gpuId));
  doca_gpu_t* gpu = nullptr;
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_gpu_create(pciBusId, &gpu));
  gpus_.emplace(gpuId, gpu);
  return gpu;
}

namespace {

doca_verbs_mtu_size docaMtu(int mtu) {
  switch (mtu) {
    case IBV_MTU_256:
      return DOCA_VERBS_MTU_SIZE_256_BYTES;
    case IBV_MTU_512:
      return DOCA_VERBS_MTU_SIZE_512_BYTES;
    case IBV_MTU_1024:
      return DOCA_VERBS_MTU_SIZE_1K_BYTES;
    case IBV_MTU_2048:
      return DOCA_VERBS_MTU_SIZE_2K_BYTES;
    case IBV_MTU_4096:
      return DOCA_VERBS_MTU_SIZE_4K_BYTES;
    default:
      THROW(NET, Error, ErrorCode::InvalidUsage, "unsupported IB MTU ", mtu, " for GPUNetIO");
  }
}

struct AhAttrDeleter {
  void operator()(doca_verbs_ah_attr_t* attr) const { (void)GpuNetIo::doca_verbs_ah_attr_destroy(attr); }
};

struct QpAttrDeleter {
  void operator()(doca_verbs_qp_attr_t* attr) const { (void)GpuNetIo::doca_verbs_qp_attr_destroy(attr); }
};

}  // namespace

GpuNetIoDevice& IbCtx::gpuNetIoDevice() {
  if (!gpuNetIoDevice_) gpuNetIoDevice_ = std::make_unique<GpuNetIoDevice>(*this);
  return *gpuNetIoDevice_;
}

GpuNetIoQp::GpuNetIoQp(IbCtx& ibCtx, int gpuId, int port, int gidIndex, bool /*implicitReceiveVisibility*/)
    : gpuId_(gpuId), gidIndex_(gidIndex < 0 ? 0 : gidIndex) {
  if (!ibCtx.supportsRdmaAtomics()) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "IB Device mode requires RDMA atomics, which device ",
          ibCtx.getDevName(), " does not support");
  }
  info_ = ibCtx.getPortInfo(port, gidIndex_);
  port_ = port;

  int major = 0;
  MSCCLPP_CUDATHROW(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, gpuId_));
  if (major < 9) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "IB Device mode requires Hopper or newer for BlueFlame submission");
  }

  CudaDeviceGuard deviceGuard(gpuId_);
  device_ = &ibCtx.gpuNetIoDevice();
  doca_gpu_verbs_qp_init_attr_hl attr{};
  attr.gpu_dev = device_->gpu(gpuId_);
  attr.net_dev = device_->dev_;
  attr.ibpd = ibCtx.getPd();
  attr.sq_nwqe = 1024;
  attr.nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_BF;
  attr.mreg_type = DOCA_GPUNETIO_VERBS_MEM_REG_TYPE_DEFAULT;
  attr.send_dbr_mode_ext = DOCA_GPUNETIO_VERBS_SEND_DBR_MODE_EXT_VALID_DBR;
  attr.cq_type = DOCA_GPUNETIO_VERBS_CQ_64B;
  attr.cq_collapsed = false;
  attr.enable_umem_cpu = false;
  attr.ordering_semantic = DOCA_VERBS_QP_ORDERING_SEMANTIC_IBTA;
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_gpu_verbs_create_qp_hl(&attr, &qp_));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_get_qpn(qp_->qp, &info_.qpn));
}

GpuNetIoQp::~GpuNetIoQp() {
  if (qp_) {
    CudaDeviceGuard deviceGuard(gpuId_);
    (void)GpuNetIo::doca_gpu_verbs_destroy_qp_hl(qp_);
  }
}

void GpuNetIoQp::connect(const IbQpInfo& remote) {
  doca_verbs_ah_attr_t* ah = nullptr;
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_ah_attr_create(device_->dev_, &ah));
  std::unique_ptr<doca_verbs_ah_attr_t, AhAttrDeleter> ahGuard(ah);
  doca_verbs_gid gid;
  std::memcpy(gid.raw, &remote.spn, sizeof(remote.spn));
  std::memcpy(gid.raw + sizeof(remote.spn), &remote.iid, sizeof(remote.iid));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_ah_attr_set_gid(ah, gid));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_ah_attr_set_dlid(ah, remote.lid));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_ah_attr_set_sl(ah, 0));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_ah_attr_set_sgid_index(ah, gidIndex_));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_ah_attr_set_hop_limit(ah, 255));
  if (remote.linkLayer == IBV_LINK_LAYER_INFINIBAND && !info_.isGrh && !remote.isGrh) {
    MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_ah_attr_set_addr_type(ah, DOCA_VERBS_ADDR_TYPE_IB_NO_GRH));
  } else if (remote.linkLayer == IBV_LINK_LAYER_INFINIBAND) {
    MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_ah_attr_set_addr_type(ah, DOCA_VERBS_ADDR_TYPE_IB_GRH));
  } else {
    MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_ah_attr_set_addr_type(ah, DOCA_VERBS_ADDR_TYPE_IPv6));
  }

  doca_verbs_qp_attr_t* attr = nullptr;
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_create(&attr));
  std::unique_ptr<doca_verbs_qp_attr_t, QpAttrDeleter> attrGuard(attr);
  auto* qp = qp_->qp;

  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_next_state(attr, DOCA_VERBS_QP_STATE_INIT));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_port_num(attr, port_));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_allow_remote_write(attr, 1));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_allow_remote_read(attr, 1));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_atomic_mode(attr, DOCA_VERBS_QP_ATOMIC_MODE_IB_SPEC));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_modify(
      qp, attr,
      DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE | DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ |
          DOCA_VERBS_QP_ATTR_ATOMIC_MODE | DOCA_VERBS_QP_ATTR_PKEY_INDEX | DOCA_VERBS_QP_ATTR_PORT_NUM));

  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_next_state(attr, DOCA_VERBS_QP_STATE_RTR));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_rq_psn(attr, 0));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_dest_qp_num(attr, remote.qpn));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_path_mtu(attr, docaMtu(std::min(info_.mtu, remote.mtu))));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_ah_attr(attr, ah));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_min_rnr_timer(attr, 12));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_max_dest_rd_atomic(attr, 1));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_modify(qp, attr,
                                                    DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_RQ_PSN |
                                                        DOCA_VERBS_QP_ATTR_DEST_QP_NUM | DOCA_VERBS_QP_ATTR_PATH_MTU |
                                                        DOCA_VERBS_QP_ATTR_AH_ATTR | DOCA_VERBS_QP_ATTR_MIN_RNR_TIMER |
                                                        DOCA_VERBS_QP_ATTR_MAX_DEST_RD_ATOMIC));

  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_next_state(attr, DOCA_VERBS_QP_STATE_RTS));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_sq_psn(attr, 0));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_ack_timeout(attr, 18));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_retry_cnt(attr, 7));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_rnr_retry(attr, 7));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_attr_set_max_rd_atomic(attr, 1));
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_verbs_qp_modify(
      qp, attr,
      DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_SQ_PSN | DOCA_VERBS_QP_ATTR_ACK_TIMEOUT |
          DOCA_VERBS_QP_ATTR_RETRY_CNT | DOCA_VERBS_QP_ATTR_RNR_RETRY | DOCA_VERBS_QP_ATTR_MAX_QP_RD_ATOMIC));

  // Publish the QP to GPU memory; the copy is owned and released by DOCA together with the QP.
  CudaDeviceGuard deviceGuard(gpuId_);
  doca_gpu_dev_verbs_qp* devQp = nullptr;
  MSCCLPP_DOCA_THROW(GpuNetIo::doca_gpu_verbs_get_qp_dev(qp_->qp_gverbs, &devQp));
  deviceQp_ = devQp;
}

#elif !defined(MSCCLPP_GPUNETIO_SDK)

GpuNetIoDevice::GpuNetIoDevice(IbCtx&) {}

GpuNetIoDevice::~GpuNetIoDevice() = default;

GpuNetIoQp::GpuNetIoQp(IbCtx&, int, int, int, bool) {
  THROW(NET, Error, ErrorCode::InvalidUsage,
        "IB Device mode is unavailable: MSCCL++ was built without GPUNetIO (requires CUDA and InfiniBand)");
}

GpuNetIoQp::~GpuNetIoQp() = default;

void GpuNetIoQp::connect(const IbQpInfo&) {}

#endif  // !defined(MSCCLPP_USE_CUDA) && defined(USE_IBVERBS)

GpuNetIoConnection::GpuNetIoConnection(std::shared_ptr<Context> context, const Endpoint& localEndpoint,
                                       const Endpoint& remoteEndpoint)
    : BaseConnection(context, localEndpoint),
      transport_(localEndpoint.transport()),
      remoteTransport_(remoteEndpoint.transport()),
      qp_(getIbEndpoint(*getImpl(localEndpoint).rdmaEndpoint_).gpuNetIoQp()) {
  if (!qp_) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "local endpoint was not created in IB Device mode");
  }
  const auto& remoteIb = getIbEndpoint(*getImpl(remoteEndpoint).rdmaEndpoint_);
  using Mode = EndpointConfig::Ib::Mode;
  immediate_ = localEndpoint.config().ib.mode == Mode::DeviceNoAtomic;
  implicitVisibility_ = localEndpoint.config().ib.receiveVisibility == ReceiveVisibility::Implicit;
  if (immediate_ != remoteIb.immediate()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "DeviceNoAtomic requires a matching immediate-protocol peer");
  }
  if (!immediate_ && remoteIb.noAtomic()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage,
          "IB Device mode signals with RDMA atomics; the remote endpoint must not use IB HostNoAtomic mode");
  }
  qp_->connect(remoteIb.info());
  CudaDeviceGuard deviceGuard(localEndpoint.device().id);
  atomicFetchBuff_ = detail::gpuCallocShared<uint64_t>();
  atomicFetchMem_ = context->registerMemory(atomicFetchBuff_.get(), sizeof(uint64_t), transport_);
}

void GpuNetIoConnection::bindDeviceSemaphore() {
  if (immediate_ && semaphoreBound_.exchange(true)) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "DeviceNoAtomic allows one semaphore binding per connection lifetime");
  }
}

detail::GpuNetIoImmediateDeviceHandle GpuNetIoConnection::getImmediateBackendInfo() const {
  if (!immediate_) THROW(CONN, Error, ErrorCode::InvalidUsage, "Connection does not use DeviceNoAtomic");
  detail::GpuNetIoImmediateDeviceHandle handle{};
  handle.qp = qp_->deviceQp();
  handle.consistencyQp = qp_->consistencyQp();
  handle.consistencyState = qp_->consistencyState();
  handle.scratch = getDeviceMemoryInfo(atomicFetchMem_);
  handle.implicitVisibility = implicitVisibility_;
#if defined(MSCCLPP_GPUNETIO_SDK)
  std::lock_guard<std::mutex> lock(immediateRegistryMutex_);
  const int gpuId = localEndpoint_.device().id;
  CudaDeviceGuard guard(gpuId);
  if (handle.qp != nullptr) {
    doca_gpu_dev_verbs_qp devQp{};
    mscclpp::gpuMemcpy(&devQp, static_cast<const doca_gpu_dev_verbs_qp*>(handle.qp), 1, cudaMemcpyDeviceToHost);
    handle.qpSqDb = devQp.sq_db;
    handle.qpSqDbrec = reinterpret_cast<uint32_t*>(devQp.sq_dbrec);
    handle.qpSqWqeDaddr = devQp.sq_wqe_daddr;
    handle.qpRqCqeDaddr = devQp.cq_rq.cqe_daddr;
    handle.qpSqCqeDaddr = devQp.cq_sq.cqe_daddr;
    handle.qpSqNumShift8Be = devQp.sq_num_shift8_be;
    handle.qpSqNumShift8Be2ds = devQp.sq_num_shift8_be_2ds;
    handle.qpSqNumShift8Be3ds = devQp.sq_num_shift8_be_3ds;
    handle.qpSqNumShift8Be4ds = devQp.sq_num_shift8_be_4ds;
    handle.qpSqCqeNum = devQp.cq_sq.cqe_num;
    handle.qpSqCqeMask = devQp.cq_sq.cqe_mask;
    handle.qpRqCqeNum = devQp.cq_rq.cqe_num;
    handle.qpRqCqeMask = devQp.cq_rq.cqe_mask;
    handle.qpRqWqeNum = devQp.rq_wqe_num;
    handle.qpSqWqeNum = devQp.sq_wqe_num;
    handle.qpSqWqeMask = devQp.sq_wqe_mask;
  }
  if (handle.consistencyQp != nullptr) {
    doca_gpu_dev_verbs_qp devCqp{};
    mscclpp::gpuMemcpy(&devCqp, static_cast<const doca_gpu_dev_verbs_qp*>(handle.consistencyQp), 1,
                       cudaMemcpyDeviceToHost);
    handle.cqpSqDb = devCqp.sq_db;
    handle.cqpSqDbrec = reinterpret_cast<uint32_t*>(devCqp.sq_dbrec);
    handle.cqpSqWqeDaddr = devCqp.sq_wqe_daddr;
    handle.cqpSqCqeDaddr = devCqp.cq_sq.cqe_daddr;
    handle.cqpSqNumShift8Be = devCqp.sq_num_shift8_be;
    handle.cqpSqNumShift8Be2ds = devCqp.sq_num_shift8_be_2ds;
    handle.cqpSqCqeNum = devCqp.cq_sq.cqe_num;
    handle.cqpSqCqeMask = devCqp.cq_sq.cqe_mask;
    handle.cqpSqWqeNum = devCqp.sq_wqe_num;
    handle.cqpSqWqeMask = devCqp.sq_wqe_mask;
  }
  auto provider = std::static_pointer_cast<IbProvider>(getImpl(*context_).getRdmaProvider(transport_));
  auto memories = provider->immediateMemorySnapshot(gpuId);
  if (memories.empty() || memories.size() > 4096) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "DeviceNoAtomic requires 1..4096 registered GPU regions");
  }
  std::vector<detail::ImmediateRegion> regions;
  regions.reserve(memories.size());
  for (const auto& [memory, bytes] : memories) {
    regions.push_back({memory->info().addr, bytes, htobe32(memory->info().rkey)});
  }
  // Retain prior region-table generations until connection teardown so previously extracted
  // device handles keep valid GPU pointers without pinning IbMemory past RegisteredMemory destruction.
  if (immediateRegistries_.empty() || immediateRegistries_.back().regions != regions) {
    auto deviceRegions = detail::gpuCallocShared<detail::ImmediateRegion>(regions.size());
    mscclpp::gpuMemcpy(deviceRegions.get(), regions.data(), regions.size(), cudaMemcpyHostToDevice);
    immediateRegistries_.push_back({std::move(regions), std::move(deviceRegions)});
  }
  const auto& registry = immediateRegistries_.back();
  handle.regions = registry.deviceRegions.get();
  handle.regionCount = static_cast<uint32_t>(registry.regions.size());
#endif
  return handle;
}

static const std::string kGpuNetIoHostOpError =
    "GPUNetIO connections only support GPU-initiated PortChannel operations; host-side Connection operations are not "
    "supported";

void GpuNetIoConnection::write(RegisteredMemory, uint64_t, RegisteredMemory, uint64_t, uint64_t) {
  THROW(CONN, Error, ErrorCode::InvalidUsage, kGpuNetIoHostOpError);
}

void GpuNetIoConnection::updateAndSync(RegisteredMemory, uint64_t, uint64_t*, uint64_t) {
  THROW(CONN, Error, ErrorCode::InvalidUsage, kGpuNetIoHostOpError);
}

void GpuNetIoConnection::accumulate(RegisteredMemory, uint64_t, int64_t) {
  THROW(CONN, Error, ErrorCode::InvalidUsage, kGpuNetIoHostOpError);
}

void GpuNetIoConnection::flush(int64_t) { THROW(CONN, Error, ErrorCode::InvalidUsage, kGpuNetIoHostOpError); }

DeviceBackendHandle GpuNetIoConnection::getDeviceBackendInfo() const {
  if (immediate_) THROW(CONN, Error, ErrorCode::InvalidUsage, "DeviceNoAtomic requires its explicit device handle");
  const auto& fetchMemory = getIbMemory(getImpl(atomicFetchMem_).getTransportInfo(transport_));

  DeviceBackendHandle handle = {};
  handle.qp = qp_->deviceQp();
  handle.atomicFetchAddr = fetchMemory.info().addr;
  handle.atomicFetchKey = htobe32(fetchMemory.mr()->getLkey());
  handle.blueFlameLimit = DeviceBackendHandle::kDefaultBlueFlameLimit;
  return handle;
}

static bool isLocalGpuMemory(void* ptr, int gpuId) {
  if (gpuId < 0) return false;
#if defined(MSCCLPP_USE_CUDA)
  unsigned int memoryType = 0;
  if (cuPointerGetAttribute(&memoryType, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, reinterpret_cast<CUdeviceptr>(ptr)) !=
          CUDA_SUCCESS ||
      memoryType != CU_MEMORYTYPE_DEVICE) {
    return false;
  }
  unsigned int isManaged = 0;
  if (cuPointerGetAttribute(&isManaged, CU_POINTER_ATTRIBUTE_IS_MANAGED, reinterpret_cast<CUdeviceptr>(ptr)) ==
          CUDA_SUCCESS &&
      isManaged != 0) {
    return false;
  }
#endif
  return detail::gpuIdFromAddress(ptr) == gpuId;
}

DeviceMemoryHandle GpuNetIoConnection::getDeviceMemoryInfo(const RegisteredMemory& memory) const {
  const auto& impl = getImpl(memory);
  if (impl.transports.has(transport_)) {
    const auto& ibMemory = getIbMemory(impl.getTransportInfo(transport_));
    if (ibMemory.isLocal()) {
      if (immediate_ &&
          ibMemory.mr()->getPd() != getIbEndpoint(*getImpl(localEndpoint_).rdmaEndpoint_).context().getPd()) {
        THROW(CONN, Error, ErrorCode::InvalidUsage, "DeviceNoAtomic memory belongs to a different protection domain");
      }
      const uint32_t inlineable =
          isLocalGpuMemory(reinterpret_cast<void*>(ibMemory.info().addr), localEndpoint_.device().id) ? 1U : 0U;
      return {ibMemory.info().addr, htobe32(ibMemory.mr()->getLkey()), inlineable};
    }
  }
  if (impl.transports.has(remoteTransport_)) {
    const auto& ibMemory = getIbMemory(impl.getTransportInfo(remoteTransport_));
    if (!ibMemory.isLocal()) return {ibMemory.info().addr, htobe32(ibMemory.info().rkey), 0U};
  }
  THROW(CONN, Error, ErrorCode::InvalidUsage, "RegisteredMemory does not support this transport");
}

}  // namespace mscclpp
