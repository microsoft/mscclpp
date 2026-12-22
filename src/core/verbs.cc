// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "verbs.hpp"

#if defined(ENABLE_NPKIT)
#include <mscclpp/npkit/npkit.hpp>
#endif

#include <arpa/inet.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <mscclpp/core.hpp>
#include <mscclpp/env.hpp>
#include <mscclpp/errors.hpp>
#include <mscclpp/utils.hpp>
#include <sstream>
#include <string>
#include <unordered_map>

#include "api.h"
#include "gpunetio.hpp"
#include "ib.hpp"
#if defined(USE_IBVERBS)
#include "ibverbs_wrapper.hpp"
#if defined(MSCCLPP_USE_MLX5DV)
#include "mlx5dv_wrapper.hpp"
#endif  // defined(MSCCLPP_USE_MLX5DV)
#endif  // defined(USE_IBVERBS)
#include "logger.hpp"
#include "mrc.hpp"
#include "serialization.hpp"

#if !defined(MSCCLPP_USE_ROCM)

// Check if nvidia_peermem kernel module is loaded
[[maybe_unused]] static bool checkNvPeerMemLoaded() {
  std::ifstream file("/proc/modules");
  std::string line;
  while (std::getline(file, line)) {
    if (line.find("nvidia_peermem") != std::string::npos) return true;
  }
  return false;
}

#endif  // !defined(MSCCLPP_USE_ROCM)

namespace mscclpp {

VerbsDevice::~VerbsDevice() = default;

#if defined(USE_IBVERBS)

static inline bool isDmabufSupportedByGpu(int gpuId) {
  static std::unordered_map<int, bool> cache;
  if (gpuId < 0 || !IBVerbs::isDmabufSupported()) {
    return false;
  }
  if (cache.find(gpuId) != cache.end()) {
    return cache[gpuId];
  }
  int dmaBufSupported = 0;
#if !defined(MSCCLPP_USE_ROCM)
  CUdevice dev;
  MSCCLPP_CUTHROW(cuDeviceGet(&dev, gpuId));
  MSCCLPP_CUTHROW(cuDeviceGetAttribute(&dmaBufSupported, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, dev));
#endif  // !defined(MSCCLPP_USE_ROCM)
  bool ret = dmaBufSupported != 0;
  if (!ret) {
    DEBUG(NET, "GPU ", gpuId, " does not support DMABUF");
  }
  cache[gpuId] = ret;
  return ret;
}

static constexpr int remoteAccessFlags(bool atomics) {
  return IBV_ACCESS_REMOTE_WRITE | (atomics ? IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC : 0);
}

static ibv_mr* registerVerbsMr(const VerbsDevice& device, void* buff, std::size_t size) {
  ibv_pd* pd = device.getPd();
  // Registration may precede any endpoint. Each QP further restricts the device's allowed operations.
  const int accessFlags =
      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_RELAXED_ORDERING | remoteAccessFlags(device.supportsRdmaAtomics());
  ibv_mr* mr = nullptr;
  if (size == 0) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "invalid MR size: 0");
  }
  static __thread uintptr_t pageSize = 0;
  if (pageSize == 0) {
    pageSize = sysconf(_SC_PAGESIZE);
  }
  uintptr_t buffIntPtr = reinterpret_cast<uintptr_t>(buff);
  uintptr_t addr = buffIntPtr & -pageSize;
  std::size_t pages = (size + (buffIntPtr - addr) + pageSize - 1) / pageSize;

  int gpuId = detail::gpuIdFromAddress(buff);
  bool isGpuBuff = (gpuId != -1);
  if (isGpuBuff && isDmabufSupportedByGpu(gpuId)) {
#if !defined(MSCCLPP_USE_ROCM)
    int fd = -1;
    auto closeFd = [](int* fd) {
      if (*fd >= 0) ::close(*fd);
    };
    std::unique_ptr<int, decltype(closeFd)> fdGuard(&fd, closeFd);
    size_t rangeSize = pages * pageSize;

    // Obtain a DMA-BUF file descriptor for the GPU memory range. On platforms with a CPU-GPU
    // bridge that reorders posted writes (e.g., Grace/GB200 NVLink-C2C), the PCIe mapping flag
    // routes DMA through the Data Direct engine for correct ordering and higher throughput.
    // Fall back to the default (non-PCIe) mapping if the flag is unsupported.
#if (CUDA_VERSION >= 12080)
    CUresult cuRes = cuMemGetHandleForAddressRange(&fd, addr, rangeSize, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                                   CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE);
    if (cuRes != CUDA_SUCCESS || fd < 0) {
      if (fd >= 0) ::close(fd);
      fd = -1;
    }
    bool usedPcieFlag = (fd >= 0);
#endif  // CUDA_VERSION >= 12080
    if (fd < 0) {
      MSCCLPP_CUTHROW(cuMemGetHandleForAddressRange(&fd, addr, rangeSize, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
    }

    // Register the DMA-BUF memory region. When Data Direct is available, use the mlx5dv API
    // which enables hardware-level Data Direct routing for the MR. Otherwise use standard verbs.
    size_t offsetInDmaBuf = buffIntPtr % pageSize;
#if defined(MSCCLPP_USE_MLX5DV)
    if (device.isDataDirect()) {
      mr = MLX5DV::mlx5dv_reg_dmabuf_mr(pd, offsetInDmaBuf, size, buffIntPtr, fd, accessFlags);
    }
#endif
    if (mr == nullptr) {
      mr = IBVerbs::ibv_reg_dmabuf_mr(pd, offsetInDmaBuf, size, buffIntPtr, fd, accessFlags);
    }

    // If MR registration failed with a PCIe-mapped fd, retry with the default mapping.
#if (CUDA_VERSION >= 12080)
    if (mr == nullptr && usedPcieFlag) {
      ::close(fd);
      fd = -1;
      MSCCLPP_CUTHROW(cuMemGetHandleForAddressRange(&fd, addr, rangeSize, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
      mr = IBVerbs::ibv_reg_dmabuf_mr(pd, offsetInDmaBuf, size, buffIntPtr, fd, accessFlags);
    }
#endif  // CUDA_VERSION >= 12080

    if (mr == nullptr) {
      THROW(NET, IbError, errno, "ibv_reg_dmabuf_mr failed (errno ", errno, ")");
    }
#else   // defined(MSCCLPP_USE_ROCM)
    THROW(NET, Error, ErrorCode::InvalidUsage, "We don't support DMABUF on HIP platforms yet");
#endif  // defined(MSCCLPP_USE_ROCM)
  } else {
#if !defined(MSCCLPP_USE_ROCM)
    if (isGpuBuff) {
      if (isCuMemMapAllocated(buff)) {
        THROW(NET, Error, ErrorCode::InvalidUsage, "DMABUF is required but is not supported in this platform.");
      }
      // Need nvidia-peermem when DMABUF is not supported
      if (!checkNvPeerMemLoaded()) {
        THROW(NET, Error, ErrorCode::SystemError, "nvidia_peermem kernel module is not loaded");
      }
    }
#endif  // !defined(MSCCLPP_USE_ROCM)
    mr = IBVerbs::ibv_reg_mr(pd, reinterpret_cast<void*>(addr), pages * pageSize, accessFlags);
    if (mr == nullptr) {
      THROW(NET, IbError, errno, "ibv_reg_mr failed (errno ", errno, ")");
    }
  }

  return mr;
}

VerbsMr::VerbsMr(const VerbsDevice& device, void* buff, std::size_t size)
    : mr_(registerVerbsMr(device, buff, size)), buff_(buff) {}

VerbsMr::~VerbsMr() { IBVerbs::ibv_dereg_mr(mr_); }

VerbsMrInfo VerbsMr::getInfo() const {
  VerbsMrInfo info;
  info.addr = reinterpret_cast<uint64_t>(buff_);
  info.rkey = mr_->rkey;
  return info;
}

const void* VerbsMr::getBuff() const { return buff_; }

uint32_t VerbsMr::getLkey() const { return mr_->lkey; }

template <typename Protocol>
VerbsQp<Protocol>::VerbsQp(VerbsDevice& device, const EndpointConfig& config)
    : portNum_(config.rdma.port),
      gidIndex_(config.rdma.gidIndex),
      sendCq_(nullptr),
      recvCq_(nullptr),
      sendWcs_(),
      recvWcs_(),
      sendWrs_(),
      sendSges_(),
      recvWrs_(),
      recvSges_(),
      numStagedSend_(0),
      numStagedRecv_(0),
      numPostedSignaledSend_(0),
      numStagedSignaledSend_(0),
      maxSendCqSize_(config.rdma.maxCqSize),
      maxSendCqPollNum_(config.rdma.maxCqPollNum),
      maxSendWr_(config.rdma.maxSendWr),
      maxWrPerSend_(config.rdma.maxWrPerSend),
      maxRecvWr_(Protocol::protocol == RdmaProtocol::MRC ? config.rdma.maxRecvWr : 0) {
  if (maxSendCqSize_ <= 0 || maxSendCqPollNum_ <= 0 || maxSendWr_ <= 0 || maxWrPerSend_ <= 0 ||
      (Protocol::protocol == RdmaProtocol::MRC && maxRecvWr_ <= 0)) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Invalid RDMA queue sizes");
  }
  info_ = device.getPortInfo(portNum_, gidIndex_);
  if constexpr (Protocol::protocol == RdmaProtocol::MRC) device.initMrcContext();
  try {
    sendCq_ = Protocol::createCq(device, maxSendCqSize_);
    if (sendCq_ == nullptr) {
      THROW(NET, IbError, errno, Protocol::name, " create CQ failed (errno ", errno, ")");
    }

    if constexpr (Protocol::protocol == RdmaProtocol::MRC) {
      recvCq_ = Protocol::createCq(device, maxRecvWr_);
      if (recvCq_ == nullptr) {
        THROW(NET, IbError, errno, Protocol::name, " create CQ failed (errno ", errno, ")");
      }
    }

    ibv_qp_cap cap = {};
    cap.max_send_wr = maxSendWr_;
    cap.max_recv_wr = maxRecvWr_;
    cap.max_send_sge = 1;
    cap.max_recv_sge = 1;
    cap.max_inline_data = 0;

    if (!qp_.create(device, sendCq_, recvCq_ ? recvCq_ : sendCq_, cap, config)) {
      THROW(NET, IbError, errno, Protocol::name, " create QP failed (errno ", errno, ")");
    }
    info_.qpn = qp_.number();

    struct ibv_qp_attr qpAttr = {};
    qpAttr.qp_state = IBV_QPS_INIT;
    qpAttr.pkey_index = 0;
    qpAttr.port_num = portNum_;
    qpAttr.qp_access_flags = remoteAccessFlags(Protocol::protocol == RdmaProtocol::IB);
    int ret = qp_.modify(&qpAttr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    if (ret != 0) {
      THROW(NET, IbError, ret < 0 ? errno : ret, Protocol::name, " modify QP failed");
    }
    sendWrs_ = std::make_shared<std::vector<ibv_send_wr>>(maxWrPerSend_);
    sendSges_ = std::make_shared<std::vector<ibv_sge>>(maxWrPerSend_);
    sendWcs_ = std::make_shared<std::vector<ibv_wc>>(maxSendCqPollNum_);
    if constexpr (Protocol::protocol == RdmaProtocol::MRC) {
      recvWcs_ = std::make_shared<std::vector<ibv_wc>>(maxRecvWr_);
      recvWrs_ = std::make_shared<std::vector<ibv_recv_wr>>(maxRecvWr_);
      recvSges_ = std::make_shared<std::vector<ibv_sge>>(maxRecvWr_);
    }
  } catch (...) {
    reset();
    throw;
  }
}

template <typename Protocol>
VerbsQp<Protocol>::~VerbsQp() {
  reset();
}

template <typename Protocol>
void VerbsQp<Protocol>::reset() {
  if (!qp_.reset()) {
    WARN(NET, Protocol::name, " QP cleanup failed; retaining dependent resources");
    return;
  }
  if (sendCq_) Protocol::destroyCq(sendCq_);
  if (recvCq_) Protocol::destroyCq(recvCq_);
  sendCq_ = recvCq_ = nullptr;
}

template <typename Protocol>
void VerbsQp<Protocol>::rtr(const VerbsQpInfo& info) {
  struct ibv_qp_attr qp_attr = {};
  qp_attr.qp_state = IBV_QPS_RTR;
  qp_attr.path_mtu = static_cast<ibv_mtu>(info.mtu);
  qp_attr.dest_qp_num = info.qpn;
  qp_attr.rq_psn = 0;
  qp_attr.max_dest_rd_atomic = Protocol::protocol == RdmaProtocol::IB ? 1 : 0;
  qp_attr.min_rnr_timer = 0x12;
  if (info.linkLayer == IBV_LINK_LAYER_ETHERNET || info.isGrh) {
    qp_attr.ah_attr.is_global = 1;
    qp_attr.ah_attr.grh.dgid.global.subnet_prefix = info.spn;
    qp_attr.ah_attr.grh.dgid.global.interface_id = info.iid;
    qp_attr.ah_attr.grh.flow_label = 0;
    qp_attr.ah_attr.grh.sgid_index = gidIndex_;
    qp_attr.ah_attr.grh.hop_limit = 255;
    qp_attr.ah_attr.grh.traffic_class = 0;
  } else {
    qp_attr.ah_attr.is_global = 0;
  }
  qp_attr.ah_attr.dlid = info.lid;
  qp_attr.ah_attr.sl = 0;
  qp_attr.ah_attr.src_path_bits = 0;
  qp_attr.ah_attr.port_num = portNum_;
  int ret = qp_.modify(&qp_attr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                     IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
  if (ret != 0) {
    THROW(NET, IbError, ret < 0 ? errno : ret, Protocol::name, " modify QP failed");
  }
}

template <typename Protocol>
void VerbsQp<Protocol>::rts() {
  struct ibv_qp_attr qp_attr = {};
  qp_attr.qp_state = IBV_QPS_RTS;
  qp_attr.timeout = 18;
  qp_attr.retry_cnt = 7;
  qp_attr.rnr_retry = 7;
  qp_attr.sq_psn = 0;
  qp_attr.max_rd_atomic = Protocol::protocol == RdmaProtocol::IB ? 1 : 0;
  int ret = qp_.modify(&qp_attr, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                     IBV_QP_MAX_QP_RD_ATOMIC);
  if (ret != 0) {
    THROW(NET, IbError, ret < 0 ? errno : ret, Protocol::name, " modify QP failed");
  }
}

template <typename Protocol>
typename VerbsQp<Protocol>::SendWrInfo VerbsQp<Protocol>::getNewSendWrInfo() {
  if (numStagedSend_ >= maxWrPerSend_) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "too many staged work requests. limit is ", maxWrPerSend_);
  }
  ibv_send_wr* wr_ = &sendWrs_->data()[numStagedSend_];
  ibv_sge* sge_ = &sendSges_->data()[numStagedSend_];
  wr_->sg_list = sge_;
  wr_->num_sge = 1;
  wr_->next = nullptr;
  if (numStagedSend_ > 0) {
    (*sendWrs_)[numStagedSend_ - 1].next = wr_;
  }
  numStagedSend_++;
  return SendWrInfo{wr_, sge_};
}

template <typename Protocol>
void VerbsQp<Protocol>::stageSendWrite(const VerbsMr* mr, const VerbsMrInfo& info, uint32_t size, uint64_t wrId,
                                       uint64_t srcOffset, uint64_t dstOffset, bool signaled) {
  auto wrInfo = this->getNewSendWrInfo();
  wrInfo.wr->wr_id = wrId;
  wrInfo.wr->opcode = IBV_WR_RDMA_WRITE;
  wrInfo.wr->send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  wrInfo.wr->wr.rdma.remote_addr = (uint64_t)(info.addr) + dstOffset;
  wrInfo.wr->wr.rdma.rkey = info.rkey;
  wrInfo.sge->addr = (uint64_t)(mr->getBuff()) + srcOffset;
  wrInfo.sge->length = size;
  wrInfo.sge->lkey = mr->getLkey();
  if (signaled) numStagedSignaledSend_++;
}

template <typename Protocol>
void VerbsQp<Protocol>::stageSendAtomicAdd(const VerbsMr* mr, const VerbsMrInfo& info, uint64_t wrId,
                                           uint64_t dstOffset, uint64_t addVal, bool signaled) {
  if constexpr (Protocol::protocol == RdmaProtocol::MRC) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC does not support network atomics");
  }
  auto wrInfo = this->getNewSendWrInfo();
  wrInfo.wr->wr_id = wrId;
  wrInfo.wr->opcode = IBV_WR_ATOMIC_FETCH_AND_ADD;
  wrInfo.wr->send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  wrInfo.wr->wr.atomic.remote_addr = (uint64_t)(info.addr) + dstOffset;
  wrInfo.wr->wr.atomic.rkey = info.rkey;
  wrInfo.wr->wr.atomic.compare_add = addVal;
  wrInfo.sge->addr = (uint64_t)(mr->getBuff());
  wrInfo.sge->length = sizeof(uint64_t);  // atomic op is always on uint64_t
  wrInfo.sge->lkey = mr->getLkey();
  if (signaled) numStagedSignaledSend_++;
}

template <typename Protocol>
void VerbsQp<Protocol>::stageSendWriteWithImm(const VerbsMr* mr, const VerbsMrInfo& info, uint32_t size, uint64_t wrId,
                                              uint64_t srcOffset, uint64_t dstOffset, bool signaled,
                                              unsigned int immData) {
  auto wrInfo = this->getNewSendWrInfo();
  wrInfo.wr->wr_id = wrId;
  wrInfo.wr->opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
  wrInfo.wr->send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  wrInfo.wr->wr.rdma.remote_addr = (uint64_t)(info.addr) + dstOffset;
  wrInfo.wr->wr.rdma.rkey = info.rkey;
  wrInfo.wr->imm_data = htonl(immData);
  if (mr != nullptr) {
    wrInfo.sge->addr = (uint64_t)(mr->getBuff()) + srcOffset;
    wrInfo.sge->length = size;
    wrInfo.sge->lkey = mr->getLkey();
  } else {
    // 0-byte write-with-imm: no source buffer needed
    wrInfo.sge->addr = 0;
    wrInfo.sge->length = 0;
    wrInfo.sge->lkey = 0;
  }
  if (signaled) numStagedSignaledSend_++;
}

template <typename Protocol>
void VerbsQp<Protocol>::postSend() {
  if (numStagedSend_ == 0) {
    return;
  }
  struct ibv_send_wr* bad_wr;
  int err = qp_.postSend(sendWrs_->data(), &bad_wr);
  if (err != 0) {
    THROW(NET, IbError, err < 0 ? errno : err, Protocol::name, " post send failed");
  }
  numStagedSend_ = 0;
  numPostedSignaledSend_ += numStagedSignaledSend_;
  numStagedSignaledSend_ = 0;
  if (numPostedSignaledSend_ + 4 > maxSendCqSize_) {
    INFO(NET, Protocol::name, ": CQ is almost full (", numPostedSignaledSend_, " / ", maxSendCqSize_,
         "). The connection needs to be flushed to prevent timeout errors.");
  }
}

template <typename Protocol>
typename VerbsQp<Protocol>::RecvWrInfo VerbsQp<Protocol>::getNewRecvWrInfo() {
  if (numStagedRecv_ >= maxRecvWr_) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "too many outstanding recv work requests. limit is ", maxRecvWr_);
  }
  ibv_recv_wr* wr = &recvWrs_->data()[numStagedRecv_];
  ibv_sge* sge = &recvSges_->data()[numStagedRecv_];
  wr->next = nullptr;
  if (numStagedRecv_ > 0) {
    (*recvWrs_)[numStagedRecv_ - 1].next = wr;
  }
  numStagedRecv_++;
  return RecvWrInfo{wr, sge};
}

template <typename Protocol>
void VerbsQp<Protocol>::stageRecv(uint64_t wrId) {
  auto wrInfo = this->getNewRecvWrInfo();
  // For RDMA write-with-imm, data goes to remote_addr specified by sender.
  // We only need the recv WR to get the completion notification with imm_data.
  wrInfo.wr->wr_id = wrId;
  wrInfo.wr->sg_list = nullptr;
  wrInfo.wr->num_sge = 0;
}

template <typename Protocol>
void VerbsQp<Protocol>::stageRecv(const VerbsMr* mr, uint64_t wrId, uint32_t size, uint64_t offset) {
  auto wrInfo = this->getNewRecvWrInfo();
  wrInfo.wr->wr_id = wrId;
  wrInfo.sge->addr = reinterpret_cast<uint64_t>(mr->getBuff()) + offset;
  wrInfo.sge->length = size;
  wrInfo.sge->lkey = mr->getLkey();
  wrInfo.wr->sg_list = wrInfo.sge;
  wrInfo.wr->num_sge = 1;
}

template <typename Protocol>
void VerbsQp<Protocol>::postRecv() {
  if (numStagedRecv_ == 0) return;
  struct ibv_recv_wr* bad_wr;
  int err = qp_.postRecv(recvWrs_->data(), &bad_wr);
  if (err != 0) {
    THROW(NET, IbError, err < 0 ? errno : err, Protocol::name, " post recv failed");
  }
  numStagedRecv_ = 0;
}

template <typename Protocol>
int VerbsQp<Protocol>::pollSendCq() {
  int wcNum = Protocol::pollCq(sendCq_, maxSendCqPollNum_, sendWcs_->data());
  if (wcNum > 0) {
    numPostedSignaledSend_ -= wcNum;
  }
  return wcNum;
}

template <typename Protocol>
int VerbsQp<Protocol>::pollRecvCq() {
  int wcNum = Protocol::pollCq(recvCq_, maxRecvWr_, recvWcs_->data());
  return wcNum;
}

template <typename Protocol>
int VerbsQp<Protocol>::getSendWcStatus(int idx) const {
  return (*sendWcs_)[idx].status;
}

template <typename Protocol>
std::string VerbsQp<Protocol>::getSendWcStatusString(int idx) const {
  return IBVerbs::ibv_wc_status_str((*sendWcs_)[idx].status);
}

template <typename Protocol>
int VerbsQp<Protocol>::getNumSendCqItems() const {
  return numPostedSignaledSend_;
}

template <typename Protocol>
int VerbsQp<Protocol>::getRecvWcStatus(int idx) const {
  return (*recvWcs_)[idx].status;
}

template <typename Protocol>
std::string VerbsQp<Protocol>::getRecvWcStatusString(int idx) const {
  return IBVerbs::ibv_wc_status_str((*recvWcs_)[idx].status);
}

template <typename Protocol>
unsigned int VerbsQp<Protocol>::getRecvWcImmData(int idx) const {
  return ntohl((*recvWcs_)[idx].imm_data);
}

static auto getVerbsDevices(int& count) {
  auto freeDevices = [](ibv_device** devices) { IBVerbs::ibv_free_device_list(devices); };
  return std::unique_ptr<ibv_device*[], decltype(freeDevices)>(IBVerbs::ibv_get_device_list(&count), freeDevices);
}

VerbsDevice::VerbsDevice(const std::string& devName) : devName_(devName) {
  int num = 0;
  auto devices = getVerbsDevices(num);
  if (!devices) THROW(NET, IbError, errno, "ibv_get_device_list failed");
  for (int i = 0; i < num; ++i) {
    if (devName_ != devices[i]->name) continue;
    verbsCtx_ = {IBVerbs::ibv_open_device(devices[i]), [](ibv_context* ctx) { IBVerbs::ibv_close_device(ctx); }};
#if defined(MSCCLPP_USE_MLX5DV)
    isMlx5_ = MLX5DV::isAvailable() && MLX5DV::mlx5dv_is_supported(devices[i]);
#endif  // defined(MSCCLPP_USE_MLX5DV)
    break;
  }
  if (!verbsCtx_) {
    THROW(NET, IbError, errno, "ibv_open_device failed (errno ", errno, ", device name ", devName_, ")");
  }
  pd_ = {IBVerbs::ibv_alloc_pd(verbsCtx_.get()), [](ibv_pd* pd) { IBVerbs::ibv_dealloc_pd(pd); }};
  if (!pd_) THROW(NET, IbError, errno, "ibv_alloc_pd failed (errno ", errno, ")");

  ibv_device_attr attr{};
  int ret = IBVerbs::ibv_query_device(verbsCtx_.get(), &attr);
  if (ret != 0) THROW(NET, IbError, ret < 0 ? errno : ret, "Failed to query RDMA device ", devName_);
  portCount_ = attr.phys_port_cnt;
  supportsRdmaAtomics_ = attr.atomic_cap == IBV_ATOMIC_HCA || attr.atomic_cap == IBV_ATOMIC_GLOB;

  // Only virtual functions have a physfn symlink to their parent.
  isVF_ = access(("/sys/class/infiniband/" + devName_ + "/device/physfn").c_str(), F_OK) == 0;
  if (isVF_) INFO(NET, "RDMA device ", devName_, " is a Virtual Function (Data Direct ordering available)");
#if defined(MSCCLPP_USE_MLX5DV)
  if (isMlx5_) {
    char sysfsPath[256];
    isDataDirect_ = MLX5DV::mlx5dv_get_data_direct_sysfs_path(verbsCtx_.get(), sysfsPath, sizeof(sysfsPath)) == 0;
    INFO(NET, "RDMA device ", devName_, " supports mlx5 Direct Verbs, Data Direct: ", isDataDirect_);
  }
#endif
}

VerbsQpInfo VerbsDevice::getPortInfo(int& port, int gidIndex) const {
  const int first = port == -1 ? 1 : port;
  const int last = port == -1 ? portCount_ : port;
  for (int candidate = first; candidate >= 1 && candidate <= last && candidate <= portCount_; ++candidate) {
    ibv_port_attr attr{};
    if (IBVerbs::ibv_query_port(verbsCtx_.get(), candidate, &attr) != 0) {
      THROW(NET, IbError, errno, "ibv_query_port failed (errno ", errno, ", port ", candidate, ")");
    }
    if (attr.state != IBV_PORT_ACTIVE ||
        (attr.link_layer != IBV_LINK_LAYER_ETHERNET && attr.link_layer != IBV_LINK_LAYER_INFINIBAND)) {
      continue;
    }
    VerbsQpInfo info{};
    info.lid = attr.lid;
    info.linkLayer = attr.link_layer;
    info.mtu = attr.active_mtu;
    info.isGrh = (attr.flags & IBV_QPF_GRH_REQUIRED);
    if (attr.link_layer == IBV_LINK_LAYER_ETHERNET || info.isGrh) {
      ibv_gid gid{};
      if (gidIndex < 0 || gidIndex >= attr.gid_tbl_len ||
          IBVerbs::ibv_query_gid(verbsCtx_.get(), candidate, gidIndex, &gid) != 0) {
        continue;
      }
      info.spn = gid.global.subnet_prefix;
      info.iid = gid.global.interface_id;
    }
    port = candidate;
    return info;
  }
  if (port == -1) THROW(NET, Error, ErrorCode::InvalidUsage, "No usable port found (device: ", devName_, ")");
  THROW(NET, Error, ErrorCode::InvalidUsage, "invalid RDMA port: ", port);
}

std::unique_ptr<const VerbsMr> VerbsDevice::registerMr(void* buff, std::size_t size) const {
  return std::unique_ptr<const VerbsMr>(new VerbsMr(*this, buff, size));
}

MSCCLPP_API_CPP int getIBDeviceCount() {
  int num = 0;
  auto devices = getVerbsDevices(num);
  return devices ? num : 0;
}

std::string getHcaDevices(int deviceIndex) {
  std::string envStr = env()->hcaDevices;
  if (envStr != "") {
    std::vector<std::string> devices;
    std::stringstream ss(envStr);
    std::string device;
    while (std::getline(ss, device, ',')) {
      devices.push_back(device);
    }
    if (deviceIndex >= (int)devices.size()) {
      THROW(NET, Error, ErrorCode::InvalidUsage,
            "Not enough HCA devices are defined with MSCCLPP_HCA_DEVICES: ", envStr);
    }
    return devices[deviceIndex];
  }
  return "";
}

MSCCLPP_API_CPP std::string getIBDeviceName(Transport transport) {
  if (!AllRDMATransports.has(transport)) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Not an RDMA transport");
  }
  int deviceIndex = static_cast<int>(transport) - static_cast<int>(Transport::RDMA0);
  std::string userHcaDevice = getHcaDevices(deviceIndex);
  if (!userHcaDevice.empty()) {
    return userHcaDevice;
  }

  int num = 0;
  auto devices = getVerbsDevices(num);
  if (!devices || deviceIndex >= num) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "RDMA transport out of range: ", deviceIndex, " >= ", num);
  }
  return devices[deviceIndex]->name;
}

MSCCLPP_API_CPP Transport getIBTransportByDeviceName(const std::string& ibDeviceName) {
  int num = 0;
  auto devices = getVerbsDevices(num);
  for (int i = 0; devices && i < num; ++i) {
    if (ibDeviceName == devices[i]->name) {
      if (static_cast<size_t>(i) >= AllRDMATransports.count()) {
        THROW(NET, Error, ErrorCode::InvalidUsage, "IB device index out of range");
      }
      return static_cast<Transport>(static_cast<int>(Transport::RDMA0) + i);
    }
  }
  THROW(NET, Error, ErrorCode::InvalidUsage, "IB device not found");
}

#else  // !defined(USE_IBVERBS)

MSCCLPP_API_CPP int getIBDeviceCount() { return 0; }

MSCCLPP_API_CPP std::string getIBDeviceName(Transport) { return ""; }

MSCCLPP_API_CPP Transport getIBTransportByDeviceName(const std::string&) { return Transport::Unknown; }

VerbsDevice::VerbsDevice(const std::string& devName) : devName_(devName) {
  THROW(NET, Error, ErrorCode::InvalidUsage, "IB support is not enabled");
}
VerbsQpInfo VerbsDevice::getPortInfo(int&, int) const { return {}; }
std::unique_ptr<const VerbsMr> VerbsDevice::registerMr(void*, std::size_t) const { return nullptr; }

VerbsMr::~VerbsMr() {}
VerbsMrInfo VerbsMr::getInfo() const { return VerbsMrInfo(); }
const void* VerbsMr::getBuff() const { return nullptr; }
uint32_t VerbsMr::getLkey() const { return 0; }

template <typename Protocol>
VerbsQp<Protocol>::VerbsQp(VerbsDevice&, const EndpointConfig&)
    : maxSendCqSize_(0), maxSendCqPollNum_(0), maxSendWr_(0), maxWrPerSend_(0), maxRecvWr_(0) {
  THROW(NET, Error, ErrorCode::InvalidUsage, "IB support is not enabled");
}
template <typename Protocol>
VerbsQp<Protocol>::~VerbsQp() {}
template <typename Protocol>
void VerbsQp<Protocol>::rtr(const VerbsQpInfo&) {}
template <typename Protocol>
void VerbsQp<Protocol>::rts() {}
template <typename Protocol>
void VerbsQp<Protocol>::stageSendWrite(const VerbsMr*, const VerbsMrInfo&, uint32_t, uint64_t, uint64_t, uint64_t,
                                       bool) {}
template <typename Protocol>
void VerbsQp<Protocol>::stageSendAtomicAdd(const VerbsMr*, const VerbsMrInfo&, uint64_t, uint64_t, uint64_t, bool) {}
template <typename Protocol>
void VerbsQp<Protocol>::stageSendWriteWithImm(const VerbsMr*, const VerbsMrInfo&, uint32_t, uint64_t, uint64_t,
                                              uint64_t, bool, unsigned int) {}
template <typename Protocol>
void VerbsQp<Protocol>::postSend() {}
template <typename Protocol>
void VerbsQp<Protocol>::stageRecv(uint64_t) {}
template <typename Protocol>
void VerbsQp<Protocol>::stageRecv(const VerbsMr*, uint64_t, uint32_t, uint64_t) {}
template <typename Protocol>
void VerbsQp<Protocol>::postRecv() {}
template <typename Protocol>
int VerbsQp<Protocol>::pollSendCq() {
  return 0;
}
template <typename Protocol>
int VerbsQp<Protocol>::pollRecvCq() {
  return 0;
}
template <typename Protocol>
int VerbsQp<Protocol>::getSendWcStatus(int) const {
  return 0;
}
template <typename Protocol>
std::string VerbsQp<Protocol>::getSendWcStatusString(int) const {
  return "";
}
template <typename Protocol>
int VerbsQp<Protocol>::getNumSendCqItems() const {
  return 0;
}
template <typename Protocol>
int VerbsQp<Protocol>::getRecvWcStatus(int) const {
  return 0;
}
template <typename Protocol>
std::string VerbsQp<Protocol>::getRecvWcStatusString(int) const {
  return "";
}
template <typename Protocol>
unsigned int VerbsQp<Protocol>::getRecvWcImmData(int) const {
  return 0;
}

#endif  // !defined(USE_IBVERBS)

VerbsMemory::VerbsMemory(std::shared_ptr<RdmaProvider> provider, std::unique_ptr<const VerbsMr> mr)
    : RdmaMemory(std::move(provider)), mr_(std::move(mr)), info_(mr_->getInfo()) {}

VerbsMemory::VerbsMemory(const VerbsMrInfo& info) { std::memcpy(&info_, &info, sizeof(info_)); }

void VerbsMemory::serialize(std::vector<char>& data) const { detail::serialize(data, info_); }

template <typename Protocol>
VerbsEndpoint<Protocol>::VerbsEndpoint(std::shared_ptr<RdmaProvider> provider, VerbsDevice& device,
                                       EndpointConfig& config)
    : RdmaEndpoint(std::move(provider)), device_(&device) {
  if (config.maxWriteQueueSize <= 0) {
    config.maxWriteQueueSize = config.rdma.maxCqSize;
  }
  if (config.rdma.gidIndex < 0) {
    config.rdma.gidIndex = env()->ibGidIndex;
  }

  if constexpr (Protocol::protocol == RdmaProtocol::IB) {
    if (!device.supportsRdmaAtomics()) {
      THROW(NET, Error, ErrorCode::InvalidUsage, "IB requires RDMA atomics, which device ", device.getDevName(),
            " does not support");
    }
    if (config.rdma.mode == EndpointConfig::RdmaOptions::Mode::Device) {
      if (config.device.type != DeviceType::GPU) {
        THROW(NET, Error, ErrorCode::InvalidUsage, "IB Device mode requires a GPU endpoint");
      }
      gpuNetIoQp_ = std::make_shared<GpuNetIoQp>(device, config.device.id, config.rdma.port, config.rdma.gidIndex);
      std::memcpy(&info_, &gpuNetIoQp_->info(), sizeof(info_));
      return;
    }
  }
  qp_ = std::make_shared<VerbsQp<Protocol>>(device, config);
  std::memcpy(&info_, &qp_->getInfo(), sizeof(info_));
}

template <typename Protocol>
VerbsEndpoint<Protocol>::VerbsEndpoint(const VerbsQpInfo& info) {
  std::memcpy(&info_, &info, sizeof(info_));
}

template <typename Protocol>
void VerbsEndpoint<Protocol>::serialize(std::vector<char>& data) const {
  detail::serialize(data, info_);
  // Reuse the legacy signaling byte: 0 is atomic IB, 1 was non-atomic IB and must not mean MRC.
  static_assert(sizeof(RdmaProtocol) == sizeof(bool));
  detail::serialize(data, Protocol::protocol);
}

template <typename Protocol>
std::shared_ptr<BaseConnection> VerbsEndpoint<Protocol>::createConnection(std::shared_ptr<Context> context,
                                                                          const Endpoint& local,
                                                                          const Endpoint& remote) const {
  if (!isLocal()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "Cannot create a connection from a remote ", Protocol::name,
          " endpoint");
  }
  if constexpr (Protocol::protocol == RdmaProtocol::IB) {
    if (gpuNetIoQp_) {
      return std::make_shared<GpuNetIoConnection>(std::move(context), local, remote);
    }
    return std::make_shared<IbConnection>(std::move(context), local, remote);
  } else {
#if defined(MSCCLPP_USE_MRC)
    return std::make_shared<MrcConnection>(std::move(context), local, remote);
#else
    THROW(CONN, Error, ErrorCode::InvalidUsage, "Native MRC support is not enabled");
#endif
  }
}

VerbsProvider::VerbsProvider(Transport transport) : device_(getIBDeviceName(transport)) {}

std::shared_ptr<RdmaEndpoint> VerbsProvider::createEndpoint(EndpointConfig& config) {
  if (config.rdma.protocol == RdmaProtocol::IB) {
    return std::make_shared<IbEndpoint>(shared_from_this(), device_, config);
  }
#if defined(MSCCLPP_USE_MRC)
  if (config.rdma.protocol == RdmaProtocol::MRC) {
    return std::make_shared<MrcEndpoint>(shared_from_this(), device_, config);
  }
#endif
  THROW(NET, Error, ErrorCode::InvalidUsage, "Unsupported RDMA protocol");
}

std::shared_ptr<RdmaMemory> VerbsProvider::registerMemory(void* data, size_t size) {
  return std::make_shared<VerbsMemory>(shared_from_this(), device_.registerMr(data, size));
}

template <typename Protocol>
const VerbsEndpoint<Protocol>& getVerbsEndpoint(const RdmaEndpoint& endpoint) {
  const auto* verbsEndpoint = dynamic_cast<const VerbsEndpoint<Protocol>*>(&endpoint);
  if (!verbsEndpoint) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "Expected an ", Protocol::name, " endpoint");
  }
  return *verbsEndpoint;
}

const VerbsMemory& getVerbsMemory(const TransportInfo& info) {
  if (!getRdmaTransports().has(info.transport) || !info.rdmaMemory) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Expected verbs memory");
  }
  // Both native backends bind transport records to the same MR representation.
  return static_cast<const VerbsMemory&>(*info.rdmaMemory);
}

std::vector<char>::const_iterator deserializeVerbsEndpoint(const std::vector<char>::const_iterator& pos,
                                                           std::shared_ptr<RdmaEndpoint>& endpoint) {
  VerbsQpInfo info;
  RdmaProtocol protocol;
  auto it = detail::deserialize(pos, info);
  it = detail::deserialize(it, protocol);
  switch (protocol) {
    case RdmaProtocol::IB:
      endpoint = std::make_shared<IbEndpoint>(info);
      break;
    case RdmaProtocol::MRC:
      endpoint = std::make_shared<MrcEndpoint>(info);
      break;
    default:
      THROW(NET, Error, ErrorCode::InvalidUsage, "Unsupported RDMA endpoint protocol");
  }
  return it;
}

std::vector<char>::const_iterator deserializeVerbsMemory(const std::vector<char>::const_iterator& pos,
                                                         std::shared_ptr<RdmaMemory>& memory) {
  VerbsMrInfo info;
  auto it = detail::deserialize(pos, info);
  memory = std::make_shared<VerbsMemory>(info);
  return it;
}

template <typename Protocol>
VerbsConnection<Protocol>::VerbsConnection(std::shared_ptr<Context> context, const Endpoint& local,
                                           const Endpoint& remote)
    : BaseConnection(std::move(context), local),
      qp_(getVerbsEndpoint<Protocol>(*getImpl(local).rdmaEndpoint_).qp()),
      remoteTransport_(remote.transport()) {
  qp_->rtr(getVerbsEndpoint<Protocol>(*getImpl(remote).rdmaEndpoint_).info());
  qp_->rts();
  INFO(CONN, Protocol::name, " connection created on ", transport());
}

template <typename Protocol>
const VerbsMemory& VerbsConnection<Protocol>::memory(const RegisteredMemory& mem, Transport transport) const {
  return getVerbsMemory(getImpl(mem).getTransportInfo(transport));
}

template <typename Protocol>
const VerbsMrInfo& VerbsConnection<Protocol>::remoteMr(const RegisteredMemory& dst, uint64_t offset,
                                                       uint64_t size) const {
  validateTransport(dst, remoteTransport(), offset, size);
  const auto& registration = memory(dst, remoteTransport());
  if (registration.isLocal()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "dst is local, which is not supported");
  }
  return registration.info();
}

template <typename Protocol>
void VerbsConnection<Protocol>::write(RegisteredMemory dst, uint64_t dstOffset, RegisteredMemory src,
                                      uint64_t srcOffset, uint64_t size) {
#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_CONN_IB_WRITE_ENTRY)
  NpKit::CollectCpuEvent(NPKIT_EVENT_CONN_IB_WRITE_ENTRY, uint32_t(size), 0, *NpKit::GetCpuTimestamp(), 0);
#endif

  const auto& dstMrInfo = remoteMr(dst, dstOffset, size);
  validateTransport(src, transport(), srcOffset, size);
  const auto& srcMemory = memory(src, transport());
  if (!srcMemory.isLocal()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "src is remote, which is not supported");
  }

  auto srcMr = srcMemory.mr();
  qp_->stageSendWrite(srcMr, dstMrInfo, (uint32_t)size, /*wrId=*/0, srcOffset, dstOffset, /*signaled=*/true);
  qp_->postSend();
  INFO(CONN, Protocol::name, " write: from ", (uint8_t*)srcMr->getBuff() + srcOffset, " to ",
       (uint8_t*)dstMrInfo.addr + dstOffset, ", size ", size);

#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_CONN_IB_WRITE_EXIT)
  NpKit::CollectCpuEvent(NPKIT_EVENT_CONN_IB_WRITE_EXIT, uint32_t(size), 0, *NpKit::GetCpuTimestamp(), 0);
#endif
}

template <typename Protocol>
void VerbsConnection<Protocol>::flush(int64_t timeoutUsec) {
#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_CONN_IB_FLUSH_ENTRY)
  NpKit::CollectCpuEvent(NPKIT_EVENT_CONN_IB_FLUSH_ENTRY, 0, 0, *NpKit::GetCpuTimestamp(), 0);
#endif

  Timer timer;
  while (!progressFlush()) {
    if (timeoutUsec >= 0 && timer.elapsed() > timeoutUsec) {
      THROW(CONN, Error, ErrorCode::Timeout, "pollSendCq timed out: waited for ", timer.elapsed() / 1e6,
            " seconds. Expected ", qp_->getNumSendCqItems(), " signals");
    }
  }
  INFO(CONN, Protocol::name, " connection flushed");

#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_CONN_IB_FLUSH_EXIT)
  NpKit::CollectCpuEvent(NPKIT_EVENT_CONN_IB_FLUSH_EXIT, 0, 0, *NpKit::GetCpuTimestamp(), 0);
#endif
}

template <typename Protocol>
bool VerbsConnection<Protocol>::progressFlush() {
  if (qp_->getNumSendCqItems() == 0) return true;

  int wcNum = qp_->pollSendCq();
  if (wcNum < 0) {
    THROW(NET, IbError, errno, "pollSendCq failed in progressFlush");
  }
  for (int i = 0; i < wcNum; ++i) {
    int status = qp_->getSendWcStatus(i);
    if (status != static_cast<int>(WsStatus::Success)) {
      THROW(NET, Error, ErrorCode::SystemError, Protocol::name, " work item failed: ", qp_->getSendWcStatusString(i));
    }
  }
  return qp_->getNumSendCqItems() == 0;
}

template class VerbsQp<Ib>;
template class VerbsEndpoint<Ib>;
template class VerbsConnection<Ib>;
template const IbEndpoint& getVerbsEndpoint<Ib>(const RdmaEndpoint&);
template const MrcEndpoint& getVerbsEndpoint<Mrc>(const RdmaEndpoint&);

#if defined(MSCCLPP_USE_MRC)
template class VerbsQp<Mrc>;
template class VerbsEndpoint<Mrc>;
template class VerbsConnection<Mrc>;
#endif

}  // namespace mscclpp
