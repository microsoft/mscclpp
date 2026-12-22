// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "mrc.hpp"

#if defined(MSCCLPP_USE_MRC)

#include <infiniband/verbs.h>
#include <mrc.h>

#include <cstdlib>
#include <cstring>
#include <mscclpp/env.hpp>
#include <mscclpp/numa.hpp>

#include "atomic.hpp"
#include "gdr.hpp"
#include "mrc_hints.hpp"

namespace mscclpp {

// The vendor SDK and OCP headers use different names for the query's attribute type.
template <typename Attr>
static void checkMrcSupport(ibv_context* context, int (*query)(ibv_context*, Attr*, int*)) {
  Attr attr{};
  int supported = 0;
  int ret = query(context, &attr, &supported);
  if (ret != 0) {
    THROW(NET, IbError, ret < 0 ? errno : ret, "mrc_query_device failed");
  }
  if (!supported) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Selected device does not support native MRC");
  }
}

void VerbsDevice::initMrcContext() {
  std::call_once(mrcInit_, [this] {
    if (!env()->ibvSo.empty() && std::getenv("VMRC_LIBIBVERBS_SO")) {
      THROW(NET, Error, ErrorCode::InvalidUsage, "Native MRC cannot use a device opened through the MRC verbs shim");
    }
    checkMrcSupport(verbsCtx_.get(), ::mrc_query_device);
    mrc_context_attr attr{};
    attr.mrc_api_version_used = MRC_API_VER_USED;
    mrcCtx_ = {::mrc_create_context(verbsCtx_.get(), &attr),
               [](mrc_context* ctx) { (void)::mrc_destroy_context(ctx); }};
    if (!mrcCtx_) {
      THROW(NET, IbError, errno, "MRC create context failed (device ", devName_, ")");
    }
    INFO(NET, "Native MRC context initialized on ", devName_);
  });
}

Mrc::Cq* Mrc::createCq(const VerbsDevice& device, int size) {
  return ::mrc_create_cq(device.getMrcContext(), size, nullptr, nullptr, 0);
}
void Mrc::destroyCq(Cq* cq) { (void)::mrc_destroy_cq(cq); }

static mrc_qp_hint* createHint(mrc_context* context, const EndpointConfig::Mrc& options) {
  constexpr int numQpsPerPeer = 1;
  const auto cc = detail::makeMrcCcHint(options, numQpsPerPeer);
  if (!cc) return nullptr;

  mrc_qp_hint_init_attr attr{};
  attr.attr.num_qps_per_peer = numQpsPerPeer;
  attr.attr.num_send_peers = 1;
  static_assert(sizeof(*cc) <= sizeof(attr.attr.vendor_cfg));
  std::memcpy(attr.attr.vendor_cfg, &*cc, sizeof(*cc));
  INFO(NET, "Native MRC QP hint cc_version=", cc->version, " cc_init_rate=", cc->initRate, " cc_min_rate=", cc->minRate,
       " cc_max_rate=", cc->maxRate);
  auto* hint = ::mrc_create_qp_hint(context, &attr);
  if (!hint) {
    THROW(NET, IbError, errno, "mrc_create_qp_hint failed (errno ", errno, ")");
  }
  return hint;
}

bool Mrc::Qp::create(const VerbsDevice& device, Cq* sendCq, Cq* recvCq, const ibv_qp_cap& cap,
                     const EndpointConfig& config) {
  auto* context = device.getMrcContext();
  hint_ = createHint(context, config.mrc);
  mrc_qp_init_attr attr = {};
  attr.send_cq = sendCq;
  attr.recv_cq = recvCq;
  attr.pd = device.getPd();
  attr.cap = cap;
  handle_ = ::mrc_create_qp(context, &attr);
  return handle_ != nullptr;
}

bool Mrc::Qp::reset() {
  // The QP may still reference its hint if destruction fails.
  if (handle_ && ::mrc_destroy_qp(handle_) != 0) return false;
  handle_ = nullptr;
  if (hint_ && ::mrc_destroy_qp_hint(hint_) != 0) return false;
  hint_ = nullptr;
  return true;
}

uint32_t Mrc::Qp::number() const {
  uint32_t qpn;
  int ret = ::mrc_get_qpn(handle_, &qpn);
  if (ret != 0) THROW(NET, IbError, ret < 0 ? errno : ret, "mrc_get_qpn failed");
  return qpn;
}

int Mrc::Qp::modify(ibv_qp_attr* attr, int mask) {
  mrc_qp_attr mrcAttr = {};
  int mrcMask = 0;
  if (hint_ && (mask & IBV_QP_STATE) && attr->qp_state == IBV_QPS_INIT) {
    mrcAttr.qp_hint = hint_;
    mrcMask |= MRC_QP_HINT;
  }
  if (mask & IBV_QP_TIMEOUT) {
    // MRC uses a 1.024us base instead of IB's 4.096us.
    if (attr->timeout > 22) {
      THROW(NET, Error, ErrorCode::InvalidUsage, "Timeout exceeds the native MRC limit");
    }
    mrcAttr.timeout = attr->timeout + 2;
    mrcMask |= MRC_QP_TIMEOUT;
  }
  // DOCA 3.2 still consumes PORT and retry/RNR fields from the verbs attributes.
  mask &=
      ~(IBV_QP_TIMEOUT | IBV_QP_MAX_QP_RD_ATOMIC | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_ALT_PATH | IBV_QP_PATH_MIG_STATE);
  return ::mrc_modify_qp(handle_, attr, mask, &mrcAttr, mrcMask);
}

int Mrc::Qp::postSend(ibv_send_wr* wr, ibv_send_wr** badWr) { return ::mrc_post_send(handle_, wr, badWr); }
int Mrc::Qp::postRecv(ibv_recv_wr* wr, ibv_recv_wr** badWr) { return ::mrc_post_recv(handle_, wr, badWr); }
int Mrc::pollCq(Cq* cq, int count, ibv_wc* wc) { return ::mrc_poll_cq(cq, count, wc); }

MrcConnection::MrcConnection(std::shared_ptr<Context> context, const Endpoint& local, const Endpoint& remote)
    : VerbsConnection(std::move(context), local, remote) {
  if (local.device().type == DeviceType::GPU) {
#if defined(MSCCLPP_USE_CUDA)
    if (!gdrEnabled()) {
      THROW(CONN, Error, ErrorCode::InvalidUsage, "MRC GPU signaling on CUDA requires GDRCopy: ", gdrStatusMessage());
    }
#endif
    const auto& device = getVerbsEndpoint<Mrc>(*getImpl(local).rdmaEndpoint_).device();
    if (!device.isVirtualFunction()) {
      WARN(CONN, "MRC on ", device.getDevName(), " is not using a VF. On platforms that reorder GPU DMA writes ",
           "(e.g. Grace/GB200), use a VF with Data Direct for correct signal ordering.");
    }
  }
  for (int i = 0; i < local.config().rdma.maxRecvWr; ++i) qp_->stageRecv(/*wrId=*/0);
  qp_->postRecv();
}

MrcConnection::~MrcConnection() { stopSignalForwarding(); }

void MrcConnection::startSignalForwarding(std::shared_ptr<uint64_t> mem) {
  if (recvThread_.joinable()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "An MRC connection supports only one active semaphore");
  }
#if defined(MSCCLPP_USE_CUDA)
  if (localDevice().type == DeviceType::GPU) {
    signalGdrMap_ = std::make_unique<GdrMap>(mem, localDevice().id);
  }
#endif
  signalToken_ = std::move(mem);
  stopRecvThread_.store(false, std::memory_order_relaxed);
  recvThread_ = std::thread(&MrcConnection::recvThreadFunc, this);
}

void MrcConnection::stopSignalForwarding() {
  stopRecvThread_.store(true, std::memory_order_relaxed);
  if (recvThread_.joinable()) recvThread_.join();
  signalGdrMap_.reset();
  signalToken_.reset();
}

void MrcConnection::recvThreadFunc() {
  try {
    if (localDevice().type == DeviceType::GPU) {
      MSCCLPP_CUDATHROW(cudaSetDevice(localDevice().id));
      int node = getDeviceNumaNode(localDevice().id);
      if (node >= 0) numaBind(node);
    }
    uint64_t* token = signalGdrMap_ ? signalGdrMap_->hostPtr() : signalToken_.get();
    uint32_t last = 0;
    uint64_t high = 0;
    while (!stopRecvThread_.load(std::memory_order_relaxed)) {
      int count = qp_->pollRecvCq();
      if (count < 0) THROW(NET, IbError, errno, "MRC pollRecvCq failed");
      for (int i = 0; i < count; ++i) {
        if (qp_->getRecvWcStatus(i) != static_cast<int>(WsStatus::Success)) {
          THROW(NET, Error, ErrorCode::SystemError, "MRC recv completion failed: ", qp_->getRecvWcStatusString(i));
        }
        // Ordered notifications carry only the low 32 bits of the increasing semaphore token.
        uint32_t low = qp_->getRecvWcImmData(i);
        if (low < last) high += uint64_t{1} << 32;
        last = low;
        atomicStore(token, high | low, memoryOrderRelease);
        qp_->stageRecv(/*wrId=*/0);
        qp_->postRecv();
      }
    }
  } catch (const std::exception& error) {
    recvThreadErrorMsg_ = error.what();
    recvThreadError_.store(true, std::memory_order_release);
    WARN(NET, "MRC signal forwarding failed: ", recvThreadErrorMsg_);
  }
}

bool MrcConnection::progressFlush() {
  if (recvThreadError_.load(std::memory_order_acquire)) {
    THROW(CONN, Error, ErrorCode::SystemError, "MRC signal forwarding failed: ", recvThreadErrorMsg_);
  }
  return VerbsConnection::progressFlush();
}

void MrcConnection::signal(const RegisteredMemory& dst, uint64_t* token) {
  const auto& info = remoteMr(dst);
  const uint64_t next = *token + 1;
  qp_->stageSendWriteWithImm(nullptr, info, /*size=*/0, /*wrId=*/0, /*srcOffset=*/0, /*dstOffset=*/0,
                             /*signaled=*/true, static_cast<uint32_t>(next));
  qp_->postSend();
  *token = next;
}

void MrcConnection::updateAndSync(RegisteredMemory, uint64_t, uint64_t*, uint64_t) {
  THROW(CONN, Error, ErrorCode::InvalidUsage, "Native MRC does not support addressed updates; use a semaphore");
}

void MrcConnection::accumulate(RegisteredMemory dst, uint64_t dstOffset, int64_t) {
  validateTransport(dst, remoteTransport());
  validateAccumulateBounds(dst, dstOffset);
  THROW(CONN, Error, ErrorCode::InvalidUsage, "accumulate is not supported by native MRC");
}

}  // namespace mscclpp

#endif  // defined(MSCCLPP_USE_MRC)
