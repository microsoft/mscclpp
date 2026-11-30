// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "doca_mrc_qp.hpp"

#include <doca_verbs.h>
#include <doca_verbs_mp.h>
#include <infiniband/verbs.h>
#include <mrc.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iterator>
#include <stdexcept>
#include <string>

namespace mscclpp::detail {
namespace {

void checkNative(int status, const char* operation) {
  if (status != 0)
    throw std::runtime_error(std::string(operation) + ": native status=" + std::to_string(status) +
                             " errno=" + std::to_string(errno) + " (" + std::strerror(errno) + ")");
}

template <typename T, int (*Destroy)(T*)>
struct NativeResource {
  const char* name;
  T* pointer = nullptr;
  ~NativeResource() {
    if (pointer) {
      const int status = Destroy(pointer);
      if (status != 0) {
        std::fprintf(stderr, "%s: native status=%d errno=%d; refusing to release dependent resources\n", name, status,
                     errno);
        std::terminate();
      }
    }
  }
};

class CaptureScope {
 public:
  CaptureScope() {
    checkNative(mscclpp_doca_mrc_capture_begin(), "Native-MRC capture begin (nested capture rejected)");
  }
  ~CaptureScope() {
    if (active_) {
      DocaMrcCapture ignored;
      if (mscclpp_doca_mrc_capture_end(&ignored) != 0) {
        std::fprintf(stderr, "Native-MRC capture scope cleanup failed\n");
        std::terminate();
      }
    }
  }
  DocaMrcCapture finish() {
    DocaMrcCapture result;
    checkNative(mscclpp_doca_mrc_capture_end(&result), "Native-MRC capture end");
    active_ = false;
    return result;
  }

 private:
  bool active_ = true;
};

}  // namespace

struct DocaMrcQp::Impl {
  DocaRcxConfig config;
  NativeResource<mrc_context, mrc_destroy_context> context{"mrc_destroy_context"};
  NativeResource<mrc_cq, mrc_destroy_cq> sendCq{"mrc_destroy_cq(send)"};
  NativeResource<mrc_cq, mrc_destroy_cq> recvCq{"mrc_destroy_cq(recv)"};
  NativeResource<mrc_qp, mrc_destroy_qp> qp{"mrc_destroy_qp"};
  DocaMrcCapture capture;

  void initialize(ibv_pd* pd, const DocaRcxConfig& settings) {
    config = settings;
    mrc_attr capability{};
    int supported = 0;
    checkNative(mrc_query_device(pd->context, &capability, &supported), "mrc_query_device");
    if (!supported) throw std::runtime_error("Requested HCA does not support native MRC");
    mrc_context_attr contextAttr{};
    contextAttr.mrc_api_version_used = MRC_API_VER_USED;
    context.pointer = mrc_create_context(pd->context, &contextAttr);
    if (!context.pointer) checkNative(-1, "mrc_create_context");
    sendCq.pointer = mrc_create_cq(context.pointer, config.queueDepth, nullptr, nullptr, 0);
    if (!sendCq.pointer) checkNative(-1, "mrc_create_cq(send)");
    recvCq.pointer = mrc_create_cq(context.pointer, config.queueDepth, nullptr, nullptr, 0);
    if (!recvCq.pointer) checkNative(-1, "mrc_create_cq(recv)");
    mrc_qp_init_attr attr{};
    attr.pd = pd;
    attr.send_cq = sendCq.pointer;
    attr.recv_cq = recvCq.pointer;
    attr.cap.max_send_wr = config.queueDepth;
    attr.cap.max_recv_wr = config.queueDepth;
    attr.cap.max_send_sge = 1;
    attr.cap.max_recv_sge = 1;
    CaptureScope scope;
    qp.pointer = mrc_create_qp(context.pointer, &attr);
    capture = scope.finish();
    if (!qp.pointer) checkNative(-1, "mrc_create_qp");
    uint32_t qpn = 0;
    checkNative(mrc_get_qpn(qp.pointer, &qpn), "mrc_get_qpn");
    if (capture.count != 1 || capture.qpn != qpn || capture.type != DOCA_VERBS_QP_TYPE_RCX || !capture.external ||
        !capture.context || !capture.qp || !capture.sendCq || !capture.recvCq) {
      throw std::runtime_error("Native-MRC export requires one captured external RCX QP matching mrc_get_qpn: count=" +
                               std::to_string(capture.count) + " native_qpn=" + std::to_string(qpn) +
                               " captured_qpn=" + std::to_string(capture.qpn) +
                               "; check capture-library symbol lookup order and SDK compatibility");
    }
    std::fprintf(stderr, "DocaRcx native-MRC QP captured: qpn=%u type=0x%x external=%u\n", qpn, capture.type,
                 capture.external);
  }
};

DocaMrcQp::DocaMrcQp(ibv_pd* pd, const DocaRcxConfig& config) : impl_(std::make_unique<Impl>()) {
  impl_->initialize(pd, config);
}

DocaMrcQp::~DocaMrcQp() = default;

const DocaMrcCapture& DocaMrcQp::captured() const { return impl_->capture; }

void DocaMrcQp::connect(const DocaRcxAddress& local, const DocaRcxAddress& remote) {
  ibv_qp_attr init{};
  init.qp_state = IBV_QPS_INIT;
  init.port_num = impl_->config.port;
  init.pkey_index = 0;
  init.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
  checkNative(mrc_modify_qp(impl_->qp.pointer, &init,
                            IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS, nullptr, 0),
              "native RESET->INIT");
  ibv_qp_attr rtr{};
  rtr.qp_state = IBV_QPS_RTR;
  switch (std::min(local.mtu, remote.mtu)) {
    case 256:
      rtr.path_mtu = IBV_MTU_256;
      break;
    case 512:
      rtr.path_mtu = IBV_MTU_512;
      break;
    case 1024:
      rtr.path_mtu = IBV_MTU_1024;
      break;
    case 2048:
      rtr.path_mtu = IBV_MTU_2048;
      break;
    case 4096:
      rtr.path_mtu = IBV_MTU_4096;
      break;
    default:
      throw std::invalid_argument("Invalid native-MRC path MTU");
  }
  rtr.dest_qp_num = remote.qpn;
  rtr.rq_psn = 0;
  rtr.min_rnr_timer = 1;
  rtr.ah_attr.dlid = remote.lid;
  rtr.ah_attr.port_num = impl_->config.port;
  rtr.ah_attr.is_global = 1;
  std::copy(remote.gid.begin(), remote.gid.end(), std::begin(rtr.ah_attr.grh.dgid.raw));
  rtr.ah_attr.grh.sgid_index = impl_->config.gidIndex;
  rtr.ah_attr.grh.hop_limit = 255;
  checkNative(
      mrc_modify_qp(impl_->qp.pointer, &rtr,
                    IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MIN_RNR_TIMER,
                    nullptr, 0),
      "native INIT->RTR");
  ibv_qp_attr rts{};
  rts.qp_state = IBV_QPS_RTS;
  rts.retry_cnt = 7;
  rts.rnr_retry = 1;
  rts.sq_psn = 0;
  mrc_qp_attr native{};
  native.timeout = 16;
  checkNative(mrc_modify_qp(impl_->qp.pointer, &rts, IBV_QP_STATE | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN,
                            &native, MRC_QP_TIMEOUT),
              "native RTR->RTS");
}

}  // namespace mscclpp::detail
