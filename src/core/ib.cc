// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "ib.hpp"

#if defined(ENABLE_NPKIT)
#include <mscclpp/npkit/npkit.hpp>
#endif
#if defined(USE_IBVERBS)
#include "ibverbs_wrapper.hpp"
#endif

namespace mscclpp {

#if defined(USE_IBVERBS)
Ib::Cq* Ib::createCq(const VerbsDevice& device, int size) {
  return IBVerbs::ibv_create_cq(device.getVerbsContext(), size, nullptr, nullptr, 0);
}
void Ib::destroyCq(Cq* cq) { IBVerbs::ibv_destroy_cq(cq); }

bool Ib::Qp::create(const VerbsDevice& device, Cq* sendCq, Cq* recvCq, const ibv_qp_cap& cap, const EndpointConfig&) {
  ibv_qp_init_attr attr = {};
  attr.send_cq = sendCq;
  attr.recv_cq = recvCq;
  attr.qp_type = IBV_QPT_RC;
  attr.cap = cap;
  handle_ = IBVerbs::ibv_create_qp(device.getPd(), &attr);
  return handle_ != nullptr;
}

bool Ib::Qp::reset() {
  if (handle_ && IBVerbs::ibv_destroy_qp(handle_) != 0) return false;
  handle_ = nullptr;
  return true;
}

uint32_t Ib::Qp::number() const { return handle_->qp_num; }
int Ib::Qp::modify(ibv_qp_attr* attr, int mask) { return IBVerbs::ibv_modify_qp(handle_, attr, mask); }
int Ib::Qp::postSend(ibv_send_wr* wr, ibv_send_wr** badWr) { return IBVerbs::ibv_post_send(handle_, wr, badWr); }
int Ib::Qp::postRecv(ibv_recv_wr* wr, ibv_recv_wr** badWr) { return IBVerbs::ibv_post_recv(handle_, wr, badWr); }
int Ib::pollCq(Cq* cq, int count, ibv_wc* wc) { return IBVerbs::ibv_poll_cq(cq, count, wc); }
#endif

IbConnection::IbConnection(std::shared_ptr<Context> context, const Endpoint& local, const Endpoint& remote)
    : VerbsConnection(context, local, remote),
      atomicSrcMem_(context->registerMemory(&atomicSrc_, sizeof(atomicSrc_), transport())),
      atomicSrcMr_(memory(atomicSrcMem_, transport()).mr()) {}

void IbConnection::updateAndSync(RegisteredMemory dst, uint64_t dstOffset, uint64_t* src, uint64_t newValue) {
#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_CONN_IB_UPDATE_AND_SYNC_ENTRY)
  NpKit::CollectCpuEvent(NPKIT_EVENT_CONN_IB_UPDATE_AND_SYNC_ENTRY, 0, 0, *NpKit::GetCpuTimestamp(), 0);
#endif
  const auto& info = remoteMr(dst, dstOffset, sizeof(uint64_t));
  const uint64_t oldValue = *src;
  qp_->stageSendAtomicAdd(atomicSrcMr_, info, /*wrId=*/0, dstOffset, newValue - oldValue, /*signaled=*/true);
  qp_->postSend();
  *src = newValue;
  INFO(CONN, "IB atomic write: from ", src, " to ", (uint8_t*)info.addr + dstOffset, ", ", oldValue, " -> ", newValue);
#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_CONN_IB_UPDATE_AND_SYNC_EXIT)
  NpKit::CollectCpuEvent(NPKIT_EVENT_CONN_IB_UPDATE_AND_SYNC_EXIT, 0, 0, *NpKit::GetCpuTimestamp(), 0);
#endif
}

void IbConnection::accumulate(RegisteredMemory dst, uint64_t dstOffset, int64_t value) {
  const auto& info = remoteMr(dst);
  validateAccumulateBounds(dst, dstOffset);
  validateAccumulateAlignment(info.addr, dstOffset);
  qp_->stageSendAtomicAdd(atomicSrcMr_, info, /*wrId=*/0, dstOffset, static_cast<uint64_t>(value), /*signaled=*/true);
  qp_->postSend();
  INFO(CONN, "IB accumulate: dst ", (uint8_t*)info.addr + dstOffset, ", value ", value);
}

}  // namespace mscclpp
