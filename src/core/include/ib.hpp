// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_IB_HPP_
#define MSCCLPP_IB_HPP_

#include "verbs.hpp"

namespace mscclpp {

struct Ib {
  using Cq = ibv_cq;
  static constexpr auto protocol = RdmaProtocol::IB;
  static constexpr std::string_view name = "IB";

  static Cq* createCq(const VerbsDevice& device, int size);
  static void destroyCq(Cq* cq);
  static int pollCq(Cq* cq, int count, ibv_wc* wc);

  class Qp {
   public:
    bool create(const VerbsDevice& device, Cq* sendCq, Cq* recvCq, const ibv_qp_cap& cap, const EndpointConfig&);
    bool reset();
    uint32_t number() const;
    int modify(ibv_qp_attr* attr, int mask);
    int postSend(ibv_send_wr* wr, ibv_send_wr** badWr);
    int postRecv(ibv_recv_wr* wr, ibv_recv_wr** badWr);

   private:
    ibv_qp* handle_ = nullptr;
  };
};

using IbQp = VerbsQp<Ib>;
using IbEndpoint = VerbsEndpoint<Ib>;

class IbConnection final : public VerbsConnection<Ib> {
 public:
  IbConnection(std::shared_ptr<Context> context, const Endpoint& local, const Endpoint& remote);
  void updateAndSync(RegisteredMemory dst, uint64_t dstOffset, uint64_t* src, uint64_t newValue) override;
  void accumulate(RegisteredMemory dst, uint64_t dstOffset, int64_t value) override;

 private:
  uint64_t atomicSrc_ = 0;
  RegisteredMemory atomicSrcMem_;
  const VerbsMr* atomicSrcMr_;
};

}  // namespace mscclpp

#endif  // MSCCLPP_IB_HPP_
