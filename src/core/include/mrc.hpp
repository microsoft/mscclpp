// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_MRC_HPP_
#define MSCCLPP_MRC_HPP_

#include <atomic>
#include <thread>

#include "verbs.hpp"

struct mrc_qp;
struct mrc_cq;
struct mrc_qp_hint;

namespace mscclpp {

class GdrMap;

struct Mrc {
  using Cq = mrc_cq;
  static constexpr auto protocol = RdmaProtocol::MRC;
  static constexpr std::string_view name = "MRC";

  static Cq* createCq(const VerbsDevice& device, int size);
  static void destroyCq(Cq* cq);
  static int pollCq(Cq* cq, int count, ibv_wc* wc);

  class Qp {
   public:
    bool create(const VerbsDevice& device, Cq* sendCq, Cq* recvCq, const ibv_qp_cap& cap, const EndpointConfig& config);
    bool reset();
    uint32_t number() const;
    int modify(ibv_qp_attr* attr, int mask);
    int postSend(ibv_send_wr* wr, ibv_send_wr** badWr);
    int postRecv(ibv_recv_wr* wr, ibv_recv_wr** badWr);

   private:
    mrc_qp* handle_ = nullptr;
    mrc_qp_hint* hint_ = nullptr;
  };
};

using MrcQp = VerbsQp<Mrc>;
using MrcEndpoint = VerbsEndpoint<Mrc>;

class MrcConnection final : public VerbsConnection<Mrc> {
 public:
  MrcConnection(std::shared_ptr<Context> context, const Endpoint& local, const Endpoint& remote);
  ~MrcConnection() override;
  bool isSignalForwarding() const override { return true; }
  void startSignalForwarding(std::shared_ptr<uint64_t> mem) override;
  void stopSignalForwarding() override;
  void signal(const RegisteredMemory& dst, uint64_t* token) override;
  void updateAndSync(RegisteredMemory dst, uint64_t dstOffset, uint64_t* src, uint64_t newValue) override;
  void accumulate(RegisteredMemory dst, uint64_t dstOffset, int64_t value) override;
  bool progressFlush() override;

 private:
  void recvThreadFunc();

  std::thread recvThread_;
  std::atomic<bool> stopRecvThread_{false};
  std::atomic<bool> recvThreadError_{false};
  std::string recvThreadErrorMsg_;
  std::shared_ptr<uint64_t> signalToken_;
  std::unique_ptr<GdrMap> signalGdrMap_;
};

}  // namespace mscclpp

#endif  // MSCCLPP_MRC_HPP_
