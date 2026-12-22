// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_VERBS_HPP_
#define MSCCLPP_VERBS_HPP_

#include <memory>
#include <mscclpp/core.hpp>
#include <mutex>
#include <string>
#include <string_view>

#include "connection.hpp"
#include "rdma_provider.hpp"

struct ibv_context;
struct ibv_pd;
struct ibv_mr;
struct ibv_qp;
struct ibv_cq;
struct ibv_wc;
struct ibv_send_wr;
struct ibv_recv_wr;
struct ibv_sge;
struct ibv_qp_attr;
struct ibv_qp_cap;
struct mrc_context;

namespace mscclpp {

struct TransportInfo;
struct GpuNetIoDevice;
class GpuNetIoQp;
class VerbsDevice;

struct VerbsMrInfo {
  uint64_t addr;
  uint32_t rkey;
};

class VerbsMr {
 public:
  ~VerbsMr();

  VerbsMrInfo getInfo() const;
  const void* getBuff() const;
  uint32_t getLkey() const;

 private:
  VerbsMr(const VerbsDevice& device, void* buff, std::size_t size);

  ibv_mr* mr_;
  void* buff_;

  friend class VerbsDevice;
};

// QP info to be shared with the remote peer
struct VerbsQpInfo {
  uint16_t lid;
  uint8_t linkLayer;
  uint32_t qpn;
  uint64_t spn;
  int mtu;
  uint64_t iid;
  bool isGrh;
};

// IB and MRC endpoints on the same RDMA slot share the device and protection domain.
class VerbsDevice {
 public:
  explicit VerbsDevice(const std::string& devName);
  ~VerbsDevice();

  const std::string& getDevName() const { return devName_; }
  ibv_context* getVerbsContext() const { return verbsCtx_.get(); }
  ibv_pd* getPd() const { return pd_.get(); }
  mrc_context* getMrcContext() const { return mrcCtx_.get(); }
  bool supportsRdmaAtomics() const { return supportsRdmaAtomics_; }
  bool isMlx5() const { return isMlx5_; }
  bool isDataDirect() const { return isDataDirect_; }
  bool isVirtualFunction() const { return isVF_; }

  std::unique_ptr<const VerbsMr> registerMr(void* buff, std::size_t size) const;
  VerbsQpInfo getPortInfo(int& port, int gidIndex) const;
  GpuNetIoDevice& gpuNetIoDevice();
  void initMrcContext();

 private:
  template <typename T>
  using Handle = std::unique_ptr<T, void (*)(T*)>;

  const std::string devName_;
  int portCount_ = 0;
  bool supportsRdmaAtomics_ = false;
  bool isMlx5_ = false;
  bool isDataDirect_ = false;
  bool isVF_ = false;

  // Destruction runs in reverse order: GPUNetIO and MRC must close before the underlying verbs resources.
  Handle<ibv_context> verbsCtx_{nullptr, nullptr};
  Handle<ibv_pd> pd_{nullptr, nullptr};
  std::once_flag mrcInit_;
  Handle<mrc_context> mrcCtx_{nullptr, nullptr};
  std::unique_ptr<GpuNetIoDevice> gpuNetIoDevice_;
};

enum class WsStatus {
  Success,
};

template <typename Protocol>
class VerbsQp {
 public:
  VerbsQp(VerbsDevice& device, const EndpointConfig& config);
  ~VerbsQp();

  void rtr(const VerbsQpInfo& info);
  void rts();
  void stageSendWrite(const VerbsMr* mr, const VerbsMrInfo& info, uint32_t size, uint64_t wrId, uint64_t srcOffset,
                      uint64_t dstOffset, bool signaled);
  void stageSendAtomicAdd(const VerbsMr* mr, const VerbsMrInfo& info, uint64_t wrId, uint64_t dstOffset,
                          uint64_t addVal, bool signaled);
  void stageSendWriteWithImm(const VerbsMr* mr, const VerbsMrInfo& info, uint32_t size, uint64_t wrId,
                             uint64_t srcOffset, uint64_t dstOffset, bool signaled, unsigned int immData);
  void postSend();

  void stageRecv(uint64_t wrId);
  void stageRecv(const VerbsMr* mr, uint64_t wrId, uint32_t size, uint64_t offset = 0);
  void postRecv();

  int pollSendCq();
  int pollRecvCq();

  VerbsQpInfo& getInfo() { return info_; }
  int getSendWcStatus(int idx) const;
  std::string getSendWcStatusString(int idx) const;
  int getNumSendCqItems() const;
  int getRecvWcStatus(int idx) const;
  std::string getRecvWcStatusString(int idx) const;
  unsigned int getRecvWcImmData(int idx) const;

 private:
  struct SendWrInfo {
    ibv_send_wr* wr;
    ibv_sge* sge;
  };

  struct RecvWrInfo {
    ibv_recv_wr* wr;
    ibv_sge* sge;
  };

  void reset();
  SendWrInfo getNewSendWrInfo();
  RecvWrInfo getNewRecvWrInfo();

  int portNum_;
  int gidIndex_;

  VerbsQpInfo info_;

  typename Protocol::Qp qp_;
  typename Protocol::Cq* sendCq_;
  typename Protocol::Cq* recvCq_;
  std::shared_ptr<std::vector<ibv_wc>> sendWcs_;
  std::shared_ptr<std::vector<ibv_wc>> recvWcs_;
  std::shared_ptr<std::vector<ibv_send_wr>> sendWrs_;
  std::shared_ptr<std::vector<ibv_sge>> sendSges_;
  std::shared_ptr<std::vector<ibv_recv_wr>> recvWrs_;
  std::shared_ptr<std::vector<ibv_sge>> recvSges_;
  int numStagedSend_;
  int numStagedRecv_;
  int numPostedSignaledSend_;
  int numStagedSignaledSend_;

  const int maxSendCqSize_;
  const int maxSendCqPollNum_;
  const int maxSendWr_;
  const int maxWrPerSend_;
  const int maxRecvWr_;
};

// Registration and imported MR metadata are identical for native IB and MRC.
class VerbsMemory final : public RdmaMemory {
 public:
  VerbsMemory(std::shared_ptr<RdmaProvider> provider, std::unique_ptr<const VerbsMr> mr);
  explicit VerbsMemory(const VerbsMrInfo& info);
  bool isLocal() const override { return mr_ != nullptr; }
  void serialize(std::vector<char>& data) const override;
  const VerbsMr* mr() const { return mr_.get(); }
  const VerbsMrInfo& info() const { return info_; }

 private:
  std::unique_ptr<const VerbsMr> mr_;
  VerbsMrInfo info_;
};

template <typename Protocol>
class VerbsEndpoint final : public RdmaEndpoint {
 public:
  VerbsEndpoint(std::shared_ptr<RdmaProvider> provider, VerbsDevice& device, EndpointConfig& config);
  explicit VerbsEndpoint(const VerbsQpInfo& info);
  RdmaProtocol protocol() const override { return Protocol::protocol; }
  bool isLocal() const override { return qp_ != nullptr || gpuNetIoQp_ != nullptr; }
  void serialize(std::vector<char>& data) const override;
  std::shared_ptr<BaseConnection> createConnection(std::shared_ptr<Context> context, const Endpoint& local,
                                                   const Endpoint& remote) const override;
  const std::shared_ptr<VerbsQp<Protocol>>& qp() const { return qp_; }
  const std::shared_ptr<GpuNetIoQp>& gpuNetIoQp() const { return gpuNetIoQp_; }
  const VerbsQpInfo& info() const { return info_; }
  const VerbsDevice& device() const { return *device_; }

 private:
  const VerbsDevice* device_ = nullptr;
  std::shared_ptr<VerbsQp<Protocol>> qp_;
  std::shared_ptr<GpuNetIoQp> gpuNetIoQp_;
  VerbsQpInfo info_;
};

class VerbsProvider final : public RdmaProvider {
 public:
  explicit VerbsProvider(Transport transport);
  std::shared_ptr<RdmaEndpoint> createEndpoint(EndpointConfig& config) override;
  std::shared_ptr<RdmaMemory> registerMemory(void* data, size_t size) override;

 private:
  VerbsDevice device_;
};

template <typename Protocol>
const VerbsEndpoint<Protocol>& getVerbsEndpoint(const RdmaEndpoint& endpoint);
const VerbsMemory& getVerbsMemory(const TransportInfo& info);

std::vector<char>::const_iterator deserializeVerbsEndpoint(const std::vector<char>::const_iterator& pos,
                                                           std::shared_ptr<RdmaEndpoint>& endpoint);
std::vector<char>::const_iterator deserializeVerbsMemory(const std::vector<char>::const_iterator& pos,
                                                         std::shared_ptr<RdmaMemory>& memory);

// The post/write and completion paths are identical. Signaling and atomics belong to each protocol.
template <typename Protocol>
class VerbsConnection : public BaseConnection {
 public:
  VerbsConnection(std::shared_ptr<Context> context, const Endpoint& local, const Endpoint& remote);
  Transport transport() const override { return localEndpoint_.transport(); }
  Transport remoteTransport() const override { return remoteTransport_; }
  void write(RegisteredMemory dst, uint64_t dstOffset, RegisteredMemory src, uint64_t srcOffset,
             uint64_t size) override;
  void flush(int64_t timeoutUsec) override;
  void requestFlush() override {}
  bool progressFlush() override;

 protected:
  const VerbsMemory& memory(const RegisteredMemory& mem, Transport transport) const;
  const VerbsMrInfo& remoteMr(const RegisteredMemory& dst, uint64_t offset = 0, uint64_t size = 0) const;
  std::shared_ptr<VerbsQp<Protocol>> qp_;

 private:
  Transport remoteTransport_;
};

}  // namespace mscclpp

#endif  // MSCCLPP_VERBS_HPP_
