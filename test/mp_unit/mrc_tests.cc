// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <infiniband/verbs.h>

#include "mp_unit_tests.hpp"
#include "mrc.hpp"

namespace {
struct MrcTestAccess : mscclpp::BaseConnection {
  using BaseConnection::getImpl;
};
}  // namespace

class NativeMrcTest : public MultiProcessTest {
 protected:
  void SetUp() override {
    if (gEnv->rdmaProtocol != mscclpp::RdmaProtocol::MRC) SKIP_TEST() << "Requires --rdma_backend=mrc";
    const int localRank = rankToLocalRank(gEnv->rank);
    MSCCLPP_CUDATHROW(cudaSetDevice(localRank));
    config = gEnv->rdmaEndpoint(ibIdToTransport(localRank));
    config.device = mscclpp::DeviceType::CPU;
    config.rdma.maxCqSize = config.rdma.maxCqPollNum = config.rdma.maxRecvWr = 8;
    config.rdma.maxSendWr = 16;
    config.rdma.maxWrPerSend = 4;
  }

  mscclpp::EndpointConfig config;
};

TEST(NativeMrcTest, HostModesAndResourceLifetime) {
  using namespace mscclpp;
  for (auto mode : {IbMode::Default, IbMode::Host}) {
    std::array<uint64_t, 8> buffer{};
    auto context = Context::create();
    config.rdma.mode = mode;
    config.mrc = {mode == IbMode::Host, 1048576, 65536, 1048576};
    auto memory = context->registerMemory(buffer.data(), sizeof(buffer), config.transport);
    auto endpoint = context->createEndpoint(config);
    const auto& native = getVerbsEndpoint<Mrc>(*MrcTestAccess::getImpl(endpoint).rdmaEndpoint_);
    ASSERT_NE(native.device().getMrcContext(), nullptr);
    {
      auto other = context->createEndpoint(config);
      const auto& peer = getVerbsEndpoint<Mrc>(*MrcTestAccess::getImpl(other).rdmaEndpoint_);
      EXPECT_EQ(peer.device().getMrcContext(), native.device().getMrcContext());
      EXPECT_NE(peer.qp(), native.qp());
    }
    try {
      native.qp()->stageSendAtomicAdd(nullptr, VerbsMrInfo{}, 0, 0, 1, true);
      FAIL() << "Native MRC must reject network atomics before staging a WR";
    } catch (const Error& error) {
      EXPECT_TRUE(error.getErrorCode() == ErrorCode::InvalidUsage);
    }
    const auto bytes = endpoint.serialize();
    std::weak_ptr<RdmaProvider> provider = MrcTestAccess::getImpl(*context).rdmaProviders_.at(config.transport);
    context.reset();
    EXPECT_TRUE(endpoint.serialize() == bytes);
    if (mode == IbMode::Host)
      endpoint = Endpoint();
    else
      memory = RegisteredMemory();
    EXPECT_FALSE(provider.expired());
    endpoint = Endpoint();
    memory = RegisteredMemory();
    EXPECT_TRUE(provider.expired());
  }
}

TEST(NativeMrcTest, MixedEndpointsShareDeviceAndRegistration) {
  using namespace mscclpp;
  if (!VerbsDevice(getIBDeviceName(config.transport)).supportsRdmaAtomics()) {
    SKIP_TEST() << "Mixed endpoints require a device with both IB atomics and native MRC";
  }
  auto context = Context::create();
  uint64_t buffer = 0;
  auto memory = context->registerMemory(&buffer, sizeof(buffer), config.transport);
  const auto bytes = memory.serialize();
  auto ibConfig = config;
  ibConfig.rdma.protocol = RdmaProtocol::IB;
  auto ib = context->createEndpoint(ibConfig);
  const auto& device = getVerbsEndpoint<Ib>(*MrcTestAccess::getImpl(ib).rdmaEndpoint_).device();
  EXPECT_EQ(device.getMrcContext(), nullptr);

  auto mrc = context->createEndpoint(config);
  const auto& native = getVerbsEndpoint<Mrc>(*MrcTestAccess::getImpl(mrc).rdmaEndpoint_);
  EXPECT_EQ(&device, &native.device());
  EXPECT_NE(device.getMrcContext(), nullptr);
  EXPECT_TRUE(memory.serialize() == bytes);
  EXPECT_TRUE(Endpoint::deserialize(ib.serialize()).config().rdma.protocol == RdmaProtocol::IB);
  EXPECT_TRUE(Endpoint::deserialize(mrc.serialize()).config().rdma.protocol == RdmaProtocol::MRC);
}

TEST(NativeMrcTest, DeviceModeRejected) {
  auto context = mscclpp::Context::create();
  config.rdma.mode = IbMode::Device;
  try {
    context->createEndpoint(config);
    FAIL() << "Native MRC must not use the IB GPUNetIO implementation";
  } catch (const mscclpp::Error& error) {
    EXPECT_TRUE(error.getErrorCode() == mscclpp::ErrorCode::InvalidUsage);
    EXPECT_TRUE(std::string(error.what()).find("Native MRC does not support Device mode") != std::string::npos);
  }
}

TEST(NativeMrcTest, ResetReleasesQpBeforeHint) {
  using namespace mscclpp;
  VerbsDevice device(getIBDeviceName(config.transport));
  device.initMrcContext();
  using Cq = std::unique_ptr<Mrc::Cq, decltype(&Mrc::destroyCq)>;
  Cq send(Mrc::createCq(device, config.rdma.maxCqSize), Mrc::destroyCq);
  Cq recv(Mrc::createCq(device, config.rdma.maxRecvWr), Mrc::destroyCq);
  ASSERT_NE(send.get(), nullptr);
  ASSERT_NE(recv.get(), nullptr);

  int port = config.rdma.port;
  device.getPortInfo(port, config.rdma.gidIndex);
  config.mrc.qpHintEnable = true;
  ibv_qp_cap cap{};
  cap.max_send_wr = config.rdma.maxSendWr;
  cap.max_recv_wr = config.rdma.maxRecvWr;
  cap.max_send_sge = cap.max_recv_sge = 1;
  Mrc::Qp qp;
  if (!qp.create(device, send.get(), recv.get(), cap, config)) {
    EXPECT_TRUE(qp.reset());
    FAIL() << "Failed to create MRC QP";
  }
  ibv_qp_attr attr{};
  attr.qp_state = IBV_QPS_INIT;
  attr.port_num = port;
  attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
  EXPECT_EQ(qp.modify(&attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS), 0);

  // The external fixture can fail either destructor once. A retry must not destroy an already released handle.
  auto stage = gEnv->args.find("mrc_hint_failure");
  if (stage != gEnv->args.end() && (stage->second == "destroy_qp" || stage->second == "destroy_hint")) {
    EXPECT_FALSE(qp.reset());
  }
  EXPECT_TRUE(qp.reset());
  EXPECT_TRUE(qp.reset());
}

TEST(NativeMrcTest, HintFailurePropagates) {
  auto stage = gEnv->args.find("mrc_hint_failure");
  if (stage == gEnv->args.end() || stage->second == "destroy_qp" || stage->second == "destroy_hint") {
    SKIP_TEST() << "Requires an external native API creation failure fixture";
  }
  auto context = mscclpp::Context::create();
  config.mrc.qpHintEnable = true;
  try {
    context->createEndpoint(config);
    FAIL() << "Requested MRC hint failures must not fall back or be ignored";
  } catch (const mscclpp::BaseError& error) {
    const char* expected = stage->second == "hint" ? "mrc_create_qp_hint failed"
                           : stage->second == "qp" ? "MRC create QP failed"
                                                   : "MRC modify QP failed";
    EXPECT_TRUE(std::string(error.what()).find(expected) != std::string::npos);
  }
}
