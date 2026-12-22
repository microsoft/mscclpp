// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <endian.h>

#include <array>
#include <cstring>
#include <mscclpp/core.hpp>
#include <mscclpp/gpunetio_immediate_device.hpp>
#include <sstream>
#include <thread>

#include "../framework.hpp"
#include "connection.hpp"
#include "ib.hpp"
#include "serialization.hpp"
#include "utils_internal.hpp"

namespace {

struct RdmaTestAccess : mscclpp::BaseConnection {
  using BaseConnection::getImpl;
};

class OpaqueRdmaMemory : public mscclpp::RdmaMemory {
 public:
  OpaqueRdmaMemory(std::shared_ptr<mscclpp::RdmaProvider> provider, char metadata)
      : RdmaMemory(std::move(provider)), metadata_(metadata) {}
  bool isLocal() const override { return true; }
  void serialize(std::vector<char>& data) const override { data.push_back(metadata_); }

 private:
  char metadata_;
};

class OpaqueRdmaEndpoint : public mscclpp::RdmaEndpoint {
 public:
  bool isLocal() const override { return true; }
  void serialize(std::vector<char>& data) const override { data.push_back('e'); }
  std::shared_ptr<mscclpp::BaseConnection> createConnection(std::shared_ptr<mscclpp::Context>, const mscclpp::Endpoint&,
                                                            const mscclpp::Endpoint&) const override {
    return {};
  }
};

class OpaqueRdmaProvider : public mscclpp::RdmaProvider {
 public:
  OpaqueRdmaProvider(mscclpp::Transport transport, std::vector<mscclpp::Transport>& calls, void* data, size_t size)
      : transport_(transport), calls_(calls), data_(data), size_(size) {}
  std::shared_ptr<mscclpp::RdmaEndpoint> createEndpoint(mscclpp::EndpointConfig&) override { return {}; }
  std::shared_ptr<mscclpp::RdmaMemory> registerMemory(void* data, size_t size) override {
    EXPECT_EQ(data, data_);
    EXPECT_EQ(size, size_);
    calls_.push_back(transport_);
    return std::make_shared<OpaqueRdmaMemory>(shared_from_this(), static_cast<char>(transport_));
  }

 private:
  mscclpp::Transport transport_;
  std::vector<mscclpp::Transport>& calls_;
  void* data_;
  size_t size_;
};

}  // namespace

TEST(GpuImmediateProtocolTest, AcknowledgmentWindowAndWrap) {
  using Handle = mscclpp::detail::GpuNetIoImmediateDeviceHandle;
  uint64_t next = 0;
  EXPECT_TRUE(Handle::decodeAcknowledgment(Handle::acknowledgmentTag | 6, 5, 9, next));
  EXPECT_EQ(next, 6);
  const uint64_t beforeWrap = Handle::sequenceMask - 1ULL;
  EXPECT_TRUE(Handle::decodeAcknowledgment(Handle::acknowledgmentTag | 2, beforeWrap, beforeWrap + 4, next));
  EXPECT_EQ(next, beforeWrap + 4);
  EXPECT_TRUE(Handle::decodeAcknowledgment(Handle::acknowledgmentTag | 69, 5, 69, next));
  EXPECT_EQ(next, 69);
  EXPECT_FALSE(Handle::decodeAcknowledgment(Handle::commandTag | 6, 5, 9, next));
  EXPECT_FALSE(Handle::decodeAcknowledgment(Handle::acknowledgmentTag | 5, 5, 9, next));
  EXPECT_FALSE(Handle::decodeAcknowledgment(Handle::acknowledgmentTag | 10, 5, 9, next));
  EXPECT_FALSE(Handle::decodeAcknowledgment(Handle::acknowledgmentTag | 6, 9, 5, next));
  EXPECT_FALSE(Handle::decodeAcknowledgment(Handle::acknowledgmentTag | 6, 5, 5 + Handle::compactWindow + 1, next));

  EXPECT_EQ(Handle::commandWindow, Handle::compactWindow);
  EXPECT_FALSE(Handle::shouldAcknowledgeProgress(5, 5));
  EXPECT_FALSE(Handle::shouldAcknowledgeProgress(5 + Handle::acknowledgmentCreditBatch - 1, 5));
  EXPECT_TRUE(Handle::shouldAcknowledgeProgress(5 + Handle::acknowledgmentCreditBatch, 5));
}

TEST(GpuImmediateProtocolTest, CompactTargetFollowsHandleSnapshot) {
  using Handle = mscclpp::detail::GpuNetIoImmediateDeviceHandle;
  const mscclpp::detail::ImmediateRegion first[] = {{0x1000, 8, 1}};
  const mscclpp::detail::ImmediateRegion both[] = {first[0], {0x2000, 8, 2}};
  Handle oldHandle{}, refreshed{};
  oldHandle.regions = first;
  oldHandle.regionCount = 1;
  refreshed.regions = both;
  refreshed.regionCount = 2;
  mscclpp::detail::ImmediateMailbox state{};
  EXPECT_FALSE(oldHandle.validateCompactTarget(state));
  ASSERT_TRUE(refreshed.validateReceiveTarget(state, 0x2000, 2, 1));
  EXPECT_FALSE(oldHandle.validateCompactTarget(state));
  const mscclpp::detail::ImmediateRegion replacement{0x2000, 8, 3};
  Handle rekeyed = oldHandle;
  rekeyed.regions = &replacement;
  EXPECT_FALSE(rekeyed.validateCompactTarget(state));
  EXPECT_TRUE(refreshed.validateCompactTarget(state));

  ASSERT_TRUE(oldHandle.validateReceiveTarget(state, 0x1000, 1, 1));
  EXPECT_TRUE(refreshed.validateCompactTarget(state));
  ASSERT_TRUE(refreshed.validateReceiveTarget(state, 0x2000, 2, 3));
  EXPECT_TRUE(oldHandle.validateCompactTarget(state));
  EXPECT_EQ(state.receiveTarget, 0x1000);
}

TEST(GpuImmediateProtocolTest, SendCqPublishBatchAndBackpressure) {
  using Handle = mscclpp::detail::GpuNetIoImmediateDeviceHandle;
  EXPECT_EQ(Handle::sendCqPublishBatch(1024), 64ULL);
  EXPECT_EQ(Handle::sendCqPublishBatch(64), 16ULL);
  EXPECT_EQ(Handle::sendCqPublishBatch(16), 4ULL);
  EXPECT_EQ(Handle::sendCqPublishBatch(4), 1ULL);
  EXPECT_EQ(Handle::sendCqPublishBatch(1), 1ULL);

  for (uint32_t depth : {4U, 16U, 64U, 256U, 1024U}) {
    const uint64_t batch = Handle::sendCqPublishBatch(depth);
    const uint64_t limit = Handle::sendSqBackpressureLimit(depth, depth);
    EXPECT_GT(limit, 0ULL);
    EXPECT_LT((limit - 1) + (batch - 1), depth);
  }
}

TEST(GpuImmediateProtocolTest, BlueFlameLimitAndSlotGating) {
  using Handle = mscclpp::detail::GpuNetIoImmediateDeviceHandle;
  Handle handle{};
  EXPECT_EQ(Handle::kDefaultBlueFlameLimit, 512U * 1024U);
  EXPECT_EQ(handle.blueFlameLimit, Handle::kDefaultBlueFlameLimit);

  EXPECT_TRUE(handle.useBlueFlame(0, 0));
  EXPECT_TRUE(handle.useBlueFlame(16, 0));
  EXPECT_TRUE(handle.useBlueFlame(Handle::kDefaultBlueFlameLimit, Handle::blueFlameSlotCount - 1));
  EXPECT_FALSE(handle.useBlueFlame(Handle::kDefaultBlueFlameLimit + 1, 0));
  EXPECT_FALSE(handle.useBlueFlame(16, Handle::blueFlameSlotCount));

  handle.blueFlameLimit = 64;
  EXPECT_TRUE(handle.useBlueFlame(0, 0));
  EXPECT_TRUE(handle.useBlueFlame(64, 0));
  EXPECT_FALSE(handle.useBlueFlame(65, 0));

  handle.blueFlameLimit = 0;
  EXPECT_FALSE(handle.useBlueFlame(0, 0));
  EXPECT_FALSE(handle.useBlueFlame(16, 0));
  EXPECT_FALSE(handle.useBlueFlame(Handle::kDefaultBlueFlameLimit, 0));
}

TEST(ReceiveVisibilityTest, PreservesLegacyEndpointWireFormat) {
  using namespace mscclpp;
  struct LegacyConfig {
    Transport transport;
    Device device;
    int maxWriteQueueSize;
    std::array<int, 9> ib;
  };
  static_assert(sizeof(LegacyConfig) == detail::endpointModeWireOffset + sizeof(EndpointConfig::Ib::Mode));
  for (auto mode :
       {EndpointConfig::Ib::Mode::Default, EndpointConfig::Ib::Mode::Host, EndpointConfig::Ib::Mode::HostNoAtomic,
        EndpointConfig::Ib::Mode::Device, EndpointConfig::Ib::Mode::DeviceNoAtomic}) {
    for (auto visibility : {ReceiveVisibility::Explicit, ReceiveVisibility::Implicit}) {
      if (visibility == ReceiveVisibility::Implicit && mode != EndpointConfig::Ib::Mode::DeviceNoAtomic) continue;
      EndpointConfig config(Transport::RDMA7, Device(DeviceType::GPU, 2), 13);
      config.ib.mode = mode;
      config.ib.gidIndex = 3;
      if (visibility == ReceiveVisibility::Implicit) config.ib.receiveVisibility = visibility;
      LegacyConfig legacy;
      std::memcpy(&legacy, &config, sizeof(legacy));
      if (visibility == ReceiveVisibility::Implicit) legacy.ib[8] = 5;
      std::vector<char> expected;
      detail::serialize(expected, legacy);
      std::vector<char> bytes;
      detail::serialize(bytes, config);
      EXPECT_TRUE(bytes == expected);
      EndpointConfig decoded;
      EXPECT_TRUE(detail::deserialize(bytes.cbegin(), decoded) == bytes.cend());
      EXPECT_TRUE(decoded.ib.mode == mode);
      EXPECT_TRUE(decoded.ib.receiveVisibility == visibility);
      if (mode == EndpointConfig::Ib::Mode::DeviceNoAtomic) {
        detail::serialize(bytes, uint64_t{17});
        detail::serialize(bytes, uint64_t{19});
        detail::serialize(bytes, IbQpInfo{});
        detail::serialize(bytes, true);
        detail::serialize(bytes, uint32_t{0x494d0003});
        auto endpoint = Endpoint::deserialize(bytes);
        EXPECT_TRUE(endpoint.config().ib.mode == mode);
        EXPECT_TRUE(endpoint.config().ib.receiveVisibility == visibility);
        EXPECT_TRUE(endpoint.serialize() == bytes);
      }
    }
  }
}

TEST(ReceiveVisibilityTest, RejectsMalformedRdmaRecords) {
  using namespace mscclpp;
  auto rejected = [](const std::vector<char>& bytes) {
    try {
      (void)Endpoint::deserialize(bytes);
      FAIL() << "Accepted malformed RDMA record";
    } catch (const Error& error) {
      EXPECT_TRUE(error.getErrorCode() == ErrorCode::InvalidUsage);
    }
  };
  for (auto [mode, visibility] : {std::pair{EndpointConfig::Ib::Mode::HostNoAtomic, ReceiveVisibility::Explicit},
                                  std::pair{EndpointConfig::Ib::Mode::DeviceNoAtomic, ReceiveVisibility::Explicit},
                                  std::pair{EndpointConfig::Ib::Mode::DeviceNoAtomic, ReceiveVisibility::Implicit}}) {
    EndpointConfig config(Transport::RDMA0, Device(DeviceType::GPU, 0));
    config.ib.mode = mode;
    config.ib.receiveVisibility = visibility;
    std::vector<char> bytes;
    detail::serialize(bytes, config);
    detail::serialize(bytes, uint64_t{1});
    detail::serialize(bytes, uint64_t{2});
    const auto grh = bytes.size() + offsetof(IbQpInfo, isGrh);
    detail::serialize(bytes, IbQpInfo{});
    const auto flag = bytes.size();
    detail::serialize(bytes, true);
    if (mode == EndpointConfig::Ib::Mode::DeviceNoAtomic) detail::serialize(bytes, uint32_t{0x494d0003});
    EXPECT_TRUE(Endpoint::deserialize(bytes).serialize() == bytes);
    if (mode == EndpointConfig::Ib::Mode::DeviceNoAtomic) {
      for (Device device : {Device(DeviceType::CPU, 0), Device(DeviceType::Unknown, 0), Device(DeviceType::GPU, -1)}) {
        auto invalid = bytes;
        std::memcpy(invalid.data() + offsetof(EndpointConfig, device), &device, sizeof(device));
        rejected(invalid);
      }
      bytes.push_back(0);
      rejected(bytes);
      bytes.pop_back();
    }
    bytes[grh] = 2;
    rejected(bytes);
    bytes[grh] = 1;
    bytes[flag] = 2;
    rejected(bytes);
    if (mode == EndpointConfig::Ib::Mode::DeviceNoAtomic) {
      bytes[flag] = 0;
      rejected(bytes);
      bytes[flag] = 1;
      bytes.resize(flag + sizeof(bool));
      rejected(bytes);
      detail::serialize(bytes, uint32_t{0x494d0002});
      rejected(bytes);
    }
  }
}

TEST(ReceiveVisibilityTest, RejectsInvalidPoliciesBeforeEndpointCreation) {
  using namespace mscclpp;
  auto context = Context::create();
  auto rejected = [&](const EndpointConfig& config, const char* message) {
    try {
      context->createEndpoint(config);
      FAIL() << "Expected invalid receive visibility to be rejected";
    } catch (const Error& error) {
      EXPECT_TRUE(error.getErrorCode() == ErrorCode::InvalidUsage);
      EXPECT_TRUE(std::string(error.what()).find(message) != std::string::npos);
    }
  };
  EndpointConfig config(Transport::RDMA0, DeviceType::CPU);
  config.ib.receiveVisibility = ReceiveVisibility::Implicit;
  for (auto mode : {EndpointConfig::Ib::Mode::Default, EndpointConfig::Ib::Mode::Host,
                    EndpointConfig::Ib::Mode::HostNoAtomic, EndpointConfig::Ib::Mode::Device}) {
    config.ib.mode = mode;
    rejected(config, "Implicit receive visibility requires RDMA DeviceNoAtomic mode");
  }
  config.ib.mode = EndpointConfig::Ib::Mode::DeviceNoAtomic;
  for (auto invalid : {static_cast<Transport>(-1), Transport::NumTransports}) {
    config.transport = invalid;
    for (auto visibility : {ReceiveVisibility::Explicit, ReceiveVisibility::Implicit}) {
      config.ib.receiveVisibility = visibility;
      rejected(config, "Invalid transport in EndpointConfig");
    }
  }
  config.transport = Transport::Ethernet;
  config.ib.receiveVisibility = ReceiveVisibility::Implicit;
  rejected(config, "Implicit receive visibility requires RDMA DeviceNoAtomic mode");
  config.ib.receiveVisibility = static_cast<ReceiveVisibility>(123);
  rejected(config, "Invalid receive visibility policy");
  config.ib.receiveVisibility = ReceiveVisibility::Explicit;
  config.ib.mode = static_cast<EndpointConfig::Ib::Mode>(5);
  rejected(config, "Invalid IB endpoint mode");

  // Truncated RDMA and Ethernet Endpoint::deserialize payloads must fail cleanly.
  {
    EndpointConfig rdmaCfg(Transport::RDMA0, DeviceType::CPU, 0);
    rdmaCfg.ib.mode = EndpointConfig::Ib::Mode::Host;
    std::vector<char> truncated;
    detail::serialize(truncated, rdmaCfg);
    detail::serialize(truncated, uint64_t{1});
    detail::serialize(truncated, uint64_t{2});
    truncated.push_back(0);
    bool threw = false;
    try {
      (void)Endpoint::deserialize(truncated);
    } catch (const Error& error) {
      threw = (error.getErrorCode() == ErrorCode::Aborted);
    }
    EXPECT_TRUE(threw);
  }
  {
    EndpointConfig ethCfg(Transport::Ethernet, DeviceType::CPU, 0);
    std::vector<char> truncated;
    detail::serialize(truncated, ethCfg);
    detail::serialize(truncated, uint64_t{1});
    detail::serialize(truncated, uint64_t{2});
    truncated.push_back(0);
    bool threw = false;
    try {
      (void)Endpoint::deserialize(truncated);
    } catch (const Error& error) {
      threw = (error.getErrorCode() == ErrorCode::Aborted);
    }
    EXPECT_TRUE(threw);
  }
  // Malformed Transport values in serialized EndpointConfig must throw mscclpp::Error (not std::out_of_range).
  for (auto badTransport :
       {Transport::NumTransports, static_cast<Transport>(static_cast<size_t>(Transport::NumTransports) + 7)}) {
    for (auto mode : {EndpointConfig::Ib::Mode::DeviceNoAtomic, detail::implicitReceiveModeWire}) {
      EndpointConfig validCfg(Transport::RDMA0, DeviceType::CPU, 0);
      validCfg.ib.mode = EndpointConfig::Ib::Mode::DeviceNoAtomic;
      if (mode == detail::implicitReceiveModeWire) validCfg.ib.receiveVisibility = ReceiveVisibility::Implicit;
      std::vector<char> malformed;
      detail::serialize(malformed, validCfg);
      std::memcpy(malformed.data(), &badTransport, sizeof(badTransport));
      EndpointConfig decoded;
      bool threw = false;
      try {
        (void)detail::deserialize(malformed.cbegin(), decoded);
      } catch (const Error& error) {
        threw = (error.getErrorCode() == ErrorCode::InvalidUsage) &&
                (std::string(error.what()).find("Invalid transport in serialized EndpointConfig") != std::string::npos);
      }
      EXPECT_TRUE(threw);
    }
  }
}

class LocalCommunicatorTest : public ::mscclpp::test::TestCase {
 protected:
  void SetUp() override {
    bootstrap = std::make_shared<mscclpp::TcpBootstrap>(0, 1);
    bootstrap->initialize(bootstrap->createUniqueId());
    comm = std::make_shared<mscclpp::Communicator>(bootstrap);
  }

  std::shared_ptr<mscclpp::TcpBootstrap> bootstrap;
  std::shared_ptr<mscclpp::Communicator> comm;
};

TEST(TransportFlagsTest, OutputStream) {
  auto toString = [](const mscclpp::TransportFlags& transportFlags) {
    std::ostringstream os;
    os << transportFlags;
    return os.str();
  };

  EXPECT_EQ(toString(mscclpp::NoTransports), std::string("{}"));
  EXPECT_EQ(toString(mscclpp::Transport::CudaIpc), std::string("{IPC}"));
  EXPECT_EQ(toString(mscclpp::Transport::CudaIpc | mscclpp::Transport::RDMA0 | mscclpp::Transport::Ethernet),
            std::string("{IPC, RDMA0, ETH}"));
  EXPECT_EQ(toString(mscclpp::Transport::RDMA0 | mscclpp::Transport::RDMA7), std::string("{RDMA0, RDMA7}"));
}

TEST(TransportFlagsTest, RdmaTransportWireEncoding) {
  using namespace mscclpp;
  const std::array rdma = {Transport::RDMA0, Transport::RDMA1, Transport::RDMA2, Transport::RDMA3,
                           Transport::RDMA4, Transport::RDMA5, Transport::RDMA6, Transport::RDMA7};
  for (size_t i = 0; i < rdma.size(); ++i) {
    auto flags = rdma[i] | Transport::Ethernet;
    // Historical wire tags are 2-9, with Ethernet in bit 10.
    int32_t tag = static_cast<int32_t>(i + 2);
    std::bitset<11> bits((uint64_t{1} << (i + 2)) | (uint64_t{1} << 10));
    std::vector<char> generic, legacy;
    detail::serialize(generic, rdma[i]);
    detail::serialize(generic, flags);
    detail::serialize(legacy, tag);
    detail::serialize(legacy, bits);
    EXPECT_TRUE(generic == legacy);
    TransportFlags restored;
    detail::deserialize(generic.cbegin() + sizeof(Transport), restored);
    EXPECT_TRUE(restored.has(rdma[i]));
    EXPECT_TRUE(restored.has(Transport::Ethernet));
    EXPECT_EQ(restored.count(), size_t{2});
  }
}

TEST(LocalCommunicatorTest, RegisterMemory) {
  int dummy[42];
  auto memory = comm->registerMemory(&dummy, sizeof(dummy), mscclpp::NoTransports);
  EXPECT_EQ(memory.data(), &dummy);
  EXPECT_EQ(memory.size(), sizeof(dummy));
  EXPECT_EQ(memory.transports(), mscclpp::NoTransports);
}

TEST(LocalCommunicatorTest, SendMemoryToSelf) {
  int dummy[42];
  auto memory = comm->registerMemory(&dummy, sizeof(dummy), mscclpp::NoTransports);
  comm->sendMemory(memory, 0);
  auto memoryFuture = comm->recvMemory(0);
  auto sameMemory = memoryFuture.get();
  EXPECT_EQ(sameMemory.data(), memory.data());
  EXPECT_EQ(sameMemory.size(), memory.size());
  EXPECT_EQ(sameMemory.transports(), memory.transports());
}

TEST(LocalCommunicatorTest, RecvMemoryFromSelfBeforeSend) {
  int first[1];
  int second[2];
  auto firstMemory = comm->registerMemory(&first, sizeof(first), mscclpp::NoTransports);
  auto secondMemory = comm->registerMemory(&second, sizeof(second), mscclpp::NoTransports);

  auto firstFuture = comm->recvMemory(0);
  comm->sendMemory(firstMemory, 0);
  auto secondFuture = comm->recvMemory(0);
  comm->sendMemory(secondMemory, 0);

  EXPECT_EQ(firstFuture.get().data(), firstMemory.data());
  EXPECT_EQ(secondFuture.get().data(), secondMemory.data());
}

TEST(RdmaProviderTest, ImportedEndpointPreservesWireBytes) {
  using namespace mscclpp;
  IbQpInfo info;
  std::memset(&info, 0xa5, sizeof(info));
  info.lid = 17;
  info.linkLayer = 1;
  info.qpn = 23;
  info.spn = 31;
  info.mtu = 4;
  info.iid = 41;
  info.isGrh = true;
  for (auto mode :
       {EndpointConfig::Ib::Mode::Host, EndpointConfig::Ib::Mode::HostNoAtomic, EndpointConfig::Ib::Mode::Device}) {
    bool noAtomic = mode == EndpointConfig::Ib::Mode::HostNoAtomic;
    EndpointConfig config(Transport::RDMA7, DeviceType::CPU, 13);
    config.ib.mode = mode;
    if (mode == EndpointConfig::Ib::Mode::Device) config.device = Device(DeviceType::GPU, 0);
    config.ib.gidIndex = 3;
    uint64_t hostHash = 43;
    uint64_t pidHash = 47;
    std::vector<char> bytes;
    detail::serialize(bytes, config);
    detail::serialize(bytes, hostHash);
    detail::serialize(bytes, pidHash);
    detail::serialize(bytes, info);
    detail::serialize(bytes, noAtomic);

    auto endpoint = Endpoint::deserialize(bytes);
    EXPECT_TRUE(endpoint.serialize() == bytes);
    EXPECT_FALSE(RdmaTestAccess::getImpl(endpoint).rdmaEndpoint_->isLocal());
  }
}

TEST(RdmaProviderTest, SerializationOverloadDispatchesToOpaqueEndpoint) {
  using namespace mscclpp;
  std::shared_ptr<RdmaEndpoint> endpoint = std::make_shared<OpaqueRdmaEndpoint>();
  std::vector<char> bytes{'p'};
  detail::serialize(bytes, *endpoint);
  EXPECT_TRUE(bytes == (std::vector<char>{'p', 'e'}));
}

TEST(RdmaProviderTest, DeserializationOverloadsReturnNextIterator) {
  using namespace mscclpp;
  std::vector<char> bytes{'p'};
  detail::serialize(bytes, IbQpInfo{});
  detail::serialize(bytes, false);
  detail::serialize(bytes, IbMrInfo{});
  bytes.push_back('s');

  const auto endpointPos = bytes.cbegin() + 1;
  std::shared_ptr<RdmaEndpoint> endpoint;
  const auto memoryPos = detail::deserialize(endpointPos, EndpointConfig(Transport::RDMA7, DeviceType::CPU), endpoint);
  EXPECT_TRUE(endpointPos == bytes.cbegin() + 1);
  ASSERT_TRUE(memoryPos == endpointPos + sizeof(IbQpInfo) + sizeof(bool));

  std::shared_ptr<RdmaMemory> memory;
  const auto next = detail::deserialize(memoryPos, Transport::RDMA0, memory);
  EXPECT_TRUE(memoryPos == endpointPos + sizeof(IbQpInfo) + sizeof(bool));
  ASSERT_TRUE(next == bytes.cend() - 1);
  EXPECT_EQ(*next, 's');
}

TEST(RdmaProviderTest, ImportedMemoryPreservesRecordOrderAndBytes) {
  using namespace mscclpp;
  uint64_t buffer = 0;
  void* ptr = &buffer;
  size_t size = sizeof(buffer);
  uint64_t hostHash = getHostHash() ^ 1;
  uint64_t pidHash = getPidHash();
  TransportFlags transports = Transport::RDMA0 | Transport::RDMA1;
  int8_t transportCount = 3;
  std::vector<char> bytes;
  detail::serialize(bytes, ptr);
  detail::serialize(bytes, size);
  detail::serialize(bytes, hostHash);
  detail::serialize(bytes, pidHash);
  detail::serialize(bytes, transports);
  detail::serialize(bytes, transportCount);
  uint64_t address = 0x1000;
  for (auto transport : {Transport::RDMA1, Transport::RDMA0, Transport::RDMA1}) {
    IbMrInfo info;
    std::memset(&info, 0x5a, sizeof(info));
    info.addr = address;
    info.rkey = 53;
    detail::serialize(bytes, transport);
    detail::serialize(bytes, info);
    address += 0x100;
  }

  auto memory = RegisteredMemory::deserialize(bytes);
  EXPECT_TRUE(memory.serialize() == bytes);
  EXPECT_EQ(memory.data(), nullptr);
  const auto& firstIb1 = getIbMemory(RdmaTestAccess::getImpl(memory).getTransportInfo(Transport::RDMA1));
  EXPECT_EQ(firstIb1.info().addr, uint64_t{0x1000});
  EXPECT_FALSE(firstIb1.isLocal());
}

TEST(RdmaProviderTest, ImportedMemoryPreservesMixedIpcMetadataBytes) {
  using namespace mscclpp;
  uint64_t buffer = 0;
  void* ptr = &buffer;
  size_t size = sizeof(buffer);
  uint64_t hostHash = getHostHash();
  uint64_t pidHash = getPidHash();
  TransportFlags transports = Transport::CudaIpc | Transport::RDMA1;
  int8_t transportCount = 3;
  GpuIpcMemHandle ipc;
  std::memset(&ipc, 0xa7, sizeof(ipc));
  ipc.typeFlags = GpuIpcMemHandle::Type::RuntimeIpc;
  ipc.baseSize = size;
  ipc.offsetFromBase = 0;
  IbMrInfo mr;
  std::memset(&mr, 0x5a, sizeof(mr));
  mr.addr = 0x2000;
  mr.rkey = 59;
  std::vector<char> bytes;
  detail::serialize(bytes, ptr);
  detail::serialize(bytes, size);
  detail::serialize(bytes, hostHash);
  detail::serialize(bytes, pidHash);
  detail::serialize(bytes, transports);
  detail::serialize(bytes, transportCount);
  detail::serialize(bytes, Transport::RDMA1);
  detail::serialize(bytes, mr);
  detail::serialize(bytes, Transport::CudaIpc);
  detail::serialize(bytes, ipc);
  detail::serialize(bytes, Transport::RDMA1);
  detail::serialize(bytes, mr);

  // Same-process runtime IPC metadata requires no GPU import or address query.
  auto memory = RegisteredMemory::deserialize(bytes);
  EXPECT_TRUE(memory.serialize() == bytes);
  EXPECT_EQ(memory.data(), ptr);
  const auto& ipcInfo = RdmaTestAccess::getImpl(memory).getTransportInfo(Transport::CudaIpc);
  try {
    getIbMemory(ipcInfo);
    FAIL() << "Expected IB memory access to reject an IPC record";
  } catch (const Error& error) {
    EXPECT_TRUE(error.getErrorCode() == ErrorCode::InvalidUsage);
  }
}

TEST(RdmaProviderTest, RegisteredMemoryKeepsProviderMetadataOpaque) {
  using namespace mscclpp;
  uint64_t buffer = 0;
  void* ptr = &buffer;
  size_t size = sizeof(buffer);
  std::vector<Transport> calls;
  std::vector<std::weak_ptr<RdmaProvider>> providers;
  auto context = Context::create();
  // These test doubles are opaque to generic code and are never used for IB I/O.
  for (auto transport : {Transport::RDMA7, Transport::RDMA1, Transport::RDMA0}) {
    auto provider = std::make_shared<OpaqueRdmaProvider>(transport, calls, ptr, size);
    providers.push_back(provider);
    RdmaTestAccess::getImpl(*context).rdmaProviders_.emplace(transport, std::move(provider));
  }
  TransportFlags transports =
      Transport::RDMA7 | Transport::RDMA0 | Transport::RDMA1 | Transport::Ethernet | Transport::Unknown;
  auto memory = context->registerMemory(ptr, size, transports);
  EXPECT_TRUE(calls == (std::vector<Transport>{Transport::RDMA0, Transport::RDMA1, Transport::RDMA7}));
  EXPECT_EQ(memory.data(), ptr);
  EXPECT_EQ(memory.size(), size);
  EXPECT_EQ(memory.transports(), transports);

  uint64_t hostHash = getHostHash();
  uint64_t pidHash = getPidHash();
  int8_t transportCount = 3;
  std::vector<char> bytes;
  detail::serialize(bytes, ptr);
  detail::serialize(bytes, size);
  detail::serialize(bytes, hostHash);
  detail::serialize(bytes, pidHash);
  detail::serialize(bytes, transports);
  detail::serialize(bytes, transportCount);
  for (auto transport : calls) {
    detail::serialize(bytes, transport);
    detail::serialize(bytes, static_cast<char>(transport));
  }
  context.reset();
  for (const auto& provider : providers) EXPECT_FALSE(provider.expired());
  EXPECT_TRUE(memory.serialize() == bytes);
  memory = RegisteredMemory();
  for (const auto& provider : providers) EXPECT_TRUE(provider.expired());
}

TEST(RdmaProviderTest, EndpointRoutingPreservesIbDeviceCompatibility) {
  using namespace mscclpp;
  auto importEndpoint = [](Transport transport, EndpointConfig::Ib::Mode mode) {
    EndpointConfig config(transport, DeviceType::CPU);
    config.ib.mode = mode;
    if (mode == EndpointConfig::Ib::Mode::Device) config.device = Device(DeviceType::GPU, 0);
    uint64_t hostHash = 61;
    uint64_t pidHash = 67;
    std::vector<char> bytes;
    detail::serialize(bytes, config);
    detail::serialize(bytes, hostHash);
    detail::serialize(bytes, pidHash);
    if (AllRDMATransports.has(transport)) {
      detail::serialize(bytes, IbQpInfo{});
      detail::serialize(bytes, false);
    }
    return Endpoint::deserialize(bytes);
  };
  auto context = Context::create();
  for (auto mode : {EndpointConfig::Ib::Mode::Host, EndpointConfig::Ib::Mode::Device}) {
    for (auto pair :
         {std::pair{Transport::RDMA0, Transport::RDMA7}, std::pair{Transport::RDMA7, Transport::RDMA0},
          std::pair{Transport::RDMA0, Transport::CudaIpc}, std::pair{Transport::CudaIpc, Transport::RDMA0}}) {
      auto local = importEndpoint(pair.first, mode);
      auto remote = importEndpoint(pair.second, mode);
      try {
        context->connect(local, remote);
        FAIL() << "Expected endpoint routing to reject connection construction";
      } catch (const Error& error) {
        EXPECT_TRUE(error.getErrorCode() == ErrorCode::InvalidUsage);
        // Imported local IB endpoints stop at the provider factory, before NIC/GPU access.
        const char* expected = AllRDMATransports.has(pair.first) && AllRDMATransports.has(pair.second)
                                   ? "Cannot create a connection from a remote IB endpoint"
                                   : "Transport mismatch";
        EXPECT_TRUE(std::string(error.what()).find(expected) != std::string::npos);
      }
    }
  }
}

TEST(RdmaProviderTest, DeviceModeRequiresGpuEndpoint) {
  using namespace mscclpp;
  if (getIBDeviceCount() == 0) {
    SKIP_TEST() << "Requires an IB device";
  }
  auto context = Context::create();
  EndpointConfig config(Transport::RDMA0, DeviceType::CPU);
#if defined(MSCCLPP_GPUNETIO_SDK)
  config.ib.mode = EndpointConfig::Ib::Mode::DeviceNoAtomic;
#else
  config.ib.mode = EndpointConfig::Ib::Mode::Device;
#endif
  try {
    context->createEndpoint(config);
    FAIL() << "Expected IB Device mode to reject a CPU endpoint";
  } catch (const Error& error) {
    EXPECT_TRUE(error.getErrorCode() == ErrorCode::InvalidUsage);
    EXPECT_TRUE(std::string(error.what()).find("IB Device mode requires a GPU endpoint") != std::string::npos);
  }
}

#if defined(MSCCLPP_GPUNETIO_SDK)
TEST(RdmaProviderTest, SdkProviderRejectsAtomicDeviceMode) {
  using namespace mscclpp;
  auto context = Context::create();
  EndpointConfig config(Transport::RDMA0);
  config.ib.mode = EndpointConfig::Ib::Mode::Device;
  try {
    context->createEndpoint(config);
    FAIL() << "Expected the SDK provider to reject the OSS atomic protocol";
  } catch (const Error& error) {
    EXPECT_TRUE(error.getErrorCode() == ErrorCode::InvalidUsage);
    EXPECT_TRUE(std::string(error.what()).find("Atomic Device mode requires the default OSS provider") !=
                std::string::npos);
  }
}
#else
TEST(RdmaProviderTest, DefaultProviderRejectsDeviceNoAtomicMode) {
  using namespace mscclpp;
  auto context = Context::create();
  EndpointConfig config(Transport::RDMA0);
  config.ib.mode = EndpointConfig::Ib::Mode::DeviceNoAtomic;
  try {
    context->createEndpoint(config);
    FAIL() << "Expected the default provider to reject DeviceNoAtomic mode";
  } catch (const Error& error) {
    EXPECT_TRUE(error.getErrorCode() == ErrorCode::InvalidUsage);
    EXPECT_TRUE(std::string(error.what()).find("DeviceNoAtomic requires the opt-in SDK provider") != std::string::npos);
  }
}
#endif

#if !defined(__HIP_PLATFORM_AMD__)
TEST(RdmaProviderTest, DeviceConnectionUsesProviderResources) {
  using namespace mscclpp;
  if (getIBDeviceCount() == 0) {
    SKIP_TEST() << "Requires an IB device";
  }
  {
    IbCtx ibContext(getIBDeviceName(Transport::RDMA0));
#if defined(MSCCLPP_GPUNETIO_SDK)
    if (!ibContext.isMlx5() || !ibContext.isDataDirect()) {
      SKIP_TEST() << "Requires an mlx5 Data Direct device";
    }
#else
    if (!ibContext.supportsRdmaAtomics()) {
      SKIP_TEST() << "Requires an IB device with RDMA atomics";
    }
#endif
  }
  MSCCLPP_CUDATHROW(cudaSetDevice(0));
  int major = 0;
  MSCCLPP_CUDATHROW(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
  if (major < 9) {
    SKIP_TEST() << "Requires Hopper or newer";
  }
  auto context = Context::create();
  EndpointConfig config(Transport::RDMA0, Device(DeviceType::GPU, 0));
#if defined(MSCCLPP_GPUNETIO_SDK)
  config.ib.mode = EndpointConfig::Ib::Mode::DeviceNoAtomic;
#else
  config.ib.mode = EndpointConfig::Ib::Mode::Device;
#endif
  auto endpoint = context->createEndpoint(config);
  ASSERT_TRUE(RdmaTestAccess::getImpl(endpoint).rdmaEndpoint_->isLocal());
  auto remote = Endpoint::deserialize(endpoint.serialize());
  EXPECT_FALSE(RdmaTestAccess::getImpl(remote).rdmaEndpoint_->isLocal());
  auto connection = context->connect(endpoint, remote);
  auto& connImpl = RdmaTestAccess::getImpl(connection);
  ASSERT_TRUE(connImpl->isDeviceBackend());
#if defined(MSCCLPP_GPUNETIO_SDK)
  ASSERT_TRUE(connImpl->isImmediateBackend());
  ASSERT_NE(connImpl->getImmediateBackendInfo().qp, nullptr);
#else
  ASSERT_NE(connImpl->getDeviceBackendInfo().qp, nullptr);
#endif

  auto buffer = detail::gpuCallocShared<uint64_t>();
  auto memory = context->registerMemory(buffer.get(), sizeof(uint64_t), Transport::RDMA0);
  auto remoteMemory = RegisteredMemory::deserialize(memory.serialize());
  const auto& ibMemory = getIbMemory(RdmaTestAccess::getImpl(memory).getTransportInfo(Transport::RDMA0));
  auto localHandle = connImpl->getDeviceMemoryInfo(memory);
  auto remoteHandle = connImpl->getDeviceMemoryInfo(remoteMemory);
  EXPECT_EQ(localHandle.addr, ibMemory.info().addr);
  EXPECT_EQ(localHandle.key, htobe32(ibMemory.mr()->getLkey()));
  EXPECT_EQ(localHandle.inlineable, 1U);
  EXPECT_EQ(remoteHandle.addr, ibMemory.info().addr);
  EXPECT_EQ(remoteHandle.key, htobe32(ibMemory.info().rkey));
  EXPECT_EQ(remoteHandle.inlineable, 0U);
  {
    uint64_t hostValue = 0;
    auto hostMemory = context->registerMemory(&hostValue, sizeof(hostValue), Transport::RDMA0);
    auto pinnedHost = detail::gpuCallocHostShared<uint64_t>();
    auto pinnedMemory = context->registerMemory(pinnedHost.get(), sizeof(uint64_t), Transport::RDMA0);
    auto hostHandle = connImpl->getDeviceMemoryInfo(hostMemory);
    auto pinnedHandle = connImpl->getDeviceMemoryInfo(pinnedMemory);
    EXPECT_EQ(hostHandle.addr, reinterpret_cast<uint64_t>(&hostValue));
    EXPECT_EQ(hostHandle.inlineable, 0U);
    EXPECT_EQ(pinnedHandle.addr, reinterpret_cast<uint64_t>(pinnedHost.get()));
    EXPECT_EQ(pinnedHandle.inlineable, 0U);
  }

#if defined(MSCCLPP_GPUNETIO_SDK)
  auto first = connImpl->getImmediateBackendInfo();
  const auto& memoryRecord = RdmaTestAccess::getImpl(memory).getTransportInfo(Transport::RDMA0).rdmaMemory;
  const auto references = memoryRecord.use_count();
  std::array<detail::GpuNetIoImmediateDeviceHandle, 8> repeated{};
  std::vector<std::thread> extractors;
  for (auto& handle : repeated) {
    extractors.emplace_back([&connImpl, &handle] { handle = connImpl->getImmediateBackendInfo(); });
  }
  for (auto& thread : extractors) thread.join();
  for (const auto& handle : repeated) {
    EXPECT_EQ(handle.regions, first.regions);
    EXPECT_EQ(handle.regionCount, first.regionCount);
  }
  EXPECT_EQ(memoryRecord.use_count(), references);

  auto extraBuffer = detail::gpuCallocShared<uint64_t>();
  std::weak_ptr<RdmaMemory> extraRegistration;
  {
    auto extraMemory = context->registerMemory(extraBuffer.get(), sizeof(uint64_t), Transport::RDMA0);
    extraRegistration = RdmaTestAccess::getImpl(extraMemory).getTransportInfo(Transport::RDMA0).rdmaMemory;
  }
  EXPECT_TRUE(extraRegistration.expired());
  EXPECT_EQ(connImpl->getImmediateBackendInfo().regions, first.regions);

  auto extraMemory = context->registerMemory(extraBuffer.get(), sizeof(uint64_t), Transport::RDMA0);
  extraRegistration = RdmaTestAccess::getImpl(extraMemory).getTransportInfo(Transport::RDMA0).rdmaMemory;
  auto refreshed = connImpl->getImmediateBackendInfo();
  EXPECT_NE(refreshed.regions, first.regions);
  EXPECT_EQ(refreshed.regionCount, first.regionCount + 1);
  EXPECT_EQ(connImpl->getImmediateBackendInfo().regions, refreshed.regions);

  std::vector<detail::ImmediateRegion> oldRegions(first.regionCount), newRegions(refreshed.regionCount);
  MSCCLPP_CUDATHROW(
      cudaMemcpy(oldRegions.data(), first.regions, oldRegions.size() * sizeof(oldRegions[0]), cudaMemcpyDeviceToHost));
  MSCCLPP_CUDATHROW(cudaMemcpy(newRegions.data(), refreshed.regions, newRegions.size() * sizeof(newRegions[0]),
                               cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < oldRegions.size(); ++i) {
    EXPECT_EQ(oldRegions[i].address, newRegions[i].address);
    EXPECT_EQ(oldRegions[i].bytes, newRegions[i].bytes);
    EXPECT_EQ(oldRegions[i].key, newRegions[i].key);
  }
  EXPECT_EQ(newRegions.back().address, reinterpret_cast<uint64_t>(extraBuffer.get()));
  EXPECT_EQ(newRegions.back().bytes, sizeof(uint64_t));

  // Destroying RegisteredMemory must release its underlying IbMemory immediately (not pinned by registry).
  extraMemory = RegisteredMemory();
  EXPECT_TRUE(extraRegistration.expired());
  auto afterRelease = connImpl->getImmediateBackendInfo();
  EXPECT_EQ(afterRelease.regionCount, first.regionCount);
  EXPECT_NE(afterRelease.regions, refreshed.regions);
#endif

  std::weak_ptr<Context> outerContext = context;
  std::weak_ptr<RdmaProvider> provider = RdmaTestAccess::getImpl(*context).rdmaProviders_.at(Transport::RDMA0);
  context.reset();
  EXPECT_FALSE(outerContext.expired());
  connection = Connection();
  EXPECT_TRUE(outerContext.expired());
#if defined(MSCCLPP_GPUNETIO_SDK)
  EXPECT_TRUE(extraRegistration.expired());
#endif
  endpoint = Endpoint();
  EXPECT_FALSE(provider.expired());
  memory = RegisteredMemory();
  EXPECT_TRUE(provider.expired());
}
#endif

TEST(RdmaProviderTest, LocalResourcesRetainProvider) {
  using namespace mscclpp;
  if (getIBDeviceCount() == 0) {
    SKIP_TEST() << "Requires an IB device";
  }
  MSCCLPP_CUDATHROW(cudaSetDevice(0));
  for (bool memoryFirst : {false, true}) {
    std::array<uint64_t, 8> buffer{};
    auto context = Context::create();
    EndpointConfig::Ib ib;
    ib.maxCqSize = 8;
    ib.maxCqPollNum = 8;
    ib.maxSendWr = 16;
    ib.maxRecvWr = 8;
    ib.maxWrPerSend = 4;
    auto endpoint = context->createEndpoint({Transport::RDMA0, DeviceType::CPU, -1, ib});
    auto memory = context->registerMemory(buffer.data(), sizeof(buffer), Transport::RDMA0);
    EXPECT_EQ(RdmaTestAccess::getImpl(*context).rdmaProviders_.size(), size_t{1});
    std::weak_ptr<RdmaProvider> provider = RdmaTestAccess::getImpl(*context).rdmaProviders_.at(Transport::RDMA0);
    std::weak_ptr<Context> outerContext = context;
    auto endpointBytes = endpoint.serialize();
    auto memoryBytes = memory.serialize();

    context.reset();
    EXPECT_TRUE(outerContext.expired());
    ASSERT_FALSE(provider.expired());
    EXPECT_TRUE(endpoint.serialize() == endpointBytes);
    EXPECT_TRUE(memory.serialize() == memoryBytes);
    if (memoryFirst) {
      memory = RegisteredMemory();
    } else {
      endpoint = Endpoint();
    }
    ASSERT_FALSE(provider.expired());
    memory = RegisteredMemory();
    endpoint = Endpoint();
    EXPECT_TRUE(provider.expired());
  }
}
