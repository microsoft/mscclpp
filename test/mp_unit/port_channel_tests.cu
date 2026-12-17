// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <mscclpp/concurrency_device.hpp>
#include <thread>
#include <vector>

#include "connection.hpp"
#include "gdr.hpp"
#include "mp_unit_tests.hpp"
#include "packet_ping_pong.cuh"
#include "ping_pong.cuh"
#include "utils_internal.hpp"

// Skip the current test if the given IB mode will require GDRCopy on CUDA but it is unavailable.
// On CUDA, HostNoAtomic requires GDRCopy for BAR1 signal forwarding. When IbMode::Host or
// IbMode::Default is used and the IB device does not support RDMA atomics, the endpoint falls
// back to no-atomic mode, which also requires GDRCopy.
// On ROCm, no-atomic mode uses direct volatile writes and does not need GDRCopy.
#if defined(MSCCLPP_USE_CUDA)
inline void requireGdrForIbMode(IbMode mode, mscclpp::Transport ibTransport) {
  if (mscclpp::gdrEnabled()) return;  // GDRCopy available — nothing to skip.
  if (mode == IbMode::HostNoAtomic) {
    SKIP_TEST() << "HostNoAtomic requires GDRCopy on CUDA: " << mscclpp::gdrStatusMessage();
  }
  // For Host/Default modes: check whether the IB device lacks RDMA atomics,
  // which would cause an automatic fallback to no-atomic mode.
  if (mode == IbMode::Host || mode == IbMode::Default) {
    std::string devName = mscclpp::getIBDeviceName(ibTransport);
    mscclpp::IbCtx ibCtx(devName);
    if (!ibCtx.supportsRdmaAtomics()) {
      SKIP_TEST() << "IB device " << devName
                  << " lacks RDMA atomics; Host mode falls back to HostNoAtomic which requires GDRCopy: "
                  << mscclpp::gdrStatusMessage();
    }
  }
}
#define REQUIRE_GDR_FOR_IB_MODE(mode) requireGdrForIbMode((mode), ibTransport)

inline void requireGdrForHostNoAtomicCollective(int firstRank, int secondRank) {
  bool participates = gEnv->rank == firstRank || gEnv->rank == secondRank;
  int localReady = (!participates || mscclpp::gdrEnabled()) ? 1 : 0;
  int allReady = 0;
  MPI_Allreduce(&localReady, &allReady, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!allReady) {
    SKIP_TEST() << "HostNoAtomic rejection requires GDRCopy on every participating CUDA rank";
  }
}
#else
#define REQUIRE_GDR_FOR_IB_MODE(mode)  // No extra requirements on non-CUDA platforms.
inline void requireGdrForHostNoAtomicCollective(int, int) {}
#endif

inline void requireCudaIpcRankZeroPeers(int lastPeer) {
  uint64_t localHost = mscclpp::getHostHash();
  std::vector<uint64_t> hosts(gEnv->worldSize);
  MPI_Allgather(&localHost, sizeof(localHost), MPI_BYTE, hosts.data(), sizeof(localHost), MPI_BYTE, MPI_COMM_WORLD);

  bool needsFabric = false;
  for (int peer = 1; peer <= lastPeer; ++peer) needsFabric |= hosts[peer] != hosts[0];
  if (!needsFabric) return;

  int localFabric = 0;
  try {
    localFabric = mscclpp::isFabricMemHandleAvailable() ? 1 : 0;
  } catch (...) {
    // A failed capability query is unavailable; every rank makes the same decision below.
  }
  std::vector<int> fabricAvailable(gEnv->worldSize);
  MPI_Allgather(&localFabric, 1, MPI_INT, fabricAvailable.data(), 1, MPI_INT, MPI_COMM_WORLD);
  for (int peer = 1; peer <= lastPeer; ++peer) {
    if (hosts[peer] != hosts[0] && (!fabricAvailable[0] || !fabricAvailable[peer])) {
      SKIP_TEST() << "CudaIpc requires usable fabric memory handles on rank 0 and every cross-host peer";
    }
  }
}

#define REQUIRE_CUDA_IPC_AVAILABLE requireCudaIpcRankZeroPeers(/*lastPeer=*/1)

inline void requireIbRdmaAtomics(mscclpp::Transport ibTransport) {
  int localSupport = 0;
  try {
    std::string devName = mscclpp::getIBDeviceName(ibTransport);
    mscclpp::IbCtx ibCtx(devName);
    localSupport = ibCtx.supportsRdmaAtomics() ? 1 : 0;
  } catch (...) {
    // Treat an unavailable or unusable local IB device as lacking atomic support. The collective
    // below then makes every rank skip together.
  }
  int allSupport = 0;
  MPI_Allreduce(&localSupport, &allSupport, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!allSupport) {
    SKIP_TEST() << "Positive IB accumulate tests require RDMA atomic support on every rank";
  }
}

template <typename Func>
bool rejectsInvalidUsage(Func func, const char* message) {
  try {
    func();
  } catch (const mscclpp::Error& e) {
    return e.getErrorCode() == mscclpp::ErrorCode::InvalidUsage &&
           std::string(e.what()).find(message) != std::string::npos;
  } catch (...) {
  }
  return false;
}

void PortChannelOneToOneTest::SetUp() {
  // Use only two ranks
  setNumRanksToUse(2);
  CommunicatorTestBase::SetUp();
  proxyService = std::make_shared<mscclpp::ProxyService>();
}

void PortChannelOneToOneTest::TearDown() { CommunicatorTestBase::TearDown(); }

void PortChannelOneToOneTest::setupMeshConnections(std::vector<TestPortChannel>& portChannels, bool useIPC, bool useIb,
                                                   bool useEthernet, void* sendBuff, size_t sendBuffBytes,
                                                   void* recvBuff, size_t recvBuffBytes, IbMode ibMode,
                                                   ReceiveVisibility receiveVisibility) {
  const int rank = communicator->bootstrap()->getRank();
  const int worldSize = communicator->bootstrap()->getNranks();
  const bool isInPlace = (recvBuff == nullptr);
  mscclpp::TransportFlags transport;

  if (useIPC) transport |= mscclpp::Transport::CudaIpc;
  if (useIb) transport |= ibTransport;
  if (useEthernet) transport |= mscclpp::Transport::Ethernet;

  std::vector<std::shared_future<mscclpp::Connection>> connectionFutures(worldSize);
  std::vector<std::shared_future<mscclpp::RegisteredMemory>> remoteMemFutures(worldSize);

  mscclpp::RegisteredMemory sendBufRegMem = communicator->registerMemory(sendBuff, sendBuffBytes, transport);
  mscclpp::RegisteredMemory recvBufRegMem;
  if (!isInPlace) {
    recvBufRegMem = communicator->registerMemory(recvBuff, recvBuffBytes, transport);
  }

  for (int r = 0; r < worldSize; r++) {
    if (r == rank) {
      continue;
    }
    mscclpp::EndpointConfig cfg;
    if (useIPC) {
      // CudaIpc works intra-node always, and cross-node on MNNVL systems (GB200 NVL72 + IMEX)
      // via fabric handles. Tests that exercise CudaIpc across nodes on non-MNNVL hardware should
      // gate themselves with REQUIRE_CUDA_IPC_AVAILABLE; we always request CudaIpc here when asked.
      cfg.transport = mscclpp::Transport::CudaIpc;
    } else if (useIb) {
      cfg.transport = ibTransport;
      cfg.ib.gidIndex = std::stoi(gEnv->args["ib_gid_index"]);
      cfg.ib.mode = ibMode;
      cfg.ib.receiveVisibility = receiveVisibility;
    } else if (useEthernet) {
      cfg.transport = mscclpp::Transport::Ethernet;
    }
    connectionFutures[r] = communicator->connect(cfg, r);

    if (isInPlace) {
      communicator->sendMemory(sendBufRegMem, r);
    } else {
      communicator->sendMemory(recvBufRegMem, r);
    }
    remoteMemFutures[r] = communicator->recvMemory(r);
  }

  for (int r = 0; r < worldSize; r++) {
    if (r == rank) {
      continue;
    }
    auto sema = communicator->buildSemaphore(connectionFutures[r].get(), r).get();
    if (ibMode == IbMode::Device || ibMode == IbMode::DeviceNoAtomic) {
      portChannels.emplace_back(mscclpp::PortChannel(std::make_shared<mscclpp::PortDevice2DeviceSemaphore>(sema),
                                                     remoteMemFutures[r].get(), sendBufRegMem));
    } else {
      mscclpp::SemaphoreId cid = proxyService->addSemaphore(sema);
      portChannels.emplace_back(proxyService->portChannel(cid, proxyService->addMemory(remoteMemFutures[r].get()),
                                                          proxyService->addMemory(sendBufRegMem)));
    }
  }
  // Keep memory reference
  registeredMemories.push_back(recvBufRegMem);
}

union ConstPortChannelStorage {
  mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::Host> host;
  mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::Device> device;
  mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic> immediate;
  constexpr ConstPortChannelStorage() : host{} {}
};

template <mscclpp::PortChannelBackend Backend, Concurrency Mode = Backend == mscclpp::PortChannelBackend::Host
                                                                      ? Concurrency::Device
                                                                      : Concurrency::Exclusive>
struct TestPortChannelHandle {
  mscclpp::PortChannelDeviceHandle<Backend> chan;

  __device__ void put(uint64_t dstOffset, uint64_t srcOffset, uint64_t size) {
    chan.template put<Mode>(dstOffset, srcOffset, size);
  }
  __device__ void put(uint64_t offset, uint64_t size) { put(offset, offset, size); }
  __device__ void signal() { chan.template signal<Mode>(); }
  __device__ void flush() { chan.template flush<Mode>(); }
  __device__ void putWithSignal(uint64_t dstOffset, uint64_t srcOffset, uint64_t size) {
    chan.template putWithSignal<Mode>(dstOffset, srcOffset, size);
  }
  __device__ void putWithSignal(uint64_t offset, uint64_t size) { putWithSignal(offset, offset, size); }
  __device__ void putWithSignalAndFlush(uint64_t dstOffset, uint64_t srcOffset, uint64_t size) {
    chan.template putWithSignalAndFlush<Mode>(dstOffset, srcOffset, size);
  }
  __device__ void putWithSignalAndFlush(uint64_t offset, uint64_t size) { putWithSignalAndFlush(offset, offset, size); }
  __device__ void accumulate(uint64_t dstOffset, int64_t value) { chan.template accumulate<Mode>(dstOffset, value); }
  __device__ bool poll() { return chan.poll(); }
  __device__ void wait() { chan.wait(); }
  __device__ bool waitWithoutFlush() { return chan.waitWithoutFlush(); }
  __device__ void completeReceiveVisibility() { chan.completeReceiveVisibility(); }
};

template <mscclpp::PortChannelBackend Backend, Concurrency Mode = Backend == mscclpp::PortChannelBackend::Host
                                                                      ? Concurrency::Device
                                                                      : Concurrency::Exclusive>
__device__ TestPortChannelHandle<Backend, Mode> getPortChannel(const ConstPortChannelStorage& storage) {
  if constexpr (Backend == mscclpp::PortChannelBackend::Device) {
    return {storage.device};
  } else if constexpr (Backend == mscclpp::PortChannelBackend::DeviceNoAtomic) {
    return {storage.immediate};
  } else {
    return {storage.host};
  }
}

inline bool isImmediateMode(IbMode mode) { return mode == IbMode::DeviceNoAtomic; }

// Returns the kernel instantiation for the channel backend and queue pair concurrency scope.
template <typename Kernel>
Kernel selectKernel(IbMode ibMode, Concurrency concurrency, Kernel host, Kernel exclusive, Kernel block, Kernel device,
                    Kernel immediate = nullptr) {
  if (ibMode == IbMode::DeviceNoAtomic) {
    if (concurrency != Concurrency::Exclusive || !immediate) {
      throw std::runtime_error("DeviceNoAtomic requires an exclusive-owner kernel");
    }
    return immediate;
  }
  if (ibMode != IbMode::Device) return host;
  if (concurrency == Concurrency::Block) return block;
  if (concurrency == Concurrency::Device) return device;
  return exclusive;
}

static constexpr auto kDeviceBackend = mscclpp::PortChannelBackend::Device;

__constant__ ConstPortChannelStorage gChannelOneToOneTestConstPortChans;

inline void copyChannelToSymbol(const TestPortChannel& ch, [[maybe_unused]] IbMode ibMode,
                                const ConstPortChannelStorage& symbol = gChannelOneToOneTestConstPortChans) {
  if (ibMode == IbMode::Device) {
    auto handle = ch.deviceHandle<mscclpp::PortChannelBackend::Device>();
    MSCCLPP_CUDATHROW(cudaMemcpyToSymbol(symbol, &handle, sizeof(handle)));
  } else if (ibMode == IbMode::DeviceNoAtomic) {
    auto handle = ch.deviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>();
    MSCCLPP_CUDATHROW(cudaMemcpyToSymbol(symbol, &handle, sizeof(handle)));
  } else {
    auto handle = ch.deviceHandle<mscclpp::PortChannelBackend::Host>();
    MSCCLPP_CUDATHROW(cudaMemcpyToSymbol(symbol, &handle, sizeof(handle)));
  }
}

template <mscclpp::PortChannelBackend Backend = mscclpp::PortChannelBackend::Host,
          Concurrency Mode = Backend == mscclpp::PortChannelBackend::Host ? Concurrency::Device
                                                                          : Concurrency::Exclusive>
__global__ void kernelProxyPingPong(int* buff, int rank, int nElem, bool waitWithPoll, int nTries, int* ret) {
  auto portChan = getPortChannel<Backend, Mode>(gChannelOneToOneTestConstPortChans);
  mscclpp::test::proxyPingPong(portChan, buff, rank, nElem, waitWithPoll, nTries, ret);
}

__global__ __launch_bounds__(1024) void kernelImmediatePingPong(int* buff, int rank, int nElem, bool waitWithPoll,
                                                                int nTries, int* ret) {
  auto portChan = getPortChannel<mscclpp::PortChannelBackend::DeviceNoAtomic>(gChannelOneToOneTestConstPortChans);
  mscclpp::test::proxyPingPong(portChan, buff, rank, nElem, waitWithPoll, nTries, ret);
}

void PortChannelOneToOneTest::testPingPong(PingPongTestParams params, int nTries, bool smallOnly) {
  if (gEnv->rank >= numRanksToUse) return;
  const bool immediate = isImmediateMode(params.ibMode);

  const int nElem = 4 * 1024 * 1024;

  std::vector<TestPortChannel> portChannels;
  std::shared_ptr<int> buff = mscclpp::GpuBuffer<int>(nElem).memory();
  setupMeshConnections(portChannels, params.useIPC, params.useIB, params.useEthernet, buff.get(), nElem * sizeof(int),
                       nullptr, 0, params.ibMode, params.receiveVisibility);

  ASSERT_EQ(portChannels.size(), 1);
  copyChannelToSymbol(portChannels[0], params.ibMode);

  if (!immediate) proxyService->startProxy();

  std::shared_ptr<int> ret = mscclpp::detail::gpuCallocHostShared<int>();

  auto kernel = selectKernel(params.ibMode, params.concurrency, kernelProxyPingPong<>,
                             kernelProxyPingPong<kDeviceBackend, Concurrency::Exclusive>,
                             kernelProxyPingPong<kDeviceBackend, Concurrency::Block>,
                             kernelProxyPingPong<kDeviceBackend, Concurrency::Device>, kernelImmediatePingPong);
  const std::vector<int> sizes =
      smallOnly ? std::vector<int>{1} : std::vector<int>{1, 1024, 1024 * 1024, 4 * 1024 * 1024};
  for (int nElem : sizes) {
    *ret = 0;
    kernel<<<1, 1024>>>(buff.get(), gEnv->rank, nElem, params.waitWithPoll, nTries, ret.get());
    MSCCLPP_CUDATHROW(cudaGetLastError());
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    EXPECT_EQ(*ret, 0);
    // Rank 0's next launch writes to rank 1 without waiting; keep it from racing rank 1's final check.
    communicator->bootstrap()->barrier();
  }

  if (!immediate) proxyService->stopProxy();
}

void PortChannelOneToOneTest::testPingPongPerf(PingPongTestParams params) {
  if (gEnv->rank >= numRanksToUse) return;
  const bool immediate = isImmediateMode(params.ibMode);

  const int nElem = 4 * 1024 * 1024;

  std::vector<TestPortChannel> portChannels;
  std::shared_ptr<int> buff = mscclpp::GpuBuffer<int>(nElem).memory();
  setupMeshConnections(portChannels, params.useIPC, params.useIB, params.useEthernet, buff.get(), nElem * sizeof(int),
                       nullptr, 0, params.ibMode, params.receiveVisibility);

  ASSERT_EQ(portChannels.size(), 1);
  copyChannelToSymbol(portChannels[0], params.ibMode);

  if (!immediate) proxyService->startProxy();

  std::shared_ptr<int> ret = mscclpp::detail::gpuCallocHostShared<int>();

  const std::string testName = ::mscclpp::test::currentTestName();
  const int nTries = 1000;
  auto kernel = selectKernel(params.ibMode, params.concurrency, kernelProxyPingPong<>,
                             kernelProxyPingPong<kDeviceBackend, Concurrency::Exclusive>,
                             kernelProxyPingPong<kDeviceBackend, Concurrency::Block>,
                             kernelProxyPingPong<kDeviceBackend, Concurrency::Device>, kernelImmediatePingPong);

  // Warm-up
  kernel<<<1, 1024>>>(buff.get(), gEnv->rank, 1, params.waitWithPoll, nTries, ret.get());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  if (immediate) EXPECT_EQ(*ret, 0);

  communicator->bootstrap()->barrier();

  // Measure latency
  mscclpp::Timer timer;
  kernel<<<1, 1024>>>(buff.get(), gEnv->rank, 1, params.waitWithPoll, nTries, ret.get());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());

  communicator->bootstrap()->barrier();

  if (gEnv->rank == 0) {
    ::mscclpp::test::reportPerfResult("latency", (float)timer.elapsed() / (float)nTries, "us/iter");
  }
  if (immediate) EXPECT_EQ(*ret, 0);

  if (!immediate) proxyService->stopProxy();
}

#if defined(MSCCLPP_GPUNETIO_SDK)
__global__ __launch_bounds__(1024) void kernelImmediateByteOperations(uint8_t* buffer, int rank, int* ret) {
  if (threadIdx.x != 0) return;
  auto channel = getPortChannel<mscclpp::PortChannelBackend::DeviceNoAtomic>(gChannelOneToOneTestConstPortChans);
  for (int operation = 0; operation < 7; ++operation) {
    uint64_t source = 0, destination = 0, bytes = 0;
    if (operation == 0) {
      source = 3;
      destination = 7;
      bytes = 13;
    }
    if (operation == 1) {
      source = 43;
      destination = 63;
      bytes = 17;
    }
    if (operation == 2) {
      source = 23;
      destination = 17;
      bytes = 1;
    }
    if (operation == 6) {
      source = 27;
      destination = 31;
      bytes = 3;
    }
    if (rank == 0) {
      if (operation == 0) {
        channel.put(destination, source, bytes);
        channel.signal();
      } else if (operation == 4 || operation == 5) {
        if (operation == 5) channel.put(512, 512, 0);
        channel.signal();
      } else {
        channel.putWithSignalAndFlush(destination, source, bytes);
      }
      channel.flush();
      channel.wait();
    } else {
      if (operation == 6) {
        int spins = 0;
        while (!channel.poll()) {
          mscclpp::detail::immediateRequire(++spins != 100000000, "Immediate poll timeout");
        }
      } else {
        channel.wait();
      }
      for (uint64_t index = 0; index < bytes; ++index) {
        uint32_t value;
        asm volatile("ld.global.cg.u8 %0, [%1];" : "=r"(value) : "l"(buffer + destination + index) : "memory");
        if (value != static_cast<uint8_t>(source + index + 1)) *ret = operation + 1;
      }
      channel.signal();
      channel.flush();
    }
  }
}

TEST(PortChannelOneToOneTest, IbDeviceNoAtomicByteSignalsAndSequenceWrap) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;
  auto allocation = mscclpp::GpuBuffer<uint8_t>(1024).memory();
  std::shared_ptr<uint8_t> buffer(allocation, allocation.get() + 19);
  std::vector<uint8_t> initial(512);
  if (gEnv->rank == 0) {
    for (size_t index = 0; index < initial.size(); ++index) initial[index] = static_cast<uint8_t>(index + 1);
  }
  MSCCLPP_CUDATHROW(cudaMemcpy(buffer.get(), initial.data(), initial.size(), cudaMemcpyHostToDevice));
  std::vector<TestPortChannel> channels;
  setupMeshConnections(channels, false, true, false, buffer.get(), 512, nullptr, 0, IbMode::DeviceNoAtomic);
  ASSERT_EQ(channels.size(), 1);
  auto handle = channels[0].deviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>();
  auto& immediate = mscclpp::detail::immediateHandle(handle);
  const std::array<uint64_t, 2> seed{UINT32_MAX - 2ULL, UINT32_MAX - 2ULL};
  MSCCLPP_CUDATHROW(cudaMemcpy(immediate.counters, seed.data(), sizeof(seed), cudaMemcpyHostToDevice));
  copyChannelToSymbol(channels[0], IbMode::DeviceNoAtomic);
  auto ret = mscclpp::detail::gpuCallocHostShared<int>();
  communicator->bootstrap()->barrier();
  kernelImmediateByteOperations<<<1, 1024>>>(buffer.get(), gEnv->rank, ret.get());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  EXPECT_EQ(*ret, 0);
  std::array<uint64_t, 2> counters{};
  MSCCLPP_CUDATHROW(cudaMemcpy(counters.data(), immediate.counters, sizeof(counters), cudaMemcpyDeviceToHost));
  EXPECT_EQ(counters[0], seed[0] + 7);
  EXPECT_EQ(counters[1], seed[1] + 7);
  communicator->bootstrap()->barrier();
}

__global__ void kernelImmediateDoorbellFallback(
    mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic> channel, uint8_t* buffer, int rank,
    int* ret) {
  if (threadIdx.x != 0) return;
  constexpr auto exclusive = Concurrency::Exclusive;
  if (rank == 0) {
    channel.putWithSignal<exclusive>(64, 0, 32);
    channel.flush<exclusive>();
    channel.wait();
    channel.accumulate<exclusive>(128, 42);
    channel.signal<exclusive>();
    channel.flush<exclusive>();
    channel.wait();
    channel.flushAccumulates<exclusive>();
  } else {
    int spins = 0;
    while (!channel.poll()) {
      mscclpp::detail::immediateRequire(++spins != 100000000, "Immediate doorbell fallback poll timeout");
    }
    for (int i = 0; i < 32; ++i) {
      uint32_t value;
      asm volatile("ld.global.cg.u8 %0, [%1];" : "=r"(value) : "l"(buffer + 64 + i) : "memory");
      if (value != static_cast<uint8_t>(i + 1)) *ret = 1;
    }
    channel.signal<exclusive>();
    channel.flush<exclusive>();
    channel.wait();
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system> acc(*reinterpret_cast<uint64_t*>(buffer + 128));
    if (acc.load(cuda::memory_order_acquire) != 42ULL) *ret = 2;
    channel.signal<exclusive>();
    channel.flush<exclusive>();
  }
}

TEST(PortChannelOneToOneTest, IbDeviceNoAtomicDoorbellFallback) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;
  auto buffer = mscclpp::GpuBuffer<uint8_t>(256).memory();
  std::vector<uint8_t> initial(256, 0);
  if (gEnv->rank == 0) {
    for (size_t i = 0; i < 32; ++i) initial[i] = static_cast<uint8_t>(i + 1);
  }
  MSCCLPP_CUDATHROW(cudaMemcpy(buffer.get(), initial.data(), initial.size(), cudaMemcpyHostToDevice));
  std::vector<TestPortChannel> channels;
  setupMeshConnections(channels, false, true, false, buffer.get(), 256, nullptr, 0, IbMode::DeviceNoAtomic);
  ASSERT_EQ(channels.size(), 1);
  auto handle = channels[0].deviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>();
  // Force doorbell (non-BlueFlame) submission path.
  mscclpp::detail::immediateHandle(handle).blueFlameLimit = 0;
  auto ret = mscclpp::detail::gpuCallocHostShared<int>();
  communicator->bootstrap()->barrier();
  kernelImmediateDoorbellFallback<<<1, 1>>>(handle, buffer.get(), gEnv->rank, ret.get());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  EXPECT_EQ(*ret, 0);
  communicator->bootstrap()->barrier();
}

__global__ void kernelImmediateHostSourceFallback(
    mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic> channel, uint64_t* dst, int rank,
    int* ret) {
  constexpr auto exclusive = Concurrency::Exclusive;
  if (rank == 0) {
    // 8-byte put and 16-byte putWithSignal would normally take the GPU inline-read path,
    // which must fall back to RDMA DMA when src is non-inlineable host memory.
    channel.put<exclusive>(0, 0, sizeof(uint64_t));
    channel.putWithSignal<exclusive>(sizeof(uint64_t), sizeof(uint64_t), 2 * sizeof(uint64_t));
    channel.flush<exclusive>();
    channel.wait();
  } else {
    channel.wait();
    uint64_t v0 = 0, v1 = 0, v2 = 0;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v0) : "l"(dst + 0) : "memory");
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v1) : "l"(dst + 1) : "memory");
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v2) : "l"(dst + 2) : "memory");
    if (v0 != 0x1122334455667788ULL || v1 != 0x99aabbccddeeff00ULL || v2 != 0x0f1e2d3c4b5a6978ULL) {
      *ret = 1;
    }
    channel.signal<exclusive>();
    channel.flush<exclusive>();
  }
}

TEST(PortChannelOneToOneTest, IbDeviceNoAtomicHostSourceFallback) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;
  alignas(16) std::array<uint64_t, 4> hostSrc{0x1122334455667788ULL, 0x99aabbccddeeff00ULL, 0x0f1e2d3c4b5a6978ULL, 0};
  auto gpuDst = mscclpp::GpuBuffer<uint64_t>(4).memory();
  MSCCLPP_CUDATHROW(cudaMemset(gpuDst.get(), 0, 4 * sizeof(uint64_t)));
  std::vector<TestPortChannel> channels;
  setupMeshConnections(channels, false, true, false, hostSrc.data(), hostSrc.size() * sizeof(uint64_t), gpuDst.get(),
                       4 * sizeof(uint64_t), IbMode::DeviceNoAtomic);
  ASSERT_EQ(channels.size(), 1);
  auto handle = channels[0].deviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>();
  EXPECT_EQ(handle.srcMemory_.inlineable, 0U);
  EXPECT_EQ(handle.dstMemory_.inlineable, 0U);
  auto ret = mscclpp::detail::gpuCallocHostShared<int>();
  communicator->bootstrap()->barrier();
  kernelImmediateHostSourceFallback<<<1, 1>>>(handle, gpuDst.get(), gEnv->rank, ret.get());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  EXPECT_EQ(*ret, 0);
  communicator->bootstrap()->barrier();
}

TEST(PortChannelOneToOneTest, IbDeviceNoAtomicRejectsMixedPeer) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;
  mscclpp::EndpointConfig config;
  config.transport = ibTransport;
  config.ib.gidIndex = std::stoi(gEnv->args["ib_gid_index"]);
  config.ib.mode = gEnv->rank == 0 ? IbMode::DeviceNoAtomic : IbMode::HostNoAtomic;
  EXPECT_TRUE(rejectsInvalidUsage([&] { communicator->connect(config, 1 - gEnv->rank).get(); },
                                  "matching immediate-protocol peer"));
}

__global__ void kernelImmediateAccumulateLocalFlush() {
  auto channel = getPortChannel<mscclpp::PortChannelBackend::DeviceNoAtomic>(gChannelOneToOneTestConstPortChans).chan;
  channel.accumulate<Concurrency::Exclusive>(0, 0);
  channel.flush<Concurrency::Exclusive>();
}

__global__ void kernelImmediateAccumulateFinishZero(int rank) {
  auto channel = getPortChannel<mscclpp::PortChannelBackend::DeviceNoAtomic>(gChannelOneToOneTestConstPortChans).chan;
  if (rank == 0) {
    channel.flushAccumulates<Concurrency::Exclusive>();
  } else {
    auto* state = reinterpret_cast<mscclpp::detail::ImmediateMailbox*>(
        mscclpp::detail::immediateHandle(channel).localControl.addr);
    int spins = 0;
    while (state->received == 0) {
      channel.progress();
      mscclpp::detail::immediateRequire(++spins != 100000000, "Immediate accumulation test progress timeout");
    }
    channel.flush<Concurrency::Exclusive>();
  }
}

__global__ void kernelImmediateAccumulate(uint8_t* source, uint8_t* destination, int rank, int* ret) {
  constexpr auto exclusive = Concurrency::Exclusive;
  auto channel = getPortChannel<mscclpp::PortChannelBackend::DeviceNoAtomic>(gChannelOneToOneTestConstPortChans).chan;
  const int64_t deltas[]{0, 1, (int64_t{3} << 32) + 7, -1, -(int64_t{1} << 32), -32};
  uint64_t expected[2]{UINT64_MAX - 2, UINT64_MAX - 2};
  for (int sender = 0; sender < 2; ++sender) {
    if (rank == sender) {
      for (int index = 0; index < 132; ++index) channel.accumulate<exclusive>((index % 2) * 8, deltas[index % 6]);
      channel.signal<exclusive>();
      channel.flush<exclusive>();
      channel.wait();
      channel.flushAccumulates<exclusive>();
    } else {
      // Exercise explicit progress without consuming the ordinary notification.
      auto* state = reinterpret_cast<mscclpp::detail::ImmediateMailbox*>(
          mscclpp::detail::immediateHandle(channel).localControl.addr);
      const auto target = state->received + 132;
      int spins = 0;
      while (state->received != target) {
        channel.progress();
        mscclpp::detail::immediateRequire(++spins != 100000000, "Immediate accumulation test progress timeout");
      }
      channel.wait();
      for (int index = 0; index < 132; ++index) expected[index % 2] += static_cast<uint64_t>(deltas[index % 6]);
      for (int word = 0; word < 2; ++word) {
        cuda::atomic_ref<uint64_t, cuda::thread_scope_system> value(
            *reinterpret_cast<uint64_t*>(destination + word * 8));
        if (value.load(cuda::memory_order_acquire) != expected[word]) *ret = 1;
      }
      channel.signal<exclusive>();
      channel.flush<exclusive>();
    }
  }
  for (int iteration = 0; iteration < 24; ++iteration) {
    const int sender = iteration % 2;
    const auto delta = deltas[iteration % 6];
    if (rank == sender) {
      for (int byte = 0; byte < 64; ++byte) source[512 + byte] = static_cast<uint8_t>(iteration + byte + 1);
      __threadfence_system();
      channel.putWithAccumulate<exclusive>(128, 512, iteration == 0 ? 0 : 64, 0, delta);
      channel.signal<exclusive>();
      channel.flush<exclusive>();
      // Local completion permits source reuse immediately after flush, before waiting for the peer.
      for (int byte = 0; byte < 64; ++byte) source[512 + byte] = 0xee;
      channel.wait();
      channel.flushAccumulates<exclusive>();
    } else {
      channel.wait();
      expected[0] += static_cast<uint64_t>(delta);
      cuda::atomic_ref<uint64_t, cuda::thread_scope_system> value(*reinterpret_cast<uint64_t*>(destination));
      if (value.load(cuda::memory_order_acquire) != expected[0]) *ret = 2;
      if (iteration != 0) {
        for (int byte = 0; byte < 64; ++byte) {
          uint32_t observed;
          asm volatile("ld.global.cg.u8 %0, [%1];" : "=r"(observed) : "l"(destination + 128 + byte) : "memory");
          if (observed != static_cast<uint8_t>(iteration + byte + 1)) *ret = 3;
        }
      }
      channel.signal<exclusive>();
      channel.flush<exclusive>();
    }
  }
  // Backpressure must preserve ordinary notifications encountered before command ACKs.
  {
    auto* state = reinterpret_cast<mscclpp::detail::ImmediateMailbox*>(
        mscclpp::detail::immediateHandle(channel).localControl.addr);
    channel.signal<exclusive>();
    for (int i = 0; i < 70; ++i) channel.accumulate<exclusive>(0, 0);
    if (state->pendingSignals == 0) *ret = 8;
    channel.wait();
    channel.flushAccumulates<exclusive>();

    // Exercise poll() draining a buffered notification that also requires visibility flush.
    for (int byte = 0; byte < 64; ++byte) source[256 + byte] = static_cast<uint8_t>(0x40 + byte);
    __threadfence_system();
    channel.putWithSignal<exclusive>(256, 256, 64);
    channel.accumulate<exclusive>(0, 0);
    channel.flushAccumulates<exclusive>();
    if (state->pendingSignals == 0) *ret = 9;
    if (!channel.poll()) *ret = 10;
    for (int byte = 0; byte < 64; ++byte) {
      uint32_t observed;
      asm volatile("ld.global.cg.u8 %0, [%1];" : "=r"(observed) : "l"(destination + 256 + byte) : "memory");
      if (observed != static_cast<uint8_t>(0x40 + byte)) *ret = 11;
    }
  }
  const int words[]{0, 1, 0};
  for (int sender = 0; sender < 2; ++sender) {
    if (rank == sender) {
      uint64_t peak = 0;
      auto* state = reinterpret_cast<mscclpp::detail::ImmediateMailbox*>(
          mscclpp::detail::immediateHandle(channel).localControl.addr);
      for (int phase = 0; phase < 3; ++phase) {
        for (int index = 0; index < 4096; ++index) {
          channel.accumulate<exclusive>(words[phase] * 8, 1);
          const uint64_t outstanding = state->transmitted - state->acknowledged;
          if (outstanding > peak) peak = outstanding;
          if (outstanding > mscclpp::detail::GpuNetIoImmediateDeviceHandle::compactWindow) *ret = 4;
        }
      }
      if (peak != mscclpp::detail::GpuNetIoImmediateDeviceHandle::compactWindow) *ret = 5;
      channel.signal<exclusive>();
      channel.wait();
      channel.flushAccumulates<exclusive>();
    } else {
      auto& immediate = mscclpp::detail::immediateHandle(channel);
      auto* consistencyState = immediate.consistencyState;
      const auto dumps = consistencyState->rsvdIndex;
      channel.wait();
      if (immediate.implicitVisibility && consistencyState->rsvdIndex - dumps > 3) *ret = 6;
      expected[0] += 8192;
      expected[1] += 4096;
      for (int word = 0; word < 2; ++word) {
        cuda::atomic_ref<uint64_t, cuda::thread_scope_system> value(
            *reinterpret_cast<uint64_t*>(destination + word * 8));
        if (value.load(cuda::memory_order_acquire) != expected[word]) *ret = 7;
      }
      channel.signal<exclusive>();
      channel.flush<exclusive>();
    }
  }
  channel.flushAccumulates<exclusive>();
}

void PortChannelOneToOneTest::testImmediateAccumulate(ReceiveVisibility receiveVisibility) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;
  auto source = mscclpp::GpuBuffer<uint8_t>(1024).memory();
  auto destination = mscclpp::GpuBuffer<uint8_t>(1024).memory();
  const std::array<uint64_t, 2> initial{UINT64_MAX - 2, UINT64_MAX - 2};
  MSCCLPP_CUDATHROW(cudaMemcpy(destination.get(), initial.data(), sizeof(initial), cudaMemcpyHostToDevice));
  std::vector<TestPortChannel> channels;
  constexpr auto mode = IbMode::DeviceNoAtomic;
  setupMeshConnections(channels, false, true, false, source.get(), 1024, destination.get(), 1024, mode,
                       receiveVisibility);
  ASSERT_EQ(channels.size(), 1);
  auto handle = channels[0].deviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>();
  auto& immediate = mscclpp::detail::immediateHandle(handle);
  EXPECT_EQ(immediate.implicitVisibility, receiveVisibility == ReceiveVisibility::Implicit);
  copyChannelToSymbol(channels[0], mode);
  communicator->bootstrap()->barrier();
  if (gEnv->rank == 0) {
    // Rank 1 provides no GPU progress until this local-only flush returns.
    kernelImmediateAccumulateLocalFlush<<<1, 1>>>();
    MSCCLPP_CUDATHROW(cudaGetLastError());
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  }
  communicator->bootstrap()->barrier();
  kernelImmediateAccumulateFinishZero<<<1, 1>>>(gEnv->rank);
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  communicator->bootstrap()->barrier();
  const uint64_t seed = mscclpp::detail::GpuNetIoImmediateDeviceHandle::sequenceMask - 7ULL;
  auto* state = reinterpret_cast<mscclpp::detail::ImmediateMailbox*>(immediate.localControl.addr);
  for (auto* counter : {&state->transmitted, &state->received, &state->acknowledged, &state->acknowledgmentSent}) {
    MSCCLPP_CUDATHROW(cudaMemcpy(counter, &seed, sizeof(seed), cudaMemcpyHostToDevice));
  }
  auto ret = mscclpp::detail::gpuCallocHostShared<int>();
  communicator->bootstrap()->barrier();
  kernelImmediateAccumulate<<<1, 1>>>(source.get(), destination.get(), gEnv->rank, ret.get());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  EXPECT_EQ(*ret, 0);
  mscclpp::detail::ImmediateMailbox final{};
  MSCCLPP_CUDATHROW(cudaMemcpy(&final, state, sizeof(final), cudaMemcpyDeviceToHost));
  EXPECT_EQ(final.transmitted, seed + 215 + 12288);
  EXPECT_EQ(final.received, seed + 215 + 12288);
  EXPECT_EQ(final.acknowledged, final.transmitted);
  EXPECT_EQ(final.acknowledgmentSent, final.received);
  EXPECT_EQ(final.pendingSignals, 0);
  communicator->bootstrap()->barrier();
}

TEST(PortChannelOneToOneTest, AccumulateIbDeviceNoAtomicExplicitVisibility) {
  testImmediateAccumulate(ReceiveVisibility::Explicit);
}

TEST(PortChannelOneToOneTest, AccumulateIbDeviceNoAtomicImplicitVisibility) {
  testImmediateAccumulate(ReceiveVisibility::Implicit);
}

TEST(PortChannelOneToOneTest, IbDeviceNoAtomicMixedReceiveVisibility) {
  testImmediateAccumulate(gEnv->rank == 0 ? ReceiveVisibility::Explicit : ReceiveVisibility::Implicit);
}

__device__ void waitImmediatePerfCounter(
    mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>& channel, uint64_t* counter,
    uint64_t target) {
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system> value(*counter);
  int spins = 0;
  while (value.load(cuda::memory_order_acquire) < target) {
    channel.progress();
    mscclpp::detail::immediateRequire(++spins != 100000000, "Immediate accumulation performance wait timeout");
  }
}

template <bool PingPong>
__global__ void kernelImmediateAccumulatePerf(uint64_t* counter, int rank, int iterations, uint64_t initial) {
  auto channel = getPortChannel<mscclpp::PortChannelBackend::DeviceNoAtomic>(gChannelOneToOneTestConstPortChans).chan;
  if constexpr (PingPong) {
    for (int iteration = 0; iteration < iterations; ++iteration) {
      if (rank == 0) channel.accumulate<Concurrency::Exclusive>(0, 1);
      waitImmediatePerfCounter(channel, counter, initial + iteration + 1);
      if (rank == 1) channel.accumulate<Concurrency::Exclusive>(0, 1);
    }
  } else {
    if (rank == 0) {
      for (int iteration = 0; iteration < iterations; ++iteration) channel.accumulate<Concurrency::Exclusive>(0, 1);
    } else {
      waitImmediatePerfCounter(channel, counter, initial + iterations);
    }
  }
  channel.flushAccumulates<Concurrency::Exclusive>();
}

void PortChannelOneToOneTest::testImmediateAccumulatePerf(bool pingPong) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;
  constexpr auto mode = IbMode::DeviceNoAtomic;
  constexpr int warmup = 100;
  constexpr int measured = 2000;
  auto counter = mscclpp::GpuBuffer<uint64_t>(1).memory();
  MSCCLPP_CUDATHROW(cudaMemset(counter.get(), 0, sizeof(uint64_t)));
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  std::vector<TestPortChannel> channels;
  setupMeshConnections(channels, false, true, false, counter.get(), sizeof(uint64_t), nullptr, 0, mode,
                       ReceiveVisibility::Implicit);
  ASSERT_EQ(channels.size(), 1);
  auto handle = channels[0].deviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>();
  const auto& immediate = mscclpp::detail::immediateHandle(handle);
  EXPECT_TRUE(immediate.implicitVisibility);
  MSCCLPP_CUDATHROW(cudaMemcpyToSymbol(gChannelOneToOneTestConstPortChans, &handle, sizeof(handle)));
  const auto rank = communicator->bootstrap()->getRank();
  auto kernel = pingPong ? kernelImmediateAccumulatePerf<true> : kernelImmediateAccumulatePerf<false>;
  auto validate = [&](uint64_t total) {
    uint64_t observed = 0;
    MSCCLPP_CUDATHROW(cudaMemcpy(&observed, counter.get(), sizeof(observed), cudaMemcpyDeviceToHost));
    const uint64_t expected = (pingPong || rank == 1) ? total : 0;
    EXPECT_EQ(observed, expected);
    mscclpp::detail::ImmediateMailbox state{};
    MSCCLPP_CUDATHROW(cudaMemcpy(&state, reinterpret_cast<void*>(immediate.localControl.addr), sizeof(state),
                                 cudaMemcpyDeviceToHost));
    EXPECT_EQ(state.received, expected);
    EXPECT_EQ(state.transmitted, (pingPong || rank == 0) ? total : 0);
    EXPECT_EQ(state.acknowledged, state.transmitted);
    EXPECT_EQ(state.acknowledgmentSent, state.received);
    EXPECT_EQ(state.pendingSignals, 0);
  };
  communicator->bootstrap()->barrier();
  kernel<<<1, 1>>>(counter.get(), rank, warmup, 0);
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  validate(warmup);
  communicator->bootstrap()->barrier();
  mscclpp::Timer timer;
  kernel<<<1, 1>>>(counter.get(), rank, measured, warmup);
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  const double elapsedUs = timer.elapsed();
  validate(warmup + measured);
  communicator->bootstrap()->barrier();
  if (rank == 0) {
    ::mscclpp::test::reportPerfResult(pingPong ? "request/reply RTT" : "remotely applied addition",
                                      elapsedUs / measured, pingPong ? "us/RTT" : "us/add");
    if (!pingPong) ::mscclpp::test::reportPerfResult("remotely applied additions", measured / elapsedUs, "Madd/s");
  }
}

PERF_TEST(PortChannelOneToOneTest, AccumulatePingPongPerfIbDeviceNoAtomicImplicitVisibility) {
  testImmediateAccumulatePerf(true);
}

PERF_TEST(PortChannelOneToOneTest, AccumulateThroughputPerfIbDeviceNoAtomicImplicitVisibility) {
  testImmediateAccumulatePerf(false);
}

TEST(PortChannelOneToOneTest, IbDeviceNoAtomicRejectsDuplicateBindingAndInvalidProtocol) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;
  mscclpp::EndpointConfig config;
  config.transport = ibTransport;
  config.ib.gidIndex = std::stoi(gEnv->args["ib_gid_index"]);
  config.ib.mode = IbMode::DeviceNoAtomic;
  auto connection = communicator->connect(config, 1 - gEnv->rank).get();
  auto semaphore = communicator->buildSemaphore(connection, 1 - gEnv->rank).get();
  auto owner = std::make_shared<mscclpp::PortDevice2DeviceSemaphore>(semaphore);
  EXPECT_TRUE(rejectsInvalidUsage([&] { owner->deviceHandle(); }, "DeviceNoAtomic"));
  EXPECT_TRUE(rejectsInvalidUsage([&] { mscclpp::Host2DeviceSemaphore invalid(semaphore); }, "DeviceNoAtomic"));
  EXPECT_TRUE(rejectsInvalidUsage([&] { mscclpp::MemoryDevice2DeviceSemaphore invalid(semaphore); }, "DeviceNoAtomic"));
  mscclpp::BasePortChannel base(owner);
  (void)base.deviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>();
  EXPECT_TRUE(rejectsInvalidUsage([&] { base.deviceHandle<mscclpp::PortChannelBackend::Device>(); }, "DeviceNoAtomic"));
  mscclpp::PortChannel bound(owner, semaphore.remoteMemory(), semaphore.localMemory());
  (void)bound.deviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>();
  EXPECT_TRUE(
      rejectsInvalidUsage([&] { mscclpp::PortDevice2DeviceSemaphore duplicate(semaphore); }, "one semaphore binding"));
  EXPECT_TRUE(rejectsInvalidUsage([&] { connection.flush(); }, "GPU-initiated"));
  auto foreignContext = mscclpp::Context::create();
  auto foreignBuffer = mscclpp::GpuBuffer<uint64_t>(8).memory();
  auto foreignMemory = foreignContext->registerMemory(foreignBuffer.get(), 64, ibTransport);
  EXPECT_TRUE(rejectsInvalidUsage([&] { mscclpp::PortChannel foreign(owner, semaphore.remoteMemory(), foreignMemory); },
                                  "different protection domain"));
  auto endpoint = communicator->context()->createEndpoint(config);
  auto invalid = endpoint.serialize();
  invalid.back() ^= 1;
  EXPECT_TRUE(rejectsInvalidUsage([&] { mscclpp::Endpoint::deserialize(invalid); }, "protocol version/capabilities"));
  invalid.pop_back();
  EXPECT_TRUE(rejectsInvalidUsage([&] { mscclpp::Endpoint::deserialize(invalid); }, "protocol record length"));
}

TEST(PortChannelOneToOneTest, PingPongIbDeviceNoAtomicExplicitVisibility) {
  REQUIRE_GPUNETIO_SDK;
  testPingPong({false, true, false, false, IbMode::DeviceNoAtomic});
}
TEST(PortChannelOneToOneTest, PingPongIbDeviceNoAtomicImplicitVisibility) {
  REQUIRE_GPUNETIO_SDK;
  testPingPong(
      {false, true, false, false, IbMode::DeviceNoAtomic, Concurrency::Exclusive, ReceiveVisibility::Implicit});
}
TEST(PortChannelOneToOneTest, PingPongIbDeviceNoAtomicImplicitWithPoll) {
  REQUIRE_GPUNETIO_SDK;
  testPingPong({false, true, false, true, IbMode::DeviceNoAtomic, Concurrency::Exclusive, ReceiveVisibility::Implicit});
}
TEST(PortChannelOneToOneTest, PingPongIbDeviceNoAtomicImplicitStress) {
  REQUIRE_GPUNETIO_SDK;
  testPingPong({false, true, false, false, IbMode::DeviceNoAtomic, Concurrency::Exclusive, ReceiveVisibility::Implicit},
               20000, /*smallOnly=*/true);
}
PERF_TEST(PortChannelOneToOneTest, PingPongPerfIbDeviceNoAtomicExplicitVisibility) {
  REQUIRE_GPUNETIO_SDK;
  testPingPongPerf({false, true, false, false, IbMode::DeviceNoAtomic});
}
PERF_TEST(PortChannelOneToOneTest, PingPongPerfIbDeviceNoAtomicImplicitVisibility) {
  REQUIRE_GPUNETIO_SDK;
  testPingPongPerf(
      {false, true, false, false, IbMode::DeviceNoAtomic, Concurrency::Exclusive, ReceiveVisibility::Implicit});
}
#endif

TEST(PortChannelOneToOneTest, PingPong) {
  REQUIRE_CUDA_IPC_AVAILABLE;
  testPingPong(PingPongTestParams{
      .useIPC = true, .useIB = false, .useEthernet = false, .waitWithPoll = false, .ibMode = IbMode::Default});
}

TEST(PortChannelOneToOneTest, PingPongIbHostMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testPingPong(PingPongTestParams{
      .useIPC = false, .useIB = true, .useEthernet = false, .waitWithPoll = false, .ibMode = IbMode::Host});
}

TEST(PortChannelOneToOneTest, PingPongEthernet) {
  testPingPong(PingPongTestParams{
      .useIPC = false, .useIB = false, .useEthernet = true, .waitWithPoll = false, .ibMode = IbMode::Default});
  if (gEnv->rank >= numRanksToUse) return;

  communicator->bootstrap()->barrier();
  const int peer = 1 - gEnv->rank;
  auto context = communicator->context();
  mscclpp::EndpointConfig endpointConfig;
  endpointConfig.transport = mscclpp::Transport::Ethernet;
  auto localEndpoint = context->createEndpoint(endpointConfig);
  constexpr int endpointTag = 96;
  communicator->bootstrap()->send(localEndpoint.serialize(), peer, endpointTag);
  std::vector<char> remoteEndpointBytes;
  communicator->bootstrap()->recv(remoteEndpointBytes, peer, endpointTag);
  auto remoteEndpoint = mscclpp::Endpoint::deserialize(remoteEndpointBytes);

  constexpr size_t firstPayloadSize = 128;
  constexpr size_t secondPayloadSize = 16;
  constexpr size_t totalSize = firstPayloadSize + secondPayloadSize;
  auto sourceBuffer = mscclpp::detail::gpuCallocShared<uint8_t>(totalSize);
  auto destinationBuffer = mscclpp::detail::gpuCallocShared<uint8_t>(totalSize);
  std::vector<uint8_t> sourceData(totalSize);
  for (size_t i = 0; i < firstPayloadSize; ++i) {
    sourceData[i] = static_cast<uint8_t>(gEnv->rank * 19 + i + 1);
  }
  std::fill(sourceData.begin() + firstPayloadSize, sourceData.end(), uint8_t{0xA5});
  mscclpp::gpuMemcpy<uint8_t>(sourceBuffer.get(), sourceData.data(), totalSize, cudaMemcpyHostToDevice);

  auto localSource = context->registerMemory(sourceBuffer.get(), totalSize, mscclpp::Transport::Ethernet);
  mscclpp::RegisteredMemory localDestination;
  mscclpp::RegisteredMemory remoteDestination;
  registerMemoryPair(destinationBuffer.get(), totalSize, mscclpp::Transport::Ethernet, /*tag=*/97, peer,
                     localDestination, remoteDestination);

  // Reuse the existing small-buffer constructor seam so the first 48-byte payload chunk is crossed without
  // allocating the production 256 MiB staging buffers for this correctness check.
  mscclpp::EthernetConnection connection(context, localEndpoint, remoteEndpoint, /*sendBufferSize=*/64,
                                         /*recvBufferSize=*/64);
  connection.write(remoteDestination, 0, localSource, 0, firstPayloadSize);
  connection.write(remoteDestination, firstPayloadSize, localSource, firstPayloadSize, secondPayloadSize);
  connection.flush(/*timeoutUsec=*/-1);

  const int sender = peer;
  std::vector<uint8_t> expected(totalSize);
  for (size_t i = 0; i < firstPayloadSize; ++i) {
    expected[i] = static_cast<uint8_t>(sender * 19 + i + 1);
  }
  std::fill(expected.begin() + firstPayloadSize, expected.end(), uint8_t{0xA5});

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  uint8_t finalByte = 0;
  do {
    mscclpp::gpuMemcpy<uint8_t>(&finalByte, destinationBuffer.get() + totalSize - 1, 1, cudaMemcpyDeviceToHost);
    if (finalByte == expected.back()) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  } while (std::chrono::steady_clock::now() < deadline);

  std::vector<uint8_t> observed(totalSize);
  mscclpp::gpuMemcpy<uint8_t>(observed.data(), destinationBuffer.get(), totalSize, cudaMemcpyDeviceToHost);
  EXPECT_TRUE(observed == expected);
  communicator->bootstrap()->barrier();
}

TEST(PortChannelOneToOneTest, PingPongWithPoll) {
  REQUIRE_CUDA_IPC_AVAILABLE;
  testPingPong(PingPongTestParams{
      .useIPC = true, .useIB = false, .useEthernet = false, .waitWithPoll = true, .ibMode = IbMode::Default});
}

TEST(PortChannelOneToOneTest, PingPongIbHostModeWithPoll) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testPingPong(PingPongTestParams{
      .useIPC = false, .useIB = true, .useEthernet = false, .waitWithPoll = true, .ibMode = IbMode::Host});
}

PERF_TEST(PortChannelOneToOneTest, PingPongPerf) {
  REQUIRE_CUDA_IPC_AVAILABLE;
  testPingPongPerf(PingPongTestParams{
      .useIPC = true, .useIB = false, .useEthernet = false, .waitWithPoll = false, .ibMode = IbMode::Default});
}

PERF_TEST(PortChannelOneToOneTest, PingPongPerfIbHostMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testPingPongPerf(PingPongTestParams{
      .useIPC = false, .useIB = true, .useEthernet = false, .waitWithPoll = false, .ibMode = IbMode::Host});
}

PERF_TEST(PortChannelOneToOneTest, PingPongPerfIbHostNoAtomicMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::HostNoAtomic);
  testPingPongPerf(PingPongTestParams{
      .useIPC = false, .useIB = true, .useEthernet = false, .waitWithPoll = false, .ibMode = IbMode::HostNoAtomic});
}

PERF_TEST(PortChannelOneToOneTest, PingPongPerfEthernet) {
  testPingPongPerf(PingPongTestParams{
      .useIPC = false, .useIB = false, .useEthernet = true, .waitWithPoll = false, .ibMode = IbMode::Default});
}

__device__ mscclpp::DeviceSyncer gChannelOneToOneTestPortChansSyncer;

template <bool CheckCorrectness, mscclpp::PortChannelBackend Backend = mscclpp::PortChannelBackend::Host,
          Concurrency Mode = Backend == mscclpp::PortChannelBackend::Host ? Concurrency::Device
                                                                          : Concurrency::Exclusive>
__global__ __launch_bounds__(1024) void kernelProxyLLPingPong(int* buff, mscclpp::LLPacket* putPktBuf,
                                                              mscclpp::LLPacket* getPktBuf, int rank, int nElem,
                                                              int nTries, int* ret) {
  if (rank > 1) return;
  auto portChan = getPortChannel<Backend, Mode>(gChannelOneToOneTestConstPortChans);
  mscclpp::test::packetPingPong<CheckCorrectness, Backend == mscclpp::PortChannelBackend::DeviceNoAtomic>(
      portChan, gChannelOneToOneTestPortChansSyncer, buff, putPktBuf, getPktBuf, rank, nElem, nTries, ret);
  if constexpr (Backend == mscclpp::PortChannelBackend::DeviceNoAtomic) {
    if (threadIdx.x == 0) portChan.flush();
  }
}

void PortChannelOneToOneTest::testPacketPingPong(bool useIb, IbMode ibMode, Concurrency concurrency,
                                                 ReceiveVisibility receiveVisibility) {
  if (gEnv->rank >= numRanksToUse) return;

  const int nElem = 4 * 1024 * 1024;

  std::vector<TestPortChannel> portChannels;
  std::shared_ptr<int> buff = mscclpp::GpuBuffer<int>(nElem).memory();

  const size_t nPacket = (nElem * sizeof(int) + sizeof(uint64_t) - 1) / sizeof(uint64_t);
  auto putPacketBuffer = mscclpp::GpuBuffer<mscclpp::LLPacket>(nPacket).memory();
  auto getPacketBuffer = mscclpp::GpuBuffer<mscclpp::LLPacket>(nPacket).memory();

  setupMeshConnections(portChannels, !useIb, useIb, false, putPacketBuffer.get(), nPacket * sizeof(mscclpp::LLPacket),
                       getPacketBuffer.get(), nPacket * sizeof(mscclpp::LLPacket), ibMode, receiveVisibility);

  ASSERT_EQ(portChannels.size(), 1);
  copyChannelToSymbol(portChannels[0], ibMode);

  mscclpp::DeviceSyncer syncer = {};
  MSCCLPP_CUDATHROW(cudaMemcpyToSymbol(gChannelOneToOneTestPortChansSyncer, &syncer, sizeof(mscclpp::DeviceSyncer)));

  if (!isImmediateMode(ibMode)) proxyService->startProxy();

  std::shared_ptr<int> ret = mscclpp::detail::gpuCallocHostShared<int>();

  const int nTries = 1000;
  auto kernel = selectKernel(ibMode, concurrency, kernelProxyLLPingPong<true>,
                             kernelProxyLLPingPong<true, kDeviceBackend, Concurrency::Exclusive>,
                             kernelProxyLLPingPong<true, kDeviceBackend, Concurrency::Block>,
                             kernelProxyLLPingPong<true, kDeviceBackend, Concurrency::Device>,
                             kernelProxyLLPingPong<true, mscclpp::PortChannelBackend::DeviceNoAtomic>);
  // The least nelem is 2 for packet ping pong
  for (int nElem : {2, 1024, 1024 * 1024, 4 * 1024 * 1024}) {
    *ret = 0;
    kernel<<<1, 1024>>>(buff.get(), putPacketBuffer.get(), getPacketBuffer.get(), gEnv->rank, nElem, nTries, ret.get());
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    EXPECT_EQ(*ret, 0);
    if (isImmediateMode(ibMode)) communicator->bootstrap()->barrier();
  }

  communicator->bootstrap()->barrier();

  if (!isImmediateMode(ibMode)) proxyService->stopProxy();
}

void PortChannelOneToOneTest::testPacketPingPongPerf(bool useIb, IbMode ibMode, Concurrency concurrency,
                                                     ReceiveVisibility receiveVisibility) {
  if (gEnv->rank >= numRanksToUse) return;

  const int nElem = 4 * 1024 * 1024;

  std::vector<TestPortChannel> portChannels;
  std::shared_ptr<int> buff = mscclpp::GpuBuffer<int>(nElem).memory();

  const size_t nPacket = (nElem * sizeof(int) + sizeof(uint64_t) - 1) / sizeof(uint64_t);
  auto putPacketBuffer = mscclpp::GpuBuffer<mscclpp::LLPacket>(nPacket).memory();
  auto getPacketBuffer = mscclpp::GpuBuffer<mscclpp::LLPacket>(nPacket).memory();

  setupMeshConnections(portChannels, !useIb, useIb, false, putPacketBuffer.get(), nPacket * sizeof(mscclpp::LLPacket),
                       getPacketBuffer.get(), nPacket * sizeof(mscclpp::LLPacket), ibMode, receiveVisibility);

  ASSERT_EQ(portChannels.size(), 1);
  copyChannelToSymbol(portChannels[0], ibMode);

  mscclpp::DeviceSyncer syncer = {};
  MSCCLPP_CUDATHROW(cudaMemcpyToSymbol(gChannelOneToOneTestPortChansSyncer, &syncer, sizeof(mscclpp::DeviceSyncer)));

  if (!isImmediateMode(ibMode)) proxyService->startProxy();

  const std::string testName = ::mscclpp::test::currentTestName();
  const int nTries = 1000000;
  auto kernel = selectKernel(ibMode, concurrency, kernelProxyLLPingPong<false>,
                             kernelProxyLLPingPong<false, kDeviceBackend, Concurrency::Exclusive>,
                             kernelProxyLLPingPong<false, kDeviceBackend, Concurrency::Block>,
                             kernelProxyLLPingPong<false, kDeviceBackend, Concurrency::Device>,
                             kernelProxyLLPingPong<false, mscclpp::PortChannelBackend::DeviceNoAtomic>);

  // Warm-up
  kernel<<<1, 1024>>>(buff.get(), putPacketBuffer.get(), getPacketBuffer.get(), gEnv->rank, 2, nTries, nullptr);
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());

  communicator->bootstrap()->barrier();

  // Measure latency
  mscclpp::Timer timer;
  kernel<<<1, 1024>>>(buff.get(), putPacketBuffer.get(), getPacketBuffer.get(), gEnv->rank, 2, nTries, nullptr);
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());

  communicator->bootstrap()->barrier();

  if (gEnv->rank == 0) {
    ::mscclpp::test::reportPerfResult("latency", (float)timer.elapsed() / (float)nTries, "us/iter");
  }

  if (!isImmediateMode(ibMode)) proxyService->stopProxy();
}

TEST(PortChannelOneToOneTest, PacketPingPong) {
  REQUIRE_CUDA_IPC_AVAILABLE;
  testPacketPingPong(false, IbMode::Default);
}

TEST(PortChannelOneToOneTest, PacketPingPongIbHostMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testPacketPingPong(true, IbMode::Host);
}

PERF_TEST(PortChannelOneToOneTest, PacketPingPongPerf) {
  REQUIRE_CUDA_IPC_AVAILABLE;
  testPacketPingPongPerf(false, IbMode::Default);
}

PERF_TEST(PortChannelOneToOneTest, PacketPingPongPerfIbHostMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testPacketPingPongPerf(true, IbMode::Host);
}

PERF_TEST(PortChannelOneToOneTest, PacketPingPongPerfIbHostNoAtomicMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::HostNoAtomic);
  testPacketPingPongPerf(true, IbMode::HostNoAtomic);
}

TEST(PortChannelOneToOneTest, PingPongIbHostNoAtomicMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::HostNoAtomic);
  testPingPong(PingPongTestParams{
      .useIPC = false, .useIB = true, .useEthernet = false, .waitWithPoll = false, .ibMode = IbMode::HostNoAtomic});
}

TEST(PortChannelOneToOneTest, PacketPingPongIbHostNoAtomicMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::HostNoAtomic);
  testPacketPingPong(true, IbMode::HostNoAtomic);
}

// Bandwidth test: bidirectional bulk transfer matching the tutorial pattern.
// Both ranks do signal+wait+putWithSignal+wait per iteration.
template <mscclpp::PortChannelBackend Backend = mscclpp::PortChannelBackend::Host>
__global__ __launch_bounds__(1024) void kernelBandwidthBidir(int* buff, int nElem, int nIters, int rank) {
  auto portChan = getPortChannel<Backend>(gChannelOneToOneTestConstPortChans);
  if (threadIdx.x != 0) return;
  const uint64_t srcOffset = rank * nElem * sizeof(int);
  const uint64_t dstOffset = srcOffset;
  for (int i = 0; i < nIters; i++) {
    portChan.signal();
    portChan.wait();
    portChan.putWithSignal(dstOffset, srcOffset, nElem * sizeof(int));
    portChan.wait();
  }
  if constexpr (Backend == mscclpp::PortChannelBackend::DeviceNoAtomic) portChan.flush();
}

void PortChannelOneToOneTest::testBandwidth(PingPongTestParams params) {
  if (gEnv->rank >= numRanksToUse) return;

  const int maxElem = 32 * 1024 * 1024;  // 128 MB per direction
  const int bufElem = maxElem * 2;       // 2x for bidirectional

  std::vector<TestPortChannel> portChannels;
  std::shared_ptr<int> buff = mscclpp::GpuBuffer<int>(bufElem).memory();
  setupMeshConnections(portChannels, params.useIPC, params.useIB, params.useEthernet, buff.get(), bufElem * sizeof(int),
                       nullptr, 0, params.ibMode, params.receiveVisibility);

  ASSERT_EQ(portChannels.size(), 1);
  copyChannelToSymbol(portChannels[0], params.ibMode);

  if (!isImmediateMode(params.ibMode)) proxyService->startProxy();

  const std::string testName = ::mscclpp::test::currentTestName();
  const int nIters = 1000;
  auto kernel =
      selectKernel(params.ibMode, params.concurrency, kernelBandwidthBidir<>, kernelBandwidthBidir<kDeviceBackend>,
                   kernelBandwidthBidir<kDeviceBackend>, kernelBandwidthBidir<kDeviceBackend>,
                   kernelBandwidthBidir<mscclpp::PortChannelBackend::DeviceNoAtomic>);

  for (int nElem : {256, 16 * 1024, 256 * 1024, 1024 * 1024, 4 * 1024 * 1024, 16 * 1024 * 1024, 32 * 1024 * 1024}) {
    // Warm-up
    kernel<<<1, 1024>>>(buff.get(), nElem, 10, gEnv->rank);
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    communicator->bootstrap()->barrier();

    // Measure
    mscclpp::Timer timer;
    kernel<<<1, 1024>>>(buff.get(), nElem, nIters, gEnv->rank);
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    double elapsedUs = timer.elapsed();
    communicator->bootstrap()->barrier();

    if (gEnv->rank == 0) {
      double copyBytes = (double)nElem * sizeof(int);
      double elapsedMsPerIter = elapsedUs / 1e3 / nIters;
      double gbps = copyBytes / elapsedMsPerIter * 1e-6;
      double sizeKB = copyBytes / 1024.0;
      std::string label =
          (sizeKB >= 1024.0) ? (std::to_string((int)(sizeKB / 1024.0)) + " MB") : (std::to_string((int)sizeKB) + " KB");
      ::mscclpp::test::reportPerfResult(label, gbps, "GB/s");
    }
  }

  if (!isImmediateMode(params.ibMode)) proxyService->stopProxy();
}

PERF_TEST(PortChannelOneToOneTest, Bandwidth) {
  REQUIRE_CUDA_IPC_AVAILABLE;
  testBandwidth(PingPongTestParams{
      .useIPC = true, .useIB = false, .useEthernet = false, .waitWithPoll = false, .ibMode = IbMode::Default});
}

PERF_TEST(PortChannelOneToOneTest, BandwidthIbHostMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testBandwidth(PingPongTestParams{
      .useIPC = false, .useIB = true, .useEthernet = false, .waitWithPoll = false, .ibMode = IbMode::Host});
}

PERF_TEST(PortChannelOneToOneTest, BandwidthIbHostNoAtomicMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::HostNoAtomic);
  testBandwidth(PingPongTestParams{
      .useIPC = false, .useIB = true, .useEthernet = false, .waitWithPoll = false, .ibMode = IbMode::HostNoAtomic});
}

// The high-word coefficients do not cancel: correct net = 2*2^32+4 per writer thread. Reconstructing
// either or both operands from only their low 32 bits produces a different net.
static constexpr int64_t kAccumulatePositive = 3 * (int64_t{1} << 32) + 7;
static constexpr int64_t kAccumulateNegative = -((int64_t{1} << 32) + 3);
static constexpr int64_t kAccumulateNet = kAccumulatePositive + kAccumulateNegative;
static_assert(kAccumulateNet > 0 && kAccumulateNet <= std::numeric_limits<int64_t>::max() / (32 * 20));

// Every thread of the grid is a writer. Only an Exclusive device-mode channel, with a single writer, uses the slot.
template <mscclpp::PortChannelBackend Backend = mscclpp::PortChannelBackend::Host,
          Concurrency Mode = Backend == mscclpp::PortChannelBackend::Host ? Concurrency::Device
                                                                          : Concurrency::Exclusive>
__global__ void kernelPortChannelAccumulate(int64_t* localBuff, int nTries, mscclpp::DeviceSyncer* syncer, int* ret) {
  auto portChan = getPortChannel<Backend, Mode>(gChannelOneToOneTestConstPortChans);
  const int numBlocks = gridDim.x;
  const int numWriters = gridDim.x * blockDim.x;

  for (int iter = 0; iter < nTries; ++iter) {
    portChan.accumulate(0, 0);
    portChan.accumulate(0, kAccumulatePositive);
    portChan.accumulate(0, kAccumulateNegative);
    syncer->sync(numBlocks);

    if (blockIdx.x == 0 && threadIdx.x == 0) {
      // The signal/flush after every writer's additions validates ordering before the peer wait.
      portChan.signal();
      portChan.flush();
      portChan.wait();

      const int64_t perIter = static_cast<int64_t>(numWriters) * kAccumulateNet;
      const int64_t expected = static_cast<int64_t>(iter + 1) * perIter;
      const int64_t observed = *(volatile int64_t*)localBuff;
      const bool finalIter = iter + 1 == nTries;
      if (observed < expected || (finalIter && observed != expected)) {
        printf("iter %d (final %d): buff = %lld, expected %lld\n", iter, (int)finalIter, (long long)observed,
               (long long)expected);
        *ret = 1;
      }
    }
    syncer->sync(numBlocks);
  }
}

template <mscclpp::PortChannelBackend Backend = mscclpp::PortChannelBackend::Host,
          Concurrency Mode = Backend == mscclpp::PortChannelBackend::Host ? Concurrency::Device
                                                                          : Concurrency::Exclusive>
__global__ void kernelPortChannelAccumulateWrap(uint64_t* localBuff, int* ret) {
  auto portChan = getPortChannel<Backend, Mode>(gChannelOneToOneTestConstPortChans);
  portChan.accumulate(0, 1);
  portChan.signal();
  portChan.flush();
  portChan.wait();
  if (*(volatile uint64_t*)localBuff != 0) *ret = 1;
}

void PortChannelOneToOneTest::testAccumulate(bool useIPC, bool useIb, bool useEthernet, IbMode ibMode,
                                             Concurrency concurrency) {
  if (gEnv->rank >= numRanksToUse) return;

  const int nElem = 1;
  std::vector<TestPortChannel> portChannels;
  auto buff = mscclpp::GpuBuffer<int64_t>(nElem);
  MSCCLPP_CUDATHROW(cudaMemset(buff.memory().get(), 0, nElem * sizeof(int64_t)));

  setupMeshConnections(portChannels, useIPC, useIb, useEthernet, buff.memory().get(), nElem * sizeof(int64_t), nullptr,
                       0, ibMode);
  ASSERT_EQ(portChannels.size(), 1);
  copyChannelToSymbol(portChannels[0], ibMode);
  auto syncer = mscclpp::detail::gpuCallocShared<mscclpp::DeviceSyncer>();
  auto ret = mscclpp::detail::gpuCallocHostShared<int>();
  *ret = 0;

  proxyService->startProxy();
  auto accumKernel = selectKernel(ibMode, concurrency, kernelPortChannelAccumulate<>,
                                  kernelPortChannelAccumulate<kDeviceBackend, Concurrency::Exclusive>,
                                  kernelPortChannelAccumulate<kDeviceBackend, Concurrency::Block>,
                                  kernelPortChannelAccumulate<kDeviceBackend, Concurrency::Device>);
  // 32 writers share the channel: separate blocks for proxy channels, threads of one block in Cta mode, and both in
  // Gpu mode. An Exclusive device-mode queue pair has a single writer.
  dim3 accumGrid(32), accumBlock(1);
  if (ibMode == IbMode::Device) {
    if (concurrency == Concurrency::Block) {
      accumGrid = 1;
      accumBlock = 32;
    } else if (concurrency == Concurrency::Device) {
      accumGrid = 8;
      accumBlock = 4;
    } else {
      accumGrid = 1;
    }
  }
  accumKernel<<<accumGrid, accumBlock>>>(buff.memory().get(), 20, syncer.get(), ret.get());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  EXPECT_EQ(*ret, 0);

  // Every transport defines accumulation modulo 2^64.
  MSCCLPP_CUDATHROW(cudaMemset(buff.memory().get(), 0xff, sizeof(uint64_t)));
  // cudaMemset may still be pending; complete it before the peer's accumulate can arrive.
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  *ret = 0;
  communicator->bootstrap()->barrier();
  auto wrapKernel = selectKernel(ibMode, concurrency, kernelPortChannelAccumulateWrap<>,
                                 kernelPortChannelAccumulateWrap<kDeviceBackend, Concurrency::Exclusive>,
                                 kernelPortChannelAccumulateWrap<kDeviceBackend, Concurrency::Block>,
                                 kernelPortChannelAccumulateWrap<kDeviceBackend, Concurrency::Device>);
  wrapKernel<<<1, 1>>>(reinterpret_cast<uint64_t*>(buff.memory().get()), ret.get());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  proxyService->stopProxy();
  EXPECT_EQ(*ret, 0);
}

void PortChannelOneToOneTest::testAccumulateRejected(mscclpp::Transport transport, IbMode ibMode, int tag,
                                                     const char* backendMessage, bool checkHugeOffset) {
  const bool participates = gEnv->rank < numRanksToUse;
  bool rejectsBackend = false;
  bool rejectsHuge = !checkHugeOffset;
  if (participates) {
    const int peer = 1 - gEnv->rank;
    auto buff = mscclpp::GpuBuffer<int64_t>(1).memory();
    mscclpp::EndpointConfig cfg;
    cfg.transport = transport;
    if (transport != mscclpp::Transport::CudaIpc) {
      cfg.ib.gidIndex = std::stoi(gEnv->args["ib_gid_index"]);
      cfg.ib.mode = ibMode;
    }
    auto connFuture = communicator->connect(cfg, peer);
    auto localMem = communicator->registerMemory(buff.get(), sizeof(int64_t), transport);
    communicator->sendMemory(localMem, peer, tag);
    auto remoteFuture = communicator->recvMemory(peer, tag);
    auto conn = connFuture.get();
    auto remoteMem = remoteFuture.get();

    rejectsBackend = rejectsInvalidUsage([&] { conn.accumulate(remoteMem, 0, 1); }, backendMessage);
    if (checkHugeOffset) {
      rejectsHuge = rejectsInvalidUsage([&] { conn.accumulate(remoteMem, std::numeric_limits<uint64_t>::max(), 1); },
                                        "out of bounds");
    }
  }

  // Only ranks 0 and 1 own the fixture bootstrap; synchronize the full test world after teardown.
  MPI_Barrier(MPI_COMM_WORLD);
  if (participates) {
    EXPECT_TRUE(rejectsBackend);
    EXPECT_TRUE(rejectsHuge);
  }
}

#if defined(__HIP_PLATFORM_AMD__)
TEST(PortChannelOneToOneTest, AccumulateCudaIpc) {
  REQUIRE_CUDA_IPC_AVAILABLE;
  testAccumulate(true, false, false);
}
#else
TEST(PortChannelOneToOneTest, AccumulateCudaIpcRejected) {
  REQUIRE_CUDA_IPC_AVAILABLE;
  testAccumulateRejected(mscclpp::Transport::CudaIpc, IbMode::Default, /*tag=*/78, "not supported over CudaIpc on CUDA",
                         /*checkHugeOffset=*/false);
}
#endif

TEST(PortChannelOneToOneTest, AccumulateIb) {
  REQUIRE_IBVERBS;
  requireIbRdmaAtomics(ibTransport);
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testAccumulate(false, true, false, IbMode::Host);
}

TEST(PortChannelOneToOneTest, AccumulateEthernet) { testAccumulate(false, false, true); }

TEST(PortChannelOneToOneTest, AccumulateEthernetRejectsInvalidTargets) {
  const bool participates = gEnv->rank < numRanksToUse;
  bool rejectsUndersized = false;
  bool rejectsExactEnd = false;
  bool rejectsStraddling = false;
  bool rejectsMisalignment = false;

  if (participates) {
    const int peer = 1 - gEnv->rank;
    // The allocations are deliberately larger than their registrations, so a missing bounds check
    // remains within an allocation while the test reports the failure.
    auto backing = mscclpp::GpuBuffer<uint8_t>(64).memory();
    auto smallBacking = mscclpp::GpuBuffer<uint8_t>(64).memory();

    mscclpp::EndpointConfig cfg;
    cfg.transport = mscclpp::Transport::Ethernet;
    auto connFuture = communicator->connect(cfg, peer);
    auto localMem = communicator->registerMemory(backing.get(), 16, mscclpp::Transport::Ethernet);
    auto smallLocalMem = communicator->registerMemory(smallBacking.get(), 7, mscclpp::Transport::Ethernet);
    communicator->sendMemory(localMem, peer, /*tag=*/79);
    communicator->sendMemory(smallLocalMem, peer, /*tag=*/80);
    auto remoteFuture = communicator->recvMemory(peer, /*tag=*/79);
    auto smallRemoteFuture = communicator->recvMemory(peer, /*tag=*/80);

    auto conn = connFuture.get();
    auto remoteMem = remoteFuture.get();
    auto smallRemoteMem = smallRemoteFuture.get();
    rejectsUndersized = rejectsInvalidUsage([&] { conn.accumulate(smallRemoteMem, 0, 1); }, "out of bounds");
    rejectsExactEnd = rejectsInvalidUsage([&] { conn.accumulate(remoteMem, 16, 1); }, "out of bounds");
    rejectsStraddling = rejectsInvalidUsage([&] { conn.accumulate(remoteMem, 12, 1); }, "out of bounds");
    rejectsMisalignment = rejectsInvalidUsage([&] { conn.accumulate(remoteMem, 1, 1); }, "aligned");
  }

  // Only ranks 0 and 1 own the fixture bootstrap; synchronize the full test world after teardown.
  MPI_Barrier(MPI_COMM_WORLD);
  if (participates) {
    EXPECT_TRUE(rejectsUndersized);
    EXPECT_TRUE(rejectsExactEnd);
    EXPECT_TRUE(rejectsStraddling);
    EXPECT_TRUE(rejectsMisalignment);
  }
}

TEST(PortChannelOneToOneTest, AccumulateIbHostNoAtomicRejected) {
  REQUIRE_IBVERBS;
  requireGdrForHostNoAtomicCollective(/*firstRank=*/0, /*secondRank=*/1);
  testAccumulateRejected(ibTransport, IbMode::HostNoAtomic, /*tag=*/77, "not supported in IB no-atomic mode",
                         /*checkHugeOffset=*/true);
}

static constexpr int kMaxQps = 4;
__constant__ mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::Host> gMultiQpPortChans[kMaxQps];
__constant__ mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::Device> gMultiQpDevicePortChans[kMaxQps];
__constant__ mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>
    gMultiQpImmediatePortChans[kMaxQps];

inline void copyMultiQpChannelsToSymbol(const std::vector<TestPortChannel>& portChannels, IbMode ibMode) {
  const int numQps = static_cast<int>(portChannels.size());
  ASSERT_LE(numQps, kMaxQps);
  if (ibMode == IbMode::Device) {
    std::vector<mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::Device>> handles;
    for (const auto& ch : portChannels) {
      handles.push_back(ch.deviceHandle<mscclpp::PortChannelBackend::Device>());
    }
    MSCCLPP_CUDATHROW(cudaMemcpyToSymbol(gMultiQpDevicePortChans, handles.data(), numQps * sizeof(handles[0])));
  } else if (isImmediateMode(ibMode)) {
    std::vector<mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>> handles;
    for (const auto& ch : portChannels)
      handles.push_back(ch.deviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>());
    MSCCLPP_CUDATHROW(cudaMemcpyToSymbol(gMultiQpImmediatePortChans, handles.data(), numQps * sizeof(handles[0])));
  } else {
    std::vector<mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::Host>> handles;
    for (const auto& ch : portChannels) handles.push_back(ch.deviceHandle<mscclpp::PortChannelBackend::Host>());
    MSCCLPP_CUDATHROW(cudaMemcpyToSymbol(gMultiQpPortChans, handles.data(), numQps * sizeof(handles[0])));
  }
}

template <mscclpp::PortChannelBackend Backend, Concurrency Mode = Backend == mscclpp::PortChannelBackend::Host
                                                                      ? Concurrency::Device
                                                                      : Concurrency::Exclusive>
__device__ TestPortChannelHandle<Backend, Mode> getMultiQpPortChannel(int q) {
  if constexpr (Backend == mscclpp::PortChannelBackend::Device) {
    return {gMultiQpDevicePortChans[q]};
  } else if constexpr (Backend == mscclpp::PortChannelBackend::DeviceNoAtomic) {
    return {gMultiQpImmediatePortChans[q]};
  } else {
    return {gMultiQpPortChans[q]};
  }
}

static constexpr int kMaxMultiQpThreadsPerQp = 2;

template <mscclpp::PortChannelBackend Backend, typename Handle>
__device__ __forceinline__ void waitMultiQpCoalesced(Handle& portChan, int numQps) {
  if constexpr (Backend == mscclpp::PortChannelBackend::DeviceNoAtomic) {
    if (numQps == 1 && blockDim.x == 1) {
      if (portChan.waitWithoutFlush()) portChan.completeReceiveVisibility();
#if defined(MSCCLPP_DEVICE_CUDA)
    } else if (blockDim.x <= 32) {
      const bool needsFlush = portChan.waitWithoutFlush();
      const unsigned mask = (blockDim.x == 32) ? 0xffffffffU : ((1U << blockDim.x) - 1U);
      if (__any_sync(mask, needsFlush)) {
        if (threadIdx.x == 0) portChan.completeReceiveVisibility();
        __syncwarp(mask);
      }
#endif
    } else {
      const bool needsFlush = portChan.waitWithoutFlush();
      if (__syncthreads_or(needsFlush)) {
        if (threadIdx.x == 0) portChan.completeReceiveVisibility();
        __syncthreads();
      }
    }
  } else {
    portChan.wait();
    __syncthreads();
  }
}

#if defined(MSCCLPP_GPUNETIO_SDK)
__global__ void kernelImmediateCoalescedVisibility(int* buff0, int* buff1, int nElem, int rank, int* ret) {
  const int q = threadIdx.x;
  auto portChan = getMultiQpPortChannel<mscclpp::PortChannelBackend::DeviceNoAtomic>(q);
  __shared__ const void* domains[2];
  domains[q] = portChan.chan.consistencyDomain();
  __syncthreads();
  if (q == 0 && (domains[0] == nullptr || domains[0] != domains[1])) *ret = 1;

  int* myBuff = (q == 0) ? buff0 : buff1;
  const int bytes = nElem * static_cast<int>(sizeof(int));

  // Round 1: payload transfers must report needsFlush == true under Explicit visibility.
  if (rank == 0) {
    for (int i = 0; i < nElem; ++i) myBuff[i] = (q + 1) * 1000 + i;
    __threadfence_system();
    portChan.putWithSignal(0, bytes);
    portChan.flush();
    if (portChan.waitWithoutFlush()) *ret = 2;  // Rank 1 replies with signal-only.
  } else {
    const bool needsFlush = portChan.waitWithoutFlush();
    if (!needsFlush) *ret = 3;
    if (__syncthreads_or(needsFlush)) {
      if (threadIdx.x == 0) portChan.completeReceiveVisibility();
      __syncthreads();
    }
    for (int i = 0; i < nElem; ++i) {
      int observed;
      asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(observed) : "l"(myBuff + i) : "memory");
      if (observed != (q + 1) * 1000 + i) *ret = 4;
    }
    portChan.signal();
    portChan.flush();
  }
}

TEST(PortChannelOneToOneTest, CoalescedReceiveVisibilityIbDeviceNoAtomic) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;
  constexpr int numQps = 2;
  constexpr int nElem = 64;
  std::vector<std::shared_ptr<int>> sendBuffs;
  std::vector<mscclpp::RegisteredMemory> localMems;
  std::vector<mscclpp::RegisteredMemory> remoteMems;
  std::vector<TestPortChannel> portChannels;
  setupMultiQpChannels(numQps, nElem, IbMode::DeviceNoAtomic, /*tagBase=*/300, sendBuffs, localMems, remoteMems,
                       portChannels, ReceiveVisibility::Explicit);
  copyMultiQpChannelsToSymbol(portChannels, IbMode::DeviceNoAtomic);
  auto ret = mscclpp::detail::gpuCallocHostShared<int>();
  communicator->bootstrap()->barrier();
  kernelImmediateCoalescedVisibility<<<1, numQps>>>(sendBuffs[0].get(), sendBuffs[1].get(), nElem, gEnv->rank,
                                                    ret.get());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  EXPECT_EQ(*ret, 0);
  communicator->bootstrap()->barrier();
  for (auto& m : localMems) registeredMemories.push_back(m);
  for (auto& m : remoteMems) registeredMemories.push_back(m);
}
#endif

// Multi-QP bandwidth kernel: blockDim.x / numQps threads per QP, each putting an equal slice of the QP's payload with
// putWithSignal, then parallel waits.
template <mscclpp::PortChannelBackend Backend = mscclpp::PortChannelBackend::Host,
          Concurrency Mode = Backend == mscclpp::PortChannelBackend::Host ? Concurrency::Device
                                                                          : Concurrency::Exclusive>
__global__ void kernelMultiQpBandwidth(int nElemPerChan, int nIters, int numQps) {
  const int q = threadIdx.x % numQps;
  const int threadsPerQp = blockDim.x / numQps;
  const uint64_t sliceBytes = nElemPerChan * sizeof(int) / threadsPerQp;
  const uint64_t offset = threadIdx.x / numQps * sliceBytes;
  auto portChan = getMultiQpPortChannel<Backend, Mode>(q);
  for (int i = 0; i < nIters; i++) {
    if (threadIdx.x == 0) {
      portChan.signal();
      portChan.wait();
    }
    __syncthreads();
    portChan.putWithSignal(offset, sliceBytes);
    waitMultiQpCoalesced<Backend>(portChan, numQps);
  }
  if constexpr (Backend == mscclpp::PortChannelBackend::DeviceNoAtomic) portChan.flush();
}

// Multi-QP setup helper: bootstrap N parallel IB connections + port channels in two
// futures-based phases (issue all async ops before resolving any, to avoid deadlock).
// tagBase: distinct base used by each caller so concurrent tests don't clash on tags.
void PortChannelOneToOneTest::setupMultiQpChannels(int numQps, size_t elemsPerChan, IbMode ibMode, int tagBase,
                                                   std::vector<std::shared_ptr<int>>& sendBuffs,
                                                   std::vector<mscclpp::RegisteredMemory>& localMems,
                                                   std::vector<mscclpp::RegisteredMemory>& remoteMems,
                                                   std::vector<TestPortChannel>& portChannels,
                                                   ReceiveVisibility receiveVisibility) {
  const int peer = 1 - communicator->bootstrap()->getRank();
  sendBuffs.assign(numQps, nullptr);
  localMems.assign(numQps, mscclpp::RegisteredMemory{});
  remoteMems.assign(numQps, mscclpp::RegisteredMemory{});
  portChannels.clear();

  std::vector<std::shared_future<mscclpp::Connection>> connFutures(numQps);
  std::vector<std::shared_future<mscclpp::RegisteredMemory>> remoteMemFutures(numQps);

  for (int q = 0; q < numQps; q++) {
    sendBuffs[q] = mscclpp::GpuBuffer<int>(elemsPerChan).memory();
    localMems[q] = communicator->registerMemory(sendBuffs[q].get(), elemsPerChan * sizeof(int), ibTransport);

    mscclpp::EndpointConfig cfg;
    cfg.transport = ibTransport;
    cfg.ib.gidIndex = std::stoi(gEnv->args["ib_gid_index"]);
    cfg.ib.mode = ibMode;
    cfg.ib.receiveVisibility = receiveVisibility;

    connFutures[q] = communicator->connect(cfg, peer, tagBase + q);
    communicator->sendMemory(localMems[q], peer, tagBase + numQps + q);
    remoteMemFutures[q] = communicator->recvMemory(peer, tagBase + numQps + q);
  }

  for (int q = 0; q < numQps; q++) {
    auto conn = connFutures[q].get();
    remoteMems[q] = remoteMemFutures[q].get();
    auto sema = communicator->buildSemaphore(conn, peer, tagBase + 2 * numQps + q).get();
    if (ibMode == IbMode::Device || isImmediateMode(ibMode)) {
      portChannels.emplace_back(mscclpp::PortChannel(std::make_shared<mscclpp::PortDevice2DeviceSemaphore>(sema),
                                                     remoteMems[q], localMems[q]));
    } else {
      mscclpp::SemaphoreId cid = proxyService->addSemaphore(sema);
      portChannels.emplace_back(proxyService->portChannel(cid, proxyService->addMemory(remoteMems[q]),
                                                          proxyService->addMemory(localMems[q])));
    }
  }
}

void PortChannelOneToOneTest::testMultiQpBandwidth(IbMode ibMode, int numQps, Concurrency concurrency, int threadsPerQp,
                                                   ReceiveVisibility receiveVisibility) {
  ASSERT_LE(threadsPerQp, kMaxMultiQpThreadsPerQp);
  if (isImmediateMode(ibMode)) ASSERT_EQ(threadsPerQp, 1);
  if (gEnv->rank >= numRanksToUse) return;

  const int rank = communicator->bootstrap()->getRank();
  const int maxElemPerChan = 32 * 1024 * 1024;  // 128 MB per channel

  std::vector<std::shared_ptr<int>> sendBuffs;
  std::vector<mscclpp::RegisteredMemory> localMems;
  std::vector<mscclpp::RegisteredMemory> remoteMems;
  std::vector<TestPortChannel> portChannels;
  setupMultiQpChannels(numQps, maxElemPerChan, ibMode, /*tagBase=*/100, sendBuffs, localMems, remoteMems, portChannels,
                       receiveVisibility);

  copyMultiQpChannelsToSymbol(portChannels, ibMode);

  if (!isImmediateMode(ibMode)) proxyService->startProxy();

  const std::string testName = ::mscclpp::test::currentTestName();
  const std::string qpLabel = std::to_string(numQps) + " QP" + (numQps > 1 ? "s" : "");
  auto kernel = selectKernel(ibMode, concurrency, kernelMultiQpBandwidth<>,
                             kernelMultiQpBandwidth<kDeviceBackend, Concurrency::Exclusive>,
                             kernelMultiQpBandwidth<kDeviceBackend, Concurrency::Block>,
                             kernelMultiQpBandwidth<kDeviceBackend, Concurrency::Device>,
                             kernelMultiQpBandwidth<mscclpp::PortChannelBackend::DeviceNoAtomic>);
  const int numThreads = numQps * threadsPerQp;

  for (int nElemPerChan :
       {256, 16 * 1024, 256 * 1024, 1024 * 1024, 4 * 1024 * 1024, 16 * 1024 * 1024, 32 * 1024 * 1024}) {
    int nIters = 200;
    // Warm-up
    kernel<<<1, numThreads>>>(nElemPerChan, 10, numQps);
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    communicator->bootstrap()->barrier();

    // Measure
    mscclpp::Timer timer;
    kernel<<<1, numThreads>>>(nElemPerChan, nIters, numQps);
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    double elapsedUs = timer.elapsed();
    communicator->bootstrap()->barrier();

    if (rank == 0) {
      double totalBytes = (double)nElemPerChan * sizeof(int) * numQps;
      double elapsedMsPerIter = elapsedUs / 1e3 / nIters;
      double gbps = totalBytes / elapsedMsPerIter * 1e-6;
      double totalSizeKB = totalBytes / 1024.0;
      std::string label;
      if (totalSizeKB >= 1024.0)
        label = std::to_string((int)(totalSizeKB / 1024.0)) + " MB";
      else
        label = std::to_string((int)totalSizeKB) + " KB";
      ::mscclpp::test::reportPerfResult(label + " (" + qpLabel + ")", gbps, "GB/s");
    }
  }

  if (!isImmediateMode(ibMode)) proxyService->stopProxy();

  for (auto& m : localMems) registeredMemories.push_back(m);
  for (auto& m : remoteMems) registeredMemories.push_back(m);
}

PERF_TEST(PortChannelOneToOneTest, SingleQpBandwidthIbHostMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testMultiQpBandwidth(IbMode::Host, /*numQps=*/1);
}

PERF_TEST(PortChannelOneToOneTest, TwoQpBandwidthIbHostMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testMultiQpBandwidth(IbMode::Host, /*numQps=*/2);
}

PERF_TEST(PortChannelOneToOneTest, MultiQpBandwidthIbHostMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testMultiQpBandwidth(IbMode::Host, /*numQps=*/4);
}

PERF_TEST(PortChannelOneToOneTest, MultiQpBandwidthIbHostModeTwoThreadsPerQp) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testMultiQpBandwidth(IbMode::Host, /*numQps=*/4, Concurrency::Exclusive, /*threadsPerQp=*/2);
}

PERF_TEST(PortChannelOneToOneTest, SingleQpBandwidthIbHostNoAtomicMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::HostNoAtomic);
  testMultiQpBandwidth(IbMode::HostNoAtomic, /*numQps=*/1);
}

PERF_TEST(PortChannelOneToOneTest, TwoQpBandwidthIbHostNoAtomicMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::HostNoAtomic);
  testMultiQpBandwidth(IbMode::HostNoAtomic, /*numQps=*/2);
}

PERF_TEST(PortChannelOneToOneTest, ThreeQpBandwidthIbHostNoAtomicMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::HostNoAtomic);
  testMultiQpBandwidth(IbMode::HostNoAtomic, /*numQps=*/3);
}

PERF_TEST(PortChannelOneToOneTest, MultiQpBandwidthIbHostNoAtomicMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::HostNoAtomic);
  testMultiQpBandwidth(IbMode::HostNoAtomic, /*numQps=*/4);
}

// Multi-QP flush-stress kernel: blockDim.x / numQps threads per QP, each putting an equal slice of the QP's payload
// with putWithSignalAndFlush concurrently so all N CQ drains are in flight on the proxy thread at once.
// This is the concurrent-flush worst case the async-progress design protects against.
template <mscclpp::PortChannelBackend Backend = mscclpp::PortChannelBackend::Host,
          Concurrency Mode = Backend == mscclpp::PortChannelBackend::Host ? Concurrency::Device
                                                                          : Concurrency::Exclusive>
__global__ void kernelMultiQpFlushStress(int nElemPerChan, int nIters, int numQps) {
  const int q = threadIdx.x % numQps;
  const int threadsPerQp = blockDim.x / numQps;
  const uint64_t sliceBytes = nElemPerChan * sizeof(int) / threadsPerQp;
  const uint64_t offset = threadIdx.x / numQps * sliceBytes;
  auto portChan = getMultiQpPortChannel<Backend, Mode>(q);
  for (int i = 0; i < nIters; i++) {
    if (threadIdx.x == 0) {
      portChan.signal();
      portChan.wait();
    }
    __syncthreads();
    portChan.putWithSignalAndFlush(offset, sliceBytes);
    waitMultiQpCoalesced<Backend>(portChan, numQps);
  }
}

void PortChannelOneToOneTest::testMultiQpFlushStress(IbMode ibMode, int numQps, Concurrency concurrency,
                                                     int threadsPerQp, ReceiveVisibility receiveVisibility) {
  ASSERT_LE(threadsPerQp, kMaxMultiQpThreadsPerQp);
  if (isImmediateMode(ibMode)) ASSERT_EQ(threadsPerQp, 1);
  if (gEnv->rank >= numRanksToUse) return;

  const int rank = communicator->bootstrap()->getRank();
  const int maxElemPerChan = 8 * 1024 * 1024;

  std::vector<std::shared_ptr<int>> sendBuffs;
  std::vector<mscclpp::RegisteredMemory> localMems;
  std::vector<mscclpp::RegisteredMemory> remoteMems;
  std::vector<TestPortChannel> portChannels;
  setupMultiQpChannels(numQps, maxElemPerChan, ibMode, /*tagBase=*/400, sendBuffs, localMems, remoteMems, portChannels,
                       receiveVisibility);

  copyMultiQpChannelsToSymbol(portChannels, ibMode);

  if (!isImmediateMode(ibMode)) proxyService->startProxy();

  const std::string qpLabel = std::to_string(numQps) + " QP" + (numQps > 1 ? "s" : "");
  auto kernel = selectKernel(ibMode, concurrency, kernelMultiQpFlushStress<>,
                             kernelMultiQpFlushStress<kDeviceBackend, Concurrency::Exclusive>,
                             kernelMultiQpFlushStress<kDeviceBackend, Concurrency::Block>,
                             kernelMultiQpFlushStress<kDeviceBackend, Concurrency::Device>,
                             kernelMultiQpFlushStress<mscclpp::PortChannelBackend::DeviceNoAtomic>);
  const int numThreads = numQps * threadsPerQp;

  for (int nElemPerChan : {256, 4 * 1024, 64 * 1024, 256 * 1024, 1024 * 1024, 4 * 1024 * 1024, 8 * 1024 * 1024}) {
    int nIters = (nElemPerChan >= 256 * 1024) ? 200 : 2000;
    kernel<<<1, numThreads>>>(nElemPerChan, 10, numQps);
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    communicator->bootstrap()->barrier();

    mscclpp::Timer timer;
    kernel<<<1, numThreads>>>(nElemPerChan, nIters, numQps);
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
    double elapsedUs = timer.elapsed();
    communicator->bootstrap()->barrier();

    if (rank == 0) {
      double usPerIter = elapsedUs / nIters;
      double usPerIterPerQp = usPerIter / numQps;
      int bytesPerChan = nElemPerChan * (int)sizeof(int);
      std::string sizeLabel = (bytesPerChan >= 1024) ? (std::to_string(bytesPerChan / 1024) + " KB")
                                                     : (std::to_string(bytesPerChan) + " B");
      double aggGbps = ((double)bytesPerChan * numQps) / usPerIter * 1e-3;  // bytes/us = MB/s × 1e-3 = GB/s
      ::mscclpp::test::reportPerfResult(sizeLabel + " (" + qpLabel + ") per-iter", usPerIter, "us");
      ::mscclpp::test::reportPerfResult(sizeLabel + " (" + qpLabel + ") per-iter/QP", usPerIterPerQp, "us");
      ::mscclpp::test::reportPerfResult(sizeLabel + " (" + qpLabel + ") aggregate", aggGbps, "GB/s");
    }
  }

  if (!isImmediateMode(ibMode)) proxyService->stopProxy();

  for (auto& m : localMems) registeredMemories.push_back(m);
  for (auto& m : remoteMems) registeredMemories.push_back(m);
}

PERF_TEST(PortChannelOneToOneTest, SingleQpFlushStressIbHostMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testMultiQpFlushStress(IbMode::Host, /*numQps=*/1);
}

PERF_TEST(PortChannelOneToOneTest, TwoQpFlushStressIbHostMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testMultiQpFlushStress(IbMode::Host, /*numQps=*/2);
}

PERF_TEST(PortChannelOneToOneTest, MultiQpFlushStressIbHostMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testMultiQpFlushStress(IbMode::Host, /*numQps=*/4);
}

PERF_TEST(PortChannelOneToOneTest, MultiQpFlushStressIbHostModeTwoThreadsPerQp) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testMultiQpFlushStress(IbMode::Host, /*numQps=*/4, Concurrency::Exclusive, /*threadsPerQp=*/2);
}

PERF_TEST(PortChannelOneToOneTest, SingleQpFlushStressIbHostNoAtomicMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::HostNoAtomic);
  testMultiQpFlushStress(IbMode::HostNoAtomic, /*numQps=*/1);
}

PERF_TEST(PortChannelOneToOneTest, TwoQpFlushStressIbHostNoAtomicMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::HostNoAtomic);
  testMultiQpFlushStress(IbMode::HostNoAtomic, /*numQps=*/2);
}

PERF_TEST(PortChannelOneToOneTest, MultiQpFlushStressIbHostNoAtomicMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::HostNoAtomic);
  testMultiQpFlushStress(IbMode::HostNoAtomic, /*numQps=*/4);
}

#if defined(MSCCLPP_GPUNETIO_SDK)
TEST(PortChannelOneToOneTest, PacketPingPongIbDeviceNoAtomic) {
  REQUIRE_GPUNETIO_SDK;
  testPacketPingPong(true, IbMode::DeviceNoAtomic, Concurrency::Exclusive);
}
PERF_TEST(PortChannelOneToOneTest, PacketPingPongPerfIbDeviceNoAtomic) {
  REQUIRE_GPUNETIO_SDK;
  testPacketPingPongPerf(true, IbMode::DeviceNoAtomic, Concurrency::Exclusive);
}

#define SDK_PORT_CHANNEL_TESTS(Suffix, Visibility)                                                          \
  PERF_TEST(PortChannelOneToOneTest, BandwidthIb##Suffix) {                                                 \
    REQUIRE_GPUNETIO_SDK;                                                                                   \
    testBandwidth({false, true, false, false, IbMode::DeviceNoAtomic, Concurrency::Exclusive, Visibility}); \
  }                                                                                                         \
  PERF_TEST(PortChannelOneToOneTest, SingleQpBandwidthIb##Suffix) {                                         \
    REQUIRE_GPUNETIO_SDK;                                                                                   \
    testMultiQpBandwidth(IbMode::DeviceNoAtomic, 1, Concurrency::Exclusive, 1, Visibility);                 \
  }                                                                                                         \
  PERF_TEST(PortChannelOneToOneTest, MultiQpBandwidthIb##Suffix) {                                          \
    REQUIRE_GPUNETIO_SDK;                                                                                   \
    testMultiQpBandwidth(IbMode::DeviceNoAtomic, 4, Concurrency::Exclusive, 1, Visibility);                 \
  }                                                                                                         \
  PERF_TEST(PortChannelOneToOneTest, MultiQpFlushStressIb##Suffix) {                                        \
    REQUIRE_GPUNETIO_SDK;                                                                                   \
    testMultiQpFlushStress(IbMode::DeviceNoAtomic, 4, Concurrency::Exclusive, 1, Visibility);               \
  }

SDK_PORT_CHANNEL_TESTS(DeviceNoAtomicExplicitVisibility, ReceiveVisibility::Explicit)
SDK_PORT_CHANNEL_TESTS(DeviceNoAtomicImplicitVisibility, ReceiveVisibility::Implicit)
#undef SDK_PORT_CHANNEL_TESTS

__global__ void kernelConcurrentSharedConsistencyWait(int** buffs, int rank, int nIters, int* errors) {
  const int q = blockIdx.x * blockDim.x + threadIdx.x;
  auto portChan = getMultiQpPortChannel<mscclpp::PortChannelBackend::DeviceNoAtomic>(q);
  int* sendBuf = buffs[q];
  int* recvBuf = sendBuf + 128;
  const int peer = 1 - rank;
  for (int i = 0; i < nIters; ++i) {
    const int sendVal = (rank << 24) ^ (q << 16) ^ (i + 1);
    const int expectedVal = (peer << 24) ^ (q << 16) ^ (i + 1);
    sendBuf[0] = sendVal;
    sendBuf[127] = sendVal;
    __threadfence_system();
    portChan.putWithSignal(128 * sizeof(int), 0, 128 * sizeof(int));
    // Intentionally uncoalesced wait() across all lanes / CTAs to stress concurrent SharedConsistencyQp access.
    portChan.wait();
    const int observed0 = mscclpp::atomicLoad<int, mscclpp::scopeSystem>(&recvBuf[0], mscclpp::memoryOrderAcquire);
    const int observed127 = mscclpp::atomicLoad<int, mscclpp::scopeSystem>(&recvBuf[127], mscclpp::memoryOrderAcquire);
    if (observed0 != expectedVal || observed127 != expectedVal) atomicAdd(errors, 1);
    portChan.signal();
    portChan.wait();
  }
  portChan.flush();
}

TEST(PortChannelOneToOneTest, IbDeviceNoAtomicConcurrentSharedConsistencyWait) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;
  constexpr int kNumQps = 4;
  constexpr int kElemsPerChan = 256;
  constexpr int kIters = 256;
  const int rank = communicator->bootstrap()->getRank();

  std::vector<std::shared_ptr<int>> sendBuffs;
  std::vector<mscclpp::RegisteredMemory> localMems;
  std::vector<mscclpp::RegisteredMemory> remoteMems;
  std::vector<TestPortChannel> portChannels;
  setupMultiQpChannels(kNumQps, kElemsPerChan, IbMode::DeviceNoAtomic, /*tagBase=*/500, sendBuffs, localMems,
                       remoteMems, portChannels, ReceiveVisibility::Explicit);
  copyMultiQpChannelsToSymbol(portChannels, IbMode::DeviceNoAtomic);

  std::vector<int*> hostPtrs(kNumQps);
  for (int q = 0; q < kNumQps; ++q) hostPtrs[q] = sendBuffs[q].get();
  mscclpp::GpuBuffer<int*> devPtrs(kNumQps);
  MSCCLPP_CUDATHROW(cudaMemcpy(devPtrs.data(), hostPtrs.data(), kNumQps * sizeof(int*), cudaMemcpyHostToDevice));
  mscclpp::GpuBuffer<int> errors(1);
  MSCCLPP_CUDATHROW(cudaMemset(errors.data(), 0, sizeof(int)));

  // 1) Multi-lane same-warp concurrent wait() on shared consistencyQp.
  kernelConcurrentSharedConsistencyWait<<<1, kNumQps>>>(devPtrs.data(), rank, kIters, errors.data());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  communicator->bootstrap()->barrier();

  // 2) Multi-CTA concurrent wait() on shared consistencyQp.
  kernelConcurrentSharedConsistencyWait<<<kNumQps, 1>>>(devPtrs.data(), rank, kIters, errors.data());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  communicator->bootstrap()->barrier();

  int hostErrors = 0;
  MSCCLPP_CUDATHROW(cudaMemcpy(&hostErrors, errors.data(), sizeof(int), cudaMemcpyDeviceToHost));
  EXPECT_EQ(hostErrors, 0);

  for (auto& m : localMems) registeredMemories.push_back(m);
  for (auto& m : remoteMems) registeredMemories.push_back(m);
}

template <typename PacketType, bool Cooperative>
__global__ void kernelDeviceNoAtomicPacketRoundTrip(uint8_t* srcData, uint8_t* dstData, void* recvPktBuf, int rank,
                                                    uint64_t payloadBytes, uint32_t unalignedOffset, uint32_t startFlag,
                                                    int nIters, int* errors) {
  auto channel = getPortChannel<mscclpp::PortChannelBackend::DeviceNoAtomic>(gChannelOneToOneTestConstPortChans).chan;
  const uint32_t tid = threadIdx.x;
  const uint32_t nWorkers = Cooperative ? blockDim.x : 1U;
  if (!Cooperative && tid != 0U) return;

  constexpr uint8_t kSentinel = 0xA5;
  constexpr uint32_t kGuardBytes = 16U;
  constexpr uint64_t kDstPktOffset = 2ULL * sizeof(PacketType);
  constexpr uint64_t kSrcPktOffset = 5ULL * sizeof(PacketType);
  constexpr int64_t kMaxSpinCount = 100000000LL;
  uint8_t* src = srcData + kGuardBytes + unalignedOffset;
  uint8_t* dst = dstData + kGuardBytes + unalignedOffset;
  const int peer = 1 - rank;
  auto sync = []() { __syncthreads(); };

  uint32_t flag = startFlag;
  for (int iter = 0; iter < nIters; ++iter) {
    const uint8_t sendBase = static_cast<uint8_t>((rank * 53 + iter * 17 + 1) & 0xff);
    const uint8_t expectBase = static_cast<uint8_t>((peer * 53 + iter * 17 + 1) & 0xff);

    for (uint64_t i = tid; i < payloadBytes; i += nWorkers) {
      src[i] = static_cast<uint8_t>((sendBase + i * 7ULL) & 0xff);
      dst[i] = static_cast<uint8_t>(~expectBase);
    }
    if (tid == 0U) {
      for (uint32_t g = 0; g < kGuardBytes; ++g) {
        dstData[kGuardBytes + unalignedOffset - 1U - g] = kSentinel;
        dst[payloadBytes + g] = kSentinel;
      }
    }
    if constexpr (Cooperative) __syncthreads();

    const void* originPtr = payloadBytes == 0 ? nullptr : static_cast<const void*>(src);
    void* outPtr = payloadBytes == 0 ? nullptr : static_cast<void*>(dst);

    if (rank == 0) {
      if constexpr (Cooperative) {
        channel.putPackets<PacketType>(kDstPktOffset, kSrcPktOffset, originPtr, payloadBytes, tid, nWorkers, flag,
                                       sync);
        channel.unpackPackets<PacketType>(recvPktBuf, kDstPktOffset, outPtr, payloadBytes, tid, nWorkers, flag,
                                          kMaxSpinCount);
      } else {
        channel.putPackets<PacketType>(kDstPktOffset, kSrcPktOffset, originPtr, payloadBytes, flag);
        channel.unpackPackets<PacketType>(recvPktBuf, kDstPktOffset, outPtr, payloadBytes, flag, kMaxSpinCount);
      }
    } else {
      if constexpr (Cooperative) {
        channel.unpackPackets<PacketType>(recvPktBuf, kDstPktOffset, outPtr, payloadBytes, tid, nWorkers, flag,
                                          kMaxSpinCount);
        __syncthreads();
        channel.putPackets<PacketType>(kDstPktOffset, kSrcPktOffset, originPtr, payloadBytes, tid, nWorkers, flag,
                                       sync);
      } else {
        channel.unpackPackets<PacketType>(recvPktBuf, kDstPktOffset, outPtr, payloadBytes, flag, kMaxSpinCount);
        channel.putPackets<PacketType>(kDstPktOffset, kSrcPktOffset, originPtr, payloadBytes, flag);
      }
    }
    if constexpr (Cooperative) __syncthreads();

    for (uint64_t i = tid; i < payloadBytes; i += nWorkers) {
      const uint8_t expected = static_cast<uint8_t>((expectBase + i * 7ULL) & 0xff);
      if (dst[i] != expected) {
        atomicAdd(errors, 1);
        break;
      }
    }
    if (tid == 0U) {
      for (uint32_t g = 0; g < kGuardBytes; ++g) {
        if (dstData[kGuardBytes + unalignedOffset - 1U - g] != kSentinel || dst[payloadBytes + g] != kSentinel) {
          atomicAdd(errors, 1);
          break;
        }
      }
    }
    if constexpr (Cooperative) __syncthreads();
    flag = mscclpp::BasePortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>::nextPacketFlag(flag);
  }
  if (tid == 0U) channel.flush();
}

template <typename PacketType>
__global__ void kernelDeviceNoAtomicHeaderPeekAndInline(uint8_t* srcMsg, uint8_t* dstPayload, void* recvPktBuf,
                                                        int rank, uint32_t startFlag, int nIters, int* errors) {
  auto channel = getPortChannel<mscclpp::PortChannelBackend::DeviceNoAtomic>(gChannelOneToOneTestConstPortChans).chan;
  const uint32_t tid = threadIdx.x;
  const uint32_t nWorkers = blockDim.x;
  constexpr uint32_t kHeaderBytes = sizeof(typename PacketType::Payload);
  constexpr uint64_t kHeaderPacketIndex = 3ULL;
  constexpr uint64_t kDstPktOffset = kHeaderPacketIndex * sizeof(PacketType);
  constexpr uint64_t kSrcPktOffset = 6ULL * sizeof(PacketType);
  constexpr uint64_t kAckPacketIndex = 5ULL;
  constexpr uint64_t kAckPktOffset = kAckPacketIndex * sizeof(PacketType);
  constexpr uint32_t kMaxRxPayloadBytes = 256U;
  constexpr int64_t kMaxSpinCount = 100000000LL;
  auto sync = []() { __syncthreads(); };

  uint32_t flag = startFlag;
  for (int iter = 0; iter < nIters; ++iter) {
    const uint32_t payloadBytes = static_cast<uint32_t>(13U + (iter % 5) * 19U);
    const uint32_t magic = 0x13570000U + static_cast<uint32_t>(iter);

    if (rank == 0) {
      if (tid == 0U) {
        if constexpr (std::is_same<PacketType, mscclpp::LL16Packet>::value) {
          *reinterpret_cast<uint2*>(srcMsg) = make_uint2(payloadBytes, magic);
        } else {
          *reinterpret_cast<uint32_t*>(srcMsg) = payloadBytes;
        }
      }
      for (uint32_t i = tid; i < payloadBytes; i += nWorkers) {
        srcMsg[kHeaderBytes + i] = static_cast<uint8_t>((iter * 29U + i * 3U) & 0xffU);
      }
      __syncthreads();
      channel.putPackets<PacketType>(kDstPktOffset, kSrcPktOffset, srcMsg, kHeaderBytes + payloadBytes, tid, nWorkers,
                                     flag, sync);
      if (tid == 0U) {
        const auto ack = channel.unpackPacket<PacketType>(recvPktBuf, kAckPacketIndex, flag, kMaxSpinCount);
        if constexpr (std::is_same<PacketType, mscclpp::LL16Packet>::value) {
          if (ack.x != payloadBytes || ack.y != (magic ^ 0x5a5a5a5aU)) atomicAdd(errors, 1);
        } else {
          if (ack != (payloadBytes ^ 0x5a5a5a5aU)) atomicAdd(errors, 1);
        }
      }
      __syncthreads();
    } else {
      for (uint32_t i = tid; i < payloadBytes; i += nWorkers) {
        dstPayload[i] = 0x5AU;
      }
      __syncthreads();
      const auto hdr = channel.unpackPacket<PacketType>(recvPktBuf, kHeaderPacketIndex, flag, kMaxSpinCount);
      uint32_t rxBytes = 0U;
      if constexpr (std::is_same<PacketType, mscclpp::LL16Packet>::value) {
        rxBytes = hdr.x;
        if (tid == 0U && hdr.y != magic) atomicAdd(errors, 1);
      } else {
        rxBytes = hdr;
      }
      if (rxBytes != payloadBytes || rxBytes > kMaxRxPayloadBytes) {
        if (tid == 0U) atomicAdd(errors, 1);
      } else {
        channel.unpackPackets<PacketType>(recvPktBuf, kDstPktOffset + sizeof(PacketType), dstPayload, rxBytes, tid,
                                          nWorkers, flag, kMaxSpinCount);
        __syncthreads();
        for (uint32_t i = tid; i < rxBytes; i += nWorkers) {
          const uint8_t expected = static_cast<uint8_t>((iter * 29U + i * 3U) & 0xffU);
          if (dstPayload[i] != expected) {
            atomicAdd(errors, 1);
            break;
          }
        }
      }
      __syncthreads();
      if (tid == 0U) {
        if constexpr (std::is_same<PacketType, mscclpp::LL16Packet>::value) {
          channel.putInlinePacket<PacketType>(kAckPktOffset, make_uint2(rxBytes, magic ^ 0x5a5a5a5aU), flag);
        } else {
          channel.putInlinePacket<PacketType>(kAckPktOffset, rxBytes ^ 0x5a5a5a5aU, flag);
        }
      }
      __syncthreads();
    }
    flag = mscclpp::BasePortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>::nextPacketFlag(flag);
  }
  if (tid == 0U) channel.flush();
}

template <typename PacketType>
__global__ void kernelDeviceNoAtomicInlineFallbackAndBackpressure(void* recvPktBuf, int rank, uint32_t flag,
                                                                  uint32_t burstPackets, int* errors) {
  auto channel = getPortChannel<mscclpp::PortChannelBackend::DeviceNoAtomic>(gChannelOneToOneTestConstPortChans).chan;
  const uint32_t tid = threadIdx.x;
  const uint32_t nWorkers = blockDim.x;
  // Lane 33 is outside blueFlameSlot() (< 32 or warp-aligned < 1024), forcing the localWqe + submit_db fallback.
  constexpr uint32_t kSenderLane = 33U;
  constexpr uint64_t kBaseSlot = 4ULL;
  constexpr int64_t kMaxSpinCount = 100000000LL;
  const int peer = 1 - rank;

  auto sendBurst = [&]() {
    if (tid == kSenderLane) {
      for (uint32_t i = 0; i < burstPackets; ++i) {
        const uint64_t dstOffset = (kBaseSlot + i) * sizeof(PacketType);
        const uint32_t v0 = static_cast<uint32_t>(rank * 0x10000U + i);
        if constexpr (std::is_same<PacketType, mscclpp::LL16Packet>::value) {
          channel.putInlinePacket<PacketType>(dstOffset, make_uint2(v0, v0 ^ 0xa5a5a5a5U), flag);
        } else {
          channel.putInlinePacket<PacketType>(dstOffset, v0, flag);
        }
      }
    }
  };

  auto recvBurst = [&]() {
    for (uint32_t i = tid; i < burstPackets; i += nWorkers) {
      const auto pkt = channel.unpackPacket<PacketType>(recvPktBuf, kBaseSlot + i, flag, kMaxSpinCount);
      const uint32_t expect0 = static_cast<uint32_t>(peer * 0x10000U + i);
      if constexpr (std::is_same<PacketType, mscclpp::LL16Packet>::value) {
        if (pkt.x != expect0 || pkt.y != (expect0 ^ 0xa5a5a5a5U)) {
          atomicAdd(errors, 1);
          break;
        }
      } else {
        if (pkt != expect0) {
          atomicAdd(errors, 1);
          break;
        }
      }
    }
  };

  if (rank == 0) {
    sendBurst();
    recvBurst();
  } else {
    recvBurst();
    __syncthreads();
    sendBurst();
  }
  __syncthreads();
  if (tid == kSenderLane) channel.flush();
}

TEST(PortChannelOneToOneTest, IbDeviceNoAtomicPutUnpackPacketsLL16) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;

  constexpr uint64_t kMaxPayloadBytes = 300 * 1024;  // 600 KiB wire bytes (> 512 KiB kDefaultBlueFlameLimit).
  constexpr uint64_t kGuardPadding = 64;
  constexpr uint64_t kExtraPacketSlots = 8;
  constexpr uint64_t kMaxPackets =
      mscclpp::BasePortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>::packetsForPayload<
          mscclpp::LL16Packet>(kMaxPayloadBytes) +
      kExtraPacketSlots;
  constexpr uint64_t kPktBufBytes = kMaxPackets * sizeof(mscclpp::LL16Packet);

  auto sendPktBuf = mscclpp::GpuBuffer<mscclpp::LL16Packet>(kMaxPackets).memory();
  auto recvPktBuf = mscclpp::GpuBuffer<mscclpp::LL16Packet>(kMaxPackets).memory();
  auto srcData = mscclpp::GpuBuffer<uint8_t>(kMaxPayloadBytes + kGuardPadding).memory();
  auto dstData = mscclpp::GpuBuffer<uint8_t>(kMaxPayloadBytes + kGuardPadding).memory();
  MSCCLPP_CUDATHROW(cudaMemset(sendPktBuf.get(), 0, kPktBufBytes));
  MSCCLPP_CUDATHROW(cudaMemset(recvPktBuf.get(), 0, kPktBufBytes));

  std::vector<TestPortChannel> portChannels;
  setupMeshConnections(portChannels, /*useCudaIpc=*/false, /*useIb=*/true, /*useEthernet=*/false, sendPktBuf.get(),
                       kPktBufBytes, recvPktBuf.get(), kPktBufBytes, IbMode::DeviceNoAtomic,
                       ReceiveVisibility::Explicit);
  ASSERT_EQ(portChannels.size(), 1);
  copyChannelToSymbol(portChannels[0], IbMode::DeviceNoAtomic);

  mscclpp::GpuBuffer<int> errors(1);
  MSCCLPP_CUDATHROW(cudaMemset(errors.data(), 0, sizeof(int)));

  uint32_t flag = 0xfffffffdU;
  constexpr int kIters = 6;  // Crosses 0xffffffff -> 1 wraparound on first cooperative multi-packet launch.
  for (uint64_t size : {33ULL, 0ULL, 1ULL, 7ULL, 13ULL, 8192ULL, 24576ULL, 307200ULL}) {
    for (uint32_t unaligned : {0U, 3U, 4U}) {
      // Cooperative multi-thread round-trip.
      kernelDeviceNoAtomicPacketRoundTrip<mscclpp::LL16Packet, true><<<1, 64>>>(
          srcData.get(), dstData.get(), recvPktBuf.get(), gEnv->rank, size, unaligned, flag, kIters, errors.data());
      MSCCLPP_CUDATHROW(cudaGetLastError());
      MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
      communicator->bootstrap()->barrier();
      for (int i = 0; i < kIters; ++i) {
        flag = mscclpp::BasePortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>::nextPacketFlag(flag);
      }

      // Single-thread round-trip.
      kernelDeviceNoAtomicPacketRoundTrip<mscclpp::LL16Packet, false><<<1, 1>>>(
          srcData.get(), dstData.get(), recvPktBuf.get(), gEnv->rank, size, unaligned, flag, kIters, errors.data());
      MSCCLPP_CUDATHROW(cudaGetLastError());
      MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
      communicator->bootstrap()->barrier();
      for (int i = 0; i < kIters; ++i) {
        flag = mscclpp::BasePortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>::nextPacketFlag(flag);
      }
    }
  }

  int hostErrors = 0;
  MSCCLPP_CUDATHROW(cudaMemcpy(&hostErrors, errors.data(), sizeof(int), cudaMemcpyDeviceToHost));
  EXPECT_EQ(hostErrors, 0);
}

TEST(PortChannelOneToOneTest, IbDeviceNoAtomicPacketHeaderPeekAndInline) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;

  constexpr uint64_t kMaxPackets = 128;
  constexpr uint64_t kPktBufBytes = kMaxPackets * sizeof(mscclpp::LL16Packet);
  auto sendPktBuf = mscclpp::GpuBuffer<mscclpp::LL16Packet>(kMaxPackets).memory();
  auto recvPktBuf = mscclpp::GpuBuffer<mscclpp::LL16Packet>(kMaxPackets).memory();
  auto srcMsg = mscclpp::GpuBuffer<uint8_t>(256).memory();
  auto dstPayload = mscclpp::GpuBuffer<uint8_t>(256).memory();
  MSCCLPP_CUDATHROW(cudaMemset(sendPktBuf.get(), 0, kPktBufBytes));
  MSCCLPP_CUDATHROW(cudaMemset(recvPktBuf.get(), 0, kPktBufBytes));

  std::vector<TestPortChannel> portChannels;
  setupMeshConnections(portChannels, /*useCudaIpc=*/false, /*useIb=*/true, /*useEthernet=*/false, sendPktBuf.get(),
                       kPktBufBytes, recvPktBuf.get(), kPktBufBytes, IbMode::DeviceNoAtomic,
                       ReceiveVisibility::Explicit);
  ASSERT_EQ(portChannels.size(), 1);
  copyChannelToSymbol(portChannels[0], IbMode::DeviceNoAtomic);

  mscclpp::GpuBuffer<int> errors(1);
  MSCCLPP_CUDATHROW(cudaMemset(errors.data(), 0, sizeof(int)));

  // Start near 0xffffffff to verify wraparound across unpackPacket + unpackPackets + putInlinePacket.
  kernelDeviceNoAtomicHeaderPeekAndInline<mscclpp::LL16Packet>
      <<<1, 32>>>(srcMsg.get(), dstPayload.get(), recvPktBuf.get(), gEnv->rank, 0xfffffffeU, 8, errors.data());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  communicator->bootstrap()->barrier();

  int hostErrors = 0;
  MSCCLPP_CUDATHROW(cudaMemcpy(&hostErrors, errors.data(), sizeof(int), cudaMemcpyDeviceToHost));
  EXPECT_EQ(hostErrors, 0);
}

TEST(PortChannelOneToOneTest, IbDeviceNoAtomicInlineFallbackAndBackpressure) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;

  constexpr uint32_t kBurstPackets = 1280U;  // Exceeds sq_nwqe (1024) to trigger SQ backpressure drain.
  constexpr uint64_t kMaxPackets = 4ULL + kBurstPackets;
  constexpr uint64_t kPktBufBytes = kMaxPackets * sizeof(mscclpp::LL16Packet);
  auto sendPktBuf = mscclpp::GpuBuffer<mscclpp::LL16Packet>(kMaxPackets).memory();
  auto recvPktBuf = mscclpp::GpuBuffer<mscclpp::LL16Packet>(kMaxPackets).memory();
  MSCCLPP_CUDATHROW(cudaMemset(sendPktBuf.get(), 0, kPktBufBytes));
  MSCCLPP_CUDATHROW(cudaMemset(recvPktBuf.get(), 0, kPktBufBytes));

  std::vector<TestPortChannel> portChannels;
  setupMeshConnections(portChannels, /*useCudaIpc=*/false, /*useIb=*/true, /*useEthernet=*/false, sendPktBuf.get(),
                       kPktBufBytes, recvPktBuf.get(), kPktBufBytes, IbMode::DeviceNoAtomic,
                       ReceiveVisibility::Explicit);
  ASSERT_EQ(portChannels.size(), 1);
  copyChannelToSymbol(portChannels[0], IbMode::DeviceNoAtomic);

  mscclpp::GpuBuffer<int> errors(1);
  MSCCLPP_CUDATHROW(cudaMemset(errors.data(), 0, sizeof(int)));

  kernelDeviceNoAtomicInlineFallbackAndBackpressure<mscclpp::LL16Packet>
      <<<1, 64>>>(recvPktBuf.get(), gEnv->rank, 1U, kBurstPackets, errors.data());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  communicator->bootstrap()->barrier();

  MSCCLPP_CUDATHROW(cudaMemset(recvPktBuf.get(), 0, kPktBufBytes));
  communicator->bootstrap()->barrier();

  kernelDeviceNoAtomicInlineFallbackAndBackpressure<mscclpp::LL8Packet>
      <<<1, 64>>>(recvPktBuf.get(), gEnv->rank, 2U, kBurstPackets, errors.data());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  communicator->bootstrap()->barrier();

  int hostErrors = 0;
  MSCCLPP_CUDATHROW(cudaMemcpy(&hostErrors, errors.data(), sizeof(int), cudaMemcpyDeviceToHost));
  EXPECT_EQ(hostErrors, 0);
}

TEST(PortChannelOneToOneTest, IbDeviceNoAtomicPutUnpackPacketsLL8) {
  REQUIRE_GPUNETIO_SDK;
  if (gEnv->rank >= numRanksToUse) return;

  constexpr uint64_t kMaxPayloadBytes = 8 * 1024;
  constexpr uint64_t kGuardPadding = 64;
  constexpr uint64_t kExtraPacketSlots = 8;
  constexpr uint64_t kMaxPackets =
      mscclpp::BasePortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>::packetsForPayload<
          mscclpp::LL8Packet>(kMaxPayloadBytes) +
      kExtraPacketSlots;
  constexpr uint64_t kPktBufBytes = kMaxPackets * sizeof(mscclpp::LL8Packet);

  auto sendPktBuf = mscclpp::GpuBuffer<mscclpp::LL8Packet>(kMaxPackets).memory();
  auto recvPktBuf = mscclpp::GpuBuffer<mscclpp::LL8Packet>(kMaxPackets).memory();
  auto srcData = mscclpp::GpuBuffer<uint8_t>(kMaxPayloadBytes + kGuardPadding).memory();
  auto dstData = mscclpp::GpuBuffer<uint8_t>(kMaxPayloadBytes + kGuardPadding).memory();
  MSCCLPP_CUDATHROW(cudaMemset(sendPktBuf.get(), 0, kPktBufBytes));
  MSCCLPP_CUDATHROW(cudaMemset(recvPktBuf.get(), 0, kPktBufBytes));

  std::vector<TestPortChannel> portChannels;
  setupMeshConnections(portChannels, /*useCudaIpc=*/false, /*useIb=*/true, /*useEthernet=*/false, sendPktBuf.get(),
                       kPktBufBytes, recvPktBuf.get(), kPktBufBytes, IbMode::DeviceNoAtomic,
                       ReceiveVisibility::Explicit);
  ASSERT_EQ(portChannels.size(), 1);
  copyChannelToSymbol(portChannels[0], IbMode::DeviceNoAtomic);

  mscclpp::GpuBuffer<int> errors(1);
  MSCCLPP_CUDATHROW(cudaMemset(errors.data(), 0, sizeof(int)));

  uint32_t flag = 0xfffffffeU;
  constexpr int kIters = 5;
  for (uint64_t size : {33ULL, 0ULL, 1ULL, 3ULL, 5ULL, 13ULL, 8192ULL}) {
    for (uint32_t unaligned : {0U, 1U}) {
      kernelDeviceNoAtomicPacketRoundTrip<mscclpp::LL8Packet, true><<<1, 32>>>(
          srcData.get(), dstData.get(), recvPktBuf.get(), gEnv->rank, size, unaligned, flag, kIters, errors.data());
      MSCCLPP_CUDATHROW(cudaGetLastError());
      MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
      communicator->bootstrap()->barrier();
      for (int i = 0; i < kIters; ++i) {
        flag = mscclpp::BasePortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>::nextPacketFlag(flag);
      }

      kernelDeviceNoAtomicPacketRoundTrip<mscclpp::LL8Packet, false><<<1, 1>>>(
          srcData.get(), dstData.get(), recvPktBuf.get(), gEnv->rank, size, unaligned, flag, kIters, errors.data());
      MSCCLPP_CUDATHROW(cudaGetLastError());
      MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
      communicator->bootstrap()->barrier();
      for (int i = 0; i < kIters; ++i) {
        flag = mscclpp::BasePortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>::nextPacketFlag(flag);
      }
    }
  }

  // Also test LL8Packet header peek + putInlinePacket<LL8Packet>.
  kernelDeviceNoAtomicHeaderPeekAndInline<mscclpp::LL8Packet>
      <<<1, 32>>>(srcData.get(), dstData.get(), recvPktBuf.get(), gEnv->rank, flag, 4, errors.data());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  communicator->bootstrap()->barrier();

  int hostErrors = 0;
  MSCCLPP_CUDATHROW(cudaMemcpy(&hostErrors, errors.data(), sizeof(int), cudaMemcpyDeviceToHost));
  EXPECT_EQ(hostErrors, 0);
}
#endif

// Same-channel concurrent-flush kernel: N GPU threads on the same PortChannel each call
// putWithSignalAndFlush in lockstep. Stresses the FIFO-position-based wait target so that
// each caller waits on its own TriggerFlush rather than on a globally-incrementing counter
// that could be assigned out-of-order relative to the FIFO push order.
__constant__ ConstPortChannelStorage gSingleChanForConcurrentFlush;

template <mscclpp::PortChannelBackend Backend = mscclpp::PortChannelBackend::Host,
          Concurrency Mode = Concurrency::Device>
__global__ void kernelSameChanConcurrentFlush(int nIters) {
  auto chan = getPortChannel<Backend, Mode>(gSingleChanForConcurrentFlush);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = 0; i < nIters; i++) {
    // Each thread writes to a distinct slot (so puts don't overlap on remote side),
    // then concurrently flushes on the same channel.
    uint64_t offset = tid * sizeof(int);
    chan.putWithSignalAndFlush(offset, offset, sizeof(int));
    // Each thread waits for one signal from the remote rank's symmetric putWithSignalAndFlush.
    chan.wait();
  }
}

void PortChannelOneToOneTest::testSameChanConcurrentFlush(IbMode ibMode, Concurrency concurrency) {
  if (gEnv->rank >= numRanksToUse) return;
  // An Exclusive queue pair has no concurrent posters.
  ASSERT_TRUE(ibMode != IbMode::Device || concurrency != Concurrency::Exclusive);

  constexpr int nThreads = 4;
  std::vector<std::shared_ptr<int>> sendBuffs;
  std::vector<mscclpp::RegisteredMemory> localMems;
  std::vector<mscclpp::RegisteredMemory> remoteMems;
  std::vector<TestPortChannel> portChannels;
  setupMultiQpChannels(/*numQps=*/1, /*elemsPerChan=*/nThreads, ibMode, /*tagBase=*/700, sendBuffs, localMems,
                       remoteMems, portChannels);

  copyChannelToSymbol(portChannels[0], ibMode, gSingleChanForConcurrentFlush);

  proxyService->startProxy();
  auto kernel = kernelSameChanConcurrentFlush<>;
  if (ibMode == IbMode::Device) {
    kernel = (concurrency == Concurrency::Block) ? kernelSameChanConcurrentFlush<kDeviceBackend, Concurrency::Block>
                                                 : kernelSameChanConcurrentFlush<kDeviceBackend, Concurrency::Device>;
  }
  // Gpu mode spreads the issuers across blocks as well as threads.
  const dim3 grid = (ibMode == IbMode::Device && concurrency == Concurrency::Device) ? 2 : 1;
  const dim3 block = nThreads / grid.x;

  // Warm-up
  kernel<<<grid, block>>>(10);
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  communicator->bootstrap()->barrier();

  // Measure: a successful completion (no deadlock, no CQ error) validates that each
  // concurrent-flush caller waited on its own TriggerFlush (not someone else's earlier one).
  const int nIters = 500;
  mscclpp::Timer timer;
  kernel<<<grid, block>>>(nIters);
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  double elapsedUs = timer.elapsed();
  communicator->bootstrap()->barrier();

  if (communicator->bootstrap()->getRank() == 0) {
    double usPerIter = elapsedUs / nIters;
    ::mscclpp::test::reportPerfResult(std::to_string(nThreads) + " threads same-chan per-iter", usPerIter, "us");
  }

  proxyService->stopProxy();
  for (auto& m : localMems) registeredMemories.push_back(m);
  for (auto& m : remoteMems) registeredMemories.push_back(m);
}

TEST(PortChannelOneToOneTest, SameChanConcurrentFlushIbHostMode) {
  REQUIRE_IBVERBS;
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testSameChanConcurrentFlush(IbMode::Host);
}

void PortChannelFanInTest::SetUp() {
  CommunicatorTestBase::SetUp();
  proxyService = std::make_shared<mscclpp::ProxyService>();
}

void PortChannelFanInTest::TearDown() { CommunicatorTestBase::TearDown(); }

// Each rank other than 0 pushes nTries accumulates at rank 0's single counter.
template <mscclpp::PortChannelBackend Backend = mscclpp::PortChannelBackend::Host>
__global__ void kernelFanInAccumulate(int nTries) {
  auto portChan = getPortChannel<Backend>(gChannelOneToOneTestConstPortChans);
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (int i = 0; i < nTries; i++) {
    portChan.accumulate(0, kAccumulatePositive);
  }
  portChan.flush();
}

void PortChannelFanInTest::testFanIn(bool useIPC, bool useIb, bool useEthernet, IbMode ibMode) {
  const int worldSize = communicator->bootstrap()->getNranks();
  const int rank = communicator->bootstrap()->getRank();
  if (worldSize < 3) {
    SKIP_TEST() << "Fan-in test needs at least 3 ranks to have more than one writer.";
    return;
  }
  const int nTries = 200;

  auto buff = mscclpp::GpuBuffer<int64_t>(1);
  MSCCLPP_CUDATHROW(cudaMemset(buff.memory().get(), 0, sizeof(int64_t)));

  // Rank 0 is the target; every other rank connects to it.
  mscclpp::TransportFlags transport;
  if (useIPC) transport |= mscclpp::Transport::CudaIpc;
  if (useIb) transport |= ibTransport;
  if (useEthernet) transport |= mscclpp::Transport::Ethernet;

  mscclpp::EndpointConfig cfg;
  if (useIPC) {
    cfg.transport = mscclpp::Transport::CudaIpc;
  } else if (useIb) {
    cfg.transport = ibTransport;
    cfg.ib.gidIndex = std::stoi(gEnv->args["ib_gid_index"]);
    cfg.ib.mode = ibMode;
  } else {
    cfg.transport = mscclpp::Transport::Ethernet;
  }

  mscclpp::RegisteredMemory localMem = communicator->registerMemory(buff.memory().get(), sizeof(int64_t), transport);
  registeredMemories.push_back(localMem);

  std::vector<std::shared_future<mscclpp::Connection>> connFutures(worldSize);
  std::vector<std::shared_future<mscclpp::RegisteredMemory>> remoteMemFutures(worldSize);
  if (rank == 0) {
    for (int r = 1; r < worldSize; r++) {
      connFutures[r] = communicator->connect(cfg, r);
      communicator->sendMemory(localMem, r);
      remoteMemFutures[r] = communicator->recvMemory(r);
    }
  } else {
    connFutures[0] = communicator->connect(cfg, 0);
    communicator->sendMemory(localMem, 0);
    remoteMemFutures[0] = communicator->recvMemory(0);
  }

  std::vector<TestPortChannel> portChannels;
  if (rank == 0) {
    for (int r = 1; r < worldSize; r++) {
      auto sema = communicator->buildSemaphore(connFutures[r].get(), r).get();
      if (ibMode == IbMode::Device) {
        portChannels.emplace_back(mscclpp::PortChannel(std::make_shared<mscclpp::PortDevice2DeviceSemaphore>(sema),
                                                       remoteMemFutures[r].get(), localMem));
      } else {
        mscclpp::SemaphoreId cid = proxyService->addSemaphore(sema);
        portChannels.emplace_back(proxyService->portChannel(cid, proxyService->addMemory(remoteMemFutures[r].get()),
                                                            proxyService->addMemory(localMem)));
      }
      registeredMemories.push_back(remoteMemFutures[r].get());
    }
  } else {
    auto sema = communicator->buildSemaphore(connFutures[0].get(), 0).get();
    if (ibMode == IbMode::Device) {
      portChannels.emplace_back(mscclpp::PortChannel(std::make_shared<mscclpp::PortDevice2DeviceSemaphore>(sema),
                                                     remoteMemFutures[0].get(), localMem));
    } else {
      mscclpp::SemaphoreId cid = proxyService->addSemaphore(sema);
      portChannels.emplace_back(proxyService->portChannel(cid, proxyService->addMemory(remoteMemFutures[0].get()),
                                                          proxyService->addMemory(localMem)));
    }
    registeredMemories.push_back(remoteMemFutures[0].get());
  }

  proxyService->startProxy();

  if (rank != 0) {
    copyChannelToSymbol(portChannels[0], ibMode);
    auto kernel = (ibMode == IbMode::Device) ? kernelFanInAccumulate<mscclpp::PortChannelBackend::Device>
                                             : kernelFanInAccumulate<>;
    kernel<<<1, 1>>>(nTries);
    MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  }

  communicator->bootstrap()->barrier();

  if (rank == 0) {
    // EthernetConnection::flush() is a no-op, so wait up to one overall deadline for the receiver
    // to apply all updates. Temporary inactivity is not treated as completion.
    const int64_t expected = (int64_t)(worldSize - 1) * nTries * kAccumulatePositive;
    int64_t observed = 0;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    for (;;) {
      mscclpp::gpuMemcpy(reinterpret_cast<char*>(&observed), reinterpret_cast<char*>(buff.memory().get()),
                         sizeof(int64_t), cudaMemcpyDeviceToHost);
      if (observed == expected || std::chrono::steady_clock::now() >= deadline) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (observed != expected) {
      std::cout << "fan-in lost " << (expected - observed) / kAccumulatePositive << " of "
                << (int64_t)(worldSize - 1) * nTries << " accumulates" << std::endl;
    }
    EXPECT_EQ(observed, expected);
  }

  communicator->bootstrap()->barrier();
  proxyService->stopProxy();
  communicator->bootstrap()->barrier();
}

#if defined(__HIP_PLATFORM_AMD__)
// CudaIpc supports many writers on ROCm: the kernel is a real read-modify-write, so writers in
// separate processes do not lose updates.
TEST(PortChannelFanInTest, AccumulateCudaIpc) {
  requireCudaIpcRankZeroPeers(gEnv->worldSize - 1);
  testFanIn(true, false, false);
}
#endif  // defined(__HIP_PLATFORM_AMD__)

TEST(PortChannelFanInTest, AccumulateIb) {
  REQUIRE_IBVERBS;
  requireIbRdmaAtomics(ibTransport);
  REQUIRE_GDR_FOR_IB_MODE(IbMode::Host);
  testFanIn(false, true, false, IbMode::Host);
}

TEST(PortChannelFanInTest, AccumulateEthernet) { testFanIn(false, false, true); }

// GPUNetIO (IbMode::Device): the same PortChannel workflows with GPU threads posting RDMA work requests directly.
#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && !defined(MSCCLPP_GPUNETIO_SDK)
// GPUNetIO submits through BlueFlame, which requires Hopper or newer. Check every rank before any connection setup so
// that an unsupported rank cannot leave a supported peer waiting for its endpoint.
inline void requireGpuNetIoCapableGpus() {
  int localSupport = 0;
  try {
    int gpuId = 0;
    int major = 0;
    MSCCLPP_CUDATHROW(cudaGetDevice(&gpuId));
    MSCCLPP_CUDATHROW(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, gpuId));
    localSupport = major >= 9 ? 1 : 0;
  } catch (...) {
    // Treat a failed capability query as unsupported so that every rank still reaches the collective below.
  }
  int allSupport = 0;
  MPI_Allreduce(&localSupport, &allSupport, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!allSupport) {
    SKIP_TEST() << "GPUNetIO BlueFlame submission requires SM90 or newer on every rank";
  }
}

#define REQUIRE_GPUNETIO             \
  REQUIRE_IBVERBS;                   \
  requireIbRdmaAtomics(ibTransport); \
  requireGpuNetIoCapableGpus()
#elif defined(MSCCLPP_GPUNETIO_SDK)
#define REQUIRE_GPUNETIO SKIP_TEST() << "Atomic IbMode::Device tests require the default OSS GPUNetIO provider"
#else  // !defined(MSCCLPP_DEVICE_CUDA) || !defined(USE_IBVERBS)
#define REQUIRE_GPUNETIO SKIP_TEST() << "MSCCL++ was built without GPUNetIO (requires CUDA and InfiniBand)"
#endif  // !defined(MSCCLPP_DEVICE_CUDA) || !defined(USE_IBVERBS)

TEST(PortChannelOneToOneTest, PingPongIbDeviceMode) {
  REQUIRE_GPUNETIO;
  testPingPong(PingPongTestParams{
      .useIPC = false, .useIB = true, .useEthernet = false, .waitWithPoll = false, .ibMode = IbMode::Device});
}

TEST(PortChannelOneToOneTest, PingPongIbDeviceModeWithPoll) {
  REQUIRE_GPUNETIO;
  testPingPong(PingPongTestParams{
      .useIPC = false, .useIB = true, .useEthernet = false, .waitWithPoll = true, .ibMode = IbMode::Device});
}

TEST(PortChannelOneToOneTest, PingPongIbDeviceModeBlockConcurrency) {
  REQUIRE_GPUNETIO;
  testPingPong(PingPongTestParams{.useIPC = false,
                                  .useIB = true,
                                  .useEthernet = false,
                                  .waitWithPoll = false,
                                  .ibMode = IbMode::Device,
                                  .concurrency = Concurrency::Block});
}

TEST(PortChannelOneToOneTest, PingPongIbDeviceModeDeviceConcurrency) {
  REQUIRE_GPUNETIO;
  testPingPong(PingPongTestParams{.useIPC = false,
                                  .useIB = true,
                                  .useEthernet = false,
                                  .waitWithPoll = false,
                                  .ibMode = IbMode::Device,
                                  .concurrency = Concurrency::Device});
}

TEST(PortChannelOneToOneTest, PingPongIbDeviceModeWithPollBlockConcurrency) {
  REQUIRE_GPUNETIO;
  testPingPong(PingPongTestParams{.useIPC = false,
                                  .useIB = true,
                                  .useEthernet = false,
                                  .waitWithPoll = true,
                                  .ibMode = IbMode::Device,
                                  .concurrency = Concurrency::Block});
}

TEST(PortChannelOneToOneTest, PingPongIbDeviceModeWithPollDeviceConcurrency) {
  REQUIRE_GPUNETIO;
  testPingPong(PingPongTestParams{.useIPC = false,
                                  .useIB = true,
                                  .useEthernet = false,
                                  .waitWithPoll = true,
                                  .ibMode = IbMode::Device,
                                  .concurrency = Concurrency::Device});
}

TEST(PortChannelOneToOneTest, PacketPingPongIbDeviceMode) {
  REQUIRE_GPUNETIO;
  testPacketPingPong(true, IbMode::Device);
}

TEST(PortChannelOneToOneTest, PacketPingPongIbDeviceModeBlockConcurrency) {
  REQUIRE_GPUNETIO;
  testPacketPingPong(true, IbMode::Device, Concurrency::Block);
}

TEST(PortChannelOneToOneTest, PacketPingPongIbDeviceModeDeviceConcurrency) {
  REQUIRE_GPUNETIO;
  testPacketPingPong(true, IbMode::Device, Concurrency::Device);
}

TEST(PortChannelOneToOneTest, AccumulateIbDeviceMode) {
  REQUIRE_GPUNETIO;
  testAccumulate(false, true, false, IbMode::Device);
}

TEST(PortChannelOneToOneTest, AccumulateIbDeviceModeBlockConcurrency) {
  REQUIRE_GPUNETIO;
  testAccumulate(false, true, false, IbMode::Device, Concurrency::Block);
}

TEST(PortChannelOneToOneTest, AccumulateIbDeviceModeDeviceConcurrency) {
  REQUIRE_GPUNETIO;
  testAccumulate(false, true, false, IbMode::Device, Concurrency::Device);
}

TEST(PortChannelOneToOneTest, SameChanConcurrentFlushIbDeviceModeBlockConcurrency) {
  REQUIRE_GPUNETIO;
  testSameChanConcurrentFlush(IbMode::Device, Concurrency::Block);
}

TEST(PortChannelOneToOneTest, SameChanConcurrentFlushIbDeviceModeDeviceConcurrency) {
  REQUIRE_GPUNETIO;
  testSameChanConcurrentFlush(IbMode::Device, Concurrency::Device);
}

TEST(PortChannelOneToOneTest, HostAccumulateIbDeviceModeRejected) {
  REQUIRE_GPUNETIO;
  testAccumulateRejected(ibTransport, IbMode::Device, /*tag=*/79, "GPU-initiated", /*checkHugeOffset=*/false);
}

#if defined(MSCCLPP_DEVICE_CUDA)
// Buffer layout of the putWithAccumulate test: two payload ints, then one flag word per (run, rank).
static constexpr int kPutWithAccumulateFlagInts = 2;
static constexpr int kPutWithAccumulateRuns = 3;
static constexpr int kPutWithAccumulateElems =
    kPutWithAccumulateFlagInts + 2 * kPutWithAccumulateRuns * sizeof(uint64_t) / sizeof(int);

// Each rank adds to its own flag word in the peer with putWithAccumulate and a standalone accumulate. The peer checks
// that every addition is counted and that the payload is no older than the flag.
template <bool BlueFlame,
          uint32_t MaxExclusiveThreadsPerBlock = mscclpp::DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
__global__ void kernelGpuNetIoPutWithAccumulate(int* buff, int rank, int run, int nIters, int* ret) {
  if (threadIdx.x != 0) return;
  constexpr auto kExclusive = Concurrency::Exclusive;
  auto chan = gMultiQpDevicePortChans[0];
  if constexpr (!BlueFlame) chan.device_.blueFlameLimit = 0;
  const int peer = 1 - rank;
  auto* flags = reinterpret_cast<uint64_t*>(buff + kPutWithAccumulateFlagInts);
  const uint64_t flagOffset = kPutWithAccumulateFlagInts * sizeof(int) + (2 * run + rank) * sizeof(uint64_t);
  volatile int* payload = buff;
  for (int i = 1; i <= nIters; ++i) {
    payload[rank] = (rank + 1) * 1000000 + run * 10000 + i;
    chan.putWithAccumulate<kExclusive, MaxExclusiveThreadsPerBlock>(rank * sizeof(int), rank * sizeof(int), sizeof(int),
                                                                    flagOffset, 2);
    chan.accumulate<kExclusive, MaxExclusiveThreadsPerBlock>(flagOffset, 1);
    while (mscclpp::atomicLoad<uint64_t, mscclpp::scopeSystem>(flags + 2 * run + peer, mscclpp::memoryOrderAcquire) <
           3ULL * i) {
    }
    if (payload[peer] < (peer + 1) * 1000000 + run * 10000 + i) *ret = 1;
  }
  if (mscclpp::atomicLoad<uint64_t, mscclpp::scopeSystem>(flags + 2 * run + peer, mscclpp::memoryOrderAcquire) !=
      3ULL * nIters) {
    *ret = 1;
  }
  chan.flush<kExclusive>();
}
#endif  // defined(MSCCLPP_DEVICE_CUDA)

TEST(PortChannelOneToOneTest, PutWithAccumulateIbDeviceMode) {
  REQUIRE_GPUNETIO;
#if defined(MSCCLPP_DEVICE_CUDA)
  if (gEnv->rank >= numRanksToUse) return;

  const int rank = communicator->bootstrap()->getRank();
  std::vector<std::shared_ptr<int>> buffs;
  std::vector<mscclpp::RegisteredMemory> localMems;
  std::vector<mscclpp::RegisteredMemory> remoteMems;
  std::vector<TestPortChannel> portChannels;
  setupMultiQpChannels(/*numQps=*/1, kPutWithAccumulateElems, IbMode::Device, /*tagBase=*/960, buffs, localMems,
                       remoteMems, portChannels);
  copyMultiQpChannelsToSymbol(portChannels, IbMode::Device);
  MSCCLPP_CUDATHROW(cudaMemset(buffs[0].get(), 0, kPutWithAccumulateElems * sizeof(int)));
  auto ret = mscclpp::detail::gpuCallocHostShared<int>();
  *ret = 0;
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  communicator->bootstrap()->barrier();

  cudaFuncAttributes attrSlots8{};
  cudaFuncAttributes attrSlots0{};
  MSCCLPP_CUDATHROW(cudaFuncGetAttributes(&attrSlots8, kernelGpuNetIoPutWithAccumulate<true, 8>));
  MSCCLPP_CUDATHROW(cudaFuncGetAttributes(&attrSlots0, kernelGpuNetIoPutWithAccumulate<true, 0>));
  EXPECT_EQ(attrSlots8.sharedSizeBytes, 8 * sizeof(mscclpp::detail::GpuNetIoWqeSlot));
  EXPECT_EQ(attrSlots0.sharedSizeBytes, 0u);

  kernelGpuNetIoPutWithAccumulate<true, 8><<<1, 32>>>(buffs[0].get(), rank, 0, 256, ret.get());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  communicator->bootstrap()->barrier();
  kernelGpuNetIoPutWithAccumulate<false><<<1, 32>>>(buffs[0].get(), rank, 1, 256, ret.get());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  communicator->bootstrap()->barrier();
  kernelGpuNetIoPutWithAccumulate<true, 0><<<1, 32>>>(buffs[0].get(), rank, 2, 256, ret.get());
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  EXPECT_EQ(*ret, 0);

  communicator->bootstrap()->barrier();
  for (auto& m : localMems) registeredMemories.push_back(m);
  for (auto& m : remoteMems) registeredMemories.push_back(m);
#endif  // defined(MSCCLPP_DEVICE_CUDA)
}

PERF_TEST(PortChannelOneToOneTest, PingPongPerfIbDeviceMode) {
  REQUIRE_GPUNETIO;
  testPingPongPerf(PingPongTestParams{
      .useIPC = false, .useIB = true, .useEthernet = false, .waitWithPoll = false, .ibMode = IbMode::Device});
}

PERF_TEST(PortChannelOneToOneTest, PingPongPerfIbDeviceModeBlockConcurrency) {
  REQUIRE_GPUNETIO;
  testPingPongPerf(PingPongTestParams{.useIPC = false,
                                      .useIB = true,
                                      .useEthernet = false,
                                      .waitWithPoll = false,
                                      .ibMode = IbMode::Device,
                                      .concurrency = Concurrency::Block});
}

PERF_TEST(PortChannelOneToOneTest, PingPongPerfIbDeviceModeDeviceConcurrency) {
  REQUIRE_GPUNETIO;
  testPingPongPerf(PingPongTestParams{.useIPC = false,
                                      .useIB = true,
                                      .useEthernet = false,
                                      .waitWithPoll = false,
                                      .ibMode = IbMode::Device,
                                      .concurrency = Concurrency::Device});
}

PERF_TEST(PortChannelOneToOneTest, PacketPingPongPerfIbDeviceMode) {
  REQUIRE_GPUNETIO;
  testPacketPingPongPerf(true, IbMode::Device);
}

PERF_TEST(PortChannelOneToOneTest, PacketPingPongPerfIbDeviceModeBlockConcurrency) {
  REQUIRE_GPUNETIO;
  testPacketPingPongPerf(true, IbMode::Device, Concurrency::Block);
}

PERF_TEST(PortChannelOneToOneTest, PacketPingPongPerfIbDeviceModeDeviceConcurrency) {
  REQUIRE_GPUNETIO;
  testPacketPingPongPerf(true, IbMode::Device, Concurrency::Device);
}

PERF_TEST(PortChannelOneToOneTest, BandwidthIbDeviceMode) {
  REQUIRE_GPUNETIO;
  testBandwidth(PingPongTestParams{
      .useIPC = false, .useIB = true, .useEthernet = false, .waitWithPoll = false, .ibMode = IbMode::Device});
}

PERF_TEST(PortChannelOneToOneTest, SingleQpBandwidthIbDeviceMode) {
  REQUIRE_GPUNETIO;
  testMultiQpBandwidth(IbMode::Device, /*numQps=*/1);
}

PERF_TEST(PortChannelOneToOneTest, MultiQpBandwidthIbDeviceMode) {
  REQUIRE_GPUNETIO;
  testMultiQpBandwidth(IbMode::Device, /*numQps=*/4);
}

PERF_TEST(PortChannelOneToOneTest, MultiQpBandwidthIbDeviceModeBlockConcurrency) {
  REQUIRE_GPUNETIO;
  testMultiQpBandwidth(IbMode::Device, /*numQps=*/4, Concurrency::Block, /*threadsPerQp=*/2);
}

PERF_TEST(PortChannelOneToOneTest, MultiQpBandwidthIbDeviceModeDeviceConcurrency) {
  REQUIRE_GPUNETIO;
  testMultiQpBandwidth(IbMode::Device, /*numQps=*/4, Concurrency::Device, /*threadsPerQp=*/2);
}

PERF_TEST(PortChannelOneToOneTest, MultiQpFlushStressIbDeviceMode) {
  REQUIRE_GPUNETIO;
  testMultiQpFlushStress(IbMode::Device, /*numQps=*/4);
}

PERF_TEST(PortChannelOneToOneTest, MultiQpFlushStressIbDeviceModeBlockConcurrency) {
  REQUIRE_GPUNETIO;
  testMultiQpFlushStress(IbMode::Device, /*numQps=*/4, Concurrency::Block, /*threadsPerQp=*/2);
}

PERF_TEST(PortChannelOneToOneTest, MultiQpFlushStressIbDeviceModeDeviceConcurrency) {
  REQUIRE_GPUNETIO;
  testMultiQpFlushStress(IbMode::Device, /*numQps=*/4, Concurrency::Device, /*threadsPerQp=*/2);
}

TEST(PortChannelFanInTest, AccumulateIbDeviceMode) {
  REQUIRE_GPUNETIO;
  testFanIn(false, true, false, IbMode::Device);
}
