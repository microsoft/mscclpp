// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cuda/atomic>
#include <memory>
#include <mscclpp/core.hpp>
#include <mscclpp/port_channel.hpp>
#include <mscclpp/semaphore.hpp>
#include <utility>

#include "framework.hpp"

namespace {
using Channel = mscclpp::PortChannel;
constexpr auto deviceBackend = mscclpp::PortChannelBackend::Device;
using Handle = Channel::DeviceHandle<deviceBackend>;
constexpr auto exclusive = Handle::Concurrency::Exclusive;
constexpr size_t regionBytes = 1024 * 1024 + 8192;
constexpr size_t payloadOffset = 512;
constexpr size_t counterOffset = 4096;
constexpr uint32_t largeWindowSize = 8;
constexpr size_t largeRegionBytes = largeWindowSize * (1024 * 1024 + 128) + 1024;

void mpiCheck(int status) {
  if (status != MPI_SUCCESS) throw std::runtime_error("Public SDK test MPI operation failed");
}

std::vector<char> exchange(const std::vector<char>& local) {
  const int peer = 1 - mscclpp::test::utils::getMPIRank();
  int bytes = static_cast<int>(local.size()), remoteBytes = 0;
  mpiCheck(MPI_Sendrecv(&bytes, 1, MPI_INT, peer, 700, &remoteBytes, 1, MPI_INT, peer, 700, MPI_COMM_WORLD,
                        MPI_STATUS_IGNORE));
  if (remoteBytes <= 0 || remoteBytes > 16384) throw std::runtime_error("Invalid public metadata size");
  std::vector<char> remote(remoteBytes);
  mpiCheck(MPI_Sendrecv(local.data(), bytes, MPI_BYTE, peer, 701, remote.data(), remoteBytes, MPI_BYTE, peer, 701,
                        MPI_COMM_WORLD, MPI_STATUS_IGNORE));
  return remote;
}

std::shared_ptr<void> allocate(size_t bytes = 2 * 1024 * 1024) {
  void* pointer = nullptr;
  CUDA_CHECK(cudaMalloc(&pointer, bytes));
  return std::shared_ptr<void>(pointer, [](void* value) {
    const auto status = cudaFree(value);
    if (status != cudaSuccess) {
      std::cerr << "Public SDK allocation cleanup: " << cudaGetErrorString(status) << "\n";
      std::terminate();
    }
  });
}

struct Fixture {
  std::shared_ptr<mscclpp::Context> context;
  std::shared_ptr<void> sourceOwner;
  std::shared_ptr<void> destinationOwner;
  unsigned char* source = static_cast<unsigned char*>(sourceOwner.get()) + 512;
  unsigned char* destination = static_cast<unsigned char*>(destinationOwner.get()) + 65504;
  mscclpp::RegisteredMemory sourceMemory;
  mscclpp::RegisteredMemory destinationMemory;
  mscclpp::Connection connection;
  std::shared_ptr<mscclpp::PortDevice2DeviceSemaphore> semaphore;
  std::unique_ptr<Channel> channel;
  Handle handle;

  explicit Fixture(size_t bytes = regionBytes,
                   std::shared_ptr<mscclpp::Context> sharedContext = mscclpp::Context::create())
      : context(std::move(sharedContext)),
        sourceOwner(allocate(std::max(size_t{2 * 1024 * 1024}, bytes + 2 * 65536))),
        destinationOwner(allocate(std::max(size_t{2 * 1024 * 1024}, bytes + 2 * 65536))) {
    const char* hca = std::getenv("MSCCLPP_DOCA_HCA");
    if (!hca || !*hca) throw std::runtime_error("Specify the exact qualified MSCCLPP_DOCA_HCA");
    const char* selected = std::getenv("MSCCLPP_HCA_DEVICES");
    if (!selected || std::strcmp(selected, hca) != 0)
      throw std::runtime_error("MSCCLPP_HCA_DEVICES must select only the exact qualified HCA");
    mscclpp::EndpointConfig config;
    config.transport = mscclpp::Transport::IB0;
    config.device = {mscclpp::DeviceType::GPU, 0};
    config.ib.mode = mscclpp::EndpointConfig::Ib::Mode::DocaMrc;
    config.ib.port = 1;
    config.ib.gidIndex = 3;
    auto local = context->createEndpoint(config);
    auto remote = mscclpp::Endpoint::deserialize(exchange(local.serialize()));
    connection = context->connect(local, remote);
    sourceMemory = context->registerMemory(source, bytes, config.transport);
    destinationMemory = context->registerMemory(destination, bytes, config.transport);
    auto remoteMemory = mscclpp::RegisteredMemory::deserialize(exchange(destinationMemory.serialize()));
    mscclpp::SemaphoreStub localStub(connection);
    auto remoteStub = mscclpp::SemaphoreStub::deserialize(exchange(localStub.serialize()));
    semaphore = std::make_shared<mscclpp::PortDevice2DeviceSemaphore>(mscclpp::Semaphore(localStub, remoteStub));
    channel = std::make_unique<Channel>(semaphore, remoteMemory, sourceMemory);
  }
};

__device__ unsigned char pattern(uint64_t sequence, size_t index, int sender) {
  return static_cast<unsigned char>((sequence * 31 + index * 13 + sender * 97) ^ (index >> 7));
}

__device__ void validate(const volatile unsigned char* buffer, size_t offset, size_t bytes, uint64_t sequence,
                         int sender, int* result) {
  for (size_t index = 0; index < bytes; ++index) {
    if (buffer[offset + index] != pattern(sequence, index, sender)) atomicExch(result, 1);
  }
  for (size_t index = 0; index < 16; ++index) {
    if (buffer[offset - 16 + index] != 0xa5 || buffer[offset + bytes + index] != 0xa5) atomicExch(result, 2);
  }
}

__global__ void payload(Handle channel, unsigned char* source, unsigned char* destination, size_t bytes, int rank,
                        int sender, uint64_t expected, int* result) {
  if (threadIdx.x == 32 && rank != sender) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system> token(*channel.semaphore_.inboundToken);
    const uint64_t start = mscclpp::detail::doca_rcx::timeNs();
    while (token.load(cuda::memory_order_acquire) < expected) {
      if (mscclpp::detail::doca_rcx::timeNs() - start >= channel.device_.timeoutNs) {
        atomicExch(result, 3);
        return;
      }
      __nanosleep(64);
    }
    validate(destination, payloadOffset, bytes, bytes, sender, result);
    return;
  }
  if (threadIdx.x != 0) return;
  if (rank == sender) {
    for (size_t index = 0; index < bytes; ++index) source[payloadOffset + index] = pattern(bytes, index, sender);
    channel.putWithSignalAndFlush<exclusive>(payloadOffset, payloadOffset, bytes);
    for (size_t index = 0; index < bytes; ++index) source[payloadOffset + index] = 0xee;
    channel.wait();
  } else {
    channel.wait();
    validate(destination, payloadOffset, bytes, bytes, sender, result);
    channel.signal<exclusive>();
  }
  channel.flush<exclusive>();
}

__global__ void window(Handle channel, unsigned char* source, unsigned char* destination, int rank, int sender,
                       uint32_t count, uint32_t capacity, int* result) {
  for (uint32_t first = 0; first < count; first += capacity) {
    const uint32_t batch = count - first < capacity ? count - first : capacity;
    if (rank == sender) {
      for (uint32_t slot = 0; slot < batch; ++slot) {
        const size_t offset = 64 + slot * 128;
        for (size_t byte = 0; byte < 64; ++byte) source[offset + byte] = pattern(first + slot + 1, byte, sender);
        channel.putWithSignal<exclusive>(offset, offset, 64);
      }
      channel.flush<exclusive>();
      for (uint32_t slot = 0; slot < batch; ++slot) {
        for (size_t byte = 0; byte < 64; ++byte) source[64 + slot * 128 + byte] = 0xee;
      }
      channel.wait();
    } else {
      for (uint32_t slot = 0; slot < batch; ++slot) {
        channel.wait();
        validate(destination, 64 + slot * 128, 64, first + slot + 1, sender, result);
      }
      channel.signal<exclusive>();
    }
    channel.flush<exclusive>();
  }
}

__global__ void accumulation(Handle channel, unsigned char* source, unsigned char* destination, int rank, int sender,
                             int* result) {
  const int64_t deltas[]{0, 1, (int64_t{1} << 32) + 7, -1, -(int64_t{1} << 32), -32};
  uint64_t expected = 10;
  for (uint32_t iteration = 0; iteration < 6; ++iteration) {
    expected += static_cast<uint64_t>(deltas[iteration]);
    if (rank == sender) {
      for (size_t byte = 0; byte < 64; ++byte) source[payloadOffset + byte] = pattern(iteration, byte, sender);
      channel.putWithAccumulate<exclusive>(payloadOffset, payloadOffset, 64, counterOffset, deltas[iteration]);
      channel.signal<exclusive>();
      channel.flush<exclusive>();
      for (size_t byte = 0; byte < 64; ++byte) source[payloadOffset + byte] = 0xee;
      channel.wait();
    } else {
      channel.wait();
      cuda::atomic_ref<uint64_t, cuda::thread_scope_system> value(
          *reinterpret_cast<uint64_t*>(destination + counterOffset));
      if (value.load(cuda::memory_order_acquire) != expected) atomicExch(result, 4);
      validate(destination, payloadOffset, 64, iteration, sender, result);
      channel.signal<exclusive>();
    }
    channel.flush<exclusive>();
  }
}

__global__ void largeWindow(Handle channel, unsigned char* source, unsigned char* destination, size_t bytes,
                            uint32_t count, int rank, int sender, int* result) {
  for (uint32_t first = 0; first < count; first += largeWindowSize) {
    if (rank == sender) {
      for (size_t index = threadIdx.x; index < largeWindowSize * bytes; index += blockDim.x) {
        const uint32_t slot = static_cast<uint32_t>(index / bytes);
        const size_t byte = index % bytes;
        source[payloadOffset + slot * (bytes + 128) + byte] = pattern(first + slot + 1, byte, sender);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      if (rank == sender) {
        for (uint32_t slot = 0; slot < largeWindowSize; ++slot)
          channel.putWithSignal<exclusive>(payloadOffset + slot * (bytes + 128), bytes);
        channel.flush<exclusive>(-1);
      } else {
        for (uint32_t slot = 0; slot < largeWindowSize; ++slot) channel.wait(-1);
      }
    }
    __syncthreads();
    for (size_t index = threadIdx.x; index < largeWindowSize * bytes; index += blockDim.x) {
      const uint32_t slot = static_cast<uint32_t>(index / bytes);
      const size_t byte = index % bytes;
      const size_t offset = payloadOffset + slot * (bytes + 128) + byte;
      if (rank == sender) {
        source[offset] = 0xee;
      } else if (static_cast<volatile unsigned char*>(destination)[offset] != pattern(first + slot + 1, byte, sender)) {
        atomicExch(result, 1);
      }
    }
    if (rank != sender) {
      for (uint32_t index = threadIdx.x; index < largeWindowSize * 32; index += blockDim.x) {
        const uint32_t slot = index / 32, byte = index % 32;
        const size_t base = payloadOffset + slot * (bytes + 128);
        const size_t offset = byte < 16 ? base - 16 + byte : base + bytes + byte - 16;
        if (static_cast<volatile unsigned char*>(destination)[offset] != 0xa5) atomicExch(result, 2);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      if (rank == sender)
        channel.wait(-1);
      else
        channel.signal<exclusive>();
      channel.flush<exclusive>(-1);
    }
    __syncthreads();
  }
}

void checkGpu(cudaError_t status) {
  if (status != cudaSuccess) {
    std::cerr << "Public SDK GPU failure: " << cudaGetErrorString(status) << "\n";
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::terminate();
  }
}

void runPublic(int kind) {
  ASSERT_EQ(mscclpp::test::utils::getMPISize(), 2);
  CUDA_CHECK(cudaSetDevice(0));
  const size_t registeredBytes = kind == 3 ? largeRegionBytes : regionBytes;
  Fixture fixture(registeredBytes);
  fixture.handle = fixture.channel->deviceHandle<deviceBackend>();
  auto resultsOwner = allocate();
  auto* result = static_cast<int*>(resultsOwner.get());
  try {
    checkGpu(cudaMemset(result, 0, sizeof(int)));
    if (kind == 2) {
      const uint64_t seed = (uint64_t{1} << 32) - 2;
      checkGpu(cudaMemcpy(fixture.handle.semaphore_.inboundToken, &seed, sizeof(seed), cudaMemcpyHostToDevice));
      checkGpu(cudaMemcpy(fixture.handle.semaphore_.expectedInboundToken, &seed, sizeof(seed), cudaMemcpyHostToDevice));
    }
    const int rank = mscclpp::test::utils::getMPIRank();
    const size_t sizes[]{1, 64, 4096, 1024 * 1024};
    const size_t largeSizes[]{65536, 1024 * 1024};
    uint64_t expectedCommands = 0, expectedReceivedCommands = 0;
    for (int sender = 0; sender < 2; ++sender) {
      const int cases = kind == 0 ? 4 : ((kind == 1 || kind == 3) ? 2 : 1);
      for (int iteration = 0; iteration < cases; ++iteration) {
        checkGpu(cudaMemset(fixture.destination, 0xa5, registeredBytes));
        const uint64_t initial = 10;
        if (kind == 2)
          checkGpu(cudaMemcpy(fixture.destination + counterOffset, &initial, sizeof(initial), cudaMemcpyHostToDevice));
        uint64_t expected = 0;
        checkGpu(cudaMemcpy(&expected, fixture.handle.semaphore_.expectedInboundToken, sizeof(expected),
                            cudaMemcpyDeviceToHost));
        mpiCheck(MPI_Barrier(MPI_COMM_WORLD));
        if (kind == 0) {
          payload<<<1, 64>>>(fixture.handle, fixture.source, fixture.destination, sizes[iteration], rank, sender,
                             expected + 1, result);
        } else if (kind == 1) {
          window<<<1, 1>>>(fixture.handle, fixture.source, fixture.destination, rank, sender,
                           iteration == 0 ? 65541 : 197, iteration == 0 ? 8 : 64, result);
        } else if (kind == 2) {
          accumulation<<<1, 1>>>(fixture.handle, fixture.source, fixture.destination, rank, sender, result);
        } else {
          const uint32_t count = iteration == 0 ? 128 : 1024;
          largeWindow<<<1, 256>>>(fixture.handle, fixture.source, fixture.destination, largeSizes[iteration], count,
                                  rank, sender, result);
          expectedCommands += rank == sender ? count : count / largeWindowSize;
          expectedReceivedCommands += rank != sender ? count : count / largeWindowSize;
        }
        checkGpu(cudaGetLastError());
        checkGpu(cudaDeviceSynchronize());
        int actual = 0;
        checkGpu(cudaMemcpy(&actual, result, sizeof(actual), cudaMemcpyDeviceToHost));
        if (actual) {
          std::cerr << "Public SDK payload/counter validation failed: " << actual << "\n";
          MPI_Abort(MPI_COMM_WORLD, 1);
          std::terminate();
        }
        mpiCheck(MPI_Barrier(MPI_COMM_WORLD));
        mscclpp::detail::DocaRcxProgress progress{};
        mscclpp::detail::DocaRcxControlState control{};
        checkGpu(
            cudaMemcpy(&progress, fixture.handle.device_.primitive.progress, sizeof(progress), cudaMemcpyDeviceToHost));
        checkGpu(cudaMemcpy(&control, fixture.handle.device_.control, sizeof(control), cudaMemcpyDeviceToHost));
        ASSERT_EQ(progress.error, 0);
        ASSERT_EQ(progress.completed, progress.posted);
        ASSERT_EQ(control.acknowledged, control.transmitted);
        if (kind == 1 && rank == sender) ASSERT_GT(progress.posted, uint64_t{65536});
        if (kind == 3) {
          ASSERT_EQ(control.transmitted, expectedCommands);
          ASSERT_EQ(control.received, expectedReceivedCommands);
        }
        std::cout << "SDK_PUBLIC_CHANNEL_VALIDATED rank=" << rank << " kind=" << kind << " sender=" << sender
                  << " bytes=" << (kind == 0 ? sizes[iteration] : (kind == 3 ? largeSizes[iteration] : 64))
                  << " posted=" << progress.posted << " received=" << progress.received
                  << " commands=" << control.transmitted << " command_acks=" << control.acknowledged << "\n";
      }
    }
    if (kind == 2) {
      uint64_t token = 0;
      checkGpu(cudaMemcpy(&token, fixture.handle.semaphore_.inboundToken, sizeof(token), cudaMemcpyDeviceToHost));
      ASSERT_GT(token, uint64_t{1} << 32);
    }
    // Handle publication freezes its target whitelist; do not replace it while a kernel could retain the old table.
    auto additional =
        fixture.context->registerMemory(fixture.source + registeredBytes, 64, fixture.connection.transport());
    bool rejected = false;
    try {
      fixture.channel->deviceHandle<deviceBackend>();
    } catch (const mscclpp::Error&) {
      rejected = true;
    }
    ASSERT_TRUE(rejected);
    mpiCheck(MPI_Barrier(MPI_COMM_WORLD));
  } catch (const std::exception& error) {
    std::cerr << "Public SDK test failed with owners retained: " << error.what() << "\n";
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::terminate();
  }
}

void runDeferredPublication() {
  ASSERT_EQ(mscclpp::test::utils::getMPISize(), 2);
  CUDA_CHECK(cudaSetDevice(0));
  Fixture first;
  Fixture second(regionBytes, first.context);
  first.handle = first.channel->deviceHandle<deviceBackend>();
  second.handle = second.channel->deviceHandle<deviceBackend>();
  auto resultsOwner = allocate();
  auto* result = static_cast<int*>(resultsOwner.get());
  try {
    checkGpu(cudaMemset(result, 0, sizeof(int)));
    const int rank = mscclpp::test::utils::getMPIRank();
    for (auto* fixture : {&first, &second}) {
      checkGpu(cudaMemset(fixture->destination, 0xa5, regionBytes));
      for (int sender = 0; sender < 2; ++sender) {
        uint64_t expected = 0;
        checkGpu(cudaMemcpy(&expected, fixture->handle.semaphore_.expectedInboundToken, sizeof(expected),
                            cudaMemcpyDeviceToHost));
        mpiCheck(MPI_Barrier(MPI_COMM_WORLD));
        payload<<<1, 64>>>(fixture->handle, fixture->source, fixture->destination, 64, rank, sender, expected + 1,
                           result);
        checkGpu(cudaGetLastError());
        checkGpu(cudaDeviceSynchronize());
        int actual = 0;
        checkGpu(cudaMemcpy(&actual, result, sizeof(actual), cudaMemcpyDeviceToHost));
        if (actual) {
          std::cerr << "Deferred SDK publication payload validation failed: " << actual << "\n";
          MPI_Abort(MPI_COMM_WORLD, 1);
          std::terminate();
        }
        mpiCheck(MPI_Barrier(MPI_COMM_WORLD));
      }
    }
  } catch (const std::exception& error) {
    std::cerr << "Deferred SDK publication test failed with owners retained: " << error.what() << "\n";
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::terminate();
  }
}

void scoped(int kind) {
  try {
    if (kind == 4)
      runDeferredPublication();
    else
      runPublic(kind);
  } catch (const std::exception& error) {
    std::cerr << "Public SDK setup failed: " << error.what() << "\n";
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::terminate();
  }
}
}  // namespace

TEST(DocaMrcPortChannelTest, PutSignalWaitAndSourceReuse) { scoped(0); }
TEST(DocaMrcPortChannelTest, WindowAndQueueWrap) { scoped(1); }
TEST(DocaMrcPortChannelTest, FullWidthSignalAndSignedAccumulation) { scoped(2); }
TEST(DocaMrcPortChannelTest, LargeWindowDmaVisibility) { scoped(3); }
TEST(DocaMrcPortChannelTest, DeferredHandlePublicationAcrossChannels) { scoped(4); }

int main(int argc, char* argv[]) {
  const int result = RUN_ALL_TESTS();
  mscclpp::test::utils::cleanupMPI();
  return result;
}
