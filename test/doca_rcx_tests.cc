// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <infiniband/verbs.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mscclpp/gpu_utils.hpp>
#include <string>
#include <vector>

#include "doca_rcx.hpp"
#include "doca_rcx_test_kernels.hpp"
#include "framework.hpp"

namespace {

void checkIb(int result, const char* operation) {
  if (result != 0) throw std::runtime_error(std::string(operation) + " failed");
}

void closeContext(ibv_context* context) {
  if (ibv_close_device(context) != 0) {
    std::cerr << "ibv_close_device failed\n";
    std::terminate();
  }
}

void closePd(ibv_pd* pd) {
  if (ibv_dealloc_pd(pd) != 0) {
    std::cerr << "ibv_dealloc_pd failed\n";
    std::terminate();
  }
}

template <typename F>
void requireThrows(F operation) {
  try {
    operation();
  } catch (const mscclpp::Error& error) {
    ASSERT_EQ(error.getErrorCode(), mscclpp::ErrorCode::InvalidUsage);
    return;
  }
  throw std::runtime_error("Expected resource-state rejection was not reported");
}

template <typename F>
void withCallerResources(F exercise) {
  const char* hca = std::getenv("MSCCLPP_DOCA_HCA");
  if (!hca || !*hca) throw std::runtime_error("Set MSCCLPP_DOCA_HCA to the exact reserved participant HCA");
  int count = 0;
  std::unique_ptr<ibv_device*, decltype(&ibv_free_device_list)> devices(ibv_get_device_list(&count),
                                                                        ibv_free_device_list);
  if (!devices) throw std::runtime_error("ibv_get_device_list failed");
  ibv_device* selected = nullptr;
  for (int i = 0; i < count; ++i) {
    if (std::strcmp(ibv_get_device_name(devices.get()[i]), hca) == 0) selected = devices.get()[i];
  }
  if (!selected) throw std::runtime_error("Requested HCA was not found");
  std::unique_ptr<ibv_context, decltype(&closeContext)> context(ibv_open_device(selected), closeContext);
  if (!context) throw std::runtime_error("ibv_open_device failed");
  std::unique_ptr<ibv_pd, decltype(&closePd)> pd(ibv_alloc_pd(context.get()), closePd);
  if (!pd) throw std::runtime_error("ibv_alloc_pd failed");
  CUDA_CHECK(cudaSetDevice(0));
  exercise(pd.get());
  ibv_device_attr attributes{};
  checkIb(ibv_query_device(context.get(), &attributes), "caller context query after SDK teardown");
  uint32_t word = 0;
  ibv_mr* mr = ibv_reg_mr(pd.get(), &word, sizeof(word), IBV_ACCESS_LOCAL_WRITE);
  if (!mr) throw std::runtime_error("Caller PD is not usable after SDK teardown");
  checkIb(ibv_dereg_mr(mr), "caller MR release");
  std::cout << "SDK_RCX_CALLER_RESOURCES_PRESERVED rank=" << mscclpp::test::utils::getMPIRank() << "\n";
}

void exerciseLifecycle(ibv_pd* pd) {
  using namespace mscclpp::detail;
  requireThrows([] { DocaRcxQp invalid(nullptr, {}); });
  DocaRcxConfig invalidDepth;
  invalidDepth.queueDepth = 65;
  requireThrows([&] { DocaRcxQp invalid(pd, invalidDepth); });
  DocaRcxConfig invalidWindow;
  invalidWindow.maxOutstanding = 0;
  requireThrows([&] { DocaRcxQp invalid(pd, invalidWindow); });
  invalidWindow.maxOutstanding = invalidWindow.queueDepth + 1;
  requireThrows([&] { DocaRcxQp invalid(pd, invalidWindow); });
  const int rank = mscclpp::test::utils::getMPIRank();
  for (int iteration = 0; iteration < 3; ++iteration) {
    DocaRcxQp qp(pd, {});
    requireThrows([&] { qp.verifyReady(); });
    requireThrows([&] { qp.connect({}); });
    const auto local = qp.address();
    DocaRcxAddress remote{};
    checkIb(MPI_Sendrecv(&local, sizeof(local), MPI_BYTE, 1 - rank, iteration, &remote, sizeof(remote), MPI_BYTE,
                         1 - rank, iteration, MPI_COMM_WORLD, MPI_STATUS_IGNORE),
            "MPI_Sendrecv(address)");
    qp.connect(remote);
    qp.verifyReady();
    requireThrows([&] { qp.connect(remote); });
    cudaPointerAttributes attributes{};
    CUDA_CHECK(cudaPointerGetAttributes(&attributes, qp.gpuHandle()));
    ASSERT_EQ(attributes.type, cudaMemoryTypeDevice);
    ASSERT_EQ(attributes.device, 0);
    std::cout << "SDK_RCX_READY rank=" << rank << " iteration=" << iteration
              << " hca=" << std::getenv("MSCCLPP_DOCA_HCA") << " qpn=" << local.qpn << " remote_qpn=" << remote.qpn
              << " remote_read=0 remote_atomic=0 write_only_rts_verified=1\n";
    checkIb(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(before close)");
    // Cover both checked release and the RAII path.
    if (iteration != 1) {
      qp.close();
      qp.close();
      requireThrows([&] { qp.gpuHandle(); });
      requireThrows([&] { qp.connect(remote); });
    }
  }
}

void exerciseFactorySelection(ibv_pd* pd) {
  using namespace mscclpp::detail;
  constexpr auto name = "MSCCLPP_DOCA_MRC_QP_FACTORY";
  struct RestoreEnvironment {
    const char* name;
    bool present;
    std::string value;
    ~RestoreEnvironment() {
      const int status = present ? setenv(name, value.c_str(), 1) : unsetenv(name);
      if (status != 0) {
        std::perror("restore QP factory environment");
        std::terminate();
      }
    }
  };
  const char* previous = std::getenv(name);
  RestoreEnvironment restore{name, previous != nullptr, previous ? previous : ""};
  constexpr auto oldName = "MSCCLPP_DOCA_RCX_QP_FACTORY";
  const char* oldValue = std::getenv(oldName);
  RestoreEnvironment restoreOld{oldName, oldValue != nullptr, oldValue ? oldValue : ""};
  for (const char* invalid : {"", "mrc"}) {
    checkIb(unsetenv(name), "clear current QP factory");
    checkIb(setenv(oldName, invalid, 1), "select obsolete QP factory variable");
    requireThrows([&] { DocaRcxQp qp(pd, {}); });
    checkIb(setenv(name, "doca", 1), "select current QP factory variable");
    requireThrows([&] { DocaRcxQp qp(pd, {}); });
  }
  checkIb(unsetenv(oldName), "clear obsolete QP factory variable");
  for (const char* invalid : {"", "unknown"}) {
    checkIb(setenv(name, invalid, 1), "set invalid QP factory");
    requireThrows([&] { DocaRcxQp qp(pd, {}); });
  }
#ifndef MSCCLPP_DOCA_MRC_NATIVE_EXPORT
  checkIb(setenv(name, "mrc", 1), "select unavailable MRC factory");
  requireThrows([&] { DocaRcxQp qp(pd, {}); });
#endif
  checkIb(setenv(name, "doca", 1), "select DOCA factory");
  DocaRcxQp explicitDoca(pd, {});
  explicitDoca.close();
  checkIb(unsetenv(name), "select default QP factory");
  DocaRcxQp defaultDoca(pd, {});
  defaultDoca.close();
}

void freeAllocation(void* ptr) {
  const auto status = cudaFree(ptr);
  if (status != cudaSuccess) {
    std::cerr << "cudaFree(payload): " << cudaGetErrorString(status) << "\n";
    std::terminate();
  }
}

void exerciseRegistration(ibv_pd* pd) {
  using namespace mscclpp::detail;
  const long page = sysconf(_SC_PAGESIZE);
  if (page < 64) throw std::runtime_error("Invalid system page size");
  const size_t offsets[] = {0, 512, static_cast<size_t>(page) - 32};
  constexpr size_t allocationBytes = 2 * 1024 * 1024;
  constexpr size_t logicalBytes = 64;
  for (const size_t offset : offsets) {
    void* raw = nullptr;
    CUDA_CHECK(cudaMalloc(&raw, allocationBytes));
    std::shared_ptr<void> allocation(raw, freeAllocation);
    std::weak_ptr<void> lifetime = allocation;
    CUDA_CHECK(cudaMemset(raw, 0xa5, allocationBytes));
    requireThrows([&] { DocaRcxMemory invalid(pd, allocation, allocationBytes - 1, 2); });
    requireThrows([&] { DocaRcxMemory invalid(pd, allocation, std::numeric_limits<size_t>::max(), 1); });
    requireThrows([&] { DocaRcxMemory invalid(pd, allocation, 0, 0); });
    {
      DocaRcxMemory memory(pd, allocation, offset, logicalBytes);
      allocation.reset();
      ASSERT_FALSE(lifetime.expired());
      const auto view = memory.view(0, logicalBytes);
      ASSERT_EQ(view.address, reinterpret_cast<uintptr_t>(raw) + offset);
      ASSERT_EQ(view.bytes, logicalBytes);
      requireThrows([&] { memory.view(0, logicalBytes + 1); });
      requireThrows([&] { memory.view(logicalBytes, 1); });
      requireThrows([&] { memory.view(std::numeric_limits<size_t>::max(), 1); });
      uint8_t contents[logicalBytes]{};
      CUDA_CHECK(cudaMemcpy(contents, reinterpret_cast<void*>(view.address), logicalBytes, cudaMemcpyDeviceToHost));
      ASSERT_TRUE(std::all_of(std::begin(contents), std::end(contents), [](auto value) { return value == 0xa5; }));
      std::cout << "SDK_DATA_DIRECT_REGISTERED rank=" << mscclpp::test::utils::getMPIRank() << " offset=" << offset
                << " logical_bytes=" << view.bytes << " owner_retained=1\n";
      if (offset != 512) {
        memory.close();
        memory.close();
        requireThrows([&] { memory.view(0, 1); });
      }
    }
    ASSERT_TRUE(lifetime.expired());
  }
}

template <typename F>
void runScoped(F exercise) {
  if (mscclpp::test::utils::getMPISize() != 2) {
    SKIP_TEST() << "Requires two explicitly selected reserved participants";
  }
  try {
    withCallerResources(exercise);
  } catch (const std::exception& error) {
    std::cerr << "SDK RCX qualification failed on rank " << mscclpp::test::utils::getMPIRank() << ": " << error.what()
              << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
    throw;
  }
}

std::shared_ptr<void> allocateCuda(size_t bytes) {
  void* raw = nullptr;
  CUDA_CHECK(cudaMalloc(&raw, bytes));
  return {raw, freeAllocation};
}

void checkGpuLaunch(cudaError_t status) {
  if (status != cudaSuccess) {
    std::cerr << "GPU operation failed: " << cudaGetErrorString(status) << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::terminate();
  }
}

int kernelStatus(int* deviceStatus) {
  checkGpuLaunch(cudaDeviceSynchronize());
  int result = 0;
  checkGpuLaunch(cudaMemcpy(&result, deviceStatus, sizeof(result), cudaMemcpyDeviceToHost));
  return result;
}

void exerciseGpuPayload(ibv_pd* pd) {
  using namespace mscclpp::detail;
  using namespace mscclpp::test;
  constexpr size_t allocationBytes = 2 * 1024 * 1024;
  constexpr size_t largestPayload = 1024 * 1024;
  const int rank = utils::getMPIRank();
  DocaRcxQp qp(pd, {});
  const auto address = qp.address();
  DocaRcxAddress peer{};
  checkIb(MPI_Sendrecv(&address, sizeof(address), MPI_BYTE, 1 - rank, 100, &peer, sizeof(peer), MPI_BYTE, 1 - rank, 100,
                       MPI_COMM_WORLD, MPI_STATUS_IGNORE),
          "MPI_Sendrecv(payload QP)");
  qp.connect(peer);
  auto sourceOwner = allocateCuda(allocationBytes);
  auto destinationOwner = allocateCuda(allocationBytes);
  DocaRcxMemory source(pd, sourceOwner, 512, largestPayload + 64);
  DocaRcxMemory destination(pd, destinationOwner, 65504, largestPayload + 64);
  const auto localSource = source.view(0, largestPayload + 64);
  const auto localDestination = destination.view(0, largestPayload + 64);
  DocaRcxMemoryView remoteDestination{};
  checkIb(MPI_Sendrecv(&localDestination, sizeof(localDestination), MPI_BYTE, 1 - rank, 101, &remoteDestination,
                       sizeof(remoteDestination), MPI_BYTE, 1 - rank, 101, MPI_COMM_WORLD, MPI_STATUS_IGNORE),
          "MPI_Sendrecv(payload registration)");
  auto resultOwner = allocateCuda(sizeof(int));
  auto* result = static_cast<int*>(resultOwner.get());
  const auto handle = qp.deviceHandle();
  checkGpuLaunch(flushRcx(handle, result));
  ASSERT_EQ(kernelStatus(result), 0);
  checkGpuLaunch(rejectRcxBounds(handle, localSource, remoteDestination, result));
  ASSERT_EQ(kernelStatus(result), -EINVAL);
  ASSERT_EQ(qp.progress().posted, uint64_t{0});
  checkGpuLaunch(initializeRcxReceive(handle, result));
  ASSERT_EQ(kernelStatus(result), 0);
  checkGpuLaunch(initializeRcxReceive(handle, result));
  ASSERT_EQ(kernelStatus(result), -EALREADY);
  checkIb(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(receive ready)");

  uint32_t token = 0x12340000;
  for (const size_t bytes : {size_t{1}, size_t{64}, size_t{4096}, largestPayload}) {
    for (int sender = 0; sender < 2; ++sender) {
      ++token;
      CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(localDestination.address), 0xd3, localDestination.bytes));
      checkIb(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(payload phase)");
      if (rank == sender) {
        checkGpuLaunch(sendRcxPayload(handle, localSource, remoteDestination, bytes, token, result));
      } else {
        checkGpuLaunch(receiveRcxPayload(handle, token, result));
      }
      const int status = kernelStatus(result);
      if (status != 0) {
        // Do not unwind registrations while a timed-out NIC operation may still be active.
        std::cerr << "GPU put/flush/receive failed: " << status << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
        std::terminate();
      }
      std::vector<uint8_t> contents(bytes);
      if (rank != sender) {
        CUDA_CHECK(cudaMemcpy(contents.data(),
                              reinterpret_cast<void*>(localDestination.address + kRcxDestinationOffset), bytes,
                              cudaMemcpyDeviceToHost));
        for (size_t index = 0; index < bytes; ++index) {
          if (contents[index] != rcxPayloadValue(index, token)) {
            throw std::runtime_error("GPU payload mismatch at byte " + std::to_string(index));
          }
        }
        uint8_t guard[kRcxDestinationOffset]{};
        CUDA_CHECK(cudaMemcpy(guard, reinterpret_cast<void*>(localDestination.address), sizeof(guard),
                              cudaMemcpyDeviceToHost));
        ASSERT_TRUE(std::all_of(std::begin(guard), std::end(guard), [](auto value) { return value == 0xd3; }));
        CUDA_CHECK(cudaMemcpy(guard, reinterpret_cast<void*>(localDestination.address + kRcxDestinationOffset + bytes),
                              sizeof(guard), cudaMemcpyDeviceToHost));
        ASSERT_TRUE(std::all_of(std::begin(guard), std::end(guard), [](auto value) { return value == 0xd3; }));
      } else {
        CUDA_CHECK(cudaMemcpy(contents.data(), reinterpret_cast<void*>(localSource.address + kRcxSourceOffset), bytes,
                              cudaMemcpyDeviceToHost));
        ASSERT_TRUE(std::all_of(contents.begin(), contents.end(), [](auto value) { return value == 0xee; }));
      }
      checkIb(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(payload validated)");
      std::cout << "SDK_GPU_PAYLOAD_VALIDATED rank=" << rank << " sender=" << sender << " bytes=" << bytes
                << " token=" << token << " source_reused_after_flush=1\n";
    }
  }
  const auto progress = qp.progress();
  ASSERT_EQ(progress.posted, uint64_t{4});
  ASSERT_EQ(progress.completed, uint64_t{4});
  ASSERT_EQ(progress.received, uint64_t{4});
  ASSERT_EQ(progress.error, 0);
  checkGpuLaunch(flushRcx(handle, result));
  ASSERT_EQ(kernelStatus(result), 0);
  qp.close();
  source.close();
  destination.close();
}

void exerciseReceiveDeadline(ibv_pd* pd) {
  using namespace mscclpp::detail;
  using namespace mscclpp::test;
  const int rank = utils::getMPIRank();
  DocaRcxQp qp(pd, {});
  const auto local = qp.address();
  DocaRcxAddress peer{};
  checkIb(MPI_Sendrecv(&local, sizeof(local), MPI_BYTE, 1 - rank, 200, &peer, sizeof(peer), MPI_BYTE, 1 - rank, 200,
                       MPI_COMM_WORLD, MPI_STATUS_IGNORE),
          "MPI_Sendrecv(deadline QP)");
  qp.connect(peer);
  auto resultOwner = allocateCuda(sizeof(int));
  auto* result = static_cast<int*>(resultOwner.get());
  const auto handle = qp.deviceHandle();
  checkGpuLaunch(initializeRcxReceive(handle, result));
  ASSERT_EQ(kernelStatus(result), 0);
  // Neither participant posts work, so a bounded empty receive must time out.
  checkGpuLaunch(receiveRcxPayload(handle, 0, result, 1'000'000));
  ASSERT_EQ(kernelStatus(result), -ETIMEDOUT);
  checkGpuLaunch(flushRcx(handle, result));
  ASSERT_EQ(kernelStatus(result), -ETIMEDOUT);
  const auto progress = qp.progress();
  ASSERT_EQ(progress.error, -ETIMEDOUT);
  ASSERT_EQ(progress.posted, uint64_t{0});
  ASSERT_EQ(progress.received, uint64_t{0});
  qp.close();
}

void exerciseGpuWindow(ibv_pd* pd) {
  using namespace mscclpp::detail;
  using namespace mscclpp::test;
  const int rank = utils::getMPIRank();
  for (const uint32_t window : {uint32_t{8}, uint32_t{64}}) {
    DocaRcxConfig config;
    config.queueDepth = 64;
    config.maxOutstanding = window;
    DocaRcxQp qp(pd, config);
    const auto address = qp.address();
    DocaRcxAddress peer{};
    checkIb(MPI_Sendrecv(&address, sizeof(address), MPI_BYTE, 1 - rank, 300, &peer, sizeof(peer), MPI_BYTE, 1 - rank,
                         300, MPI_COMM_WORLD, MPI_STATUS_IGNORE),
            "MPI_Sendrecv(window QP)");
    qp.connect(peer);
    auto sourceOwner = allocateCuda(2 * 1024 * 1024);
    auto destinationOwner = allocateCuda(2 * 1024 * 1024);
    DocaRcxMemory source(pd, sourceOwner, 512, kRcxWindowRegionBytes);
    DocaRcxMemory destination(pd, destinationOwner, 65504, kRcxWindowRegionBytes);
    const DocaRcxMemoryView local[] = {source.view(0, kRcxWindowRegionBytes),
                                       destination.view(0, kRcxWindowRegionBytes)};
    DocaRcxMemoryView remote[2]{};
    checkIb(MPI_Sendrecv(local, sizeof(local), MPI_BYTE, 1 - rank, 301, remote, sizeof(remote), MPI_BYTE, 1 - rank, 301,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE),
            "MPI_Sendrecv(window registrations)");
    auto resultOwner = allocateCuda(sizeof(int));
    auto* result = static_cast<int*>(resultOwner.get());
    const auto handle = qp.deviceHandle();
    checkGpuLaunch(initializeRcxReceive(handle, result));
    ASSERT_EQ(kernelStatus(result), 0);
    const uint32_t total = window == 8 ? 65541 : 197;
    const uint64_t batches = (total + window - 1) / window;
    for (int sender = 0; sender < 2; ++sender) {
      CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(local[0].address), 0xa5, local[0].bytes));
      CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(local[1].address), 0xd3, local[1].bytes));
      checkIb(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(window ready)");
      checkGpuLaunch(runRcxWindow(handle, local[0], local[1], remote[0], remote[1], total, rank == sender, result));
      const int status = kernelStatus(result);
      if (status) {
        std::cerr << "GPU window failed: rank=" << rank << " window=" << window << " status=" << status << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
        std::terminate();
      }
      checkIb(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(window validated)");
      std::cout << "SDK_GPU_WINDOW_VALIDATED rank=" << rank << " sender=" << sender << " window=" << window
                << " queue_depth=64 payloads=" << total << " ack_batches=" << batches
                << " gpu_payload_and_guards=1 source_reused_after_flush=1\n";
    }
    const auto progress = qp.progress();
    const uint64_t expected = total + batches;
    ASSERT_EQ(progress.posted, expected);
    ASSERT_EQ(progress.completed, expected);
    ASSERT_EQ(progress.received, expected);
    ASSERT_EQ(progress.error, 0);
    qp.close();
    source.close();
    destination.close();
  }
}

void exerciseGpuSoftwareCounter(ibv_pd* pd, bool accumulation) {
  using namespace mscclpp::detail;
  using namespace mscclpp::test;
  const int rank = utils::getMPIRank();
  DocaRcxConfig config;
  config.maxOutstanding = 2;
  DocaRcxQp qp(pd, config);
  const auto address = qp.address();
  DocaRcxAddress peer{};
  checkIb(MPI_Sendrecv(&address, sizeof(address), MPI_BYTE, 1 - rank, 400, &peer, sizeof(peer), MPI_BYTE, 1 - rank, 400,
                       MPI_COMM_WORLD, MPI_STATUS_IGNORE),
          "MPI_Sendrecv(signal QP)");
  qp.connect(peer);
  auto sourceOwner = allocateCuda(2 * 1024 * 1024);
  auto destinationOwner = allocateCuda(2 * 1024 * 1024);
  DocaRcxMemory source(pd, sourceOwner, 512, kRcxWindowRegionBytes);
  DocaRcxMemory destination(pd, destinationOwner, 65504, kRcxWindowRegionBytes);
  const auto localSource = source.view(0, kRcxWindowRegionBytes);
  const auto localDestination = destination.view(0, kRcxWindowRegionBytes);
  DocaRcxMemoryView remote{};
  checkIb(MPI_Sendrecv(&localDestination, sizeof(localDestination), MPI_BYTE, 1 - rank, 401, &remote, sizeof(remote),
                       MPI_BYTE, 1 - rank, 401, MPI_COMM_WORLD, MPI_STATUS_IGNORE),
          "MPI_Sendrecv(signal registration)");
  auto resultOwner = allocateCuda(sizeof(DocaRcxSignalTestResult));
  auto* result = static_cast<DocaRcxSignalTestResult*>(resultOwner.get());
  auto stateOwner = allocateCuda(sizeof(DocaRcxSignalState));
  auto* state = static_cast<DocaRcxSignalState*>(stateOwner.get());
  CUDA_CHECK(cudaMemset(state, 0, sizeof(*state)));
  auto initOwner = allocateCuda(sizeof(int));
  auto* init = static_cast<int*>(initOwner.get());
  checkGpuLaunch(waitRcxSignal(state, 1, 0, init));
  ASSERT_EQ(kernelStatus(init), -EINVAL);
  checkGpuLaunch(waitRcxSignal(state, 1, 1'000'000, init));
  ASSERT_EQ(kernelStatus(init), -ETIMEDOUT);
  const auto handle = qp.deviceHandle();
  checkGpuLaunch(initializeRcxReceive(handle, init));
  ASSERT_EQ(kernelStatus(init), 0);
  const uint64_t tokens[] = {1, (uint64_t{1} << 32) | 1, (uint64_t{1} << 40) | 1, (uint64_t{1} << 40) | 0xffffffffU,
                             (uint64_t{1} << 40) + (uint64_t{1} << 32)};
  uint64_t lastValue = 0;
  auto phase = [&](uint64_t wireValue, uint64_t expected, int sender, bool noPayload, int rejection = 0) {
    CUDA_CHECK(cudaMemset(result, 0, sizeof(*result)));
    checkIb(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(signal ready)");
    checkGpuLaunch(runRcxSignal(handle, localSource, localDestination, remote, state, wireValue, expected,
                                rank == sender, noPayload, result, accumulation));
    checkGpuLaunch(cudaDeviceSynchronize());
    DocaRcxSignalTestResult actual{};
    checkGpuLaunch(cudaMemcpy(&actual, result, sizeof(actual), cudaMemcpyDeviceToHost));
    const int expectedOwner = rank != sender ? rejection : 0;
    if (actual.owner != expectedOwner || actual.observer) {
      std::cerr << "GPU signal failed: rank=" << rank << " owner=" << actual.owner << " observer=" << actual.observer
                << std::endl;
      MPI_Abort(MPI_COMM_WORLD, 1);
      std::terminate();
    }
    checkIb(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(signal consumed)");
    DocaRcxSignalState observed{};
    CUDA_CHECK(cudaMemcpy(&observed, state, sizeof(observed), cudaMemcpyDeviceToHost));
    if (rank != sender) ASSERT_EQ(observed.value, rejection ? lastValue : expected);
    std::cout << "SDK_GPU_COUNTER_VALIDATED rank=" << rank << " sender=" << sender << " value=" << expected
              << " accumulation=" << accumulation << " rejection=" << rejection
              << " observer_acquire_payload=" << !noPayload << "\n";
  };
  if (accumulation) {
    for (const uint64_t delta :
         {uint64_t{0}, uint64_t{1}, uint64_t{0xffffffff}, uint64_t{1}, (uint64_t{1} << 40) + 3}) {
      const uint64_t expected = lastValue + delta;
      for (int sender = 0; sender < 2; ++sender) phase(delta, expected, sender, delta == 0);
      lastValue = expected;
    }
    phase(UINT64_MAX, lastValue, 0, true, -EOVERFLOW);
  } else {
    for (const auto token : tokens) {
      for (int sender = 0; sender < 2; ++sender) phase(token, token, sender, false);
      lastValue = token;
    }
    // Same low 32 bits must not alias a different full-width token or publish a new value.
    phase(tokens[4], tokens[4] + (uint64_t{1} << 40), 0, true, -EPROTO);
  }
  const auto progress = qp.progress();
  const uint64_t messages = accumulation ? 9 : 10;
  ASSERT_EQ(progress.posted, messages + (rank == 0 ? 1 : 0));
  ASSERT_EQ(progress.completed, progress.posted);
  ASSERT_EQ(progress.received, messages + (rank == 1 ? 1 : 0));
  ASSERT_EQ(progress.error, rank == 1 ? (accumulation ? -EOVERFLOW : -EPROTO) : 0);
  qp.close();
  source.close();
  destination.close();
}

void exerciseConcurrentAccumulation(ibv_pd* pd) {
  using namespace mscclpp::detail;
  using namespace mscclpp::test;
  const int rank = utils::getMPIRank();
  std::array<std::unique_ptr<DocaRcxQp>, 2> qps;
  DocaRcxDeviceHandle handles[2]{};
  auto initOwner = allocateCuda(sizeof(int));
  auto* init = static_cast<int*>(initOwner.get());
  for (size_t index = 0; index < qps.size(); ++index) {
    DocaRcxConfig config;
    config.queueDepth = 64;
    qps[index] = std::make_unique<DocaRcxQp>(pd, config);
    const auto address = qps[index]->address();
    DocaRcxAddress peer{};
    checkIb(MPI_Sendrecv(&address, sizeof(address), MPI_BYTE, 1 - rank, 500, &peer, sizeof(peer), MPI_BYTE, 1 - rank,
                         500, MPI_COMM_WORLD, MPI_STATUS_IGNORE),
            "MPI_Sendrecv(accumulation QP)");
    qps[index]->connect(peer);
    handles[index] = qps[index]->deviceHandle();
    checkGpuLaunch(initializeRcxReceive(handles[index], init));
    ASSERT_EQ(kernelStatus(init), 0);
  }
  auto sourceOwner = allocateCuda(2 * 1024 * 1024);
  auto destinationOwner = allocateCuda(2 * 1024 * 1024);
  DocaRcxMemory source(pd, sourceOwner, 512, kRcxWindowRegionBytes);
  DocaRcxMemory destination(pd, destinationOwner, 65504, kRcxWindowRegionBytes);
  const auto localSource = source.view(0, kRcxWindowRegionBytes);
  const auto localDestination = destination.view(0, kRcxWindowRegionBytes);
  DocaRcxMemoryView remote{};
  checkIb(MPI_Sendrecv(&localDestination, sizeof(localDestination), MPI_BYTE, 1 - rank, 501, &remote, sizeof(remote),
                       MPI_BYTE, 1 - rank, 501, MPI_COMM_WORLD, MPI_STATUS_IGNORE),
          "MPI_Sendrecv(accumulation memory)");
  auto handlesOwner = allocateCuda(sizeof(handles));
  auto* deviceHandles = static_cast<DocaRcxDeviceHandle*>(handlesOwner.get());
  CUDA_CHECK(cudaMemcpy(deviceHandles, handles, sizeof(handles), cudaMemcpyHostToDevice));
  auto stateOwner = allocateCuda(sizeof(DocaRcxSignalState));
  auto* state = static_cast<DocaRcxSignalState*>(stateOwner.get());
  CUDA_CHECK(cudaMemset(state, 0, sizeof(*state)));
  auto resultsOwner = allocateCuda(3 * sizeof(int));
  auto* results = static_cast<int*>(resultsOwner.get());
  CUDA_CHECK(cudaMemset(results, 0, 3 * sizeof(int)));
  checkIb(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(concurrent accumulation ready)");
  checkGpuLaunch(
      runRcxConcurrentAccumulation(deviceHandles, localSource, localDestination, remote, state, rank == 0, results));
  checkGpuLaunch(cudaDeviceSynchronize());
  int actual[3]{};
  checkGpuLaunch(cudaMemcpy(actual, results, sizeof(actual), cudaMemcpyDeviceToHost));
  if (std::any_of(std::begin(actual), std::end(actual), [](auto status) { return status != 0; })) {
    std::cerr << "Concurrent GPU accumulation failed: " << actual[0] << "," << actual[1] << "," << actual[2]
              << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::terminate();
  }
  checkIb(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(concurrent accumulation consumed)");
  DocaRcxSignalState observed{};
  CUDA_CHECK(cudaMemcpy(&observed, state, sizeof(observed), cudaMemcpyDeviceToHost));
  const uint64_t expected = rank == 0 ? 0 : kRcxAccumulationRounds * (kRcxAccumulationDelta0 + kRcxAccumulationDelta1);
  ASSERT_EQ(observed.value, expected);
  for (auto& qp : qps) {
    const auto progress = qp->progress();
    ASSERT_EQ(progress.posted, rank == 0 ? uint64_t{kRcxAccumulationRounds} : uint64_t{0});
    ASSERT_EQ(progress.completed, progress.posted);
    ASSERT_EQ(progress.received, rank == 1 ? uint64_t{kRcxAccumulationRounds} : uint64_t{0});
    ASSERT_EQ(progress.error, 0);
    qp->close();
  }
  source.close();
  destination.close();
  std::cout << "SDK_GPU_CONCURRENT_ACCUMULATION_VALIDATED rank=" << rank << " qps=2 rounds=" << kRcxAccumulationRounds
            << " receiver_total=" << observed.value << "\n";
}

}  // namespace

TEST(DocaRcxTest, InvalidArgumentsUseMscclppErrors) {
  requireThrows([] { mscclpp::detail::DocaRcxQp invalid(nullptr, {}); });
  requireThrows([] { mscclpp::detail::DocaRcxMemory invalid(nullptr, {}, 0, 1); });
  requireThrows([] { mscclpp::detail::allocateDocaRcxBuffer(0); });
}

TEST(DocaRcxTest, CreateConnectExportAndRelease) { runScoped(exerciseLifecycle); }

TEST(DocaRcxTest, QpFactorySelection) { runScoped(exerciseFactorySelection); }

TEST(DocaRcxTest, DataDirectLogicalSubranges) { runScoped(exerciseRegistration); }

TEST(DocaRcxTest, GpuPutFlush) { runScoped(exerciseGpuPayload); }

TEST(DocaRcxTest, GpuReceiveDeadline) { runScoped(exerciseReceiveDeadline); }
TEST(DocaRcxTest, GpuWindowWrap) { runScoped(exerciseGpuWindow); }
TEST(DocaRcxTest, GpuFullWidthSignal) {
  runScoped([](ibv_pd* pd) { exerciseGpuSoftwareCounter(pd, false); });
}
TEST(DocaRcxTest, GpuFullWidthAccumulation) {
  runScoped([](ibv_pd* pd) {
    exerciseGpuSoftwareCounter(pd, true);
    exerciseConcurrentAccumulation(pd);
  });
}

int main(int argc, char* argv[]) {
  const int result = RUN_ALL_TESTS();
  mscclpp::test::utils::cleanupMPI();
  return result;
}
