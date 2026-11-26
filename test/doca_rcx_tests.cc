// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <infiniband/verbs.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>

#include "doca_rcx.hpp"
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

template <typename Exception, typename F>
void requireThrows(F operation) {
  try {
    operation();
  } catch (const Exception&) {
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
  requireThrows<std::invalid_argument>([] { DocaRcxQp invalid(nullptr, {}); });
  DocaRcxConfig invalidDepth;
  invalidDepth.queueDepth = 65;
  requireThrows<std::invalid_argument>([&] { DocaRcxQp invalid(pd, invalidDepth); });
  const int rank = mscclpp::test::utils::getMPIRank();
  for (int iteration = 0; iteration < 3; ++iteration) {
    DocaRcxQp qp(pd, {});
    requireThrows<std::logic_error>([&] { qp.verifyReady(); });
    requireThrows<std::invalid_argument>([&] { qp.connect({}); });
    const auto local = qp.address();
    DocaRcxAddress remote{};
    checkIb(MPI_Sendrecv(&local, sizeof(local), MPI_BYTE, 1 - rank, iteration, &remote, sizeof(remote), MPI_BYTE,
                         1 - rank, iteration, MPI_COMM_WORLD, MPI_STATUS_IGNORE),
            "MPI_Sendrecv(address)");
    qp.connect(remote);
    qp.verifyReady();
    requireThrows<std::logic_error>([&] { qp.connect(remote); });
    cudaPointerAttributes attributes{};
    CUDA_CHECK(cudaPointerGetAttributes(&attributes, qp.gpuHandle()));
    ASSERT_EQ(attributes.type, cudaMemoryTypeDevice);
    ASSERT_EQ(attributes.device, 0);
    std::cout << "SDK_RCX_READY rank=" << rank << " iteration=" << iteration
              << " hca=" << std::getenv("MSCCLPP_DOCA_HCA") << " qpn=" << local.qpn << " remote_qpn=" << remote.qpn
              << " remote_read=0 remote_atomic=0 read_atomic_capacity=1\n";
    checkIb(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(before close)");
    // Cover both checked release and the RAII path.
    if (iteration != 1) {
      qp.close();
      qp.close();
      requireThrows<std::logic_error>([&] { qp.gpuHandle(); });
      requireThrows<std::logic_error>([&] { qp.connect(remote); });
    }
  }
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
    requireThrows<std::out_of_range>([&] { DocaRcxMemory invalid(pd, allocation, allocationBytes - 1, 2); });
    requireThrows<std::out_of_range>(
        [&] { DocaRcxMemory invalid(pd, allocation, std::numeric_limits<size_t>::max(), 1); });
    requireThrows<std::invalid_argument>([&] { DocaRcxMemory invalid(pd, allocation, 0, 0); });
    {
      DocaRcxMemory memory(pd, allocation, offset, logicalBytes);
      allocation.reset();
      ASSERT_FALSE(lifetime.expired());
      const auto view = memory.view(0, logicalBytes);
      ASSERT_EQ(view.address, reinterpret_cast<uintptr_t>(raw) + offset);
      ASSERT_EQ(view.bytes, logicalBytes);
      requireThrows<std::out_of_range>([&] { memory.view(0, logicalBytes + 1); });
      requireThrows<std::out_of_range>([&] { memory.view(logicalBytes, 1); });
      requireThrows<std::out_of_range>([&] { memory.view(std::numeric_limits<size_t>::max(), 1); });
      uint8_t contents[logicalBytes]{};
      CUDA_CHECK(cudaMemcpy(contents, reinterpret_cast<void*>(view.address), logicalBytes, cudaMemcpyDeviceToHost));
      ASSERT_TRUE(std::all_of(std::begin(contents), std::end(contents), [](auto value) { return value == 0xa5; }));
      std::cout << "SDK_DATA_DIRECT_REGISTERED rank=" << mscclpp::test::utils::getMPIRank() << " offset=" << offset
                << " logical_bytes=" << view.bytes << " owner_retained=1\n";
      if (offset != 512) {
        memory.close();
        memory.close();
        requireThrows<std::logic_error>([&] { memory.view(0, 1); });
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

}  // namespace

TEST(DocaRcxTest, CreateConnectExportAndRelease) { runScoped(exerciseLifecycle); }

TEST(DocaRcxTest, DataDirectLogicalSubranges) { runScoped(exerciseRegistration); }

int main(int argc, char* argv[]) {
  const int result = RUN_ALL_TESTS();
  mscclpp::test::utils::cleanupMPI();
  return result;
}
