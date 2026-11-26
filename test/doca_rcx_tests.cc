// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <infiniband/verbs.h>

#include <cstdlib>
#include <cstring>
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

void exerciseLifecycle() {
  using namespace mscclpp::detail;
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
  requireThrows<std::invalid_argument>([] { DocaRcxQp invalid(nullptr, {}); });
  DocaRcxConfig invalidDepth;
  invalidDepth.queueDepth = 65;
  requireThrows<std::invalid_argument>([&] { DocaRcxQp invalid(pd.get(), invalidDepth); });
  const int rank = mscclpp::test::utils::getMPIRank();
  for (int iteration = 0; iteration < 3; ++iteration) {
    DocaRcxQp qp(pd.get(), {});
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
    std::cout << "SDK_RCX_READY rank=" << rank << " iteration=" << iteration << " hca=" << hca << " qpn=" << local.qpn
              << " remote_qpn=" << remote.qpn << " remote_read=0 remote_atomic=0 read_atomic_capacity=1\n";
    checkIb(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(before close)");
    // Cover both checked release and the RAII path.
    if (iteration != 1) {
      qp.close();
      qp.close();
      requireThrows<std::logic_error>([&] { qp.gpuHandle(); });
      requireThrows<std::logic_error>([&] { qp.connect(remote); });
    }
  }
  ibv_device_attr attributes{};
  checkIb(ibv_query_device(context.get(), &attributes), "caller context query after SDK teardown");
  uint32_t word = 0;
  ibv_mr* mr = ibv_reg_mr(pd.get(), &word, sizeof(word), IBV_ACCESS_LOCAL_WRITE);
  if (!mr) throw std::runtime_error("Caller PD is not usable after SDK teardown");
  checkIb(ibv_dereg_mr(mr), "caller MR release");
  std::cout << "SDK_RCX_CALLER_RESOURCES_PRESERVED rank=" << rank << "\n";
}

}  // namespace

TEST(DocaRcxTest, CreateConnectExportAndRelease) {
  if (mscclpp::test::utils::getMPISize() != 2) {
    SKIP_TEST() << "Requires two explicitly selected reserved participants";
  }
  try {
    exerciseLifecycle();
  } catch (const std::exception& error) {
    std::cerr << "SDK RCX lifecycle failed on rank " << mscclpp::test::utils::getMPIRank() << ": " << error.what()
              << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
    throw;
  }
}

int main(int argc, char* argv[]) {
  const int result = RUN_ALL_TESTS();
  mscclpp::test::utils::cleanupMPI();
  return result;
}
