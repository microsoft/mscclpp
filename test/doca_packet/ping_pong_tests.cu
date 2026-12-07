// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../framework.hpp"
#include "../ping_pong.cuh"
#include "stock_experiments.cuh"
#if defined(MSCCLPP_DOCA_STOCK_CQFAST) || defined(MSCCLPP_DOCA_STOCK_WQE_TEMPLATE)
#include "stock_followups.cuh"
#endif
#if defined(MSCCLPP_DOCA_STOCK_PROFILE)
#include "stock_profile.cuh"
#endif

namespace {

using namespace mscclpp::test;

constexpr size_t payloadCapacity = 16 * 1024 * 1024;
bool blueFlame = true;
bool nativeVisibility = false;

#if defined(MSCCLPP_DOCA_STOCK_PROFILE)
uint64_t profileWallClock() {
  return static_cast<uint64_t>(
#if defined(MSCCLPP_PATH_PROFILE)
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
#else
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch())
#endif
          .count());
}
#endif

struct StockChannelStorage {
  PacketHandle handle;
  PacketHandle consistency;
  uint64_t* counters;
  bool native;
#if defined(MSCCLPP_DOCA_STOCK_PROFILE)
  StockProfileTrace profile;
#endif
};

__constant__ StockChannelStorage stockChannel{};

[[noreturn]] void abortTest(const std::string& message) {
  std::cerr << "DOCA stock ping-pong rank " << utils::getMPIRank() << ": " << message << std::endl;
  MPI_Abort(MPI_COMM_WORLD, 1);
  std::terminate();
}

void cudaCheck(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) abortTest(std::string(operation) + ": " + cudaGetErrorString(status));
}

void mpiCheck(int status, const char* operation) {
  if (status != MPI_SUCCESS) {
    char message[MPI_MAX_ERROR_STRING]{};
    int length = 0;
    MPI_Error_string(status, message, &length);
    abortTest(std::string(operation) + ": " + std::string(message, length));
  }
}

bool policy(const char* name, const char* enabled, const char* disabled, bool defaultValue) {
  const char* value = std::getenv(name);
  if (!value) return defaultValue;
  if (std::string(value) == enabled) return true;
  if (std::string(value) == disabled) return false;
  throw std::invalid_argument(std::string(name) + " must be " + enabled + " or " + disabled);
}

#if defined(MSCCLPP_DOCA_STOCK_NATIVE4)
template <bool NativeFourByte>
#endif
__global__ __launch_bounds__(1024) void kernelProxyPingPong(int* buff, int rank, int nElem, bool waitWithPoll,
                                                            int nTries, int* ret MSCCLPP_DOCA_PROFILE_ARGUMENT) {
  __shared__ __align__(16) doca_gpu_dev_verbs_wqe sharedWqe;
#if defined(MSCCLPP_DOCA_STOCK_NATIVE4)
  auto portChan = makeStockChannel<NativeFourByte>(stockChannel.handle, stockChannel.consistency, stockChannel.counters,
                                                   payloadCapacity, stockChannel.native, &sharedWqe);
  if constexpr (NativeFourByte) {
    proxyPingPong(portChan, buff, rank, 1, false, nTries, ret);
    return;
  }
#else
#if defined(MSCCLPP_DOCA_STOCK_CQFAST)
  StockCachedCqChannel portChan{ImmediateChannel{{stockChannel.handle, &sharedWqe},
                                                 {stockChannel.consistency, nullptr},
                                                 stockChannel.counters,
                                                 payloadCapacity,
                                                 stockChannel.native}};
  if (threadIdx.x == 0) portChan.initialize();
#elif defined(MSCCLPP_DOCA_STOCK_WQE_TEMPLATE)
  StockTemplateChannel portChan{ImmediateChannel{{stockChannel.handle, &sharedWqe},
                                                 {stockChannel.consistency, nullptr},
                                                 stockChannel.counters,
                                                 payloadCapacity,
                                                 stockChannel.native}};
#elif defined(MSCCLPP_PATH_PROFILE)
  PathProfileChannel<ImmediateChannel> portChan{ImmediateChannel{{stockChannel.handle, &sharedWqe},
                                                                 {stockChannel.consistency, nullptr},
                                                                 stockChannel.counters,
                                                                 payloadCapacity,
                                                                 stockChannel.native},
                                                {pathData, pathLevel}};
  if (threadIdx.x == 0) {
    portChan.channel.profile = &portChan.trace;
    portChan.channel.writes.profile = &portChan.trace;
    portChan.trace.beginRegion();
  }
#elif defined(MSCCLPP_DOCA_STOCK_PROFILE)
  StockProfileChannel portChan{ImmediateChannel{{stockChannel.handle, &sharedWqe},
                                                {stockChannel.consistency, nullptr},
                                                stockChannel.counters,
                                                payloadCapacity,
                                                stockChannel.native},
                               {stockChannel.profile.data, capture}};
  if (threadIdx.x == 0) portChan.beginKernel();
#elif defined(MSCCLPP_DOCA_STOCK_RECEIVE64) || defined(MSCCLPP_DOCA_STOCK_SEND16) || defined(MSCCLPP_DOCA_STOCK_WRITE4)
  StockExperimentalChannel portChan{ImmediateChannel{{stockChannel.handle, &sharedWqe},
                                                     {stockChannel.consistency, nullptr},
                                                     stockChannel.counters,
                                                     payloadCapacity,
                                                     stockChannel.native}};
#else
  ImmediateChannel portChan{{stockChannel.handle, &sharedWqe},
                            {stockChannel.consistency, nullptr},
                            stockChannel.counters,
                            payloadCapacity,
                            stockChannel.native};
#endif
#endif
#if defined(MSCCLPP_DOCA_STOCK_OWNER_LOCAL)
  uint64_t localCounters[2];
  auto* globalCounters = portChan.counters;
  if (threadIdx.x == 0) {
    localCounters[0] = globalCounters[0];
    localCounters[1] = globalCounters[1];
    portChan.counters = localCounters;
  }
#endif
  proxyPingPong(portChan, buff, rank, nElem, waitWithPoll, nTries, ret);
#if defined(MSCCLPP_DOCA_STOCK_BF_OVERLAP)
  if (threadIdx.x == 0 && portChan.writes.bfPending) {
    printf("Stock BlueFlame source still pending at kernel exit\n");
    __trap();
  }
#endif
#if defined(MSCCLPP_DOCA_STOCK_PROFILE)
#if defined(MSCCLPP_PATH_PROFILE)
  if (threadIdx.x == 0) portChan.trace.finishRegion();
#else
  if (threadIdx.x == 0) portChan.finishKernel();
#endif
#endif
#if defined(MSCCLPP_DOCA_STOCK_OWNER_LOCAL)
  if (threadIdx.x == 0) {
    globalCounters[0] = localCounters[0];
    globalCounters[1] = localCounters[1];
  }
#endif
}

#if defined(MSCCLPP_DOCA_STOCK_PARAMETERS)
__global__ __launch_bounds__(1024) void kernelProxyPingPongParameters(int* buff, int rank, int nElem, bool waitWithPoll,
                                                                      int nTries, int* ret, PacketHandle handle,
                                                                      PacketHandle consistency, uint64_t* counters,
                                                                      bool native) {
  __shared__ __align__(16) doca_gpu_dev_verbs_wqe sharedWqe;
  ImmediateChannel portChan{{handle, &sharedWqe}, {consistency, nullptr}, counters, payloadCapacity, native};
  proxyPingPong(portChan, buff, rank, nElem, waitWithPoll, nTries, ret);
}
#endif

__global__ void prepareOrDrain(PacketHandle handle, bool initialize) {
  ImmediateChannel channel{{handle, nullptr}, {}, nullptr, 0, false};
  if (initialize) {
    channel.initializeReceives();
  } else {
    channel.flush();
    channel.publishReceives();
  }
}

}  // namespace

class PortChannelOneToOneTest : public mscclpp::test::TestCase {
 public:
  void SetUp() override {
    try {
      if (mscclpp::test::utils::getMPISize() != 2) throw std::invalid_argument("Exactly two MPI ranks are required");
      rank = mscclpp::test::utils::getMPIRank();
      cudaCheck(cudaSetDevice(0), "cudaSetDevice");
      cudaDeviceProp properties{};
      cudaCheck(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
      if (properties.major < 9 || properties.maxThreadsPerBlock < 1024) {
        throw std::runtime_error("The stock DOCA test requires SM90+ and 1024-thread blocks");
      }
      buffer = mscclpp::test::allocatePacketBuffer(payloadCapacity + 32);
      counters = mscclpp::test::allocatePacketBuffer(2 * sizeof(uint64_t));
#if defined(MSCCLPP_DOCA_STOCK_PROFILE)
#if defined(MSCCLPP_PATH_PROFILE)
      profileLevel = pathProfileLevel();
      profileBuffer = mscclpp::test::allocatePacketBuffer(sizeof(PathProfileData));
#else
      profileBuffer = mscclpp::test::allocatePacketBuffer(sizeof(StockProfileData));
#endif
#endif
      int* hostResult = nullptr;
      cudaCheck(cudaHostAlloc(&hostResult, sizeof(int), cudaHostAllocMapped), "cudaHostAlloc(result)");
      result = std::shared_ptr<int>(hostResult, [](int* ptr) {
        const auto status = cudaFreeHost(ptr);
        if (status != cudaSuccess) {
          std::cerr << "cudaFreeHost(result): " << cudaGetErrorString(status) << std::endl;
          std::terminate();
        }
      });
      *result = 0;
      cudaCheck(cudaHostGetDevicePointer(&deviceResult, hostResult, 0), "cudaHostGetDevicePointer(result)");
      const char* configuredNic = std::getenv("MSCCLPP_DOCA_STOCK_NIC");
      const std::string nic = configuredNic ? configuredNic : "mlx5_2";
      factory = std::make_unique<mscclpp::test::PacketFactory>(nic, 1, 3, buffer, buffer, payloadCapacity + 32,
                                                               blueFlame, false);
      auto local = factory->peer();
      mscclpp::test::PacketPeer remote{};
      mpiCheck(MPI_Sendrecv(&local, sizeof(local), MPI_BYTE, 1 - rank, 0, &remote, sizeof(remote), MPI_BYTE, 1 - rank,
                            0, MPI_COMM_WORLD, MPI_STATUS_IGNORE),
               "exchange RCX peer");
      handle = factory->connect(remote);
      consistencyFactory =
          std::make_unique<mscclpp::test::PacketFactory>(nic, 1, 3, buffer, buffer, payloadCapacity + 32, false, false);
      consistency = consistencyFactory->connect(consistencyFactory->peer());
      const StockChannelStorage channel{handle,
                                        consistency,
                                        static_cast<uint64_t*>(counters.get()),
                                        nativeVisibility
#if defined(MSCCLPP_DOCA_STOCK_PROFILE)
                                        ,
                                        { static_cast<StockProfileData*>(profileBuffer.get()),
                                          false }
#endif
      };
      cudaCheck(cudaMemcpyToSymbol(stockChannel, &channel, sizeof(channel)), "copy channel to constant memory");
      cudaCheck(cudaMemcpy(&initialConsistency, consistency.qp, sizeof(initialConsistency), cudaMemcpyDeviceToHost),
                "snapshot consistency QP");
      cudaCheck(cudaMemcpy(&initialNetwork, handle.qp, sizeof(initialNetwork), cudaMemcpyDeviceToHost),
                "snapshot network QP");
      prepareOrDrain<<<1, 1>>>(handle, true);
      cudaCheck(cudaGetLastError(), "initialize receive queue");
      cudaCheck(cudaDeviceSynchronize(), "complete receive setup");
      mpiCheck(MPI_Barrier(MPI_COMM_WORLD), "receive queues ready");
    } catch (const std::exception& error) {
      abortTest(error.what());
    }
  }

  void TearDown() override {
    prepareOrDrain<<<1, 1>>>(handle, false);
    cudaCheck(cudaGetLastError(), "drain channel");
    cudaCheck(cudaDeviceSynchronize(), "complete channel drain");
    mpiCheck(MPI_Barrier(MPI_COMM_WORLD), "channel drain rendezvous");
    doca_gpu_dev_verbs_qp after{};
    doca_gpu_dev_verbs_qp afterConsistency{};
    cudaCheck(cudaMemcpy(&after, handle.qp, sizeof(after), cudaMemcpyDeviceToHost), "snapshot completed QP");
    cudaCheck(cudaMemcpy(&afterConsistency, consistency.qp, sizeof(afterConsistency), cudaMemcpyDeviceToHost),
              "snapshot completed consistency QP");
    uint64_t tokens[2]{};
    cudaCheck(cudaMemcpy(tokens, counters.get(), sizeof(tokens), cudaMemcpyDeviceToHost), "read signal counters");
    const uint64_t received = expectedSends - (rank == 0 ? 1 : 0) * launches;
    const uint64_t sent = expectedSends - (rank == 1 ? 1 : 0) * launches;
    const uint64_t dumps = nativeVisibility ? 0 : received;
    if (tokens[0] != received || tokens[1] != sent || after.sq_rsvd_index != sent || after.sq_ready_index != sent ||
        after.sq_wqe_pi != sent || after.cq_sq.cqe_ci != sent || after.cq_rq.cqe_ci != received ||
        after.last_get_wqe_idx != initialNetwork.last_get_wqe_idx ||
        after.last_dump_wqe_idx != initialNetwork.last_dump_wqe_idx || afterConsistency.sq_rsvd_index != dumps ||
        afterConsistency.cq_sq.cqe_ci != dumps ||
        afterConsistency.last_get_wqe_idx != initialConsistency.last_get_wqe_idx) {
      abortTest("SQ/RQ/notification/DUMP count mismatch");
    }
    uint32_t cqDbr = 0;
    uint32_t rqDbr = 0;
    uint32_t sqCqDbr = 0;
    cudaCheck(cudaMemcpy(&cqDbr, after.cq_rq.dbrec, sizeof(cqDbr), cudaMemcpyDeviceToHost), "read receive CQ DBR");
    cudaCheck(cudaMemcpy(&rqDbr, after.rq_dbrec, sizeof(rqDbr), cudaMemcpyDeviceToHost), "read receive QP DBR");
    cudaCheck(cudaMemcpy(&sqCqDbr, after.cq_sq.dbrec, sizeof(sqCqDbr), cudaMemcpyDeviceToHost), "read send CQ DBR");
    if (__builtin_bswap32(cqDbr) != (received & DOCA_GPUNETIO_VERBS_CQE_CI_MASK) ||
        __builtin_bswap32(rqDbr) != static_cast<uint16_t>(received + after.rq_wqe_num)) {
      abortTest("Receive credits were not fully published");
    }
    if (__builtin_bswap32(sqCqDbr) != (sent & DOCA_GPUNETIO_VERBS_CQE_CI_MASK)) {
      abortTest("Send completions were not fully published");
    }
    std::cout << "STOCK_PROGRESS rank=" << rank << " sent=" << sent << " received=" << received << " dumps=" << dumps
              << " no_get=yes rq_credits_published=yes sq_completions_published=yes experiment=" << stockExperimentName
              << std::endl;
    consistencyFactory.reset();
    factory.reset();
  }

 protected:
  void launch(int nElem, bool waitWithPoll, int nTries) {
#if defined(MSCCLPP_DOCA_STOCK_PROFILE)
    if (profileCapture) profileSubmitBegin = profileWallClock();
    kernelProxyPingPong<<<1, 1024>>>(static_cast<int*>(buffer.get()), rank, nElem, waitWithPoll, nTries, deviceResult,
#if defined(MSCCLPP_PATH_PROFILE)
                                     static_cast<PathProfileData*>(profileBuffer.get()),
                                     profileCapture ? profileLevel : 0);
#else
                                     profileCapture);
#endif
#elif defined(MSCCLPP_DOCA_STOCK_PARAMETERS)
    kernelProxyPingPongParameters<<<1, 1024>>>(static_cast<int*>(buffer.get()), rank, nElem, waitWithPoll, nTries,
                                               deviceResult, handle, consistency,
                                               static_cast<uint64_t*>(counters.get()), nativeVisibility);
#elif defined(MSCCLPP_DOCA_STOCK_NATIVE4)
    if (nativeVisibility && nElem == 1 && !waitWithPoll) {
      kernelProxyPingPong<true><<<1, 1024>>>(static_cast<int*>(buffer.get()), rank, 1, false, nTries, deviceResult);
    } else {
      kernelProxyPingPong<false>
          <<<1, 1024>>>(static_cast<int*>(buffer.get()), rank, nElem, waitWithPoll, nTries, deviceResult);
    }
#else
    kernelProxyPingPong<<<1, 1024>>>(static_cast<int*>(buffer.get()), rank, nElem, waitWithPoll, nTries, deviceResult);
#endif
    cudaCheck(cudaGetLastError(), "launch stock ping-pong");
#if defined(MSCCLPP_DOCA_STOCK_PROFILE)
    if (profileCapture) profileSubmitReturned = profileWallClock();
#endif
    cudaCheck(cudaDeviceSynchronize(), "complete stock ping-pong");
#if defined(MSCCLPP_DOCA_STOCK_PROFILE)
    if (profileCapture) profileSyncReturned = profileWallClock();
#endif
  }

  void checkPayload(const char* phase) {
    if (*result != 0) abortTest(std::string("Stock payload/poll validation failed during ") + phase);
  }

  void testPingPong(bool waitWithPoll, int nTries) {
    for (int nElem : {1, 1024, 1024 * 1024, 4 * 1024 * 1024}) {
      *result = 0;
      expectedSends += nTries;
      ++launches;
      launch(nElem, waitWithPoll, nTries);
      checkPayload("correctness");
      mpiCheck(MPI_Barrier(MPI_COMM_WORLD), "next payload rendezvous");
    }
  }

  void testPingPongPerf() {
    constexpr int nTries = 1000;
    *result = 0;
    expectedSends += 2 * nTries;
    launches += 2;
    launch(1, false, nTries);
    checkPayload("warmup");
#if defined(MSCCLPP_DOCA_STOCK_PROFILE)
    const auto profileBarrierBegin = profileWallClock();
#endif
    mpiCheck(MPI_Barrier(MPI_COMM_WORLD), "measurement rendezvous");
#if defined(MSCCLPP_DOCA_STOCK_PROFILE)
    const auto profileBarrierReturned = profileWallClock();
    profileCapture = true;
#endif

    const auto start = std::chrono::steady_clock::now();
    launch(1, false, nTries);
    mpiCheck(MPI_Barrier(MPI_COMM_WORLD), "closing measurement rendezvous");
#if defined(MSCCLPP_PATH_PROFILE)
    const auto closingEnd = profileWallClock();
#endif
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    checkPayload("measurement");
#if defined(MSCCLPP_DOCA_STOCK_PROFILE)
#if defined(MSCCLPP_PATH_PROFILE)
    PathProfileData captured{};
    cudaCheck(cudaMemcpy(&captured, profileBuffer.get(), sizeof(captured), cudaMemcpyDeviceToHost),
              "read path profile");
    reportPathProfile(captured, rank, profileLevel);
    std::ostringstream host;
    host << "PATH_HOST rank=" << rank << " pathway=lean level=" << profileLevel << " barrier=mpi"
         << " barrier_begin_ns=" << profileBarrierBegin << " barrier_end_ns=" << profileBarrierReturned
         << " submit_begin_ns=" << profileSubmitBegin << " submit_end_ns=" << profileSubmitReturned
         << " synchronize_end_ns=" << profileSyncReturned << " closing_end_ns=" << closingEnd
         << " us_per_iteration=" << static_cast<float>(elapsed) / nTries
         << " payload_bytes=4 threads=1024 iterations=1000 warmup=1000";
    std::cout << host.str() << std::endl;
#else
    StockProfileData captured{};
    cudaCheck(cudaMemcpy(&captured, profileBuffer.get(), sizeof(captured), cudaMemcpyDeviceToHost),
              "read channel profile");
    const uint32_t expectedPut = nTries - (rank == 1 ? 1 : 0);
    const uint32_t expectedWait = nTries - (rank == 0 ? 1 : 0);
    if (captured.operations[0] != expectedPut || captured.operations[1] != nTries ||
        captured.operations[2] != expectedWait || captured.eventCount != 112 ||
        captured.kernelEnd <= captured.kernelBegin) {
      abortTest("Diagnostic profile operation/event accounting mismatch");
    }
    std::cout << "STOCK_PROFILE_SUMMARY rank=" << rank << " kernel_begin_ns=" << captured.kernelBegin
              << " kernel_end_ns=" << captured.kernelEnd << " events=" << captured.eventCount
              << " puts=" << captured.operations[0] << " flushes=" << captured.operations[1]
              << " waits=" << captured.operations[2] << " sample_period=" << stockProfilePeriod
              << " diagnostic_only=yes" << std::endl;
    std::ostringstream host;
    host << "STOCK_PROFILE_HOST rank=" << rank << " barrier_begin_ns=" << profileBarrierBegin
         << " barrier_return_ns=" << profileBarrierReturned << " submit_begin_ns=" << profileSubmitBegin
         << " submit_return_ns=" << profileSubmitReturned << " synchronize_return_ns=" << profileSyncReturned;
    std::cout << host.str() << std::endl;
    for (uint32_t index = 0; index < captured.eventCount; ++index) {
      const auto& event = captured.events[index];
      std::ostringstream line;
      line << "STOCK_PROFILE_EVENT rank=" << rank << " event=" << index << " operation=" << event.operation
           << " ordinal=" << event.ordinal << " begin_ns=" << event.begin << " end_ns=" << event.end;
      std::cout << line.str() << std::endl;
    }
#endif
#endif
    if (rank == 0) {
      const float latency = static_cast<float>(elapsed) / static_cast<float>(nTries);
      mscclpp::test::reportPerfResult("latency", latency, "us/iter");
      std::ostringstream receipt;
      receipt << "STOCK_PING_PONG_PERF payload_bytes=4 threads=1024 iterations=1000 warmup=1000"
                 " allocation=cuda_dd result=mapped_host producer_fences=stock_none"
                 " timer=rank0_steady_clock closing_barrier_included=yes visibility="
              << (nativeVisibility ? "native" : "dump") << " bf=" << (blueFlame ? "on" : "off") << std::fixed
              << std::setprecision(6) << " us_per_iteration=" << latency << " experiment=" << stockExperimentName;
      std::cout << receipt.str() << std::endl;
    }
  }

 private:
  int rank = 0;
  uint64_t expectedSends = 0;
  uint64_t launches = 0;
  std::shared_ptr<void> buffer;
  std::shared_ptr<void> counters;
  std::shared_ptr<int> result;
#if defined(MSCCLPP_DOCA_STOCK_PROFILE)
  std::shared_ptr<void> profileBuffer;
  bool profileCapture = false;
  uint64_t profileSubmitBegin = 0;
  uint64_t profileSubmitReturned = 0;
  uint64_t profileSyncReturned = 0;
#if defined(MSCCLPP_PATH_PROFILE)
  int profileLevel = 1;
#endif
#endif
  int* deviceResult = nullptr;
  std::unique_ptr<mscclpp::test::PacketFactory> factory;
  std::unique_ptr<mscclpp::test::PacketFactory> consistencyFactory;
  mscclpp::test::PacketHandle handle{};
  mscclpp::test::PacketHandle consistency{};
  doca_gpu_dev_verbs_qp initialNetwork{};
  doca_gpu_dev_verbs_qp initialConsistency{};
};

TEST(PortChannelOneToOneTest, PingPongIbDocaMrcMode) { testPingPong(false, 1000); }
TEST(PortChannelOneToOneTest, PingPongIbDocaMrcModeWithPoll) { testPingPong(true, 1000); }
TEST(PortChannelOneToOneTest, PingPongStressIbDocaMrcMode) { testPingPong(false, 20000); }
PERF_TEST(PortChannelOneToOneTest, PingPongPerfIbDocaMrcMode) { testPingPongPerf(); }

int main(int argc, char* argv[]) {
  try {
    for (int index = 1; index < argc; ++index) {
      if (std::string(argv[index]) == "--help") {
        std::cout << "Stock DOCA experiment: " << stockExperimentName << "\n";
        std::cout
            << "mp_unit_doca_ping_pong_tests [--filter PingPongPerfIbDocaMrcMode] [--exclude-perf-tests]\n"
               "Two ranks, CUDA device 0, NIC mlx5_2 (MSCCLPP_DOCA_STOCK_NIC), port 1/GID 3.\n"
               "MSCCLPP_DOCA_STOCK_BF=on|off (default on); MSCCLPP_DOCA_STOCK_VISIBILITY=dump|native (default dump).\n"
               "Shared stock kernel, 1024 threads, mapped host result, 1000 warmup/1000 measured iterations.\n"
               "Rank-0 host timing includes closing barrier; native visibility is an explicit qualification.\n";
        return 0;
      }
    }
    blueFlame = policy("MSCCLPP_DOCA_STOCK_BF", "on", "off", true);
    nativeVisibility = policy("MSCCLPP_DOCA_STOCK_VISIBILITY", "native", "dump", false);
#if defined(MSCCLPP_PATH_PROFILE)
    pathProfileLevel();
#endif
    mscclpp::test::utils::initializeMPI(argc, argv);
    mpiCheck(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN), "MPI error handler");
    const int status = RUN_ALL_TESTS();
    int globalStatus = 0;
    mpiCheck(MPI_Allreduce(&status, &globalStatus, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD), "aggregate test status");
    mscclpp::test::utils::cleanupMPI();
    return globalStatus;
  } catch (const std::exception& error) {
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized) abortTest(error.what());
    std::cerr << error.what() << std::endl;
    return 1;
  }
}
