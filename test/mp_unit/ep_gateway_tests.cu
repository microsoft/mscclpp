// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mscclpp/ext/ep/moe_runtime.hpp>
#include <mscclpp/gpu_data_types.hpp>
#include <mscclpp/gpu_utils.hpp>
#include <thread>
#include <vector>

#include "exception.hpp"
#include "mp_unit_tests.hpp"

namespace {
using namespace mscclpp;
using namespace mscclpp::ep;
using Bf16 = bf16x2::ElementType;
constexpr int Topk = 8;
constexpr int ExpertsPerRank = 4;

class MrcSetting {
 public:
  explicit MrcSetting(const char* setting, const char* name = "MSCCLPP_EP_MRC") : name_(name) {
    const char* previous = std::getenv(name_);
    existed_ = previous != nullptr;
    if (previous) previous_ = previous;
    setenv(name_, setting, 1);
  }
  ~MrcSetting() {
    if (existed_) {
      setenv(name_, previous_.c_str(), 1);
    } else {
      unsetenv(name_);
    }
  }

 private:
  const char* name_;
  bool existed_;
  std::string previous_;
};

int activeTokens(int source, int epoch, int capacity) {
  if (epoch % 7 == 5 || (epoch % 7 == 4 && source % 2)) return 0;
  return std::min(capacity, 1 + (source * 7 + epoch * 11) % 129);
}

int expertRoute(int source, int token, int k, int epoch, int ranks, int domain) {
  const int ownDomain = source / domain * domain;
  const int remoteDomain = (ownDomain + domain) % ranks;
  const int phase = epoch % 7;
  int destination;
  if (phase == 1) {
    destination = remoteDomain + (token + k) % domain;
  } else if (phase == 2) {
    destination = ownDomain + (token + k) % domain;
  } else if (phase == 3) {
    destination = 0;
  } else {
    if (k == 5) return -1;
    if (k == 6) return ranks == domain ? -1 : ranks * ExpertsPerRank + 3;
    destination = (source + token + (k == 4 ? 1 : k) + epoch) % ranks;
  }
  return destination * ExpertsPerRank + (k == 4 ? 1 : k) % ExpertsPerRank;
}

float inputValue(int source, int token, int h, int epoch) {
  if (h == 0) return static_cast<float>(token);
  if (h == 1) return static_cast<float>(source);
  return static_cast<float>((source * 11 + token * 3 + h + epoch * 7) % 33 - 16) / 8.0f;
}

float routeWeight(int k, int epoch) { return static_cast<float>(1 + (k + epoch) % 7) / 16.0f; }

float expertValue(int source, int token, int h, int epoch, int expert) {
  return static_cast<float>(
      static_cast<Bf16>(inputValue(source, token, h, epoch) + static_cast<float>(expert % ExpertsPerRank + 1) / 4.0f));
}

class ScopedStream {
 public:
  ScopedStream() { MSCCLPP_CUDATHROW(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }
  ~ScopedStream() {
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
  }
  ScopedStream(const ScopedStream&) = delete;
  ScopedStream& operator=(const ScopedStream&) = delete;
  cudaStream_t get() const { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

template <typename F>
bool rejected(F&& operation, const char* expectedSubstring = nullptr) {
  try {
    operation();
  } catch (const EPException& error) {
    std::cerr << "expected rejection: " << error.what() << '\n';
    if (expectedSubstring != nullptr && std::strstr(error.what(), expectedSubstring) == nullptr) {
      std::cerr << "rejection message missing expected substring: " << expectedSubstring << '\n';
      return false;
    }
    return true;
  }
  return false;
}

void gatewayReference(Communicator& communicator, int capacity, int hidden, int epochs, CombineMode mode,
                      DataType wireType, bool mrc, int qpsPerPeer = 1) {
  MrcSetting setting(mrc ? "1" : "0");
  const int rank = gEnv->rank;
  const int ranks = gEnv->worldSize;
  const int domain = communicator.bootstrap()->getNranksPerIpcDomain();
  const int experts = ranks * ExpertsPerRank;
  MoERuntime runtime(communicator, MoEMode::LATENCY, capacity, hidden, experts, Topk, DispatchLayout::RANK_MAJOR, mode,
                     qpsPerPeer, 8, wireType);
  runtime.initialize();
  ScopedStream scopedStream;
  cudaStream_t stream = scopedStream.get();
  {
    const size_t rows = static_cast<size_t>(ranks) * capacity;
    GpuBuffer<Bf16> input(static_cast<size_t>(capacity) * hidden), output(static_cast<size_t>(capacity) * hidden);
    GpuBuffer<int64_t> ids(static_cast<size_t>(capacity) * Topk);
    GpuBuffer<float> weights(static_cast<size_t>(capacity) * Topk);
    GpuBuffer<int> counts(ranks);
    std::vector<Bf16> hostInput(input.nelems()), payload(rows * hidden), hostOutput(output.nelems());
    std::vector<int64_t> hostIds(ids.nelems());
    std::vector<float> hostWeights(weights.nelems()), receivedWeights(rows * Topk);
    std::vector<int> receivedIds(rows * Topk), receivedCounts(ranks);
    std::vector<Bf16> expertOutput(rows * hidden * (mode == CombineMode::DIRECT_SEND ? Topk : 1));
    for (int epoch = 0; epoch < epochs; ++epoch) {
      const bool localIds = epoch % 2 != 0;
      for (int token = 0; token < capacity; ++token) {
        for (int h = 0; h < hidden; ++h) {
          hostInput[static_cast<size_t>(token) * hidden + h] = static_cast<Bf16>(inputValue(rank, token, h, epoch));
        }
        for (int k = 0; k < Topk; ++k) {
          hostIds[static_cast<size_t>(token) * Topk + k] = expertRoute(rank, token, k, epoch, ranks, domain);
          hostWeights[static_cast<size_t>(token) * Topk + k] = routeWeight(k, epoch);
        }
      }
      MSCCLPP_CUDATHROW(cudaMemcpyAsync(input.data(), hostInput.data(), hostInput.size() * sizeof(Bf16),
                                        cudaMemcpyHostToDevice, stream));
      MSCCLPP_CUDATHROW(cudaMemcpyAsync(ids.data(), hostIds.data(), hostIds.size() * sizeof(int64_t),
                                        cudaMemcpyHostToDevice, stream));
      MSCCLPP_CUDATHROW(cudaMemcpyAsync(weights.data(), hostWeights.data(), hostWeights.size() * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
      LatencyDispatchRequest dispatch{};
      dispatch.output = runtime.dispatchOutputBuffer();
      dispatch.outputTopkIdx = static_cast<int*>(runtime.outputTopkIdsBuffer());
      dispatch.outputTopkWeights = static_cast<float*>(runtime.outputTopkWeightsBuffer());
      dispatch.outputCount = counts.data();
      dispatch.input = input.data();
      dispatch.topkIdx = ids.data();
      dispatch.topkWeights = weights.data();
      dispatch.numTokens = activeTokens(rank, epoch, capacity);
      dispatch.maxTokensPerRank = capacity;
      dispatch.stream = stream;
      dispatch.emitLocalExpertIds = localIds;
      if (epoch % 11 == rank) std::this_thread::sleep_for(std::chrono::milliseconds(2));
      auto handle = runtime.dispatch(DispatchRequest{dispatch});
      MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));
      gpuMemcpy(payload.data(), static_cast<Bf16*>(dispatch.output), payload.size(), cudaMemcpyDeviceToHost);
      gpuMemcpy(receivedIds.data(), dispatch.outputTopkIdx, receivedIds.size(), cudaMemcpyDeviceToHost);
      gpuMemcpy(receivedWeights.data(), dispatch.outputTopkWeights, receivedWeights.size(), cudaMemcpyDeviceToHost);
      gpuMemcpy(receivedCounts.data(), counts.data(), receivedCounts.size(), cudaMemcpyDeviceToHost);
      bool correct = true;
      std::fill(expertOutput.begin(), expertOutput.end(), static_cast<Bf16>(0));
      for (int source = 0; source < ranks; ++source) {
        std::vector<bool> expected(capacity, false), seen(capacity, false);
        for (int token = 0; token < activeTokens(source, epoch, capacity); ++token) {
          for (int k = 0; k < Topk; ++k) {
            const int expert = expertRoute(source, token, k, epoch, ranks, domain);
            if (expert >= rank * ExpertsPerRank && expert < (rank + 1) * ExpertsPerRank) expected[token] = true;
          }
        }
        const int expectedCount = std::count(expected.begin(), expected.end(), true);
        correct &= receivedCounts[source] == expectedCount;
        for (int slot = 0; slot < capacity; ++slot) {
          const size_t row = static_cast<size_t>(source) * capacity + slot;
          const int token = slot < expectedCount ? static_cast<int>(static_cast<float>(payload[row * hidden])) : -1;
          if (slot < expectedCount) {
            if (token < 0 || token >= capacity || !expected[token] || seen[token]) {
              correct = false;
              continue;
            }
            seen[token] = true;
            for (int h = 0; h < hidden; ++h) {
              correct &= static_cast<float>(payload[row * hidden + h]) == inputValue(source, token, h, epoch);
            }
          }
          for (int k = 0; k < Topk; ++k) {
            const int expert = token < 0 ? -1 : expertRoute(source, token, k, epoch, ranks, domain);
            const bool valid = expert >= rank * ExpertsPerRank && expert < (rank + 1) * ExpertsPerRank;
            correct &= receivedIds[row * Topk + k] == (valid ? (localIds ? expert % ExpertsPerRank : expert) : -1);
            correct &= receivedWeights[row * Topk + k] == (valid ? routeWeight(k, epoch) : 0.0f);
          }
          if (token < 0) continue;
          for (int h = 0; h < hidden; ++h) {
            float partial = 0;
            for (int k = 0; k < Topk; ++k) {
              const int expert = expertRoute(source, token, k, epoch, ranks, domain);
              if (expert < rank * ExpertsPerRank || expert >= (rank + 1) * ExpertsPerRank) continue;
              const float value = expertValue(source, token, h, epoch, expert);
              if (mode == CombineMode::DIRECT_SEND) {
                expertOutput[(row * Topk + k) * hidden + h] = static_cast<Bf16>(value);
              } else {
                partial += value * routeWeight(k, epoch);
              }
            }
            if (mode == CombineMode::RANK_LOCAL_REDUCE) expertOutput[row * hidden + h] = static_cast<Bf16>(partial);
          }
        }
      }
      int localCorrect = correct, allCorrect = 0;
      MPI_Allreduce(&localCorrect, &allCorrect, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
      if (!allCorrect) std::cerr << "dispatch epoch=" << epoch << " rank=" << rank << '\n';
      ASSERT_EQ(allCorrect, 1);
      MSCCLPP_CUDATHROW(cudaMemcpyAsync(runtime.combineInputBuffer(), expertOutput.data(),
                                        expertOutput.size() * sizeof(Bf16), cudaMemcpyHostToDevice, stream));
      LatencyCombineRequest combine{};
      combine.output = output.data();
      combine.input = runtime.combineInputBuffer();
      combine.handle = handle;
      combine.stream = stream;
      if (epoch % 13 == rank) std::this_thread::sleep_for(std::chrono::milliseconds(2));
      runtime.combine(CombineRequest{combine});
      MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));
      gpuMemcpy(hostOutput.data(), output.data(), hostOutput.size(), cudaMemcpyDeviceToHost);
      correct = true;
      for (int token = 0; token < dispatch.numTokens; ++token) {
        for (int h = 0; h < hidden; ++h) {
          float domainSums[2] = {};
          for (int destination = 0; destination < ranks; ++destination) {
            float partial = 0;
            for (int k = 0; k < Topk; ++k) {
              const int expert = expertRoute(rank, token, k, epoch, ranks, domain);
              if (expert < destination * ExpertsPerRank || expert >= (destination + 1) * ExpertsPerRank) continue;
              partial += expertValue(rank, token, h, epoch, expert) * routeWeight(k, epoch);
            }
            if (mode == CombineMode::RANK_LOCAL_REDUCE) partial = static_cast<float>(static_cast<Bf16>(partial));
            domainSums[destination / domain] += partial;
          }
          const int ownDomain = rank / domain;
          const int remoteDomain = 1 - ownDomain;
          if (ranks != domain && wireType == DataType::BFLOAT16) {
            domainSums[remoteDomain] = static_cast<float>(static_cast<Bf16>(domainSums[remoteDomain]));
          }
          const float expected = static_cast<float>(static_cast<Bf16>(domainSums[0] + domainSums[1]));
          const float actual = static_cast<float>(hostOutput[static_cast<size_t>(token) * hidden + h]);
          if (actual != expected && correct) {
            std::cerr << "combine mismatch epoch=" << epoch << " rank=" << rank << " token=" << token << " h=" << h
                      << " expected=" << expected << " actual=" << actual << '\n';
          }
          correct &= actual == expected;
        }
      }
      localCorrect = correct;
      MPI_Allreduce(&localCorrect, &allCorrect, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
      ASSERT_EQ(allCorrect, 1);
    }
    communicator.bootstrap()->barrier();
  }
  MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));
  runtime.close();
  communicator.bootstrap()->barrier();
}
}  // namespace

class EpMrcGatewayTest : public CommunicatorTestBase {
 protected:
  void SetUp() override {
    REQUIRE_IBVERBS;
    CommunicatorTestBase::SetUp();
    if (gEnv->worldSize != 2 * communicator->bootstrap()->getNranksPerIpcDomain()) {
      SKIP_TEST() << "Requires two equal IPC domains";
    }
    cudaDeviceProp properties{};
    MSCCLPP_CUDATHROW(cudaGetDeviceProperties(&properties, rankToLocalRank(gEnv->rank)));
    if (properties.major < 9) {
      SKIP_TEST() << "Requires CUDA SM90 or newer GPU";
    }
    char pci[32]{};
    MSCCLPP_CUDATHROW(cudaDeviceGetPCIBusId(pci, sizeof(pci), rankToLocalRank(gEnv->rank)));
    std::cout << "gateway rank=" << gEnv->rank << " local_device=" << rankToLocalRank(gEnv->rank)
              << " ipc_ranks=" << communicator->bootstrap()->getNranksPerIpcDomain() << " pci=" << pci << " uuid=";
    for (unsigned char byte : properties.uuid.bytes) {
      std::cout << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(byte);
    }
    std::cout << std::dec << '\n';
  }

  void TearDown() override {
    cudaDeviceSynchronize();
    CommunicatorTestBase::TearDown();
  }
};

TEST(EpMrcGatewayTest, MixedRoutesWeightedDirectAndReuse) {
  REQUIRE_GPUNETIO_SDK;
  gatewayReference(*communicator, 129, 1024, 14, CombineMode::DIRECT_SEND, DataType::FLOAT32, true);
}

TEST(EpMrcGatewayTest, RankLocalBf16WireAndReuse) {
  REQUIRE_GPUNETIO_SDK;
  gatewayReference(*communicator, 33, 256, 14, CombineMode::RANK_LOCAL_REDUCE, DataType::BFLOAT16, true);
}

TEST(EpMrcGatewayTest, CreditTurnoverAndSubmissionSkew) {
  REQUIRE_GPUNETIO_SDK;
  gatewayReference(*communicator, 129, 1024, 140, CombineMode::DIRECT_SEND, DataType::BFLOAT16, true);
}

TEST(EpMrcGatewayTest, SmallAndWide) {
  REQUIRE_GPUNETIO_SDK;
  gatewayReference(*communicator, 1, 256, 7, CombineMode::DIRECT_SEND, DataType::FLOAT32, true);
  gatewayReference(*communicator, 33, 7168, 7, CombineMode::RANK_LOCAL_REDUCE, DataType::FLOAT32, true);
}

TEST(EpMrcGatewayTest, FourQpsDefaultShapeAndReuse) {
  REQUIRE_GPUNETIO_SDK;
  gatewayReference(*communicator, 128, 7168, 14, CombineMode::RANK_LOCAL_REDUCE, DataType::FLOAT32, true, 4);
}

TEST(EpMrcGatewayTest, WorkerBlockLimitsAndChangingTraffic) {
  REQUIRE_GPUNETIO_SDK;
  for (const char* blocks : {"1", "3", "7"}) {
    MrcSetting workers(blocks, "MSCCLPP_EP_MRC_WORKER_BLOCKS");
    gatewayReference(*communicator, 1, 256, 7, CombineMode::DIRECT_SEND, DataType::FLOAT32, true, 4);
    gatewayReference(*communicator, 33, 7168, 14, CombineMode::RANK_LOCAL_REDUCE, DataType::FLOAT32, true, 4);
  }
}

TEST(EpMrcGatewayTest, WindowTailsAndIntermediateQpCounts) {
  REQUIRE_GPUNETIO_SDK;
  gatewayReference(*communicator, 129, 1024, 70, CombineMode::DIRECT_SEND, DataType::BFLOAT16, true, 3);
  gatewayReference(*communicator, 33, 7168, 14, CombineMode::RANK_LOCAL_REDUCE, DataType::BFLOAT16, true, 2);
}

TEST(EpMrcGatewayTest, ImplicitVisibilityAndWindowTails) {
  REQUIRE_GPUNETIO_SDK;
  MrcSetting visibility("implicit", "MSCCLPP_EP_MRC_RECEIVE_VISIBILITY");
  gatewayReference(*communicator, 128, 7168, 14, CombineMode::RANK_LOCAL_REDUCE, DataType::FLOAT32, true, 4);
  gatewayReference(*communicator, 129, 1024, 70, CombineMode::DIRECT_SEND, DataType::BFLOAT16, true, 3);
  gatewayReference(*communicator, 33, 7168, 14, CombineMode::RANK_LOCAL_REDUCE, DataType::BFLOAT16, true, 2);
}

TEST(EpMrcGatewayTest, DeeperWindowsSkewCreditTurnoverAndReuse) {
  REQUIRE_GPUNETIO_SDK;
  for (const char* depth : {"2", "3", "8"}) {
    MrcSetting window(depth, "MSCCLPP_EP_MRC_WINDOW_DEPTH");
    gatewayReference(*communicator, 128, 7168, 14, CombineMode::RANK_LOCAL_REDUCE, DataType::FLOAT32, true, 4);
    gatewayReference(*communicator, 129, 7168, 14, CombineMode::DIRECT_SEND, DataType::BFLOAT16, true, 1);
    gatewayReference(*communicator, 129, 1024, 14, CombineMode::DIRECT_SEND, DataType::BFLOAT16, true, 3);
  }
}

TEST(EpMrcGatewayTest, DeeperWindowsCollectiveRejections) {
  MrcSetting mrc("1");
  for (const char* value : {"0", "9", "64", "01", " 2", "2"}) {
    MrcSetting window(gEnv->rank == 0 ? value : "1", "MSCCLPP_EP_MRC_WINDOW_DEPTH");
    EXPECT_TRUE(rejected([&] {
      MoERuntime runtime(*communicator, MoEMode::LATENCY, 33, 256, gEnv->worldSize * ExpertsPerRank, Topk,
                         DispatchLayout::RANK_MAJOR, CombineMode::RANK_LOCAL_REDUCE, 1);
      runtime.initialize();
    }));
  }
}

TEST(EpMrcGatewayTest, CollectiveVisibilityRejections) {
  MrcSetting mrc("1");
  for (const char* value : {"", "Explicit", "implicit ", "implicit"}) {
    MrcSetting visibility(gEnv->rank == 0 ? value : "explicit", "MSCCLPP_EP_MRC_RECEIVE_VISIBILITY");
    EXPECT_TRUE(rejected([&] {
      MoERuntime runtime(*communicator, MoEMode::LATENCY, 33, 256, gEnv->worldSize * ExpertsPerRank, Topk,
                         DispatchLayout::RANK_MAJOR, CombineMode::RANK_LOCAL_REDUCE, 1);
      runtime.initialize();
    }));
  }
  MrcSetting disabled("0");
  MrcSetting visibility("implicit", "MSCCLPP_EP_MRC_RECEIVE_VISIBILITY");
  EXPECT_TRUE(rejected([&] {
    MoERuntime runtime(*communicator, MoEMode::LATENCY, 33, 256, gEnv->worldSize * ExpertsPerRank, Topk,
                       DispatchLayout::RANK_MAJOR, CombineMode::RANK_LOCAL_REDUCE, 1);
    runtime.initialize();
  }));
}

TEST(EpMrcGatewayTest, DirectExchangeExplicitAndImplicitReuse) {
  REQUIRE_GPUNETIO_SDK;
  for (const char* exchangeMode : {"direct", "direct-fused"}) {
    MrcSetting mode(exchangeMode, "MSCCLPP_EP_MRC_EXCHANGE_MODE");
    for (const char* vis : {"explicit", "implicit"}) {
      MrcSetting visibility(vis, "MSCCLPP_EP_MRC_RECEIVE_VISIBILITY");
      gatewayReference(*communicator, 128, 7168, 14, CombineMode::RANK_LOCAL_REDUCE, DataType::FLOAT32, true, 4);
      gatewayReference(*communicator, 129, 1024, 70, CombineMode::DIRECT_SEND, DataType::BFLOAT16, true, 3);
      gatewayReference(*communicator, 33, 7168, 14, CombineMode::RANK_LOCAL_REDUCE, DataType::BFLOAT16, true, 2);
      gatewayReference(*communicator, 1, 256, 7, CombineMode::DIRECT_SEND, DataType::FLOAT32, true, 1);
    }
  }
}

TEST(EpMrcGatewayTest, DirectExchangeCollectiveRejections) {
  MrcSetting mrc("1");
  for (const char* value : {"", "Direct", "direct ", "direct", "direct-fused"}) {
    MrcSetting mode(gEnv->rank == 0 ? value : "windowed", "MSCCLPP_EP_MRC_EXCHANGE_MODE");
    EXPECT_TRUE(rejected([&] {
      MoERuntime runtime(*communicator, MoEMode::LATENCY, 33, 256, gEnv->worldSize * ExpertsPerRank, Topk,
                         DispatchLayout::RANK_MAJOR, CombineMode::RANK_LOCAL_REDUCE, 1);
      runtime.initialize();
    }));
  }
  MrcSetting disabled("0");
  MrcSetting mode("direct", "MSCCLPP_EP_MRC_EXCHANGE_MODE");
  EXPECT_TRUE(rejected([&] {
    MoERuntime runtime(*communicator, MoEMode::LATENCY, 33, 256, gEnv->worldSize * ExpertsPerRank, Topk,
                       DispatchLayout::RANK_MAJOR, CombineMode::RANK_LOCAL_REDUCE, 1);
    runtime.initialize();
  }));
}

TEST(EpMrcGatewayTest, CollectiveConfigurationRejections) {
  MrcSetting setting("1");
  for (int variant = 0; variant < 4; ++variant) {
    if (variant == 2 && gEnv->rank == 0) setenv("MSCCLPP_EP_MRC", "0", 1);
    EXPECT_TRUE(rejected([&] {
      MoERuntime runtime(*communicator, MoEMode::LATENCY, variant == 0 && gEnv->rank == 0 ? 34 : 33, 256,
                         gEnv->worldSize * ExpertsPerRank, Topk, DispatchLayout::RANK_MAJOR,
                         CombineMode::RANK_LOCAL_REDUCE, variant == 1 ? 5 : (variant == 3 && gEnv->rank == 0 ? 4 : 1));
      runtime.initialize();
    }));
    setenv("MSCCLPP_EP_MRC", "1", 1);
  }
}

TEST(EpMrcGatewayTest, RequestScopeRejections) {
  REQUIRE_GPUNETIO_SDK;
  MrcSetting setting("1");
  MoERuntime runtime(*communicator, MoEMode::LATENCY, 33, 256, gEnv->worldSize * ExpertsPerRank, Topk,
                     DispatchLayout::RANK_MAJOR, CombineMode::RANK_LOCAL_REDUCE, 1);
  runtime.initialize();
  GpuBuffer<Bf16> input(33 * 256), output(33 * 256);
  GpuBuffer<int> counts(gEnv->worldSize);
  GpuBuffer<int64_t> ids(33 * Topk);
  LatencyDispatchRequest dispatch{};
  dispatch.output = runtime.dispatchOutputBuffer();
  dispatch.outputTopkIdx = static_cast<int*>(runtime.outputTopkIdsBuffer());
  dispatch.outputTopkWeights = static_cast<float*>(runtime.outputTopkWeightsBuffer());
  dispatch.outputCount = counts.data();
  dispatch.input = input.data();
  dispatch.topkIdx = ids.data();
  dispatch.maxTokensPerRank = 33;
  for (int variant = 0; variant < 3; ++variant) {
    auto invalid = dispatch;
    if (variant == 0) invalid.quant.dispatchDataType = DispatchDataType::FP8_E4M3_STATIC;
    if (variant == 1) invalid.maxTokensPerRank = 32;
    if (variant == 2) invalid.numBlocks = 16;
    EXPECT_TRUE(rejected([&] { (void)runtime.dispatch(DispatchRequest{invalid}); }, "MRC"));
  }
  auto handle = runtime.dispatch(DispatchRequest{dispatch});
  EXPECT_TRUE(rejected([&] { (void)runtime.dispatch(DispatchRequest{dispatch}); }, "combine"));
  LatencyCombineRequest combine{};
  combine.output = output.data();
  combine.input = runtime.combineInputBuffer();
  combine.handle = handle;
  ScopedStream scopedOther;
  cudaStream_t other = scopedOther.get();
  combine.stream = other;
  EXPECT_TRUE(rejected([&] { runtime.combine(CombineRequest{combine}); }, "stream"));
  combine.stream = nullptr;
  runtime.combine(CombineRequest{combine});
  MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
  dispatch.stream = other;
  EXPECT_TRUE(rejected([&] { (void)runtime.dispatch(DispatchRequest{dispatch}); }, "stream"));
  MSCCLPP_CUDATHROW(cudaStreamBeginCapture(other, cudaStreamCaptureModeGlobal));
  EXPECT_TRUE(rejected([&] { (void)runtime.dispatch(DispatchRequest{dispatch}); }, "eager"));
  cudaGraph_t graph;
  MSCCLPP_CUDATHROW(cudaStreamEndCapture(other, &graph));
  MSCCLPP_CUDATHROW(cudaGraphDestroy(graph));
  runtime.close();
  communicator->bootstrap()->barrier();
}

class EpGatewayIpcTest : public CommunicatorTestBase {
 protected:
  void SetUp() override {
    CommunicatorTestBase::SetUp();
    if (gEnv->worldSize != communicator->bootstrap()->getNranksPerIpcDomain()) {
      SKIP_TEST() << "Requires one IPC domain";
    }
    cudaDeviceProp properties{};
    MSCCLPP_CUDATHROW(cudaGetDeviceProperties(&properties, rankToLocalRank(gEnv->rank)));
    if (properties.major < 9) {
      SKIP_TEST() << "Requires CUDA SM90 or newer GPU";
    }
  }
};

TEST(EpGatewayIpcTest, PreservedBf16Reference) {
  gatewayReference(*communicator, 33, 256, 7, CombineMode::DIRECT_SEND, DataType::FLOAT32, false);
}
