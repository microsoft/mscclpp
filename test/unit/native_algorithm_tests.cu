// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <algorithm>
#include <atomic>
#include <memory>
#include <mscclpp/algorithm.hpp>
#include <mscclpp/gpu_utils.hpp>
#include <stdexcept>
#include <vector>

#include "../framework.hpp"

namespace {

constexpr int kMaxContexts = 4096;

// Each fake context records whether the GPU work that used it had finished when the context was destroyed.
struct LifecycleTracker {
  volatile int* done = nullptr;  // mapped host memory, one flag per context, set by the kernel when it finishes
  std::atomic<int> created{0};
  std::atomic<int> destroyed{0};
  std::atomic<int> destroyedEarly{0};
  std::vector<char> destroyedId = std::vector<char>(kMaxContexts, 0);
};

__global__ void kernelSpinThenMark(volatile int* flag, long long cycles) {
  const long long start = clock64();
  while (clock64() - start < cycles) {
  }
  __threadfence_system();
  *flag = 1;
}

std::shared_ptr<mscclpp::NativeAlgorithm> makeUncachedAlgorithm(std::shared_ptr<LifecycleTracker> tracker,
                                                                long long cycles, bool throwAfterLaunch = false) {
  auto contextInit = [tracker](std::shared_ptr<mscclpp::Communicator>, const void*, void*, size_t, size_t,
                               mscclpp::DataType) -> std::shared_ptr<void> {
    const int id = tracker->created++;
    tracker->done[id] = 0;
    return std::shared_ptr<int>(new int(id), [tracker](int* p) {
      if (tracker->done[*p] == 0) tracker->destroyedEarly++;
      tracker->destroyedId[*p] = 1;
      tracker->destroyed++;
      delete p;
    });
  };
  auto launch = [tracker, cycles, throwAfterLaunch](const std::shared_ptr<void> ctx, const void*, void*, size_t, size_t,
                                                    mscclpp::DataType, mscclpp::ReduceOp, cudaStream_t stream, int, int,
                                                    const std::unordered_map<std::string, uintptr_t>&,
                                                    mscclpp::DataType) -> mscclpp::CommResult {
    const int id = *std::static_pointer_cast<int>(ctx);
    kernelSpinThenMark<<<1, 1, 0, stream>>>(tracker->done + id, cycles);
    if (throwAfterLaunch) throw std::runtime_error("launch failed after enqueuing work");
    return mscclpp::CommResult::CommSuccess;
  };
  auto keyGen = [](const void*, void*, size_t, size_t, mscclpp::DataType, bool) {
    return mscclpp::AlgorithmCtxKey::uncached();
  };
  return std::make_shared<mscclpp::NativeAlgorithm>(
      "test_uncached", "allreduce", [](std::shared_ptr<mscclpp::Communicator>) {}, launch, contextInit, keyGen);
}

std::shared_ptr<LifecycleTracker> makeTracker() {
  auto tracker = std::make_shared<LifecycleTracker>();
  int* host = nullptr;
  MSCCLPP_CUDATHROW(cudaHostAlloc(&host, kMaxContexts * sizeof(int), cudaHostAllocMapped));
  tracker->done = host;
  return tracker;
}

void freeTracker(const std::shared_ptr<LifecycleTracker>& tracker) {
  MSCCLPP_CUDATHROW(cudaFreeHost(const_cast<int*>(tracker->done)));
}

mscclpp::CommResult run(mscclpp::NativeAlgorithm& algo, cudaStream_t stream) {
  return algo.execute(nullptr, nullptr, nullptr, 0, 0, mscclpp::DataType::FLOAT32, mscclpp::ReduceOp::SUM, stream,
                      nullptr);
}

}  // namespace

TEST(NativeAlgorithmTest, UncachedContextsReleasedAfterTheirWork) {
  auto tracker = makeTracker();
  cudaStream_t stream;
  MSCCLPP_CUDATHROW(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  {
    auto algo = makeUncachedAlgorithm(tracker, 20000);
    int maxAlive = 0;
    for (int i = 0; i < 1000; ++i) {
      ASSERT_TRUE(run(*algo, stream) == mscclpp::CommResult::CommSuccess);
      if (i % 100 == 99) MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));
      maxAlive = std::max(maxAlive, tracker->created.load() - tracker->destroyed.load());
    }
    // Completed contexts are released in batches of 256, so the number alive stays bounded.
    EXPECT_LE(maxAlive, 256 + 100);
    EXPECT_GT(tracker->destroyed.load(), 0);
    algo->reset();
    EXPECT_EQ(tracker->destroyed.load(), 1000);
  }
  EXPECT_EQ(tracker->destroyedEarly.load(), 0);
  MSCCLPP_CUDATHROW(cudaStreamDestroy(stream));
  freeTracker(tracker);
}

TEST(NativeAlgorithmTest, DestructorWaitsForPendingWork) {
  auto tracker = makeTracker();
  cudaStream_t stream;
  MSCCLPP_CUDATHROW(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  {
    auto algo = makeUncachedAlgorithm(tracker, 2000000);  // long enough to still run when the algorithm goes away
    for (int i = 0; i < 8; ++i) ASSERT_TRUE(run(*algo, stream) == mscclpp::CommResult::CommSuccess);
  }
  EXPECT_EQ(tracker->destroyed.load(), 8);
  EXPECT_EQ(tracker->destroyedEarly.load(), 0);
  MSCCLPP_CUDATHROW(cudaStreamDestroy(stream));
  freeTracker(tracker);
}

TEST(NativeAlgorithmTest, CapturedContextsKeptUntilReset) {
  auto tracker = makeTracker();
  cudaStream_t stream;
  MSCCLPP_CUDATHROW(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  auto algo = makeUncachedAlgorithm(tracker, 20000);
  constexpr int kCaptured = 3;
  cudaGraph_t graph;
  MSCCLPP_CUDATHROW(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < kCaptured; ++i) ASSERT_TRUE(run(*algo, stream) == mscclpp::CommResult::CommSuccess);
  MSCCLPP_CUDATHROW(cudaStreamEndCapture(stream, &graph));
  cudaGraphExec_t exec;
  MSCCLPP_CUDATHROW(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  // Enough non-captured calls to trigger several batched releases, interleaved with graph replays. The released
  // contexts must be non-captured ones only.
  for (int i = 0; i < 700; ++i) {
    ASSERT_TRUE(run(*algo, stream) == mscclpp::CommResult::CommSuccess);
    if (i % 50 == 0) MSCCLPP_CUDATHROW(cudaGraphLaunch(exec, stream));
    if (i % 100 == 99) MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));
  }
  MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));
  EXPECT_GT(tracker->destroyed.load(), 0);
  for (int id = 0; id < kCaptured; ++id) EXPECT_EQ(static_cast<int>(tracker->destroyedId[id]), 0);
  algo->reset();
  EXPECT_EQ(tracker->destroyed.load(), tracker->created.load());
  for (int id = 0; id < kCaptured; ++id) EXPECT_EQ(static_cast<int>(tracker->destroyedId[id]), 1);
  EXPECT_EQ(tracker->destroyedEarly.load(), 0);
  MSCCLPP_CUDATHROW(cudaGraphExecDestroy(exec));
  MSCCLPP_CUDATHROW(cudaGraphDestroy(graph));
  MSCCLPP_CUDATHROW(cudaStreamDestroy(stream));
  freeTracker(tracker);
}

TEST(NativeAlgorithmTest, ThrowingLaunchDoesNotReleaseContextEarly) {
  auto tracker = makeTracker();
  cudaStream_t stream;
  MSCCLPP_CUDATHROW(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  auto algo = makeUncachedAlgorithm(tracker, 2000000, /*throwAfterLaunch=*/true);
  bool threw = false;
  try {
    run(*algo, stream);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
  EXPECT_EQ(tracker->destroyed.load(), 1);
  EXPECT_EQ(tracker->destroyedEarly.load(), 0);
  MSCCLPP_CUDATHROW(cudaStreamDestroy(stream));
  freeTracker(tracker);
}
