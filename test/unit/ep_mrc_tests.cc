// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

#include "../framework.hpp"
#include "gateway_workers.hpp"
#include "mrc_exchange.hpp"
#include "mrc_settings.hpp"

namespace {
struct WindowAdapter {
  explicit WindowAdapter(int width) : qps(width) {}
  int qps;
  int outstanding = 0;
  int windows = 0;
  int barriers = 0;
  size_t transferred = 0;
  size_t baseDestination = 4096;
  size_t baseSource = 8192;
  std::vector<int> windowSizes;
  std::vector<int> perQp = std::vector<int>(qps);
  int progressCalls = 0;

  int width() const { return qps; }
  void begin() {
    EXPECT_EQ(outstanding, 0);
    ++barriers;
    transferred = 0;
  }
  void post(int q, size_t destination, size_t source, size_t bytes) {
    EXPECT_EQ(q, outstanding % qps);
    EXPECT_TRUE(q < qps);
    EXPECT_EQ(destination, baseDestination + transferred);
    EXPECT_EQ(source, baseSource + transferred);
    EXPECT_TRUE(bytes > 0 && bytes <= mscclpp::ep::MrcChunkBytes);
    transferred += bytes;
    ++outstanding;
    ++perQp[q];
    EXPECT_LE(perQp[q], mscclpp::ep::MrcMaxWindowDepth);
  }
  void progress() { ++progressCalls; }
  void finish(int count) {
    EXPECT_EQ(std::min(outstanding, qps), count);
    windowSizes.push_back(outstanding);
    for (auto& pending : perQp) pending = 0;
    outstanding = 0;
    ++windows;
  }
};
}  // namespace

TEST(EpMrcExchangeTest, BoundedWindowsTailsAndReuse) {
  using namespace mscclpp::ep;
  for (int qps = 1; qps <= 4; ++qps) {
    WindowAdapter adapter(qps);
    for (size_t bytes : {size_t{0}, size_t{1}, MrcChunkBytes, MrcChunkBytes + 1, 7 * MrcChunkBytes + 17}) {
      const int previousWindows = adapter.windows;
      exchangeMrcBatches(adapter, adapter.baseDestination, adapter.baseSource, bytes);
      EXPECT_EQ(adapter.outstanding, 0);
      EXPECT_EQ(adapter.transferred, bytes);
      const size_t chunks = (bytes + MrcChunkBytes - 1) / MrcChunkBytes;
      EXPECT_EQ(adapter.windows - previousWindows, static_cast<int>((chunks + qps - 1) / qps));
    }
    EXPECT_EQ(adapter.barriers, 5);
  }
}

TEST(EpMrcExchangeTest, DefaultShapePreservesBytesAndConsumptionBoundaries) {
  using namespace mscclpp::ep;
  WindowAdapter adapter(4);
  exchangeMrcBatches(adapter, adapter.baseDestination, adapter.baseSource, 1152);
  exchangeMrcBatches(adapter, adapter.baseDestination, adapter.baseSource, 1851392);
  exchangeMrcBatches(adapter, adapter.baseDestination, adapter.baseSource, 3670016);
  EXPECT_TRUE(adapter.windowSizes == std::vector<int>({1, 4, 4, 4, 4, 4, 2}));
  EXPECT_EQ(adapter.barriers, 3);
  EXPECT_EQ(adapter.outstanding, 0);
}

TEST(EpMrcSettingsTest, ExplicitDefaultAndStrictOptIn) {
  using mscclpp::ep::parseMrcReceiveVisibility;
  EXPECT_EQ(parseMrcReceiveVisibility(nullptr), 0);
  EXPECT_EQ(parseMrcReceiveVisibility("explicit"), 0);
  EXPECT_EQ(parseMrcReceiveVisibility("implicit"), 1);
  for (const char* invalid : {"", "Implicit", "EXPLICIT", " implicit", "implicit ", "1", "auto"}) {
    EXPECT_EQ(parseMrcReceiveVisibility(invalid), -1);
  }
}

TEST(EpMrcExchangeTest, DeeperWindowsBoundCreditsAndPreservePhaseReuse) {
  using namespace mscclpp::ep;
  for (int qps = 1; qps <= 4; ++qps) {
    for (int depth : {1, 2, 3, MrcMaxWindowDepth}) {
      WindowAdapter adapter(qps);
      for (int epoch = 0; epoch < 3; ++epoch) {
        for (size_t bytes : {size_t{0}, size_t{1152}, 1851392ul, 3670016ul, 65 * MrcChunkBytes + 1}) {
          const int before = adapter.windows;
          exchangeMrcBatches(adapter, adapter.baseDestination, adapter.baseSource, bytes, depth);
          const size_t chunks = (bytes + MrcChunkBytes - 1) / MrcChunkBytes;
          EXPECT_EQ(adapter.windows - before, static_cast<int>((chunks + qps * depth - 1) / (qps * depth)));
          EXPECT_EQ(adapter.transferred, bytes);
          EXPECT_EQ(adapter.outstanding, 0);
        }
      }
      EXPECT_EQ(adapter.barriers, 15);
      EXPECT_EQ(adapter.progressCalls > 0, depth > 1);
    }
  }
}

TEST(EpMrcSettingsTest, StrictBoundedWindowDepth) {
  using mscclpp::ep::parseMrcWindowDepth;
  EXPECT_EQ(parseMrcWindowDepth(nullptr), 1);
  EXPECT_EQ(parseMrcWindowDepth("1"), 1);
  EXPECT_EQ(parseMrcWindowDepth("3"), 3);
  EXPECT_EQ(parseMrcWindowDepth("8"), 8);
  for (const char* invalid : {"", "0", "9", "64", "01", "-1", "+2", " 2", "2 ", "auto"}) {
    EXPECT_EQ(parseMrcWindowDepth(invalid), -1);
  }
}

TEST(EpMrcWorkersTest, StageBudgetsAndStripedCoverage) {
  using namespace mscclpp::ep;
  for (bool dispatch : {false, true}) {
    for (int tokens : {0, 1, 3, 17, 33, 128, 129}) {
      for (int groups : {1, 2, 4, 15, 16}) {
        for (int limit : {0, 1, 3, 7}) {
          for (int stage = 0; stage < 5; ++stage) {
            const int blocks = stagedGatewayBlocks(dispatch, stage, tokens, 129, groups, 130, 9, 8, limit);
            const bool local = stage == (dispatch ? 0 : 3);
            const bool remote = stage == (dispatch ? 3 : 1);
            EXPECT_TRUE(blocks > 0 && blocks <= 8 && (limit == 0 || blocks <= limit));
            if (!local && !remote) {
              EXPECT_EQ(blocks, 1);
              continue;
            }
            const int work = local ? tokens : 129;
            EXPECT_EQ(blocks, std::min({std::max(1, (work + groups - 1) / groups), 8, limit > 0 ? limit : 130}));
            std::vector<int> visits(work, 0);
            for (int block = 0; block < blocks; ++block) {
              for (int group = 0; group < groups; ++group) {
                const GatewayWorker worker(block, blocks, group, groups);
                for (int token = worker.first; token < work; token += worker.stride) ++visits[token];
              }
            }
            for (int count : visits) EXPECT_EQ(count, 1);
          }
        }
      }
    }
  }
  EXPECT_EQ(stagedGatewayBlocks(false, 1, 1, 4096, 2, 3, 8, 8, 0), 3);
  EXPECT_EQ(stagedGatewayBlocks(false, 1, 1, 4096, 2, 128, 2, 8, 0), 2);
}

TEST(EpMrcWorkersTest, LastForwarderJoinsIdleWorkersAndRepeatedEpochs) {
  using namespace mscclpp::ep;
  struct Completion {
    std::atomic<int> completed{0};
    std::atomic<int> publications{0};
    std::atomic<bool> early{false};
    std::vector<std::atomic<int>>& payload;
    std::vector<int> signals{4, 4, 4, 4};
    int epoch = 0;
    std::atomic<int> ready{0};

    int arrive() { return completed.fetch_add(1, std::memory_order_acq_rel); }
    void publish() {
      for (auto& row : payload) {
        if (row.load(std::memory_order_relaxed) != epoch) early.store(true);
      }
      for (auto& signal : signals) signal = 0;
      ++publications;
      ready.store(epoch, std::memory_order_release);
    }
  };
  for (int workers : {1, 2, 7, 17}) {
    for (int tokens : {0, 1, 3, 33, 129}) {
      std::vector<std::atomic<int>> payload(tokens);
      for (auto& row : payload) row.store(0);
      Completion completion{{0}, {0}, {false}, payload};
      for (int epoch = 1; epoch <= 8; ++epoch) {
        completion.completed.store(0);
        completion.epoch = epoch;
        std::fill(completion.signals.begin(), completion.signals.end(), epoch);
        std::atomic<int> elected{0};
        std::vector<std::thread> threads;
        for (int block = workers - 1; block >= 0; --block) {
          threads.emplace_back([&, block] {
            for (int group = 0; group < 4; ++group) {
              const GatewayWorker worker(block, workers, group, 4);
              for (int token = worker.first; token < tokens; token += worker.stride) {
                payload[token].fetch_add(1, std::memory_order_relaxed);
              }
            }
            if (block == 0) std::this_thread::yield();
            if (completeGatewayForwarder(completion, workers)) ++elected;
          });
        }
        for (auto& thread : threads) thread.join();
        EXPECT_EQ(completion.completed.load(), workers);
        EXPECT_EQ(elected.load(), 1);
        EXPECT_EQ(completion.publications.load(), epoch);
        EXPECT_EQ(completion.ready.load(std::memory_order_acquire), epoch);
        EXPECT_TRUE(!completion.early.load());
        for (int signal : completion.signals) EXPECT_EQ(signal, 0);
        for (auto& row : payload) EXPECT_EQ(row.load(), epoch);
      }
    }
  }
}

TEST(EpMrcSettingsTest, WorkerBlockLimit) {
  using mscclpp::ep::parseMrcWorkerBlocks;
  EXPECT_EQ(parseMrcWorkerBlocks(nullptr), 0);
  EXPECT_EQ(parseMrcWorkerBlocks("1"), 1);
  EXPECT_EQ(parseMrcWorkerBlocks("7"), 7);
  EXPECT_EQ(parseMrcWorkerBlocks("128"), 128);
  for (const char* invalid : {"", "0", "-1", "129", " 1", "1 ", "auto", "99999999999999999999999"}) {
    EXPECT_EQ(parseMrcWorkerBlocks(invalid), -1);
  }
}
