// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mscclpp/gpunetio_immediate_device.hpp>
#include <numeric>
#include <ostream>
#include <thread>
#include <vector>

#include "../framework.hpp"
#include "codec/epcc_fused_codec.cuh"
#include "codec/epcd_fused_codec.cuh"
#include "common/mrc_ll16_ring.cuh"
#include "gateway_workers.hpp"
#include "mrc_exchange.hpp"
#include "mrc_settings.hpp"

namespace mscclpp::ep::codec {
inline std::ostream& operator<<(std::ostream& os, EpccStatus status) { return os << static_cast<uint32_t>(status); }
inline std::ostream& operator<<(std::ostream& os, EpccTokenMode mode) { return os << static_cast<uint32_t>(mode); }
inline std::ostream& operator<<(std::ostream& os, EpcdStatus status) { return os << static_cast<uint32_t>(status); }
inline std::ostream& operator<<(std::ostream& os, EpcdMode mode) { return os << static_cast<uint32_t>(mode); }
}  // namespace mscclpp::ep::codec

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

TEST(EpMrcSettingsTest, StrictExchangeMode) {
  using mscclpp::ep::parseMrcExchangeMode;
  EXPECT_EQ(parseMrcExchangeMode(nullptr), 0);
  EXPECT_EQ(parseMrcExchangeMode("windowed"), 0);
  EXPECT_EQ(parseMrcExchangeMode("direct"), 1);
  EXPECT_EQ(parseMrcExchangeMode("direct-fused"), 2);
  for (const char* invalid :
       {"", "Direct", "WINDOWED", " direct", "direct ", "direct_fused", "1", "0", "auto", "fast"}) {
    EXPECT_EQ(parseMrcExchangeMode(invalid), -1);
  }
}

TEST(EpMrcExchangeTest, DirectSlicePartitioningCoverageAndBalance) {
  using namespace mscclpp::ep;
  const std::vector<size_t> sizes = {0,   1,    17,    127,     128,     129,     511,
                                     512, 1152, 17536, 1723412, 1851392, 3670016, 64 * 1024 * 1024 + 37};
  for (int qps = 1; qps <= 4; ++qps) {
    for (size_t total : sizes) {
      size_t cursor = 0;
      size_t minBytes = total;
      size_t maxBytes = 0;
      for (int q = 0; q < qps; ++q) {
        const MrcSlice slice = computeMrcSlice(total, q, qps);
        EXPECT_EQ(slice.offset, cursor);
        if (slice.bytes > 0 && total >= static_cast<size_t>(qps) * MrcDirectSliceAlignment) {
          EXPECT_EQ(slice.offset % MrcDirectSliceAlignment, size_t{0});
        }
        cursor += slice.bytes;
        minBytes = std::min(minBytes, slice.bytes);
        maxBytes = std::max(maxBytes, slice.bytes);
      }
      EXPECT_EQ(cursor, total);
      if (total >= static_cast<size_t>(qps) * MrcDirectSliceAlignment) {
        // Balanced within at most one alignment block plus sub-alignment tail.
        EXPECT_LE(maxBytes - minBytes, 2 * MrcDirectSliceAlignment);
      }
    }
  }
  // Exact balance check on qualified 16x GB200 Dispatch & Combine shapes (4 QPs).
  for (int q = 0; q < 4; ++q) {
    EXPECT_EQ(computeMrcSlice(1851392, q, 4).bytes, size_t{462848});
    EXPECT_EQ(computeMrcSlice(3670016, q, 4).bytes, size_t{917504});
  }
}

TEST(EpMrcExchangeTest, DirectExchangeSymmetricAsymmetricAndMultiEpochReuse) {
  using namespace mscclpp::ep;
  struct PeerState {
    std::vector<uint8_t> sendHeader;
    std::vector<uint8_t> recvHeader;
    std::vector<uint8_t> sendPayload;
    std::vector<uint8_t> recvPayload;
    std::vector<std::atomic<uint64_t>> rxSignals;
    std::vector<uint64_t> expectedRx;
    std::vector<int> wqeCounts;
    std::vector<int> signalCounts;
    std::vector<int> flushCounts;

    explicit PeerState(int qps, size_t maxHeader, size_t maxPayload)
        : sendHeader(maxHeader),
          recvHeader(maxHeader),
          sendPayload(maxPayload),
          recvPayload(maxPayload),
          rxSignals(qps),
          expectedRx(qps, 0),
          wqeCounts(qps, 0),
          signalCounts(qps, 0),
          flushCounts(qps, 0) {
      for (auto& s : rxSignals) s.store(0);
    }
  };

  struct SimAdapter {
    int qps;
    PeerState* local;
    PeerState* remote;
    size_t headerBase;
    size_t payloadBase;

    int width() const { return qps; }

    void copyRegion(size_t dstOff, size_t srcOff, size_t bytes) {
      EXPECT_TRUE(bytes > 0 && bytes <= MrcDirectMaxWqeBytes);
      if (dstOff >= payloadBase) {
        const size_t relDst = dstOff - payloadBase;
        const size_t relSrc = srcOff - payloadBase;
        EXPECT_LE(relDst + bytes, remote->recvPayload.size());
        EXPECT_LE(relSrc + bytes, local->sendPayload.size());
        std::copy_n(local->sendPayload.data() + relSrc, bytes, remote->recvPayload.data() + relDst);
      } else {
        const size_t relDst = dstOff - headerBase;
        const size_t relSrc = srcOff - headerBase;
        EXPECT_LE(relDst + bytes, remote->recvHeader.size());
        EXPECT_LE(relSrc + bytes, local->sendHeader.size());
        std::copy_n(local->sendHeader.data() + relSrc, bytes, remote->recvHeader.data() + relDst);
      }
    }

    void put(int q, size_t dst, size_t src, size_t bytes) {
      ++local->wqeCounts[q];
      copyRegion(dst, src, bytes);
    }

    void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
      ++local->wqeCounts[q];
      ++local->signalCounts[q];
      copyRegion(dst, src, bytes);
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }

    void signal(int q) {
      ++local->wqeCounts[q];
      ++local->signalCounts[q];
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }

    void wait(int q) {
      const uint64_t target = ++local->expectedRx[q];
      while (local->rxSignals[q].load(std::memory_order_acquire) < target) {
        std::this_thread::yield();
      }
    }

    void flush(int q) { ++local->flushCounts[q]; }
  };

  struct Case {
    size_t headerBytes;
    size_t bytesA;
    size_t bytesB;
  };
  const std::vector<Case> cases = {
      {1152, 1851392, 1851392},  // Dispatch uncompressed symmetric
      {0, 3670016, 3670016},     // Combine uncompressed symmetric
      {1152, 17536, 1851392},    // Dispatch EPC-D compressed vs raw fallback (asymmetric!)
      {0, 1723412, 0},           // Combine EPC3 unaligned vs 0-byte (asymmetric!)
      {1152, 0, 0},              // Header-only 0-token epoch
      {0, 1, 3670016},           // 1-byte vs full Combine (extreme asymmetry!)
  };

  constexpr size_t HeaderBase = 4096;
  constexpr size_t PayloadBase = 65536;
  constexpr size_t MaxPayload = 3670016;

  for (int qps : {1, 2, 3, 4}) {
    PeerState peerA(qps, 2048, MaxPayload);
    PeerState peerB(qps, 2048, MaxPayload);
    SimAdapter adapterA{qps, &peerA, &peerB, HeaderBase, PayloadBase};
    SimAdapter adapterB{qps, &peerB, &peerA, HeaderBase, PayloadBase};

    int totalEpochs = 0;
    int expectedFlushes = 0;
    for (int repeat = 0; repeat < 2; ++repeat) {
      const bool deferFlush = (repeat == 1);
      for (const auto& c : cases) {
        ++totalEpochs;
        if (!deferFlush) ++expectedFlushes;
        const uint8_t tagA = static_cast<uint8_t>((totalEpochs * 13 + 1) & 0xff);
        const uint8_t tagB = static_cast<uint8_t>((totalEpochs * 29 + 7) & 0xff);
        for (size_t i = 0; i < c.headerBytes; ++i) {
          peerA.sendHeader[i] = static_cast<uint8_t>(tagA ^ (i & 0xff));
          peerB.sendHeader[i] = static_cast<uint8_t>(tagB ^ (i & 0xff));
        }
        for (size_t i = 0; i < c.bytesA; ++i) peerA.sendPayload[i] = static_cast<uint8_t>((tagA + i) & 0xff);
        for (size_t i = 0; i < c.bytesB; ++i) peerB.sendPayload[i] = static_cast<uint8_t>((tagB + i) & 0xff);

        // Run all QPs of both peers concurrently to validate Exclusive per-QP lane safety.
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(2 * qps));
        for (int q = 0; q < qps; ++q) {
          threads.emplace_back([&, q] {
            exchangeMrcDirectLane(adapterA, q, HeaderBase, HeaderBase, c.headerBytes, PayloadBase, PayloadBase,
                                  c.bytesA, MrcDirectMaxWqeBytes, deferFlush);
          });
          threads.emplace_back([&, q] {
            exchangeMrcDirectLane(adapterB, q, HeaderBase, HeaderBase, c.headerBytes, PayloadBase, PayloadBase,
                                  c.bytesB, MrcDirectMaxWqeBytes, deferFlush);
          });
        }
        for (auto& t : threads) t.join();

        for (size_t i = 0; i < c.headerBytes; ++i) {
          EXPECT_EQ(peerB.recvHeader[i], peerA.sendHeader[i]);
          EXPECT_EQ(peerA.recvHeader[i], peerB.sendHeader[i]);
        }
        for (size_t i = 0; i < c.bytesA; ++i) EXPECT_EQ(peerB.recvPayload[i], peerA.sendPayload[i]);
        for (size_t i = 0; i < c.bytesB; ++i) EXPECT_EQ(peerA.recvPayload[i], peerB.sendPayload[i]);
        for (int q = 0; q < qps; ++q) {
          // Exactly one RDMA_WRITE_WITH_IMM signal per QP; flush is deferred when deferFlush=true.
          EXPECT_EQ(peerA.signalCounts[q], totalEpochs);
          EXPECT_EQ(peerB.signalCounts[q], totalEpochs);
          EXPECT_EQ(peerA.flushCounts[q], expectedFlushes);
          EXPECT_EQ(peerB.flushCounts[q], expectedFlushes);
        }
        if (deferFlush) {
          // Simulates finishMrcGateway / fused combine finish draining deferred SQ CQEs in parallel.
          for (int q = 0; q < qps; ++q) {
            adapterA.flush(q);
            adapterB.flush(q);
          }
          ++expectedFlushes;
        }
      }
    }
    // With 4 QPs and 4 MiB MrcDirectMaxWqeBytes, Combine (3.67 MB -> 917.5 KiB/QP) uses 1 WQE/QP.
    if (qps == 4) {
      const int combineWqeBefore = peerA.wqeCounts[0];
      std::thread peerThread([&] {
        exchangeMrcDirectLane(adapterB, 0, HeaderBase, HeaderBase, 0, PayloadBase, PayloadBase, 3670016,
                              MrcDirectMaxWqeBytes, /*deferFlush=*/true);
      });
      exchangeMrcDirectLane(adapterA, 0, HeaderBase, HeaderBase, 0, PayloadBase, PayloadBase, 3670016,
                            MrcDirectMaxWqeBytes, /*deferFlush=*/true);
      peerThread.join();
      EXPECT_EQ(peerA.wqeCounts[0] - combineWqeBefore, 1);
    }
  }
}

TEST(EpMrcSettingsTest, FusedAndFinishRdmaBarrierFlags) {
  using mscclpp::ep::parseMrcDispatchCodec;
  using mscclpp::ep::parseMrcFinishRdmaBarrier;
  using mscclpp::ep::parseMrcFused;
  EXPECT_EQ(parseMrcFused(nullptr), 0);
  EXPECT_EQ(parseMrcFused("0"), 0);
  EXPECT_EQ(parseMrcFused("1"), 1);
  EXPECT_EQ(parseMrcFinishRdmaBarrier(nullptr), 0);
  EXPECT_EQ(parseMrcFinishRdmaBarrier("0"), 0);
  EXPECT_EQ(parseMrcFinishRdmaBarrier("1"), 1);
  EXPECT_EQ(parseMrcDispatchCodec(nullptr), 0);
  EXPECT_EQ(parseMrcDispatchCodec("0"), 0);
  EXPECT_EQ(parseMrcDispatchCodec("1"), 1);
  for (const char* invalid : {"", "2", "-1", "true", "false", " 1", "1 ", "01", "yes"}) {
    EXPECT_EQ(parseMrcFused(invalid), -1);
    EXPECT_EQ(parseMrcFinishRdmaBarrier(invalid), -1);
    EXPECT_EQ(parseMrcDispatchCodec(invalid), -1);
  }
}

TEST(EpMrcWorkersTest, FusedDispatchPlannersAndCoverage) {
  using namespace mscclpp::ep;
  // Baseline GB200/H100 target shape: 128 tokens, 16 ranks, 148 SMs -> 128 CTAs x 1 warp = 128 workers (1 TMA/SM).
  EXPECT_EQ(fusedDispatchProduceBlocks(128, 130, 148, 148, 0), 128);
  EXPECT_EQ(fusedDispatchPackWarps(128, 1, 130, 148, 148, 0), 1);
  EXPECT_EQ(fusedDispatchPackBlocks(128, 1, 130, 148, 148, 0), 128);
  EXPECT_EQ(fusedDispatchForwardWarps(128, 1, 130, 148, 148, 0), 1);
  EXPECT_EQ(fusedDispatchForwardBlocks(128, 1, 16, 130, 148, 148, 0), 128);

  // Larger capacity scales warps/CTA smoothly up to maxForwardWarps.
  EXPECT_EQ(fusedDispatchForwardWarps(256, 15, 132, 132, 132, 0), 2);
  EXPECT_EQ(fusedDispatchForwardWarps(512, 15, 132, 132, 132, 0), 4);
  EXPECT_EQ(fusedDispatchForwardWarps(4096, 15, 132, 132, 132, 0), 15);
  EXPECT_EQ(fusedDispatchForwardWarps(128, 15, 132, 132, 132, 1), 15);
  EXPECT_EQ(fusedDispatchForwardBlocks(128, 15, 16, 132, 132, 132, 1), 1);

  // Small token count still schedules enough CTAs for all metadata ranks (up to SM/residency cap).
  EXPECT_EQ(fusedDispatchForwardBlocks(4, 1, 16, 132, 132, 132, 0), 16);

  // Verify exact single-visit coverage for pack tokens, forward tokens, and metadata ranks across shapes.
  for (int capacity : {0, 1, 7, 64, 128, 257}) {
    for (int numRanks : {2, 16}) {
      for (int limit : {0, 1, 8, 64}) {
        const int pWarps = fusedDispatchPackWarps(capacity, 4, 130, 148, 148, limit);
        const int pBlocks = fusedDispatchPackBlocks(capacity, pWarps, 130, 148, 148, limit);
        EXPECT_TRUE(pWarps >= 1 && pWarps <= 4);
        EXPECT_TRUE(pBlocks >= 1 && pBlocks <= 130 && (limit == 0 || pBlocks <= limit));
        std::vector<int> packVisits(capacity, 0);
        for (int b = 0; b < pBlocks; ++b) {
          for (int w = 0; w < pWarps; ++w) {
            const GatewayWorker worker(b, pBlocks, w, pWarps);
            for (int t = worker.first; t < capacity; t += worker.stride) ++packVisits[t];
          }
        }
        for (int count : packVisits) EXPECT_EQ(count, 1);

        const int warps = fusedDispatchForwardWarps(capacity, 15, 132, 132, 132, limit);
        const int blocks = fusedDispatchForwardBlocks(capacity, warps, numRanks, 132, 132, 132, limit);
        EXPECT_TRUE(warps >= 1 && warps <= 15);
        EXPECT_TRUE(blocks >= 1 && blocks <= 132 && (limit == 0 || blocks <= limit));
        std::vector<int> tokenVisits(capacity, 0);
        for (int b = 0; b < blocks; ++b) {
          for (int w = 0; w < warps; ++w) {
            const GatewayWorker worker(b, blocks, w, warps);
            for (int t = worker.first; t < capacity; t += worker.stride) ++tokenVisits[t];
          }
        }
        for (int count : tokenVisits) EXPECT_EQ(count, 1);

        std::vector<int> rankVisits(numRanks, 0);
        for (int b = 0; b < blocks; ++b) {
          for (int r = b; r < numRanks; r += blocks) ++rankVisits[r];
        }
        for (int count : rankVisits) EXPECT_EQ(count, 1);
      }
    }
  }
}

TEST(EpMrcWorkersTest, FusedCombinePlannersConcurrencyAndCoverage) {
  using namespace mscclpp::ep;
  // Stage A (1-group/CTA on 148-SM GB200): control (block 0) + remote_reduce (blocks 1..128) = 129 CTAs.
  EXPECT_EQ(fusedCombineControlRemoteBlocks(128, 1, 129, 148, 148, 0), 129);
  EXPECT_EQ(fusedCombineControlRemoteBlocks(128, 2, 132, 132, 132, 0), 65);
  EXPECT_EQ(fusedCombineControlRemoteBlocks(128, 1, 129, 148, 148, 1), 1);

  // Stage C: 0-SMEM finalize launches up to numTokens CTAs.
  EXPECT_EQ(fusedCombineFinalizeBlocks(128, 132, 132, 132, 0), 128);
  EXPECT_EQ(fusedCombineFinalizeBlocks(0, 132, 132, 132, 0), 1);
  EXPECT_EQ(fusedCombineFinalizeBlocks(128, 132, 132, 132, 1), 1);

  // Verify exact single-visit coverage for Stage A (both multi-CTA and single-CTA fallback).
  for (int incoming : {0, 1, 5, 128, 129}) {
    for (int limit : {0, 1, 4, 65}) {
      const int blocks = fusedCombineControlRemoteBlocks(incoming, 2, 132, 132, 132, limit);
      EXPECT_TRUE(blocks >= 1 && blocks <= 132 && (limit == 0 || blocks <= limit));
      const int nRemoteBlocks = blocks == 1 ? 1 : blocks - 1;
      std::vector<int> visits(incoming, 0);
      for (int rb = 0; rb < nRemoteBlocks; ++rb) {
        for (int g = 0; g < 2; ++g) {
          const GatewayWorker worker(rb, nRemoteBlocks, g, 2);
          for (int t = worker.first; t < incoming; t += worker.stride) ++visits[t];
        }
      }
      for (int count : visits) EXPECT_EQ(count, 1);
    }
  }

  // Verify exact single-visit coverage for finalize blocks.
  const int numTokens = 128;
  std::vector<int> finalWrites(numTokens, 0);
  const int finBlocks = fusedCombineFinalizeBlocks(numTokens, 132, 132, 132, 0);
  for (int b = 0; b < finBlocks; ++b) {
    for (int t = b; t < numTokens; t += finBlocks) {
      ++finalWrites[t];
    }
  }
  for (int t = 0; t < numTokens; ++t) EXPECT_EQ(finalWrites[t], 1);
}

TEST(EpMrcSettingsTest, CombineStreamAndWorkerGridSettings) {
  using namespace mscclpp::ep;
  EXPECT_EQ(parseMrcCombineStream(nullptr), 0);
  EXPECT_EQ(parseMrcCombineStream("0"), 0);
  EXPECT_EQ(parseMrcCombineStream("1"), 1);
  for (const char* invalid : {"", "2", "-1", "true", "false", " 1", "1 ", "01"}) {
    EXPECT_EQ(parseMrcCombineStream(invalid), -1);
  }

  EXPECT_EQ(parseMrcCombineWorkers(nullptr), 0);
  EXPECT_EQ(parseMrcCombineWorkers("32"), 32);
  EXPECT_EQ(parseMrcCombineWorkers("64"), 64);
  EXPECT_EQ(parseMrcCombineWorkers("96"), 96);
  EXPECT_EQ(parseMrcCombineWorkers("128"), 128);
  for (const char* invalid : {"", "0", "-1", "129", " 64", "64 ", "auto"}) {
    EXPECT_EQ(parseMrcCombineWorkers(invalid), -1);
  }

  // Co-resident worker planner: defaults to 64, supports 32/64/96/128, reserves 1 SM for CTA 0.
  EXPECT_EQ(fusedCombineCoResidentWorkers(128, 128, 148, 148, 0, 0), DefaultMrcCombineWorkers);
  EXPECT_EQ(fusedCombineCoResidentWorkers(128, 128, 148, 148, 0, 32), 32);
  EXPECT_EQ(fusedCombineCoResidentWorkers(128, 128, 148, 148, 0, 64), 64);
  EXPECT_EQ(fusedCombineCoResidentWorkers(128, 128, 148, 148, 0, 96), 96);
  EXPECT_EQ(fusedCombineCoResidentWorkers(128, 128, 148, 148, 0, 128), 128);
  // Respects SM residency cap (residentBlocks - 1) and blockLimit.
  EXPECT_EQ(fusedCombineCoResidentWorkers(128, 128, 65, 65, 0, 128), 64);
  EXPECT_EQ(fusedCombineCoResidentWorkers(128, 128, 148, 148, 16, 64), 16);
  EXPECT_EQ(fusedCombineCoResidentWorkers(128, 128, 1, 1, 0, 64), 0);
  EXPECT_EQ(fusedCombineCoResidentWorkers(0, 128, 148, 148, 0, 64), 1);
}

TEST(EpMrcExchangeTest, TokenSliceAndInverseQpBijection) {
  using namespace mscclpp::ep;
  const std::vector<int> tokenCounts = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 95, 127, 128, 129, 4096};
  for (int qps = 1; qps <= 4; ++qps) {
    for (int total : tokenCounts) {
      int cursor = 0;
      int minCount = total;
      int maxCount = 0;
      for (int q = 0; q < qps; ++q) {
        const MrcTokenSlice s = computeMrcTokenSlice(total, q, qps);
        EXPECT_EQ(s.offset, cursor);
        for (int t = s.offset; t < s.offset + s.count; ++t) {
          EXPECT_EQ(mrcTokenQp(t, total, qps), q);
        }
        cursor += s.count;
        minCount = std::min(minCount, s.count);
        maxCount = std::max(maxCount, s.count);
      }
      EXPECT_EQ(cursor, total);
      EXPECT_LE(maxCount - minCount, 1);
    }
  }
  // Qualified 128-token Combine on 4 QPs -> 32 tokens/QP (917,504 B/QP FP32, 1 WQE/QP).
  for (int q = 0; q < 4; ++q) {
    const MrcTokenSlice s = computeMrcTokenSlice(128, q, 4);
    EXPECT_EQ(s.offset, q * 32);
    EXPECT_EQ(s.count, 32);
  }
}

TEST(EpMrcExchangeTest, PerQpPublicationAndPipelinedStreamingHandoff) {
  using namespace mscclpp::ep;
  // Verify two critical properties concurrently under ASan+UBSan:
  // 1) Per-QP qpSignals[q] publication WITHOUT cross-QP barrier: QP 0 completes and unblocks
  //    worker CTAs finalizing QP 0's tokens even while QP 3 is still blocked in flight.
  // 2) Pipelined streaming handoff: worker CTAs pack per-QP token slices into sendBuffer and
  //    release-increment combineQpReady[q]; CTA 0 fires QP q immediately as soon as QP q's
  //    slice is ready, before later QPs are even packed; zero-byte QPs and asymmetric counts work.
  constexpr int Qps = 4;
  constexpr size_t TokenBytes = 128;

  struct StreamPeer {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::vector<std::atomic<int>> combineQpReady;
    std::vector<std::atomic<uint64_t>> rxSignals;
    std::vector<std::atomic<uint64_t>> qpSignals;
    std::vector<uint64_t> expectedRx;
    std::vector<int> wqeCounts;
    std::vector<int> flushCounts;
    std::atomic<bool> blockQp3{false};

    explicit StreamPeer(int maxTokens)
        : sendBuf(static_cast<size_t>(maxTokens) * TokenBytes, 0),
          recvBuf(static_cast<size_t>(maxTokens) * TokenBytes, 0),
          combineQpReady(Qps),
          rxSignals(Qps),
          qpSignals(Qps),
          expectedRx(Qps, 0),
          wqeCounts(Qps, 0),
          flushCounts(Qps, 0) {
      for (int q = 0; q < Qps; ++q) {
        combineQpReady[q].store(0);
        rxSignals[q].store(0);
        qpSignals[q].store(0);
      }
    }
  };

  struct StreamAdapter {
    StreamPeer* local;
    StreamPeer* remote;

    int width() const { return Qps; }
    void put(int q, size_t dst, size_t src, size_t bytes) {
      ++local->wqeCounts[q];
      std::copy_n(local->sendBuf.data() + src, bytes, remote->recvBuf.data() + dst);
    }
    void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
      ++local->wqeCounts[q];
      std::copy_n(local->sendBuf.data() + src, bytes, remote->recvBuf.data() + dst);
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }
    void signal(int q) {
      ++local->wqeCounts[q];
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }
    void wait(int q) {
      if (q == Qps - 1) {
        while (local->blockQp3.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
      }
      const uint64_t target = ++local->expectedRx[q];
      while (local->rxSignals[q].load(std::memory_order_acquire) < target) {
        std::this_thread::yield();
      }
    }
    void flush(int q) { ++local->flushCounts[q]; }
  };

  StreamPeer peerA(128);
  StreamPeer peerB(128);
  StreamAdapter adapterA{&peerA, &peerB};
  StreamAdapter adapterB{&peerB, &peerA};

  struct EpochCase {
    int tokensAtoB;
    int tokensBtoA;
    bool holdQp3;
  };
  const std::vector<EpochCase> epochs = {
      {128, 128, true},  // Symmetric 128 tokens with QP 3 artificially delayed
      {0, 0, false},     // Zero-byte all-QP epoch
      {3, 128, false},   // Extreme asymmetry (< Qps tokens on A, full 128 on B)
      {65, 17, false},   // Unbalanced non-multiple-of-4 token counts
  };

  for (size_t e = 0; e < epochs.size(); ++e) {
    const auto& c = epochs[e];
    const uint8_t tagA = static_cast<uint8_t>(17 + e * 31);
    const uint8_t tagB = static_cast<uint8_t>(73 + e * 19);
    peerA.blockQp3.store(c.holdQp3, std::memory_order_release);
    peerB.blockQp3.store(false, std::memory_order_release);
    for (int q = 0; q < Qps; ++q) {
      peerA.combineQpReady[q].store(0, std::memory_order_relaxed);
      peerB.combineQpReady[q].store(0, std::memory_order_relaxed);
      peerA.qpSignals[q].store(0, std::memory_order_relaxed);
      peerB.qpSignals[q].store(0, std::memory_order_relaxed);
    }

    // Launch CTA 0 QP lanes for both peers.
    std::vector<std::thread> threads;
    for (int q = 0; q < Qps; ++q) {
      threads.emplace_back([&, q] {
        const MrcTokenSlice ts = computeMrcTokenSlice(c.tokensAtoB, q, Qps);
        const MrcSlice bs{static_cast<size_t>(ts.offset) * TokenBytes, static_cast<size_t>(ts.count) * TokenBytes};
        exchangeMrcDirectStreamLane(
            adapterA, q, 0, 0, bs,
            [&] {
              while (peerA.combineQpReady[q].load(std::memory_order_acquire) < ts.count) std::this_thread::yield();
            },
            [&](int lane) { peerA.qpSignals[lane].store(1, std::memory_order_release); }, MrcDirectMaxWqeBytes,
            /*deferFlush=*/true);
      });
      threads.emplace_back([&, q] {
        const MrcTokenSlice ts = computeMrcTokenSlice(c.tokensBtoA, q, Qps);
        const MrcSlice bs{static_cast<size_t>(ts.offset) * TokenBytes, static_cast<size_t>(ts.count) * TokenBytes};
        exchangeMrcDirectStreamLane(
            adapterB, q, 0, 0, bs,
            [&] {
              while (peerB.combineQpReady[q].load(std::memory_order_acquire) < ts.count) std::this_thread::yield();
            },
            [&](int lane) { peerB.qpSignals[lane].store(1, std::memory_order_release); }, MrcDirectMaxWqeBytes,
            /*deferFlush=*/true);
      });
    }

    // Simulate 2-wave worker packing (64 workers -> Wave 1 packs QP 0+1, Wave 2 packs QP 2+3).
    auto packTokens = [](StreamPeer& peer, int nTokens, uint8_t tag) {
      for (int idx = 0; idx < nTokens; ++idx) {
        std::fill_n(peer.sendBuf.data() + static_cast<size_t>(idx) * TokenBytes, TokenBytes,
                    static_cast<uint8_t>((tag + idx) & 0xff));
        const int q = mrcTokenQp(idx, nTokens, Qps);
        peer.combineQpReady[q].fetch_add(1, std::memory_order_release);
      }
    };
    std::thread packA(packTokens, std::ref(peerA), c.tokensAtoB, tagA);
    std::thread packB(packTokens, std::ref(peerB), c.tokensBtoA, tagB);
    packA.join();
    packB.join();

    if (c.holdQp3) {
      // Prove QP 0 on peerA publishes qpSignals[0] == 1 and its data is readable BEFORE QP 3 is released!
      while (peerA.qpSignals[0].load(std::memory_order_acquire) < 1) std::this_thread::yield();
      EXPECT_EQ(peerA.qpSignals[Qps - 1].load(std::memory_order_acquire), uint64_t{0});
      const MrcTokenSlice qp0Slice = computeMrcTokenSlice(c.tokensBtoA, 0, Qps);
      for (int t = qp0Slice.offset; t < qp0Slice.offset + qp0Slice.count; ++t) {
        EXPECT_EQ(peerA.recvBuf[static_cast<size_t>(t) * TokenBytes], static_cast<uint8_t>((tagB + t) & 0xff));
      }
      peerA.blockQp3.store(false, std::memory_order_release);
    }

    for (auto& t : threads) t.join();

    // Verify full payload integrity and 1 WQE/QP with deferred flush.
    for (int t = 0; t < c.tokensAtoB; ++t) {
      const int q = mrcTokenQp(t, c.tokensAtoB, Qps);
      EXPECT_EQ(peerB.qpSignals[q].load(std::memory_order_acquire), uint64_t{1});
      for (size_t b = 0; b < TokenBytes; ++b) {
        EXPECT_EQ(peerB.recvBuf[static_cast<size_t>(t) * TokenBytes + b], static_cast<uint8_t>((tagA + t) & 0xff));
      }
    }
    for (int t = 0; t < c.tokensBtoA; ++t) {
      const int q = mrcTokenQp(t, c.tokensBtoA, Qps);
      EXPECT_EQ(peerA.qpSignals[q].load(std::memory_order_acquire), uint64_t{1});
      for (size_t b = 0; b < TokenBytes; ++b) {
        EXPECT_EQ(peerA.recvBuf[static_cast<size_t>(t) * TokenBytes + b], static_cast<uint8_t>((tagB + t) & 0xff));
      }
    }
    for (int q = 0; q < Qps; ++q) {
      EXPECT_EQ(peerA.wqeCounts[q], static_cast<int>(e + 1));
      EXPECT_EQ(peerB.wqeCounts[q], static_cast<int>(e + 1));
      EXPECT_EQ(peerA.flushCounts[q], static_cast<int>(e));
      EXPECT_EQ(peerB.flushCounts[q], static_cast<int>(e));
      // Simulate isLastFinalizer parallel SQ CQE flush.
      adapterA.flush(q);
      adapterB.flush(q);
    }
  }
}

namespace {
uint32_t nextLcg(uint32_t& state) {
  state = state * 1664525u + 1013904223u;
  return state;
}

void runEpcdFusedRoundtripCase(uint32_t nRemote, uint32_t dirCap, uint32_t hidden, uint32_t topk, uint32_t numRanks,
                               uint64_t epoch, uint32_t sender, uint32_t receiver, const std::vector<uint16_t>& tokens,
                               const std::vector<uint32_t>* tokenOrder, uint32_t* outFrameBytesPtr = nullptr) {
  using namespace mscclpp::ep::codec;
  const uint32_t maxRemote = std::max<uint32_t>(std::max(nRemote, dirCap), 1u);
  const uint32_t maxFrameBytes = epcdFusedMaxFrameBytes(maxRemote, hidden, topk, numRanks);
  std::vector<uint8_t> frame(maxFrameBytes, 0xA5u);

  std::vector<int32_t> rankCounts(numRanks, 0);
  for (uint32_t r = 0; r < numRanks; ++r) rankCounts[r] = static_cast<int32_t>((r * 7u + epoch) % 129u);

  std::vector<int32_t> expertIds(static_cast<size_t>(nRemote) * topk, -1);
  std::vector<float> topkWeights(static_cast<size_t>(nRemote) * topk, 0.0f);
  std::vector<int32_t> dstSlots(static_cast<size_t>(nRemote) * topk, -1);
  for (uint32_t t = 0; t < nRemote; ++t) {
    for (uint32_t k = 0; k < topk; ++k) {
      const size_t idx = static_cast<size_t>(t) * topk + k;
      expertIds[idx] = static_cast<int32_t>((t * 13u + k * 5u) % (numRanks * 16u));
      topkWeights[idx] = static_cast<float>((t + 1u) * (k + 1u)) * 0.015625f;
      dstSlots[idx] = static_cast<int32_t>((t * 3u + k) % maxRemote);
    }
  }

  EpcdFusedHostInput in{};
  in.tokensBf16 = tokens.empty() ? nullptr : tokens.data();
  in.expertIds = expertIds.empty() ? nullptr : expertIds.data();
  in.topkWeights = topkWeights.empty() ? nullptr : topkWeights.data();
  in.dstSlots = dstSlots.empty() ? nullptr : dstSlots.data();
  in.nTokensPerRank = rankCounts.data();
  in.nRemoteTokens = nRemote;
  in.dirCapacity = dirCap;
  in.hidden = hidden;
  in.topk = topk;
  in.numRanks = numRanks;
  in.epoch = epoch;
  in.senderRank = sender;
  in.receiverRank = receiver;

  uint32_t frameBytes = 0;
  const EpcdStatus encSt =
      encodeEpcdFusedHost(in, frame.data(), maxFrameBytes, &frameBytes, tokenOrder ? tokenOrder->data() : nullptr);
  EXPECT_EQ(encSt, EpcdStatus::Ok);
  EXPECT_TRUE(frameBytes >= EpcdHeaderBytes && frameBytes <= maxFrameBytes);
  EXPECT_EQ(frameBytes % EpcdAlignBytes, 0u);
  if (outFrameBytesPtr) *outFrameBytesPtr = frameBytes;

  std::vector<uint16_t> decTokens(tokens.size(), 0xBEEFu);
  std::vector<int32_t> decExpertIds(expertIds.size(), -99);
  std::vector<float> decWeights(topkWeights.size(), -1.0f);
  std::vector<int32_t> decSlots(dstSlots.size(), -99);
  std::vector<int32_t> decRankCounts(numRanks, -1);

  EpcdFusedHostOutput out{};
  out.tokensBf16 = decTokens.empty() ? nullptr : decTokens.data();
  out.expertIds = decExpertIds.empty() ? nullptr : decExpertIds.data();
  out.topkWeights = decWeights.empty() ? nullptr : decWeights.data();
  out.dstSlots = decSlots.empty() ? nullptr : decSlots.data();
  out.nTokensPerRank = decRankCounts.data();

  const EpcdStatus decSt =
      decodeEpcdFusedHost(frame.data(), frameBytes, epoch, sender, receiver, hidden, topk, numRanks, maxRemote, &out);
  EXPECT_EQ(decSt, EpcdStatus::Ok);
  EXPECT_EQ(out.nRemoteTokensOut, nRemote);
  EXPECT_EQ(out.modeOut, nRemote == 0u ? EpcdMode::Empty : EpcdMode::Compressed);
  EXPECT_TRUE(decRankCounts == rankCounts);
  EXPECT_TRUE(decExpertIds == expertIds);
  EXPECT_TRUE(decWeights == topkWeights);
  EXPECT_TRUE(decSlots == dstSlots);
  EXPECT_TRUE(decTokens == tokens);
}
}  // namespace

TEST(EpcdFusedCodecTest, ZeroTokensAndZeroRemoteTokens) {
  uint32_t frameBytes = 0;
  runEpcdFusedRoundtripCase(0, 0, 7168, 8, 16, 1, 0, 8, {}, nullptr, &frameBytes);
  EXPECT_EQ(frameBytes, 128u);  // 64B header + 16*4B rankCounts = 128B.
  runEpcdFusedRoundtripCase(0, 128, 7168, 8, 16, 2, 7, 15, {}, nullptr, &frameBytes);
  EXPECT_EQ(frameBytes, 128u);
}

TEST(EpcdFusedCodecTest, BenchmarkShapeConstantBf16CompactsTo15_5KB) {
  constexpr uint32_t N = 128;
  constexpr uint32_t H = 7168;
  std::vector<uint16_t> tokens(static_cast<size_t>(N) * H, 0);
  for (uint32_t t = 0; t < N; ++t) {
    const uint16_t val = static_cast<uint16_t>(0x3F80u + (t & 0x3Fu));
    std::fill_n(tokens.data() + static_cast<size_t>(t) * H, H, val);
  }
  uint32_t frameBytes = 0;
  runEpcdFusedRoundtripCase(N, N, H, 8, 16, 42, 3, 11, tokens, nullptr, &frameBytes);
  // 64B hdr + 64B rankCounts + 128*96B meta + 128*8B dir + 128*16B 1-run RLE = 15,488B (~15.5 KB).
  EXPECT_EQ(frameBytes, 15488u);
}

TEST(EpcdFusedCodecTest, NonUniformSplitsOutOfOrderAllocationAndMixedPatterns) {
  constexpr uint32_t N = 73;
  constexpr uint32_t DirCap = 128;
  constexpr uint32_t H = 7168;
  std::vector<uint16_t> tokens(static_cast<size_t>(N) * H, 0);
  uint32_t rng = 0x12345678u;
  for (uint32_t t = 0; t < N; ++t) {
    uint16_t* row = tokens.data() + static_cast<size_t>(t) * H;
    if (t % 5 == 0) {
      std::fill_n(row, H, static_cast<uint16_t>(0xBF80u ^ t));
    } else if (t % 5 == 1) {
      for (uint32_t j = 0; j < H; ++j) row[j] = static_cast<uint16_t>(nextLcg(rng) >> 16u);
    } else if (t % 5 == 2) {
      for (uint32_t j = 0; j < H; ++j) row[j] = static_cast<uint16_t>((j / 223u) * 0x111u + 0x3C00u);
    } else if (t % 5 == 3) {
      uint32_t pos = 0;
      uint16_t v = 0x4000u;
      while (pos < H) {
        const uint32_t len = (v & 1u) ? 3u : 97u;
        const uint32_t end = std::min(H, pos + len);
        std::fill(row + pos, row + end, v);
        pos = end;
        v = static_cast<uint16_t>(v + 7u);
      }
    } else {
      const uint32_t nRuns = (t & 1u) ? (H / 2u) : (H / 2u - 1u);
      for (uint32_t j = 0; j < H; ++j) {
        row[j] = static_cast<uint16_t>((j < nRuns - 1u) ? (j & 1u ? 0x3F80u : 0xBF80u) : 0x4200u);
      }
    }
  }
  std::vector<uint32_t> order(N);
  std::iota(order.begin(), order.end(), 0u);
  std::reverse(order.begin(), order.end());
  runEpcdFusedRoundtripCase(N, DirCap, H, 8, 16, 99, 1, 9, tokens, &order);
}

TEST(EpcdFusedCodecTest, Fp8PackedAndOddHiddenEdgeCases) {
  for (uint32_t hidden : {1u, 17u, 3584u, 3696u, 7169u}) {
    constexpr uint32_t N = 5;
    std::vector<uint16_t> tokens(static_cast<size_t>(N) * hidden, 0);
    uint32_t rng = 0xCAFEBABEu ^ hidden;
    for (uint32_t t = 0; t < N; ++t) {
      uint16_t* row = tokens.data() + static_cast<size_t>(t) * hidden;
      if (t == 0) {
        std::fill_n(row, hidden, 0x3838u);
      } else if (t == 1) {
        for (uint32_t j = 0; j < hidden; ++j) row[j] = static_cast<uint16_t>(nextLcg(rng) >> 16u);
      } else {
        for (uint32_t j = 0; j < hidden; ++j) row[j] = static_cast<uint16_t>((j / 5u) ^ (t * 0x101u));
      }
    }
    runEpcdFusedRoundtripCase(N, N, hidden, 8, 16, 7 + hidden, 2, 10, tokens, nullptr);
  }
}

TEST(EpcdFusedCodecTest, HeaderValidationAndCorruptionRejection) {
  using namespace mscclpp::ep::codec;
  constexpr uint32_t N = 4;
  constexpr uint32_t H = 64;
  constexpr uint32_t K = 8;
  constexpr uint32_t R = 16;
  const uint32_t cap = epcdFusedMaxFrameBytes(N, H, K, R);
  std::vector<uint8_t> frame(cap, 0);
  std::vector<uint16_t> tokens(N * H, 0x3F80u);
  std::vector<int32_t> exp(N * K, 1);
  std::vector<float> wgt(N * K, 0.5f);
  std::vector<int32_t> slot(N * K, 0);
  std::vector<int32_t> counts(R, 1);
  EpcdFusedHostInput in{tokens.data(), exp.data(), wgt.data(), slot.data(), counts.data(), N, N, H, K, R, 12, 0, 8};
  uint32_t frameBytes = 0;
  EXPECT_EQ(encodeEpcdFusedHost(in, frame.data(), cap, &frameBytes), EpcdStatus::Ok);

  std::vector<uint16_t> decTok(N * H);
  std::vector<int32_t> decExp(N * K);
  std::vector<float> decWgt(N * K);
  std::vector<int32_t> decSlot(N * K);
  std::vector<int32_t> decCounts(R);
  EpcdFusedHostOutput out{decTok.data(),  decExp.data(), decWgt.data(), decSlot.data(), decCounts.data(), 0,
                          EpcdMode::Empty};

  EXPECT_EQ(decodeEpcdFusedHost(frame.data(), frameBytes, 13, 0, 8, H, K, R, N, &out), EpcdStatus::StaleEpoch);
  EXPECT_EQ(decodeEpcdFusedHost(frame.data(), frameBytes, 12, 1, 8, H, K, R, N, &out), EpcdStatus::BadEndpoints);
  EXPECT_EQ(decodeEpcdFusedHost(frame.data(), frameBytes - 16u, 12, 0, 8, H, K, R, N, &out),
            EpcdStatus::TruncatedFrame);
  auto badMagic = frame;
  badMagic[0] ^= 0xFFu;
  EXPECT_EQ(decodeEpcdFusedHost(badMagic.data(), frameBytes, 12, 0, 8, H, K, R, N, &out), EpcdStatus::BadMagic);
  auto badRun = frame;
  EpcdFusedHeader hdr{};
  std::memcpy(&hdr, badRun.data(), sizeof(hdr));
  badRun[hdr.payloadOffset + 3] ^= 0x40u;
  EXPECT_EQ(decodeEpcdFusedHost(badRun.data(), frameBytes, 12, 0, 8, H, K, R, N, &out), EpcdStatus::CorruptRuns);
}

namespace {
void runEpccFusedRoundtripCase(uint32_t nTokens, uint32_t hidden, uint64_t epoch, uint32_t sender, uint32_t receiver,
                               const std::vector<uint32_t>& tokensBits, const std::vector<uint32_t>* tokenOrder,
                               uint32_t* outFrameBytesPtr = nullptr, uint32_t outModeCounts[5] = nullptr) {
  using namespace mscclpp::ep::codec;
  const uint32_t maxTokens = std::max<uint32_t>(nTokens, 1u);
  const uint32_t maxFrameBytes = epccFusedMaxFrameBytes(maxTokens, hidden);
  std::vector<uint8_t> frame(maxFrameBytes, 0x5Au);

  EpccFusedHostInput in{};
  in.tokensBits = tokensBits.empty() ? nullptr : tokensBits.data();
  in.nTokens = nTokens;
  in.hidden = hidden;
  in.epoch = epoch;
  in.senderRank = sender;
  in.receiverRank = receiver;

  uint32_t frameBytes = 0;
  const EpccStatus encSt =
      encodeEpccFusedHost(in, frame.data(), maxFrameBytes, &frameBytes, tokenOrder ? tokenOrder->data() : nullptr);
  EXPECT_EQ(encSt, EpccStatus::Ok);
  EXPECT_TRUE(frameBytes >= EpccHeaderBytes && frameBytes <= maxFrameBytes);
  EXPECT_EQ(frameBytes % EpccAlignBytes, 0u);
  if (outFrameBytesPtr) *outFrameBytesPtr = frameBytes;

  // Validate header with default actualReceivedBytes = 0u (device path on compressed frames!).
  EpccFusedHeader hdr{};
  std::memcpy(&hdr, frame.data(), sizeof(hdr));
  EXPECT_EQ(validateEpccFusedHeader(hdr, epoch, sender, receiver, hidden, maxTokens, maxFrameBytes), EpccStatus::Ok);

  std::vector<uint32_t> decBits(tokensBits.size(), 0xDEADBEEFu);
  EpccFusedHostOutput out{};
  out.tokensBits = decBits.empty() ? nullptr : decBits.data();
  const EpccStatus decSt =
      decodeEpccFusedHost(frame.data(), frameBytes, epoch, sender, receiver, hidden, maxTokens, &out);
  EXPECT_EQ(decSt, EpccStatus::Ok);
  EXPECT_EQ(out.nTokensOut, nTokens);
  EXPECT_TRUE(decBits == tokensBits);
  if (outModeCounts) {
    for (int m = 0; m < 5; ++m) outModeCounts[m] = out.modeCounts[m];
  }
}
}  // namespace

TEST(EpccFusedCodecTest, SettingParsing) {
  using mscclpp::ep::parseMrcCombineBf16;
  using mscclpp::ep::parseMrcCombineCodec;
  using mscclpp::ep::resolveMrcCombineInterDomainBf16;
  EXPECT_EQ(parseMrcCombineCodec(nullptr), 0);
  EXPECT_EQ(parseMrcCombineCodec("0"), 0);
  EXPECT_EQ(parseMrcCombineCodec("1"), 1);
  EXPECT_EQ(parseMrcCombineCodec("ex16"), 1);
  EXPECT_EQ(parseMrcCombineCodec("bf16"), 2);
  EXPECT_EQ(parseMrcCombineCodec(""), -1);
  EXPECT_EQ(parseMrcCombineCodec("2"), -1);
  EXPECT_EQ(parseMrcCombineCodec("BF16"), -1);
  EXPECT_EQ(parseMrcCombineCodec("true"), -1);
  EXPECT_EQ(parseMrcCombineBf16(nullptr), 0);
  EXPECT_EQ(parseMrcCombineBf16("0"), 0);
  EXPECT_EQ(parseMrcCombineBf16("1"), 1);
  EXPECT_EQ(parseMrcCombineBf16(""), -1);
  EXPECT_EQ(parseMrcCombineBf16("2"), -1);
  EXPECT_EQ(parseMrcCombineBf16("bf16"), -1);
  EXPECT_FALSE(resolveMrcCombineInterDomainBf16(false, 0, 0));
  EXPECT_FALSE(resolveMrcCombineInterDomainBf16(false, 1, 0));
  EXPECT_TRUE(resolveMrcCombineInterDomainBf16(true, 0, 0));
  EXPECT_TRUE(resolveMrcCombineInterDomainBf16(false, 2, 0));
  EXPECT_TRUE(resolveMrcCombineInterDomainBf16(false, 0, 1));
}

TEST(EpccFusedCodecTest, ZeroSingleAndMaxTokenBatches) {
  using namespace mscclpp::ep::codec;
  constexpr uint32_t H = 7168;
  uint32_t frameBytes = 0;
  uint32_t counts[5] = {};

  // 0-token empty batch -> 64B minimal header frame.
  runEpccFusedRoundtripCase(0, H, 1, 0, 8, {}, nullptr, &frameBytes, counts);
  EXPECT_EQ(frameBytes, EpccHeaderBytes);
  for (int m = 0; m < 5; ++m) EXPECT_EQ(counts[m], 0u);

  // Single-token batch (all zero -> 0B payload).
  std::vector<uint32_t> singleZero(H, 0u);
  runEpccFusedRoundtripCase(1, H, 2, 1, 9, singleZero, nullptr, &frameBytes, counts);
  EXPECT_EQ(frameBytes, epccFusedPayloadOffset(1));
  EXPECT_EQ(counts[0], 1u);

  // Max-token benchmark shape (128 tokens, all constant FP32) -> 64 + 128*8 = 1,088 B (3,373x compression!).
  constexpr uint32_t MaxN = 128;
  std::vector<uint32_t> constBatch(static_cast<size_t>(MaxN) * H, 0u);
  for (uint32_t t = 0; t < MaxN; ++t) {
    const uint32_t val = 0x3F800000u + (t * 0x00010001u);
    std::fill_n(constBatch.data() + static_cast<size_t>(t) * H, H, val);
  }
  runEpccFusedRoundtripCase(MaxN, H, 3, 2, 10, constBatch, nullptr, &frameBytes, counts);
  EXPECT_EQ(frameBytes, 1088u);
  EXPECT_EQ(counts[1], MaxN);
}

TEST(EpccFusedCodecTest, AllFiveModesAndBf16ExactBoundary) {
  using namespace mscclpp::ep::codec;
  constexpr uint32_t N = 6;
  constexpr uint32_t H = 7168;
  std::vector<uint32_t> tokens(static_cast<size_t>(N) * H, 0u);
  uint32_t rng = 0x9E3779B9u;

  // Token 0: MODE_ZERO (all +0.0f == 0x00000000u)
  // Token 1: MODE_CONST (all identical non-zero FP32)
  std::fill_n(tokens.data() + static_cast<size_t>(1) * H, H, 0xC1234567u);
  // Token 2: MODE_RLE (16 runs of 448 elements each -> 128B << 14,336B)
  for (uint32_t i = 0; i < H; ++i) tokens[static_cast<size_t>(2) * H + i] = 0x3F800000u + (i / 448u) * 0x00010003u;
  // Token 3: MODE_BF16_EXACT (every element unique, all low 16 bits == 0 -> exact 2.00x = 14,336 B!)
  for (uint32_t i = 0; i < H; ++i) tokens[static_cast<size_t>(3) * H + i] = (nextLcg(rng) & 0xFFFF0000u);
  // Token 4: MODE_BF16_EXACT boundary violated by a single bit in the last element -> MODE_DENSE!
  for (uint32_t i = 0; i < H; ++i) tokens[static_cast<size_t>(4) * H + i] = (nextLcg(rng) & 0xFFFF0000u);
  tokens[static_cast<size_t>(4) * H + (H - 1u)] |= 0x00000001u;
  // Token 5: Adversarial pseudo-random incompressible FP32 -> MODE_DENSE (bit-exact fallback!)
  for (uint32_t i = 0; i < H; ++i) tokens[static_cast<size_t>(5) * H + i] = nextLcg(rng);

  // Reverse allocation order to exercise out-of-order CTA atomic bump-allocation.
  std::vector<uint32_t> order = {5, 3, 1, 4, 2, 0};
  uint32_t frameBytes = 0;
  uint32_t counts[5] = {};
  runEpccFusedRoundtripCase(N, H, 42, 4, 12, tokens, &order, &frameBytes, counts);
  EXPECT_EQ(counts[0], 1u);  // Zero
  EXPECT_EQ(counts[1], 1u);  // Const
  EXPECT_EQ(counts[2], 1u);  // Rle
  EXPECT_EQ(counts[3], 1u);  // Bf16Exact
  EXPECT_EQ(counts[4], 2u);  // Dense (boundary + PRNG)
}

TEST(EpccFusedCodecTest, SpecialIeee754BitPatternsPreservedExactly) {
  using namespace mscclpp::ep::codec;
  constexpr uint32_t H = 256;
  constexpr uint32_t N = 5;
  std::vector<uint32_t> tokens(static_cast<size_t>(N) * H, 0u);

  // Token 0: All -0.0f (0x80000000u) -> MUST NOT collapse to MODE_ZERO (+0.0f), must select MODE_CONST!
  std::fill_n(tokens.data() + static_cast<size_t>(0) * H, H, 0x80000000u);
  // Token 1: All identical quiet NaN with custom payload (0x7FC12345u) -> MODE_CONST, exact payload preserved!
  std::fill_n(tokens.data() + static_cast<size_t>(1) * H, H, 0x7FC12345u);
  // Token 2: RLE of special IEEE-754 runs: +0.0, -0.0, sNaN, -sNaN, +Inf, -Inf, +subnormal, -subnormal
  const uint32_t specials[8] = {0x00000000u, 0x80000000u, 0x7F800001u, 0xFF800001u,
                                0x7F800000u, 0xFF800000u, 0x00000001u, 0x807FFFFFu};
  for (uint32_t i = 0; i < H; ++i) tokens[static_cast<size_t>(2) * H + i] = specials[i / 32u];
  // Token 3: BF16-exact alternating -0.0f, +Inf, -Inf, BF16-aligned qNaN (0x7FC10000u), normal BF16
  const uint32_t bf16Specials[4] = {0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC10000u};
  for (uint32_t i = 0; i < H; ++i) tokens[static_cast<size_t>(3) * H + i] = bf16Specials[i & 3u];
  // Token 4: Dense mixed signaling NaNs, quiet NaNs, subnormals, +/-0.0, +/-Inf
  for (uint32_t i = 0; i < H; ++i) tokens[static_cast<size_t>(4) * H + i] = specials[i & 7u] ^ ((i & 1u) ? i : 0u);

  uint32_t counts[5] = {};
  runEpccFusedRoundtripCase(N, H, 77, 0, 8, tokens, nullptr, nullptr, counts);
  EXPECT_EQ(counts[0], 0u);  // -0.0f was NOT misclassified as Zero!
  EXPECT_EQ(counts[1], 2u);  // Token 0 (-0.0f) and Token 1 (qNaN payload)
  EXPECT_EQ(counts[2], 1u);  // Token 2 (RLE specials)
  EXPECT_EQ(counts[3], 1u);  // Token 3 (BF16-exact specials)
  EXPECT_EQ(counts[4], 1u);  // Token 4 (Dense specials)
}

TEST(EpccFusedCodecTest, AsymmetricPeerExchangeViaDirectLanes) {
  using namespace mscclpp::ep;
  using namespace mscclpp::ep::codec;
  constexpr int Qps = 4;
  constexpr uint32_t H = 7168;
  constexpr uint32_t MaxN = 128;
  const uint32_t maxFrameBytes = epccFusedMaxFrameBytes(MaxN, H);

  struct Peer {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::vector<std::atomic<uint64_t>> rxSignals;
    std::vector<uint64_t> expectedRx;
    explicit Peer(size_t cap) : sendBuf(cap, 0), recvBuf(cap, 0), rxSignals(Qps), expectedRx(Qps, 0) {
      for (int q = 0; q < Qps; ++q) rxSignals[q].store(0);
    }
  };
  struct Adapter {
    Peer* local;
    Peer* remote;
    int width() const { return Qps; }
    void put(int, size_t dst, size_t src, size_t bytes) {
      std::copy_n(local->sendBuf.data() + src, bytes, remote->recvBuf.data() + dst);
    }
    void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
      std::copy_n(local->sendBuf.data() + src, bytes, remote->recvBuf.data() + dst);
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }
    void signal(int q) { remote->rxSignals[q].fetch_add(1, std::memory_order_release); }
    void wait(int q) {
      const uint64_t target = ++local->expectedRx[q];
      while (local->rxSignals[q].load(std::memory_order_acquire) < target) std::this_thread::yield();
    }
    void flush(int) {}
  };

  Peer peerA(maxFrameBytes), peerB(maxFrameBytes);
  Adapter adapterA{&peerA, &peerB}, adapterB{&peerB, &peerA};

  // Peer A sends 0 tokens (64B empty frame); Peer B sends 128 incompressible PRNG tokens (3.67MB frame)!
  uint32_t rng = 0x517CC1B7u;
  std::vector<uint32_t> tokensB(static_cast<size_t>(MaxN) * H);
  for (auto& w : tokensB) w = nextLcg(rng);

  uint32_t bytesA = 0, bytesB = 0;
  EXPECT_EQ(encodeEpccFusedHost({nullptr, 0, H, 10, 0, 8}, peerA.sendBuf.data(), maxFrameBytes, &bytesA),
            EpccStatus::Ok);
  EXPECT_EQ(encodeEpccFusedHost({tokensB.data(), MaxN, H, 10, 8, 0}, peerB.sendBuf.data(), maxFrameBytes, &bytesB),
            EpccStatus::Ok);
  EXPECT_EQ(bytesA, EpccHeaderBytes);
  EXPECT_TRUE(bytesB > 3000000u);

  std::vector<std::thread> threads;
  for (int q = 0; q < Qps; ++q) {
    threads.emplace_back([&, q] {
      exchangeMrcDirectLane(adapterA, q, 0, 0, 0, 0, 0, bytesA, MrcDirectMaxWqeBytes, /*deferFlush=*/true);
    });
    threads.emplace_back([&, q] {
      exchangeMrcDirectLane(adapterB, q, 0, 0, 0, 0, 0, bytesB, MrcDirectMaxWqeBytes, /*deferFlush=*/true);
    });
  }
  for (auto& t : threads) t.join();

  EpccFusedHostOutput outB{};
  EXPECT_EQ(decodeEpccFusedHost(peerB.recvBuf.data(), maxFrameBytes, 10, 0, 8, H, MaxN, &outB), EpccStatus::Ok);
  EXPECT_EQ(outB.nTokensOut, 0u);

  std::vector<uint32_t> decA(tokensB.size(), 0u);
  EpccFusedHostOutput outA{decA.data(), 0, {}};
  EXPECT_EQ(decodeEpccFusedHost(peerA.recvBuf.data(), maxFrameBytes, 10, 8, 0, H, MaxN, &outA), EpccStatus::Ok);
  EXPECT_EQ(outA.nTokensOut, MaxN);
  EXPECT_EQ(outA.modeCounts[4], MaxN);
  EXPECT_TRUE(decA == tokensB);
}

TEST(EpccFusedCodecTest, HeaderValidationAndCorruptionRejection) {
  using namespace mscclpp::ep::codec;
  constexpr uint32_t N = 2;
  constexpr uint32_t H = 64;
  const uint32_t cap = epccFusedMaxFrameBytes(N, H);
  std::vector<uint8_t> frame(cap, 0);
  std::vector<uint32_t> tokens(N * H, 0u);
  for (uint32_t i = 0; i < H; ++i) tokens[i] = (i < 32u) ? 0x3F800000u : 0xBF800000u;  // RLE
  for (uint32_t i = 0; i < H; ++i) tokens[H + i] = 0x40000000u + (i << 16u);           // BF16-exact

  uint32_t frameBytes = 0;
  EXPECT_EQ(encodeEpccFusedHost({tokens.data(), N, H, 15, 0, 8}, frame.data(), cap, &frameBytes), EpccStatus::Ok);

  std::vector<uint32_t> decTok(N * H, 0u);
  EpccFusedHostOutput out{decTok.data(), 0, {}};
  EXPECT_EQ(decodeEpccFusedHost(frame.data(), frameBytes, 16, 0, 8, H, N, &out), EpccStatus::StaleEpoch);
  EXPECT_EQ(decodeEpccFusedHost(frame.data(), frameBytes, 15, 1, 8, H, N, &out), EpccStatus::BadEndpoints);
  EXPECT_EQ(decodeEpccFusedHost(frame.data(), frameBytes - 16u, 15, 0, 8, H, N, &out), EpccStatus::TruncatedFrame);

  auto badMagic = frame;
  badMagic[0] ^= 0xFFu;
  EXPECT_EQ(decodeEpccFusedHost(badMagic.data(), frameBytes, 15, 0, 8, H, N, &out), EpccStatus::BadMagic);

  auto badRun = frame;
  EpccFusedHeader hdr{};
  std::memcpy(&hdr, badRun.data(), sizeof(hdr));
  badRun[hdr.payloadOffset] ^= 0x01u;  // Corrupt runLen so sum != H
  EXPECT_EQ(decodeEpccFusedHost(badRun.data(), frameBytes, 15, 0, 8, H, N, &out), EpccStatus::CorruptRuns);
}

TEST(EpMrcSettingsTest, DispatchStreamSettingAndPlanner) {
  using namespace mscclpp::ep;
  EXPECT_EQ(parseMrcDispatchStream(nullptr), 0);
  EXPECT_EQ(parseMrcDispatchStream("0"), 0);
  EXPECT_EQ(parseMrcDispatchStream("1"), 1);
  for (const char* invalid : {"", "2", "-1", "true", "false", " 1", "1 ", "yes"}) {
    EXPECT_EQ(parseMrcDispatchStream(invalid), -1);
  }
  EXPECT_EQ(parseMrcDispatchPdl(nullptr), 0);
  EXPECT_EQ(parseMrcDispatchPdl("0"), 0);
  EXPECT_EQ(parseMrcDispatchPdl("1"), 1);
  for (const char* invalid : {"", "2", "-1", "true", "false", " 1", "1 ", "yes"}) {
    EXPECT_EQ(parseMrcDispatchPdl(invalid), -1);
  }

  // GB200 target shape (128 tokens, 16 ranks, 148 SMs): 128 workers + CTA 0 = 129 co-resident CTAs.
  EXPECT_EQ(fusedDispatchCoResidentWorkers(128, 128, 16, 130, 148, 148, 0), 128);
  // Fewer than 2 resident SMs returns 0 so host safely falls back to 3-kernel fused Dispatch.
  EXPECT_EQ(fusedDispatchCoResidentWorkers(128, 128, 16, 130, 1, 148, 0), 0);
  EXPECT_EQ(fusedDispatchCoResidentWorkers(128, 128, 16, 130, 148, 1, 0), 0);
  // Honors blockLimit and small resident SM counts while reserving 1 SM for CTA 0.
  EXPECT_EQ(fusedDispatchCoResidentWorkers(128, 128, 16, 130, 65, 65, 0), 64);
  EXPECT_EQ(fusedDispatchCoResidentWorkers(128, 128, 16, 130, 148, 148, 32), 32);
  // Zero tokens still schedules enough workers for all metadata ranks.
  EXPECT_EQ(fusedDispatchCoResidentWorkers(0, 0, 16, 130, 148, 148, 0), 16);
}

TEST(EpMrcExchangeTest, DispatchStreamMultiEpochCodecAndRawHandoff) {
  using namespace mscclpp::ep;
  using namespace mscclpp::ep::codec;

  constexpr uint32_t H = 64;
  constexpr uint32_t K = 4;
  constexpr uint32_t R = 16;
  constexpr uint32_t N = 16;
  constexpr int nWorkers = 16;
  constexpr int nQps = 4;
  const uint32_t frameCap = epcdFusedMaxFrameBytes(N, H, K, R);

  struct RankState {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::atomic<int> nCompletedRemotePack{0};
    std::atomic<int> nCompletedDispatchStream{0};
    std::atomic<int> dispatchSendReady{0};
    std::atomic<int> dispatchRemoteReady{0};
    std::atomic<uint32_t> codecPayloadCursor{0};
    std::atomic<uint32_t> codecSendBytes{0};
    std::atomic<int> qpRecvArrived[nQps];
    std::vector<uint32_t> dispatchFlags;
    explicit RankState(size_t cap) : sendBuf(cap, 0), recvBuf(cap, 0), dispatchFlags(256, 0u) {
      for (int q = 0; q < nQps; ++q) qpRecvArrived[q].store(0, std::memory_order_relaxed);
    }
  };

  RankState ranks[2]{RankState(frameCap), RankState(frameCap)};

  struct EpochSpec {
    uint64_t epoch;
    bool useCodec;
    uint32_t remoteTokens[2];
    bool densePayload[2];
  };
  const std::vector<EpochSpec> epochs = {
      {1, true, {0, 0}, {false, false}},   // Zero remote tokens (128B Empty frame on both peers)
      {2, true, {0, N}, {false, false}},   // Asymmetric: rank 0 sends 0, rank 1 sends max remote
      {3, true, {N, 0}, {false, false}},   // Asymmetric reversed: all-remote vs all-local
      {4, true, {8, 12}, {true, true}},    // Incompressible dense-fallback EPC-D frames
      {5, true, {10, 6}, {false, true}},   // Mixed compressed + dense EPC-D frames
      {6, false, {7, 0}, {false, false}},  // DISPATCH_CODEC=0 raw uncompressed direct handoff
  };

  for (const auto& spec : epochs) {
    struct SideInput {
      uint32_t srcRank = 0;
      uint32_t dstRank = 0;
      std::vector<uint16_t> tokens;
      std::vector<int32_t> expertIds;
      std::vector<float> weights;
      std::vector<int32_t> dstSlots;
      std::vector<int32_t> rankCounts;
      std::vector<uint8_t> rawBytes;
    } sideIn[2];

    for (int side = 0; side < 2; ++side) {
      sideIn[side].srcRank = side == 0 ? 0u : 8u;
      sideIn[side].dstRank = side == 0 ? 8u : 0u;
      const uint32_t nRem = spec.remoteTokens[side];
      sideIn[side].rankCounts.assign(R, 0);
      sideIn[side].rankCounts[sideIn[side].dstRank] = static_cast<int32_t>(nRem);
      sideIn[side].expertIds.resize(nRem * K);
      sideIn[side].weights.resize(nRem * K);
      sideIn[side].dstSlots.resize(nRem * K);
      sideIn[side].tokens.resize(nRem * H);
      for (uint32_t t = 0; t < nRem; ++t) {
        for (uint32_t k = 0; k < K; ++k) {
          sideIn[side].expertIds[t * K + k] = static_cast<int32_t>(sideIn[side].dstRank * 4u + k);
          sideIn[side].weights[t * K + k] = 0.25f * static_cast<float>(k + 1u);
          sideIn[side].dstSlots[t * K + k] = static_cast<int32_t>(t);
        }
        for (uint32_t h = 0; h < H; ++h) {
          sideIn[side].tokens[t * H + h] =
              spec.densePayload[side] ? static_cast<uint16_t>((t * 131u + h * 977u + spec.epoch * 17u) & 0xFFFFu)
                                      : static_cast<uint16_t>(0x3C00u + (t % 3u));
        }
      }
      if (!spec.useCodec && nRem > 0) {
        sideIn[side].rawBytes.resize(nRem * H * sizeof(uint16_t));
        std::memcpy(sideIn[side].rawBytes.data(), sideIn[side].tokens.data(), sideIn[side].rawBytes.size());
      }
    }

    // Spawn CTA 0 (exchange) + worker threads concurrently for BOTH peer ranks.
    std::vector<std::thread> threads;
    for (int side = 0; side < 2; ++side) {
      const int peer = 1 - side;
      // CTA 0 thread: wait dispatchSendReady -> direct RDMA exchange -> publish dispatchRemoteReady.
      threads.emplace_back([&, side, peer]() {
        while (ranks[side].dispatchSendReady.load(std::memory_order_acquire) < 1) {
          std::this_thread::yield();
        }
        const size_t sendBytes =
            spec.useCodec ? static_cast<size_t>(ranks[side].codecSendBytes.load()) : sideIn[side].rawBytes.size();
        for (int q = 0; q < nQps; ++q) {
          const MrcSlice slice = computeMrcSlice(sendBytes, q, nQps);
          if (slice.bytes > 0) {
            std::memcpy(ranks[peer].recvBuf.data() + slice.offset, ranks[side].sendBuf.data() + slice.offset,
                        slice.bytes);
          }
          ranks[peer].qpRecvArrived[q].fetch_add(1, std::memory_order_release);
        }
        for (int q = 0; q < nQps; ++q) {
          while (ranks[side].qpRecvArrived[q].load(std::memory_order_acquire) < static_cast<int>(spec.epoch)) {
            std::this_thread::yield();
          }
        }
        ranks[side].dispatchRemoteReady.store(1, std::memory_order_release);
      });

      // Worker CTAs: Phase 1A (remote encode -> signal CTA 0) -> Phase 1B/2 (overlapped local) -> Phase 3 (decode +
      // reset).
      for (int w = 0; w < nWorkers; ++w) {
        threads.emplace_back([&, side, peer, w]() {
          // Phase 1A: last worker finalizes the frame & wakes CTA 0 immediately.
          if (ranks[side].nCompletedRemotePack.fetch_add(1, std::memory_order_acq_rel) == nWorkers - 1) {
            ranks[side].nCompletedRemotePack.store(0, std::memory_order_relaxed);
            if (spec.useCodec) {
              const uint32_t nRem = spec.remoteTokens[side];
              EpcdFusedHostInput in{sideIn[side].tokens.empty() ? nullptr : sideIn[side].tokens.data(),
                                    sideIn[side].expertIds.empty() ? nullptr : sideIn[side].expertIds.data(),
                                    sideIn[side].weights.empty() ? nullptr : sideIn[side].weights.data(),
                                    sideIn[side].dstSlots.empty() ? nullptr : sideIn[side].dstSlots.data(),
                                    sideIn[side].rankCounts.data(),
                                    nRem,
                                    N,
                                    H,
                                    K,
                                    R,
                                    spec.epoch,
                                    sideIn[side].srcRank,
                                    sideIn[side].dstRank};
              uint32_t frameBytes = 0;
              const EpcdStatus st = encodeEpcdFusedHost(in, ranks[side].sendBuf.data(), frameCap, &frameBytes);
              EXPECT_EQ(st, EpcdStatus::Ok);
              if (nRem == 0u) EXPECT_EQ(frameBytes, 128u);
              ranks[side].codecSendBytes.store(frameBytes, std::memory_order_relaxed);
              ranks[side].codecPayloadCursor.store(0, std::memory_order_relaxed);
            } else if (!sideIn[side].rawBytes.empty()) {
              std::memcpy(ranks[side].sendBuf.data(), sideIn[side].rawBytes.data(), sideIn[side].rawBytes.size());
            }
            ranks[side].dispatchSendReady.store(1, std::memory_order_release);
          }

          // Phase 3: wait for CTA 0's RDMA arrival and verify exact decoded frame.
          while (ranks[side].dispatchRemoteReady.load(std::memory_order_acquire) < 1) {
            std::this_thread::yield();
          }
          if (w == 0) {
            if (spec.useCodec) {
              const uint32_t nPeerRem = spec.remoteTokens[peer];
              const auto* hdr = reinterpret_cast<const EpcdFusedHeader*>(ranks[side].recvBuf.data());
              const EpcdStatus vSt = validateEpcdFusedHeader(*hdr, spec.epoch, sideIn[peer].srcRank,
                                                             sideIn[peer].dstRank, H, K, R, N, frameCap);
              EXPECT_EQ(vSt, EpcdStatus::Ok);
              std::vector<uint16_t> decTok(nPeerRem * H, 0xBEEFu);
              std::vector<int32_t> decExp(nPeerRem * K, -99);
              std::vector<float> decWgt(nPeerRem * K, -1.0f);
              std::vector<int32_t> decSlot(nPeerRem * K, -99);
              std::vector<int32_t> decCounts(R, -1);
              EpcdFusedHostOutput out{decTok.empty() ? nullptr : decTok.data(),
                                      decExp.empty() ? nullptr : decExp.data(),
                                      decWgt.empty() ? nullptr : decWgt.data(),
                                      decSlot.empty() ? nullptr : decSlot.data(),
                                      decCounts.data(),
                                      0,
                                      EpcdMode::Empty};
              const EpcdStatus dSt = decodeEpcdFusedHost(ranks[side].recvBuf.data(), hdr->frameBytes, spec.epoch,
                                                         sideIn[peer].srcRank, sideIn[peer].dstRank, H, K, R, N, &out);
              EXPECT_EQ(dSt, EpcdStatus::Ok);
              EXPECT_EQ(out.nRemoteTokensOut, nPeerRem);
              EXPECT_EQ(out.modeOut, nPeerRem == 0u ? EpcdMode::Empty : EpcdMode::Compressed);
              EXPECT_TRUE(decTok == sideIn[peer].tokens);
              EXPECT_TRUE(decExp == sideIn[peer].expertIds);
              EXPECT_TRUE(decWgt == sideIn[peer].weights);
              EXPECT_TRUE(decSlot == sideIn[peer].dstSlots);
              EXPECT_TRUE(decCounts == sideIn[peer].rankCounts);
              if (nPeerRem > 0u && spec.densePayload[peer]) {
                const auto* dir =
                    reinterpret_cast<const EpcdFusedDirEntry*>(ranks[side].recvBuf.data() + hdr->dirOffset);
                EXPECT_NE(dir[0].desc & EpcdTokenFlagDense, 0u);
              }
            } else if (!sideIn[peer].rawBytes.empty()) {
              EXPECT_EQ(
                  std::memcmp(ranks[side].recvBuf.data(), sideIn[peer].rawBytes.data(), sideIn[peer].rawBytes.size()),
                  0);
            }
          }

          // Last exiting worker cleanly resets per-epoch stream signals and updates ALL 256 dispatchFlags_ slots.
          if (ranks[side].nCompletedDispatchStream.fetch_add(1, std::memory_order_acq_rel) == nWorkers - 1) {
            ranks[side].nCompletedDispatchStream.store(0, std::memory_order_relaxed);
            ranks[side].dispatchSendReady.store(0, std::memory_order_relaxed);
            ranks[side].dispatchRemoteReady.store(0, std::memory_order_relaxed);
            for (size_t slot = 0; slot < ranks[side].dispatchFlags.size(); ++slot) {
              ranks[side].dispatchFlags[slot] = static_cast<uint32_t>(spec.epoch);
            }
          }
        });
      }
    }
    for (auto& t : threads) t.join();

    // Verify zero stale state and all 256 dispatchFlags_ slots updated at end of every epoch.
    for (int side = 0; side < 2; ++side) {
      EXPECT_EQ(ranks[side].nCompletedRemotePack.load(), 0);
      EXPECT_EQ(ranks[side].nCompletedDispatchStream.load(), 0);
      EXPECT_EQ(ranks[side].dispatchSendReady.load(), 0);
      EXPECT_EQ(ranks[side].dispatchRemoteReady.load(), 0);
      EXPECT_EQ(ranks[side].codecPayloadCursor.load(), 0u);
      for (uint32_t f : ranks[side].dispatchFlags) {
        EXPECT_EQ(f, static_cast<uint32_t>(spec.epoch));
      }
    }
  }
}

TEST(EpMrcExchangeTest, GpuNetIoBlueFlameSlotMapping) {
  using mscclpp::detail::gpuNetIoBlueFlameSlot;
  using mscclpp::detail::kGpuNetIoBlueFlameSlotCount;
  EXPECT_EQ(kGpuNetIoBlueFlameSlotCount, 64u);

  // Warp 0 lanes 0..31 map 1:1 to slots 0..31 (preserving single-warp multi-lane callers).
  std::vector<bool> seen(kGpuNetIoBlueFlameSlotCount, false);
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const uint32_t slot = gpuNetIoBlueFlameSlot(lane);
    EXPECT_EQ(slot, lane);
    EXPECT_TRUE(!seen[slot]);
    seen[slot] = true;
  }

  // Warps 1..32 lane 0 map to disjoint slots 32..63 (enabling multi-warp parallel QP posting).
  for (uint32_t warp = 1u; warp <= 32u; ++warp) {
    const uint32_t slot = gpuNetIoBlueFlameSlot(warp * 32u);
    EXPECT_EQ(slot, 31u + warp);
    EXPECT_TRUE(slot < kGpuNetIoBlueFlameSlotCount);
    EXPECT_TRUE(!seen[slot]);
    seen[slot] = true;
    // Non-zero lanes in warps 1..32 fall back cleanly to submit_db.
    for (uint32_t lane = 1u; lane < 32u; ++lane) {
      EXPECT_EQ(gpuNetIoBlueFlameSlot(warp * 32u + lane), kGpuNetIoBlueFlameSlotCount);
    }
  }

  // Every valid slot [0, 64) is covered uniquely, and warp 33+ falls back cleanly.
  for (uint32_t s = 0u; s < kGpuNetIoBlueFlameSlotCount; ++s) EXPECT_TRUE(seen[s]);
  EXPECT_EQ(gpuNetIoBlueFlameSlot(33u * 32u), kGpuNetIoBlueFlameSlotCount);
  EXPECT_EQ(gpuNetIoBlueFlameSlot(2048u), kGpuNetIoBlueFlameSlotCount);
}

TEST(EpMrcExchangeTest, DispatchStream4WarpOverlappedPhase1bHandoff) {
  using namespace mscclpp::ep;
  using namespace mscclpp::ep::codec;

  // Use H=512, N=70 so dense frames exceed MrcDirectTinyFrameBytes (64 KiB -> 4 QPs) while
  // 0-token and RLE frames stay <= 64 KiB (1 QP), exercising asymmetric 1-QP vs 4-QP handoff
  // with Phase 1B running concurrently with CTA 0's RDMA posting (single-stage dispatchRemoteReady=1).
  constexpr uint32_t H = 512;
  constexpr uint32_t K = 4;
  constexpr uint32_t R = 16;
  constexpr uint32_t N = 70;
  constexpr int nWorkers = 8;
  constexpr int nQps = 4;
  const uint32_t frameCap = epcdFusedMaxFrameBytes(N, H, K, R);

  struct RankState {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::atomic<int> nCompletedRemotePack{0};
    std::atomic<int> nCompletedProducers{0};
    std::atomic<int> nCompletedDispatchStream{0};
    std::atomic<int> dispatchSendReady{0};
    std::atomic<int> dispatchRemoteReady{0};
    std::atomic<uint32_t> codecSendBytes{0};
    std::atomic<bool> holdRdmaPost{false};
    std::atomic<int> qpRecvArrived[nQps];
    explicit RankState(size_t cap) : sendBuf(cap, 0), recvBuf(cap, 0) {
      for (int q = 0; q < nQps; ++q) {
        qpRecvArrived[q].store(0, std::memory_order_relaxed);
      }
    }
  };

  RankState ranks[2]{RankState(frameCap), RankState(frameCap)};
  int expectedRecvSeq[2][nQps] = {};

  struct EpochSpec {
    uint64_t epoch;
    uint32_t remoteTokens[2];
    bool densePayload[2];
    int expectedSendQps[2];
  };
  const std::vector<EpochSpec> epochs = {
      {1, {0, 0}, {false, false}, {1, 1}},  // 0 tokens on both ranks -> 128 B Empty -> 1 QP
      {2, {0, N}, {false, true}, {1, 4}},   // Asymmetric: 0-token (1 QP) vs >64 KiB dense (4 QPs)
      {3, {N, N}, {true, false}, {4, 1}},   // Asymmetric: >64 KiB dense (4 QPs) vs RLE <=64 KiB (1 QP)
      {4, {N, N}, {true, true}, {4, 4}},    // Symmetric >64 KiB dense (4 QPs on both sides)
  };

  for (const auto& spec : epochs) {
    struct SideInput {
      uint32_t srcRank = 0;
      uint32_t dstRank = 0;
      std::vector<uint16_t> tokens;
      std::vector<int32_t> expertIds;
      std::vector<float> weights;
      std::vector<int32_t> dstSlots;
      std::vector<int32_t> rankCounts;
    } sideIn[2];

    for (int side = 0; side < 2; ++side) {
      sideIn[side].srcRank = side == 0 ? 0u : 8u;
      sideIn[side].dstRank = side == 0 ? 8u : 0u;
      const uint32_t nRem = spec.remoteTokens[side];
      sideIn[side].rankCounts.assign(R, 0);
      sideIn[side].rankCounts[sideIn[side].dstRank] = static_cast<int32_t>(nRem);
      sideIn[side].expertIds.resize(nRem * K);
      sideIn[side].weights.resize(nRem * K);
      sideIn[side].dstSlots.resize(nRem * K);
      sideIn[side].tokens.resize(nRem * H);
      for (uint32_t t = 0; t < nRem; ++t) {
        for (uint32_t k = 0; k < K; ++k) {
          sideIn[side].expertIds[t * K + k] = static_cast<int32_t>(sideIn[side].dstRank * 4u + k);
          sideIn[side].weights[t * K + k] = 0.25f * static_cast<float>(k + 1u);
          sideIn[side].dstSlots[t * K + k] = static_cast<int32_t>(t);
        }
        for (uint32_t h = 0; h < H; ++h) {
          sideIn[side].tokens[t * H + h] =
              spec.densePayload[side] ? static_cast<uint16_t>((t * 257u + h * 977u + spec.epoch * 31u) & 0xFFFFu)
                                      : static_cast<uint16_t>(0x3C00u + (t % 2u));
        }
      }
      const int peer = 1 - side;
      for (int q = 0; q < spec.expectedSendQps[side]; ++q) expectedRecvSeq[peer][q]++;
      // Hold RDMA posting on epoch 1 until Phase 1B finishes, proving Phase 1B never stalls on RDMA post.
      ranks[side].holdRdmaPost.store(spec.epoch == 1, std::memory_order_release);
    }

    std::vector<std::thread> threads;
    for (int side = 0; side < 2; ++side) {
      const int peer = 1 - side;
      // CTA 0: 4-warp parallel QP posting + single-stage dispatchRemoteReady = 1 on recv completion.
      threads.emplace_back([&, side, peer]() {
        while (ranks[side].dispatchSendReady.load(std::memory_order_acquire) < 1) std::this_thread::yield();
        ranks[side].dispatchSendReady.store(0, std::memory_order_relaxed);
        while (ranks[side].holdRdmaPost.load(std::memory_order_acquire)) std::this_thread::yield();
        const size_t sendBytes = static_cast<size_t>(ranks[side].codecSendBytes.load(std::memory_order_relaxed));
        const int sendQps = effectiveMrcDirectQps(sendBytes, nQps, MrcDirectTinyFrameBytes);
        EXPECT_EQ(sendQps, spec.expectedSendQps[side]);

        // 4-warp parallel posting (disjoint BlueFlame slots 0, 32, 33, 34).
        std::vector<std::thread> qpWarps;
        for (int q = 0; q < sendQps; ++q) {
          qpWarps.emplace_back([&, q]() {
            const MrcSlice slice = computeMrcSlice(sendBytes, q, sendQps);
            if (slice.bytes > 0) {
              std::memcpy(ranks[peer].recvBuf.data() + slice.offset, ranks[side].sendBuf.data() + slice.offset,
                          slice.bytes);
            }
            ranks[peer].qpRecvArrived[q].fetch_add(1, std::memory_order_release);
          });
        }
        for (auto& qw : qpWarps) qw.join();

        // Wait QP 0, inspect hdr->frameBytes, then wait QPs 1..recvQps-1 in parallel.
        while (ranks[side].qpRecvArrived[0].load(std::memory_order_acquire) < expectedRecvSeq[side][0]) {
          std::this_thread::yield();
        }
        const auto* hdr = reinterpret_cast<const EpcdFusedHeader*>(ranks[side].recvBuf.data());
        const int recvQps = effectiveMrcDirectQps(hdr->frameBytes, nQps, MrcDirectTinyFrameBytes);
        EXPECT_EQ(recvQps, spec.expectedSendQps[peer]);
        for (int q = 1; q < recvQps; ++q) {
          while (ranks[side].qpRecvArrived[q].load(std::memory_order_acquire) < expectedRecvSeq[side][q]) {
            std::this_thread::yield();
          }
        }
        ranks[side].dispatchRemoteReady.store(1, std::memory_order_release);
      });

      // Worker CTAs: Phase 1A -> overlapped Phase 1B (no RDMA stall) -> RDMA gate (>=1) -> Phase 2 -> reset.
      for (int w = 0; w < nWorkers; ++w) {
        threads.emplace_back([&, side, peer, w]() {
          if (ranks[side].nCompletedRemotePack.fetch_add(1, std::memory_order_acq_rel) == nWorkers - 1) {
            ranks[side].nCompletedRemotePack.store(0, std::memory_order_relaxed);
            const uint32_t nRem = spec.remoteTokens[side];
            EpcdFusedHostInput in{sideIn[side].tokens.empty() ? nullptr : sideIn[side].tokens.data(),
                                  sideIn[side].expertIds.empty() ? nullptr : sideIn[side].expertIds.data(),
                                  sideIn[side].weights.empty() ? nullptr : sideIn[side].weights.data(),
                                  sideIn[side].dstSlots.empty() ? nullptr : sideIn[side].dstSlots.data(),
                                  sideIn[side].rankCounts.data(),
                                  nRem,
                                  N,
                                  H,
                                  K,
                                  R,
                                  spec.epoch,
                                  sideIn[side].srcRank,
                                  sideIn[side].dstRank};
            uint32_t frameBytes = 0;
            EXPECT_EQ(encodeEpcdFusedHost(in, ranks[side].sendBuf.data(), frameCap, &frameBytes), EpcdStatus::Ok);
            ranks[side].codecSendBytes.store(frameBytes, std::memory_order_relaxed);
            ranks[side].dispatchSendReady.store(1, std::memory_order_release);
          }

          // Phase 1B completes WITHOUT waiting on CTA 0's RDMA posting; on epoch 1 this unblocks CTA 0.
          if (ranks[side].nCompletedProducers.fetch_add(1, std::memory_order_acq_rel) == nWorkers - 1) {
            ranks[side].holdRdmaPost.store(false, std::memory_order_release);
          }

          // Phase 2 gate: wait for all recvQps to arrive before decoding.
          while (ranks[side].dispatchRemoteReady.load(std::memory_order_acquire) < 1) std::this_thread::yield();
          if (w == 0) {
            const uint32_t nPeerRem = spec.remoteTokens[peer];
            const auto* hdr = reinterpret_cast<const EpcdFusedHeader*>(ranks[side].recvBuf.data());
            std::vector<uint16_t> decTok(nPeerRem * H, 0xBEEFu);
            std::vector<int32_t> decExp(nPeerRem * K, -99);
            std::vector<float> decWgt(nPeerRem * K, -1.0f);
            std::vector<int32_t> decSlot(nPeerRem * K, -99);
            std::vector<int32_t> decCounts(R, -1);
            EpcdFusedHostOutput out{decTok.empty() ? nullptr : decTok.data(),
                                    decExp.empty() ? nullptr : decExp.data(),
                                    decWgt.empty() ? nullptr : decWgt.data(),
                                    decSlot.empty() ? nullptr : decSlot.data(),
                                    decCounts.data(),
                                    0,
                                    EpcdMode::Empty};
            EXPECT_EQ(decodeEpcdFusedHost(ranks[side].recvBuf.data(), hdr->frameBytes, spec.epoch, sideIn[peer].srcRank,
                                          sideIn[peer].dstRank, H, K, R, N, &out),
                      EpcdStatus::Ok);
            EXPECT_EQ(out.nRemoteTokensOut, nPeerRem);
            EXPECT_TRUE(decTok == sideIn[peer].tokens);
            EXPECT_TRUE(decExp == sideIn[peer].expertIds);
            EXPECT_TRUE(decWgt == sideIn[peer].weights);
            EXPECT_TRUE(decSlot == sideIn[peer].dstSlots);
            EXPECT_TRUE(decCounts == sideIn[peer].rankCounts);
          }

          if (ranks[side].nCompletedDispatchStream.fetch_add(1, std::memory_order_acq_rel) == nWorkers - 1) {
            ranks[side].nCompletedDispatchStream.store(0, std::memory_order_relaxed);
            ranks[side].nCompletedProducers.store(0, std::memory_order_relaxed);
            ranks[side].dispatchSendReady.store(0, std::memory_order_relaxed);
            ranks[side].dispatchRemoteReady.store(0, std::memory_order_relaxed);
          }
        });
      }
    }
    for (auto& t : threads) t.join();
    for (int side = 0; side < 2; ++side) {
      EXPECT_EQ(ranks[side].nCompletedRemotePack.load(), 0);
      EXPECT_EQ(ranks[side].nCompletedProducers.load(), 0);
      EXPECT_EQ(ranks[side].nCompletedDispatchStream.load(), 0);
      EXPECT_EQ(ranks[side].dispatchSendReady.load(), 0);
      EXPECT_EQ(ranks[side].dispatchRemoteReady.load(), 0);
    }
  }
}

TEST(EpMrcExchangeTest, EpcdVectorizedPass1RunScanParity) {
  // Mirrors epcdFusedEncodeTokenBlock Pass 1 vectorized uint64_t scan against scalar reference
  // across aligned (H=7168, NThreads=256 -> kChunk=28) and unaligned/odd chunk layouts.
  auto checkLayout = [](uint32_t hidden, uint32_t nThreads, const std::vector<uint16_t>& tok) {
    const uint32_t kChunk = (hidden + nThreads - 1u) / nThreads;
    const uint16_t* stagedTok = tok.data();
    for (uint32_t tid = 0; tid < nThreads; ++tid) {
      const uint32_t start = tid * kChunk;
      const uint32_t end = (start + kChunk < hidden) ? (start + kChunk) : hidden;

      uint32_t refRuns = 0u;
      uint32_t refFirst = 0u;
      if (start < end) {
        uint16_t prev = (start == 0u) ? static_cast<uint16_t>(~stagedTok[0]) : stagedTok[start - 1u];
        for (uint32_t i = start; i < end; ++i) {
          const uint16_t cur = stagedTok[i];
          if (i == 0u || cur != prev) {
            if (refRuns == 0u) refFirst = i;
            ++refRuns;
          }
          prev = cur;
        }
      }

      uint32_t vecRuns = 0u;
      uint32_t vecFirst = 0u;
      if (start < end) {
        uint16_t prev = (start == 0u) ? static_cast<uint16_t>(~stagedTok[0]) : stagedTok[start - 1u];
        uint32_t i = start;
        if (((start & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(stagedTok) & 7u) == 0u)) {
          const uint32_t vecEnd = end & ~3u;
          for (; i < vecEnd; i += 4u) {
            uint64_t w = 0;
            std::memcpy(&w, stagedTok + i, sizeof(w));
            const uint64_t rep = static_cast<uint64_t>(prev) * 0x0001000100010001ULL;
            if (w != rep || i == 0u) {
              const uint16_t v0 = static_cast<uint16_t>(w);
              const uint16_t v1 = static_cast<uint16_t>(w >> 16u);
              const uint16_t v2 = static_cast<uint16_t>(w >> 32u);
              const uint16_t v3 = static_cast<uint16_t>(w >> 48u);
              if (i == 0u || v0 != prev) {
                if (vecRuns == 0u) vecFirst = i;
                ++vecRuns;
              }
              if (v1 != v0) {
                if (vecRuns == 0u) vecFirst = i + 1u;
                ++vecRuns;
              }
              if (v2 != v1) {
                if (vecRuns == 0u) vecFirst = i + 2u;
                ++vecRuns;
              }
              if (v3 != v2) {
                if (vecRuns == 0u) vecFirst = i + 3u;
                ++vecRuns;
              }
              prev = v3;
            }
          }
        }
        for (; i < end; ++i) {
          const uint16_t cur = stagedTok[i];
          if (i == 0u || cur != prev) {
            if (vecRuns == 0u) vecFirst = i;
            ++vecRuns;
          }
          prev = cur;
        }
      }

      EXPECT_EQ(vecRuns, refRuns);
      EXPECT_EQ(vecFirst, refFirst);
    }
  };

  // 1. Constant 7168-element BF16 token (1-run RLE benchmark fixture).
  std::vector<uint16_t> constantTok(7168, 0x3C00u);
  checkLayout(7168, 256, constantTok);

  // 2. Transitions at every mod-4 offset inside 28-element chunks + chunk boundaries.
  std::vector<uint16_t> boundaryTok(7168, 0x3C00u);
  for (uint32_t pos : {0u, 1u, 2u, 3u, 4u, 27u, 28u, 29u, 30u, 31u, 32u, 55u, 56u, 7167u}) {
    boundaryTok[pos] = static_cast<uint16_t>(0x4000u + pos);
  }
  checkLayout(7168, 256, boundaryTok);

  // 3. Dense alternating token (every element changes).
  std::vector<uint16_t> denseTok(7168);
  for (uint32_t i = 0; i < 7168; ++i) denseTok[i] = static_cast<uint16_t>(i);
  checkLayout(7168, 256, denseTok);

  // 4. Odd/unaligned hidden & chunk size fallback.
  std::vector<uint16_t> oddTok(771);
  for (uint32_t i = 0; i < 771; ++i) oddTok[i] = static_cast<uint16_t>((i / 5u) * 17u);
  checkLayout(771, 256, oddTok);
}

TEST(EpMrcExchangeTest, TinyFrameSingleQpBoundariesAndAsymmetricSelfDescribing) {
  using namespace mscclpp::ep;
  constexpr int Qps = 4;

  // Boundary checks for effectiveMrcDirectQps across 1..4 QPs.
  for (int nQps = 1; nQps <= Qps; ++nQps) {
    EXPECT_EQ(effectiveMrcDirectQps(0, nQps), 1);
    EXPECT_EQ(effectiveMrcDirectQps(64, nQps), 1);
    EXPECT_EQ(effectiveMrcDirectQps(128, nQps), 1);
    EXPECT_EQ(effectiveMrcDirectQps(15872, nQps), 1);
    EXPECT_EQ(effectiveMrcDirectQps(MrcDirectTinyFrameBytes, nQps), 1);
    EXPECT_EQ(effectiveMrcDirectQps(MrcDirectTinyFrameBytes + 16, nQps), nQps);
  }

  struct Peer {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::vector<std::atomic<uint64_t>> rxSignals;
    std::vector<uint64_t> expectedRx;
    std::vector<int> wqeCounts;
    std::vector<int> waitCounts;
    std::atomic<int> bcastEpoch{0};
    std::atomic<int> bcastValue{1};

    explicit Peer(size_t cap)
        : sendBuf(cap, 0), recvBuf(cap, 0), rxSignals(Qps), expectedRx(Qps, 0), wqeCounts(Qps, 0), waitCounts(Qps, 0) {
      for (int q = 0; q < Qps; ++q) rxSignals[q].store(0);
    }
  };

  struct Adapter {
    Peer* local;
    Peer* remote;

    int width() const { return Qps; }
    void put(int q, size_t dst, size_t src, size_t bytes) {
      ++local->wqeCounts[q];
      std::copy_n(local->sendBuf.data() + src, bytes, remote->recvBuf.data() + dst);
    }
    void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
      ++local->wqeCounts[q];
      std::copy_n(local->sendBuf.data() + src, bytes, remote->recvBuf.data() + dst);
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }
    void signal(int q) {
      ++local->wqeCounts[q];
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }
    void wait(int q) {
      ++local->waitCounts[q];
      const uint64_t target = ++local->expectedRx[q];
      while (local->rxSignals[q].load(std::memory_order_acquire) < target) {
        std::this_thread::yield();
      }
    }
    void flush(int) {}
  };

  constexpr size_t BufCap = 128 * 1024;
  Peer peerA(BufCap);
  Peer peerB(BufCap);
  Adapter adapterA{&peerA, &peerB};
  Adapter adapterB{&peerB, &peerA};

  // Embed frameBytes at offset 8 (matching EpcdFusedHeader::frameBytes) when size >= 64,
  // or treat 0-byte frames as self-describing 0-byte frames.
  auto writeFrame = [](Peer& p, size_t bytes, uint8_t tag) {
    for (size_t i = 0; i < bytes; ++i) p.sendBuf[i] = static_cast<uint8_t>((tag + i * 7u) & 0xffu);
    if (bytes >= 12) {
      const uint32_t fb = static_cast<uint32_t>(bytes);
      std::memcpy(p.sendBuf.data() + 8, &fb, sizeof(fb));
    } else if (bytes == 0) {
      const uint32_t fb = 0;
      std::memcpy(p.recvBuf.data() + 8, &fb, sizeof(fb));
    }
  };

  struct Case {
    size_t bytesAtoB;
    size_t bytesBtoA;
  };
  const std::vector<Case> cases = {
      {0, 0},
      {64, 64},
      {128, MrcDirectTinyFrameBytes},
      {MrcDirectTinyFrameBytes, MrcDirectTinyFrameBytes + 16},  // Asymmetric across exact 64 KiB boundary
      {MrcDirectTinyFrameBytes + 16, 64},                       // Reverse asymmetric
      {MrcDirectTinyFrameBytes + 16, 96 * 1024},                // Both multi-QP
      {15872, 15872},                                           // 15.5 KiB EPC-D steady-state
  };

  for (size_t e = 0; e < cases.size(); ++e) {
    const auto& c = cases[e];
    const uint8_t tagA = static_cast<uint8_t>(11 + e * 29);
    const uint8_t tagB = static_cast<uint8_t>(53 + e * 37);
    const int epochNum = static_cast<int>(e + 1);
    const std::vector<int> prevWqeA = peerA.wqeCounts;
    const std::vector<int> prevWqeB = peerB.wqeCounts;
    const std::vector<int> prevWaitA = peerA.waitCounts;
    const std::vector<int> prevWaitB = peerB.waitCounts;

    if (c.bytesBtoA == 0) {
      const uint32_t zero = 0;
      std::memcpy(peerA.recvBuf.data() + 8, &zero, sizeof(zero));
    }
    if (c.bytesAtoB == 0) {
      const uint32_t zero = 0;
      std::memcpy(peerB.recvBuf.data() + 8, &zero, sizeof(zero));
    }
    writeFrame(peerA, c.bytesAtoB, tagA);
    writeFrame(peerB, c.bytesBtoA, tagB);

    std::vector<std::thread> threads;
    for (int q = 0; q < Qps; ++q) {
      threads.emplace_back([&, q] {
        const int rQps = exchangeMrcDirectSelfDescribingLane(
            adapterA, q, 0, 0, c.bytesAtoB,
            [&]() -> size_t {
              uint32_t fb = 0;
              std::memcpy(&fb, peerA.recvBuf.data() + 8, sizeof(fb));
              return static_cast<size_t>(fb);
            },
            [&](int lane, int val) -> int {
              if (lane == 0) {
                peerA.bcastValue.store(val, std::memory_order_relaxed);
                peerA.bcastEpoch.store(epochNum, std::memory_order_release);
              } else {
                while (peerA.bcastEpoch.load(std::memory_order_acquire) < epochNum) std::this_thread::yield();
              }
              return peerA.bcastValue.load(std::memory_order_relaxed);
            },
            MrcDirectMaxWqeBytes, /*deferFlush=*/true);
        EXPECT_EQ(rQps, adaptiveMrcDirectQps(c.bytesBtoA, Qps));
      });
      threads.emplace_back([&, q] {
        const int rQps = exchangeMrcDirectSelfDescribingLane(
            adapterB, q, 0, 0, c.bytesBtoA,
            [&]() -> size_t {
              uint32_t fb = 0;
              std::memcpy(&fb, peerB.recvBuf.data() + 8, sizeof(fb));
              return static_cast<size_t>(fb);
            },
            [&](int lane, int val) -> int {
              if (lane == 0) {
                peerB.bcastValue.store(val, std::memory_order_relaxed);
                peerB.bcastEpoch.store(epochNum, std::memory_order_release);
              } else {
                while (peerB.bcastEpoch.load(std::memory_order_acquire) < epochNum) std::this_thread::yield();
              }
              return peerB.bcastValue.load(std::memory_order_relaxed);
            },
            MrcDirectMaxWqeBytes, /*deferFlush=*/true);
        EXPECT_EQ(rQps, adaptiveMrcDirectQps(c.bytesAtoB, Qps));
      });
    }
    for (auto& t : threads) t.join();

    const int expectedSendA = adaptiveMrcDirectQps(c.bytesAtoB, Qps);
    const int expectedSendB = adaptiveMrcDirectQps(c.bytesBtoA, Qps);
    for (int q = 0; q < Qps; ++q) {
      EXPECT_EQ(peerA.wqeCounts[q] - prevWqeA[q], q < expectedSendA ? 1 : 0);
      EXPECT_EQ(peerB.wqeCounts[q] - prevWqeB[q], q < expectedSendB ? 1 : 0);
      EXPECT_EQ(peerA.waitCounts[q] - prevWaitA[q], q < expectedSendB ? 1 : 0);
      EXPECT_EQ(peerB.waitCounts[q] - prevWaitB[q], q < expectedSendA ? 1 : 0);
    }
    for (size_t i = 0; i < c.bytesAtoB; ++i) EXPECT_EQ(peerB.recvBuf[i], peerA.sendBuf[i]);
    for (size_t i = 0; i < c.bytesBtoA; ++i) EXPECT_EQ(peerA.recvBuf[i], peerB.sendBuf[i]);
  }
}

TEST(EpMrcExchangeTest, AsymmetricStreamCombineAndReceiveVisibilityContract) {
  using namespace mscclpp::ep;
  constexpr int Qps = 4;
  // 28 KiB per FP32 token (7168 * 4 B): 0..2 tokens <= 64 KiB (1 QP), >= 3 tokens > 64 KiB (4 QPs).
  constexpr size_t TokenBytes = 7168 * sizeof(float);

  struct VisPeer {
    bool implicitVisibility;
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::vector<std::atomic<int>> combineQpReady;
    std::vector<std::atomic<uint64_t>> rxSignals;
    std::vector<std::atomic<uint64_t>> qpSignals;
    std::vector<uint64_t> expectedRx;
    std::vector<int> wqeCounts;
    std::vector<int> dmaFenceCounts;

    VisPeer(int maxTokens, bool implicitVis)
        : implicitVisibility(implicitVis),
          sendBuf(static_cast<size_t>(maxTokens) * TokenBytes, 0),
          recvBuf(static_cast<size_t>(maxTokens) * TokenBytes, 0),
          combineQpReady(Qps),
          rxSignals(Qps),
          qpSignals(Qps),
          expectedRx(Qps, 0),
          wqeCounts(Qps, 0),
          dmaFenceCounts(Qps, 0) {
      for (int q = 0; q < Qps; ++q) {
        combineQpReady[q].store(0);
        rxSignals[q].store(0);
        qpSignals[q].store(0);
      }
    }
  };

  struct VisAdapter {
    VisPeer* local;
    VisPeer* remote;

    int width() const { return Qps; }
    void put(int q, size_t dst, size_t src, size_t bytes) {
      ++local->wqeCounts[q];
      std::copy_n(local->sendBuf.data() + src, bytes, remote->recvBuf.data() + dst);
    }
    void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
      ++local->wqeCounts[q];
      std::copy_n(local->sendBuf.data() + src, bytes, remote->recvBuf.data() + dst);
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }
    void signal(int q) {
      ++local->wqeCounts[q];
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }
    void wait(int q) {
      const uint64_t target = ++local->expectedRx[q];
      while (local->rxSignals[q].load(std::memory_order_acquire) < target) {
        std::this_thread::yield();
      }
      // Mirrors GpuNetIoImmediateDeviceHandle::progress() for tag == 0 signals:
      // Explicit invokes completeReceiveDma(); Implicit relies on hardware CQE visibility.
      if (!local->implicitVisibility) ++local->dmaFenceCounts[q];
    }
    void flush(int) {}
  };

  for (bool implicitVis : {false, true}) {
    VisPeer peerA(16, implicitVis);
    VisPeer peerB(16, implicitVis);
    VisAdapter adapterA{&peerA, &peerB};
    VisAdapter adapterB{&peerB, &peerA};

    struct EpochCase {
      int tokensAtoB;
      int tokensBtoA;
    };
    const std::vector<EpochCase> epochs = {
        {0, 0},    // 0 B -> 1 QP both sides
        {2, 2},    // 56 KiB <= 64 KiB -> 1 QP both sides
        {2, 3},    // Asymmetric: 56 KiB (1 QP) vs 84 KiB (4 QPs)
        {16, 1},   // Reverse asymmetric: 448 KiB (4 QPs) vs 28 KiB (1 QP)
        {16, 16},  // Both multi-QP (4 QPs)
    };

    for (size_t e = 0; e < epochs.size(); ++e) {
      const auto& c = epochs[e];
      const int sendQpsA = effectiveMrcDirectQps(static_cast<size_t>(c.tokensAtoB) * TokenBytes, Qps);
      const int sendQpsB = effectiveMrcDirectQps(static_cast<size_t>(c.tokensBtoA) * TokenBytes, Qps);
      const std::vector<int> prevWqeA = peerA.wqeCounts;
      const std::vector<int> prevWqeB = peerB.wqeCounts;
      const std::vector<int> prevFenceA = peerA.dmaFenceCounts;
      const std::vector<int> prevFenceB = peerB.dmaFenceCounts;
      for (int q = 0; q < Qps; ++q) {
        peerA.combineQpReady[q].store(0, std::memory_order_relaxed);
        peerB.combineQpReady[q].store(0, std::memory_order_relaxed);
        peerA.qpSignals[q].store(0, std::memory_order_relaxed);
        peerB.qpSignals[q].store(0, std::memory_order_relaxed);
      }

      std::vector<std::thread> threads;
      for (int q = 0; q < Qps; ++q) {
        threads.emplace_back([&, q] {
          const MrcTokenSlice ts = computeMrcTokenSlice(c.tokensAtoB, q, sendQpsA);
          const MrcSlice bs{static_cast<size_t>(ts.offset) * TokenBytes, static_cast<size_t>(ts.count) * TokenBytes};
          exchangeMrcDirectStreamLaneAsym(
              adapterA, q, sendQpsA, sendQpsB, 0, 0, bs,
              [&] {
                while (peerA.combineQpReady[q].load(std::memory_order_acquire) < ts.count) std::this_thread::yield();
              },
              [&](int lane) { peerA.qpSignals[lane].store(1, std::memory_order_release); }, MrcDirectMaxWqeBytes,
              /*deferFlush=*/true);
        });
        threads.emplace_back([&, q] {
          const MrcTokenSlice ts = computeMrcTokenSlice(c.tokensBtoA, q, sendQpsB);
          const MrcSlice bs{static_cast<size_t>(ts.offset) * TokenBytes, static_cast<size_t>(ts.count) * TokenBytes};
          exchangeMrcDirectStreamLaneAsym(
              adapterB, q, sendQpsB, sendQpsA, 0, 0, bs,
              [&] {
                while (peerB.combineQpReady[q].load(std::memory_order_acquire) < ts.count) std::this_thread::yield();
              },
              [&](int lane) { peerB.qpSignals[lane].store(1, std::memory_order_release); }, MrcDirectMaxWqeBytes,
              /*deferFlush=*/true);
        });
      }

      auto pack = [](VisPeer& p, int nTokens, int sendQps, uint8_t tag) {
        for (int idx = 0; idx < nTokens; ++idx) {
          std::fill_n(p.sendBuf.data() + static_cast<size_t>(idx) * TokenBytes, TokenBytes,
                      static_cast<uint8_t>((tag + idx) & 0xffu));
          const int q = mrcTokenQp(idx, nTokens, sendQps);
          p.combineQpReady[q].fetch_add(1, std::memory_order_release);
        }
      };
      const uint8_t tagA = static_cast<uint8_t>(21 + e * 17 + (implicitVis ? 5 : 0));
      const uint8_t tagB = static_cast<uint8_t>(91 + e * 23 + (implicitVis ? 7 : 0));
      std::thread packA(pack, std::ref(peerA), c.tokensAtoB, sendQpsA, tagA);
      std::thread packB(pack, std::ref(peerB), c.tokensBtoA, sendQpsB, tagB);
      packA.join();
      packB.join();
      for (auto& t : threads) t.join();

      for (int q = 0; q < Qps; ++q) {
        EXPECT_EQ(peerA.wqeCounts[q] - prevWqeA[q], q < sendQpsA ? 1 : 0);
        EXPECT_EQ(peerB.wqeCounts[q] - prevWqeB[q], q < sendQpsB ? 1 : 0);
        // Under Implicit, receiver DMA completion fences are 0; under Explicit, 1 per active recv QP.
        EXPECT_EQ(peerA.dmaFenceCounts[q] - prevFenceA[q], (!implicitVis && q < sendQpsB) ? 1 : 0);
        EXPECT_EQ(peerB.dmaFenceCounts[q] - prevFenceB[q], (!implicitVis && q < sendQpsA) ? 1 : 0);
      }
      for (int t = 0; t < c.tokensAtoB; ++t) {
        const int q = mrcTokenQp(t, c.tokensAtoB, sendQpsA);
        EXPECT_EQ(peerB.qpSignals[q].load(std::memory_order_acquire), uint64_t{1});
        EXPECT_EQ(peerB.recvBuf[static_cast<size_t>(t) * TokenBytes], static_cast<uint8_t>((tagA + t) & 0xffu));
        EXPECT_EQ(peerB.recvBuf[static_cast<size_t>(t + 1) * TokenBytes - 1], static_cast<uint8_t>((tagA + t) & 0xffu));
      }
      for (int t = 0; t < c.tokensBtoA; ++t) {
        const int q = mrcTokenQp(t, c.tokensBtoA, sendQpsB);
        EXPECT_EQ(peerA.qpSignals[q].load(std::memory_order_acquire), uint64_t{1});
        EXPECT_EQ(peerA.recvBuf[static_cast<size_t>(t) * TokenBytes], static_cast<uint8_t>((tagB + t) & 0xffu));
        EXPECT_EQ(peerA.recvBuf[static_cast<size_t>(t + 1) * TokenBytes - 1], static_cast<uint8_t>((tagB + t) & 0xffu));
      }
    }
  }
}

TEST(EpccFusedCodecTest, AsymmetricSingleQpVsMultiQpSelfDescribingExchange) {
  using namespace mscclpp::ep;
  using namespace mscclpp::ep::codec;

  // Rank 0 sends a tiny <= 64 KiB EPC-C-RLE frame (1 WQE on QP 0);
  // Rank 1 sends a > 64 KiB dense FP32 EPC-C-RLE frame (4 WQEs across 4 QPs) containing NaN, -0.0, subnormals.
  constexpr uint32_t H = 2048;
  constexpr uint32_t N = 16;  // 16 * 2048 * 4 = 128 KiB dense > 64 KiB MrcDirectTinyFrameBytes
  constexpr int Qps = 4;
  const uint32_t cap = epccFusedMaxFrameBytes(N, H);

  std::vector<uint32_t> tokA(N * H, 0x3F800000u);  // Constant 1.0f -> tiny ~1 KB frame (1 QP)
  std::vector<uint32_t> tokB(N * H, 0u);
  for (uint32_t i = 0; i < N * H; ++i) {
    tokB[i] = 0x3F800000u ^ ((i * 2654435761u) & 0x00FFFFFFu);
  }
  tokB[0] = 0x80000000u;  // -0.0f
  tokB[1] = 0x00000001u;  // min positive subnormal
  tokB[2] = 0x807FFFFFu;  // max negative subnormal
  tokB[3] = 0x7FC12345u;  // quiet NaN payload
  tokB[4] = 0xFF800000u;  // -inf

  struct Peer {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::atomic<uint64_t> rxSignals[Qps];
    int wqeCounts[Qps]{};
    int waitCounts[Qps]{};
    explicit Peer(size_t n) : sendBuf(n, 0), recvBuf(n, 0) {
      for (int q = 0; q < Qps; ++q) rxSignals[q].store(0, std::memory_order_relaxed);
    }
  } peerA(cap), peerB(cap);

  uint32_t frameBytesA = 0, frameBytesB = 0;
  EpccFusedHostInput inA{tokA.data(), N, H, 11, 0, 8};
  EpccFusedHostInput inB{tokB.data(), N, H, 11, 8, 0};
  EXPECT_EQ(encodeEpccFusedHost(inA, peerA.sendBuf.data(), cap, &frameBytesA), EpccStatus::Ok);
  EXPECT_EQ(encodeEpccFusedHost(inB, peerB.sendBuf.data(), cap, &frameBytesB), EpccStatus::Ok);
  EXPECT_LE(frameBytesA, static_cast<uint32_t>(MrcDirectTinyFrameBytes));
  EXPECT_GT(frameBytesB, static_cast<uint32_t>(MrcDirectTinyFrameBytes));

  struct Adapter {
    Peer* self;
    Peer* remote;
    int width() const { return Qps; }
    void put(int q, size_t dst, size_t src, size_t bytes) {
      if (bytes > 0) std::memcpy(remote->recvBuf.data() + dst, self->sendBuf.data() + src, bytes);
      ++self->wqeCounts[q];
    }
    void signal(int q) {
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
      ++self->wqeCounts[q];
    }
    void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
      if (bytes > 0) std::memcpy(remote->recvBuf.data() + dst, self->sendBuf.data() + src, bytes);
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
      ++self->wqeCounts[q];
    }
    void wait(int q) {
      while (self->rxSignals[q].load(std::memory_order_acquire) < 1) std::this_thread::yield();
      ++self->waitCounts[q];
    }
    void flush(int) {}
  };

  auto runPeer = [&](Peer& self, Peer& remote, size_t sendBytes) {
    Adapter adapter{&self, &remote};
    std::atomic<int> bcast{0};
    std::vector<std::thread> lanes;
    for (int lane = 0; lane < Qps; ++lane) {
      lanes.emplace_back([&, lane]() {
        exchangeMrcDirectSelfDescribingLane(
            adapter, lane, 0, 0, sendBytes,
            [&]() -> size_t {
              const auto* hdr = reinterpret_cast<const EpccFusedHeader*>(self.recvBuf.data());
              return static_cast<size_t>(hdr->frameBytes);
            },
            [&](int l, int recvQps) -> int {
              if (l == 0) {
                bcast.store(recvQps, std::memory_order_release);
                return recvQps;
              }
              int v = 0;
              while ((v = bcast.load(std::memory_order_acquire)) == 0) std::this_thread::yield();
              return v;
            },
            MrcDirectMaxWqeBytes, /*deferFlush=*/true);
      });
    }
    for (auto& t : lanes) t.join();
  };

  std::thread tA([&] { runPeer(peerA, peerB, frameBytesA); });
  std::thread tB([&] { runPeer(peerB, peerA, frameBytesB); });
  tA.join();
  tB.join();

  // Verify asymmetric adaptive QP counts: A sent 1 WQE (QP 0 only) & waited qpsB QPs; B sent qpsB WQEs & waited 1 QP.
  const int expectedQpsA = adaptiveMrcDirectQps(frameBytesA, Qps);
  const int expectedQpsB = adaptiveMrcDirectQps(frameBytesB, Qps);
  EXPECT_EQ(expectedQpsA, 1);
  EXPECT_GT(expectedQpsB, 1);
  for (int q = 0; q < Qps; ++q) {
    EXPECT_EQ(peerA.wqeCounts[q], q < expectedQpsA ? 1 : 0);
    EXPECT_EQ(peerA.waitCounts[q], q < expectedQpsB ? 1 : 0);
    EXPECT_EQ(peerB.wqeCounts[q], q < expectedQpsB ? 1 : 0);
    EXPECT_EQ(peerB.waitCounts[q], q < expectedQpsA ? 1 : 0);
  }

  // Verify exact bit-for-bit FP32 roundtrip including -0.0f, subnormals, NaN payload, -inf.
  std::vector<uint32_t> decA(N * H, 0), decB(N * H, 0);
  EpccFusedHostOutput outA{decA.data(), 0, {}};
  EpccFusedHostOutput outB{decB.data(), 0, {}};
  EXPECT_EQ(decodeEpccFusedHost(peerA.recvBuf.data(), frameBytesB, 11, 8, 0, H, N, &outA), EpccStatus::Ok);
  EXPECT_EQ(decodeEpccFusedHost(peerB.recvBuf.data(), frameBytesA, 11, 0, 8, H, N, &outB), EpccStatus::Ok);
  EXPECT_TRUE(decA == tokB);
  EXPECT_TRUE(decB == tokA);
}

TEST(EpcdFusedCodecTest, BlockCooperativeEncodeParityAcrossWarpBoundariesAndDtypes) {
  using namespace mscclpp::ep::codec;

  // Simulates the exact multi-warp partition + warp scan + cross-warp nextFirstStart logic of
  // epcdFusedEncodeTokenBlock<Hidden, NThreads> and asserts bit-exact parity with encodeEpcdFusedHost.
  auto simulateBlockEncode = [](const std::vector<uint16_t>& tok,
                                uint32_t nThreads) -> std::pair<uint32_t, std::vector<uint8_t>> {
    const uint32_t kHidden = static_cast<uint32_t>(tok.size());
    const uint32_t kTokenRawBytes = kHidden * 2u;
    const uint32_t kNWarps = nThreads / 32u;
    const uint32_t kChunk = (kHidden + nThreads - 1u) / nThreads;

    std::vector<uint32_t> localRuns(nThreads, 0u);
    std::vector<uint32_t> firstRunStart(nThreads, 0u);
    std::vector<uint32_t> warpScan(nThreads, 0u);
    std::vector<uint32_t> sWarpTotals(kNWarps, 0u);
    std::vector<uint32_t> sWarpFirstStart(kNWarps, kHidden);

    for (uint32_t w = 0u; w < kNWarps; ++w) {
      uint32_t acc = 0u;
      for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t tid = w * 32u + lane;
        const uint32_t start = tid * kChunk;
        const uint32_t end = (start + kChunk < kHidden) ? (start + kChunk) : kHidden;
        uint32_t lr = 0u;
        uint32_t fs = 0u;
        if (start < end) {
          uint16_t prev = (start == 0u) ? static_cast<uint16_t>(~tok[0]) : tok[start - 1u];
          for (uint32_t i = start; i < end; ++i) {
            const uint16_t cur = tok[i];
            if (i == 0u || cur != prev) {
              if (lr == 0u) fs = i;
              ++lr;
            }
            prev = cur;
          }
        }
        localRuns[tid] = lr;
        firstRunStart[tid] = fs;
        acc += lr;
        warpScan[tid] = acc;
        if (lr > 0u && sWarpFirstStart[w] == kHidden) sWarpFirstStart[w] = fs;
      }
      sWarpTotals[w] = acc;
    }

    uint32_t totalRuns = 0u;
    for (uint32_t w = 0u; w < kNWarps; ++w) totalRuns += sWarpTotals[w];

    if (totalRuns == 1u && 4u < kTokenRawBytes) {
      std::vector<uint8_t> out(EpcdAlignBytes, 0u);
      const uint32_t rec = ((kHidden - 1u) << 16u) | static_cast<uint32_t>(tok[0]);
      epcdStoreU32Safe(out.data(), rec);
      return {4u, out};
    }
    if (totalRuns * 4u >= kTokenRawBytes) {
      const uint32_t allocBytes = epcdAlignUp(kTokenRawBytes, EpcdAlignBytes);
      std::vector<uint8_t> out(allocBytes, 0u);
      std::memcpy(out.data(), tok.data(), kTokenRawBytes);
      return {kTokenRawBytes | EpcdTokenFlagDense, out};
    }

    const uint32_t rleBytes = totalRuns * 4u;
    const uint32_t allocBytes = epcdAlignUp(rleBytes, EpcdAlignBytes);
    std::vector<uint8_t> out(allocBytes, 0u);
    for (uint32_t w = 0u; w < kNWarps; ++w) {
      uint32_t warpBase = 0u;
      uint32_t nextWarpFirstStart = kHidden;
      for (uint32_t ww = 0u; ww < kNWarps; ++ww) {
        if (ww < w) warpBase += sWarpTotals[ww];
        if (ww > w && nextWarpFirstStart == kHidden && sWarpFirstStart[ww] < kHidden) {
          nextWarpFirstStart = sWarpFirstStart[ww];
        }
      }
      for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t tid = w * 32u + lane;
        const uint32_t start = tid * kChunk;
        const uint32_t end = (start + kChunk < kHidden) ? (start + kChunk) : kHidden;
        const uint32_t lr = localRuns[tid];
        if (lr == 0u) continue;
        uint32_t lastRunEnd = nextWarpFirstStart;
        for (uint32_t nl = lane + 1u; nl < 32u; ++nl) {
          if (localRuns[w * 32u + nl] > 0u) {
            lastRunEnd = firstRunStart[w * 32u + nl];
            break;
          }
        }
        const uint32_t baseRun = warpBase + warpScan[tid] - lr;
        if (lr == 1u) {
          const uint32_t runLen = lastRunEnd - firstRunStart[tid];
          const uint32_t rec = ((runLen - 1u) << 16u) | static_cast<uint32_t>(tok[firstRunStart[tid]]);
          epcdStoreU32Safe(out.data() + baseRun * 4u, rec);
        } else {
          uint32_t runStart = firstRunStart[tid];
          uint16_t runVal = tok[runStart];
          uint32_t outIdx = baseRun;
          for (uint32_t i = runStart + 1u; i < end; ++i) {
            const uint16_t cur = tok[i];
            if (cur != runVal) {
              const uint32_t rec = ((i - runStart - 1u) << 16u) | static_cast<uint32_t>(runVal);
              epcdStoreU32Safe(out.data() + outIdx * 4u, rec);
              ++outIdx;
              runStart = i;
              runVal = cur;
            }
          }
          const uint32_t rec = ((lastRunEnd - runStart - 1u) << 16u) | static_cast<uint32_t>(runVal);
          epcdStoreU32Safe(out.data() + outIdx * 4u, rec);
        }
      }
    }
    return {rleBytes, out};
  };

  // Cover BF16 (7168), FP8 packed (3584 u16), odd/unaligned (127, 4352), and tiny (16) across 32/128/256 threads.
  const std::vector<uint32_t> hiddens = {16u, 127u, 256u, 3584u, 4352u, 7168u};
  const std::vector<uint32_t> threadCounts = {32u, 128u, 256u};
  const std::vector<int32_t> rankCounts(16, 1);
  const std::vector<int32_t> expIds(8, 3);
  const std::vector<float> wgts(8, 0.5f);
  const std::vector<int32_t> slots(8, 0);

  for (uint32_t H : hiddens) {
    std::vector<std::vector<uint16_t>> patterns;
    // 0: single constant run
    patterns.emplace_back(H, 0x3C00u);
    // 1: two runs with transition inside last warp (leaves middle warps completely empty)
    {
      std::vector<uint16_t> p(H, 0x1111u);
      p[H - 1u] = 0x2222u;
      patterns.push_back(std::move(p));
    }
    // 2: runs starting at exact chunk/warp boundaries and spanning across empty warps
    {
      std::vector<uint16_t> p(H, 0xAAAAu);
      if (H >= 64u) {
        for (uint32_t i = H / 4u; i < H / 2u; ++i) p[i] = 0xBBBBu;
        for (uint32_t i = (3u * H) / 4u; i < H; ++i) p[i] = 0xCCCCu;
      }
      patterns.push_back(std::move(p));
    }
    // 3: dense fallback (all distinct)
    {
      std::vector<uint16_t> p(H);
      for (uint32_t i = 0u; i < H; ++i) p[i] = static_cast<uint16_t>((i * 257u + 13u) & 0xFFFFu);
      patterns.push_back(std::move(p));
    }

    const uint32_t frameCap = epcdFusedMaxFrameBytes(1u, H, 8u, 16u);
    std::vector<uint8_t> refFrame(frameCap, 0u);
    for (const auto& pat : patterns) {
      EpcdFusedHostInput in{
          pat.data(), expIds.data(), wgts.data(), slots.data(), rankCounts.data(), 1u, 1u, H, 8u, 16u, 7u, 0u, 8u};
      uint32_t refBytes = 0u;
      EXPECT_EQ(encodeEpcdFusedHost(in, refFrame.data(), frameCap, &refBytes), EpcdStatus::Ok);
      const auto* hdr = reinterpret_cast<const EpcdFusedHeader*>(refFrame.data());
      const auto* dir = reinterpret_cast<const EpcdFusedDirEntry*>(refFrame.data() + hdr->dirOffset);
      const uint32_t refAlloc = epcdAlignUp(dir[0].desc & EpcdTokenBytesMask, EpcdAlignBytes);
      const std::vector<uint8_t> refPay(refFrame.data() + hdr->payloadOffset + dir[0].offset,
                                        refFrame.data() + hdr->payloadOffset + dir[0].offset + refAlloc);

      for (uint32_t nThreads : threadCounts) {
        auto [desc, pay] = simulateBlockEncode(pat, nThreads);
        EXPECT_EQ(desc, dir[0].desc);
        EXPECT_TRUE(pay == refPay);
      }
    }
  }
}

TEST(EpMrcSettingsTest, DispatchStreamAndCodecFallbackModes) {
  using namespace mscclpp::ep;
  // DS=0 fallback and DS=1 opt-in.
  EXPECT_EQ(parseMrcDispatchStream(nullptr), 0);
  EXPECT_EQ(parseMrcDispatchStream("0"), 0);
  EXPECT_EQ(parseMrcDispatchStream("1"), 1);
  // DISPATCH_CODEC=0 fallback and DISPATCH_CODEC=1 opt-in.
  EXPECT_EQ(parseMrcDispatchCodec(nullptr), 0);
  EXPECT_EQ(parseMrcDispatchCodec("0"), 0);
  EXPECT_EQ(parseMrcDispatchCodec("1"), 1);
  // Co-resident worker planning across 0-token, 128-token fast path, 256-token fallback, and block limits.
  EXPECT_EQ(fusedDispatchCoResidentWorkers(/*numTokens=*/0, /*maxTokensPerRank=*/128, /*numRanks=*/16, /*budget=*/128,
                                           /*residentBlocks=*/148, /*numSms=*/148, /*blockLimit=*/0),
            128);
  EXPECT_EQ(fusedDispatchCoResidentWorkers(/*numTokens=*/128, /*maxTokensPerRank=*/128, /*numRanks=*/16, /*budget=*/128,
                                           /*residentBlocks=*/148, /*numSms=*/148, /*blockLimit=*/0),
            128);
  EXPECT_EQ(fusedDispatchCoResidentWorkers(/*numTokens=*/256, /*maxTokensPerRank=*/256, /*numRanks=*/16, /*budget=*/128,
                                           /*residentBlocks=*/148, /*numSms=*/148, /*blockLimit=*/0),
            128);
  EXPECT_EQ(fusedDispatchCoResidentWorkers(/*numTokens=*/128, /*maxTokensPerRank=*/128, /*numRanks=*/16, /*budget=*/128,
                                           /*residentBlocks=*/148, /*numSms=*/148, /*blockLimit=*/32),
            32);
}

#include <cmath>

namespace {
float nextNormalF32(uint32_t& rng) {
  auto nextUniform = [&]() -> double {
    const uint32_t u = nextLcg(rng);
    return (static_cast<double>(u) + 1.0) / 4294967297.0;
  };
  const double u1 = nextUniform();
  const double u2 = nextUniform();
  return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2));
}

float roundToBf16F32(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  u = (u + 0x7FFFu + ((u >> 16u) & 1u)) & 0xFFFF0000u;
  float y = 0.0f;
  std::memcpy(&y, &u, sizeof(y));
  return y;
}

std::vector<uint32_t> makeNormalBf16Sums(uint32_t nTokens, uint32_t hidden, int m, uint32_t seed) {
  uint32_t rng = seed;
  std::vector<uint32_t> out(static_cast<size_t>(nTokens) * hidden, 0u);
  for (size_t idx = 0; idx < out.size(); ++idx) {
    float acc = 0.0f;
    for (int k = 0; k < m; ++k) acc += roundToBf16F32(nextNormalF32(rng));
    uint32_t bits = 0u;
    std::memcpy(&bits, &acc, sizeof(bits));
    out[idx] = bits;
  }
  return out;
}
}  // namespace

TEST(EpccFusedCodecTest, NormalBf16SumsEx16CompressionAndBitExactness) {
  using namespace mscclpp::ep::codec;
  constexpr uint32_t H = 7168;
  constexpr uint32_t N = 32;
  const uint32_t rawBytes = N * H * 4u;
  const uint32_t cap = epccFusedMaxFrameBytes(N, H);
  std::vector<uint8_t> frame(cap, 0u);
  std::vector<uint32_t> dec(static_cast<size_t>(N) * H, 0u);

  for (int m : {1, 2, 3, 4, 6, 8}) {
    auto tokens = makeNormalBf16Sums(N, H, m, 0x12345678u + static_cast<uint32_t>(m) * 997u);
    // Inject special IEEE-754 bit patterns into token 0 to verify EX16 escape path preserves exact bits.
    const uint32_t specials[9] = {0x00000000u, 0x80000000u, 0x00000001u, 0x807FFFFFu, 0x7F800000u,
                                  0xFF800000u, 0x7FC12345u, 0x7F800001u, 0xFF80ABCDu};
    if (m >= 2) {
      for (uint32_t s = 0; s < 9u; ++s) tokens[s * 17u] = specials[s];
    }

    uint32_t frameBytes = 0u;
    EXPECT_EQ(
        encodeEpccFusedHost({tokens.data(), N, H, static_cast<uint64_t>(m), 0, 8}, frame.data(), cap, &frameBytes),
        EpccStatus::Ok);
    EpccFusedHostOutput out{dec.data(), 0u, {}};
    EXPECT_EQ(decodeEpccFusedHost(frame.data(), frameBytes, static_cast<uint64_t>(m), 0, 8, H, N, &out),
              EpccStatus::Ok);
    EXPECT_EQ(out.nTokensOut, N);
    EXPECT_EQ(std::memcmp(dec.data(), tokens.data(), rawBytes), 0);

    const double ratio = static_cast<double>(frameBytes) / static_cast<double>(rawBytes);
    if (m == 1) {
      EXPECT_EQ(out.modeCounts[3], N);  // MODE_BF16_EXACT (0.50x)
      EXPECT_TRUE(ratio < 0.51);
    } else if (m <= 4) {
      EXPECT_EQ(out.modeCounts[5], N);  // MODE_EX16 (< 0.65x on Gaussian BF16 sums m=2..4!)
      EXPECT_TRUE(ratio < 0.65);
    }
  }
}

TEST(EpccFusedCodecTest, Ex16IncompressibleRandnDenseFallbackAndCorruptionRejection) {
  using namespace mscclpp::ep::codec;
  constexpr uint32_t H = 7168;
  constexpr uint32_t N = 4;
  const uint32_t cap = epccFusedMaxFrameBytes(N, H);
  std::vector<uint8_t> frame(cap, 0u);
  std::vector<uint32_t> dec(static_cast<size_t>(N) * H, 0u);

  // Full-entropy FP32 Gaussian randn (non-zero low 12 bits) -> must fall back cleanly to MODE_DENSE.
  uint32_t rng = 0xCAFE1234u;
  std::vector<uint32_t> randnTok(static_cast<size_t>(N) * H, 0u);
  for (auto& w : randnTok) {
    const float v = nextNormalF32(rng);
    std::memcpy(&w, &v, sizeof(w));
  }
  uint32_t frameBytes = 0u;
  EXPECT_EQ(encodeEpccFusedHost({randnTok.data(), N, H, 21, 0, 8}, frame.data(), cap, &frameBytes), EpccStatus::Ok);
  EpccFusedHostOutput out{dec.data(), 0u, {}};
  EXPECT_EQ(decodeEpccFusedHost(frame.data(), frameBytes, 21, 0, 8, H, N, &out), EpccStatus::Ok);
  EXPECT_EQ(out.modeCounts[4], N);  // MODE_DENSE
  EXPECT_EQ(out.modeCounts[5], 0u);
  EXPECT_EQ(std::memcmp(dec.data(), randnTok.data(), randnTok.size() * sizeof(uint32_t)), 0);

  // Verify CorruptEx16 rejection on malformed baseExp and nExceptions mismatch.
  auto ex16Tok = makeNormalBf16Sums(1, H, 3, 0xFACEB00Cu);
  uint32_t exBytes = 0u;
  EXPECT_EQ(encodeEpccFusedHost({ex16Tok.data(), 1, H, 22, 0, 8}, frame.data(), cap, &exBytes), EpccStatus::Ok);
  EpccFusedHeader hdr{};
  std::memcpy(&hdr, frame.data(), sizeof(hdr));
  const auto* dir = reinterpret_cast<const EpccFusedDirEntry*>(frame.data() + hdr.dirOffset);
  EXPECT_EQ(epccDirMode(dir[0].desc), EpccTokenMode::Ex16);

  auto badBaseExp = frame;
  badBaseExp[hdr.payloadOffset + dir[0].offsetOrVal + 4u] = 0u;  // baseExp < EpccEx16MinBaseExp
  EpccFusedHostOutput out1{dec.data(), 0u, {}};
  EXPECT_EQ(decodeEpccFusedHost(badBaseExp.data(), exBytes, 22, 0, 8, H, 1, &out1), EpccStatus::CorruptEx16);

  auto badExcCount = frame;
  uint32_t bogusExc = 0u;
  std::memcpy(badExcCount.data() + hdr.payloadOffset + dir[0].offsetOrVal, &bogusExc, sizeof(bogusExc));
  EXPECT_EQ(decodeEpccFusedHost(badExcCount.data(), exBytes, 22, 0, 8, H, 1, &out1), EpccStatus::CorruptEx16);
}

TEST(EpccFusedCodecTest, FourQpPerQpStreamingNormalAndAsymmetric) {
  using namespace mscclpp::ep;
  using namespace mscclpp::ep::codec;
  constexpr int Qps = 4;
  constexpr uint32_t H = 7168;
  constexpr uint32_t MaxN = 128;
  const uint32_t qpSlotCap = epccFusedQpSlotCapBytes(MaxN, H, Qps, 128u);
  const uint32_t totalBufBytes = epccFusedTotalBufferBytes(MaxN, H, Qps, 128u);
  EXPECT_EQ(totalBufBytes, static_cast<uint32_t>(Qps) * qpSlotCap);

  struct Peer {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::vector<std::atomic<uint64_t>> rxSignals;
    std::vector<uint64_t> expectedRx;
    std::vector<int> wqeCounts;
    std::vector<int> waitCounts;
    explicit Peer(size_t cap)
        : sendBuf(cap, 0), recvBuf(cap, 0), rxSignals(Qps), expectedRx(Qps, 0), wqeCounts(Qps, 0), waitCounts(Qps, 0) {
      for (int q = 0; q < Qps; ++q) rxSignals[q].store(0);
    }
  };
  struct Adapter {
    Peer* self;
    Peer* remote;
    int width() const { return Qps; }
    void put(int q, size_t dst, size_t src, size_t bytes) {
      if (bytes > 0) std::memcpy(remote->recvBuf.data() + dst, self->sendBuf.data() + src, bytes);
      ++self->wqeCounts[q];
    }
    void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
      if (bytes > 0) std::memcpy(remote->recvBuf.data() + dst, self->sendBuf.data() + src, bytes);
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
      ++self->wqeCounts[q];
    }
    void signal(int q) {
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
      ++self->wqeCounts[q];
    }
    void wait(int q) {
      const uint64_t target = ++self->expectedRx[q];
      while (self->rxSignals[q].load(std::memory_order_acquire) < target) std::this_thread::yield();
      ++self->waitCounts[q];
    }
    void flush(int) {}
  };

  Peer peerA(totalBufBytes), peerB(totalBufBytes);
  struct StreamCase {
    uint64_t epoch;
    uint32_t nA;
    uint32_t nB;
  };
  const std::vector<StreamCase> cases = {
      {101, 128, 128},  // Full 4-QP symmetric normal_() m=3 streaming
      {102, 0, 128},    // Asymmetric 0 vs 128 (sendQps=1, recvQps=4 vs sendQps=4, recvQps=1)
      {103, 2, 128},    // Tiny single-QP (<= 64 KiB raw) vs 4-QP
  };

  for (const auto& c : cases) {
    auto tokA = makeNormalBf16Sums(c.nA, H, 3, static_cast<uint32_t>(c.epoch * 31u + 1u));
    auto tokB = makeNormalBf16Sums(c.nB, H, 3, static_cast<uint32_t>(c.epoch * 31u + 2u));
    const int sendQpsA = effectiveMrcDirectQps(static_cast<size_t>(c.nA) * H * 4u, Qps);
    const int sendQpsB = effectiveMrcDirectQps(static_cast<size_t>(c.nB) * H * 4u, Qps);
    std::fill(peerA.wqeCounts.begin(), peerA.wqeCounts.end(), 0);
    std::fill(peerA.waitCounts.begin(), peerA.waitCounts.end(), 0);
    std::fill(peerB.wqeCounts.begin(), peerB.wqeCounts.end(), 0);
    std::fill(peerB.waitCounts.begin(), peerB.waitCounts.end(), 0);

    std::atomic<uint64_t> totalWireA{0}, totalWireB{0};
    auto runPeer = [&](Peer& self, Peer& remote, const std::vector<uint32_t>& sendTok, uint32_t nSend, uint32_t nRecv,
                       uint32_t srcRank, uint32_t dstRank, std::atomic<uint64_t>& wireAccum) {
      Adapter adapter{&self, &remote};
      const int sendQps = effectiveMrcDirectQps(static_cast<size_t>(nSend) * H * 4u, Qps);
      const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(nRecv) * H * 4u, Qps);
      std::vector<std::thread> lanes;
      for (int q = 0; q < Qps; ++q) {
        lanes.emplace_back([&, q]() {
          if (q < sendQps) {
            const MrcTokenSlice ts = computeMrcTokenSlice(static_cast<int>(nSend), q, sendQps);
            uint8_t* qpSendBase = self.sendBuf.data() + static_cast<size_t>(q) * qpSlotCap;
            const uint32_t* slicePtr = ts.count > 0 ? sendTok.data() + static_cast<size_t>(ts.offset) * H : nullptr;
            uint32_t frameBytes = 0u;
            EXPECT_EQ(encodeEpccFusedHost({slicePtr, static_cast<uint32_t>(ts.count), H, c.epoch, srcRank, dstRank},
                                          qpSendBase, qpSlotCap, &frameBytes),
                      EpccStatus::Ok);
            wireAccum.fetch_add(frameBytes, std::memory_order_relaxed);
            postMrcDirectSlice(adapter, q, 0, 0, 0, 0, 0, MrcSlice{static_cast<size_t>(q) * qpSlotCap, frameBytes},
                               MrcDirectMaxWqeBytes);
          }
          if (q < recvQps) {
            adapter.wait(q);
          }
        });
      }
      for (auto& t : lanes) t.join();
    };

    std::thread tA([&] { runPeer(peerA, peerB, tokA, c.nA, c.nB, 0, 8, totalWireA); });
    std::thread tB([&] { runPeer(peerB, peerA, tokB, c.nB, c.nA, 8, 0, totalWireB); });
    tA.join();
    tB.join();

    // Verify exact QP counts (zero wasted WQEs/waits on inactive QPs).
    for (int q = 0; q < Qps; ++q) {
      EXPECT_EQ(peerA.wqeCounts[q], q < sendQpsA ? 1 : 0);
      EXPECT_EQ(peerA.waitCounts[q], q < sendQpsB ? 1 : 0);
      EXPECT_EQ(peerB.wqeCounts[q], q < sendQpsB ? 1 : 0);
      EXPECT_EQ(peerB.waitCounts[q], q < sendQpsA ? 1 : 0);
    }
    if (c.nA == 128u) EXPECT_TRUE(static_cast<double>(totalWireA.load()) / (128.0 * H * 4.0) < 0.65);
    if (c.nB == 128u) EXPECT_TRUE(static_cast<double>(totalWireB.load()) / (128.0 * H * 4.0) < 0.65);

    // Decode each received QP sub-frame independently and verify exact bit-for-bit FP32 equality.
    auto verifyRecv = [&](const Peer& self, const std::vector<uint32_t>& expectedTok, uint32_t nRecv, uint32_t srcRank,
                          uint32_t dstRank) {
      const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(nRecv) * H * 4u, Qps);
      std::vector<uint32_t> reconstructed(static_cast<size_t>(nRecv) * H, 0u);
      for (int q = 0; q < recvQps; ++q) {
        const MrcTokenSlice ts = computeMrcTokenSlice(static_cast<int>(nRecv), q, recvQps);
        const uint8_t* qpRecvBase = self.recvBuf.data() + static_cast<size_t>(q) * qpSlotCap;
        EpccFusedHeader hdr{};
        std::memcpy(&hdr, qpRecvBase, sizeof(hdr));
        EXPECT_EQ(validateEpccFusedHeader(hdr, c.epoch, srcRank, dstRank, H, MaxN, qpSlotCap), EpccStatus::Ok);
        EXPECT_EQ(hdr.nTokens, static_cast<uint32_t>(ts.count));
        EpccFusedHostOutput out{
            ts.count > 0 ? reconstructed.data() + static_cast<size_t>(ts.offset) * H : nullptr, 0u, {}};
        EXPECT_EQ(decodeEpccFusedHost(qpRecvBase, hdr.frameBytes, c.epoch, srcRank, dstRank, H, MaxN, &out),
                  EpccStatus::Ok);
      }
      if (nRecv > 0u) {
        EXPECT_EQ(std::memcmp(reconstructed.data(), expectedTok.data(), expectedTok.size() * sizeof(uint32_t)), 0);
      }
    };
    verifyRecv(peerA, tokB, c.nB, 8, 0);
    verifyRecv(peerB, tokA, c.nA, 0, 8);
  }
}

TEST(EpMrcThreeKernelDispatchTest, BlockWidenedPackExchangeForwardNoQpSignals) {
  using namespace mscclpp::ep;
  using namespace mscclpp::ep::codec;

  // Verify 3-kernel MRC pack/forward block planning with 1 SMEM workspace/CTA (256 threads/CTA).
  EXPECT_EQ(fusedDispatchPackWarps(/*numTokens=*/128, /*maxWarps=*/1, /*budget=*/128, /*resident=*/148, /*numSms=*/148,
                                   /*blockLimit=*/0),
            1);
  EXPECT_EQ(fusedDispatchPackBlocks(/*numTokens=*/128, /*warps=*/1, /*budget=*/128, /*resident=*/148, /*numSms=*/148,
                                    /*blockLimit=*/0),
            128);
  EXPECT_EQ(fusedDispatchPackBlocks(/*numTokens=*/0, /*warps=*/1, /*budget=*/128, /*resident=*/148, /*numSms=*/148,
                                    /*blockLimit=*/0),
            1);
  EXPECT_EQ(fusedDispatchPackBlocks(/*numTokens=*/256, /*warps=*/1, /*budget=*/128, /*resident=*/148, /*numSms=*/148,
                                    /*blockLimit=*/32),
            32);
  EXPECT_EQ(fusedDispatchForwardBlocks(/*maxTokens=*/128, /*warps=*/1, /*numRanks=*/16, /*budget=*/128,
                                       /*resident=*/148, /*numSms=*/148, /*blockLimit=*/0),
            128);

  // Verify D#0 -> D#1 (direct EPC-D codec, zero qpSignals writes) -> D#2 across 0-token, tiny, and asymmetric dense.
  constexpr uint32_t H = 4096;
  constexpr uint32_t K = 8;
  constexpr uint32_t R = 16;
  constexpr uint32_t MaxN = 16;  // 16 * 4096 * 2 = 128 KiB dense > 64 KiB MrcDirectTinyFrameBytes
  constexpr int Qps = 4;
  const uint32_t cap = epcdFusedMaxFrameBytes(MaxN, H, K, R);

  struct Peer {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::array<std::atomic<uint64_t>, Qps> rxSignals{};
    std::array<uint64_t, Qps> expectedRx{};
    std::array<uint64_t, Qps> qpSignals{};
    std::array<int, Qps> wqeCounts{};
    std::array<int, Qps> waitCounts{};
    explicit Peer(size_t bytes) : sendBuf(bytes, 0), recvBuf(bytes, 0) {
      for (auto& s : rxSignals) s.store(0, std::memory_order_relaxed);
    }
  };
  struct Adapter {
    Peer* self;
    Peer* remote;
    int width() const { return Qps; }
    void put(int q, size_t dst, size_t src, size_t bytes) {
      if (bytes > 0) std::memcpy(remote->recvBuf.data() + dst, self->sendBuf.data() + src, bytes);
      ++self->wqeCounts[q];
    }
    void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
      put(q, dst, src, bytes);
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }
    void signal(int q) {
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
      ++self->wqeCounts[q];
    }
    void wait(int q) {
      const uint64_t target = ++self->expectedRx[q];
      while (self->rxSignals[q].load(std::memory_order_acquire) < target) std::this_thread::yield();
      ++self->waitCounts[q];
    }
    void flush(int) {}
  };

  Peer peerA(cap), peerB(cap);
  struct Case {
    uint64_t epoch;
    uint32_t nA;
    uint32_t nB;
    bool denseA;
    bool denseB;
  };
  const std::vector<Case> cases = {
      {201, 0, 0, false, false},    // Empty 0-token both sides (1 QP)
      {202, 16, 16, false, false},  // Constant compressed <= 64 KiB both sides (1 QP)
      {203, 16, 16, false, true},   // Asymmetric: tiny 1-QP vs dense > 64 KiB 4-QP
      {204, 16, 0, true, false},    // Asymmetric: dense > 64 KiB 4-QP vs empty 0-token 1-QP
  };

  for (const auto& c : cases) {
    auto buildInput = [&](uint32_t n, bool dense, uint32_t srcRank, uint32_t dstRank, std::vector<uint16_t>& tok,
                          std::vector<int32_t>& exp, std::vector<float>& wgt, std::vector<int32_t>& slot,
                          std::vector<int32_t>& counts, std::vector<uint8_t>& sendBuf) -> uint32_t {
      tok.resize(n * H);
      exp.resize(n * K);
      wgt.resize(n * K);
      slot.resize(n * K);
      counts.assign(R, 0);
      counts[dstRank] = static_cast<int32_t>(n);
      for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t k = 0; k < K; ++k) {
          exp[t * K + k] = static_cast<int32_t>(dstRank * 4u + k);
          wgt[t * K + k] = 0.125f * static_cast<float>(k + 1u);
          slot[t * K + k] = static_cast<int32_t>(t);
        }
        for (uint32_t h = 0; h < H; ++h) {
          tok[t * H + h] = dense ? static_cast<uint16_t>((t * 173u + h * 971u + c.epoch) & 0xFFFFu)
                                 : static_cast<uint16_t>(0x3C00u + (t % 2u));
        }
      }
      uint32_t frameBytes = 0;
      EpcdFusedHostInput in{tok.empty() ? nullptr : tok.data(),
                            exp.empty() ? nullptr : exp.data(),
                            wgt.empty() ? nullptr : wgt.data(),
                            slot.empty() ? nullptr : slot.data(),
                            counts.data(),
                            n,
                            MaxN,
                            H,
                            K,
                            R,
                            c.epoch,
                            srcRank,
                            dstRank};
      EXPECT_EQ(encodeEpcdFusedHost(in, sendBuf.data(), cap, &frameBytes), EpcdStatus::Ok);
      return frameBytes;
    };

    std::vector<uint16_t> tokA, tokB;
    std::vector<int32_t> expA, expB, slotA, slotB, cntA, cntB;
    std::vector<float> wgtA, wgtB;
    const uint32_t bytesA = buildInput(c.nA, c.denseA, 0, 8, tokA, expA, wgtA, slotA, cntA, peerA.sendBuf);
    const uint32_t bytesB = buildInput(c.nB, c.denseB, 8, 0, tokB, expB, wgtB, slotB, cntB, peerB.sendBuf);

    std::fill(peerA.wqeCounts.begin(), peerA.wqeCounts.end(), 0);
    std::fill(peerA.waitCounts.begin(), peerA.waitCounts.end(), 0);
    std::fill(peerB.wqeCounts.begin(), peerB.wqeCounts.end(), 0);
    std::fill(peerB.waitCounts.begin(), peerB.waitCounts.end(), 0);

    // D#1: direct self-describing EPC-D exchange (never writes qpSignals).
    auto runExchange = [&](Peer& self, Peer& remote, uint32_t sendBytes) {
      Adapter adapter{&self, &remote};
      std::atomic<int> bcastRecvQps{0};
      std::vector<std::thread> lanes;
      for (int q = 0; q < Qps; ++q) {
        lanes.emplace_back([&, q]() {
          exchangeMrcDirectSelfDescribingLane(
              adapter, q, 0, 0, sendBytes,
              [&]() -> size_t {
                EpcdFusedHeader hdr{};
                std::memcpy(&hdr, self.recvBuf.data(), sizeof(hdr));
                return static_cast<size_t>(hdr.frameBytes);
              },
              [&](int lane, int recvQps) -> int {
                if (lane == 0) bcastRecvQps.store(recvQps, std::memory_order_release);
                while (bcastRecvQps.load(std::memory_order_acquire) == 0) std::this_thread::yield();
                return bcastRecvQps.load(std::memory_order_acquire);
              },
              MrcDirectMaxWqeBytes, /*deferFlush=*/true);
        });
      }
      for (auto& t : lanes) t.join();
    };
    std::thread tA([&] { runExchange(peerA, peerB, bytesA); });
    std::thread tB([&] { runExchange(peerB, peerA, bytesB); });
    tA.join();
    tB.join();

    const int qpsA = adaptiveMrcDirectQps(bytesA, Qps);
    const int qpsB = adaptiveMrcDirectQps(bytesB, Qps);
    for (int q = 0; q < Qps; ++q) {
      EXPECT_EQ(peerA.wqeCounts[q], q < qpsA ? 1 : 0);
      EXPECT_EQ(peerA.waitCounts[q], q < qpsB ? 1 : 0);
      EXPECT_EQ(peerB.wqeCounts[q], q < qpsB ? 1 : 0);
      EXPECT_EQ(peerB.waitCounts[q], q < qpsA ? 1 : 0);
      EXPECT_EQ(peerA.qpSignals[q], uint64_t{0});
      EXPECT_EQ(peerB.qpSignals[q], uint64_t{0});
    }

    // D#2: decode directly from recvBuf without reading qpSignals.
    auto verifyDecode = [&](const Peer& self, uint32_t expN, uint32_t srcRank, uint32_t dstRank,
                            const std::vector<uint16_t>& expTok, const std::vector<int32_t>& expIds,
                            const std::vector<float>& expWgt, const std::vector<int32_t>& expSlot,
                            const std::vector<int32_t>& expCnt) {
      EpcdFusedHeader hdr{};
      std::memcpy(&hdr, self.recvBuf.data(), sizeof(hdr));
      EXPECT_EQ(validateEpcdFusedHeader(hdr, c.epoch, srcRank, dstRank, H, K, R, MaxN, cap), EpcdStatus::Ok);
      std::vector<uint16_t> decTok(expN * H, 0xBEEFu);
      std::vector<int32_t> decExp(expN * K, -1), decSlot(expN * K, -1), decCnt(R, -1);
      std::vector<float> decWgt(expN * K, -1.0f);
      EpcdFusedHostOutput out{decTok.empty() ? nullptr : decTok.data(),
                              decExp.empty() ? nullptr : decExp.data(),
                              decWgt.empty() ? nullptr : decWgt.data(),
                              decSlot.empty() ? nullptr : decSlot.data(),
                              decCnt.data(),
                              0,
                              EpcdMode::Empty};
      EXPECT_EQ(
          decodeEpcdFusedHost(self.recvBuf.data(), hdr.frameBytes, c.epoch, srcRank, dstRank, H, K, R, MaxN, &out),
          EpcdStatus::Ok);
      EXPECT_EQ(out.nRemoteTokensOut, expN);
      EXPECT_TRUE(decTok == expTok);
      EXPECT_TRUE(decExp == expIds);
      EXPECT_TRUE(decWgt == expWgt);
      EXPECT_TRUE(decSlot == expSlot);
      EXPECT_TRUE(decCnt == expCnt);
    };
    verifyDecode(peerA, c.nB, 8, 0, tokB, expB, wgtB, slotB, cntB);
    verifyDecode(peerB, c.nA, 0, 8, tokA, expA, wgtA, slotA, cntA);
  }
}

TEST(EpMrcExchangeTest, SubWaveSliceAndTokenTargetBijection) {
  using namespace mscclpp::ep;
  const int qpCounts[] = {1, 2, 4, 8};
  const int subWaveCounts[] = {1, 2, 4};
  for (int numQps : qpCounts) {
    for (int numSubWaves : subWaveCounts) {
      for (int activeTokens = 0; activeTokens <= 257; ++activeTokens) {
        // Verify per-QP sub-wave slices partition each QP's token range contiguously.
        int totalFromSlices = 0;
        for (int q = 0; q < numQps; ++q) {
          const MrcTokenSlice qpSlice = computeMrcTokenSlice(activeTokens, q, numQps);
          int cursor = qpSlice.offset;
          for (int w = 0; w < numSubWaves; ++w) {
            const auto sl = computeMrcSubWaveSlice(qpSlice, w, numSubWaves);
            EXPECT_EQ(sl.offset, cursor);
            EXPECT_GE(sl.count, 0);
            cursor += sl.count;
            totalFromSlices += sl.count;
          }
          EXPECT_EQ(cursor, qpSlice.offset + qpSlice.count);
        }
        EXPECT_EQ(totalFromSlices, activeTokens);

        // Verify mrcCombineStreamTokenTarget is an exact bijection over [0, activeTokens)
        // and every target's qp matches mrcTokenQp(tokenIdx).
        std::vector<int> seen(static_cast<size_t>(activeTokens), 0);
        int prevSubWave = 0;
        for (int linearIdx = 0; linearIdx < activeTokens; ++linearIdx) {
          const auto t = mrcCombineStreamTokenTarget(linearIdx, activeTokens, numQps, numSubWaves);
          EXPECT_GE(t.tokenIdx, 0);
          EXPECT_LT(t.tokenIdx, activeTokens);
          EXPECT_EQ(t.qp, mrcTokenQp(t.tokenIdx, activeTokens, numQps));
          EXPECT_GE(t.subWave, prevSubWave);
          prevSubWave = t.subWave;
          seen[static_cast<size_t>(t.tokenIdx)]++;
        }
        for (int tok = 0; tok < activeTokens; ++tok) {
          EXPECT_EQ(seen[static_cast<size_t>(tok)], 1);
        }
      }
    }
  }

  // Explicitly verify 128 tokens / 4 QPs / 2 sub-waves: linearIdx 0..63 are all sub-wave 0
  // (16 tokens per QP across all 4 QPs), and 64..127 are all sub-wave 1.
  int sub0PerQp[4] = {0, 0, 0, 0};
  int sub1PerQp[4] = {0, 0, 0, 0};
  for (int i = 0; i < 128; ++i) {
    const auto t = mrcCombineStreamTokenTarget(i, 128, 4, 2);
    if (i < 64) {
      EXPECT_EQ(t.subWave, 0);
      sub0PerQp[t.qp]++;
    } else {
      EXPECT_EQ(t.subWave, 1);
      sub1PerQp[t.qp]++;
    }
  }
  for (int q = 0; q < 4; ++q) {
    EXPECT_EQ(sub0PerQp[q], 16);
    EXPECT_EQ(sub1PerQp[q], 16);
  }
}

TEST(EpMrcExchangeTest, SubWavePipelinedStreamExchangeAsymmetricAndMultiEpoch) {
  using namespace mscclpp::ep;
  constexpr int Qps = 4;
  constexpr size_t TokenBytes = 7168 * sizeof(float);  // 28,672 B (exact Combine FP32 token size)
  constexpr size_t MaxTokens = 128;
  constexpr size_t CapBytes = MaxTokens * TokenBytes;

  struct SubWavePeer {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::array<std::atomic<int>, Qps> signaled{};
    std::array<std::atomic<int>, Qps> sub0Ready{};
    std::array<std::atomic<int>, Qps> sub1Ready{};
    std::array<std::atomic<int>, Qps> putCount{};
    std::array<std::atomic<int>, Qps> putSignalCount{};
    std::array<std::atomic<int>, Qps> waitCount{};
    std::array<std::atomic<int>, Qps> sub0PostedBeforeSub1{};
    std::array<std::atomic<uint64_t>, Qps> qpSignals{};
    SubWavePeer* remote = nullptr;

    explicit SubWavePeer(size_t cap) : sendBuf(cap, 0), recvBuf(cap, 0) { resetEpoch(); }

    void resetEpoch() {
      for (int q = 0; q < Qps; ++q) {
        signaled[q].store(0, std::memory_order_relaxed);
        sub0Ready[q].store(0, std::memory_order_relaxed);
        sub1Ready[q].store(0, std::memory_order_relaxed);
        putCount[q].store(0, std::memory_order_relaxed);
        putSignalCount[q].store(0, std::memory_order_relaxed);
        waitCount[q].store(0, std::memory_order_relaxed);
        sub0PostedBeforeSub1[q].store(0, std::memory_order_relaxed);
        qpSignals[q].store(0, std::memory_order_relaxed);
      }
      std::fill(recvBuf.begin(), recvBuf.end(), 0);
    }

    void put(int q, size_t dstOff, size_t srcOff, size_t bytes) {
      std::memcpy(remote->recvBuf.data() + dstOff, sendBuf.data() + srcOff, bytes);
      putCount[q].fetch_add(1, std::memory_order_relaxed);
      if (sub1Ready[q].load(std::memory_order_acquire) == 0) {
        sub0PostedBeforeSub1[q].fetch_add(1, std::memory_order_relaxed);
      }
    }

    void putWithSignal(int q, size_t dstOff, size_t srcOff, size_t bytes) {
      if (bytes > 0) std::memcpy(remote->recvBuf.data() + dstOff, sendBuf.data() + srcOff, bytes);
      putSignalCount[q].fetch_add(1, std::memory_order_relaxed);
      remote->signaled[q].fetch_add(1, std::memory_order_release);
    }

    void signal(int q) {
      putSignalCount[q].fetch_add(1, std::memory_order_relaxed);
      remote->signaled[q].fetch_add(1, std::memory_order_release);
    }

    void wait(int q) {
      while (signaled[q].load(std::memory_order_acquire) == 0) std::this_thread::yield();
      signaled[q].fetch_sub(1, std::memory_order_acq_rel);
      waitCount[q].fetch_add(1, std::memory_order_relaxed);
    }

    void flush(int) {}
  };

  SubWavePeer peerA(CapBytes), peerB(CapBytes);
  peerA.remote = &peerB;
  peerB.remote = &peerA;

  struct EpochSpec {
    int tokensA;
    int tokensB;
    bool outOfOrderSubWave1First;
  };
  const EpochSpec epochs[] = {
      {128, 128, false},  // Symmetric 4-QP 2-sub-wave early RDMA launch
      {1, 128, false},    // Asymmetric 1-QP (28.7 KiB <= 64 KiB) vs 4-QP (3.67 MB)
      {0, 3, false},      // Asymmetric 0 tokens vs 3 tokens (sub0=2, sub1=1 on 4 QPs / 1 QP)
      {64, 64, true},     // Out-of-order: sub-wave 1 completes BEFORE sub-wave 0!
  };

  for (int e = 0; e < 4; ++e) {
    peerA.resetEpoch();
    peerB.resetEpoch();
    const int tokA = epochs[e].tokensA;
    const int tokB = epochs[e].tokensB;
    const uint64_t epochFlag = static_cast<uint64_t>(e + 1);

    auto runPeer = [&](SubWavePeer& self, int sendTokens, int recvTokens, uint8_t seed) {
      const int sendQps = effectiveMrcDirectQps(static_cast<size_t>(sendTokens) * TokenBytes, Qps);
      const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(recvTokens) * TokenBytes, Qps);
      // Launch 4 QP lanes concurrently + 1 producer thread filling sub-wave buffers.
      std::vector<std::thread> lanes;
      for (int q = 0; q < Qps; ++q) {
        lanes.emplace_back([&, q] {
          const MrcTokenSlice slice = q < sendQps ? computeMrcTokenSlice(sendTokens, q, sendQps) : MrcTokenSlice{0, 0};
          const MrcTokenSlice sub0 = computeMrcSubWaveSlice(slice, 0, MrcCombineStreamSubWaves);
          const MrcTokenSlice sub1 = computeMrcSubWaveSlice(slice, 1, MrcCombineStreamSubWaves);
          exchangeMrcDirectSubWaveStreamLaneAsym(
              self, q, sendQps, recvQps, 0, 0, slice, TokenBytes,
              [&]() {
                while (self.sub0Ready[q].load(std::memory_order_acquire) < sub0.count) std::this_thread::yield();
              },
              [&]() {
                while (self.sub1Ready[q].load(std::memory_order_acquire) < sub1.count) std::this_thread::yield();
              },
              [&](int lane) { self.qpSignals[lane].store(epochFlag, std::memory_order_release); }, MrcDirectMaxWqeBytes,
              /*deferFlush=*/true);
        });
      }

      auto produceSubWave = [&](int w) {
        for (int linearIdx = 0; linearIdx < sendTokens; ++linearIdx) {
          const auto t = mrcCombineStreamTokenTarget(linearIdx, sendTokens, sendQps, MrcCombineStreamSubWaves);
          if (t.subWave != w) continue;
          uint8_t* dst = self.sendBuf.data() + static_cast<size_t>(t.tokenIdx) * TokenBytes;
          const uint8_t val = static_cast<uint8_t>((seed + e * 31 + t.tokenIdx * 7) & 0xff);
          std::memset(dst, val, TokenBytes);
          auto& counter = w == 0 ? self.sub0Ready[t.qp] : self.sub1Ready[t.qp];
          counter.fetch_add(1, std::memory_order_release);
        }
      };

      if (epochs[e].outOfOrderSubWave1First) {
        // Produce sub-wave 1 FIRST; sub-wave 0 lanes must NOT post until sub-wave 0 data is written!
        produceSubWave(1);
        std::this_thread::yield();
        produceSubWave(0);
      } else {
        produceSubWave(0);
        // Yield briefly so sub-wave 0 puts can fire before sub-wave 1 finishes.
        std::this_thread::yield();
        produceSubWave(1);
      }

      for (auto& th : lanes) th.join();
    };

    std::thread thA(runPeer, std::ref(peerA), tokA, tokB, 0x11);
    std::thread thB(runPeer, std::ref(peerB), tokB, tokA, 0x73);
    thA.join();
    thB.join();

    // Verify exact byte-for-byte payload delivery on both peers.
    const size_t bytesA = static_cast<size_t>(tokA) * TokenBytes;
    const size_t bytesB = static_cast<size_t>(tokB) * TokenBytes;
    if (bytesA > 0) EXPECT_EQ(std::memcmp(peerB.recvBuf.data(), peerA.sendBuf.data(), bytesA), 0);
    if (bytesB > 0) EXPECT_EQ(std::memcmp(peerA.recvBuf.data(), peerB.sendBuf.data(), bytesB), 0);

    // Verify qpSignals published on all recvQps and WQE counts match expected sub-waves.
    const int recvQpsA = effectiveMrcDirectQps(bytesB, Qps);
    const int recvQpsB = effectiveMrcDirectQps(bytesA, Qps);
    for (int q = 0; q < recvQpsA; ++q) EXPECT_EQ(peerA.qpSignals[q].load(), epochFlag);
    for (int q = 0; q < recvQpsB; ++q) EXPECT_EQ(peerB.qpSignals[q].load(), epochFlag);

    if (e == 0) {
      // 128 tokens / 4 QPs / 2 sub-waves -> every QP issues 1 put (sub-wave 0) + 1 putSignal (sub-wave 1).
      for (int q = 0; q < Qps; ++q) {
        EXPECT_EQ(peerA.putCount[q].load(), 1);
        EXPECT_EQ(peerA.putSignalCount[q].load(), 1);
        EXPECT_EQ(peerA.waitCount[q].load(), 1);
      }
    } else if (e == 1) {
      // Peer A sent 1 token (<= 64 KiB -> 1 QP, 1 non-empty sub-wave -> 0 put + 1 putSignal on QP 0).
      EXPECT_EQ(peerA.putCount[0].load(), 0);
      EXPECT_EQ(peerA.putSignalCount[0].load(), 1);
      EXPECT_EQ(peerA.putSignalCount[1].load() + peerA.putSignalCount[2].load() + peerA.putSignalCount[3].load(), 0);
    } else if (e == 2) {
      // Peer A sent 0 tokens -> 1 zero-byte putSignal on QP 0 only.
      EXPECT_EQ(peerA.putCount[0].load(), 0);
      EXPECT_EQ(peerA.putSignalCount[0].load(), 1);
    }
  }
}

#include <array>

TEST(EpccFusedCodecTest, TwoSubWaveFourQpStreamingEx16) {
  using namespace mscclpp::ep;
  using namespace mscclpp::ep::codec;
  constexpr int Qps = 4;
  constexpr int SubWaves = MrcCombineStreamSubWaves;
  constexpr uint32_t H = 7168;
  constexpr uint32_t MaxN = 128;

  const uint32_t subSlotCap = epccFusedSubFrameSlotCapBytes(MaxN, H, Qps, SubWaves, 128u);
  const uint32_t totalBufBytes = epccFusedTotalSubFrameBufferBytes(MaxN, H, Qps, SubWaves, 128u);
  EXPECT_EQ(totalBufBytes, static_cast<uint32_t>(Qps * SubWaves) * subSlotCap);
  EXPECT_EQ(epccFusedMaxTokensPerSubFrame(MaxN, H, Qps, SubWaves), 16u);
  EXPECT_EQ(subSlotCap % 128u, 0u);

  struct Peer {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::array<std::atomic<int>, Qps> rxSignals{};
    std::array<int, Qps> expectedRx{};
    std::array<int, Qps> putCounts{};
    std::array<int, Qps> putSignalCounts{};
    std::array<int, Qps> waitCounts{};
    explicit Peer(size_t cap) : sendBuf(cap, 0), recvBuf(cap, 0) {
      for (int q = 0; q < Qps; ++q) rxSignals[q].store(0, std::memory_order_relaxed);
    }
    void resetCounts() {
      putCounts.fill(0);
      putSignalCounts.fill(0);
      waitCounts.fill(0);
    }
  };
  struct Adapter {
    Peer* self;
    Peer* remote;
    int width() const { return Qps; }
    void put(int q, size_t dst, size_t src, size_t bytes) {
      if (bytes > 0) std::memcpy(remote->recvBuf.data() + dst, self->sendBuf.data() + src, bytes);
      ++self->putCounts[q];
    }
    void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
      if (bytes > 0) std::memcpy(remote->recvBuf.data() + dst, self->sendBuf.data() + src, bytes);
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
      ++self->putSignalCounts[q];
    }
    void signal(int q) {
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
      ++self->putSignalCounts[q];
    }
    void wait(int q) {
      const int target = ++self->expectedRx[q];
      while (self->rxSignals[q].load(std::memory_order_acquire) < target) std::this_thread::yield();
      ++self->waitCounts[q];
    }
    void flush(int) {}
  };

  Peer peerA(totalBufBytes), peerB(totalBufBytes);
  struct Case {
    uint64_t epoch;
    uint32_t nA;
    uint32_t nB;
    int m;
    bool injectRandnAndSpecials;
  };
  const std::vector<Case> cases = {
      {201, 128, 128, 3, true},   // Full 4-QP x 2-sub-wave normal_() m=3 + specials + randn token
      {202, 128, 128, 2, false},  // Full 4-QP x 2-sub-wave normal_() m=2
      {203, 1, 128, 3, false},    // Single-token (sendQps=1, sub0=1, sub1=0) vs 4-QP
      {204, 0, 128, 3, false},    // Zero-token (sendQps=1, empty header) vs 4-QP
      {205, 2, 128, 4, false},    // Tiny 2-token (sendQps=1, sub0=1, sub1=1) vs 4-QP
      {206, 5, 128, 3, false},    // Ragged 4-QP (QP0: sub0=1,sub1=1; QP1..3: sub0=1,sub1=0)
  };

  for (const auto& c : cases) {
    auto tokA = makeNormalBf16Sums(c.nA, H, c.m, static_cast<uint32_t>(c.epoch * 41u + 1u));
    auto tokB = makeNormalBf16Sums(c.nB, H, c.m, static_cast<uint32_t>(c.epoch * 41u + 2u));
    if (c.injectRandnAndSpecials && c.nA >= 2 && c.nB >= 2) {
      // Token 0: IEEE-754 specials; Token 17 (in sub-wave 1 of QP 0): full-entropy randn dense fallback.
      const uint32_t specials[9] = {0x00000000u, 0x80000000u, 0x00000001u, 0x807FFFFFu, 0x7F800000u,
                                    0xFF800000u, 0x7FC12345u, 0x7F800001u, 0xFF80ABCDu};
      for (uint32_t s = 0; s < 9u; ++s) tokA[s * 13u] = specials[s];
      uint32_t rng = 0xDEADBEEFu;
      for (uint32_t h = 0; h < H; ++h) {
        const float v = nextNormalF32(rng);
        std::memcpy(&tokA[17u * H + h], &v, sizeof(uint32_t));
      }
    }
    peerA.resetCounts();
    peerB.resetCounts();

    std::atomic<uint64_t> wireA{0}, wireB{0};
    auto runPeer = [&](Peer& self, Peer& remote, const std::vector<uint32_t>& sendTok, uint32_t nSend, uint32_t nRecv,
                       uint32_t srcRank, uint32_t dstRank, std::atomic<uint64_t>& wireAccum) {
      Adapter adapter{&self, &remote};
      const int sendQps = effectiveMrcDirectQps(static_cast<size_t>(nSend) * H * 4u, Qps);
      const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(nRecv) * H * 4u, Qps);
      std::vector<std::thread> lanes;
      for (int q = 0; q < Qps; ++q) {
        lanes.emplace_back([&, q]() {
          if (q < sendQps) {
            const MrcTokenSlice qpSlice = computeMrcTokenSlice(static_cast<int>(nSend), q, sendQps);
            const MrcTokenSlice sub0 = computeMrcSubWaveSlice(qpSlice, 0, SubWaves);
            const MrcTokenSlice sub1 = computeMrcSubWaveSlice(qpSlice, 1, SubWaves);
            const int slot0 = q * SubWaves;
            const int slot1 = slot0 + 1;
            if (sub0.count > 0 && sub1.count > 0) {
              uint32_t fb0 = 0u, fb1 = 0u;
              EXPECT_EQ(
                  encodeEpccFusedHost({sendTok.data() + static_cast<size_t>(sub0.offset) * H,
                                       static_cast<uint32_t>(sub0.count), H, c.epoch, srcRank, dstRank},
                                      self.sendBuf.data() + static_cast<size_t>(slot0) * subSlotCap, subSlotCap, &fb0),
                  EpccStatus::Ok);
              wireAccum.fetch_add(fb0, std::memory_order_relaxed);
              adapter.put(q, static_cast<size_t>(slot0) * subSlotCap, static_cast<size_t>(slot0) * subSlotCap, fb0);

              EXPECT_EQ(
                  encodeEpccFusedHost({sendTok.data() + static_cast<size_t>(sub1.offset) * H,
                                       static_cast<uint32_t>(sub1.count), H, c.epoch, srcRank, dstRank},
                                      self.sendBuf.data() + static_cast<size_t>(slot1) * subSlotCap, subSlotCap, &fb1),
                  EpccStatus::Ok);
              wireAccum.fetch_add(fb1, std::memory_order_relaxed);
              postMrcDirectSlice(adapter, q, 0, 0, 0, 0, 0, MrcSlice{static_cast<size_t>(slot1) * subSlotCap, fb1},
                                 MrcDirectMaxWqeBytes);
            } else {
              uint32_t fb0 = 0u;
              const uint32_t* ptr0 = sub0.count > 0 ? sendTok.data() + static_cast<size_t>(sub0.offset) * H : nullptr;
              EXPECT_EQ(
                  encodeEpccFusedHost({ptr0, static_cast<uint32_t>(sub0.count), H, c.epoch, srcRank, dstRank},
                                      self.sendBuf.data() + static_cast<size_t>(slot0) * subSlotCap, subSlotCap, &fb0),
                  EpccStatus::Ok);
              wireAccum.fetch_add(fb0, std::memory_order_relaxed);
              postMrcDirectSlice(adapter, q, 0, 0, 0, 0, 0, MrcSlice{static_cast<size_t>(slot0) * subSlotCap, fb0},
                                 MrcDirectMaxWqeBytes);
            }
          }
          if (q < recvQps) adapter.wait(q);
        });
      }
      for (auto& t : lanes) t.join();
    };

    std::thread tA([&] { runPeer(peerA, peerB, tokA, c.nA, c.nB, 0, 8, wireA); });
    std::thread tB([&] { runPeer(peerB, peerA, tokB, c.nB, c.nA, 8, 0, wireB); });
    tA.join();
    tB.join();

    // Verify exact per-QP WQE counts (sub-wave 0 put + sub-wave 1 putWithSignal when both non-empty).
    const int sendQpsA = effectiveMrcDirectQps(static_cast<size_t>(c.nA) * H * 4u, Qps);
    const int sendQpsB = effectiveMrcDirectQps(static_cast<size_t>(c.nB) * H * 4u, Qps);
    for (int q = 0; q < Qps; ++q) {
      const MrcTokenSlice sA =
          q < sendQpsA ? computeMrcTokenSlice(static_cast<int>(c.nA), q, sendQpsA) : MrcTokenSlice{0, 0};
      const bool twoWavesA = q < sendQpsA && computeMrcSubWaveSlice(sA, 0, SubWaves).count > 0 &&
                             computeMrcSubWaveSlice(sA, 1, SubWaves).count > 0;
      EXPECT_EQ(peerA.putCounts[q], twoWavesA ? 1 : 0);
      EXPECT_EQ(peerA.putSignalCounts[q], q < sendQpsA ? 1 : 0);
      EXPECT_EQ(peerA.waitCounts[q], q < sendQpsB ? 1 : 0);
    }
    if (c.nA == 128u && !c.injectRandnAndSpecials) {
      EXPECT_TRUE(static_cast<double>(wireA.load()) / (128.0 * H * 4.0) < 0.65);
    }
    if (c.nB == 128u) {
      EXPECT_TRUE(static_cast<double>(wireB.load()) / (128.0 * H * 4.0) < 0.65);
    }

    // Verify receiver token-level sub-frame lookup matches exact bit-for-bit FP32 tokens.
    auto verifyRecv = [&](const Peer& self, const std::vector<uint32_t>& expectedTok, uint32_t nRecv, uint32_t srcRank,
                          uint32_t dstRank) {
      const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(nRecv) * H * 4u, Qps);
      std::vector<uint32_t> reconstructed(static_cast<size_t>(nRecv) * H, 0u);
      // Decode every sub-frame and verify header + token-to-sub-frame mapping.
      for (int q = 0; q < recvQps; ++q) {
        const MrcTokenSlice qpSlice = computeMrcTokenSlice(static_cast<int>(nRecv), q, recvQps);
        for (int sw = 0; sw < SubWaves; ++sw) {
          const MrcTokenSlice sub = computeMrcSubWaveSlice(qpSlice, sw, SubWaves);
          if (sw == 1 && sub.count == 0) continue;
          const int subSlot = q * SubWaves + sw;
          const uint8_t* frameBase = self.recvBuf.data() + static_cast<size_t>(subSlot) * subSlotCap;
          EpccFusedHeader hdr{};
          std::memcpy(&hdr, frameBase, sizeof(hdr));
          EXPECT_EQ(validateEpccFusedHeader(hdr, c.epoch, srcRank, dstRank, H, MaxN, subSlotCap), EpccStatus::Ok);
          EXPECT_EQ(hdr.nTokens, static_cast<uint32_t>(sub.count));
          EpccFusedHostOutput out{
              sub.count > 0 ? reconstructed.data() + static_cast<size_t>(sub.offset) * H : nullptr, 0u, {}};
          EXPECT_EQ(decodeEpccFusedHost(frameBase, hdr.frameBytes, c.epoch, srcRank, dstRank, H, MaxN, &out),
                    EpccStatus::Ok);
        }
      }
      // Also verify receiver's per-token (subSlot, localRemoteIdx) formula for every remoteTokenIdx.
      for (int rIdx = 0; rIdx < static_cast<int>(nRecv); ++rIdx) {
        const int q = mrcTokenQp(rIdx, static_cast<int>(nRecv), recvQps);
        const MrcTokenSlice qpSlice = computeMrcTokenSlice(static_cast<int>(nRecv), q, recvQps);
        const MrcTokenSlice sub0 = computeMrcSubWaveSlice(qpSlice, 0, SubWaves);
        const int subWave = (rIdx < sub0.offset + sub0.count) ? 0 : 1;
        const int localIdx = (subWave == 0) ? (rIdx - sub0.offset) : (rIdx - (sub0.offset + sub0.count));
        const int subSlot = q * SubWaves + subWave;
        const auto* hdr =
            reinterpret_cast<const EpccFusedHeader*>(self.recvBuf.data() + static_cast<size_t>(subSlot) * subSlotCap);
        EXPECT_GE(localIdx, 0);
        EXPECT_LT(static_cast<uint32_t>(localIdx), hdr->nTokens);
      }
      if (nRecv > 0u) {
        EXPECT_EQ(std::memcmp(reconstructed.data(), expectedTok.data(), expectedTok.size() * sizeof(uint32_t)), 0);
      }
    };
    verifyRecv(peerA, tokB, c.nB, 8, 0);
    verifyRecv(peerB, tokA, c.nA, 0, 8);
  }
}

namespace {
inline uint16_t hostFloatToBf16Rn(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u) {
    if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    return static_cast<uint16_t>(u >> 16u);
  }
  const uint32_t rounding = 0x7FFFu + ((u >> 16u) & 1u);
  return static_cast<uint16_t>((u + rounding) >> 16u);
}

inline float hostBf16ToFloat(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16u;
  float v = 0.0f;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}
}  // namespace

TEST(EpMrcCombineBf16Test, WireBytesQpPartitioningAndStreamingAccuracy) {
  using namespace mscclpp::ep;
  constexpr int Hidden = 7168;
  constexpr int Qps = 4;
  constexpr int MaxTokens = 128;

  // Wire byte reduction: BF16 is exactly half of FP32 (1,835,008 B vs 3,670,016 B).
  EXPECT_EQ(mrcCombineWireElementBytes(true), 2u);
  EXPECT_EQ(mrcCombineWireElementBytes(false), 4u);
  const size_t bf16TokenBytes = mrcCombineWireTokenBytes(Hidden, true);
  const size_t fp32TokenBytes = mrcCombineWireTokenBytes(Hidden, false);
  EXPECT_EQ(bf16TokenBytes, 14336u);
  EXPECT_EQ(fp32TokenBytes, 28672u);
  EXPECT_EQ(static_cast<size_t>(MaxTokens) * bf16TokenBytes, 1835008u);
  EXPECT_EQ(static_cast<size_t>(MaxTokens) * fp32TokenBytes, 3670016u);

  // Tiny-frame 1-QP threshold for BF16: <= 4 tokens (56 KiB <= 64 KiB) use 1 QP; >= 5 tokens use 4 QPs.
  for (int t = 0; t <= 4; ++t) EXPECT_EQ(effectiveMrcDirectQps(static_cast<size_t>(t) * bf16TokenBytes, Qps), 1);
  for (int t : {5, 16, 64, 127, 128}) EXPECT_EQ(effectiveMrcDirectQps(static_cast<size_t>(t) * bf16TokenBytes, Qps), 4);

  // Special IEEE-754 values round-trip: -0.0, subnormals, smallest/largest normal, +/-Inf, NaN.
  {
    const uint32_t negZeroBits = 0x80000000u;
    float negZero = 0.0f;
    std::memcpy(&negZero, &negZeroBits, sizeof(negZero));
    const float negZeroRt = hostBf16ToFloat(hostFloatToBf16Rn(negZero));
    uint32_t negZeroRtBits = 0;
    std::memcpy(&negZeroRtBits, &negZeroRt, sizeof(negZeroRtBits));
    EXPECT_EQ(negZeroRtBits, 0x80000000u);

    // FP32 subnormals round cleanly without producing NaN/Inf and preserve sign.
    for (uint32_t subBits : {0x00000001u, 0x80000001u, 0x00400000u, 0x80400000u, 0x007FFFFFu, 0x807FFFFFu}) {
      float sub = 0.0f;
      std::memcpy(&sub, &subBits, sizeof(sub));
      const float rt = hostBf16ToFloat(hostFloatToBf16Rn(sub));
      uint32_t rtBits = 0;
      std::memcpy(&rtBits, &rt, sizeof(rtBits));
      EXPECT_EQ(rtBits & 0x80000000u, subBits & 0x80000000u);
      EXPECT_TRUE(std::isfinite(rt));
    }

    // +/-Inf and NaN.
    const float posInf = std::numeric_limits<float>::infinity();
    const float negInf = -std::numeric_limits<float>::infinity();
    EXPECT_TRUE(std::isinf(hostBf16ToFloat(hostFloatToBf16Rn(posInf))) &&
                hostBf16ToFloat(hostFloatToBf16Rn(posInf)) > 0.0f);
    EXPECT_TRUE(std::isinf(hostBf16ToFloat(hostFloatToBf16Rn(negInf))) &&
                hostBf16ToFloat(hostFloatToBf16Rn(negInf)) < 0.0f);
    for (uint32_t nanBits : {0x7FC00000u, 0x7F800001u, 0xFF80ABCDu}) {
      float nanVal = 0.0f;
      std::memcpy(&nanVal, &nanBits, sizeof(nanVal));
      EXPECT_TRUE(std::isnan(hostBf16ToFloat(hostFloatToBf16Rn(nanVal))));
    }
  }

  // End-to-end 2-peer 4-QP 2-sub-wave streaming Combine: BF16 accuracy, zero-token ranks, and FP32 fallback.
  struct StreamPeer {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::array<std::atomic<int>, Qps> sub0Ready{};
    std::array<std::atomic<int>, Qps> sub1Ready{};
    std::array<std::atomic<uint64_t>, Qps> signalSeq{};
    std::array<uint64_t, Qps> consumedSeq{};
    StreamPeer* peer = nullptr;

    explicit StreamPeer(size_t bufBytes) : sendBuf(bufBytes, 0), recvBuf(bufBytes, 0) {}
    void resetEpoch() {
      for (int q = 0; q < Qps; ++q) {
        sub0Ready[q].store(0, std::memory_order_relaxed);
        sub1Ready[q].store(0, std::memory_order_relaxed);
      }
    }
    int width() const { return Qps; }
    void put(int, size_t dst, size_t src, size_t bytes) {
      if (bytes > 0) std::memcpy(peer->recvBuf.data() + dst, sendBuf.data() + src, bytes);
    }
    void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
      put(q, dst, src, bytes);
      signal(q);
    }
    void signal(int q) { peer->signalSeq[q].fetch_add(1, std::memory_order_release); }
    void wait(int q) {
      const uint64_t target = consumedSeq[q] + 1;
      while (signalSeq[q].load(std::memory_order_acquire) < target) std::this_thread::yield();
      consumedSeq[q] = target;
    }
    void flush(int) {}
  };

  struct EpochCase {
    int nSendA;
    int nSendB;
    bool useBf16;
  };
  const EpochCase cases[] = {
      {128, 128, true},   // full BF16 cross-domain combine (1.835 MB)
      {0, 128, true},     // zero-token sender rank A
      {128, 0, true},     // zero-token sender rank B
      {0, 0, true},       // both ranks zero remote tokens
      {3, 128, true},     // asymmetric tiny 1-QP vs 4-QP
      {128, 128, false},  // exact FP32 fallback (err == 0.0)
  };

  StreamPeer peerA(static_cast<size_t>(MaxTokens) * fp32TokenBytes);
  StreamPeer peerB(static_cast<size_t>(MaxTokens) * fp32TokenBytes);
  peerA.peer = &peerB;
  peerB.peer = &peerA;

  uint32_t rng = 0x13579BDFu;
  auto nextUniform = [&]() -> float {
    rng ^= rng << 13u;
    rng ^= rng >> 17u;
    rng ^= rng << 5u;
    return static_cast<float>(rng & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
  };

  for (const auto& c : cases) {
    peerA.resetEpoch();
    peerB.resetEpoch();
    const size_t tokenBytes = mrcCombineWireTokenBytes(Hidden, c.useBf16);
    std::vector<float> localA(static_cast<size_t>(c.nSendB) * Hidden);
    std::vector<float> remoteForA(static_cast<size_t>(c.nSendB) * Hidden);
    std::vector<float> remoteForB(static_cast<size_t>(c.nSendA) * Hidden);
    // Realistic ep_bench magnitudes: x in [-128, -113], positive weights summing ~0..8.
    for (float& v : localA) v = -120.0f * (0.2f + 4.0f * nextUniform());
    for (float& v : remoteForA) v = -120.0f * (0.2f + 4.0f * nextUniform());
    for (float& v : remoteForB) v = -115.0f * (0.2f + 4.0f * nextUniform());

    auto runPeer = [&](StreamPeer& self, const std::vector<float>& sendPartials, int nSend, int nRecv) {
      const int sendQps = effectiveMrcDirectQps(static_cast<size_t>(nSend) * tokenBytes, Qps);
      const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(nRecv) * tokenBytes, Qps);
      std::vector<std::thread> lanes;
      for (int q = 0; q < Qps; ++q) {
        lanes.emplace_back([&, q] {
          const MrcTokenSlice slice = q < sendQps ? computeMrcTokenSlice(nSend, q, sendQps) : MrcTokenSlice{0, 0};
          const MrcTokenSlice sub0 = computeMrcSubWaveSlice(slice, 0, MrcCombineStreamSubWaves);
          const MrcTokenSlice sub1 = computeMrcSubWaveSlice(slice, 1, MrcCombineStreamSubWaves);
          exchangeMrcDirectSubWaveStreamLaneAsym(
              self, q, sendQps, recvQps, 0, 0, slice, tokenBytes,
              [&] {
                while (self.sub0Ready[q].load(std::memory_order_acquire) < sub0.count) std::this_thread::yield();
              },
              [&] {
                while (self.sub1Ready[q].load(std::memory_order_acquire) < sub1.count) std::this_thread::yield();
              },
              [](int) {}, MrcDirectMaxWqeBytes, /*deferFlush=*/true);
        });
      }
      for (int linearIdx = 0; linearIdx < nSend; ++linearIdx) {
        const auto target = mrcCombineStreamTokenTarget(linearIdx, nSend, sendQps, MrcCombineStreamSubWaves);
        uint8_t* dst = self.sendBuf.data() + static_cast<size_t>(target.tokenIdx) * tokenBytes;
        const float* src = sendPartials.data() + static_cast<size_t>(target.tokenIdx) * Hidden;
        if (c.useBf16) {
          auto* dstBf16 = reinterpret_cast<uint16_t*>(dst);
          for (int h = 0; h < Hidden; ++h) dstBf16[h] = hostFloatToBf16Rn(src[h]);
        } else {
          std::memcpy(dst, src, tokenBytes);
        }
        auto& counter = target.subWave == 0 ? self.sub0Ready[target.qp] : self.sub1Ready[target.qp];
        counter.fetch_add(1, std::memory_order_release);
      }
      for (auto& th : lanes) th.join();
    };

    std::thread thA(runPeer, std::ref(peerA), std::cref(remoteForB), c.nSendA, c.nSendB);
    std::thread thB(runPeer, std::ref(peerB), std::cref(remoteForA), c.nSendB, c.nSendA);
    thA.join();
    thB.join();

    // Verify Peer A's finalized BF16 combine output against both FP32 reference and BF16-wire reference.
    float maxDiffVsFp32 = 0.0f;
    float maxDiffVsBf16Ref = 0.0f;
    for (int t = 0; t < c.nSendB; ++t) {
      for (int h = 0; h < Hidden; ++h) {
        const size_t idx = static_cast<size_t>(t) * Hidden + static_cast<size_t>(h);
        const float recvVal = c.useBf16 ? hostBf16ToFloat(reinterpret_cast<const uint16_t*>(peerA.recvBuf.data())[idx])
                                        : reinterpret_cast<const float*>(peerA.recvBuf.data())[idx];
        const float got = hostBf16ToFloat(hostFloatToBf16Rn(localA[idx] + recvVal));
        const float fp32Ref = hostBf16ToFloat(hostFloatToBf16Rn(localA[idx] + remoteForA[idx]));
        const float bf16Ref =
            hostBf16ToFloat(hostFloatToBf16Rn(localA[idx] + hostBf16ToFloat(hostFloatToBf16Rn(remoteForA[idx]))));
        maxDiffVsFp32 = std::max(maxDiffVsFp32, std::fabs(got - fp32Ref));
        maxDiffVsBf16Ref = std::max(maxDiffVsBf16Ref, std::fabs(got - bf16Ref));
      }
    }
    if (c.useBf16) {
      EXPECT_EQ(maxDiffVsBf16Ref, 0.0f);
      EXPECT_LE(maxDiffVsFp32, 8.0f);
    } else {
      EXPECT_EQ(maxDiffVsFp32, 0.0f);
    }
  }
}

TEST(EpMrcCombineFourSubWaveTest, SubWaveBijectionAndSignalCounts) {
  using namespace mscclpp::ep;

  EXPECT_EQ(MrcCombineRawStreamSubWaves, 4);
  const std::vector<int> tokenCounts = {0, 1, 2, 3, 4, 5, 7, 13, 31, 32, 33, 64, 127, 128};
  for (int nQps : {1, 2, 4}) {
    for (int activeTokens : tokenCounts) {
      std::vector<int> seen(static_cast<size_t>(activeTokens), 0);
      for (int linearIdx = 0; linearIdx < activeTokens; ++linearIdx) {
        const MrcStreamTokenTarget t =
            mrcCombineStreamTokenTarget(linearIdx, activeTokens, nQps, MrcCombineRawStreamSubWaves);
        EXPECT_GE(t.tokenIdx, 0);
        EXPECT_LT(t.tokenIdx, activeTokens);
        EXPECT_GE(t.qp, 0);
        EXPECT_LT(t.qp, nQps);
        EXPECT_GE(t.subWave, 0);
        EXPECT_LT(t.subWave, MrcCombineRawStreamSubWaves);
        const MrcTokenSlice qpSlice = computeMrcTokenSlice(activeTokens, t.qp, nQps);
        EXPECT_EQ(mrcTokenQp(t.tokenIdx, activeTokens, nQps), t.qp);
        EXPECT_EQ(mrcTokenSubWave(t.tokenIdx, qpSlice, MrcCombineRawStreamSubWaves), t.subWave);
        ++seen[static_cast<size_t>(t.tokenIdx)];
      }
      for (int idx = 0; idx < activeTokens; ++idx) EXPECT_EQ(seen[static_cast<size_t>(idx)], 1);

      for (int q = 0; q < nQps; ++q) {
        const MrcTokenSlice qpSlice = computeMrcTokenSlice(activeTokens, q, nQps);
        const int nSig = mrcSubWaveSignalCount(qpSlice, MrcCombineRawStreamSubWaves);
        int nonEmpty = 0;
        for (int sw = 0; sw < MrcCombineRawStreamSubWaves; ++sw) {
          const MrcTokenSlice sub = computeMrcSubWaveSlice(qpSlice, sw, MrcCombineRawStreamSubWaves);
          if (sub.count > 0) {
            EXPECT_EQ(sw, nonEmpty);  // Non-empty sub-waves are strictly contiguous from 0.
            ++nonEmpty;
            for (int tok = sub.offset; tok < sub.offset + sub.count; ++tok) {
              EXPECT_EQ(mrcTokenSubWave(tok, qpSlice, MrcCombineRawStreamSubWaves), sw);
            }
          }
        }
        EXPECT_EQ(nSig, qpSlice.count == 0 ? 1 : nonEmpty);
      }
    }
  }
}

TEST(EpMrcCombineFourSubWaveTest, MultiSubWavePerWaveSignalStreamingAsymAndZeroToken) {
  using namespace mscclpp::ep;

  constexpr int Hidden = 256;
  constexpr int Qps = 4;
  constexpr int Waves = MrcCombineRawStreamSubWaves;
  constexpr int MaxTokens = 128;

  struct Peer {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::array<std::atomic<int>, Qps * Waves> waveReady{};
    std::array<std::atomic<uint64_t>, Qps> rxSignals{};
    std::array<uint64_t, Qps> expectedRx{};
    std::array<std::atomic<uint64_t>, Qps> qpSignals{};
    std::array<int, Qps> putWithSignalCounts{};
    std::array<int, Qps> putNoSignalCounts{};

    explicit Peer(size_t bytes) : sendBuf(bytes, 0), recvBuf(bytes, 0) {
      for (auto& a : waveReady) a.store(0, std::memory_order_relaxed);
      for (auto& a : rxSignals) a.store(0, std::memory_order_relaxed);
      for (auto& a : qpSignals) a.store(0, std::memory_order_relaxed);
    }
  };

  struct Adapter {
    Peer* self;
    Peer* remote;
    int width() const { return Qps; }
    void put(int q, size_t dst, size_t src, size_t bytes) {
      ++self->putNoSignalCounts[q];
      if (bytes > 0) std::memcpy(remote->recvBuf.data() + dst, self->sendBuf.data() + src, bytes);
    }
    void signal(int q) {
      ++self->putWithSignalCounts[q];
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }
    void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
      ++self->putWithSignalCounts[q];
      if (bytes > 0) std::memcpy(remote->recvBuf.data() + dst, self->sendBuf.data() + src, bytes);
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }
    void wait(int q) {
      const uint64_t target = ++self->expectedRx[q];
      while (self->rxSignals[q].load(std::memory_order_acquire) < target) std::this_thread::yield();
    }
    void flush(int) {}
  };

  struct Case {
    bool useBf16;
    int nSendA;
    int nSendB;
  };
  const std::vector<Case> cases = {
      {true, 128, 128},   // Full BF16 4-QP x 4-sub-wave = 16 putWithSignal WQEs
      {false, 128, 128},  // Full FP32 fallback 4-QP x 4-sub-wave
      {true, 128, 3},     // Asymmetric BF16: 4 QPs (16 signals) vs 1 QP (3 signals)
      {true, 5, 128},     // Reverse asymmetric BF16
      {true, 0, 128},     // Zero-token A -> 1 empty signal on QP 0
      {true, 0, 0},       // Both zero-token -> 1 empty signal on QP 0
  };

  for (const auto& c : cases) {
    const size_t tokenBytes = static_cast<size_t>(Hidden) * (c.useBf16 ? sizeof(uint16_t) : sizeof(float));
    const size_t wireTokenBytesForQp = mrcCombineWireTokenBytes(7168, c.useBf16);
    const int sendQpsA = effectiveMrcDirectQps(static_cast<size_t>(c.nSendA) * wireTokenBytesForQp, Qps);
    const int sendQpsB = effectiveMrcDirectQps(static_cast<size_t>(c.nSendB) * wireTokenBytesForQp, Qps);

    Peer peerA(static_cast<size_t>(MaxTokens) * tokenBytes);
    Peer peerB(static_cast<size_t>(MaxTokens) * tokenBytes);
    Adapter adapterA{&peerA, &peerB};
    Adapter adapterB{&peerB, &peerA};

    auto runPeer = [&](Peer& self, Adapter& adapter, int nSend, int nRecv, int sendQps, int recvQps, uint8_t tag) {
      std::vector<std::thread> lanes;
      for (int q = 0; q < Qps; ++q) {
        lanes.emplace_back([&, q] {
          const MrcTokenSlice sSlice = computeMrcTokenSlice(nSend, q, sendQps);
          const MrcTokenSlice rSlice = computeMrcTokenSlice(nRecv, q, recvQps);
          exchangeMrcDirectMultiSubWaveStreamLaneAsym<Waves>(
              adapter, q, sendQps, recvQps, 0, 0, sSlice, rSlice, tokenBytes,
              [&](int sw, int count) {
                while (self.waveReady[q * Waves + sw].load(std::memory_order_acquire) < count)
                  std::this_thread::yield();
              },
              [&](int lane, int waveDone) {
                self.qpSignals[lane].store(static_cast<uint64_t>(waveDone), std::memory_order_release);
              },
              MrcDirectMaxWqeBytes, /*deferFlush=*/true);
        });
      }
      // Worker packs tokens in 4-sub-wave-major, QP-minor order.
      for (int lin = 0; lin < nSend; ++lin) {
        const MrcStreamTokenTarget target = mrcCombineStreamTokenTarget(lin, nSend, sendQps, Waves);
        std::fill_n(self.sendBuf.data() + static_cast<size_t>(target.tokenIdx) * tokenBytes, tokenBytes,
                    static_cast<uint8_t>((tag + target.tokenIdx) & 0xffu));
        self.waveReady[target.qp * Waves + target.subWave].fetch_add(1, std::memory_order_release);
      }
      // Worker polls per-sub-wave signals and verifies payload visibility immediately upon wave arrival.
      for (int t = 0; t < nRecv; ++t) {
        const int q = mrcTokenQp(t, nRecv, recvQps);
        const MrcTokenSlice rSlice = computeMrcTokenSlice(nRecv, q, recvQps);
        const uint64_t reqSig = static_cast<uint64_t>(mrcTokenSubWave(t, rSlice, Waves) + 1);
        while (self.qpSignals[q].load(std::memory_order_acquire) < reqSig) std::this_thread::yield();
        const uint8_t expected = static_cast<uint8_t>(((tag == 17 ? 83 : 17) + t) & 0xffu);
        EXPECT_EQ(self.recvBuf[static_cast<size_t>(t) * tokenBytes], expected);
        EXPECT_EQ(self.recvBuf[static_cast<size_t>(t + 1) * tokenBytes - 1], expected);
      }
      for (auto& th : lanes) th.join();
    };

    std::thread thA(runPeer, std::ref(peerA), std::ref(adapterA), c.nSendA, c.nSendB, sendQpsA, sendQpsB, 17);
    std::thread thB(runPeer, std::ref(peerB), std::ref(adapterB), c.nSendB, c.nSendA, sendQpsB, sendQpsA, 83);
    thA.join();
    thB.join();

    // Every non-empty sub-wave uses putWithSignal (zero un-signaled puts) and matches mrcSubWaveSignalCount.
    for (int q = 0; q < Qps; ++q) {
      EXPECT_EQ(peerA.putNoSignalCounts[q], 0);
      EXPECT_EQ(peerB.putNoSignalCounts[q], 0);
      const int expA = q < sendQpsA ? mrcSubWaveSignalCount(computeMrcTokenSlice(c.nSendA, q, sendQpsA), Waves) : 0;
      const int expB = q < sendQpsB ? mrcSubWaveSignalCount(computeMrcTokenSlice(c.nSendB, q, sendQpsB), Waves) : 0;
      EXPECT_EQ(peerA.putWithSignalCounts[q], expA);
      EXPECT_EQ(peerB.putWithSignalCounts[q], expB);
    }
  }
}

TEST(EpMrcCombineSubWavesAndProfileTest, SettingsParsingAndRuntimeSubWaveModes) {
  using namespace mscclpp::ep;

  EXPECT_EQ(parseMrcCombineSubWaves(nullptr), 0);
  EXPECT_EQ(parseMrcCombineSubWaves("0"), 0);
  EXPECT_EQ(parseMrcCombineSubWaves("auto"), 0);
  EXPECT_EQ(parseMrcCombineSubWaves("1"), 1);
  EXPECT_EQ(parseMrcCombineSubWaves("2"), 2);
  EXPECT_EQ(parseMrcCombineSubWaves("4"), 4);
  EXPECT_EQ(parseMrcCombineSubWaves("3"), -1);
  EXPECT_EQ(parseMrcCombineSubWaves("8"), -1);
  EXPECT_EQ(parseMrcCombineSubWaves(""), -1);

  EXPECT_EQ(resolveMrcCombineSubWaves(0, /*isBf16=*/true), 1);
  EXPECT_EQ(resolveMrcCombineSubWaves(0, /*isBf16=*/false), 4);
  for (int sw : {1, 2, 4}) {
    EXPECT_EQ(resolveMrcCombineSubWaves(sw, true), sw);
    EXPECT_EQ(resolveMrcCombineSubWaves(sw, false), sw);
  }

  EXPECT_EQ(parseMrcCombineWaveSplits(nullptr), 1);
  EXPECT_EQ(parseMrcCombineWaveSplits("0"), 0);
  EXPECT_EQ(parseMrcCombineWaveSplits("1"), 1);
  EXPECT_EQ(parseMrcCombineWaveSplits("2"), 2);
  EXPECT_EQ(parseMrcCombineWaveSplits("3"), -1);
  EXPECT_EQ(parseMrcCombineWaveSplits("4"), -1);
  EXPECT_EQ(parseMrcCombineWaveSplits(""), -1);
  EXPECT_EQ(parseMrcCombineWaveSplits("true"), -1);

  // Single-CTA converged warp-0 RDMA gateway sizing (avoids cross-SM PCIe BAR contention).
  EXPECT_EQ(fusedCombineStreamGatewayBlocks(/*isCodec=*/false, /*numQpsPerPeer=*/4, 148, 148), 1);
  EXPECT_EQ(fusedCombineStreamGatewayBlocks(/*isCodec=*/true, /*numQpsPerPeer=*/4, 148, 148), 1);
  EXPECT_EQ(fusedCombineStreamGatewayBlocks(/*isCodec=*/false, /*numQpsPerPeer=*/1, 148, 148), 1);
  EXPECT_EQ(fusedCombineStreamGatewayBlocks(/*isCodec=*/false, /*numQpsPerPeer=*/4, 4, 148), 1);
  EXPECT_EQ(fusedCombineCoResidentWorkersForGateways(128, 128, 148, 148, 0, 128, 1), 128);
  EXPECT_EQ(fusedCombineCoResidentWorkersForGateways(128, 128, 128, 148, 0, 128, 1), 127);
  EXPECT_EQ(fusedCombineCoResidentWorkersForGateways(128, 128, 1, 148, 0, 128, 1), 0);

  EXPECT_EQ(parseMrcCombineProfile(nullptr), 0);
  EXPECT_EQ(parseMrcCombineProfile("0"), 0);
  EXPECT_EQ(parseMrcCombineProfile("1"), 1);
  EXPECT_EQ(parseMrcCombineProfile("2"), -1);

  // Verify runtime sub-wave exchange across numSubWaves = 1, 2, 4 (full 128 tokens + 0-token edge case).
  constexpr int Qps = 4;
  constexpr size_t TokenBytes = 128;
  for (int numSubWaves : {1, 2, 4}) {
    for (int nTokens : {0, 128}) {
      struct Peer {
        std::vector<uint8_t> sendBuf;
        std::vector<uint8_t> recvBuf;
        std::array<std::atomic<int>, Qps * MrcCombineRawStreamSubWaves> waveReady{};
        std::array<std::atomic<uint64_t>, Qps> rxSignals{};
        std::array<uint64_t, Qps> expectedRx{};
        std::array<std::atomic<uint64_t>, Qps> qpSignals{};
        std::array<int, Qps> postedWaves{};
        explicit Peer(size_t n) : sendBuf(n, 0), recvBuf(n, 0) {
          for (auto& a : waveReady) a.store(0, std::memory_order_relaxed);
          for (auto& a : rxSignals) a.store(0, std::memory_order_relaxed);
          for (auto& a : qpSignals) a.store(0, std::memory_order_relaxed);
        }
      };
      struct Adapter {
        Peer* self;
        Peer* remote;
        int width() const { return Qps; }
        void put(int, size_t, size_t, size_t) {}
        void signal(int q) { remote->rxSignals[q].fetch_add(1, std::memory_order_release); }
        void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
          if (bytes > 0) std::memcpy(remote->recvBuf.data() + dst, self->sendBuf.data() + src, bytes);
          remote->rxSignals[q].fetch_add(1, std::memory_order_release);
        }
        void wait(int q) {
          const uint64_t target = ++self->expectedRx[q];
          while (self->rxSignals[q].load(std::memory_order_acquire) < target) std::this_thread::yield();
        }
        void flush(int) {}
      };
      const int activeQps = nTokens == 0 ? 1 : Qps;
      Peer pA(128 * TokenBytes), pB(128 * TokenBytes);
      Adapter aA{&pA, &pB}, aB{&pB, &pA};
      auto run = [&](Peer& self, Adapter& ad, uint8_t tag) {
        std::vector<std::thread> lanes;
        for (int q = 0; q < Qps; ++q) {
          lanes.emplace_back([&, q] {
            const MrcTokenSlice sl = computeMrcTokenSlice(nTokens, q, activeQps);
            exchangeMrcDirectMultiSubWaveStreamLaneAsymRuntime(
                ad, q, activeQps, activeQps, numSubWaves, 0, 0, sl, sl, TokenBytes,
                [&](int sw, int count) {
                  while (self.waveReady[q * MrcCombineRawStreamSubWaves + sw].load(std::memory_order_acquire) < count) {
                    std::this_thread::yield();
                  }
                },
                [&](int lane, int) { ++self.postedWaves[lane]; },
                [&](int lane, int waveDone) {
                  self.qpSignals[lane].store(static_cast<uint64_t>(waveDone), std::memory_order_release);
                },
                MrcDirectMaxWqeBytes, /*deferFlush=*/true);
          });
        }
        for (int lin = 0; lin < nTokens; ++lin) {
          const MrcStreamTokenTarget t = mrcCombineStreamTokenTarget(lin, nTokens, activeQps, numSubWaves);
          std::fill_n(self.sendBuf.data() + static_cast<size_t>(t.tokenIdx) * TokenBytes, TokenBytes,
                      static_cast<uint8_t>((tag + t.tokenIdx) & 0xffu));
          self.waveReady[t.qp * MrcCombineRawStreamSubWaves + t.subWave].fetch_add(1, std::memory_order_release);
        }
        for (auto& th : lanes) th.join();
      };
      std::thread tA(run, std::ref(pA), std::ref(aA), 11);
      std::thread tB(run, std::ref(pB), std::ref(aB), 47);
      tA.join();
      tB.join();
      for (int q = 0; q < Qps; ++q) {
        const int exp =
            q < activeQps ? mrcSubWaveSignalCount(computeMrcTokenSlice(nTokens, q, activeQps), numSubWaves) : 0;
        EXPECT_EQ(pA.postedWaves[q], exp);
        EXPECT_EQ(pB.postedWaves[q], exp);
        EXPECT_EQ(pA.qpSignals[q].load(), static_cast<uint64_t>(exp));
        EXPECT_EQ(pB.qpSignals[q].load(), static_cast<uint64_t>(exp));
      }
      for (int t = 0; t < nTokens; ++t) {
        EXPECT_EQ(pA.recvBuf[static_cast<size_t>(t) * TokenBytes], static_cast<uint8_t>((47 + t) & 0xffu));
        EXPECT_EQ(pB.recvBuf[static_cast<size_t>(t) * TokenBytes], static_cast<uint8_t>((11 + t) & 0xffu));
      }
    }
  }
}

TEST(EpMrcExchangeTest, CombineFourWarpPostedCounterAndWaveReadyResetEdgeCases) {
  using namespace mscclpp::ep;
  constexpr int Qps = 4;
  constexpr int MaxTokens = 128;

  struct Peer {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::vector<std::atomic<uint64_t>> rxSignals;
    std::vector<uint64_t> expectedRx;
    std::vector<std::atomic<int>> waveReady;
    std::vector<std::atomic<uint64_t>> qpSignals;
    std::atomic<int> smemPostedQps{0};
    std::atomic<int> rdmaPostedReleases{0};

    explicit Peer(size_t bufCap)
        : sendBuf(bufCap, 0),
          recvBuf(bufCap, 0),
          rxSignals(Qps),
          expectedRx(Qps, 0),
          waveReady(Qps * MrcCombineRawStreamSubWaves),
          qpSignals(Qps) {
      for (int q = 0; q < Qps; ++q) {
        rxSignals[q].store(0);
        qpSignals[q].store(0);
      }
      for (auto& w : waveReady) w.store(0);
    }
  };
  struct Adapter {
    Peer* local;
    Peer* remote;
    int width() const { return Qps; }
    void put(int, size_t dst, size_t src, size_t bytes) {
      std::copy_n(local->sendBuf.data() + src, bytes, remote->recvBuf.data() + dst);
    }
    void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
      std::copy_n(local->sendBuf.data() + src, bytes, remote->recvBuf.data() + dst);
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }
    void signal(int q) { remote->rxSignals[q].fetch_add(1, std::memory_order_release); }
    void wait(int q) {
      const uint64_t target = ++local->expectedRx[q];
      while (local->rxSignals[q].load(std::memory_order_acquire) < target) std::this_thread::yield();
    }
    void flush(int) {}
  };

  struct EdgePair {
    int sendA;
    int sendB;
  };
  // Covers Case 3 asymmetric [0, 8, 33], unequal per-QP nSendWaves (3, 5, 7 on 4 QPs),
  // 0-token, single-QP tiny boundary, and full 128-token steady state.
  const std::vector<EdgePair> pairs = {
      {0, 0}, {0, 8}, {8, 33}, {33, 0}, {1, 3}, {3, 5}, {5, 7}, {7, 17}, {128, 128},
  };
  const std::vector<size_t> tokenSizes = {
      mrcCombineWireTokenBytes(7168, /*bf16InterDomain=*/true),   // 14,336 B (BF16)
      mrcCombineWireTokenBytes(7168, /*bf16InterDomain=*/false),  // 28,672 B (FP32)
  };

  for (size_t tokenBytes : tokenSizes) {
    for (int subWaves : {1, 2, 4}) {
      for (const auto& pair : pairs) {
        const size_t bufCap = static_cast<size_t>(MaxTokens) * tokenBytes;
        Peer pA(bufCap), pB(bufCap);
        Adapter aA{&pA, &pB}, aB{&pB, &pA};

        auto runPeer = [&](Peer& self, Adapter& ad, int activeSend, int activeRecv, int tag) {
          const int sendQps = effectiveMrcDirectQps(static_cast<size_t>(activeSend) * tokenBytes, Qps);
          const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(activeRecv) * tokenBytes, Qps);
          std::vector<std::thread> warps;
          for (int q = 0; q < Qps; ++q) {
            warps.emplace_back([&, q] {
              const MrcTokenSlice sendSlice = computeMrcTokenSlice(activeSend, q, sendQps);
              const MrcTokenSlice recvSlice = computeMrcTokenSlice(activeRecv, q, recvQps);
              const int nSendWaves = mrcSubWaveSignalCount(sendSlice, subWaves > 1 ? subWaves : 1);
              exchangeMrcDirectMultiSubWaveStreamLaneAsymRuntime(
                  ad, q, sendQps, recvQps, subWaves, 0, 0, sendSlice, recvSlice, tokenBytes,
                  [&](int sw, int count) {
                    auto& wr = self.waveReady[q * MrcCombineRawStreamSubWaves + sw];
                    while (wr.load(std::memory_order_acquire) < count) std::this_thread::yield();
                    wr.store(0, std::memory_order_relaxed);
                  },
                  [&](int, int sw) {
                    if (sw + 1 == nSendWaves) {
                      if (self.smemPostedQps.fetch_add(1, std::memory_order_acq_rel) == sendQps - 1) {
                        self.rdmaPostedReleases.fetch_add(1, std::memory_order_release);
                      }
                    }
                  },
                  [&](int lane, int waveDone) {
                    self.qpSignals[lane].store(static_cast<uint64_t>(waveDone), std::memory_order_release);
                  },
                  MrcDirectMaxWqeBytes, /*deferFlush=*/true);
            });
          }
          for (int lin = 0; lin < activeSend; ++lin) {
            const MrcStreamTokenTarget t = mrcCombineStreamTokenTarget(lin, activeSend, sendQps, subWaves);
            std::fill_n(self.sendBuf.data() + static_cast<size_t>(t.tokenIdx) * tokenBytes, tokenBytes,
                        static_cast<uint8_t>((tag + t.tokenIdx) & 0xffu));
            self.waveReady[t.qp * MrcCombineRawStreamSubWaves + t.subWave].fetch_add(1, std::memory_order_release);
          }
          for (auto& w : warps) w.join();

          EXPECT_EQ(self.smemPostedQps.load(), sendQps);
          EXPECT_EQ(self.rdmaPostedReleases.load(), 1);
          for (const auto& wr : self.waveReady) {
            EXPECT_EQ(wr.load(), 0);
          }
        };

        std::thread tA(runPeer, std::ref(pA), std::ref(aA), pair.sendA, pair.sendB, 19);
        std::thread tB(runPeer, std::ref(pB), std::ref(aB), pair.sendB, pair.sendA, 73);
        tA.join();
        tB.join();

        for (int t = 0; t < pair.sendB; ++t) {
          EXPECT_EQ(pA.recvBuf[static_cast<size_t>(t) * tokenBytes], static_cast<uint8_t>((73 + t) & 0xffu));
          EXPECT_EQ(pA.recvBuf[static_cast<size_t>(t + 1) * tokenBytes - 1], static_cast<uint8_t>((73 + t) & 0xffu));
        }
        for (int t = 0; t < pair.sendA; ++t) {
          EXPECT_EQ(pB.recvBuf[static_cast<size_t>(t) * tokenBytes], static_cast<uint8_t>((19 + t) & 0xffu));
          EXPECT_EQ(pB.recvBuf[static_cast<size_t>(t + 1) * tokenBytes - 1], static_cast<uint8_t>((19 + t) & 0xffu));
        }
      }
    }
  }
}

TEST(EpMrcExchangeTest, CombineWave0FirstStaggeringAndEntrySignalResetMultiEpoch) {
  using namespace mscclpp::ep;
  constexpr int Qps = 4;
  constexpr int MaxTokens = 128;

  struct Peer {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::vector<std::atomic<uint64_t>> rxSignals;
    std::vector<uint64_t> expectedRx;
    std::vector<std::atomic<int>> waveReady;
    std::vector<std::atomic<int>> qpWave0Flag;
    std::vector<std::atomic<uint64_t>> qpSignals;
    std::atomic<int> smemPostedQps{0};
    std::atomic<int> rdmaPostedFlag{0};

    explicit Peer(size_t bufCap)
        : sendBuf(bufCap, 0),
          recvBuf(bufCap, 0),
          rxSignals(Qps),
          expectedRx(Qps, 0),
          waveReady(Qps * MrcCombineRawStreamSubWaves),
          qpWave0Flag(Qps),
          qpSignals(Qps) {
      for (int q = 0; q < Qps; ++q) {
        rxSignals[q].store(0);
        qpWave0Flag[q].store(0);
        // Pre-populate stale signals to verify entry reset without exit barrier.
        qpSignals[q].store(99);
      }
      for (auto& w : waveReady) w.store(0);
    }
  };
  struct Adapter {
    Peer* local;
    Peer* remote;
    int width() const { return Qps; }
    void put(int, size_t dst, size_t src, size_t bytes) {
      std::copy_n(local->sendBuf.data() + src, bytes, remote->recvBuf.data() + dst);
    }
    void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
      std::copy_n(local->sendBuf.data() + src, bytes, remote->recvBuf.data() + dst);
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }
    void signal(int q) { remote->rxSignals[q].fetch_add(1, std::memory_order_release); }
    void wait(int q) {
      const uint64_t target = ++local->expectedRx[q];
      while (local->rxSignals[q].load(std::memory_order_acquire) < target) std::this_thread::yield();
    }
    void flush(int) {}
  };

  struct EdgePair {
    int sendA;
    int sendB;
  };
  // Case 3 [0, 8, 33] asymmetric ranks + unequal per-QP waves + full 128-token steady state.
  const std::vector<EdgePair> pairs = {{0, 0}, {0, 8}, {8, 33}, {33, 0}, {5, 7}, {128, 128}};

  for (bool isBf16 : {true, false}) {
    const size_t tokenBytes = mrcCombineWireTokenBytes(7168, isBf16);
    const size_t bufCap = static_cast<size_t>(MaxTokens) * tokenBytes;
    Peer pA(bufCap), pB(bufCap);
    Adapter aA{&pA, &pB}, aB{&pB, &pA};
    int epoch = 0;

    for (int subWaves : {1, 2, 4}) {
      for (int nWorkers : {1, 4, 48, 64, 128}) {
        for (const auto& pair : pairs) {
          const int flag = ++epoch;
          pA.smemPostedQps.store(0, std::memory_order_relaxed);
          pB.smemPostedQps.store(0, std::memory_order_relaxed);

          auto runPeer = [&](Peer& self, Adapter& ad, int activeSend, int activeRecv, int tag) {
            const int sendQps = effectiveMrcDirectQps(static_cast<size_t>(activeSend) * tokenBytes, Qps);
            const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(activeRecv) * tokenBytes, Qps);

            // Entry qpSignals reset in CTA 0 warps 0..3 happens-before rdmaPostedFlag == flag.
            std::atomic<int> entryResetDone{0};
            std::vector<std::thread> warps;
            for (int q = 0; q < Qps; ++q) {
              warps.emplace_back([&, q] {
                self.qpSignals[q].store(0, std::memory_order_relaxed);
                entryResetDone.fetch_add(1, std::memory_order_acq_rel);
                while (entryResetDone.load(std::memory_order_acquire) < Qps) std::this_thread::yield();

                const MrcTokenSlice sendSlice = computeMrcTokenSlice(activeSend, q, sendQps);
                const MrcTokenSlice recvSlice = computeMrcTokenSlice(activeRecv, q, recvQps);
                const int nSendWaves = mrcSubWaveSignalCount(sendSlice, subWaves > 1 ? subWaves : 1);
                exchangeMrcDirectMultiSubWaveStreamLaneAsymRuntime(
                    ad, q, sendQps, recvQps, subWaves, 0, 0, sendSlice, recvSlice, tokenBytes,
                    [&](int sw, int count) {
                      auto& wr = self.waveReady[q * MrcCombineRawStreamSubWaves + sw];
                      while (wr.load(std::memory_order_acquire) < count) std::this_thread::yield();
                      wr.store(0, std::memory_order_relaxed);
                      if (subWaves > 1 && sw == 0) {
                        self.qpWave0Flag[q].store(flag, std::memory_order_release);
                      }
                    },
                    [&](int, int sw) {
                      if (sw + 1 == nSendWaves) {
                        if (self.smemPostedQps.fetch_add(1, std::memory_order_acq_rel) == sendQps - 1) {
                          self.rdmaPostedFlag.store(flag, std::memory_order_release);
                        }
                      }
                    },
                    [&](int lane, int waveDone) {
                      self.qpSignals[lane].store(static_cast<uint64_t>(waveDone), std::memory_order_release);
                    },
                    MrcDirectMaxWqeBytes, /*deferFlush=*/true);
              });
            }

            // Simulate Phase 1 workers with Wave-0-first staggering across nWorkers threads.
            const int activeWorkers = std::min(nWorkers, activeSend);
            std::vector<std::thread> workers;
            for (int w = 0; w < activeWorkers; ++w) {
              workers.emplace_back([&, w] {
                for (int lin = w; lin < activeSend; lin += nWorkers) {
                  const MrcStreamTokenTarget t = mrcCombineStreamTokenTarget(lin, activeSend, sendQps, subWaves);
                  if (subWaves > 1 && t.subWave > 0) {
                    while (self.qpWave0Flag[t.qp].load(std::memory_order_acquire) != flag) std::this_thread::yield();
                  }
                  std::fill_n(self.sendBuf.data() + static_cast<size_t>(t.tokenIdx) * tokenBytes, tokenBytes,
                              static_cast<uint8_t>((tag + flag + t.tokenIdx) & 0xffu));
                  self.waveReady[t.qp * MrcCombineRawStreamSubWaves + t.subWave].fetch_add(1,
                                                                                           std::memory_order_release);
                }
              });
            }
            for (auto& wk : workers) wk.join();
            while (self.rdmaPostedFlag.load(std::memory_order_acquire) != flag) std::this_thread::yield();
            for (auto& w : warps) w.join();

            // Verify every received token's requiredSignal is satisfied without exit qpSignals reset.
            for (int rt = 0; rt < activeRecv; ++rt) {
              const int rq = mrcTokenQp(rt, activeRecv, recvQps);
              const MrcTokenSlice rSlice = computeMrcTokenSlice(activeRecv, rq, recvQps);
              const uint64_t reqSig = static_cast<uint64_t>(mrcTokenSubWave(rt, rSlice, subWaves) + 1);
              EXPECT_GE(self.qpSignals[rq].load(std::memory_order_acquire), reqSig);
            }
          };

          std::thread tA(runPeer, std::ref(pA), std::ref(aA), pair.sendA, pair.sendB, 11);
          std::thread tB(runPeer, std::ref(pB), std::ref(aB), pair.sendB, pair.sendA, 53);
          tA.join();
          tB.join();

          for (int t = 0; t < pair.sendB; ++t) {
            const uint8_t want = static_cast<uint8_t>((53 + flag + t) & 0xffu);
            EXPECT_EQ(pA.recvBuf[static_cast<size_t>(t) * tokenBytes], want);
            EXPECT_EQ(pA.recvBuf[static_cast<size_t>(t + 1) * tokenBytes - 1], want);
          }
          for (int t = 0; t < pair.sendA; ++t) {
            const uint8_t want = static_cast<uint8_t>((11 + flag + t) & 0xffu);
            EXPECT_EQ(pB.recvBuf[static_cast<size_t>(t) * tokenBytes], want);
            EXPECT_EQ(pB.recvBuf[static_cast<size_t>(t + 1) * tokenBytes - 1], want);
          }
        }
      }
    }
  }
}

TEST(EpMrcExchangeTest, CombineWaveP1SliceBijectionAndAlignmentEdgeCases) {
  using namespace mscclpp::ep;

  // Verify activation gating: only active when waveSplits > 1 && subWaves == 1 && sendQps > 1 && activeTokens > 0.
  EXPECT_TRUE(useMrcCombineWaveP1(2, 1, 4, 128));
  EXPECT_TRUE(useMrcCombineWaveP1(2, 1, 2, MrcCombineWaveP1MinTokens));
  EXPECT_FALSE(useMrcCombineWaveP1(2, 1, 2, MrcCombineWaveP1MinTokens - 1));
  EXPECT_FALSE(useMrcCombineWaveP1(2, 1, 2, 1));
  EXPECT_FALSE(useMrcCombineWaveP1(0, 1, 4, 128));
  EXPECT_FALSE(useMrcCombineWaveP1(1, 1, 4, 128));
  EXPECT_FALSE(useMrcCombineWaveP1(2, 2, 4, 128));
  EXPECT_FALSE(useMrcCombineWaveP1(2, 4, 4, 128));
  EXPECT_FALSE(useMrcCombineWaveP1(2, 1, 1, 128));
  EXPECT_FALSE(useMrcCombineWaveP1(2, 1, 4, 0));

  // Verify hidden-vector slicing and 16-byte TMA alignment across BF16 (2B) and FP8 (1B),
  // including non-divisible and tiny hidden dimensions.
  struct HiddenCase {
    int hidden;
    size_t elemBytes;
    int expectedBlocks;
  };
  const std::vector<HiddenCase> hiddenCases = {
      {7168, 2, 896},  // BF16 standard: 896 / 4 = 224 vecs = 3584 B per split
      {7168, 1, 448},  // FP8 standard: 448 pairs / 4 = 112 pairs = 224 vecs = 1792 B per split
      {256, 2, 32},    // Smallest supported BF16
      {256, 1, 16},    // Smallest supported FP8
      {104, 2, 13},    // Non-multiple-of-4 vectors (13 vecs -> 4, 3, 3, 3)
      {104, 1, 1},     // Odd FP8 vector count (13 % 2 != 0) -> safe fallback to 1 block (splits=1)
      {24, 1, 1},      // Tiny FP8 -> safe fallback to splits=1
      {16, 2, 2},      // Tiny BF16 (2 blocks -> max 2 splits)
  };
  for (const auto& hc : hiddenCases) {
    const int blocks = mrcCombineWaveP1AlignedBlocks(hc.hidden, hc.elemBytes);
    EXPECT_EQ(blocks, hc.expectedBlocks);
    const int nVecs = hc.hidden / 8;
    const int vecAlign = mrcCombineWaveP1VecAlign(hc.elemBytes);
    for (int nWorkers : {1, 32, 64, 128}) {
      for (int qpCount : {1, 5, 31, 32, 33, 64, 128}) {
        const int splits = mrcCombineWaveP1Splits(qpCount, nWorkers, blocks);
        EXPECT_GE(splits, 1);
        EXPECT_LE(splits, MrcCombineWaveP1MaxSplits);
        EXPECT_LE(splits, blocks);
        int cursor = 0;
        for (int s = 0; s < splits; ++s) {
          const MrcTokenSlice sl = computeMrcHiddenVecSlice(nVecs, vecAlign, s, splits);
          EXPECT_EQ(sl.offset, cursor);
          EXPECT_GT(sl.count, 0);
          if (splits > 1) {
            const size_t byteOff = static_cast<size_t>(sl.offset) * 8 * hc.elemBytes;
            const size_t byteLen = static_cast<size_t>(sl.count) * 8 * hc.elemBytes;
            EXPECT_EQ(byteOff % 16, size_t{0});
            EXPECT_EQ(byteLen % 16, size_t{0});
          }
          cursor += sl.count;
        }
        EXPECT_EQ(cursor, nVecs);
      }
    }
  }

  // Verify exact QP-major bijection of mrcCombineWaveP1TaskTarget across arbitrary numQps, nWorkers, and sendCounts.
  for (int sendQps : {2, 3, 4}) {
    for (int nWorkers : {1, 16, 32, 64, 96, 128}) {
      for (int activeTokens : {0, 1, 3, 5, 17, 20, 65, 127, 128, 129, 256}) {
        const int totalTasks = mrcCombineWaveP1TotalTasks(activeTokens, sendQps, nWorkers, /*totalAlignedBlocks=*/896);
        std::vector<int> tokenSplitMask(static_cast<size_t>(activeTokens), 0);
        int lastQp = -1;
        for (int lin = 0; lin < totalTasks; ++lin) {
          const MrcWaveP1TaskTarget t = mrcCombineWaveP1TaskTarget(lin, activeTokens, sendQps, nWorkers, 896);
          EXPECT_GE(t.tokenIdx, 0);
          EXPECT_LT(t.tokenIdx, activeTokens);
          EXPECT_EQ(t.qp, mrcTokenQp(t.tokenIdx, activeTokens, sendQps));
          EXPECT_GE(t.qp, lastQp);  // Strictly QP-major order
          lastQp = t.qp;
          EXPECT_GE(t.splitIdx, 0);
          EXPECT_LT(t.splitIdx, t.numSplits);
          const int bit = 1 << t.splitIdx;
          EXPECT_EQ(tokenSplitMask[static_cast<size_t>(t.tokenIdx)] & bit, 0);
          tokenSplitMask[static_cast<size_t>(t.tokenIdx)] |= bit;
        }
        for (int tok = 0; tok < activeTokens; ++tok) {
          const int q = mrcTokenQp(tok, activeTokens, sendQps);
          const int qpCount = computeMrcTokenSlice(activeTokens, q, sendQps).count;
          const int expectedSplits = mrcCombineWaveP1Splits(qpCount, nWorkers, 896);
          EXPECT_EQ(tokenSplitMask[static_cast<size_t>(tok)], (1 << expectedSplits) - 1);
        }
      }
    }
  }

  // Verify 2-way slicing Stage A (QPs 0+1) and Stage B (QPs 2+3) at T=128, nWorkers=128, Qps=4.
  EXPECT_EQ(mrcCombineWaveP1TotalTasks(128, 4, 128, 896, 2), 256);
  for (int lin = 0; lin < 128; ++lin) {
    const MrcWaveP1TaskTarget t = mrcCombineWaveP1TaskTarget(lin, 128, 4, 128, 896, 2);
    EXPECT_EQ(t.numSplits, 2);
    EXPECT_EQ(t.qp, lin < 64 ? 0 : 1);
  }
  for (int lin = 128; lin < 256; ++lin) {
    const MrcWaveP1TaskTarget t = mrcCombineWaveP1TaskTarget(lin, 128, 4, 128, 896, 2);
    EXPECT_EQ(t.numSplits, 2);
    EXPECT_EQ(t.qp, lin < 192 ? 2 : 3);
  }
}

TEST(EpMrcExchangeTest, CombineWaveP1Sw1PipelineAndPerQpReadyFirstFinalize) {
  using namespace mscclpp::ep;
  constexpr int Qps = 4;
  constexpr int MaxTokens = 128;

  struct Peer {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::vector<std::atomic<uint64_t>> rxSignals;
    std::vector<uint64_t> expectedRx;
    std::vector<std::atomic<int>> waveReady;
    std::vector<std::atomic<uint64_t>> qpSignals;
    std::atomic<int> smemPostedQps{0};
    std::atomic<int> rdmaPostedFlag{0};
    std::atomic<int> totalWqePosts{0};

    explicit Peer(size_t bufCap)
        : sendBuf(bufCap, 0),
          recvBuf(bufCap, 0),
          rxSignals(Qps),
          expectedRx(Qps, 0),
          waveReady(Qps * MrcCombineRawStreamSubWaves),
          qpSignals(Qps) {
      for (int q = 0; q < Qps; ++q) {
        rxSignals[q].store(0);
        qpSignals[q].store(0);
      }
      for (auto& w : waveReady) w.store(0);
    }
  };
  struct Adapter {
    Peer* local;
    Peer* remote;
    int width() const { return Qps; }
    void put(int, size_t dst, size_t src, size_t bytes) {
      local->totalWqePosts.fetch_add(1, std::memory_order_relaxed);
      std::copy_n(local->sendBuf.data() + src, bytes, remote->recvBuf.data() + dst);
    }
    void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
      local->totalWqePosts.fetch_add(1, std::memory_order_relaxed);
      std::copy_n(local->sendBuf.data() + src, bytes, remote->recvBuf.data() + dst);
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }
    void signal(int q) {
      local->totalWqePosts.fetch_add(1, std::memory_order_relaxed);
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
    }
    void wait(int q) {
      const uint64_t target = ++local->expectedRx[q];
      while (local->rxSignals[q].load(std::memory_order_acquire) < target) std::this_thread::yield();
    }
    void flush(int) {}
  };

  struct EdgePair {
    int sendA;
    int sendB;
  };
  // Covers 0-token, Case 3 [0, 8, 33], tiny single-QP, 2-token 4-QP with 0-token QPs (hidden=9216 FP32),
  // uneven counts, and full 128-token steady state.
  const std::vector<EdgePair> pairs = {
      {0, 0}, {0, 8}, {8, 33}, {33, 0}, {1, 3}, {2, 2}, {5, 7}, {127, 128}, {128, 128},
  };
  struct ShapeCase {
    int hidden;
    bool bf16InterDomain;
    size_t dispatchElemBytes;
  };
  const std::vector<ShapeCase> shapes = {
      {7168, true, 2},   // BF16 inter-domain, BF16 dispatch (14,336 B/token)
      {7168, true, 1},   // BF16 inter-domain, FP8 dispatch (14,336 B/token, vecAlign=2)
      {9216, false, 2},  // FP32 inter-domain (36,864 B/token: 2 tokens > 64 KiB -> 4 QPs)
  };

  for (const auto& shape : shapes) {
    const size_t wireElemBytes = mrcCombineWireElementBytes(shape.bf16InterDomain);
    const size_t tokenBytes = mrcCombineWireTokenBytes(shape.hidden, shape.bf16InterDomain);
    const int nHiddenVecs = shape.hidden / 8;
    const int vecAlign = mrcCombineWaveP1VecAlign(shape.dispatchElemBytes);
    const int totalAlignedBlocks = mrcCombineWaveP1AlignedBlocks(shape.hidden, shape.dispatchElemBytes);
    const size_t bufCap = static_cast<size_t>(MaxTokens) * tokenBytes;
    Peer pA(bufCap), pB(bufCap);
    Adapter aA{&pA, &pB}, aB{&pB, &pA};
    int epoch = 0;

    for (int waveSplits : {0, 1, 2}) {
      for (int nWorkers : {1, 4, 32, 40, 64, 128}) {
        for (const auto& pair : pairs) {
          const int flag = ++epoch;
          for (Peer* p : {&pA, &pB}) {
            p->smemPostedQps.store(0, std::memory_order_relaxed);
            p->totalWqePosts.store(0, std::memory_order_relaxed);
          }

          auto runPeer = [&](Peer& self, Adapter& ad, int activeSend, int activeRecv, int tag) {
            const int sendQps = effectiveMrcDirectQps(static_cast<size_t>(activeSend) * tokenBytes, Qps);
            const int recvQps = effectiveMrcDirectQps(static_cast<size_t>(activeRecv) * tokenBytes, Qps);
            const bool useWave = useMrcCombineWaveP1(waveSplits, /*subWaves=*/1, sendQps, activeSend);

            std::atomic<int> entryResetDone{0};
            std::vector<std::thread> warps;
            for (int q = 0; q < Qps; ++q) {
              warps.emplace_back([&, q] {
                self.qpSignals[q].store(0, std::memory_order_relaxed);
                entryResetDone.fetch_add(1, std::memory_order_acq_rel);
                while (entryResetDone.load(std::memory_order_acquire) < Qps) std::this_thread::yield();

                const MrcTokenSlice sendSlice = computeMrcTokenSlice(activeSend, q, sendQps);
                const MrcTokenSlice recvSlice = computeMrcTokenSlice(activeRecv, q, recvQps);
                const int nSendWaves = mrcSubWaveSignalCount(sendSlice, 1);
                exchangeMrcDirectMultiSubWaveStreamLaneAsymRuntime(
                    ad, q, sendQps, recvQps, /*numSubWaves=*/1, 0, 0, sendSlice, recvSlice, tokenBytes,
                    [&](int sw, int count) {
                      auto& wr = self.waveReady[q * MrcCombineRawStreamSubWaves + sw];
                      const int waitCount =
                          useWave ? (count * mrcCombineWaveP1Splits(count, nWorkers, totalAlignedBlocks, waveSplits))
                                  : count;
                      while (wr.load(std::memory_order_acquire) < waitCount) std::this_thread::yield();
                      wr.store(0, std::memory_order_relaxed);
                    },
                    [&](int, int sw) {
                      if (sw + 1 == nSendWaves) {
                        if (self.smemPostedQps.fetch_add(1, std::memory_order_acq_rel) == sendQps - 1) {
                          self.rdmaPostedFlag.store(flag, std::memory_order_release);
                        }
                      }
                    },
                    [&](int lane, int waveDone) {
                      self.qpSignals[lane].store(static_cast<uint64_t>(waveDone), std::memory_order_release);
                    },
                    MrcDirectMaxWqeBytes, /*deferFlush=*/true);
              });
            }

            if (useWave) {
              const int totalTasks =
                  mrcCombineWaveP1TotalTasks(activeSend, sendQps, nWorkers, totalAlignedBlocks, waveSplits);
              const int activeWorkers = std::min(nWorkers, totalTasks);
              std::vector<std::thread> workers;
              for (int w = 0; w < activeWorkers; ++w) {
                workers.emplace_back([&, w] {
                  for (int lin = w; lin < totalTasks; lin += nWorkers) {
                    const MrcWaveP1TaskTarget t =
                        mrcCombineWaveP1TaskTarget(lin, activeSend, sendQps, nWorkers, totalAlignedBlocks, waveSplits);
                    const MrcTokenSlice vecSlice =
                        computeMrcHiddenVecSlice(nHiddenVecs, vecAlign, t.splitIdx, t.numSplits);
                    const size_t byteOff = static_cast<size_t>(vecSlice.offset) * 8 * wireElemBytes;
                    const size_t byteLen = static_cast<size_t>(vecSlice.count) * 8 * wireElemBytes;
                    uint8_t* dst = self.sendBuf.data() + static_cast<size_t>(t.tokenIdx) * tokenBytes + byteOff;
                    for (size_t b = 0; b < byteLen; ++b) {
                      dst[b] = static_cast<uint8_t>((tag + flag + t.tokenIdx + ((byteOff + b) & 0x3fu)) & 0xffu);
                    }
                    self.waveReady[t.qp * MrcCombineRawStreamSubWaves].fetch_add(1, std::memory_order_release);
                  }
                });
              }
              for (auto& wk : workers) wk.join();
            } else {
              const int activeWorkers = std::min(nWorkers, activeSend);
              std::vector<std::thread> workers;
              for (int w = 0; w < activeWorkers; ++w) {
                workers.emplace_back([&, w] {
                  for (int lin = w; lin < activeSend; lin += nWorkers) {
                    const MrcStreamTokenTarget t = mrcCombineStreamTokenTarget(lin, activeSend, sendQps, 1);
                    uint8_t* dst = self.sendBuf.data() + static_cast<size_t>(t.tokenIdx) * tokenBytes;
                    for (size_t b = 0; b < tokenBytes; ++b) {
                      dst[b] = static_cast<uint8_t>((tag + flag + t.tokenIdx + (b & 0x3fu)) & 0xffu);
                    }
                    self.waveReady[t.qp * MrcCombineRawStreamSubWaves + t.subWave].fetch_add(1,
                                                                                             std::memory_order_release);
                  }
                });
              }
              for (auto& wk : workers) wk.join();
            }
            while (self.rdmaPostedFlag.load(std::memory_order_acquire) != flag) std::this_thread::yield();
            for (auto& w : warps) w.join();

            // Strictly 1 WQE post per active QP (still only 4 WQE posts total at T=128).
            EXPECT_EQ(self.totalWqePosts.load(), sendQps);
            for (int rt = 0; rt < activeRecv; ++rt) {
              const int rq = mrcTokenQp(rt, activeRecv, recvQps);
              EXPECT_GE(self.qpSignals[rq].load(std::memory_order_acquire), 1u);
            }
          };

          std::thread tA(runPeer, std::ref(pA), std::ref(aA), pair.sendA, pair.sendB, 17);
          std::thread tB(runPeer, std::ref(pB), std::ref(aB), pair.sendB, pair.sendA, 61);
          tA.join();
          tB.join();

          for (int t = 0; t < pair.sendB; ++t) {
            const uint8_t* got = pA.recvBuf.data() + static_cast<size_t>(t) * tokenBytes;
            for (size_t b : {size_t{0}, tokenBytes / 4, tokenBytes / 2, (3 * tokenBytes) / 4, tokenBytes - 1}) {
              EXPECT_EQ(got[b], static_cast<uint8_t>((61 + flag + t + (b & 0x3fu)) & 0xffu));
            }
          }
          for (int t = 0; t < pair.sendA; ++t) {
            const uint8_t* got = pB.recvBuf.data() + static_cast<size_t>(t) * tokenBytes;
            for (size_t b : {size_t{0}, tokenBytes / 4, tokenBytes / 2, (3 * tokenBytes) / 4, tokenBytes - 1}) {
              EXPECT_EQ(got[b], static_cast<uint8_t>((17 + flag + t + (b & 0x3fu)) & 0xffu));
            }
          }
        }
      }
    }
  }

  // Verify ready-first per-QP finalize: when QP 3 arrives before QP 0, a worker holding
  // pending tokens on [QP 0, QP 3] finalizes the QP 3 token immediately without blocking on QP 0.
  std::array<std::atomic<uint64_t>, Qps> qpSignals{};
  for (auto& s : qpSignals) s.store(0);
  const int nRecv = 128;
  std::vector<int> pending = {0, 96, 32, 64};  // remoteTokenIdx -> QPs {0, 3, 1, 2}
  std::vector<int> finalizeOrder;
  const std::vector<int> arrivalOrder = {3, 1, 2, 0};
  std::atomic<int> arrivedCount{0};

  std::thread receiver([&] {
    int remaining = static_cast<int>(pending.size());
    while (remaining > 0) {
      int chosen = -1;
      while (chosen < 0) {
        for (int idx = 0; idx < remaining; ++idx) {
          const int q = mrcTokenQp(pending[idx], nRecv, Qps);
          if (qpSignals[q].load(std::memory_order_acquire) >= 1) {
            chosen = idx;
            break;
          }
        }
        if (chosen < 0) std::this_thread::yield();
      }
      const int finalizedTok = pending[chosen];
      finalizeOrder.push_back(mrcTokenQp(finalizedTok, nRecv, Qps));
      if (chosen != remaining - 1) pending[chosen] = pending[remaining - 1];
      --remaining;
      arrivedCount.fetch_add(1, std::memory_order_release);
    }
  });
  for (int step = 0; step < Qps; ++step) {
    qpSignals[arrivalOrder[step]].store(1, std::memory_order_release);
    while (arrivedCount.load(std::memory_order_acquire) < step + 1) std::this_thread::yield();
  }
  receiver.join();
  EXPECT_EQ(finalizeOrder.size(), arrivalOrder.size());
  for (size_t i = 0; i < arrivalOrder.size(); ++i) {
    EXPECT_EQ(finalizeOrder[i], arrivalOrder[i]);
  }
}

TEST(EpcdFusedCodecTest, SingleRunDirEntryPredicateAndZeroRangeAlignment) {
  using namespace mscclpp::ep::codec;

  // Valid 1-run (4B) RLE entry at aligned offset within payloadBytes.
  EXPECT_TRUE(epcdIsSingleRunDirEntry(EpcdFusedDirEntry{0u, 4u}, 16u));
  EXPECT_TRUE(epcdIsSingleRunDirEntry(EpcdFusedDirEntry{16u, 4u}, 20u));
  EXPECT_TRUE(epcdIsSingleRunDirEntry(EpcdFusedDirEntry{64u, 4u}, 128u));

  // Reject dense flag, multi-run, zero-length, misaligned offset, and out-of-bounds / overflow.
  EXPECT_FALSE(epcdIsSingleRunDirEntry(EpcdFusedDirEntry{0u, 4u | EpcdTokenFlagDense}, 16u));
  EXPECT_FALSE(epcdIsSingleRunDirEntry(EpcdFusedDirEntry{0u, 8u}, 16u));
  EXPECT_FALSE(epcdIsSingleRunDirEntry(EpcdFusedDirEntry{0u, 0u}, 16u));
  EXPECT_FALSE(epcdIsSingleRunDirEntry(EpcdFusedDirEntry{4u, 4u}, 16u));
  EXPECT_FALSE(epcdIsSingleRunDirEntry(EpcdFusedDirEntry{16u, 4u}, 19u));
  EXPECT_FALSE(epcdIsSingleRunDirEntry(EpcdFusedDirEntry{32u, 4u}, 16u));
  EXPECT_FALSE(epcdIsSingleRunDirEntry(EpcdFusedDirEntry{0xFFFFFFF0u, 4u}, 0xFFFFFFF0u));

  // Verify 16-rank, topk=8 frame sections are 16B-aligned with zero inter-section padding
  // (so epcdZeroRange early-exits on the hot benchmark configuration).
  constexpr uint32_t kNumRanks = 16u;
  constexpr uint32_t kTopk = 8u;
  constexpr uint32_t kDirCap = 128u;
  const uint32_t rankCountsEnd = EpcdHeaderBytes + kNumRanks * 4u;
  const uint32_t metaOff = epcdFusedMetaOffset(kNumRanks);
  const uint32_t dirOff = epcdFusedDirOffset(kDirCap, kTopk, kNumRanks);
  const uint32_t payOff = epcdFusedPayloadOffset(kDirCap, kTopk, kNumRanks);
  EXPECT_EQ(rankCountsEnd, metaOff);
  EXPECT_EQ(metaOff + kDirCap * epcdMetaBytesPerToken(kTopk), dirOff);
  EXPECT_EQ(dirOff + kDirCap * static_cast<uint32_t>(sizeof(EpcdFusedDirEntry)), payOff);
}

TEST(EpMrcExchangeTest, AdaptiveMrcDirectQpsAndMinBytesPerQpSetting) {
  using namespace mscclpp::ep;

  // Setting parser defaults to 65536, allows 0 (always all QPs) and [1, 1<<30], rejects invalid values.
  EXPECT_EQ(parseMrcDispatchMinBytesPerQp(nullptr), 65536);
  EXPECT_EQ(parseMrcDispatchMinBytesPerQp(""), -1);
  EXPECT_EQ(parseMrcDispatchMinBytesPerQp("0"), 0);
  EXPECT_EQ(parseMrcDispatchMinBytesPerQp("65536"), 65536);
  EXPECT_EQ(parseMrcDispatchMinBytesPerQp("131072"), 131072);
  EXPECT_EQ(parseMrcDispatchMinBytesPerQp("1073741824"), 1 << 30);
  EXPECT_EQ(parseMrcDispatchMinBytesPerQp("-1"), -1);
  EXPECT_EQ(parseMrcDispatchMinBytesPerQp("1073741825"), -1);
  EXPECT_EQ(parseMrcDispatchMinBytesPerQp("64k"), -1);
  EXPECT_EQ(parseMrcDispatchMinBytesPerQp("abc"), -1);

  // adaptiveMrcDirectQps with 4 QPs and 64 KiB threshold.
  EXPECT_EQ(adaptiveMrcDirectQps(0, 4, 65536), 1);
  EXPECT_EQ(adaptiveMrcDirectQps(128, 4, 65536), 1);
  EXPECT_EQ(adaptiveMrcDirectQps(15488, 4, 65536), 1);
  EXPECT_EQ(adaptiveMrcDirectQps(65536, 4, 65536), 1);
  EXPECT_EQ(adaptiveMrcDirectQps(65537, 4, 65536), 2);
  EXPECT_EQ(adaptiveMrcDirectQps(131072, 4, 65536), 2);
  EXPECT_EQ(adaptiveMrcDirectQps(131073, 4, 65536), 3);
  EXPECT_EQ(adaptiveMrcDirectQps(196608, 4, 65536), 3);
  EXPECT_EQ(adaptiveMrcDirectQps(196609, 4, 65536), 4);
  EXPECT_EQ(adaptiveMrcDirectQps(2000000, 4, 65536), 4);

  // minBytesPerQp == 0 disables adaptive reduction and always uses numChannels.
  EXPECT_EQ(adaptiveMrcDirectQps(0, 4, 0), 4);
  EXPECT_EQ(adaptiveMrcDirectQps(15488, 4, 0), 4);
  EXPECT_EQ(adaptiveMrcDirectQps(15488, 1, 65536), 1);
}

TEST(EpMrcExchangeTest, AdaptiveSelfDescribingAsymmetricAndZeroByteExchange) {
  using namespace mscclpp::ep;
  using namespace mscclpp::ep::codec;
  constexpr int Qps = 4;
  constexpr size_t Cap = 512 * 1024;

  struct Peer {
    std::vector<uint8_t> sendBuf;
    std::vector<uint8_t> recvBuf;
    std::array<std::atomic<int>, Qps> rxSignals{};
    std::array<int, Qps> expectedRx{};
    std::array<int, Qps> wqeCounts{};
    std::array<int, Qps> waitCounts{};
    explicit Peer(size_t cap) : sendBuf(cap, 0), recvBuf(cap, 0) {
      for (int q = 0; q < Qps; ++q) rxSignals[q].store(0, std::memory_order_relaxed);
    }
    void resetCounts() {
      wqeCounts.fill(0);
      waitCounts.fill(0);
    }
  };
  struct Adapter {
    Peer* self;
    Peer* remote;
    int width() const { return Qps; }
    void put(int q, size_t dst, size_t src, size_t bytes) {
      if (bytes > 0) std::memcpy(remote->recvBuf.data() + dst, self->sendBuf.data() + src, bytes);
      ++self->wqeCounts[q];
    }
    void putWithSignal(int q, size_t dst, size_t src, size_t bytes) {
      if (bytes > 0) std::memcpy(remote->recvBuf.data() + dst, self->sendBuf.data() + src, bytes);
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
      ++self->wqeCounts[q];
    }
    void signal(int q) {
      remote->rxSignals[q].fetch_add(1, std::memory_order_release);
      ++self->wqeCounts[q];
    }
    void wait(int q) {
      const int target = ++self->expectedRx[q];
      while (self->rxSignals[q].load(std::memory_order_acquire) < target) std::this_thread::yield();
      ++self->waitCounts[q];
    }
    void flush(int) {}
  };

  Peer peerA(Cap), peerB(Cap);
  struct Case {
    uint32_t bytesA;
    uint32_t bytesB;
    size_t minBytesPerQp;
    int expQpsA;
    int expQpsB;
  };
  const std::vector<Case> cases = {
      {128u, 15488u, 65536u, 1, 1},      // 0-token Empty frame vs 15.5 KiB tiny frame -> 1 QP each
      {15488u, 100000u, 65536u, 1, 2},   // 1 QP vs 2 QPs asymmetric
      {150000u, 262144u, 65536u, 3, 4},  // 3 QPs vs 4 QPs asymmetric
      {128u, 262144u, 65536u, 1, 4},     // 0-token Empty (1 QP) vs 4-QP dense frame
      {15488u, 15488u, 0u, 4, 4},        // minBytesPerQp == 0 forces all 4 QPs
  };

  for (size_t idx = 0; idx < cases.size(); ++idx) {
    const auto& c = cases[idx];
    peerA.resetCounts();
    peerB.resetCounts();
    for (size_t i = 0; i < c.bytesA; ++i) peerA.sendBuf[i] = static_cast<uint8_t>((i * 13u + idx + 1u) & 0xFFu);
    for (size_t i = 0; i < c.bytesB; ++i) peerB.sendBuf[i] = static_cast<uint8_t>((i * 29u + idx + 7u) & 0xFFu);
    EpcdFusedHeader hdrA{}, hdrB{};
    hdrA.frameBytes = c.bytesA;
    hdrB.frameBytes = c.bytesB;
    std::memcpy(peerA.sendBuf.data(), &hdrA, sizeof(hdrA));
    std::memcpy(peerB.sendBuf.data(), &hdrB, sizeof(hdrB));

    auto runPeer = [&](Peer& self, Peer& remote, uint32_t sendBytes) {
      Adapter adapter{&self, &remote};
      std::atomic<int> bcastRecvQps{0};
      std::vector<std::thread> lanes;
      for (int q = 0; q < Qps; ++q) {
        lanes.emplace_back([&, q]() {
          exchangeMrcDirectSelfDescribingLane(
              adapter, q, 0, 0, sendBytes,
              [&]() -> size_t {
                EpcdFusedHeader hdr{};
                std::memcpy(&hdr, self.recvBuf.data(), sizeof(hdr));
                return static_cast<size_t>(hdr.frameBytes);
              },
              [&](int lane, int recvQps) -> int {
                if (lane == 0) bcastRecvQps.store(recvQps, std::memory_order_release);
                while (bcastRecvQps.load(std::memory_order_acquire) == 0) std::this_thread::yield();
                return bcastRecvQps.load(std::memory_order_acquire);
              },
              MrcDirectMaxWqeBytes, /*deferFlush=*/true, c.minBytesPerQp);
        });
      }
      for (auto& t : lanes) t.join();
    };

    std::thread thA(runPeer, std::ref(peerA), std::ref(peerB), c.bytesA);
    std::thread thB(runPeer, std::ref(peerB), std::ref(peerA), c.bytesB);
    thA.join();
    thB.join();

    for (int q = 0; q < Qps; ++q) {
      EXPECT_EQ(peerA.wqeCounts[q], q < c.expQpsA ? 1 : 0);
      EXPECT_EQ(peerA.waitCounts[q], q < c.expQpsB ? 1 : 0);
      EXPECT_EQ(peerB.wqeCounts[q], q < c.expQpsB ? 1 : 0);
      EXPECT_EQ(peerB.waitCounts[q], q < c.expQpsA ? 1 : 0);
    }
    EXPECT_EQ(std::memcmp(peerB.recvBuf.data(), peerA.sendBuf.data(), c.bytesA), 0);
    EXPECT_EQ(std::memcmp(peerA.recvBuf.data(), peerB.sendBuf.data(), c.bytesB), 0);
  }
}

TEST(EpMrcSettingsTest, Ll16ThresholdSettingAndRingLayout) {
  using namespace mscclpp::ep;

  // Threshold parser defaults to 24 KiB, allows 0 (disabled) and [1, 65536], rejects invalid values.
  EXPECT_EQ(parseMrcLl16Threshold(nullptr), static_cast<int>(EpDefaultLl16ThresholdBytes));
  EXPECT_EQ(parseMrcLl16Threshold("0"), 0);
  EXPECT_EQ(parseMrcLl16Threshold("16384"), 16384);
  EXPECT_EQ(parseMrcLl16Threshold("24576"), 24576);
  EXPECT_EQ(parseMrcLl16Threshold("65536"), static_cast<int>(MrcDirectTinyFrameBytes));
  for (const char* invalid : {"", "-1", "65537", "1073741825", "24k", "abc", " 24576", "24576 "}) {
    EXPECT_EQ(parseMrcLl16Threshold(invalid), -1);
  }

  // Zero-threshold ring sizing and handle behavior.
  EXPECT_EQ(MrcLl16RingDeviceHandle::slotPacketsForCapacity(0), 0ULL);
  EXPECT_EQ(MrcLl16RingDeviceHandle::halfRingPackets(0), 0ULL);
  EXPECT_EQ(MrcLl16RingDeviceHandle::scratchBufferBytes(0), 0ULL);
  const auto disabled = MrcLl16RingDeviceHandle::make({}, nullptr, nullptr, nullptr, nullptr, 0);
  EXPECT_FALSE(disabled.useLl16(0));
  EXPECT_FALSE(disabled.useLl16(64));

  // Default 24 KiB threshold with 4 slots: 3072 packets/slot, 1 + 4*3072 = 12289 packets/half,
  // 2 * 12289 * 16 = 393248 bytes total scratch.
  EXPECT_EQ(MrcLl16RingDeviceHandle::slotPacketsForCapacity(EpDefaultLl16ThresholdBytes), 3072ULL);
  EXPECT_EQ(MrcLl16RingDeviceHandle::halfRingPackets(EpDefaultLl16ThresholdBytes), 12289ULL);
  EXPECT_EQ(MrcLl16RingDeviceHandle::scratchBufferBytes(EpDefaultLl16ThresholdBytes), 393248ULL);

  MrcLl16RingState state{};
  mscclpp::LL16Packet dummyScratch[1];
  const auto ring =
      MrcLl16RingDeviceHandle::make({}, dummyScratch, nullptr, nullptr, &state, EpDefaultLl16ThresholdBytes);
  EXPECT_TRUE(ring.useLl16(0));
  EXPECT_TRUE(ring.useLl16(15872));
  EXPECT_TRUE(ring.useLl16(EpDefaultLl16ThresholdBytes));
  EXPECT_FALSE(ring.useLl16(EpDefaultLl16ThresholdBytes + 1));
  EXPECT_EQ(ring.halfRingBytes_, 12289ULL * sizeof(mscclpp::LL16Packet));
  EXPECT_EQ(ring.creditBatch_, 2U);
  EXPECT_EQ(ring.slotOffsetBytes(0), sizeof(mscclpp::LL16Packet));
  EXPECT_EQ(ring.slotOffsetBytes(1), (1ULL + 3072ULL) * sizeof(mscclpp::LL16Packet));
  EXPECT_EQ(ring.slotOffsetBytes(3), (1ULL + 3ULL * 3072ULL) * sizeof(mscclpp::LL16Packet));
}
