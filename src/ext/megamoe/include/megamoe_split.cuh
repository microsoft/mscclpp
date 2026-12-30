// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_SPLIT_CUH_
#define MSCCLPP_EXT_MEGAMOE_SPLIT_CUH_

#include <climits>

#include "megamoe_device.cuh"

namespace mscclpp::megamoe {

// One producer and one consumer per word, joined before another launch. Zero
// means empty, including after arbitrarily long gaps between helper assignments.
// The summary, global ID and packed (rank, offset) all have room for +1.
MSCCLPP_DEVICE_INLINE uint32_t consumeSplitWord(uint32_t* word) {
  uint32_t value;
  POLL_MAYBE_JAILBREAK(((value = atomicLoad<uint32_t, scopeSystem>(word, memoryOrderAcquire)) == 0), SpinLimit);
  atomicStore<uint32_t, scopeSystem>(word, 0u, memoryOrderRelaxed);
  return value - 1;
}

// Existing sparse route headers, packets and scores use low 32-bit epoch tags.
// Rebase them half a tag cycle apart, after the previous output join and
// before any peer publishes new routes. Dense token counts never skip a turn.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE void rebaseRouteTags(const KernelParams& params, uint64_t epoch) {
  if ((epoch & 0x7fffffffu) != 0) return;
  const int routes = params.config.maxTokens * params.config.topK;
  auto reset = [&](size_t offset, size_t count) {
    auto* packets = at<mscclpp::LL8Packet>(params.local, offset);
    for (size_t i = size_t(blockIdx.x) * KernelParams::ThreadCount + threadIdx.x; i < count;
         i += gridDim.x * KernelParams::ThreadCount)
      packets[i].write(0, uint32_t(epoch - 1));
  };
  reset(params.symmetric.routingHeaders, params.config.worldSize * numRouteChunks(routes));
  reset(params.symmetric.routingPackets, params.config.worldSize * routes);
  auto* state = &params.workspace.control->residentGridSyncState;
  hal::syncResidentGrid(state, gridDim.x);
  if (blockIdx.x == 0 && threadIdx.x < params.config.worldSize && threadIdx.x != params.config.rank)
    signalAndWait(params, threadIdx.x);
  hal::syncResidentGrid(state, gridDim.x);
}

// Short batches: pack [live tiles | row/tile cost | transferable hot tiles].
// Even with every route going to one rank, 160*32*8 rows at N>=192
// require at most 217 tiles across four experts. Retain a nonempty owner.
struct WaveLoad {
  int tiles, cost, available;

  MSCCLPP_DEVICE_INLINE explicit WaveLoad(uint32_t packet)
      : tiles(packet >> 23), cost((packet >> 9) & 0x3fff), available(packet & 511) {}
};

// Additional helpers reuse the same donor-side shadow comparison.
constexpr int SplitRefresh = 9, SplitExtraHelper = 2, SplitExtraExpert = 12, SplitMinGain = 24;

// One common estimate for the collective, not any particular rank's
// occupancy. Count partial waves of 52 FC1 and 16 FC2 tasks per token tile.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE int splitWaveCost(int tiles) {
  constexpr int Width = (KernelParams::PackedRoutes ? 120 : 116) / KernelParams::Tiles::ClusterSize;
  constexpr int Fc1 = 2 * 6656 / KernelParams::Tiles::M, Fc2 = 4096 / KernelParams::Tiles::M;
  return 16 * ((tiles * Fc1 + Width - 1) / Width) + 24 * ((tiles * Fc2 + Width - 1) / Width);
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE int planWaveSplit(const KernelParams& params, uint32_t source, uint32_t other, int light,
                                        unsigned& helpers, int& split, int& pairs) {
  using Policy = SelectTokenTilePolicy<KernelParams>;
  constexpr int N = Policy::MaxTokensPerTile;
  constexpr int TileCost = N / 16 + 4;
  constexpr int Capacity = SplitInbox::MaxRows / N;
  // A single saved FC1 wave is too small to justify starting a refresh.
  constexpr int IncrementalGain = 6;
  const int lane = threadIdx.x;
  auto waves = [](int tiles) { return splitWaveCost<KernelParams>(tiles); };
  const WaveLoad donor(source), first(__shfl_sync(0xffffffff, other, light));
  int bestWaves = waves(donor.tiles);
  int best = bestWaves + donor.cost;
  int firstTake = 0;
  helpers = 0;
  split = 0;

  // For a fixed total donation, assign successive tiles to the cheaper
  // next helper slot. These are monotone cost streams, so merging them
  // minimizes the helper peak. Stop when it overtakes the falling owner.
  auto search = [&](bool two, int peer, WaveLoad second) {
    int a = 0, b = 0;
    const int limit = min(donor.available, donor.tiles - first.tiles - 1);
    const int waveCeiling = bestWaves;
    const int ceiling = best - (two ? IncrementalGain : SplitMinGain);
#pragma unroll 1
    for (int count = 1; count <= limit; ++count) {
      const int ca = a < Capacity ? waves(first.tiles + a + 1) + first.cost + (a + 1) * TileCost : INT_MAX;
      const int cb = two && b < Capacity ? waves(second.tiles + b + 1) + second.cost + (b + 1) * TileCost : INT_MAX;
      if (min(ca, cb) == INT_MAX) break;
      a += ca <= cb;
      b += cb < ca;
      const int receiver = min(ca, cb) + SplitExtraExpert;
      const int owner =
          waves(donor.tiles - count) + donor.cost - count * TileCost + SplitRefresh + int(two) * SplitExtraHelper;
      const int peak = max(owner, receiver);
      const int peakTiles = max(donor.tiles - count, max(first.tiles + a, two ? second.tiles + b : 0));
      const int peakWaves = waves(peakTiles);
      if ((!two || (a && b)) && peakWaves < waveCeiling && peak <= ceiling && peak < best) {
        helpers = (1u << light) | (two ? 1u << peer : 0u);
        split = count;
        firstTake = a;
        best = peak;
        bestWaves = peakWaves;
      }
      if (owner <= receiver) break;
    }
  };
  search(false, light, first);
  if (KernelParams::PackedRoutes || params.config.maxTokens == WaveSplitMaxTokens)
    pairs = __reduce_max_sync(0xffffffff, split ? lane + 1 : 0);
  if (params.config.maxTokens == WaveSplitMaxTokens) {
    // Reserve both ends of the sorted list before offering a second
    // distinct helper. Accept only a further reduction in peak waves.
    const int index = pairs + lane;
    const int peer = __shfl_sync(0xffffffff, light, index & 31);
    const WaveLoad second(__shfl_sync(0xffffffff, other, peer));
    if (split && index < 32 - pairs) search(true, peer, second);
  }
  return firstTake;
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE uint32_t packSplitLoad(int hottest, int cost, int live) {
  using Policy = SelectTokenTilePolicy<KernelParams>;
  if constexpr (KernelParams::WaveSplit) {
    const int available = max(0, Policy::numTiles(hottest >> 5) - 1);
    return (uint32_t(live) << 23) | (uint32_t(cost) << 9) | available;
  }
  return (uint32_t(cost) << 16) | min(hottest >> 5, 65535);
}

// Rank by estimated tile work with rank as the unique tie breaker. Order is per
// physical rank; the other fields describe the lane's heavy/light pairing.
struct SplitGroup {
  int order, light, owner, load;
  unsigned helpers;
  int split, firstTake, pairs;
};

template <class KernelParams>
MSCCLPP_DEVICE_INLINE SplitGroup rankSplitGroups(const KernelParams& params, int* sortedRanks, uint32_t other) {
  using Policy = SelectTokenTilePolicy<KernelParams>;
  static_assert(!Policy::HasUniformFullTiles && Policy::MaxTokensPerTile >= 192);
  constexpr int TileCost = Policy::MaxTokensPerTile / 16 + 4;
  const int lane = threadIdx.x;
  const int key = int(other >> (KernelParams::WaveSplit ? 9 : 16)) * 32 + lane;
  int order = 0;
#pragma unroll
  for (int i = 0; i < 32; ++i) order += key > __shfl_sync(0xffffffff, key, i);
  constexpr int N = Policy::MaxTokensPerTile;
  constexpr int Capacity = SplitInbox::MaxRows / N;
  constexpr int MinTiles = Policy::TileN == 256 ? 5 : 3;
  constexpr int PeakMargin = Policy::TileN == 256 ? TileCost : 0;
  auto gapTiles = [](int diff) { return min((diff + TileCost - 1) / TileCost, 2 * Capacity); };
  // Segment bounds are dead after collection (rebuilt on a cache overflow).
  sortedRanks[order] = lane;
  __syncwarp();
  const int light = sortedRanks[lane];
  const int owner = __shfl_sync(0xffffffff, light, 31 - lane);
  const uint32_t source = __shfl_sync(0xffffffff, other, owner);
  const int load = int(source >> 16);
  const int lightLoad = __shfl_sync(0xffffffff, int(other >> 16), light);
  const int gap = load - lightLoad;
  const int limit = int(source & 65535) / N - 1;
  const int pair = min(min((gap + TileCost) / (2 * TileCost), Capacity), limit);
  // Lane i owns the i-th heaviest rank and its original half-gap split.
  unsigned helpers = pair >= MinTiles ? 1u << light : 0;
  int split = pair;
  int firstTake = 0, pairs = 0;
  if constexpr (KernelParams::WaveSplit) {
    firstTake = planWaveSplit(params, source, other, light, helpers, split, pairs);
  } else {
    if constexpr (KernelParams::PackedRoutes) {
      // Warp 0 needs all assignments to price the incumbent. Invert the
      // primary picks in the dead sort scratch before assigning extra helpers.
      __syncwarp();
      sortedRanks[light] = helpers ? lane : -1;
      __syncwarp();
    }
    const int target = __reduce_add_sync(0xffffffff, int(other >> 16)) / 32 + PeakMargin;
    int next = __reduce_max_sync(0xffffffff, helpers ? lane + 1 : 0);
    const int stop = 32 - next;  // never offer any donor as a helper
    bool active = helpers && load - split * TileCost > target;
    // With ceil-rounded gaps g_i, moving at most g_i - s tiles to each
    // helper puts every load strictly below load - (s-1)*TileCost. A gain
    // of one in s thus improves the previous group peak. Solve for the
    // largest s satisfying (h+1)*s <= sum(g_i). Since s grows from the
    // half-gap split, clamping g_i to twice Capacity bounds each inbox.
    int sum = gapTiles(gap);
#pragma unroll
    for (int h = 2; h <= Control::MaxHelpers; ++h) {
      const unsigned eligible = __ballot_sync(0xffffffff, active);
      if (!eligible) break;
      // Alternate priority so the same donor does not always get first pick.
      const int ordinal = __popc(eligible & ((1u << lane) - 1));
      const int index = next + (h % 2 ? ordinal : __popc(eligible) - 1 - ordinal);
      next += __popc(eligible);
      const int candidate = __shfl_sync(0xffffffff, light, index & 31);
      const int diff = load - __shfl_sync(0xffffffff, lightLoad, index & 31);
      const int g = gapTiles(diff);
      sum += g;
      const int trial = min(limit, sum / (h + 1));
      active = active && index < stop && trial > split && g > trial;
      if (active) {
        helpers |= 1u << candidate;
        if constexpr (KernelParams::PackedRoutes) sortedRanks[candidate] = lane;
        split = trial;
      }
      active = active && load - split * TileCost > target;
    }
  }
  return {order, light, owner, load, helpers, split, firstTake, pairs};
}

MSCCLPP_DEVICE_INLINE void prepareReplica(Control* control, int expert, unsigned mask) {
  const bool donor = mask != 0;
  // A completed shadow covers exactly the preceding epoch's helper set.
  const uint64_t current = control->epoch;
  const bool valid = donor && current > 1 && control->shadowEpoch == current - 1 && control->donateExpert == expert;
  control->fullMask = mask & ~(valid ? control->helperMask : 0u);
  control->helperMask = mask;
  control->shadowEpoch = 0;
  control->copyWarpsDone[0] = 0;
  control->copyWarpsDone[1] = 0;
  control->donateExpert = donor ? expert : -1;
}

// Rank by estimated tile work with rank as the unique tie breaker. All
// participants derive the same groups from the 32 current-epoch packets.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE void planExpertSplit(const KernelParams& params, int* sortedRanks) {
  using Policy = SelectTokenTilePolicy<KernelParams>;
  // Even if all 327680 routes land here, cost fits in 16 bits. Saturating the
  // count cannot clip a feasible donation (at most six 8192-row inboxes).
  constexpr int TileCost = Policy::MaxTokensPerTile / 16 + 4;
  const auto& w = params.workspace;
  const int lane = threadIdx.x;
  const int rank = params.config.rank;
  const int rows = lane < 4 ? w.routingCountsPerExpert[lane] : 0;
  const int hottest = __reduce_max_sync(0xffffffff, (rows << 5) | lane);
  const int cost = __reduce_add_sync(0xffffffff, (rows + 15) / 16 + 4 * Policy::numTiles(rows));
  const int live = KernelParams::WaveSplit ? __reduce_add_sync(0xffffffff, Policy::numTiles(rows)) : 0;
  const uint32_t summary = packSplitLoad<KernelParams>(hottest, cost, live);
  if (lane != rank) {
    auto* dest = peerAt<SplitInbox>(params, lane, params.symmetric.splitInbox);
    hal::storeRelease<uint32_t, scopeSystem>(dest->loads + rank, summary + 1);
  }
  auto* inbox = at<SplitInbox>(params.local, params.symmetric.splitInbox);
  const uint32_t other = lane == rank ? summary : consumeSplitWord(inbox->loads + lane);
  const auto [order, light, owner, load, helpers, split, firstTake, pairs] =
      rankSplitGroups(params, sortedRanks, other);
  constexpr int N = Policy::MaxTokensPerTile;
  constexpr int Capacity = SplitInbox::MaxRows / N;
  auto gapTiles = [](int diff) { return min((diff + TileCost - 1) / TileCost, 2 * Capacity); };

  // Select this rank's group. Revert to one lane per physical rank to
  // compute the same suffix intervals at both ends of each transfer.
  const unsigned found = __ballot_sync(0xffffffff, helpers && (owner == rank || (helpers & (1u << rank))));
  const int group = max(0, __ffs(found) - 1);
  const int donorRank = __shfl_sync(0xffffffff, owner, group);
  const int donorLoad = __shfl_sync(0xffffffff, load, group);
  const int tiles = __shfl_sync(0xffffffff, split, group);
  unsigned mask = __shfl_sync(0xffffffff, helpers, group);
  if (!found) mask = 0;
  const bool donor = mask && donorRank == rank;
  int take = (mask & (1u << lane)) ? tiles : 0;
  int end = take;
  if constexpr (KernelParams::WaveSplit) {
    const int first = __shfl_sync(0xffffffff, light, group);
    const int count = __shfl_sync(0xffffffff, firstTake, group);
    take = take ? (lane == first ? count : tiles - count) : 0;
    end = warpInclusivePrefixSum(take, lane);
  } else if (__popc(mask) > 1) {
    const int g = gapTiles(donorLoad - int(other >> 16));
    const int space = take ? g - tiles : 0;
    // Remove rounding slack from the most loaded helpers first. There
    // can be more excess at the owner limit; clip that in the prefix.
    const int slack = __reduce_add_sync(0xffffffff, space) - tiles;
    const int peakKey = (int(other >> 16) + space * TileCost) * 32 + lane;
    int heavier = 0;
#pragma unroll 1
    for (unsigned peers = mask; peers; peers &= peers - 1)
      heavier += __shfl_sync(0xffffffff, peakKey, __ffs(peers) - 1) > peakKey;
    take = max(0, space - int(heavier < slack));
    const int prefix = warpInclusivePrefixSum(take, lane);
    end = min(prefix, tiles);
    take = end - min(prefix - take, tiles);
    mask = __ballot_sync(0xffffffff, take > 0);
  }
  const int received = __shfl_sync(0xffffffff, take, rank);
  if (donor) {
    if (take) {
      const int slot = __popc(mask & ((1u << lane) - 1));
      w.control->helperStart[slot] = ((end - take) * N << 5) | lane;
    }
    if (lane >= __popc(mask) && lane < Control::MaxHelpers) w.control->helperStart[lane] = 0;
  }
  if (lane == 0) {
    const int expert = hottest & 31;
    prepareReplica(w.control, expert, donor ? mask : 0u);
    if (donor) w.routingCountsPerExpert[expert] -= tiles * N;
    w.routingCountsPerExpert[4] = received * N;
  }
}

// A packed receiver has all 32 summaries after the histogram barrier. Each
// CTA can apply the plan locally without publishing and re-reading it through
// the grid. Only CTA 0 publishes the persistent replica state for GEMM.
struct alignas(16) PackedSplitPlan {
  int rows[5];
  int donateExpert;
  unsigned helperStart[Control::MaxHelpers];
};

// One lane per physical recipient. An empty receipt does not use owner.
struct SplitReceipt {
  int owner, tiles;
};

// Resolve *all* half-gap groups before scoring their peak. The masks are
// disjoint, so each group can remove rounding slack independently.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE SplitReceipt halfGapReceipt(int group, int cost, int owner, int load, int split,
                                                  unsigned helpers) {
  using Policy = SelectTokenTilePolicy<KernelParams>;
  constexpr int N = Policy::MaxTokensPerTile;
  constexpr int Capacity = SplitInbox::MaxRows / N;
  constexpr int TileCost = N / 16 + 4;
  const int lane = threadIdx.x;
  const int from = __shfl_sync(0xffffffff, owner, group & 31);
  const int donorCost = __shfl_sync(0xffffffff, load, group & 31);
  const int total = __shfl_sync(0xffffffff, split, group & 31);
  const unsigned mask = __shfl_sync(0xffffffff, helpers, group & 31);
  if (group < 0) return {0, 0};
  if (__popc(mask) == 1) return {from, total};

  const int space = min((donorCost - cost + TileCost - 1) / TileCost, 2 * Capacity) - total;
  const int slack = __reduce_add_sync(mask, space) - total;
  // Put space below the rank tie-breaker to get both the comparison and
  // the clipped prefix from one shuffle per peer.
  static_assert(2 * Capacity < 128);
  const int peakKey = (((cost + space * TileCost) * 32 + lane) << 7) | space;
  int heavier = 0, before = 0;
#pragma unroll 1
  for (unsigned peers = mask; peers; peers &= peers - 1) {
    const int peer = __ffs(peers) - 1;
    const int other = __shfl_sync(mask, peakKey, peer);
    heavier += other > peakKey;
    before += peer < lane ? (other & 127) - 1 : 0;
  }
  // At the owner limit slack can exceed the helper count. Then *all*
  // helpers lose one tile before clipping the suffix in physical rank order.
  int take = space - int(heavier < slack);
  if (slack > __popc(mask)) take = min(take, max(0, total - before));
  return {from, take};
}

// On packed launches warp 0 scores the incumbent while warp 1 searches
// the two ceilings. All lanes index physical ranks.
constexpr int SplitCeilings = 2;
constexpr int SplitPlannerThreads = 2 * WARP_SIZE;

struct SplitIncumbent {
  int hottest, peak;
  SplitReceipt receipt;
};

struct SplitCandidate {
  int ownerBound;
  int peak;                 // INT_MAX if infeasible
  int receipts[WARP_SIZE];  // tiles << 5 | owner
};

// Moving N rows changes ceil(rows/16) by exactly N/16 and the tile
// count by one, even when the remaining local tiles are rebalanced.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE int splitPrice(int live, int cost, int delta, int fanout) {
  constexpr int TileCost = SelectTokenTilePolicy<KernelParams>::MaxTokensPerTile / 16 + 4;
  const int waves = splitWaveCost<KernelParams>(live + delta);
  const int refresh = fanout ? SplitRefresh + (fanout - 1) * SplitExtraHelper : 0;
  return cost + delta * TileCost + waves + refresh + (delta > 0 ? SplitExtraExpert : 0);
}

// Use only replicated statistics: occupancy and the state of a shadow are rank-local.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE int splitCeilingGap(int live, int cost) {
  constexpr int N = SelectTokenTilePolicy<KernelParams>::MaxTokensPerTile;
  static_assert(N % 16 == 0);
  constexpr int RowTile = N / 16, RowMargin = 10;  // in groups of 16 live rows
  const int first = (__reduce_add_sync(0xffffffff, live) + 31) / 32;
  // A rank with little padding can be expensive even one tile below the
  // ceiling. Bound rounded live rows as well, relaxing both limits by N
  // rows per step. Positive gaps are requests, negative gaps are offers.
  const int rows = cost - 4 * live;
  const int rowLimit = (__reduce_add_sync(0xffffffff, rows) + 31) / 32 + RowMargin;
  const int diff = rows - rowLimit;
  const int rowGap = (diff > 0 ? diff + RowTile - 1 : diff) / RowTile;
  return max(live - first, rowGap);
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE int evaluateSplitCeiling(int live, int cost, int available, int gap, int step, int limit,
                                               SplitCandidate& result) {
  constexpr int Capacity = SplitInbox::MaxRows / SelectTokenTilePolicy<KernelParams>::MaxTokensPerTile;
  const int lane = threadIdx.x % WARP_SIZE;
  // Pack [tiles | 16-bit cost | 5-bit rank]. Even six full inboxes fit.
  constexpr int Shift = 21;
  static_assert(Control::MaxHelpers * Capacity <= (INT_MAX >> Shift));
  const int key = (cost << 5) | lane;
  const int excess = max(0, gap - step);
  const int room = min(Capacity, max(0, step - gap));
  // Keep the bound even on infeasible trials: warp 0 tests it before feasibility.
  const int bound = __reduce_max_sync(0xffffffff, splitPrice<KernelParams>(live, cost, -excess, 0));
  const bool over = __any_sync(0xffffffff, excess > min(available, Control::MaxHelpers * Capacity));
  const int spare = __reduce_add_sync(0xffffffff, room - excess);
  int peak = INT_MAX;
  SplitReceipt trial{0, 0};
  if (bound < limit && !over && spare >= 0) {
    int demand = (excess << Shift) | key;
    // Among equally large slots, prefer the lightest current load.
    int offer = room ? (room << Shift) | ((1 << Shift) - 1 - key) : 0;
    int fanout = 0;
    // Match the largest residual request with the largest remaining slot.
    // A slot is retired even on a partial fill: it has only one replica.
    // Check for termination once per group. There can be at most 31 real
    // moves. Once either side runs out, all subsequent moves are zero.
    constexpr int Group = 4;
#pragma unroll 1
    for (int i = 0; i < 31; i += Group) {
      int move;
#pragma unroll
      for (int j = 0; j < Group; ++j) {
        const int high = __reduce_max_sync(0xffffffff, demand);
        const int low = __reduce_max_sync(0xffffffff, offer);
        // Leave the amount in the high bits on the demand recurrence.
        move = min(high, low) & -(1 << Shift);
        const bool gives = demand == high;
        const bool takes = offer == low;
        demand -= gives ? move : 0;
        offer = takes ? 0 : offer;
        fanout += gives && move != 0;
        if (takes && move) trial = {high & 31, move >> Shift};
      }
      if (!move) break;
    }
    if (!__any_sync(0xffffffff, (demand >> Shift) || fanout > Control::MaxHelpers)) {
      peak = __reduce_max_sync(0xffffffff, splitPrice<KernelParams>(live, cost, trial.tiles - excess, fanout));
    }
  }
  result.receipts[lane] = (trial.tiles << 5) | trial.owner;
  if (lane == 0) {
    result.ownerBound = bound;
    result.peak = peak;
  }
  return peak;
}

MSCCLPP_DEVICE_INLINE SplitReceipt chooseSplit(int peak, SplitReceipt best, const SplitCandidate* trials) {
  // No rank can send more at a higher ceiling. Replay the original pruning
  // and strict improvements in ceiling order, irrespective of warp timing.
  bool searching = true;
#pragma unroll
  for (int step = 0; step < SplitCeilings; ++step) {
    const auto& trial = trials[step];
    const int packed = trial.receipts[threadIdx.x];
    searching &= trial.ownerBound < peak;
    if (searching && trial.peak < peak) {
      peak = trial.peak;
      best = {packed & 31, packed >> 5};
    }
  }
  return best;
}

// Warp 0 computes the incumbent, warp 1 the two alternatives. Both read
// the completed histogram in physical rank order (undo the local rank XOR).
template <class KernelParams>
MSCCLPP_DEVICE_INLINE SplitIncumbent evaluatePackedSplit(const KernelParams& params, int* sortedRanks,
                                                         PackedSplitPlan& local, SplitCandidate* trials) {
  using Policy = SelectTokenTilePolicy<KernelParams>;
  const auto& w = params.workspace;
  const int lane = threadIdx.x % WARP_SIZE;
  const int rank = params.config.rank;
  const auto r = reinterpret_cast<const mscclpp::i32x4*>(w.routingCountsPerExpert)[lane ^ rank];
  const int a = Policy::numTiles(r[0]), b = Policy::numTiles(r[1]);
  const int c = Policy::numTiles(r[2]), d = Policy::numTiles(r[3]);
  const int live = a + b + c + d;
  const int cost = (r[0] + 15) / 16 + (r[1] + 15) / 16 + (r[2] + 15) / 16 + (r[3] + 15) / 16 + 4 * live;
  if (threadIdx.x >= WARP_SIZE) {
    const int available = max(0, max(max(a, b), max(c, d)) - 1);
    const int gap = splitCeilingGap<KernelParams>(live, cost);
    // The threshold at the second ceiling can never exceed the first peak.
    int limit = INT_MAX;
#pragma unroll 1
    for (int step = 0; step < SplitCeilings; ++step) {
      limit = evaluateSplitCeiling<KernelParams>(live, cost, available, gap, step, limit, trials[step]);
    }
    return {};
  }
  // Only warp 0 modifies the local placement plan. The sort's warp sync
  // also publishes these physical counts to lane zero.
  if (lane == rank) *reinterpret_cast<mscclpp::i32x4*>(local.rows) = r;
  const int hot = max(max(r[0] << 5, (r[1] << 5) | 1), max((r[2] << 5) | 2, (r[3] << 5) | 3));
  const uint32_t other = packSplitLoad<KernelParams>(hot, cost, live);
  const int hottest = __shfl_sync(0xffffffff, hot, rank);
  const auto [order, light, owner, load, helpers, split, firstTake, pairs] =
      rankSplitGroups(params, sortedRanks, other);
  SplitReceipt receipt;
  if constexpr (KernelParams::WaveSplit) {
    // Primary and optional second helpers occupy consecutive bands in
    // ascending load order. A second pick never drops a primary pick.
    const int group = order < pairs ? order : order - pairs;
    const int from = __shfl_sync(0xffffffff, owner, group);
    const int total = __shfl_sync(0xffffffff, split, group);
    const int count = __shfl_sync(0xffffffff, firstTake, group);
    receipt = {from, order < pairs ? count : total - count};
  } else {
    __syncwarp();
    receipt = halfGapReceipt<KernelParams>(sortedRanks[lane], int(other >> 16), owner, load, split, helpers);
  }
  const int sent = __shfl_sync(0xffffffff, split, 31 - order);
  const unsigned helpersByRank = __shfl_sync(0xffffffff, helpers, 31 - order);
  const unsigned recipients = helpersByRank & __ballot_sync(0xffffffff, receipt.tiles != 0);
  const int delta = receipt.tiles - (recipients ? sent : 0);
  int peak = __reduce_max_sync(0xffffffff, splitPrice<KernelParams>(live, cost, delta, __popc(recipients)));
  // Apply the short-batch margin only to the incumbent, not between trials.
  if constexpr (KernelParams::WaveSplit) peak -= SplitMinGain - 1;
  return {hottest, peak, receipt};
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void planPackedExpertSplit(const KernelParams& params, int* sortedRanks, PackedSplitPlan& local,
                                                 SplitCandidate* trials) {
  SplitIncumbent incumbent{};
  if (threadIdx.x < SplitPlannerThreads) incumbent = evaluatePackedSplit(params, sortedRanks, local, trials);
  __syncthreads();
  if (threadIdx.x >= WARP_SIZE) return;
  const SplitReceipt receipt = chooseSplit(incumbent.peak, incumbent.receipt, trials);
  constexpr int N = SelectTokenTilePolicy<KernelParams>::MaxTokensPerTile;
  const auto& w = params.workspace;
  const int lane = threadIdx.x;
  const int rank = params.config.rank;
  // Every helper has one receipt. Compact this owner's receipts in
  // physical rank order to form a disjoint, exactly covering suffix.
  const int received = __shfl_sync(0xffffffff, receipt.tiles, rank);
  const int take = receipt.owner == rank ? receipt.tiles : 0;
  const unsigned mask = __ballot_sync(0xffffffff, take > 0);
  const int end = warpInclusivePrefixSum(take, lane);
  const int tiles = __shfl_sync(0xffffffff, end, 31);
  const bool donor = mask != 0;
  if (donor) {
    auto* starts = local.helperStart;
    if (take) {
      const int slot = __popc(mask & ((1u << lane) - 1));
      starts[slot] = ((end - take) * N << 5) | lane;
    }
    if (lane >= __popc(mask) && lane < Control::MaxHelpers) starts[lane] = 0;
  }
  if (lane == 0) {
    const int expert = incumbent.hottest & 31;
    auto* counts = local.rows;
    if (donor) counts[expert] -= tiles * N;
    counts[4] = received * N;
    local.donateExpert = donor ? expert : -1;
    if (blockIdx.x == 0) prepareReplica(w.control, expert, mask);
  }
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_SPLIT_CUH_
