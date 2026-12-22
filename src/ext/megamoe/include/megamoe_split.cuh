// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_SPLIT_CUH_
#define MSCCLPP_EXT_MEGAMOE_SPLIT_CUH_

#include <climits>

#include "megamoe_device.cuh"

namespace mscclpp::megamoe {

// One producer and one consumer per word, joined before another launch. Zero
// means empty, including after arbitrarily long gaps between helper assignments.
// Both the summary and global route ID have room for a +1 encoding.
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
  auto reset = [&](void* base, size_t offset, int count) {
    auto* packets = at<mscclpp::LL8Packet>(base, offset);
    for (int i = blockIdx.x * KernelParams::ThreadCount + threadIdx.x; i < count;
         i += gridDim.x * KernelParams::ThreadCount)
      packets[i].write(0, uint32_t(epoch - 1));
  };
  reset(params.local, params.symmetric.routingHeaders, params.config.worldSize * numRouteChunks(routes));
  reset(params.local, params.symmetric.routingPackets, params.config.worldSize * routes);
  if (params.net.nNet)
    reset(params.net.base, params.net.layout.weights, (params.config.worldSize - params.net.rackSize) * routes);
  auto* state = &params.workspace.control->residentGridSyncState;
  hal::syncResidentGrid(state, gridDim.x);
  if (blockIdx.x == 0 && threadIdx.x < params.config.worldSize && threadIdx.x != params.config.rank &&
      !params.net.isNet(threadIdx.x))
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

template <class KernelParams>
MSCCLPP_DEVICE_INLINE int planWaveSplit(const KernelParams& params, uint32_t source, uint32_t other, int light,
                                        unsigned& helpers, int& split) {
  using Policy = SelectTokenTilePolicy<KernelParams>;
  constexpr int N = Policy::MaxTokensPerTile;
  constexpr int TileCost = N / 16 + 4;
  constexpr int Capacity = SplitInbox::MaxRows / N;
  constexpr int Fc1Cost = 16, Fc2Cost = 24;
  // A single saved FC1 wave is too small to justify starting a refresh.
  // A second helper reuses the donor's comparison of the same shadow.
  constexpr int Refresh = 9, ExtraExpert = 12, MinGain = 24, IncrementalGain = 6;
  const int lane = threadIdx.x;
  // Use a common estimate (116 resident CTAs), not rank-local occupancy:
  // the collective need not launch equal grids. This only affects the cost model.
  constexpr int clusters = 116 / KernelParams::Tiles::ClusterSize;
  auto waves = [&](int tiles) {
    constexpr int Fc1 = 2 * 6656 / KernelParams::Tiles::M;
    constexpr int Fc2 = 4096 / KernelParams::Tiles::M;
    return Fc1Cost * ((tiles * Fc1 + clusters - 1) / clusters) + Fc2Cost * ((tiles * Fc2 + clusters - 1) / clusters);
  };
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
    const int ceiling = best - (two ? IncrementalGain : MinGain);
#pragma unroll 1
    for (int count = 1; count <= limit; ++count) {
      const int ca = a < Capacity ? waves(first.tiles + a + 1) + first.cost + (a + 1) * TileCost : INT_MAX;
      const int cb = two && b < Capacity ? waves(second.tiles + b + 1) + second.cost + (b + 1) * TileCost : INT_MAX;
      if (min(ca, cb) == INT_MAX) break;
      a += ca <= cb;
      b += cb < ca;
      const int receiver = min(ca, cb) + ExtraExpert;
      const int owner = waves(donor.tiles - count) + donor.cost - count * TileCost + Refresh + int(two) * 2;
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
  if (params.config.maxTokens == WaveSplitMaxTokens) {
    // Reserve both ends of the sorted list before offering a second
    // distinct helper. Accept only a further reduction in peak waves.
    const int pairs = __reduce_max_sync(0xffffffff, split ? lane + 1 : 0);
    const int index = pairs + lane;
    const int peer = __shfl_sync(0xffffffff, light, index & 31);
    const WaveLoad second(__shfl_sync(0xffffffff, other, peer));
    if (split && index < 32 - pairs) search(true, peer, second);
  }
  return firstTake;
}

// Rank by estimated tile work with rank as the unique tie breaker. All
// participants derive the same groups from the 32 current-epoch packets.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE void planExpertSplit(const KernelParams& params, int* sortedRanks) {
  using Policy = SelectTokenTilePolicy<KernelParams>;
  static_assert(!Policy::HasUniformFullTiles && Policy::MaxTokensPerTile >= 192);
  // Even if all 327680 routes land here, cost fits in 16 bits. Saturating the
  // count cannot clip a feasible donation (at most six 8192-row inboxes).
  constexpr int TileCost = Policy::MaxTokensPerTile / 16 + 4;
  const auto& w = params.workspace;
  const int lane = threadIdx.x;
  const int rank = params.config.rank;
  const int rows = lane < 4 ? w.routingCountsPerExpert[lane] : 0;
  const int hottest = __reduce_max_sync(0xffffffff, (rows << 5) | lane);
  const int cost = __reduce_add_sync(0xffffffff, (rows + 15) / 16 + 4 * Policy::numTiles(rows));
  uint32_t summary = (uint32_t(cost) << 16) | min(hottest >> 5, 65535);
  if constexpr (KernelParams::WaveSplit) {
    const unsigned live = __reduce_add_sync(0xffffffff, Policy::numTiles(rows));
    const int available = max(0, Policy::numTiles(hottest >> 5) - 1);
    summary = (live << 23) | (uint32_t(cost) << 9) | available;
  }
  if (lane != rank) {
    auto* dest = peerAt<SplitInbox>(params, lane, params.symmetric.splitInbox);
    hal::storeRelease<uint32_t, scopeSystem>(dest->loads + rank, summary + 1);
  }
  auto* inbox = at<SplitInbox>(params.local, params.symmetric.splitInbox);
  const uint32_t other = lane == rank ? summary : consumeSplitWord(inbox->loads + lane);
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
  int firstTake = 0;
  if constexpr (KernelParams::WaveSplit) {
    firstTake = planWaveSplit(params, source, other, light, helpers, split);
  } else {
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
        split = trial;
      }
      active = active && load - split * TileCost > target;
    }
  }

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
    // A completed shadow covers exactly the preceding epoch's helper set.
    const uint64_t current = w.control->epoch;
    const bool valid =
        donor && current > 1 && w.control->shadowEpoch == current - 1 && w.control->donateExpert == expert;
    w.control->fullMask = mask & ~(valid ? w.control->helperMask : 0u);
    w.control->helperMask = donor ? mask : 0u;
    w.control->shadowEpoch = 0;
    w.control->copyWarpsDone[0] = 0;
    w.control->copyWarpsDone[1] = 0;
    w.control->donateExpert = donor ? expert : -1;
    if (donor) w.routingCountsPerExpert[expert] -= tiles * N;
    w.routingCountsPerExpert[4] = received * N;
  }
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_SPLIT_CUH_
