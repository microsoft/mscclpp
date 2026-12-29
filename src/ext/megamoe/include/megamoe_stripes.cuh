// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_STRIPES_CUH_
#define MSCCLPP_EXT_MEGAMOE_STRIPES_CUH_

#include "megamoe_routing.cuh"

namespace mscclpp::megamoe {

// Each CTA derives the same assignment. An owner keeps a prefix of its hot expert.
// A helper independently selects its interval in that expert's global route order.
struct StripePlan {
  int totals[128];
  int placed[5];
  int borrowedExpert;
  int borrowedBegin;
};

// One lane per physical rank. One expert can have up to two helpers. Pull the
// same [0, kept), [kept, cut), [cut, rows) partition at both ends.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE void finishStripePlan(const KernelParams& params, StripePlan& plan, int hot, unsigned helpers,
                                            int kept, int first, int cut) {
  const int rank = params.config.rank, lane = threadIdx.x;
  const unsigned found = __ballot_sync(0xffffffff, helpers & (1u << rank));
  const int owner = max(0, __ffs(found) - 1);
  const int expert = __shfl_sync(0xffffffff, hot, owner);
  const int begin = __shfl_sync(0xffffffff, kept, owner);
  const int middle = __shfl_sync(0xffffffff, cut, owner);
  const bool takeFirst = __shfl_sync(0xffffffff, first, owner) == rank;
  if (lane == rank) {
#pragma unroll
    for (int e = 0; e < 4; ++e) plan.placed[e] = helpers && e == (hot & 3) ? kept : plan.totals[4 * rank + e];
    plan.borrowedExpert = found ? 4 * owner + (expert & 3) : -1;
    plan.borrowedBegin = found ? (takeFirst ? begin : middle) : 0;
    plan.placed[4] = found ? (takeFirst ? middle : (expert >> 2)) - plan.borrowedBegin : 0;
    if (blockIdx.x == 0) prepareReplica(params.workspace.control, hot & 3, helpers);
  }
}

// Capacity 40: one lane per physical rank. Price the sequential schedule on a common
// 60-cluster grid, never local occupancy. The last cluster in the rotation gets both
// ceil(total/clusters) tasks and ceil(FC2/clusters) of the more expensive FC2 tasks.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE void planChunkSplit(const KernelParams& params, int* sorted, StripePlan& plan) {
  using Policy = SelectTokenTilePolicy<KernelParams>;
  constexpr int Chunk = KernelParams::Collective::EpilogueTokens;
  constexpr int N = Policy::MaxTokensPerTile, Full = N / Chunk;
  static_assert(KernelParams::StripedRoutes && !KernelParams::WaveSplit && N == 192 && Chunk == 32 &&
                N <= SplitInbox::MaxRows && Control::MaxHelpers >= 2);
  constexpr int Clusters = 120 / KernelParams::Tiles::ClusterSize;
  constexpr int Fc1 = 2 * 6656 / KernelParams::Tiles::M, Fc2 = 4096 / KernelParams::Tiles::M;
  constexpr int ChunkCost = 2, Refresh = 18, ExtraExpert = 6, SecondCost = 2, MinGain = 12;
  static_assert(decltype(params.config)::maxTokens == 40 && Clusters == 60 && Fc1 == 52 && Fc2 == 16);
  const int lane = threadIdx.x;
  int hottest = 0, tiles = 0, chunks = 0, live = 0;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int n = plan.totals[4 * lane + e];
    hottest = max(hottest, (n << 2) | e);
    tiles += Policy::numTiles(n);
    chunks += (n + Chunk - 1) / Chunk;
    live += n;
  }
  auto cost = [&](int t) {
    const int total = (t * (Fc1 + Fc2) + Clusters - 1) / Clusters;
    const int fc2 = (t * Fc2 + Clusters - 1) / Clusters;
    return 16 * total + 8 * fc2 + ChunkCost * chunks;
  };
  // The i-th heaviest rank may use the 2i-th and (2i+1)-th lightest ranks.
  // Reserve disjoint triples. Break cost ties by exact dispatch volume (at
  // most 40 * 32 * 8 rows even with repeats), then by rank.
  const int local = cost(tiles), key = (local << 19) | (live << 5) | lane;
  int heavier = 0;
#pragma unroll
  for (int i = 0; i < 32; ++i) heavier += key < __shfl_sync(0xffffffff, key, i);
  sorted[31 - heavier] = (cost(tiles + 1) + ExtraExpert) * 32 + lane;
  __syncwarp();

  const int rows = hottest >> 2;
  unsigned helpers = 0;
  int first = 0, ownerEnd = 0, firstEnd = 0;
  if (heavier < 32 / 3 && rows > N) {
    const int light = sorted[2 * heavier], next = sorted[2 * heavier + 1];
    first = light & 31;
    const int ca = light >> 5, cb = next >> 5;
    const int hot = (rows + Chunk - 1) / Chunk;
    const int tail = hot - (Policy::numTiles(rows) - 1) * Full;
    // Each helper adds exactly one tile. Moving tail..Full chunks removes one
    // tile at the owner. Round the crossing of the two linear costs to the
    // nearest feasible split. The final interval includes the ragged chunk.
    const int one = cost(tiles - 1) + Refresh;
    const int a = min(Full, max(tail, (one - ca + ChunkCost) / (2 * ChunkCost)));
    const int peak = max(one - ChunkCost * a, ca + ChunkCost * a);
    int best = local - MinGain + 1;
    if (peak < best) {
      best = peak;
      helpers = 1u << first;
      ownerEnd = (hot - a) * Chunk;
      firstEnd = rows;
    }
    if (rows > 2 * N) {
      // For two helpers move one additional tile's worth of chunks. At each
      // total, balance the two receivers, charging only one shadow scan.
      const int two = cost(tiles - 2) + Refresh;
#pragma unroll 1
      for (int move = Full + tail; move <= 2 * Full; ++move) {
        const int x = min(Full, max(move - Full, (cb - ca + (move + 1) * ChunkCost) / (2 * ChunkCost)));
        const int receiver = max(ca + ChunkCost * x, cb + ChunkCost * (move - x));
        const int owner = two - ChunkCost * move;
        const int trial = max(owner, receiver) + SecondCost;
        if (trial < best) {
          best = trial;
          helpers = (1u << first) | (1u << (next & 31));
          ownerEnd = (hot - move) * Chunk;
          firstEnd = ownerEnd + x * Chunk;
        }
        if (owner <= receiver) break;
      }
    }
  }

  finishStripePlan(params, plan, hottest, helpers, ownerEnd, first, firstEnd);
}

// Capacity 80 uses the ordinary wave planner, including its common 116-CTA estimate.
// Invert its heavy/light pair order. At this capacity a donor has at most one helper.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE void planStripeWaves(const KernelParams& params, int* sorted, StripePlan& plan) {
  using Policy = SelectTokenTilePolicy<KernelParams>;
  static_assert(KernelParams::WaveSplit && !KernelParams::PackedRoutes && decltype(params.config)::maxTokens == 80);
  const int lane = threadIdx.x;
  int hottest = 0, cost = 0, tiles = 0;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int n = plan.totals[4 * lane + e];
    hottest = max(hottest, (n << 2) | e);
    cost += (n + 15) / 16;
    tiles += Policy::numTiles(n);
  }
  // packSplitLoad expects the hot count above five expert bits; WaveSplit uses only the count.
  const int rows = hottest >> 2;
  const auto load = packSplitLoad<KernelParams>(rows << 5, cost + 4 * tiles, tiles);
  const auto group = rankSplitGroups(params, sorted, load);
  const int source = 31 - group.order;
  const unsigned helpers = __shfl_sync(0xffffffff, group.helpers, source);
  const int split = __shfl_sync(0xffffffff, group.split, source);
  const int first = __shfl_sync(0xffffffff, group.light, source);
  finishStripePlan(params, plan, hottest, helpers, rows - split * Policy::MaxTokensPerTile, first, rows);
}

// A stripe spans the same logical token band at every source, irrespective of
// ragged counts or grid size. Each group is one packet (four slots) per source.
template <int Capacity>
struct RouteStripes {
  static_assert(Capacity == 40 || Capacity == 80);
  static constexpr int Tokens = Capacity == 40 ? 8 : 4;
  static constexpr int Groups = Tokens * 2;
  static constexpr int Parts = Capacity / Tokens;
  static constexpr bool Tagged = Capacity == 40;
  static_assert(Capacity % Tokens == 0 && Capacity % 5 == 0 && Parts <= WARP_SIZE);
  // A pair of 16-bit counts can be added as one word, even with all IDs identical.
  static_assert(32 * Capacity * 8 < 65536);
  static_assert(Parts * 64 * (Tagged ? sizeof(mscclpp::LL8Packet) : sizeof(uint32_t)) <= sizeof(SplitInbox::routes));

  uint32_t send[Groups];
  uint32_t ids[Groups][33];
  int bins[Groups][128];
  int before[128];
  StripePlan plan;

  // Keep the self slice for epoch-tagged scores. Self IDs occupy a spare
  // quarter of a nonself slice; each incoming source writes just 2*Capacity.
  MSCCLPP_DEVICE_INLINE static int idBase(int src, int dst) {
    return (src == dst ? (src ^ 1) * 8 + 2 : src * 8) * Capacity;
  }

  // Rotate five equal bands per source so a suffix can include short sources too.
  MSCCLPP_DEVICE_INLINE static int token(int logical, int src) {
    return logical / 5 + ((logical + src) % 5) * (Capacity / 5);
  }
};

template <class KernelParams, int Capacity>
MSCCLPP_DEVICE_INLINE void publishStripes(const KernelParams& params, int numTokens, const int32_t* ids,
                                          const float* scores, uint32_t epoch, RouteStripes<Capacity>& s) {
  constexpr int Groups = RouteStripes<Capacity>::Groups;
  const int tid = threadIdx.x, rank = params.config.rank;
  auto* localIds = at<int32_t>(params.local, params.symmetric.topkIds);
  auto* localScores = at<float>(params.local, params.symmetric.topkWeights);
  auto* weights = at<mscclpp::LL8Packet>(params.local, params.symmetric.routingPackets) + rank * 8 * Capacity;
  // Post every owned stripe before polling. Even empty ranks send all padding.
  for (int part = blockIdx.x; part < s.Parts; part += gridDim.x) {
    if (part != blockIdx.x) __syncthreads();
    if (tid < Groups * 4) {
      const int idx = s.token(part * s.Tokens + tid / 8, rank) * 8 + tid % 8;
      int id = -1;
      if (idx < numTokens * 8) {
        id = (ids ? ids : localIds)[idx];
        assert(id >= -1 && id < 128);
        if (ids && ids != localIds) localIds[idx] = id;
      }
      // Never truncate an invalid ID into a live expert.
      uint32_t word = unsigned(id) < 128 ? unsigned(id) : 255u;
      word |= __shfl_down_sync(0xffffffff, word, 1) << 8;
      word |= __shfl_down_sync(0xffffffff, word, 2) << 16;
      if ((tid & 3) == 0) s.send[tid / 4] = word;
    } else if (tid < Groups * 8) {
      const int idx = s.token(part * s.Tokens + tid / 8 - s.Tokens, rank) * 8 + tid % 8;
      if (idx < numTokens * 8) {
        const float score = (scores ? scores : localScores)[idx];
        if (scores && scores != localScores) localScores[idx] = score;
        weights[idx].write(mscclpp::bit_cast<uint32_t>(score), epoch);
      }
    }
    __syncthreads();
    if (tid < 32 * Groups) {
      // The odd peer stride permutes all ranks, including self; rotate each stripe's first peer.
      const int peer = (rank + part * 7 + (tid / Groups) * 9) & 31;
      auto* out = peerAt<mscclpp::LL8Packet>(params, peer, params.symmetric.routingPackets);
      out[s.idBase(rank, peer) + part * Groups + tid % Groups].write(s.send[tid % Groups], epoch);
    }
  }
}

// Transpose into one lane per source for placement. Replace each histogram bin
// with its exclusive group prefix. The unused route relay inbox holds stripe totals.
template <bool Publish, class KernelParams, int Capacity>
MSCCLPP_DEVICE_INLINE void histogramStripe(const KernelParams& params, uint32_t epoch, int part, uint32_t* table,
                                           RouteStripes<Capacity>& s) {
  constexpr int Groups = RouteStripes<Capacity>::Groups;
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = tid; i < Groups * 128; i += KernelParams::ThreadCount) s.bins[i / 128][i % 128] = 0;
  __syncthreads();
  if (tid < 32 * Groups) {
    const int src = tid / Groups, group = tid % Groups;
    const auto* in = at<mscclpp::LL8Packet>(params.local, params.symmetric.routingPackets);
    const uint32_t word = in[s.idBase(src, params.config.rank) + part * Groups + group].read(epoch, SpinLimit);
    s.ids[group][src] = word;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int e = (word >> (8 * k)) & 255;
      if (e < 128) hal::atomicAddShared(&s.bins[group][e], 1);
    }
  }
  __syncthreads();
  if (tid < 128) {
    int n = 0;
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
      const int count = s.bins[g][tid];
      s.bins[g][tid] = n;
      n += count;
    }
    if constexpr (Publish) {
      const uint32_t pair = uint32_t(n) | (uint32_t(__shfl_down_sync(0xffffffff, n, 1)) << 16);
      if (!(tid & 1)) {
        const int idx = ((tid / 8) * s.Parts + part) * 4 + (tid % 8) / 2;
        if constexpr (RouteStripes<Capacity>::Tagged)
          reinterpret_cast<mscclpp::LL8Packet*>(table)[idx].write(pair, epoch);
        else
          table[idx] = pair;
      }
    }
  }
}

// One warp for eight experts. Every stripe rewrites every bin, including zeros.
// With five stripes, tagged pairs fit in one warp and need no extra grid barrier.
// With twenty, read one four-word vector per lane after the histogram grid join.
template <int Capacity>
MSCCLPP_DEVICE_INLINE void reduceStripes(const uint32_t* table, int part, uint32_t epoch, RouteStripes<Capacity>& s) {
  const int group = threadIdx.x / 32, lane = threadIdx.x % 32;
  uint32_t total, before;
  if constexpr (RouteStripes<Capacity>::Tagged) {
    constexpr int Packets = RouteStripes<Capacity>::Parts * 4;
    static_assert(Packets <= WARP_SIZE);
    const auto* packets = reinterpret_cast<const mscclpp::LL8Packet*>(table) + group * Packets;
    uint32_t n = lane < Packets ? packets[lane].read(epoch, SpinLimit) : 0;
    uint32_t start = lane < part * 4 ? n : 0;
#pragma unroll
    for (int d = 16; d >= 4; d /= 2) {
      n += __shfl_down_sync(0xffffffff, n, d);
      start += __shfl_down_sync(0xffffffff, start, d);
    }
    total = __shfl_sync(0xffffffff, n, lane / 2);
    before = __shfl_sync(0xffffffff, start, lane / 2);
  } else {
    mscclpp::u32x4 pairs = make_uint4(0, 0, 0, 0);
    if (lane < s.Parts) pairs = reinterpret_cast<const mscclpp::u32x4*>(table)[group * s.Parts + lane];
    total = before = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t n = pairs[j];
      const uint32_t sum = __reduce_add_sync(0xffffffff, n);
      const uint32_t prefix = __reduce_add_sync(0xffffffff, lane < part ? n : 0u);
      if (lane / 2 == j) {
        total = sum;
        before = prefix;
      }
    }
  }
  if (lane < 8) {
    const int e = group * 8 + lane;
    s.plan.totals[e] = (total >> (16 * (lane & 1))) & 65535;
    s.before[e] = (before >> (16 * (lane & 1))) & 65535;
  }
}

// All ranks use the same order: stripe, packet group, permuted source lane, slot.
// A warp visits at most 128 slots, so four byte counters share one inclusive scan.
template <class KernelParams, int Capacity>
MSCCLPP_DEVICE_INLINE void materializeStripe(const KernelParams& params, const RoutingScratch& scratch, int part,
                                             const RouteStripes<Capacity>& s) {
  const int group = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (group >= s.Groups) return;
  // The odd lane stride permutes the 32 sources. Rotate it between groups and stripes.
  const int src = (lane * 9 + group * 7 + part * 13) & 31;
  const int token = s.token(part * s.Tokens + group / 2, src);
  const int borrowed = s.plan.borrowedExpert;
  const uint32_t word = s.ids[group][src];
  unsigned local = 0, helper = 0, selected = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int e = (word >> (8 * k)) & 255;
    const bool own = e / 4 == params.config.rank;
    local += own ? 1u << (8 * (e & 3)) : 0;
    helper += e == borrowed;
    selected |= unsigned(own || e == borrowed) << k;
  }
  unsigned incl = local, inclHelper = helper;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    const unsigned a = __shfl_up_sync(0xffffffff, incl, d);
    const unsigned b = __shfl_up_sync(0xffffffff, inclHelper, d);
    if (lane >= d) {
      incl += a;
      inclHelper += b;
    }
  }
  local = incl - local;
  helper = inclHelper - helper;
  while (selected) {
    const int k = __ffs(selected) - 1;
    selected &= selected - 1;
    const int e = (word >> (8 * k)) & 255;
    const int expert = e == borrowed ? 4 : (e & 3);
    int row = s.before[e] + s.bins[group][e];
    if (expert == 4) {
      row += int(helper++) - s.plan.borrowedBegin;
    } else {
      row += (local >> (8 * expert)) & 255;
      local += 1u << (8 * expert);
    }
    if (unsigned(row) < unsigned(s.plan.placed[expert])) {
      const int slot = (group & 1) * 4 + k;
      params.workspace.routes[routeWriteIdx<KernelParams>(scratch, expert, row)] = Route{src, token, slot, 0};
    }
  }
}

template <class KernelParams>
__device__ void prepareStripedRoutes(const KernelParams& params, int numTokens, const int32_t* ids,
                                     const float* scores) {
  using Stripes = RouteStripes<decltype(params.config)::maxTokens>;
  using Storage = typename KernelParams::SharedStorage;
  static_assert(KernelParams::StripedRoutes && KernelParams::ThreadCount == 512);
  static_assert(sizeof(Stripes) + numRoutingScratchHeaderInts(5, 32) * sizeof(int) <= sizeof(Storage::routing));
  extern __shared__ __align__(1024) char rawSharedStorage[];
  auto& storage = *reinterpret_cast<Storage*>(rawSharedStorage);
  const auto scratch = makeRoutingScratch(storage, 5, 32);
  auto& s = *reinterpret_cast<Stripes*>(scratch.cachedRoutes);
  // This context never relays routes. The aligned inbox table is dense even on empty
  // calls, so a tagged pair from the previous launch cannot match the next low epoch.
  auto* table = at<SplitInbox>(params.local, params.symmetric.splitInbox)->routes;
  const uint64_t epoch = nextRoutingEpoch(params);
  rebaseRouteTags(params, epoch);
  hal::waitProgrammaticLaunchDependency();
  publishStripes(params, numTokens, ids, scores, uint32_t(epoch), s);
  int last = blockIdx.x;
  for (int p = blockIdx.x; p < s.Parts; p += gridDim.x) {
    if (p != blockIdx.x) __syncthreads();
    histogramStripe<true>(params, uint32_t(epoch), p, table, s);
    last = p;
  }
  if constexpr (!Stripes::Tagged) hal::syncResidentGrid(&params.workspace.control->residentGridSyncState, gridDim.x);
  // Revisit earlier stripes only on small grids. Idle CTAs still need the common
  // plan to reset their portion of the tile flags and construct tile metadata.
  for (int p = last;; p -= gridDim.x) {
    if (p != last) {
      __syncthreads();
      histogramStripe<false>(params, uint32_t(epoch), p, table, s);
    }
    reduceStripes(table, p, uint32_t(epoch), s);
    __syncthreads();
    if (p == last) {
      if (threadIdx.x < WARP_SIZE) {
        if constexpr (KernelParams::WaveSplit)
          planStripeWaves(params, scratch.segmentEntryEnds, s.plan);
        else
          planChunkSplit(params, scratch.segmentEntryEnds, s.plan);
        __syncwarp();
        const int tiles = buildTokenTileMetadata(params, &scratch, s.plan.placed);
        if (threadIdx.x == 0) {
          *scratch.numTokenTiles = tiles;
          if (blockIdx.x == 0) params.workspace.control->numTokenTiles = tiles;
        }
      }
      __syncthreads();
      resetReadyFlags(params, *scratch.numTokenTiles);
    }
    if (p < s.Parts) materializeStripe(params, scratch, p, s);
    if (p < gridDim.x) break;
  }
  finalizeRoutingStage(params);
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_STRIPES_CUH_
