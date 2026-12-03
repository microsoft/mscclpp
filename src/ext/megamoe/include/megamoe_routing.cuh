// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_ROUTING_CUH_
#define MSCCLPP_EXT_MEGAMOE_ROUTING_CUH_

#include "megamoe_device.cuh"

namespace mscclpp::megamoe {

// Routing exchange. Each rank splits its own routes into chunks of RouteChunk consecutive routes, and one CTA pass
// handles a chunk with one route per thread. A route whose expert lives on another rank goes only to that owner: the
// chunk packs the owner's routes into LL8 entries at routingPackets[source][chunk * RouteChunk + entry] on the owner,
// then sends every peer one LL8 header {entries} at routingHeaders[source][chunk]. With dynamic token counts, a rank
// also writes its token count to every peer's LL8 tokenCount[source] at launch. Routes of local experts never leave
// the source CTA. Entries, headers, and token counts carry the launch epoch, so owners poll only their own memory.
// A rank's own routingPackets slice instead holds the LL8 weights of its remote routes, which owners read in dispatch.
// Routes owned by another rack travel over the network instead (megamoe_net.hpp); the owner relays them into the same
// LL8 slots, so received-route processing does not distinguish NVLink and network sources.

// Pack a route entry: the owner's local expert and the route's offset in its source chunk.
MSCCLPP_DEVICE_INLINE uint32_t packRouteEntry(int expertIdx, int offset) {
  return uint32_t(expertIdx) << 16 | uint32_t(offset);
}

// Decode a global route index, source * tokensPerRank * topK + the source's route index.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE Route makeRoute(const KernelParams& params, uint32_t route, int nTokens = 0) {
  const int topK = params.config.topK;
  const int tokensPerRank = (params.config.computeOnly && nTokens > 0) ? nTokens : params.config.maxTokens;
  const uint32_t nRoutesPerRank = uint32_t(tokensPerRank) * topK;
  int rank = params.config.worldSize > 1 ? int(route / nRoutesPerRank) : 0;
  int index = int(route - uint32_t(rank) * nRoutesPerRank);
  if ((topK & (topK - 1)) == 0) return Route{rank, index >> (__ffs(topK) - 1), index & (topK - 1), 0.0f};
  return Route{rank, index / topK, index % topK, 0.0f};
}

// Reserve consecutive positions from a shared counter per key, one atomic per group of lanes sharing a key.
// All lanes of the warp must call this; lanes with a negative key receive -1.
MSCCLPP_DEVICE_INLINE int reserveRouteGroup(int* counters, int key, int laneIdx) {
  unsigned int group = __match_any_sync(0xffffffff, key);
  if (key < 0) return -1;
  int leader = __ffs(group) - 1;
  int base = 0;
  if (laneIdx == leader) base = hal::atomicAddShared(counters + key, __popc(group));
  base = __shfl_sync(group, base, leader);
  return base + __popc(group & ((1u << laneIdx) - 1));
}

// Reserve one shared slot per lane in `lanes`, with one atomic per warp. All lanes of the warp must call this.
MSCCLPP_DEVICE_INLINE int reserveWarpSlots(int* counter, unsigned int lanes, int laneIdx) {
  int base = 0;
  if (laneIdx == 0) base = hal::atomicAddShared(counter, __popc(lanes));
  base = __shfl_sync(0xffffffff, base, 0);
  return base + __popc(lanes & ((1u << laneIdx) - 1));
}

// A local-expert route cached in shared memory: its global route index, its local expert, and its row index among
// this CTA's routes of that expert.
struct alignas(8) CachedRoute {
  uint32_t routeIdx;
  uint16_t expertIdx;
  uint16_t rowInExpert;
};

static_assert(sizeof(CachedRoute) == sizeof(uint2));

// Per-CTA routing state in the idle GEMM tensor storage. The first three counters are contiguous, so one loop zeroes
// them at launch.
struct RoutingScratch {
  int* numRoutesPerExpert;             // this CTA's local-expert routes per expert
  int* numRoutesPerOwner;              // routes of the current source chunk per owner rank
  int* numCachedRoutes;                // cached routes; beyond `capacity`, the fill rescans
  int* routeOffsetPerExpert;           // this CTA's first row per expert, once the counts are reserved
  int* firstTileIdxPerExpert;          // first token-tile index per local expert
  int* numTokensPerTileByExpert;       // max tokens per non-final tile for each local expert
  int* numChunksPerSource;             // live chunks per source rank, for dynamic token counts
  int* numFirstChunkEntriesPerSource;  // this rank's entries in each source's chunk 0, for dynamic token counts
  int* segmentEnds;                    // inclusive entry prefix over the current segment batch
  uint32_t* segmentFirsts;             // global route index of each batch segment's first route
  int* numTokenTiles;
  int* maxNumLiveChunks;  // most live chunks of any source, for dynamic token counts
  CachedRoute* cachedRoutes;
  int capacity;
};

template <class SharedStorage>
MSCCLPP_DEVICE_INLINE RoutingScratch makeRoutingScratch(SharedStorage& sharedStorage, int numLocalExperts,
                                                        int worldSize) {
  constexpr size_t NumScratchInts = sizeof(SharedStorage::routing) / sizeof(int);
  size_t numHeaderInts = numRoutingScratchHeaderInts(numLocalExperts, worldSize);
  assert(numLocalExperts <= 0xffff && numHeaderInts <= NumScratchInts);
  RoutingScratch scratch;
  scratch.numRoutesPerExpert = sharedStorage.routing;
  scratch.numRoutesPerOwner = scratch.numRoutesPerExpert + numLocalExperts;
  scratch.numCachedRoutes = scratch.numRoutesPerOwner + worldSize;
  scratch.routeOffsetPerExpert = scratch.numCachedRoutes + 1;
  scratch.firstTileIdxPerExpert = scratch.routeOffsetPerExpert + numLocalExperts;
  scratch.numTokensPerTileByExpert = scratch.firstTileIdxPerExpert + numLocalExperts;
  scratch.numChunksPerSource = scratch.numTokensPerTileByExpert + numLocalExperts;
  scratch.numFirstChunkEntriesPerSource = scratch.numChunksPerSource + worldSize;
  scratch.segmentEnds = scratch.numFirstChunkEntriesPerSource + worldSize;
  scratch.segmentFirsts = reinterpret_cast<uint32_t*>(scratch.segmentEnds + RouteSegmentBatch);
  scratch.numTokenTiles = reinterpret_cast<int*>(scratch.segmentFirsts + RouteSegmentBatch);
  scratch.maxNumLiveChunks = scratch.numTokenTiles + 1;
  scratch.cachedRoutes = reinterpret_cast<CachedRoute*>(sharedStorage.routing + numHeaderInts);
  scratch.capacity = int(min((NumScratchInts - numHeaderInts) / 2, size_t(1) << 16));
  return scratch;
}

// Cache one route per lane. All lanes of the warp must call this; lanes without a local route pass expert -1.
MSCCLPP_DEVICE_INLINE void cacheRoute(const RoutingScratch& scratch, int expertIdx, uint32_t route, int laneIdx) {
  unsigned int localLanes = __ballot_sync(0xffffffff, expertIdx >= 0);
  if (!localLanes) return;
  int position = reserveRouteGroup(scratch.numRoutesPerExpert, expertIdx, laneIdx);
  int slot = reserveWarpSlots(scratch.numCachedRoutes, localLanes, laneIdx);
  if (expertIdx >= 0 && slot < scratch.capacity)
    scratch.cachedRoutes[slot] = CachedRoute{route, uint16_t(expertIdx), uint16_t(position)};
}

// Load the expert ID of the rank's own route `routeIndex`, or -1 past its live routes.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE int loadRouteId(const KernelParams& params, const int32_t* ids, int routeIndex, int nRoutes) {
  if (routeIndex >= nRoutes) return -1;
  return ids ? ids[routeIndex] : at<int>(params.local, params.symmetric.topkIds)[routeIndex];
}

// Issue this CTA's first route load ahead of routing setup to hide global-memory latency.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE int prefetchFirstChunkRouteId(const KernelParams& params, const int32_t* ids, int nRoutes) {
  return loadRouteId(params, ids, blockIdx.x * RouteChunk + threadIdx.x, nRoutes);
}

// Process this rank's source-route chunks and pass each lane to
// `handleOwnedRoute(localExpert, globalRoute, laneIdx)`. A lane whose route belongs to another rank passes -1 so every
// lane still participates in the handler's warp collectives. With Publish, the processing also stages direct inputs,
// sends remote-expert routes and their weights, and ends every chunk with the peer headers. `firstChunkExpertId` is
// this thread's expert ID in the CTA's first chunk, prefetched by the caller.
template <bool Publish, class KernelParams, class OwnedRouteHandler>
__device__ void processSourceRouteChunks(const KernelParams& params, int nTokens, const int32_t* ids,
                                         const float* scores, uint64_t epoch, int* nRoutesByOwner,
                                         int firstChunkExpertId, OwnedRouteHandler&& handleOwnedRoute) {
  static_assert(KernelParams::ThreadCount == RouteChunk);
  const auto& config = params.config;
  const int laneIdx = threadIdx.x % WARP_SIZE;
  const int nRoutes = nTokens * config.topK;
  const int nLocalExperts = config.numExperts / config.worldSize;
  const size_t nRoutesPerRank = size_t(config.maxTokens) * config.topK;
  auto* localIds = at<int>(params.local, params.symmetric.topkIds);
  auto* localScores = at<float>(params.local, params.symmetric.topkWeights);
  auto* weightPackets =
      at<mscclpp::LL8Packet>(params.local, params.symmetric.routingPackets) + config.rank * nRoutesPerRank;
  const bool shouldStageIds = Publish && ids && ids != localIds;
  const bool shouldStageScores = Publish && scores && scores != localScores;
  const bool shouldSendHeaders = Publish && config.worldSize > 1;
  const int nLiveChunks = nRoutes ? numRouteChunks(nRoutes) : 0;
  // Thread `peer` sends that peer the headers of this rank's chunks.
  mscclpp::LL8Packet* peerHeaders = nullptr;
  if (shouldSendHeaders && threadIdx.x < config.worldSize && threadIdx.x != config.rank &&
      !params.net.isNet(threadIdx.x))
    peerHeaders = peerAt<mscclpp::LL8Packet>(params, threadIdx.x, params.symmetric.routingHeaders) +
                  size_t(config.rank) * numRouteChunks(config.maxTokens * config.topK);
  for (int chunkIdx = blockIdx.x; chunkIdx < nLiveChunks; chunkIdx += gridDim.x) {
    // The previous chunk's header writers reset their owner counts before this chunk reserves entries.
    if (shouldSendHeaders && chunkIdx != blockIdx.x) __syncthreads();
    int routeIndex = chunkIdx * RouteChunk + threadIdx.x;
    int expertId = chunkIdx == blockIdx.x ? firstChunkExpertId : loadRouteId(params, ids, routeIndex, nRoutes);
    if (routeIndex < nRoutes) {
      assert(expertId >= -1 && expertId < config.numExperts);
      if (shouldStageIds) localIds[routeIndex] = expertId;
    }
    int ownerRank = -1;
    int localExpert = -1;
    if (expertId >= 0) {
      ownerRank = config.worldSize > 1 ? expertId / nLocalExperts : 0;
      localExpert = expertId - ownerRank * nLocalExperts;
    }
    if constexpr (Publish) {
      // Network owners receive their routes from netSendRoutes and the relay instead.
      const bool isRemote = ownerRank >= 0 && ownerRank != config.rank && !params.net.isNet(ownerRank);
      const bool sendRemoteWeights = isRemote && !config.combineRouteWeights;
      if (routeIndex < nRoutes && (shouldStageScores || sendRemoteWeights)) {
        float weight = scores ? scores[routeIndex] : localScores[routeIndex];
        if (shouldStageScores) localScores[routeIndex] = weight;
        if (sendRemoteWeights) weightPackets[routeIndex].write(mscclpp::bit_cast<uint32_t>(weight), uint32_t(epoch));
      }
      if (shouldSendHeaders) {
        auto* ownerPackets =
            isRemote ? peerAt<mscclpp::LL8Packet>(params, ownerRank, params.symmetric.routingPackets) : nullptr;
        int packetEntry = reserveRouteGroup(nRoutesByOwner, isRemote ? ownerRank : -1, laneIdx);
        if (isRemote)
          ownerPackets[config.rank * nRoutesPerRank + chunkIdx * RouteChunk + packetEntry].write(
              packRouteEntry(localExpert, threadIdx.x), uint32_t(epoch));
      }
    }
    handleOwnedRoute(ownerRank == config.rank ? localExpert : -1, uint32_t(config.rank * nRoutesPerRank + routeIndex),
                     laneIdx);
    if (shouldSendHeaders) {
      __syncthreads();
      if (peerHeaders) {
        peerHeaders[chunkIdx].write(uint32_t(nRoutesByOwner[threadIdx.x]), uint32_t(epoch));
        nRoutesByOwner[threadIdx.x] = 0;
      }
    }
  }
}

// Warp 0 reads every source's early token-count packet, which bounds that source's live chunks.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE void tabulateSourceChunks(const KernelParams& params, uint64_t epoch,
                                                const RoutingScratch& scratch) {
  const auto& config = params.config;
  if (threadIdx.x >= WARP_SIZE) return;
  auto* tokenCounts = at<mscclpp::LL8Packet>(params.local, params.symmetric.tokenCount);
  int maxNLiveChunks = 0;
  for (int source = threadIdx.x; source < config.worldSize; source += WARP_SIZE) {
    int nLiveChunks = 0;
    if (source != config.rank) {
      int nSourceTokens = int(tokenCounts[source].read(uint32_t(epoch), SpinLimit));
      nLiveChunks = nSourceTokens ? numRouteChunks(nSourceTokens * config.topK) : 0;
    }
    scratch.numChunksPerSource[source] = nLiveChunks;
    maxNLiveChunks = max(maxNLiveChunks, nLiveChunks);
  }
  maxNLiveChunks = __reduce_max_sync(0xffffffff, maxNLiveChunks);
  if (threadIdx.x == 0) *scratch.maxNumLiveChunks = maxNLiveChunks;
}

// Process route chunks received from other ranks and pass their entries to
// `handleOwnedRoute(localExpert, globalRoute, laneIdx)`. Invalid lanes pass -1 so every lane still participates in the
// handler's warp collectives. CTAs take (source, chunk) segments round-robin in reverse CTA order so CTAs without
// local source chunks take the first received segments. Warp 0 reads the counts of up to RouteSegmentBatch segments,
// and then every warp of the CTA takes an even share of their entries.
template <bool FixedTokenCount, class KernelParams, class OwnedRouteHandler>
__device__ void processReceivedRouteChunks(const KernelParams& params, int nTokens, uint64_t epoch,
                                           const RoutingScratch& scratch, OwnedRouteHandler&& handleOwnedRoute) {
  static_assert(RouteSegmentBatch == WARP_SIZE);
  const auto& config = params.config;
  const int laneIdx = threadIdx.x % WARP_SIZE;
  const int recvBlock = gridDim.x - 1 - blockIdx.x;
  const size_t nRoutesPerRank = size_t(config.maxTokens) * config.topK;
  const size_t nChunksPerRank = numRouteChunks(config.maxTokens * config.topK);
  // Equal token counts give every source the same chunks; dynamic counts use the early tokenCount packets.
  const int nLiveChunks =
      FixedTokenCount ? (nTokens ? numRouteChunks(nTokens * config.topK) : 0) : *scratch.maxNumLiveChunks;
  const int nSegments = config.worldSize * nLiveChunks;
  auto* headers = at<mscclpp::LL8Packet>(params.local, params.symmetric.routingHeaders);
  auto* packets = at<mscclpp::LL8Packet>(params.local, params.symmetric.routingPackets);
  for (int batch = recvBlock; batch < nSegments; batch += gridDim.x * RouteSegmentBatch) {
    if (threadIdx.x < WARP_SIZE) {
      int segment = batch + laneIdx * gridDim.x;
      int source = segment % config.worldSize;
      int chunk = segment / config.worldSize;
      int nEntries = 0;
      if (segment < nSegments && source != config.rank) {
        if (FixedTokenCount || chunk < scratch.numChunksPerSource[source])
          nEntries = int(headers[source * nChunksPerRank + chunk].read(uint32_t(epoch), SpinLimit));
      }
      assert(nEntries <= RouteChunk);
      int end = nEntries;
#pragma unroll
      for (int distance = 1; distance < WARP_SIZE; distance *= 2) {
        int other = __shfl_up_sync(0xffffffff, end, distance);
        if (laneIdx >= distance) end += other;
      }
      scratch.segmentEnds[laneIdx] = end;
      scratch.segmentFirsts[laneIdx] = uint32_t(source * nRoutesPerRank + size_t(chunk) * RouteChunk);
    }
    __syncthreads();
    const int nBatchEntries = scratch.segmentEnds[RouteSegmentBatch - 1];
    for (int first = threadIdx.x - laneIdx; first < nBatchEntries; first += KernelParams::ThreadCount) {
      int item = first + laneIdx;
      int expertIdx = -1;
      uint32_t route = 0;
      if (item < nBatchEntries) {
        // The item's segment is the first one whose inclusive end exceeds it.
        int segment = 0;
#pragma unroll
        for (int step = RouteSegmentBatch / 2; step; step /= 2)
          if (scratch.segmentEnds[segment + step - 1] <= item) segment += step;
        int entry = item - (segment ? scratch.segmentEnds[segment - 1] : 0);
        uint32_t base = scratch.segmentFirsts[segment];
        uint32_t data = packets[base + entry].read(uint32_t(epoch), SpinLimit);
        expertIdx = int(data >> 16);
        route = base + (data & 0xffff);
      }
      handleOwnedRoute(expertIdx, route, laneIdx);
    }
    // The next batch reuses the segment table.
    __syncthreads();
  }
}

// Warp 0 of every CTA computes the prefixes of the route segments (routeSegments); token-tile construction is
// distributed across CTAs. Under greedy tiling, a CTA's per-segment route offsets become absolute positions; under
// balanced tiling, they remain segment-local and each segment's first tile and nominal tile width are recorded in
// `scratch`. Segments are laid out in routeSegmentAt order, and CTA 0 records the tile range of the network segments.
// Under greedy tiling, splitting an expert's rows may cost a partial tile, and so a weight load, which outweighs the
// overlap for an expert of at most NetDevice::maxMergedTiles tiles: such an expert whose rows fill fewer tiles together
// than apart keeps them together in its network segment, local-rack rows first.
template <class KernelParams>
__device__ int buildTokenTileMetadata(const KernelParams& params, const RoutingScratch* scratch = nullptr) {
  using PartitionPolicy = SelectTokenTilePolicy<KernelParams>;
  constexpr int RoutingTileN = PartitionPolicy::TileN;
  constexpr bool ExpertMajor = KernelParams::Collective::ExpertMajorTasks;
  constexpr int DefaultMaxGroupTiles = 512 / RoutingTileN > 1 ? 512 / RoutingTileN : 1;
  constexpr int MaxGroupTiles = ExpertMajor && DefaultMaxGroupTiles < 4 ? 4 : DefaultMaxGroupTiles;
  constexpr int MaxTileGroupSizeLog2 =
      MaxGroupTiles == 16 ? 4 : (MaxGroupTiles == 8 ? 3 : (MaxGroupTiles == 4 ? 2 : (MaxGroupTiles == 2 ? 1 : 0)));
  const auto& workspace = params.workspace;
  int laneIdx = threadIdx.x % WARP_SIZE;
  const int nExperts = params.config.numExperts / params.config.worldSize;
  const bool hasNet = params.net.nNet > 0;
  const int nLocalExperts = routeSegments(nExperts, hasNet);
  const int leadExperts = hasNet ? params.net.leadExperts : nExperts;
  const int netExperts = hasNet ? nExperts : 0;
  int nPrecedingTiles = 0;
  // Tiles before the network segments' positions, leadExperts and leadExperts + nExperts (routeSegmentAt).
  int netFirstTileIdx = -1;
  int netEndTileIdx = -1;
  for (int base = 0; base < nLocalExperts; base += WARP_SIZE) {
    // Lanes take segments in layout order.
    int expertIdx =
        base + laneIdx < nLocalExperts ? routeSegmentAt(base + laneIdx, leadExperts, netExperts) : nLocalExperts;
    int nExpertTokens = expertIdx < nLocalExperts ? workspace.routingCountsPerExpert[expertIdx] : 0;
    // Both segments' rows of the expert, which decide its weight cache policy.
    int nTotalExpertTokens = nExpertTokens;
    // Local-rack rows merged ahead of this network segment's rows, and whether this local-rack segment was merged.
    int nMergedTokens = 0;
    bool merged = false;
    if (hasNet && expertIdx < nLocalExperts) {
      const bool isNetSegment = expertIdx >= nExperts;
      const int nLocalRows = isNetSegment ? workspace.routingCountsPerExpert[expertIdx - nExperts] : nExpertTokens;
      const int nNetRows = isNetSegment ? nExpertTokens : workspace.routingCountsPerExpert[expertIdx + nExperts];
      nTotalExpertTokens = nLocalRows + nNetRows;
      if constexpr (PartitionPolicy::HasUniformFullTiles) {
        auto tiles = [](int rows) { return (rows + RoutingTileN - 1) / RoutingTileN; };
        const int nMergedTiles = tiles(nLocalRows + nNetRows);
        merged = nLocalRows && nNetRows && nMergedTiles <= params.net.maxMergedTiles &&
                 nMergedTiles < tiles(nLocalRows) + tiles(nNetRows);
        if (merged) {
          nMergedTokens = isNetSegment ? nLocalRows : 0;
          nExpertTokens = isNetSegment ? nLocalRows + nNetRows : 0;
        }
      }
    }
    int nExpertTiles = PartitionPolicy::numTiles(nExpertTokens);
    int nFullTiles = nExpertTokens / RoutingTileN;
    int maxTokensPerTile = PartitionPolicy::numTokensPerTile(nExpertTokens);
    int scan = nExpertTiles;
#pragma unroll
    for (int distance = 1; distance < WARP_SIZE; distance *= 2) {
      int other = __shfl_up_sync(0xffffffff, scan, distance);
      if (laneIdx >= distance) scan += other;
    }
    int firstTile = nPrecedingTiles + scan - nExpertTiles;
    int warpTiles = __shfl_sync(0xffffffff, scan, WARP_SIZE - 1);
    if (leadExperts >= base && leadExperts < base + WARP_SIZE)
      netFirstTileIdx = __shfl_sync(0xffffffff, firstTile, leadExperts - base);
    if (leadExperts + netExperts >= base && leadExperts + netExperts < base + WARP_SIZE)
      netEndTileIdx = __shfl_sync(0xffffffff, firstTile, leadExperts + netExperts - base);
    int warpExperts = min(WARP_SIZE, nLocalExperts - base);
    if (expertIdx < nLocalExperts && blockIdx.x == 0) {
      workspace.firstRouteIdxPerExpert[expertIdx] = firstTile * RoutingTileN;
      // Dispatch walks the segments' rows.
      workspace.numTokensPerExpert[expertIdx] = nExpertTokens;
    }
    if (expertIdx < nLocalExperts && scratch) {
      if constexpr (PartitionPolicy::HasUniformFullTiles) {
        // The network segment's lane places both halves of a merged expert.
        if (nMergedTokens) {
          scratch->routeOffsetPerExpert[expertIdx - nExperts] += firstTile * RoutingTileN;
          scratch->routeOffsetPerExpert[expertIdx] += firstTile * RoutingTileN + nMergedTokens;
        } else if (!merged) {
          scratch->routeOffsetPerExpert[expertIdx] += firstTile * RoutingTileN;
        }
      } else {
        scratch->firstTileIdxPerExpert[expertIdx] = firstTile;
        scratch->numTokensPerTileByExpert[expertIdx] = maxTokensPerTile;
      }
    }
    const bool weightEvictNormal = nTotalExpertTokens > RoutingTileN;
    for (int tileInExpert = blockIdx.x; tileInExpert < nExpertTiles; tileInExpert += gridDim.x) {
      int tileGroupSizeLog2 = 0;
      int tileIdxInGroup = 0;
      if (ExpertMajor || warpTiles < 2 * warpExperts) {
        int xorBits = nFullTiles ^ tileInExpert;
        tileGroupSizeLog2 =
            tileInExpert < nFullTiles ? (xorBits >= MaxGroupTiles ? MaxTileGroupSizeLog2 : (31 - __clz(xorBits))) : 0;
        tileIdxInGroup = tileInExpert & ((1 << tileGroupSizeLog2) - 1);
      }
      int nTileTokens = PartitionPolicy::numTokensInTile(nExpertTokens, tileInExpert, maxTokensPerTile);
      workspace.tokenTiles[firstTile + tileInExpert] =
          TokenTile::make(expertIdx % nExperts, nTileTokens, tileIdxInGroup, tileGroupSizeLog2, weightEvictNormal);
    }
    nPrecedingTiles += warpTiles;
    // A later iteration may place a merged expert's local-rack rows.
    __syncwarp();
  }
  if (blockIdx.x == 0 && laneIdx == 0) {
    workspace.control->netFirstTileIdx = hasNet && netFirstTileIdx >= 0 ? netFirstTileIdx : nPrecedingTiles;
    workspace.control->netEndTileIdx = hasNet && netEndTileIdx >= 0 ? netEndTileIdx : nPrecedingTiles;
  }
  __syncwarp();
  return nPrecedingTiles;
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void resetReadyFlags(const KernelParams& params, int numTokenTiles) {
  const auto& workspace = params.workspace;
  int stride = gridDim.x * KernelParams::ThreadCount;
  for (int tileIdx = blockIdx.x * KernelParams::ThreadCount + threadIdx.x; tileIdx < numTokenTiles; tileIdx += stride) {
    workspace.inputReadyFlags[size_t(tileIdx) * ReadyFlagStride] = 0;
    workspace.hiddenReadyFlags[size_t(tileIdx) * ReadyFlagStride] = 0;
    for (int chunk = 0; chunk < numInputChunks<typename KernelParams::Collective>(params.config.hidden) - 1; ++chunk)
      *inputChunkReadyFlag<typename KernelParams::Collective>(workspace, params.config.hidden, tileIdx, chunk) = 0;
  }
}

template <bool FixedTokenCount, class KernelParams>
MSCCLPP_DEVICE_INLINE uint64_t beginRoutingEpoch(const KernelParams& params, int nTokens) {
  const auto& config = params.config;
  const uint64_t epoch = *at<uint64_t>(params.local, params.symmetric.epoch) + 1;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    params.workspace.control->epoch = epoch;
    netTraceBegin(params.net, epoch, config.rank, nTokens);
  }
  if (threadIdx.x == 0) netTrace(params.net, NetTrace::Start, epoch);
  if constexpr (!FixedTokenCount) {
    if (config.worldSize > 1 && blockIdx.x == gridDim.x - 1) {
      for (int peer = threadIdx.x; peer < config.worldSize; peer += KernelParams::ThreadCount) {
        if (peer != config.rank && !params.net.isNet(peer)) {
          peerAt<mscclpp::LL8Packet>(params, peer, params.symmetric.tokenCount)[config.rank].write(uint32_t(nTokens),
                                                                                                   uint32_t(epoch));
        }
      }
    }
  }
  return epoch;
}

template <bool FixedTokenCount, class KernelParams>
MSCCLPP_DEVICE_INLINE bool isGloballyEmptyRoutingBatch(const KernelParams& params, int nTokens) {
  return (FixedTokenCount || params.config.worldSize == 1) && nTokens == 0;
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void completeEmptyRoutingBatch(const KernelParams& params) {
  if (blockIdx.x == 0 && threadIdx.x < WARP_SIZE) {
    int numTokenTiles = buildTokenTileMetadata(params);
    if (threadIdx.x == 0) params.workspace.control->numTokenTiles = numTokenTiles;
  }
  hal::syncResidentGrid(&params.workspace.control->residentGridSyncState, gridDim.x);
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE RoutingScratch initRoutingScratch(const KernelParams& params) {
  using SharedStorage = typename KernelParams::SharedStorage;
  extern __shared__ __align__(1024) char rawSharedStorage[];
  auto& sharedStorage = *reinterpret_cast<SharedStorage*>(rawSharedStorage);
  const int nLocalExperts = routeSegments(params.config.numExperts / params.config.worldSize, params.net.nNet > 0);
  const RoutingScratch scratch = makeRoutingScratch(sharedStorage, nLocalExperts, params.config.worldSize);
  // Each thread clears at most a few counters, so unrolling would only lengthen the setup every warp executes.
#pragma unroll 1
  for (int counter = threadIdx.x; counter <= nLocalExperts + params.config.worldSize;
       counter += KernelParams::ThreadCount) {
    scratch.numRoutesPerExpert[counter] = 0;
  }
  __syncthreads();
  return scratch;
}

// Reserves each CTA's per-expert row range, builds token-tile metadata across the resident grid, and zeroes tile
// readiness flags before routes are materialized.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE void buildRoutingTilePlan(const KernelParams& params, const RoutingScratch& scratch) {
  const auto& workspace = params.workspace;
  // One device atomic per CTA and route segment reserves the CTA's contiguous range of the segment's rows.
  const int nLocalExperts = routeSegments(params.config.numExperts / params.config.worldSize, params.net.nNet > 0);
#pragma unroll 1
  for (int expertIdx = threadIdx.x; expertIdx < nLocalExperts; expertIdx += KernelParams::ThreadCount) {
    int nExpertRoutes = scratch.numRoutesPerExpert[expertIdx];
    scratch.routeOffsetPerExpert[expertIdx] =
        nExpertRoutes ? atomicFetchAdd<int, scopeDevice>(workspace.routingCountsPerExpert + expertIdx, nExpertRoutes,
                                                         memoryOrderRelaxed)
                      : 0;
  }
  hal::syncResidentGrid(&workspace.control->residentGridSyncState, gridDim.x);
  if (threadIdx.x < WARP_SIZE) {
    int numTokenTiles = buildTokenTileMetadata(params, &scratch);
    if (threadIdx.x == 0) {
      *scratch.numTokenTiles = numTokenTiles;
      if (blockIdx.x == 0) workspace.control->numTokenTiles = numTokenTiles;
    }
  }
  __syncthreads();
  resetReadyFlags(params, *scratch.numTokenTiles);
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE int routeWriteIdx(const RoutingScratch& scratch, int expertIdx, int position) {
  using PartitionPolicy = SelectTokenTilePolicy<KernelParams>;
  if constexpr (PartitionPolicy::HasUniformFullTiles) {
    return position;
  }
  return PartitionPolicy::routeIdx(scratch.firstTileIdxPerExpert[expertIdx],
                                   scratch.numTokensPerTileByExpert[expertIdx], position);
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void writeCachedRoutes(const KernelParams& params, const RoutingScratch& scratch,
                                             int numCachedRoutes, int nTokens = 0) {
#pragma unroll 1
  for (int slot = threadIdx.x; slot < numCachedRoutes; slot += KernelParams::ThreadCount) {
    CachedRoute entry = scratch.cachedRoutes[slot];
    int dst = routeWriteIdx<KernelParams>(scratch, entry.expertIdx,
                                          scratch.routeOffsetPerExpert[entry.expertIdx] + entry.rowInExpert);
    params.workspace.routes[dst] = makeRoute(params, entry.routeIdx, nTokens);
  }
}

// Publishes global route writes, hands the shared routing scratch back to async GEMM TMA loads, and clears per-expert
// counts for the next launch.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE void finalizeRoutingStage(const KernelParams& params) {
  const auto& workspace = params.workspace;
  const int nLocalExperts = routeSegments(params.config.numExperts / params.config.worldSize, params.net.nNet > 0);
#if MSCCLPP_BULK_AVAILABLE
  bulkFence();
#endif
  hal::syncResidentGrid(&workspace.control->residentGridSyncState, gridDim.x);
  if (threadIdx.x == 0) netTrace(params.net, NetTrace::RoutingEnd, workspace.control->epoch);
#pragma unroll 1
  for (int expertIdx = blockIdx.x * KernelParams::ThreadCount + threadIdx.x; expertIdx < nLocalExperts;
       expertIdx += gridDim.x * KernelParams::ThreadCount) {
    workspace.routingCountsPerExpert[expertIdx] = 0;
  }
}

template <class KernelParams, class OwnedRouteHandler>
MSCCLPP_DEVICE_INLINE void scanLocalGatherRoutes(const KernelParams& params, int nRoutes, const int32_t* ids,
                                                 int firstChunkExpertId, OwnedRouteHandler&& handleOwnedRoute) {
  const int laneIdx = threadIdx.x % WARP_SIZE;
  const int nLocalExperts = params.config.numExperts / params.config.worldSize;
  const int firstLocalExpert = params.config.rank * nLocalExperts;
  const int nLiveChunks = numRouteChunks(nRoutes);
  for (int chunkIdx = blockIdx.x; chunkIdx < nLiveChunks; chunkIdx += gridDim.x) {
    int routeIndex = chunkIdx * RouteChunk + threadIdx.x;
    int expertId = chunkIdx == blockIdx.x ? firstChunkExpertId : loadRouteId(params, ids, routeIndex, nRoutes);
    int localExpert = (expertId >= firstLocalExpert && expertId < firstLocalExpert + nLocalExperts)
                          ? (expertId - firstLocalExpert)
                          : -1;
    handleOwnedRoute(localExpert, uint32_t(routeIndex), laneIdx);
  }
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void collectLocalGatherRoutes(const KernelParams& params, const RoutingScratch& scratch,
                                                    int nRoutes, const int32_t* ids, int firstChunkExpertId) {
  scanLocalGatherRoutes(params, nRoutes, ids, firstChunkExpertId, [&](int expertIdx, uint32_t route, int laneIdx) {
    cacheRoute(scratch, expertIdx, route, laneIdx);
  });
  __syncthreads();
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void materializeLocalGatherRoutes(const KernelParams& params, const RoutingScratch& scratch,
                                                        int nTokens, int nRoutes, const int32_t* ids,
                                                        int firstChunkExpertId) {
  const int numCached = *scratch.numCachedRoutes;
  if (numCached <= scratch.capacity) {
    writeCachedRoutes(params, scratch, numCached, nTokens);
    return;
  }
  scanLocalGatherRoutes(params, nRoutes, ids, firstChunkExpertId, [&](int expertIdx, uint32_t route, int laneIdx) {
    int position = reserveRouteGroup(scratch.routeOffsetPerExpert, expertIdx, laneIdx);
    if (position >= 0) {
      params.workspace.routes[routeWriteIdx<KernelParams>(scratch, expertIdx, position)] =
          makeRoute(params, route, nTokens);
    }
  });
}

// The route segment of a local expert's route: routes of network sources go to the expert's network segment.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE int routeSegmentOf(const KernelParams& params, int expertIdx, uint32_t route) {
  const auto& config = params.config;
  const uint32_t nRoutesPerRank = uint32_t(config.maxTokens) * config.topK;
  return expertIdx >= 0 && params.net.nNet && params.net.isNet(int(route / nRoutesPerRank))
             ? expertIdx + config.numExperts / config.worldSize
             : expertIdx;
}

// With an inter-rack path, the last CTAs send this rank's routes to each remote rack and further CTAs send its token
// rows, before anything waits: rail peers count the signals of every launch, including empty ones. Every CTA also
// zeroes its share of the accum rows of this launch's parity. The rows come from the input quantization, so this runs
// after the launch dependency.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE void sendNetworkRoutes(const KernelParams& params, int nTokens, const int32_t* ids,
                                             const float* scores, uint64_t epoch) {
  using SharedStorage = typename KernelParams::SharedStorage;
  const auto& net = params.net;
  if (!net.nNet) return;
  extern __shared__ __align__(1024) char rawSharedStorage[];
  auto& sharedStorage = *reinterpret_cast<SharedStorage*>(rawSharedStorage);
  const auto& config = params.config;
  const NetSource source{nTokens, config.topK, config.numExperts / config.worldSize,
                         ids ? ids : at<int32_t>(params.local, params.symmetric.topkIds),
                         scores ? scores : at<float>(params.local, params.symmetric.topkWeights)};
  // The CTAs from the last build the message chunks, one (remote rack, chunk) per CTA at a time.
  const int nChunks = (nTokens * config.topK + RouteChunk - 1) / RouteChunk;
  for (int item = gridDim.x - 1 - blockIdx.x; item < net.nNet * nChunks; item += gridDim.x) {
    netBuildRoutesChunk<KernelParams::ThreadCount>(net, item / nChunks, source, item % nChunks, sharedStorage.routing);
    if (threadIdx.x == 0) netTrace(net, NetTrace::RoutesSent, epoch);
  }
  if (!nChunks) {
    for (int index = gridDim.x - 1 - blockIdx.x; index < net.nNet; index += gridDim.x) {
      if (threadIdx.x == 0) {
        netPostRoutes(net, index, 0, 0, RouteChunk);
        netTrace(net, NetTrace::RoutesSent, epoch);
      }
    }
  }
  // CTAs past the builders send the rows meanwhile.
  const int grid = gridDim.x;
  const int firstRowCta = ((grid - 1 - net.nNet * max(nChunks, 2)) % grid + grid) % grid;
  for (int index = 0; index < net.nNet; ++index) {
    if (int(blockIdx.x) != ((firstRowCta - index) % grid + grid) % grid) continue;
    if (netFirstRowQp(net.qps)) netSendRows(net, index, nTokens);
    if (threadIdx.x == 0) netTrace(net, NetTrace::RowsPosted, epoch);
  }
  netZeroAccum(net, epoch);
}

// Republish rail peers' routes to every owner of this rack as if their sources shared the rack. Up to NetMaxRelayCtas
// CTAs per remote rack, from the last, relay its chunks.
template <bool FixedTokenCount, class KernelParams>
MSCCLPP_DEVICE_INLINE void relayNetworkRoutes(const KernelParams& params, uint64_t epoch) {
  const auto& net = params.net;
  if (!net.nNet) return;
  const auto& config = params.config;
  const NetRouting netRouting{params.peers,
                              FixedTokenCount ? 0 : params.symmetric.tokenCount,
                              params.symmetric.routingHeaders,
                              params.symmetric.routingPackets,
                              numRouteChunks(config.maxTokens * config.topK),
                              config.maxTokens * config.topK};
  const int nSlots = max(1, min(int(NetMaxRelayCtas), int(gridDim.x) / (2 * net.nNet)));
  for (int item = gridDim.x - 1 - blockIdx.x; item < net.nNet * nSlots; item += gridDim.x)
    netRelaySource<RouteChunk>(net, netRouting, item / nSlots, item % nSlots, nSlots, epoch);
}

template <bool FixedTokenCount, class KernelParams>
MSCCLPP_DEVICE_INLINE void collectDistributedRoutes(const KernelParams& params, const RoutingScratch& scratch,
                                                    int nTokens, const int32_t* ids, const float* scores,
                                                    uint64_t epoch, int firstChunkExpertId) {
  auto cacheOwnedRoute = [&](int expertIdx, uint32_t route, int laneIdx) {
    cacheRoute(scratch, routeSegmentOf(params, expertIdx, route), route, laneIdx);
  };
  processSourceRouteChunks<true>(params, nTokens, ids, scores, epoch, scratch.numRoutesPerOwner, firstChunkExpertId,
                                 cacheOwnedRoute);
  relayNetworkRoutes<FixedTokenCount>(params, epoch);
  if (params.config.worldSize > 1) {
    if constexpr (!FixedTokenCount) {
      tabulateSourceChunks(params, epoch, scratch);
      __syncthreads();
    }
    processReceivedRouteChunks<FixedTokenCount>(params, nTokens, epoch, scratch, cacheOwnedRoute);
  }
  __syncthreads();
}

template <bool FixedTokenCount, class KernelParams>
MSCCLPP_DEVICE_INLINE void materializeDistributedRoutes(const KernelParams& params, const RoutingScratch& scratch,
                                                        int nTokens, const int32_t* ids, const float* scores,
                                                        uint64_t epoch, int firstChunkExpertId) {
  const int numCached = *scratch.numCachedRoutes;
  if (numCached <= scratch.capacity) {
    writeCachedRoutes(params, scratch, numCached);
    return;
  }
  // Rescan this CTA's routes and take positions directly from its expert offsets.
  auto placeOwnedRoute = [&](int expertIdx, uint32_t route, int laneIdx) {
    const int segmentIdx = routeSegmentOf(params, expertIdx, route);
    int position = reserveRouteGroup(scratch.routeOffsetPerExpert, segmentIdx, laneIdx);
    if (position >= 0) {
      params.workspace.routes[routeWriteIdx<KernelParams>(scratch, segmentIdx, position)] = makeRoute(params, route);
    }
  };
  processSourceRouteChunks<false>(params, nTokens, ids, scores, epoch, scratch.numRoutesPerOwner, firstChunkExpertId,
                                  placeOwnedRoute);
  if (params.config.worldSize > 1) {
    processReceivedRouteChunks<FixedTokenCount>(params, nTokens, epoch, scratch, placeOwnedRoute);
  }
}

template <class KernelParams>
__device__ void prepareLocalRoutes(const KernelParams& params, int nTokens, const int32_t* ids) {
  const int nRoutes = params.config.worldSize * nTokens * params.config.topK;
  const int firstChunkExpertId = prefetchFirstChunkRouteId(params, ids, nRoutes);
  if (nTokens == 0) {
    completeEmptyRoutingBatch(params);
    return;
  }

  const RoutingScratch scratch = initRoutingScratch(params);
  collectLocalGatherRoutes(params, scratch, nRoutes, ids, firstChunkExpertId);
  buildRoutingTilePlan(params, scratch);
  materializeLocalGatherRoutes(params, scratch, nTokens, nRoutes, ids, firstChunkExpertId);
  finalizeRoutingStage(params);
}

template <bool FixedTokenCount = false, class KernelParams>
__device__ void prepareRoutes(const KernelParams& params, int nTokens, const int32_t* ids = nullptr,
                              const float* scores = nullptr) {
  const int firstChunkExpertId = prefetchFirstChunkRouteId(params, ids, nTokens * params.config.topK);
  const uint64_t epoch = beginRoutingEpoch<FixedTokenCount>(params, nTokens);
  if (params.net.nNet) {
    hal::waitProgrammaticLaunchDependency();
    sendNetworkRoutes(params, nTokens, ids, scores, epoch);
  }
  if (isGloballyEmptyRoutingBatch<FixedTokenCount>(params, nTokens)) {
    completeEmptyRoutingBatch(params);
    return;
  }

  const RoutingScratch scratch = initRoutingScratch(params);
  hal::waitProgrammaticLaunchDependency();
  collectDistributedRoutes<FixedTokenCount>(params, scratch, nTokens, ids, scores, epoch, firstChunkExpertId);
  buildRoutingTilePlan(params, scratch);
  materializeDistributedRoutes<FixedTokenCount>(params, scratch, nTokens, ids, scores, epoch, firstChunkExpertId);
  finalizeRoutingStage(params);
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_ROUTING_CUH_
