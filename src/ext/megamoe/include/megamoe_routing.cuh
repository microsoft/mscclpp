// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_ROUTING_CUH_
#define MSCCLPP_EXT_MEGAMOE_ROUTING_CUH_

#include "megamoe_device.cuh"
#include "megamoe_split.cuh"

namespace mscclpp::megamoe {

// Routes owned by another rack travel over the network instead (megamoe_net.hpp); the owner relays them into the same
// LL8 slots, so received-route processing does not distinguish NVLink and network sources.

MSCCLPP_DEVICE_INLINE uint32_t packRouteEntry(int expertIdx, int offsetInChunk) {
  return uint32_t(expertIdx) << 16 | uint32_t(offsetInChunk);
}

MSCCLPP_DEVICE_INLINE int unpackRouteExpert(uint32_t packed) { return int(packed >> 16); }

MSCCLPP_DEVICE_INLINE uint32_t unpackRouteOffset(uint32_t packed) { return packed & 0xffffu; }

__host__ __device__ constexpr int floorLog2(int value) {
  int log2 = 0;
  while ((1 << (log2 + 1)) <= value) ++log2;
  return log2;
}

MSCCLPP_DEVICE_INLINE void resolveRouteDestination(int expertId, int worldSize, int numLocalExperts, int& dstRank,
                                                   int& localExpert) {
  if (expertId < 0) {
    dstRank = -1;
    localExpert = -1;
    return;
  }
  dstRank = worldSize > 1 ? expertId / numLocalExperts : 0;
  localExpert = expertId - dstRank * numLocalExperts;
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE Route makeRoute(const KernelParams& params, uint32_t globalRouteIdx, int numTokens = 0) {
  const int topK = params.config.topK;
  const int tokensPerRank = (params.config.computeOnly && numTokens > 0) ? numTokens : params.config.maxTokens;
  const uint32_t numRoutesPerRank = uint32_t(tokensPerRank) * topK;
  const int rank = params.config.worldSize > 1 ? int(globalRouteIdx / numRoutesPerRank) : 0;
  const int routeInRank = int(globalRouteIdx - uint32_t(rank) * numRoutesPerRank);
  if ((topK & (topK - 1)) == 0) {
    return Route{rank, routeInRank >> (__ffs(topK) - 1), routeInRank & (topK - 1), 0.0f};
  }
  return Route{rank, routeInRank / topK, routeInRank % topK, 0.0f};
}

// Warp-wide: lanes sharing `key >= 0` coalesce into one shared atomic; lanes with `key < 0` receive -1.
MSCCLPP_DEVICE_INLINE int reserveSharedSlotsByKey(int* counters, int key, int laneIdx) {
  const unsigned int group = __match_any_sync(0xffffffff, key);
  if (key < 0) return -1;
  const int leader = __ffs(group) - 1;
  int base = 0;
  if (laneIdx == leader) base = hal::atomicAddShared(counters + key, __popc(group));
  base = __shfl_sync(group, base, leader);
  return base + __popc(group & ((1u << laneIdx) - 1));
}

MSCCLPP_DEVICE_INLINE int reserveSharedSlots(int* counter, unsigned int activeLanes, int laneIdx) {
  int base = 0;
  if (laneIdx == 0) base = hal::atomicAddShared(counter, __popc(activeLanes));
  base = __shfl_sync(0xffffffff, base, 0);
  return base + __popc(activeLanes & ((1u << laneIdx) - 1));
}

struct alignas(8) CachedRoute {
  uint32_t routeIdx;
  uint16_t expertIdx;
  uint16_t rowInExpert;
};

static_assert(sizeof(CachedRoute) == sizeof(uint2));

struct RoutingScratch {
  int* numRoutesPerExpert;
  int* numRoutesPerDstRank;
  int* numCachedRoutes;
  int* routeOffsetPerExpert;  // flat workspace index under uniform tiles; expert-local row under balanced tiles
  int* firstTileIdxPerExpert;
  int* numTokensPerTileByExpert;
  int* numChunksPerSrcRank;
  int* segmentEntryEnds;
  uint32_t* segmentBaseRoutes;
  int* numTokenTiles;
  int* maxNumLiveChunks;
  CachedRoute* cachedRoutes;
  int capacity;
};

template <class SharedStorage>
MSCCLPP_DEVICE_INLINE RoutingScratch makeRoutingScratch(SharedStorage& sharedStorage, int numLocalExperts,
                                                        int worldSize) {
  constexpr size_t NumScratchInts = sizeof(SharedStorage::routing) / sizeof(int);
  const size_t numHeaderInts = numRoutingScratchHeaderInts(numLocalExperts, worldSize);
  assert(numLocalExperts <= 0xffff && numHeaderInts <= NumScratchInts);
  RoutingScratch scratch;
  scratch.numRoutesPerExpert = sharedStorage.routing;
  scratch.numRoutesPerDstRank = scratch.numRoutesPerExpert + numLocalExperts;
  scratch.numCachedRoutes = scratch.numRoutesPerDstRank + worldSize;
  scratch.routeOffsetPerExpert = scratch.numCachedRoutes + 1;
  scratch.firstTileIdxPerExpert = scratch.routeOffsetPerExpert + numLocalExperts;
  scratch.numTokensPerTileByExpert = scratch.firstTileIdxPerExpert + numLocalExperts;
  scratch.numChunksPerSrcRank = scratch.numTokensPerTileByExpert + numLocalExperts;
  scratch.segmentEntryEnds = scratch.numChunksPerSrcRank + worldSize;
  scratch.segmentBaseRoutes = reinterpret_cast<uint32_t*>(scratch.segmentEntryEnds + RouteSegmentBatch);
  scratch.numTokenTiles = reinterpret_cast<int*>(scratch.segmentBaseRoutes + RouteSegmentBatch);
  scratch.maxNumLiveChunks = scratch.numTokenTiles + 1;
  assert(scratch.maxNumLiveChunks + 1 <= sharedStorage.routing + numHeaderInts);
  scratch.cachedRoutes = reinterpret_cast<CachedRoute*>(sharedStorage.routing + numHeaderInts);
  scratch.capacity = int(min((NumScratchInts - numHeaderInts) / 2, size_t(1) << 16));
  return scratch;
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE RoutingScratch initRoutingScratch(const KernelParams& params) {
  using SharedStorage = typename KernelParams::SharedStorage;
  extern __shared__ __align__(1024) char rawSharedStorage[];
  auto& sharedStorage = *reinterpret_cast<SharedStorage*>(rawSharedStorage);
  const int numSegments = routeSegments(params.executionExperts(), params.net.nNet > 0);
  const RoutingScratch scratch = makeRoutingScratch(sharedStorage, numSegments, params.config.worldSize);
#pragma unroll 1
  for (int expertIdx = threadIdx.x; expertIdx < numSegments; expertIdx += KernelParams::ThreadCount) {
    scratch.numRoutesPerExpert[expertIdx] = 0;
  }
  assert(params.config.worldSize <= KernelParams::ThreadCount);
  if (threadIdx.x < params.config.worldSize) {
    scratch.numRoutesPerDstRank[threadIdx.x] = 0;
  }
  if (threadIdx.x == 0) {
    *scratch.numCachedRoutes = 0;
  }
  __syncthreads();
  return scratch;
}

MSCCLPP_DEVICE_INLINE void cacheRoute(const RoutingScratch& scratch, int expertIdx, uint32_t globalRouteIdx,
                                      int laneIdx) {
  const unsigned int localLanes = __ballot_sync(0xffffffff, expertIdx >= 0);
  if (!localLanes) return;
  const int rowInExpert = reserveSharedSlotsByKey(scratch.numRoutesPerExpert, expertIdx, laneIdx);
  const int slot = reserveSharedSlots(scratch.numCachedRoutes, localLanes, laneIdx);
  if (expertIdx >= 0 && slot < scratch.capacity) {
    scratch.cachedRoutes[slot] = CachedRoute{globalRouteIdx, uint16_t(expertIdx), uint16_t(rowInExpert)};
  }
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE int loadRouteId(const KernelParams& params, const int32_t* ids, int routeIdx, int numRoutes) {
  if (routeIdx >= numRoutes) return -1;
  return ids ? ids[routeIdx] : at<int>(params.local, params.symmetric.topkIds)[routeIdx];
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE int prefetchFirstChunkRouteId(const KernelParams& params, const int32_t* ids, int numRoutes) {
  return loadRouteId(params, ids, blockIdx.x * RouteChunk + threadIdx.x, numRoutes);
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void sendRemoteRoutePacket(const KernelParams& params, int chunkIdx, size_t numRoutesPerRank,
                                                 int remoteDstRank, int localExpert, int* numRoutesPerDstRank,
                                                 uint64_t epoch, int laneIdx) {
  const int packetEntry = reserveSharedSlotsByKey(numRoutesPerDstRank, remoteDstRank, laneIdx);
  if (remoteDstRank >= 0) {
    auto* dstPackets = peerAt<mscclpp::LL8Packet>(params, remoteDstRank, params.symmetric.routingPackets);
    dstPackets[params.config.rank * numRoutesPerRank + chunkIdx * RouteChunk + packetEntry].write(
        packRouteEntry(localExpert, threadIdx.x), uint32_t(epoch));
  }
}

template <bool Publish, class KernelParams, class LocalRouteHandler>
__device__ void processSourceRouteChunks(const KernelParams& params, int numTokens, const int32_t* ids,
                                         const float* scores, uint64_t epoch, int* numRoutesPerDstRank,
                                         int firstChunkExpertId, LocalRouteHandler&& handleLocalRoute) {
  static_assert(KernelParams::ThreadCount == RouteChunk);
  const auto& config = params.config;
  const int laneIdx = threadIdx.x % WARP_SIZE;
  const int numRoutes = numTokens * config.topK;
  const int numLocalExperts = config.numExperts / config.worldSize;
  const size_t numRoutesPerRank = size_t(config.maxTokens) * config.topK;
  auto* localIds = at<int>(params.local, params.symmetric.topkIds);
  auto* localScores = at<float>(params.local, params.symmetric.topkWeights);
  // A rank's own `routingPackets` slice is reused to publish LL8 route weights read by remote dst ranks in dispatch.
  auto* selfWeightPackets =
      at<mscclpp::LL8Packet>(params.local, params.symmetric.routingPackets) + config.rank * numRoutesPerRank;
  const bool shouldStageIds = Publish && ids && ids != localIds;
  const bool shouldStageScores = Publish && scores && scores != localScores;
  const bool shouldSendHeaders = Publish && config.worldSize > 1;
  const int numLiveChunks = numRoutes ? numRouteChunks(numRoutes) : 0;

  mscclpp::LL8Packet* peerHeaders = nullptr;
  if (shouldSendHeaders && threadIdx.x < config.worldSize && threadIdx.x != config.rank &&
      !params.net.isNet(threadIdx.x)) {
    peerHeaders = peerAt<mscclpp::LL8Packet>(params, threadIdx.x, params.symmetric.routingHeaders) +
                  size_t(config.rank) * numRouteChunks(config.maxTokens * config.topK);
  }

  for (int chunkIdx = blockIdx.x; chunkIdx < numLiveChunks; chunkIdx += gridDim.x) {
    if (shouldSendHeaders && chunkIdx != blockIdx.x) __syncthreads();

    const int routeIdx = chunkIdx * RouteChunk + threadIdx.x;
    const int expertId = chunkIdx == blockIdx.x ? firstChunkExpertId : loadRouteId(params, ids, routeIdx, numRoutes);
    if (routeIdx < numRoutes) {
      assert(expertId >= -1 && expertId < config.numExperts);
      if (shouldStageIds) localIds[routeIdx] = expertId;
    }

    int dstRank = -1;
    int localExpert = -1;
    resolveRouteDestination(expertId, config.worldSize, numLocalExperts, dstRank, localExpert);

    if constexpr (Publish) {
      const bool isRemote = dstRank >= 0 && dstRank != config.rank && !params.net.isNet(dstRank);
      // A route local to its original owner can become remote after the load exchange.
      const bool sendRemoteWeight =
          (isRemote || (KernelParams::SplitExpert && dstRank >= 0)) && !config.combineRouteWeights;
      if (routeIdx < numRoutes && (shouldStageScores || sendRemoteWeight)) {
        const float weight = scores ? scores[routeIdx] : localScores[routeIdx];
        if (shouldStageScores) localScores[routeIdx] = weight;
        if (sendRemoteWeight) selfWeightPackets[routeIdx].write(mscclpp::bit_cast<uint32_t>(weight), uint32_t(epoch));
      }
      if (shouldSendHeaders) {
        sendRemoteRoutePacket(params, chunkIdx, numRoutesPerRank, isRemote ? dstRank : -1, localExpert,
                              numRoutesPerDstRank, epoch, laneIdx);
      }
    }

    handleLocalRoute(dstRank == config.rank ? localExpert : -1, uint32_t(config.rank * numRoutesPerRank + routeIdx),
                     laneIdx);

    if (shouldSendHeaders) {
      __syncthreads();
      if (peerHeaders) {
        peerHeaders[chunkIdx].write(uint32_t(numRoutesPerDstRank[threadIdx.x]), uint32_t(epoch));
        numRoutesPerDstRank[threadIdx.x] = 0;
      }
    }
  }
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void readPeerChunkCounts(const KernelParams& params, uint64_t epoch,
                                               const RoutingScratch& scratch) {
  const auto& config = params.config;
  if (threadIdx.x >= WARP_SIZE) return;
  auto* tokenCounts = at<mscclpp::LL8Packet>(params.local, params.symmetric.tokenCount);
  int maxNumLiveChunks = 0;
  for (int srcRank = threadIdx.x; srcRank < config.worldSize; srcRank += WARP_SIZE) {
    int numLiveChunks = 0;
    if (srcRank != config.rank) {
      const int numSourceTokens = int(tokenCounts[srcRank].read(uint32_t(epoch), SpinLimit));
      numLiveChunks = numSourceTokens ? numRouteChunks(numSourceTokens * config.topK) : 0;
    }
    scratch.numChunksPerSrcRank[srcRank] = numLiveChunks;
    maxNumLiveChunks = max(maxNumLiveChunks, numLiveChunks);
  }
  maxNumLiveChunks = __reduce_max_sync(0xffffffff, maxNumLiveChunks);
  if (threadIdx.x == 0) *scratch.maxNumLiveChunks = maxNumLiveChunks;
}

MSCCLPP_DEVICE_INLINE int findSegmentForItem(const int* segmentEntryEnds, int item) {
  int segment = 0;
#pragma unroll
  for (int step = RouteSegmentBatch / 2; step > 0; step /= 2) {
    if (segmentEntryEnds[segment + step - 1] <= item) segment += step;
  }
  return segment;
}

template <bool FixedTokenCount, class KernelParams>
MSCCLPP_DEVICE_INLINE void loadReceiveSegmentBatch(const KernelParams& params, const mscclpp::LL8Packet* headers,
                                                   int batch, int numSegments, size_t numRoutesPerRank,
                                                   size_t numChunksPerRank, uint64_t epoch,
                                                   const RoutingScratch& scratch, int laneIdx) {
  const auto& config = params.config;
  const int segment = batch + laneIdx * gridDim.x;
  const int srcRank = segment % config.worldSize;
  const int chunk = segment / config.worldSize;
  int numEntries = 0;
  if (segment < numSegments && srcRank != config.rank) {
    if (FixedTokenCount || chunk < scratch.numChunksPerSrcRank[srcRank]) {
      numEntries = int(headers[srcRank * numChunksPerRank + chunk].read(uint32_t(epoch), SpinLimit));
    }
  }
  assert(numEntries <= RouteChunk);
  scratch.segmentEntryEnds[laneIdx] = warpInclusivePrefixSum(numEntries, laneIdx);
  scratch.segmentBaseRoutes[laneIdx] = uint32_t(srcRank * numRoutesPerRank + size_t(chunk) * RouteChunk);
}

template <class KernelParams, class LocalRouteHandler>
MSCCLPP_DEVICE_INLINE void consumeReceiveSegmentBatch(const mscclpp::LL8Packet* packets, uint64_t epoch,
                                                      const RoutingScratch& scratch, int laneIdx,
                                                      LocalRouteHandler&& handleLocalRoute) {
  const int numBatchEntries = scratch.segmentEntryEnds[RouteSegmentBatch - 1];
  for (int first = threadIdx.x - laneIdx; first < numBatchEntries; first += KernelParams::ThreadCount) {
    const int item = first + laneIdx;
    int expertIdx = -1;
    uint32_t globalRouteIdx = 0;
    if (item < numBatchEntries) {
      const int segment = findSegmentForItem(scratch.segmentEntryEnds, item);
      const int entryInSegment = item - (segment > 0 ? scratch.segmentEntryEnds[segment - 1] : 0);
      const uint32_t chunkBaseRouteIdx = scratch.segmentBaseRoutes[segment];
      const uint32_t packed = packets[chunkBaseRouteIdx + entryInSegment].read(uint32_t(epoch), SpinLimit);
      expertIdx = unpackRouteExpert(packed);
      globalRouteIdx = chunkBaseRouteIdx + unpackRouteOffset(packed);
    }
    handleLocalRoute(expertIdx, globalRouteIdx, laneIdx);
  }
}

template <bool FixedTokenCount, class KernelParams, class LocalRouteHandler>
__device__ void processReceivedRouteChunks(const KernelParams& params, int numTokens, uint64_t epoch,
                                           const RoutingScratch& scratch, LocalRouteHandler&& handleLocalRoute) {
  static_assert(RouteSegmentBatch == WARP_SIZE);
  const auto& config = params.config;
  const int laneIdx = threadIdx.x % WARP_SIZE;
  // Reverse CTA order lets idle high-ID CTAs start receiving while low-ID CTAs publish local source chunks.
  const int recvCtaIdx = gridDim.x - 1 - blockIdx.x;
  const size_t numRoutesPerRank = size_t(config.maxTokens) * config.topK;
  const size_t numChunksPerRank = numRouteChunks(config.maxTokens * config.topK);
  const int numLiveChunks =
      FixedTokenCount ? (numTokens ? numRouteChunks(numTokens * config.topK) : 0) : *scratch.maxNumLiveChunks;
  const int numSegments = config.worldSize * numLiveChunks;
  auto* headers = at<mscclpp::LL8Packet>(params.local, params.symmetric.routingHeaders);
  auto* packets = at<mscclpp::LL8Packet>(params.local, params.symmetric.routingPackets);

  for (int batch = recvCtaIdx; batch < numSegments; batch += gridDim.x * RouteSegmentBatch) {
    if (threadIdx.x < WARP_SIZE) {
      loadReceiveSegmentBatch<FixedTokenCount>(params, headers, batch, numSegments, numRoutesPerRank, numChunksPerRank,
                                               epoch, scratch, laneIdx);
    }
    __syncthreads();
    consumeReceiveSegmentBatch<KernelParams>(packets, epoch, scratch, laneIdx, handleLocalRoute);
    __syncthreads();
  }
}

template <class KernelParams, class LocalRouteHandler>
MSCCLPP_DEVICE_INLINE void scanLocalGatherRoutes(const KernelParams& params, int numRoutes, const int32_t* ids,
                                                 int firstChunkExpertId, LocalRouteHandler&& handleLocalRoute) {
  const int laneIdx = threadIdx.x % WARP_SIZE;
  const int numLocalExperts = params.config.numExperts / params.config.worldSize;
  const int firstLocalExpert = params.config.rank * numLocalExperts;
  const int numLiveChunks = numRouteChunks(numRoutes);
  for (int chunkIdx = blockIdx.x; chunkIdx < numLiveChunks; chunkIdx += gridDim.x) {
    const int routeIdx = chunkIdx * RouteChunk + threadIdx.x;
    const int expertId = chunkIdx == blockIdx.x ? firstChunkExpertId : loadRouteId(params, ids, routeIdx, numRoutes);
    const int localExpert = (expertId >= firstLocalExpert && expertId < firstLocalExpert + numLocalExperts)
                                ? (expertId - firstLocalExpert)
                                : -1;
    handleLocalRoute(localExpert, uint32_t(routeIdx), laneIdx);
  }
}

template <int MaxGroupTiles, int MaxTileGroupSizeLog2>
MSCCLPP_DEVICE_INLINE void computeTileGroupInfo(int tileInExpert, int numFullTiles, int& tileGroupSizeLog2,
                                                int& tileIdxInGroup) {
  tileGroupSizeLog2 = 0;
  tileIdxInGroup = 0;
  if (tileInExpert < numFullTiles) {
    // Largest aligned power-of-two block within `[0, numFullTiles)` containing `tileInExpert`.
    const int xorBits = numFullTiles ^ tileInExpert;
    tileGroupSizeLog2 = xorBits >= MaxGroupTiles ? MaxTileGroupSizeLog2 : (31 - __clz(xorBits));
    tileIdxInGroup = tileInExpert & ((1 << tileGroupSizeLog2) - 1);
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
  constexpr int MaxTokensPerTile = PartitionPolicy::MaxTokensPerTile;
  constexpr bool ExpertMajor = KernelParams::Collective::ExpertMajorTasks;

  const auto& workspace = params.workspace;
  const int laneIdx = threadIdx.x % WARP_SIZE;
  const int numLocalExperts = params.executionExperts();
  const bool hasNet = params.net.nNet > 0;
  const int numSegments = routeSegments(numLocalExperts, hasNet);
  const int leadExperts = hasNet ? params.net.leadExperts : numLocalExperts;
  const int netExperts = hasNet ? numLocalExperts : 0;
  int numPrecedingTiles = 0;
  // Tiles before the network segments' positions, leadExperts and leadExperts + numLocalExperts (routeSegmentAt).
  int netFirstTileIdx = -1;
  int netEndTileIdx = -1;

  for (int baseExpertIdx = 0; baseExpertIdx < numSegments; baseExpertIdx += WARP_SIZE) {
    const int orderIdx = baseExpertIdx + laneIdx;
    int expertIdx = orderIdx < numSegments ? routeSegmentAt(orderIdx, leadExperts, netExperts) : numSegments;
    int numExpertTokens = expertIdx < numSegments ? workspace.routingCountsPerExpert[expertIdx] : 0;
    if constexpr (KernelParams::SplitExpert) {
      // Four-way bitonic sort: hot local experts first, low ID wins ties.
      // Leave the borrowed expert last to hide its weight transfer.
      if (laneIdx < 4) {
        int key = (numExpertTokens << 2) | (3 - laneIdx);
        auto compare = [&](int distance, bool high) {
          const int peer = __shfl_xor_sync(0xf, key, distance);
          key = high ? max(key, peer) : min(key, peer);
        };
        compare(1, laneIdx == 0 || laneIdx == 3);
        compare(2, laneIdx < 2);
        compare(1, !(laneIdx & 1));
        expertIdx = 3 - (key & 3);
        numExpertTokens = key >> 2;
      }
    }
    // Both segments' rows of the expert, which decide its weight cache policy.
    int numTotalExpertTokens = numExpertTokens;
    // Local-rack rows merged ahead of this network segment's rows, and whether this local-rack segment was merged.
    int numMergedTokens = 0;
    bool merged = false;
    if (hasNet && expertIdx < numSegments) {
      const bool isNetSegment = expertIdx >= numLocalExperts;
      const int numLocalRows =
          isNetSegment ? workspace.routingCountsPerExpert[expertIdx - numLocalExperts] : numExpertTokens;
      const int numNetRows =
          isNetSegment ? numExpertTokens : workspace.routingCountsPerExpert[expertIdx + numLocalExperts];
      numTotalExpertTokens = numLocalRows + numNetRows;
      if constexpr (PartitionPolicy::HasUniformFullTiles) {
        auto tiles = [](int rows) { return (rows + RoutingTileN - 1) / RoutingTileN; };
        const int numMergedTiles = tiles(numLocalRows + numNetRows);
        merged = numLocalRows && numNetRows && numMergedTiles <= params.net.maxMergedTiles &&
                 numMergedTiles < tiles(numLocalRows) + tiles(numNetRows);
        if (merged) {
          numMergedTokens = isNetSegment ? numLocalRows : 0;
          numExpertTokens = isNetSegment ? numLocalRows + numNetRows : 0;
        }
      }
    }
    const int numExpertTiles = PartitionPolicy::numTiles(numExpertTokens);
    const int maxTokensPerTile = PartitionPolicy::numTokensPerTile(numExpertTokens);

    const int inclusiveTileEnd = warpInclusivePrefixSum(numExpertTiles, laneIdx);
    const int firstTileIdx = numPrecedingTiles + inclusiveTileEnd - numExpertTiles;
    const int numWarpTiles = __shfl_sync(0xffffffff, inclusiveTileEnd, WARP_SIZE - 1);
    if (hasNet && leadExperts >= baseExpertIdx && leadExperts < baseExpertIdx + WARP_SIZE)
      netFirstTileIdx = __shfl_sync(0xffffffff, firstTileIdx, leadExperts - baseExpertIdx);
    if (hasNet && leadExperts + netExperts >= baseExpertIdx && leadExperts + netExperts < baseExpertIdx + WARP_SIZE)
      netEndTileIdx = __shfl_sync(0xffffffff, firstTileIdx, leadExperts + netExperts - baseExpertIdx);

    // Dispatch always scans in tile order. Only the scratch arrays are indexed by segment ID.
    if (orderIdx < numSegments && blockIdx.x == 0) {
      workspace.firstRouteIdxPerExpert[orderIdx] = firstTileIdx * RoutingTileN;
      workspace.numTokensPerExpert[orderIdx] = numExpertTokens;
    }
    if (expertIdx < numSegments && scratch) {
      if constexpr (PartitionPolicy::HasUniformFullTiles) {
        // The network segment's lane places both halves of a merged expert.
        if (numMergedTokens) {
          scratch->routeOffsetPerExpert[expertIdx - numLocalExperts] += firstTileIdx * RoutingTileN;
          scratch->routeOffsetPerExpert[expertIdx] += firstTileIdx * RoutingTileN + numMergedTokens;
        } else if (!merged) {
          scratch->routeOffsetPerExpert[expertIdx] += firstTileIdx * RoutingTileN;
        }
      } else {
        scratch->firstTileIdxPerExpert[expertIdx] = firstTileIdx;
        scratch->numTokensPerTileByExpert[expertIdx] = maxTokensPerTile;
      }
    }

    const bool weightEvictNormal = numTotalExpertTokens > MaxTokensPerTile;
    for (int tileInExpert = blockIdx.x; tileInExpert < numExpertTiles; tileInExpert += gridDim.x) {
      int tileGroupSizeLog2 = 0;
      int tileIdxInGroup = 0;
      if constexpr (ExpertMajor) {
        constexpr int MaxGroupTiles = 512 / MaxTokensPerTile > 4 ? 512 / MaxTokensPerTile : 4;
        constexpr int MaxTileGroupSizeLog2 = floorLog2(MaxGroupTiles);
        computeTileGroupInfo<MaxGroupTiles, MaxTileGroupSizeLog2>(tileInExpert, numExpertTokens / MaxTokensPerTile,
                                                                  tileGroupSizeLog2, tileIdxInGroup);
      }
      const int numTokensInTile = PartitionPolicy::numTokensInTile(numExpertTokens, tileInExpert, maxTokensPerTile);
      workspace.tokenTiles[firstTileIdx + tileInExpert] =
          TokenTile::make(hasNet && expertIdx >= numLocalExperts ? expertIdx - numLocalExperts : expertIdx,
                          numTokensInTile, tileIdxInGroup, tileGroupSizeLog2, weightEvictNormal);
    }
    numPrecedingTiles += numWarpTiles;
    // A later iteration may place a merged expert's local-rack rows.
    if (hasNet) __syncwarp();
  }
  if (hasNet && blockIdx.x == 0 && laneIdx == 0) {
    workspace.control->netFirstTileIdx = netFirstTileIdx >= 0 ? netFirstTileIdx : numPrecedingTiles;
    workspace.control->netEndTileIdx = netEndTileIdx >= 0 ? netEndTileIdx : numPrecedingTiles;
  }
  __syncwarp();
  return numPrecedingTiles;
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void resetReadyFlags(const KernelParams& params, int numTokenTiles) {
  const auto& workspace = params.workspace;
  const int stride = gridDim.x * KernelParams::ThreadCount;
  const int numExtraInputChunks = numInputChunks<typename KernelParams::Collective>(params.config.hidden) - 1;
  for (int tileIdx = blockIdx.x * KernelParams::ThreadCount + threadIdx.x; tileIdx < numTokenTiles; tileIdx += stride) {
    workspace.inputReadyFlags[size_t(tileIdx) * ReadyFlagStride] = 0;
    workspace.hiddenReadyFlags[size_t(tileIdx) * ReadyFlagStride] = 0;
    for (int chunkIdx = 0; chunkIdx < numExtraInputChunks; ++chunkIdx) {
      *inputChunkReadyFlag<typename KernelParams::Collective>(workspace, params.config.hidden, tileIdx, chunkIdx) = 0;
    }
  }
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void reserveGlobalExpertOffsets(const KernelParams& params, const RoutingScratch& scratch) {
  const auto& workspace = params.workspace;
  // One device atomic per CTA and route segment reserves the CTA's contiguous range of the segment's rows.
  const int numSegments = routeSegments(params.config.numExperts / params.config.worldSize, params.net.nNet > 0);
#pragma unroll 1
  for (int expertIdx = threadIdx.x; expertIdx < numSegments; expertIdx += KernelParams::ThreadCount) {
    const int numExpertRoutes = scratch.numRoutesPerExpert[expertIdx];
    scratch.routeOffsetPerExpert[expertIdx] =
        numExpertRoutes ? atomicFetchAdd<int, scopeDevice>(workspace.routingCountsPerExpert + expertIdx,
                                                           numExpertRoutes, memoryOrderRelaxed)
                        : 0;
  }
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void buildRoutingTilePlan(const KernelParams& params, const RoutingScratch& scratch) {
  const auto& workspace = params.workspace;
  reserveGlobalExpertOffsets(params, scratch);
  hal::syncResidentGrid(&workspace.control->residentGridSyncState, gridDim.x);
  if constexpr (KernelParams::SplitExpert) {
    if (blockIdx.x == 0 && threadIdx.x < WARP_SIZE) planExpertSplit(params, scratch.segmentEntryEnds);
    hal::syncResidentGrid(&workspace.control->residentGridSyncState, gridDim.x);
  }
  if (threadIdx.x < WARP_SIZE) {
    const int numTokenTiles = buildTokenTileMetadata(params, &scratch);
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
MSCCLPP_DEVICE_INLINE void writePlacedRoute(const KernelParams& params, const RoutingScratch& scratch, int expert,
                                            int position, uint32_t route, int numTokens) {
  if constexpr (KernelParams::SplitExpert) {
    const auto& w = params.workspace;
    if (expert == w.control->donateExpert) {
      const int suffix = position - w.routingCountsPerExpert[expert];
      if (suffix >= 0) {
        // Independent loads avoid a dependent range scan on the donor.
        unsigned segment = w.control->helperStart[0];
        if (w.control->helperStart[1]) {
#pragma unroll
          for (int i = 1; i < Control::MaxHelpers; ++i) {
            const unsigned entry = w.control->helperStart[i];
            if ((entry >> 5) <= unsigned(suffix)) segment = max(segment, entry);
          }
        }
        auto* dest = peerAt<SplitInbox>(params, segment & 31, params.symmetric.splitInbox);
        hal::storeRelease<uint32_t, scopeSystem>(dest->routes + (suffix - (segment >> 5)), route + 1);
        return;
      }
    }
  }
  params.workspace.routes[routeWriteIdx<KernelParams>(scratch, expert, position)] = makeRoute(params, route, numTokens);
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void writeCachedRoutes(const KernelParams& params, const RoutingScratch& scratch,
                                             int numCachedRoutes, int numTokens = 0) {
#pragma unroll 1
  for (int slot = threadIdx.x; slot < numCachedRoutes; slot += KernelParams::ThreadCount) {
    const CachedRoute entry = scratch.cachedRoutes[slot];
    writePlacedRoute(params, scratch, entry.expertIdx,
                     scratch.routeOffsetPerExpert[entry.expertIdx] + entry.rowInExpert, entry.routeIdx, numTokens);
  }
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void placeRoute(const KernelParams& params, const RoutingScratch& scratch, int expertIdx,
                                      uint32_t globalRouteIdx, int laneIdx, int numTokens = 0) {
  const int position = reserveSharedSlotsByKey(scratch.routeOffsetPerExpert, expertIdx, laneIdx);
  if (position >= 0) {
    writePlacedRoute(params, scratch, expertIdx, position, globalRouteIdx, numTokens);
  }
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void finalizeRoutingStage(const KernelParams& params) {
  const auto& workspace = params.workspace;
  const int numSegments = routeSegments(params.config.numExperts / params.config.worldSize, params.net.nNet > 0);
#if MSCCLPP_BULK_AVAILABLE
  bulkFence();
#endif
  hal::syncResidentGrid(&workspace.control->residentGridSyncState, gridDim.x);
  if (threadIdx.x == 0) netTrace(params.net, NetTrace::RoutingEnd, workspace.control->epoch);
#if MSCCLPP_MEGAMOE_TRACE == 1
  if constexpr (KernelParams::SplitExpert) {
    // Record the materialized replica rows and total dispatched rows once per rank.
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      const int* counts = workspace.numTokensPerExpert;
      traceKernelCount(KernelTracePhase::HelperRows, counts[4],
                       counts[0] + counts[1] + counts[2] + counts[3] + counts[4]);
    }
  }
#endif
#pragma unroll 1
  for (int expertIdx = blockIdx.x * KernelParams::ThreadCount + threadIdx.x; expertIdx < numSegments;
       expertIdx += gridDim.x * KernelParams::ThreadCount) {
    workspace.routingCountsPerExpert[expertIdx] = 0;
  }
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE uint64_t nextRoutingEpoch(const KernelParams& params, int numTokens) {
  const uint64_t epoch = *at<uint64_t>(params.local, params.symmetric.epoch) + 1;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    params.workspace.control->epoch = epoch;
    netTraceBegin(params.net, epoch, params.config.rank, numTokens);
  }
  if (threadIdx.x == 0) netTrace(params.net, NetTrace::Start, epoch);
  return epoch;
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void broadcastTokenCount(const KernelParams& params, int numTokens, uint64_t epoch) {
  const auto& config = params.config;
  if (config.worldSize > 1 && blockIdx.x == gridDim.x - 1) {
    for (int peer = threadIdx.x; peer < config.worldSize; peer += KernelParams::ThreadCount) {
      if (peer != config.rank && !params.net.isNet(peer)) {
        peerAt<mscclpp::LL8Packet>(params, peer, params.symmetric.tokenCount)[config.rank].write(uint32_t(numTokens),
                                                                                                 uint32_t(epoch));
      }
    }
  }
}

template <bool FixedTokenCount, class KernelParams>
MSCCLPP_DEVICE_INLINE bool isGloballyEmptyRoutingBatch(const KernelParams& params, int numTokens) {
  return (FixedTokenCount || params.config.worldSize == 1) && numTokens == 0;
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void completeEmptyRoutingBatch(const KernelParams& params) {
  if (blockIdx.x == 0 && threadIdx.x < WARP_SIZE) {
    const int numTokenTiles = buildTokenTileMetadata(params);
    if (threadIdx.x == 0) params.workspace.control->numTokenTiles = numTokenTiles;
  }
  hal::syncResidentGrid(&params.workspace.control->residentGridSyncState, gridDim.x);
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void collectLocalGatherRoutes(const KernelParams& params, const RoutingScratch& scratch,
                                                    int numRoutes, const int32_t* ids, int firstChunkExpertId) {
  scanLocalGatherRoutes(params, numRoutes, ids, firstChunkExpertId,
                        [&](int expertIdx, uint32_t globalRouteIdx, int laneIdx) {
                          cacheRoute(scratch, expertIdx, globalRouteIdx, laneIdx);
                        });
  __syncthreads();
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void materializeLocalGatherRoutes(const KernelParams& params, const RoutingScratch& scratch,
                                                        int numTokens, int numRoutes, const int32_t* ids,
                                                        int firstChunkExpertId) {
  const int numCached = *scratch.numCachedRoutes;
  if (numCached <= scratch.capacity) {
    writeCachedRoutes(params, scratch, numCached, numTokens);
    return;
  }
  scanLocalGatherRoutes(params, numRoutes, ids, firstChunkExpertId,
                        [&](int expertIdx, uint32_t globalRouteIdx, int laneIdx) {
                          placeRoute(params, scratch, expertIdx, globalRouteIdx, laneIdx, numTokens);
                        });
}

// The route segment of a local expert's route: routes of network sources go to the expert's network segment.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE int routeSegmentOf(const KernelParams& params, int expertIdx, uint32_t globalRouteIdx) {
  const auto& config = params.config;
  const uint32_t numRoutesPerRank = uint32_t(config.maxTokens) * config.topK;
  return expertIdx >= 0 && params.net.nNet && params.net.isNet(int(globalRouteIdx / numRoutesPerRank))
             ? expertIdx + config.numExperts / config.worldSize
             : expertIdx;
}

// With an inter-rack path, the last CTAs send this rank's routes to each remote rack and further CTAs send its token
// rows, before anything waits: rail peers count the signals of every launch, including empty ones. Every CTA also
// zeroes its share of the accum rows of this launch's parity. The rows come from the input quantization, so this runs
// after the launch dependency.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE void sendNetworkRoutes(const KernelParams& params, int numTokens, const int32_t* ids,
                                             const float* scores, uint64_t epoch) {
  using SharedStorage = typename KernelParams::SharedStorage;
  const auto& net = params.net;
  if (!net.nNet) return;
  extern __shared__ __align__(1024) char rawSharedStorage[];
  auto& sharedStorage = *reinterpret_cast<SharedStorage*>(rawSharedStorage);
  const auto& config = params.config;
  const NetSource source{numTokens, config.topK, config.numExperts / config.worldSize,
                         ids ? ids : at<int32_t>(params.local, params.symmetric.topkIds),
                         scores ? scores : at<float>(params.local, params.symmetric.topkWeights)};
  // The CTAs from the last build the message chunks, one (remote rack, chunk) per CTA at a time.
  const int numChunks = (numTokens * config.topK + RouteChunk - 1) / RouteChunk;
  for (int item = gridDim.x - 1 - blockIdx.x; item < net.nNet * numChunks; item += gridDim.x) {
    netBuildRoutesChunk<KernelParams::ThreadCount>(net, item / numChunks, source, item % numChunks,
                                                   sharedStorage.routing);
    if (threadIdx.x == 0) netTrace(net, NetTrace::RoutesSent, epoch);
  }
  if (!numChunks) {
    for (int index = gridDim.x - 1 - blockIdx.x; index < net.nNet; index += gridDim.x) {
      if (threadIdx.x == 0) {
        netPostRoutes(net, index, 0, 0, RouteChunk);
        netTrace(net, NetTrace::RoutesSent, epoch);
      }
    }
  }
  // CTAs past the builders send the rows meanwhile.
  const int grid = gridDim.x;
  const int firstRowCta = ((grid - 1 - net.nNet * max(numChunks, 2)) % grid + grid) % grid;
  for (int index = 0; index < net.nNet; ++index) {
    if (int(blockIdx.x) != ((firstRowCta - index) % grid + grid) % grid) continue;
    if (netFirstRowQp(net.qps)) netSendRows(net, index, numTokens);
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
  const int numSlots = max(1, min(int(NetMaxRelayCtas), int(gridDim.x) / (2 * net.nNet)));
  for (int item = gridDim.x - 1 - blockIdx.x; item < net.nNet * numSlots; item += gridDim.x)
    netRelaySource<RouteChunk>(net, netRouting, item / numSlots, item % numSlots, numSlots, epoch);
}

template <bool FixedTokenCount, class KernelParams>
MSCCLPP_DEVICE_INLINE void collectDistributedRoutes(const KernelParams& params, const RoutingScratch& scratch,
                                                    int numTokens, const int32_t* ids, const float* scores,
                                                    uint64_t epoch, int firstChunkExpertId) {
  auto cacheLocalRoute = [&](int expertIdx, uint32_t globalRouteIdx, int laneIdx) {
    cacheRoute(scratch, routeSegmentOf(params, expertIdx, globalRouteIdx), globalRouteIdx, laneIdx);
  };
  processSourceRouteChunks<true>(params, numTokens, ids, scores, epoch, scratch.numRoutesPerDstRank, firstChunkExpertId,
                                 cacheLocalRoute);
  if constexpr (NetCompiled && KernelParams::WeightMxfp4 && KernelParams::Activation == ActivationDtype::Mxfp8)
    relayNetworkRoutes<FixedTokenCount>(params, epoch);
  if (params.config.worldSize > 1) {
    if constexpr (!FixedTokenCount) {
      readPeerChunkCounts(params, epoch, scratch);
      __syncthreads();
    }
    processReceivedRouteChunks<FixedTokenCount>(params, numTokens, epoch, scratch, cacheLocalRoute);
  }
  __syncthreads();
}

template <bool FixedTokenCount, class KernelParams>
MSCCLPP_DEVICE_INLINE void materializeDistributedRoutes(const KernelParams& params, const RoutingScratch& scratch,
                                                        int numTokens, const int32_t* ids, const float* scores,
                                                        uint64_t epoch, int firstChunkExpertId) {
  const int numCached = *scratch.numCachedRoutes;
  if (numCached <= scratch.capacity) {
    writeCachedRoutes(params, scratch, numCached);
    return;
  }
  auto placeLocalRoute = [&](int expertIdx, uint32_t globalRouteIdx, int laneIdx) {
    placeRoute(params, scratch, routeSegmentOf(params, expertIdx, globalRouteIdx), globalRouteIdx, laneIdx);
  };
  processSourceRouteChunks<false>(params, numTokens, ids, scores, epoch, scratch.numRoutesPerDstRank,
                                  firstChunkExpertId, placeLocalRoute);
  if (params.config.worldSize > 1) {
    processReceivedRouteChunks<FixedTokenCount>(params, numTokens, epoch, scratch, placeLocalRoute);
  }
}

template <class KernelParams>
__device__ void prepareLocalRoutes(const KernelParams& params, int numTokens, const int32_t* ids) {
  const int numRoutes = params.config.worldSize * numTokens * params.config.topK;
  const int firstChunkExpertId = prefetchFirstChunkRouteId(params, ids, numRoutes);
  if (numTokens == 0) {
    completeEmptyRoutingBatch(params);
    return;
  }

  const RoutingScratch scratch = initRoutingScratch(params);
  collectLocalGatherRoutes(params, scratch, numRoutes, ids, firstChunkExpertId);
  buildRoutingTilePlan(params, scratch);
  materializeLocalGatherRoutes(params, scratch, numTokens, numRoutes, ids, firstChunkExpertId);
  finalizeRoutingStage(params);
}

template <bool FixedTokenCount = false, class KernelParams>
__device__ void prepareRoutes(const KernelParams& params, int numTokens, const int32_t* ids = nullptr,
                              const float* scores = nullptr) {
  const int firstChunkExpertId = prefetchFirstChunkRouteId(params, ids, numTokens * params.config.topK);
  const uint64_t epoch = nextRoutingEpoch(params, numTokens);
  if (KernelParams::SplitExpert || params.net.nNet) rebaseRouteTags(params, epoch);
  if constexpr (!FixedTokenCount) {
    broadcastTokenCount(params, numTokens, epoch);
  }
  if constexpr (NetCompiled && KernelParams::WeightMxfp4 && KernelParams::Activation == ActivationDtype::Mxfp8) {
    if (params.net.nNet) {
      hal::waitProgrammaticLaunchDependency();
      sendNetworkRoutes(params, numTokens, ids, scores, epoch);
    }
  }
  // Even an empty fixed-size batch must wait for and relay this epoch's rail headers.
  if (!params.net.nNet && isGloballyEmptyRoutingBatch<FixedTokenCount>(params, numTokens)) {
    completeEmptyRoutingBatch(params);
    return;
  }

  const RoutingScratch scratch = initRoutingScratch(params);
  // The network path already waited before posting rows.
  if (!params.net.nNet) hal::waitProgrammaticLaunchDependency();
  collectDistributedRoutes<FixedTokenCount>(params, scratch, numTokens, ids, scores, epoch, firstChunkExpertId);
  buildRoutingTilePlan(params, scratch);
  materializeDistributedRoutes<FixedTokenCount>(params, scratch, numTokens, ids, scores, epoch, firstChunkExpertId);
  if constexpr (KernelParams::SplitExpert) {
    auto* inbox = at<SplitInbox>(params.local, params.symmetric.splitInbox);
    const int count = params.workspace.routingCountsPerExpert[4];
    for (int row = blockIdx.x * KernelParams::ThreadCount + threadIdx.x; row < count;
         row += gridDim.x * KernelParams::ThreadCount) {
      const auto route = consumeSplitWord(inbox->routes + row);
      params.workspace.routes[routeWriteIdx<KernelParams>(scratch, 4, row)] = makeRoute(params, route);
    }
  }
  finalizeRoutingStage(params);
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_ROUTING_CUH_
