// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_DISPATCH_CUH_
#define MSCCLPP_EXT_MEGAMOE_DISPATCH_CUH_

#include <scal/cuda/sm100/tma.hpp>

#include "megamoe_routing.cuh"
#include "megamoe_trace.cuh"

namespace mscclpp::megamoe {

template <class KernelParams>
MSCCLPP_DEVICE_INLINE float loadRouteWeight(const KernelParams& params, const Route& route) {
  const size_t index = size_t(route.tokenIdx) * params.config.topK + route.slotIdx;
  uint32_t bits;
  if (route.srcRank == params.config.rank) {
    auto* address = at<float>(params.local, params.symmetric.topkWeights) + index;
    bits = hal::loadVolatileU32(address);
  } else {
    // Each remote score has its own epoch, so it does not rely on the ID packet to publish side data.
    auto* packets = peerAt<mscclpp::LL8Packet>(params, route.srcRank, params.symmetric.routingPackets);
    const size_t packetIndex = size_t(route.srcRank) * params.config.maxTokens * params.config.topK + index;
    bits = packets[packetIndex].read(uint32_t(params.workspace.control->epoch), SpinLimit);
  }
  return mscclpp::bit_cast<float>(bits);
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE float loadLocalRouteWeight(const KernelParams& params, const Route& route,
                                                 const float* directScores, int nRuntimeTokens) {
  const float* scores = directScores ? directScores : at<float>(params.local, params.symmetric.topkWeights);
  const size_t index = (size_t(route.srcRank) * nRuntimeTokens + route.tokenIdx) * params.config.topK + route.slotIdx;
  return scores[index];
}

template <bool LocalGather, class KernelParams>
MSCCLPP_DEVICE_INLINE float resolveRouteWeight(const KernelParams& params, const Route& route,
                                               const float* directScores, int nRuntimeTokens) {
  if constexpr (LocalGather) {
    return loadLocalRouteWeight(params, route, directScores, nRuntimeTokens);
  } else {
    return loadRouteWeight(params, route);
  }
}

__host__ __device__ constexpr bool requiresLoadScale(ActivationDtype dtype) {
  // Only MXFP8 carries per-block activation scales; Bf16 is unquantized and Fp8Static uses a tensor-wide scalar scale.
  return dtype == ActivationDtype::Mxfp8;
}

template <class KernelParams>
concept RequiresLoadScale = requiresLoadScale(KernelParams::Activation);

template <bool IsBf16, class KernelParams>
MSCCLPP_DEVICE_INLINE void resolvePeerRouteSource(const KernelParams& params, const Route& route, int hidden,
                                                  int rowBytes, const uint8_t*& source, const uint8_t*& sourceScale) {
  source = peerAt<uint8_t>(params, route.srcRank, IsBf16 ? params.symmetric.input : params.symmetric.quantizedInput) +
           size_t(route.tokenIdx) * rowBytes;
  if constexpr (RequiresLoadScale<KernelParams>) {
    sourceScale = peerAt<uint8_t>(params, route.srcRank, params.symmetric.quantizedInputScale) +
                  size_t(route.tokenIdx) * sourceScaleStride(hidden);
  }
}

template <bool IsBf16, class KernelParams>
MSCCLPP_DEVICE_INLINE void resolveLocalGatherSource(const KernelParams& params, const Route& route, int hidden,
                                                    int rowBytes, const uint8_t* directInput,
                                                    const uint8_t* directInputScale, int nRuntimeTokens,
                                                    const uint8_t*& source, const uint8_t*& sourceScale) {
  const size_t sourceRow = size_t(route.srcRank) * nRuntimeTokens + route.tokenIdx;
  const uint8_t* inputBase =
      directInput ? directInput
                  : at<uint8_t>(params.local, IsBf16 ? params.symmetric.input : params.symmetric.quantizedInput);
  source = inputBase + sourceRow * rowBytes;
  if constexpr (RequiresLoadScale<KernelParams>) {
    const int scaleStride = directInputScale ? (hidden / MxfpScaleBlockSize) : sourceScaleStride(hidden);
    const uint8_t* scaleBase =
        directInputScale ? directInputScale : at<uint8_t>(params.local, params.symmetric.quantizedInputScale);
    sourceScale = scaleBase + sourceRow * scaleStride;
  }
}

template <bool LocalGather, class KernelParams>
MSCCLPP_DEVICE_INLINE void resolveDispatchRouteSource(const KernelParams& params, const Route& route, int hidden,
                                                      int rowBytes, const uint8_t* directInput,
                                                      const uint8_t* directInputScale, int nRuntimeTokens,
                                                      const uint8_t*& source, const uint8_t*& sourceScale) {
  constexpr bool IsBf16 = KernelParams::Activation == ActivationDtype::Bf16;
  if constexpr (LocalGather) {
    resolveLocalGatherSource<IsBf16>(params, route, hidden, rowBytes, directInput, directInputScale, nRuntimeTokens,
                                     source, sourceScale);
  } else {
    resolvePeerRouteSource<IsBf16>(params, route, hidden, rowBytes, source, sourceScale);
  }
}

// A warp's forward-scanning cursor over up to WARP_SIZE experts in tile order. Lane i describes position
// batchFirstExpertIdx + i. A dispatch group is DispatchWarps consecutive rows of a tile, and only groups with live
// rows are counted.
struct DispatchCursor {
  int batchFirstExpertIdx;     // warp-uniform: first local expert in the current warp batch
  int batchEndGroupIdx;        // warp-uniform: first dispatch group after the current warp batch
  int expertFirstGroupIdx;     // per-lane: first dispatch group of this lane's expert
  int expertFirstTileIdx;      // per-lane: first tile of this lane's expert
  int expertNumGroupsPerTile;  // per-lane: dispatch groups per non-final tile of this lane's expert
  int expertNumTokens;         // per-lane: bounds for the tail group's live rows
};

// Load a warp batch of experts starting at batchFirstExpertIdx, whose groups start at batchFirstGroupIdx. All lanes of
// the warp must call this.
template <class PartitionPolicy, int DispatchWarps, bool Packed, int BatchLanes = WARP_SIZE>
MSCCLPP_DEVICE_INLINE DispatchCursor loadDispatchCursor(const Workspace& workspace, int numLocalExperts,
                                                        int batchFirstExpertIdx, int batchFirstGroupIdx, int laneIdx) {
  const int expertIdx = batchFirstExpertIdx + laneIdx;
  const int numExpertTokens = expertIdx < numLocalExperts ? workspace.numTokensPerExpert[expertIdx] : 0;
  const int numGroupsPerTile = PartitionPolicy::template numDispatchGroupsPerTile<DispatchWarps>(numExpertTokens);
  // The packed path uses balanced tiles aligned to a whole number of groups.
  const int numExpertGroups = Packed || BatchLanes < WARP_SIZE
                                  ? (numExpertTokens + DispatchWarps - 1) / DispatchWarps
                                  : PartitionPolicy::template numDispatchGroups<DispatchWarps>(numExpertTokens);
  int scan = numExpertGroups;
#pragma unroll
  for (int distance = 1; distance < BatchLanes; distance *= 2) {
    int other = __shfl_up_sync(0xffffffff, scan, distance);
    if (laneIdx >= distance) scan += other;
  }
  DispatchCursor cursor;
  cursor.batchFirstExpertIdx = batchFirstExpertIdx;
  cursor.batchEndGroupIdx = batchFirstGroupIdx + __shfl_sync(0xffffffff, scan, BatchLanes - 1);
  cursor.expertFirstGroupIdx = batchFirstGroupIdx + scan - numExpertGroups;
  cursor.expertFirstTileIdx =
      expertIdx < numLocalExperts ? workspace.firstRouteIdxPerExpert[expertIdx] / PartitionPolicy::TileN : 0;
  cursor.expertNumGroupsPerTile = numGroupsPerTile;
  cursor.expertNumTokens = numExpertTokens;
  return cursor;
}

// Map a live group to its tile and its group within the tile. Groups must arrive in increasing order, so the cursor
// only moves forward. Returns false past the last live group. All lanes of the warp must call this.
template <class PartitionPolicy, int DispatchWarps, bool Packed>
MSCCLPP_DEVICE_INLINE bool mapGroupToTile(const Workspace& workspace, int numLocalExperts, DispatchCursor& cursor,
                                          int dispatchGroupIdx, int laneIdx, int& tileIdx, int& groupIdxInTile,
                                          int& nTileRows) {
  constexpr int numGroupsPerFullTile = (PartitionPolicy::TileN + DispatchWarps - 1) / DispatchWarps;
  while (dispatchGroupIdx >= cursor.batchEndGroupIdx) {
    const int nextExpertIdx = cursor.batchFirstExpertIdx + WARP_SIZE;
    if (nextExpertIdx >= numLocalExperts) return false;
    cursor = loadDispatchCursor<PartitionPolicy, DispatchWarps, Packed>(workspace, numLocalExperts, nextExpertIdx,
                                                                        cursor.batchEndGroupIdx, laneIdx);
  }
  // The group belongs to the last expert whose first group does not follow it, which skips experts without rows.
  const unsigned int startedExperts =
      __ballot_sync(0xffffffff, cursor.batchFirstExpertIdx + laneIdx < numLocalExperts &&
                                    dispatchGroupIdx >= cursor.expertFirstGroupIdx);
  const int expertLane = (WARP_SIZE - 1) - __clz(startedExperts);
  const int expertGroup = dispatchGroupIdx - __shfl_sync(0xffffffff, cursor.expertFirstGroupIdx, expertLane);
  const int groupsPerTile = PartitionPolicy::HasUniformFullTiles
                                ? numGroupsPerFullTile
                                : __shfl_sync(0xffffffff, cursor.expertNumGroupsPerTile, expertLane);
  tileIdx = __shfl_sync(0xffffffff, cursor.expertFirstTileIdx, expertLane) + expertGroup / groupsPerTile;
  groupIdxInTile = expertGroup % groupsPerTile;
  if constexpr (Packed) {
    // Avoid a dependent tokenTiles read before the peer request.
    const int tokens = __shfl_sync(0xffffffff, cursor.expertNumTokens, expertLane);
    nTileRows = min(groupsPerTile * DispatchWarps, tokens - (expertGroup - groupIdxInTile) * DispatchWarps);
  } else {
    nTileRows = workspace.tokenTiles[tileIdx].numTokens;
  }
  return true;
}

template <int DispatchStages, class Schedule, class Storage>
MSCCLPP_DEVICE_INLINE void initDispatchStorage(Storage& sharedStorage, int warpIdx, int laneIdx) {
#if MSCCLPP_BULK_AVAILABLE
  if (warpIdx >= Schedule::DispatchBegin && warpIdx < Schedule::DispatchEnd) {
    const int localWarp = warpIdx - Schedule::DispatchBegin;
    constexpr int NumBarriers = std::extent_v<decltype(sharedStorage.dispatch.barriers), 1>;
    static_assert(NumBarriers >= DispatchStages && NumBarriers <= WARP_SIZE);
    if (laneIdx < NumBarriers) sharedStorage.dispatch.barriers[localWarp][laneIdx].relaxedInit();
  }
#endif
}

template <class KernelParams, class Storage>
  requires(!RequiresLoadScale<KernelParams>)
MSCCLPP_DEVICE_INLINE void issueDispatchChunkLoad(Storage& sharedStorage, int localWarp, int stage,
                                                  const uint8_t* source, const uint8_t*, int byteOffset, int bytes,
                                                  BulkBarrier& barrier) {
#if MSCCLPP_BULK_AVAILABLE
  barrier.arriveAndExpect(bytes);
  bulkLoad(sharedStorage.dispatch.tiles[localWarp][stage], source + byteOffset, bytes, barrier);
#endif
}

template <class KernelParams, class Storage>
  requires RequiresLoadScale<KernelParams>
MSCCLPP_DEVICE_INLINE void issueDispatchChunkLoad(Storage& sharedStorage, int localWarp, int stage,
                                                  const uint8_t* source, const uint8_t* sourceScale, int byteOffset,
                                                  int bytes, BulkBarrier& barrier) {
#if MSCCLPP_BULK_AVAILABLE
  const int scaleBytes = alignedMxfpScaleBytes(bytes);
  barrier.arriveAndExpect(bytes + scaleBytes);
  bulkLoad(sharedStorage.dispatch.tiles[localWarp][stage], source + byteOffset, bytes, barrier);
  bulkLoad(sharedStorage.dispatch.scales[localWarp][stage], sourceScale + (byteOffset / MxfpScaleBlockSize), scaleBytes,
           barrier);
#endif
}

template <bool LocalGather, int DispatchBytes, int NumStages, class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void issueRouteChunkLoad(const KernelParams& params, Storage& sharedStorage, const Route& route,
                                               int localWarp, int chunkIdx, int hidden, int rowBytes,
                                               int nRuntimeTokens, const uint8_t* directInput,
                                               const uint8_t* directInputScale) {
  const uint8_t* source = nullptr;
  const uint8_t* sourceScale = nullptr;
  resolveDispatchRouteSource<LocalGather>(params, route, hidden, rowBytes, directInput, directInputScale,
                                          nRuntimeTokens, source, sourceScale);
  const int stage = NumStages == 2 ? (chunkIdx & 1) : 0;
  const int byteOffset = chunkIdx * DispatchBytes;
  const int bytes = min(DispatchBytes, rowBytes - byteOffset);
  issueDispatchChunkLoad<KernelParams>(sharedStorage, localWarp, stage, source, sourceScale, byteOffset, bytes,
                                       sharedStorage.dispatch.barriers[localWarp][stage]);
}

template <class KernelParams, class DispatchStorage>
  requires(!RequiresLoadScale<KernelParams>)
MSCCLPP_DEVICE_INLINE void storeDispatchChunkScales(const KernelParams&, const DispatchStorage&, int, int, int, int,
                                                    int, int) {}

template <class KernelParams, class DispatchStorage>
  requires RequiresLoadScale<KernelParams>
MSCCLPP_DEVICE_INLINE void storeDispatchChunkScales(const KernelParams& params, const DispatchStorage& dispatch,
                                                    int localWarp, int stage, int laneIdx, int storageRow,
                                                    int byteOffset, int bytes) {
  __syncwarp();
  const int k = 4 * laneIdx;
  if (k < bytes / MxfpScaleBlockSize) {
    const size_t offset = params.fc1.layout_SFB(storageRow, byteOffset + k * MxfpScaleBlockSize, 0);
    *reinterpret_cast<uint32_t*>(params.workspace.inputScales + offset) =
        *reinterpret_cast<const uint32_t*>(dispatch.scales[localWarp][stage] + k);
  }
  hal::fenceAsyncProxyGlobal();
  __syncwarp();
}

// Prefetches up to NumStages initial chunks of `rowIdx` and records its route weight. Must be called convergently by
// all lanes of the warp when `rowInTile < nTileRows`; returns false if the route slot is unrouted (`rank < 0`).
template <bool LocalGather, int DispatchBytes, int NumStages, class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE bool prefetchDispatchRow(const KernelParams& params, Storage& sharedStorage, int localWarp,
                                               int laneIdx, int rowIdx, int nChunks, int hidden, int rowBytes,
                                               int nRuntimeTokens, const uint8_t* directInput,
                                               const uint8_t* directInputScale, const float* directScores) {
#if MSCCLPP_BULK_AVAILABLE
  const auto& workspace = params.workspace;
  bool hasRow = true;
  if (laneIdx == 0) {
    const Route route = workspace.routes[rowIdx];
    if (route.srcRank < 0) {
      hasRow = false;
    } else {
      bulkFence();
#pragma unroll
      for (int stage = 0; stage < NumStages; ++stage) {
        if (stage < nChunks) {
          issueRouteChunkLoad<LocalGather, DispatchBytes, NumStages>(params, sharedStorage, route, localWarp, stage,
                                                                     hidden, rowBytes, nRuntimeTokens, directInput,
                                                                     directInputScale);
        }
      }
      if (!params.config.combineRouteWeights) {
        workspace.routes[rowIdx].weight = resolveRouteWeight<LocalGather>(params, route, directScores, nRuntimeTokens);
      }
    }
  }
  return __shfl_sync(0xffffffff, int(hasRow), 0) != 0;
#else
  return false;
#endif
}

// Waits for `chunkIdx` to arrive in shared memory, stores tile data (and MXFP8 scales if required) to global workspace,
// and prefetches `chunkIdx + NumStages` before waiting for the global bulk store to finish.
template <bool LocalGather, int DispatchBytes, int NumStages, class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void transferDispatchRowChunk(const KernelParams& params, Storage& sharedStorage, int localWarp,
                                                    int laneIdx, int rowIdx, int chunkIdx, int nChunks, int hidden,
                                                    int rowBytes, uint32_t& loadPhaseBits, int nRuntimeTokens,
                                                    const uint8_t* directInput, const uint8_t* directInputScale) {
#if MSCCLPP_BULK_AVAILABLE
  const auto& workspace = params.workspace;
  auto& dispatch = sharedStorage.dispatch;
  const int stage = NumStages == 2 ? (chunkIdx & 1) : 0;
  const int byteOffset = chunkIdx * DispatchBytes;
  const int bytes = min(DispatchBytes, rowBytes - byteOffset);
  const int dstRow = storageRowIdx<typename KernelParams::Tiles>(rowIdx);

  if (laneIdx == 0) {
    uint32_t phase = (loadPhaseBits >> stage) & 1u;
    dispatch.barriers[localWarp][stage].wait(phase, SpinLimit);
    loadPhaseBits ^= (1u << stage);
    bulkStore(workspace.inputActivations + size_t(dstRow) * rowBytes + byteOffset, dispatch.tiles[localWarp][stage],
              bytes);
    bulkStoreCommit();
    bulkFence();
  }

  storeDispatchChunkScales(params, dispatch, localWarp, stage, laneIdx, dstRow, byteOffset, bytes);

  if (laneIdx == 0) {
    if (chunkIdx + NumStages < nChunks) {
      const Route route = workspace.routes[rowIdx];
      bulkStoreWaitSource();
      bulkFence();
      issueRouteChunkLoad<LocalGather, DispatchBytes, NumStages>(params, sharedStorage, route, localWarp,
                                                                 chunkIdx + NumStages, hidden, rowBytes, nRuntimeTokens,
                                                                 directInput, directInputScale);
    }
    bulkStoreWait();
  }
#endif
}

#if MSCCLPP_BULK_AVAILABLE

// Lane zero owns the source for one live row, including donated rows.
struct PackedDispatchSource {
  const PackedInputRow* row;
  int slot;

  template <class Dispatch>
  MSCCLPP_DEVICE_INLINE void issue(Dispatch& dispatch, int warp, int stage, int chunk) const {
    auto& barrier = dispatch.barriers[warp][stage];
    constexpr int Bytes = sizeof(PackedInputRecord);
    barrier.arriveAndExpect(Bytes);
    bulkLoad(&dispatch.records[warp][stage], &row->chunks[chunk], Bytes, barrier);
  }
};

template <class KernelParams, class Dispatch>
MSCCLPP_DEVICE_INLINE PackedDispatchSource prefetchPackedRow(const KernelParams& params, Dispatch& dispatch,
                                                             uint64_t peer, int warp, int lane, int rowIdx, int group,
                                                             int helperFirstGroup) {
  PackedRouteWord route{};
  if (lane == 0) {
    if (KernelParams::SplitExpert && group >= helperFirstGroup) {
      // The helper is last in dispatch order. Consume exactly once using the
      // compact suffix index, not the physical row (which includes padding).
      const int row = (group - helperFirstGroup) * KernelParams::Collective::DispatchWarps + warp;
      auto* inbox = at<SplitInbox>(params.local, params.symmetric.splitInbox);
      route.bits = consumeSplitWord(inbox->routes + row);
      params.workspace.routeWords[rowIdx] = route;
    } else {
      route = params.workspace.routeWords[rowIdx];
    }
  }
  const auto* base = reinterpret_cast<const PackedInputRow*>(__shfl_sync(0xffffffff, peer, route.rank()));
  PackedDispatchSource source{};
  if (lane == 0) {
    source = {base + route.token(), route.slot()};
    bulkFence();
#pragma unroll
    for (int i = 0; i < Dispatch::NumStages; ++i) source.issue(dispatch, warp, i, i);
  }
  return source;
}

template <class KernelParams, class Dispatch>
MSCCLPP_DEVICE_INLINE void transferPackedChunk(const KernelParams& params, Dispatch& dispatch, int warp, int lane,
                                               int tile, int row, int chunk, uint32_t& phases,
                                               const PackedDispatchSource& source) {
  using B = W4ActivationPanels;
  using Record = PackedInputRecord;
  static_assert(Record::Bytes == 16 * B::K && KernelParams::Tiles::TokenStride == KernelParams::Tiles::N);
  const int stage = Dispatch::NumStages == 2 ? chunk : 0;
  const int byteOffset = chunk * Record::Bytes;
  const auto& record = dispatch.records[warp][stage];
  if (lane == 0) {
    uint32_t phase = (phases >> stage) & 1u;
    dispatch.barriers[warp][stage].wait(phase, SpinLimit);
    phases ^= 1u << stage;
    bulkFence();
    if (chunk == 0) params.workspace.routeScores[row] = record.scores[source.slot];
  }
  __syncwarp();
  // Elect after the peer load. Only the 2048 value bytes enter the tensor store.
  const bool issuer = hal::electOneSync();
  if (issuer) {
    const uint32_t data = uint32_t(__cvta_generic_to_shared(record.data));
    const int plane = B::plane(tile, Record::Hidden / B::K, byteOffset / B::K);
    scal::cuda::sm100::tma_store_3d_cta(&params.fc1.tmaStoreB, data, 0, B::row(tile, row), plane);
    bulkStoreCommit();
  }
  const int k = 4 * lane;
  const bool live = k < Record::Groups;
  const uint32_t word = live ? *reinterpret_cast<const uint32_t*>(record.scales + k) : 0;
  if constexpr (Dispatch::NumStages == 1) {
    if (chunk == 0) {
      // Retire the issuer's source reads and all scale reads before refilling
      // the sole N256 slot. Overlap the second peer load with the scatter.
      if (issuer) bulkStoreWaitSource();
      __syncwarp();
      if (lane == 0) {
        bulkFence();
        source.issue(dispatch, warp, stage, 1);
      }
    }
  }
  if (live) {
    const size_t offset = params.fc1.layout_SFB(row, byteOffset + k * MxfpScaleBlockSize, 0);
    *reinterpret_cast<uint32_t*>(params.workspace.inputScales + offset) = word;
  }
  hal::fenceAsyncProxyGlobal();
  // Hand completion (including the elected issuer) back to lane zero before release.
  bulkStoreWait();
  __syncwarp();
}

#endif  // MSCCLPP_BULK_AVAILABLE

constexpr uint32_t DispatchPublishBarrier = hal::FirstUserBarrierId + 2u;

template <class Types, class DispatchStorage>
MSCCLPP_DEVICE_INLINE void publishDispatchChunk(DispatchStorage& dispatch, int localWarp, int laneIdx, int* readyFlag,
                                                bool hasRow, uint32_t slot) {
#if MSCCLPP_BULK_AVAILABLE
  // Every dispatch warp arrives, including padded rows; only live rows contribute to readiness.
  if (laneIdx == 0) dispatch.liveRows[slot][localWarp] = uint32_t(hasRow);
  hal::namedBarrierSync(Types::DispatchWarps * WARP_SIZE, DispatchPublishBarrier);
  if (localWarp == 0 && laneIdx == 0) {
    uint32_t nLiveRows = 0;
#pragma unroll
    for (int w = 0; w < Types::DispatchWarps; ++w) {
      nLiveRows += dispatch.liveRows[slot][w];
    }
    if (nLiveRows) hal::atomicAddGlobalRelease(readyFlag, nLiveRows);
  }
#endif
}

template <class Policy, class Types, class DispatchStorage>
concept DispatchPublishPolicy = requires(DispatchStorage& dispatch, int localWarp, int laneIdx, int* readyFlag,
                                         bool hasRow, uint32_t& publicationPhase) {
  { Policy::SkipInactiveRowEarly } -> std::convertible_to<bool>;
  Policy::template publishChunk<Types>(dispatch, localWarp, laneIdx, readyFlag, hasRow, publicationPhase);
};

// Coalesces chunk-readiness arrivals of all CTA dispatch warps via a hardware named barrier before one leader updates
// global state.
struct CoalescedDispatchPublishPolicy {
  static constexpr bool SkipInactiveRowEarly = false;

  template <class Types, class DispatchStorage>
  MSCCLPP_DEVICE_INLINE static void publishChunk(DispatchStorage& dispatch, int localWarp, int laneIdx, int* readyFlag,
                                                 bool hasRow, uint32_t& publicationPhase) {
    const uint32_t slot = publicationPhase & 1u;
    publicationPhase ^= 1u;
    publishDispatchChunk<Types>(dispatch, localWarp, laneIdx, readyFlag, hasRow, slot);
  }
};

// Publishes chunk readiness directly from each active dispatch warp without intra-CTA shared-memory coalescing.
struct PerWarpDispatchPublishPolicy {
  static constexpr bool SkipInactiveRowEarly = true;

  template <class Types, class DispatchStorage>
  MSCCLPP_DEVICE_INLINE static void publishChunk(DispatchStorage&, int, int laneIdx, int* readyFlag, bool hasRow,
                                                 uint32_t&) {
    if (laneIdx == 0 && hasRow) hal::atomicAddGlobalRelease(readyFlag);
  }
};

template <class KernelParams>
using SelectDispatchPublishPolicy =
    std::conditional_t<!KernelParams::WeightMxfp4 || KernelParams::Collective::DispatchWarps >= 4,
                       CoalescedDispatchPublishPolicy, PerWarpDispatchPublishPolicy>;

template <class PublishPolicy, bool LocalGather, int DispatchBytes, class KernelParams, class Storage>
  requires DispatchPublishPolicy<PublishPolicy, typename KernelParams::Collective,
                                 std::remove_reference_t<decltype(std::declval<Storage&>().dispatch)>>
MSCCLPP_DEVICE_INLINE void stageExpertTokensWithPolicy(const KernelParams& params, Storage& sharedStorage,
                                                       int localWarp, int laneIdx, int hidden, int rowBytes,
                                                       int nChunks, int nLocalExperts, DispatchCursor cursor,
                                                       uint64_t peer, int nRuntimeTokens, const uint8_t* directInput,
                                                       const uint8_t* directInputScale, const float* directScores) {
#if MSCCLPP_BULK_AVAILABLE
  using Types = typename KernelParams::Collective;
  using DispatchStorage = std::remove_reference_t<decltype(sharedStorage.dispatch)>;
  constexpr int TileN = KernelParams::Tiles::N;
  constexpr int nDispatchGroupsPerTile = (TileN + Types::DispatchWarps - 1) / Types::DispatchWarps;
  constexpr int NumStages = DispatchStorage::NumStages;
  static_assert(NumStages == 1 || NumStages == 2);
  static_assert(NumStages == std::extent_v<decltype(sharedStorage.dispatch.barriers), 1>);

  const auto& workspace = params.workspace;
  uint32_t publicationPhase = 0;
  uint32_t loadPhaseBits = 0;

  using PartitionPolicy = SelectTokenTilePolicy<KernelParams>;
  constexpr bool Packed = KernelParams::PackedRoutes;
  constexpr bool PowerOfTwoGroups = (nDispatchGroupsPerTile & (nDispatchGroupsPerTile - 1)) == 0;
  // The packed split cursor has four owned experts, then the helper. Group
  // indices are compact even where 240 live rows occupy a 256-row tile.
  const int helperFirstGroup =
      Packed && KernelParams::SplitExpert ? __shfl_sync(0xffffffff, cursor.expertFirstGroupIdx, 4) : 0;
  for (int dispatchGroupIdx = blockIdx.x;; dispatchGroupIdx += gridDim.x) {
    int tileIdx = 0;
    int groupIdxInTile = 0;
    int nTileRows;
    if (!mapGroupToTile<PartitionPolicy, Types::DispatchWarps, Packed>(
            workspace, nLocalExperts, cursor, dispatchGroupIdx, laneIdx, tileIdx, groupIdxInTile, nTileRows)) {
      break;
    }
    // Only full power-of-two tiles are swizzled, so a tail tile's live groups stay first.
    if constexpr (PowerOfTwoGroups) {
      if (nTileRows == TileN) groupIdxInTile ^= tileIdx & (nDispatchGroupsPerTile - 1);
    }
    const int firstRowInGroup = groupIdxInTile * Types::DispatchWarps;
    // A group covers one row per dispatch warp. Skip groups fully past the live rows; under coalesced publication,
    // padded tail warps in a partially live group still arrive with hasRow=false.
    if (firstRowInGroup >= nTileRows) continue;

    const int rowInTile = firstRowInGroup + localWarp;
    const int rowIdx = tileIdx * TileN + rowInTile;
    bool hasRow = rowInTile < nTileRows;
    if constexpr (PublishPolicy::SkipInactiveRowEarly) {
      if (!hasRow) continue;
    }
    PackedDispatchSource source{};
    if constexpr (Packed) {
      // Packed routing compacts only unmasked slots; every live row has a source.
      static_assert(!LocalGather && RequiresLoadScale<KernelParams> && PublishPolicy::SkipInactiveRowEarly);
      source = prefetchPackedRow(params, sharedStorage.dispatch, peer, localWarp, laneIdx, rowIdx, dispatchGroupIdx,
                                 helperFirstGroup);
    } else if (hasRow) {
      hasRow = prefetchDispatchRow<LocalGather, DispatchBytes, NumStages>(
          params, sharedStorage, localWarp, laneIdx, rowIdx, nChunks, hidden, rowBytes, nRuntimeTokens, directInput,
          directInputScale, directScores);
      if constexpr (PublishPolicy::SkipInactiveRowEarly) {
        if (!hasRow) continue;
      }
    }

    for (int chunkIdx = 0; chunkIdx < nChunks; ++chunkIdx) {
      if constexpr (Packed) {
        transferPackedChunk(params, sharedStorage.dispatch, localWarp, laneIdx, tileIdx, rowIdx, chunkIdx,
                            loadPhaseBits, source);
      } else if (hasRow) {
        transferDispatchRowChunk<LocalGather, DispatchBytes, NumStages>(
            params, sharedStorage, localWarp, laneIdx, rowIdx, chunkIdx, nChunks, hidden, rowBytes, loadPhaseBits,
            nRuntimeTokens, directInput, directInputScale);
      }
      int* readyFlag = laneIdx == 0 ? inputChunkReadyFlag<Types>(workspace, hidden, tileIdx, chunkIdx) : nullptr;
      PublishPolicy::template publishChunk<Types>(sharedStorage.dispatch, localWarp, laneIdx, readyFlag, hasRow,
                                                  publicationPhase);
      __syncwarp();
    }
  }

  if (laneIdx == 0) {
#pragma unroll
    for (int stage = 0; stage < NumStages; ++stage) {
      sharedStorage.dispatch.barriers[localWarp][stage].invalidate();
    }
  }
#endif
}

template <bool LocalGather, int Hidden, int DispatchBytes, int DispatchStages, class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void stageExpertTokens(const KernelParams& params, Storage& sharedStorage, int localWarp,
                                             int nRuntimeTokens = 0, const uint8_t* directInput = nullptr,
                                             const uint8_t* directInputScale = nullptr,
                                             const float* directScores = nullptr) {
#if MSCCLPP_BULK_AVAILABLE
  using Types = typename KernelParams::Collective;
  using DispatchStorage = std::remove_reference_t<decltype(sharedStorage.dispatch)>;
  constexpr bool Packed = KernelParams::PackedRoutes;
  using PublishPolicy =
      std::conditional_t<Packed, PerWarpDispatchPublishPolicy, SelectDispatchPublishPolicy<KernelParams>>;
  static_assert(Hidden >= 0);
  static_assert(DispatchStages <= DispatchStorage::NumStages);
  if constexpr (Packed) {
    static_assert(Types::BalancedTokenTiles && Hidden == PackedInputRecord::Hidden);
    static_assert(DispatchBytes == PackedInputRecord::Bytes && DispatchStages <= PackedInputRow::Chunks);
  } else {
    static_assert(DispatchBytes == sizeof(sharedStorage.dispatch.tiles[0][0]));
    static_assert(alignedMxfpScaleBytes(DispatchBytes) <= sizeof(sharedStorage.dispatch.scales[0][0]));
  }
  constexpr int ElemBytes = KernelParams::Activation == ActivationDtype::Bf16 ? sizeof(__bfloat16) : sizeof(uint8_t);
  using PartitionPolicy = SelectTokenTilePolicy<KernelParams>;
  const int laneIdx = threadIdx.x % WARP_SIZE;
  const int hidden = Hidden > 0 ? Hidden : params.config.hidden;
  const int rowBytes = hidden * ElemBytes;
  const int nChunks = (rowBytes + DispatchBytes - 1) / DispatchBytes;
  const int nLocalExperts = Packed ? 4 + int(KernelParams::SplitExpert) : params.executionExperts();
  // One peer per lane, prefetched alongside the expert metadata on EP32.
  const uint64_t peer = Packed ? params.peers[laneIdx] + params.symmetric.quantizedInput : 0;
  constexpr int BatchLanes = KernelParams::StripedRoutes ? 5 : WARP_SIZE;
  const DispatchCursor cursor = loadDispatchCursor<PartitionPolicy, Types::DispatchWarps, Packed, BatchLanes>(
      params.workspace, nLocalExperts, 0, 0, laneIdx);
  stageExpertTokensWithPolicy<PublishPolicy, LocalGather, DispatchBytes>(
      params, sharedStorage, localWarp, laneIdx, hidden, rowBytes, nChunks, nLocalExperts, cursor, peer, nRuntimeTokens,
      directInput, directInputScale, directScores);
#endif
}

template <int Hidden, int DispatchBytes, int DispatchStages, class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void dispatchTokens(const KernelParams& params, Storage& sharedStorage, int localWarp) {
  stageExpertTokens<false, Hidden, DispatchBytes, DispatchStages>(params, sharedStorage, localWarp);
}

template <int Hidden, int DispatchBytes, int DispatchStages, class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void gatherLocalTokens(const KernelParams& params, Storage& sharedStorage, int localWarp,
                                             int nRuntimeTokens, const uint8_t* directInput,
                                             const uint8_t* directInputScale, const float* directScores) {
  stageExpertTokens<true, Hidden, DispatchBytes, DispatchStages>(params, sharedStorage, localWarp, nRuntimeTokens,
                                                                 directInput, directInputScale, directScores);
}

template <int Hidden, int DispatchBytes, int DispatchStages, class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void runDispatchRole(const KernelParams& params, Storage& sharedStorage, int warpIdx,
                                           int nRuntimeTokens = 0, const void* directInput = nullptr,
                                           const uint8_t* directInputScale = nullptr,
                                           const float* directScores = nullptr) {
  using Schedule = typename KernelParams::Collective::WarpSchedule;
  if (warpIdx >= Schedule::DispatchBegin && warpIdx < Schedule::DispatchEnd) {
    traceKernel(KernelTracePhase::Dispatch, true);
    if constexpr (KernelParams::PackedRoutes)
      dispatchTokens<Hidden, DispatchBytes, DispatchStages>(params, sharedStorage, warpIdx - Schedule::DispatchBegin);
    else if (params.config.computeOnly)
      gatherLocalTokens<Hidden, DispatchBytes, DispatchStages>(params, sharedStorage, warpIdx - Schedule::DispatchBegin,
                                                               nRuntimeTokens, static_cast<const uint8_t*>(directInput),
                                                               directInputScale, directScores);
    else
      dispatchTokens<Hidden, DispatchBytes, DispatchStages>(params, sharedStorage, warpIdx - Schedule::DispatchBegin);
    traceKernel(KernelTracePhase::Dispatch, false);
  }
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_DISPATCH_CUH_
