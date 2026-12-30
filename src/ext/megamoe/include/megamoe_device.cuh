// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_DEVICE_CUH_
#define MSCCLPP_EXT_MEGAMOE_DEVICE_CUH_

#include <cstddef>
#include <cstdint>
#include <mscclpp/bulk_device.hpp>
#include <mscclpp/gpu_data_types.hpp>
#include <mscclpp/gpu_utils.hpp>
#include <mscclpp/memory_channel_device.hpp>
#include <mscclpp/packet_device.hpp>
#include <type_traits>

#include "hal/pipeline.cuh"
#include "hal/primitives.cuh"
#include "hal/tcgen05.cuh"
#include "megamoe_kernel.hpp"
#include "megamoe_trace.cuh"

namespace mscclpp::megamoe {

constexpr int MinTransferRegisters = 32;
constexpr int LocalTokenAlignment = 64;
using hal::SpinLimit;

template <WeightDtype WeightType, bool Local = false>
struct KernelLaunchConfig;

template <>
struct KernelLaunchConfig<WeightDtype::Mxfp4, false> {
  static constexpr int NumThreads = W4NumWarps * WARP_SIZE;
  static constexpr int TmemColumns = hal::ActiveArch::TmemColumns;
  static constexpr int EntryRegisters = 128;

  static constexpr bool validRegisterBudget(int epilogueWarps, int epilogueRegisters, int transferRegisters) {
    const int epilogueThreads = epilogueWarps * WARP_SIZE;
    constexpr int NonEpilogueComputeThreads = 128;
    const int dispatchThreads = NumThreads - epilogueThreads - NonEpilogueComputeThreads;
    return dispatchThreads >= 0 && epilogueThreads * epilogueRegisters + NonEpilogueComputeThreads * transferRegisters +
                                           dispatchThreads * MinTransferRegisters <=
                                       NumThreads * EntryRegisters;
  }
};

static_assert(KernelLaunchConfig<WeightDtype::Mxfp4>::validRegisterBudget(W4EpilogueWarps, W4EpilogueRegisters,
                                                                          W4TransferRegisters));

template <bool Local>
struct KernelLaunchConfig<WeightDtype::Mxfp8, Local> {
  static constexpr int NumThreads = W8A16WarpSchedule<Local>::NumWarps * WARP_SIZE;
  static constexpr int TmemColumns = hal::ActiveArch::TmemColumns;
  static constexpr int EntryRegisters = Local ? 168 : 128;
  static constexpr int ComputeRegisters = Local ? 232 : 224;
  static_assert(!Local ||
                256 * ComputeRegisters + (NumThreads - 256) * MinTransferRegisters <= NumThreads * EntryRegisters);
};

constexpr uint64_t BulkReduceRingDepth = 2;

struct Control {
  uint64_t epoch;
  int numTokenTiles;
  uint32_t residentGridSyncState;
  int slotDirtyTokens[BulkReduceRingDepth];
  uint32_t nextTask;
  int donateExpert;
  static constexpr int MaxHelpers = 6;
  unsigned helperStart[MaxHelpers];  // suffix row << 5 | rank; unused entries are zero
  int copyWarpsDone[2];              // One reporting warp per CTA for stripes, all copy warps otherwise.
  unsigned helperMask;
  unsigned fullMask;
  uint64_t shadowEpoch;
};

// The peer replica and donor's private shadow have identical packed layouts,
// including the scale bytes consumed directly by W4ScaleLayout.
struct alignas(128) SplitWeights {
  static constexpr int Plane = 4096 * 6656;
  uint8_t fc1[Plane];
  uint8_t fc1Scale[Plane / 16];
  uint8_t fc2[Plane / 2];
  uint8_t fc2Scale[Plane / 32];
};

struct alignas(256) SplitInbox {
  static constexpr int MaxRows = 8192;
  uint32_t loads[32];
  uint64_t ready[2];
  alignas(128) uint32_t routes[MaxRows];
  SplitWeights weights;
};

// Routing exchanges a rank's routes in chunks of one route per kernel thread; even an empty batch has one chunk.
constexpr int RouteChunk = KernelLaunchConfig<WeightDtype::Mxfp4>::NumThreads;

__host__ __device__ constexpr int numRouteChunks(int routes) {
  return routes > RouteChunk ? routes / RouteChunk + (routes % RouteChunk != 0) : 1;
}

struct alignas(16) Route {
  int srcRank;
  int tokenIdx;
  int slotIdx;
  float weight;
};

struct alignas(8) TokenTile {
  int16_t expertIdx;
  int16_t numTokens;
  int16_t tileIdxInGroup;
  // Packs log2(tile-group size) in the low bits and the weight L2 eviction flag in bit 8.
  int16_t packedFlags;

  static constexpr int TileGroupSizeLog2Mask = 0x7f;
  static constexpr int16_t WeightEvictNormalFlag = int16_t(1 << 8);

  __host__ __device__ static constexpr TokenTile make(int expertIdx, int numTokens, int tileIdxInGroup = 0,
                                                      int tileGroupSizeLog2 = 0, bool weightEvictNormal = false) {
    return TokenTile{int16_t(expertIdx), int16_t(numTokens), int16_t(tileIdxInGroup),
                     int16_t(tileGroupSizeLog2 | (weightEvictNormal ? WeightEvictNormalFlag : 0))};
  }

  __host__ __device__ constexpr int tileGroupSizeLog2() const { return int(packedFlags) & TileGroupSizeLog2Mask; }

  __host__ __device__ constexpr bool weightEvictNormal() const { return (packedFlags & WeightEvictNormalFlag) != 0; }
};

static_assert(sizeof(TokenTile) == sizeof(uint2));

// Partitions an expert's routed tokens into greedy full MaxTokensPerTile tiles followed by one tail tile,
// placing each tile at a TileN-row workspace pitch.
template <int TileN_, int MaxTokensPerTile_ = TileN_>
struct GreedyTokenTilePolicy {
  static constexpr int TileN = TileN_;
  static constexpr int MaxTokensPerTile = MaxTokensPerTile_;
  static constexpr bool HasUniformFullTiles = (MaxTokensPerTile == TileN);
  static_assert(MaxTokensPerTile > 0 && MaxTokensPerTile <= TileN);

  __host__ __device__ static constexpr int numTiles(int nExpertTokens) {
    return (nExpertTokens + MaxTokensPerTile - 1) / MaxTokensPerTile;
  }

  __host__ __device__ static constexpr int numTokensPerTile(int) { return MaxTokensPerTile; }

  __host__ __device__ static constexpr int numTokensInTile(int nExpertTokens, int tileIdxInExpert, int) {
    const int remaining = nExpertTokens - tileIdxInExpert * MaxTokensPerTile;
    return remaining < MaxTokensPerTile ? remaining : MaxTokensPerTile;
  }

  __host__ __device__ static constexpr int routeIdx(int firstTileIdx, int, int tokenIdxInExpert) {
    if constexpr (HasUniformFullTiles) return firstTileIdx * TileN + tokenIdxInExpert;
    const int tileInExpert = tokenIdxInExpert / MaxTokensPerTile;
    const int tokenInTile = tokenIdxInExpert - tileInExpert * MaxTokensPerTile;
    return (firstTileIdx + tileInExpert) * TileN + tokenInTile;
  }

  template <int DispatchWarps>
  __host__ __device__ static constexpr int numDispatchGroupsPerTile(int) {
    return (MaxTokensPerTile + DispatchWarps - 1) / DispatchWarps;
  }

  template <int DispatchWarps>
  __host__ __device__ static constexpr int numDispatchGroups(int nExpertTokens) {
    constexpr int groupsPerTile = (MaxTokensPerTile + DispatchWarps - 1) / DispatchWarps;
    const int nFullTiles = nExpertTokens / MaxTokensPerTile;
    const int nTailTokens = nExpertTokens - nFullTiles * MaxTokensPerTile;
    return nFullTiles * groupsPerTile + (nTailTokens + DispatchWarps - 1) / DispatchWarps;
  }
};

// Evenly partitions multi-tile experts into TokenAlignment-aligned tiles capped at MaxTokensPerTile while placing
// each tile at a TileN-row workspace pitch.
template <int TileN_, int MaxTokensPerTile_ = TileN_, int TokenAlignment = 32>
struct BalancedTokenTilePolicy {
  static constexpr int TileN = TileN_;
  static constexpr int MaxTokensPerTile = MaxTokensPerTile_;
  static constexpr bool HasUniformFullTiles = false;
  static_assert(MaxTokensPerTile > 0 && MaxTokensPerTile <= TileN && MaxTokensPerTile % TokenAlignment == 0);

  __host__ __device__ static constexpr int numTiles(int nExpertTokens) {
    return (nExpertTokens + MaxTokensPerTile - 1) / MaxTokensPerTile;
  }

  __host__ __device__ static constexpr int numTokensPerTile(int nExpertTokens) {
    const int nTiles = numTiles(nExpertTokens);
    if (nTiles <= 1) return MaxTokensPerTile;
    const int perTile = (nExpertTokens + nTiles - 1) / nTiles;
    const int aligned = (perTile + TokenAlignment - 1) & ~(TokenAlignment - 1);
    return aligned < MaxTokensPerTile ? aligned : MaxTokensPerTile;
  }

  __host__ __device__ static constexpr int numTokensInTile(int nExpertTokens, int tileIdxInExpert,
                                                           int maxTokensPerTile) {
    const int remaining = nExpertTokens - tileIdxInExpert * maxTokensPerTile;
    return remaining < maxTokensPerTile ? remaining : maxTokensPerTile;
  }

  __host__ __device__ static constexpr int routeIdx(int firstTileIdx, int maxTokensPerTile, int tokenIdxInExpert) {
    if (maxTokensPerTile == TileN) return firstTileIdx * TileN + tokenIdxInExpert;
    const int tileInExpert = tokenIdxInExpert / maxTokensPerTile;
    const int tokenInTile = tokenIdxInExpert - tileInExpert * maxTokensPerTile;
    return (firstTileIdx + tileInExpert) * TileN + tokenInTile;
  }

  template <int DispatchWarps>
  __host__ __device__ static constexpr int numDispatchGroupsPerTile(int nExpertTokens) {
    static_assert(TokenAlignment % DispatchWarps == 0);
    return numTokensPerTile(nExpertTokens) / DispatchWarps;
  }

  template <int DispatchWarps>
  __host__ __device__ static constexpr int numDispatchGroups(int nExpertTokens) {
    const int nTiles = numTiles(nExpertTokens);
    if (nTiles == 0) return 0;
    const int maxTokensPerTile = numTokensPerTile(nExpertTokens);
    const int tailTokens = nExpertTokens - (nTiles - 1) * maxTokensPerTile;
    return (nTiles - 1) * (maxTokensPerTile / DispatchWarps) + (tailTokens + DispatchWarps - 1) / DispatchWarps;
  }
};

template <class KernelParams>
using SelectTokenTilePolicy =
    std::conditional_t<KernelParams::Collective::BalancedTokenTiles,
                       BalancedTokenTilePolicy<KernelParams::Tiles::N, KernelParams::Collective::EffectiveTileN,
                                               KernelParams::Collective::BalancedTokenAlignment>,
                       GreedyTokenTilePolicy<KernelParams::Tiles::N, KernelParams::Collective::EffectiveTileN>>;

struct Task {
  bool isFc1;
  int tileIdx;
  int mTileIdx;
  TokenTile tokenTile;
};

struct TaskQueueStorage {
  static constexpr int Stages = 2;
  using PipelineState = hal::StageState<Stages>;
  hal::StageStorage<Stages> barriers;
  uint4 descriptors[Stages];
};

// Packed EP32 sends two aligned records per token. Only the first carries scores,
// in source slot order. Include the padding in both the load and its barrier.
struct alignas(128) PackedInputRecord {
  static constexpr int Hidden = 4096;
  static constexpr int Bytes = 2048;
  static constexpr int Groups = Bytes / 32;
  uint8_t data[Bytes];
  uint8_t scales[Groups];
  float scores[8];
};
static_assert(sizeof(PackedInputRecord) == 2176 && offsetof(PackedInputRecord, scores) % 16 == 0);

struct PackedInputRow {
  static constexpr int Chunks = PackedInputRecord::Hidden / PackedInputRecord::Bytes;
  PackedInputRecord chunks[Chunks];
};

// Packed EP32 peer returns: [token][feature stripe][route slot][feature in stripe].
// The two FC2 CTAs still send contiguous 128-feature halves, without padding the symmetric buffer.
struct PackedPartialLayout {
  static constexpr unsigned Hidden = PackedInputRecord::Hidden;
  static constexpr unsigned Slots = 8;
  static constexpr unsigned Stripe = 256;
  static_assert(Hidden % Stripe == 0 && Stripe % 128 == 0);

  __host__ __device__ static constexpr unsigned offset(unsigned token, unsigned slot, unsigned feature) {
    return ((token * (Hidden / Stripe) + feature / Stripe) * Slots + slot) * Stripe + feature % Stripe;
  }
};

// Encode the BF16 stripe-zero base once at routing, with the EP32 rank
// in its free low bits. This same word goes through the shared cache,
// helper inbox (plus one for the sentinel), private pool and FC2 queue.
struct PackedRouteWord {
  using Layout = PackedPartialLayout;
  uint32_t bits;
  static_assert(Layout::Stripe % WARP_SIZE == 0 && Layout::Slots == 8);
  static_assert(PackedRouteMaxTokens <= UINT32_MAX / (Layout::Hidden * Layout::Slots));

  __host__ __device__ static constexpr PackedRouteWord make(unsigned rank, unsigned route) {
    return {Layout::offset(route / Layout::Slots, route % Layout::Slots, 0) + rank};
  }
  __host__ __device__ constexpr int rank() const { return bits % WARP_SIZE; }
  __host__ __device__ constexpr int token() const { return bits / (Layout::Hidden * Layout::Slots); }
  __host__ __device__ constexpr int slot() const { return bits / Layout::Stripe % Layout::Slots; }
  __host__ __device__ constexpr unsigned offset(unsigned feature) const {
    return (bits & ~(WARP_SIZE - 1u)) + Layout::offset(0, 0, feature);
  }
};

struct alignas(8) PackedRoute {
  PackedRouteWord source;
  float weight;
};

// Private activation values: [region][K128 block][tile in region][token][128 bytes].
// K32 scales and route indices retain the physical row pitch (256, not 240, at N256).
struct W4ActivationPanels {
  static constexpr int K = 128;
  static constexpr int Tiles = 8;
  static constexpr int Rows = Tiles * W4TokenStride;

  static constexpr size_t paddedRows(size_t rows) { return (rows + Rows - 1) / Rows * Rows; }
  __host__ __device__ static constexpr int row(int tile, int physicalRow) { return physicalRow - tile / Tiles * Rows; }
  __host__ __device__ static constexpr int plane(int tile, int kBlocks, int block) {
    return tile / Tiles * kBlocks + block;
  }
};

struct Workspace {
  Control* control;
  int* routingCountsPerExpert;
  int* firstRouteIdxPerExpert;
  int* numTokensPerExpert;
  int* inputReadyFlags;
  int* hiddenReadyFlags;
  int* inputChunkReadyFlags;
  Route* routes;
  // Packed EP32 replaces routes with two planes indexed by the same physical row.
  PackedRouteWord* routeWords;
  float* routeScores;
  TokenTile* tokenTiles;
  uint8_t* inputActivations;
  uint8_t* inputScales;
  uint8_t* hiddenActivations;
  uint8_t* hiddenScales;
  int numPoolRows;
  SplitWeights* shadow;
};

template <class Tiles>
__host__ __device__ constexpr int storageRowIdx(int rowIdx) {
  // Block-scaled MMA requires an even TMEM scale-column address. N32 tiles
  // therefore occupy alternating halves of a 64-row activation/scale pitch.
  return rowIdx / Tiles::N * Tiles::TokenStride + rowIdx % Tiles::N;
}

constexpr int MxfpScaleBlockSize = 32;
constexpr int BulkCopyAlignment = 16;

__host__ __device__ constexpr int alignedMxfpScaleBytes(int elemBytes) {
  return (elemBytes / MxfpScaleBlockSize + BulkCopyAlignment - 1) / BulkCopyAlignment * BulkCopyAlignment;
}

__host__ __device__ constexpr int sourceScaleStride(int hidden) { return alignedMxfpScaleBytes(hidden); }

template <class Types>
__host__ __device__ constexpr int numInputChunks(int hidden) {
  constexpr int ElemBytes = Types::WeightMxfp4 ? sizeof(uint8_t) : sizeof(__bfloat16);
  return (hidden * ElemBytes + Types::DispatchChunk - 1) / Types::DispatchChunk;
}

constexpr int ReadyFlagStride = 32;

template <class Types>
MSCCLPP_DEVICE_INLINE int* inputChunkReadyFlag(const Workspace& workspace, int hidden, int tileIdx, int chunkIdx) {
  int chunks = numInputChunks<Types>(hidden);
  // The last chunk also publishes full-row readiness.
  return chunkIdx == chunks - 1
             ? workspace.inputReadyFlags + size_t(tileIdx) * ReadyFlagStride
             : workspace.inputChunkReadyFlags + (size_t(tileIdx) * (chunks - 1) + chunkIdx) * ReadyFlagStride;
}

template <class Types>
struct DispatchStorage {
  static constexpr int NumStages =
      (Types::WeightMxfp4 && Types::DispatchStages == 1 && Types::DispatchWarps == 2 && Types::DispatchChunk >= 4096)
          ? 2
          : Types::DispatchStages;
  static constexpr int RequiredScaleStageBytes = alignedMxfpScaleBytes(Types::DispatchChunk);
  static constexpr int ScaleStageBytes = RequiredScaleStageBytes < 128 ? 128 : RequiredScaleStageBytes;
  alignas(128) uint8_t tiles[Types::DispatchWarps][NumStages][Types::DispatchChunk];
  BulkBarrier barriers[Types::DispatchWarps][NumStages];
  alignas(128) uint8_t scales[Types::DispatchWarps][NumStages][ScaleStageBytes];
  uint32_t liveRows[2][Types::DispatchWarps];
  // Fit the task queue in the existing tail padding of the dispatch workspace.
  static_assert(sizeof(scales) % 128 == 0 && sizeof(liveRows) + sizeof(TaskQueueStorage) <= 128);
  TaskQueueStorage taskQueue;
};

template <class Types>
struct PackedDispatchStorage {
  static_assert(Types::DispatchChunk == PackedInputRecord::Bytes && Types::DispatchWarps == 4);
  static constexpr int NumStages = Types::DispatchStages;
  PackedInputRecord records[Types::DispatchWarps][NumStages];
  BulkBarrier barriers[Types::DispatchWarps][NumStages];
};

struct EmptyStorage {};

// FC2 BF16 rows are padded by 16 bytes so transposing stmatrix row writes are bank-conflict free.
constexpr int PackedRowStride = 128 + 8;
constexpr int PackedFp8RowStride = 128 + 16;

template <int Tokens>
struct alignas(128) EpilogueStorage {
  union {
    float scratch[64 * Tokens];
    __bfloat16 packed[Tokens * PackedRowStride];
    uint8_t packedFp8[Tokens * PackedFp8RowStride];
  };
};

// Transpose up to 64 FC1 rows or queue two independent 32-row FC2 chunks.
// Only the BF16 data leaves the CTA. The destination occupies the first word of the skew.
constexpr int Fc1ScratchStride = PackedRowStride / 2;
struct alignas(16) PackedOutputRow {
  __bfloat16 data[128];
  PackedRouteWord destination;
};
static_assert(sizeof(PackedOutputRow) == PackedRowStride * sizeof(__bfloat16));
static_assert(sizeof(PackedOutputRow) == Fc1ScratchStride * sizeof(float));

struct alignas(128) PackedEpilogueStorage {
  static constexpr int Slots = 2;
  static constexpr int Tokens = 32;
  union {
    float scratch[Slots * Tokens * Fc1ScratchStride];
    PackedOutputRow packed[Slots * Tokens];
  };
};

enum class OutputOffloadOp : uint32_t {
  Store = 0u,
  Noop = 1u,
  Stop = 2u,
};

struct alignas(8) OutputOffloadTask {
  uint64_t packed;

  static constexpr uint64_t OpFieldMask = 0xfu;
  static constexpr int NumTokensShift = 4;
  static constexpr uint64_t NumTokensFieldMask = 0xfffu;
  static constexpr int MTileIdxShift = 16;
  static constexpr uint64_t MTileIdxFieldMask = 0xffffu;
  static constexpr int BaseRowIdxShift = 32;

  __host__ __device__ static constexpr OutputOffloadTask make(OutputOffloadOp op, int baseRowIdx = 0, int numTokens = 0,
                                                              int mTileIdx = 0) {
    return OutputOffloadTask{(uint64_t(uint32_t(baseRowIdx)) << BaseRowIdxShift) |
                             ((uint64_t(uint32_t(mTileIdx)) & MTileIdxFieldMask) << MTileIdxShift) |
                             ((uint64_t(uint32_t(numTokens)) & NumTokensFieldMask) << NumTokensShift) |
                             (uint64_t(op) & OpFieldMask)};
  }

  __host__ __device__ static constexpr OutputOffloadTask makeStore(int baseRowIdx, int numTokens, int mTileIdx) {
    return make(OutputOffloadOp::Store, baseRowIdx, numTokens, mTileIdx);
  }

  __host__ __device__ static constexpr OutputOffloadTask makeNoop() { return make(OutputOffloadOp::Noop); }

  __host__ __device__ static constexpr OutputOffloadTask makeStop() { return make(OutputOffloadOp::Stop); }

  __host__ __device__ constexpr OutputOffloadOp op() const { return OutputOffloadOp(uint32_t(packed & OpFieldMask)); }

  __host__ __device__ constexpr int numTokens() const { return int((packed >> NumTokensShift) & NumTokensFieldMask); }

  __host__ __device__ constexpr int mTileIdx() const { return int((packed >> MTileIdxShift) & MTileIdxFieldMask); }

  __host__ __device__ constexpr int baseRowIdx() const { return int(uint32_t(packed >> BaseRowIdxShift)); }
};

static_assert(sizeof(OutputOffloadTask) == sizeof(uint64_t));

// Immutable cluster-strided tasks. Each CTA publishes its own descriptors in batches,
// independently of the subsequent activation waits. One input chunk per task.
struct StripeTaskTable {
  static constexpr int Capacity = 64;
  static_assert(Capacity % WARP_SIZE == 0);
  uint4 descriptors[Capacity];
  uint64_t decoded[Capacity / WARP_SIZE];
  uint64_t ready[Capacity];
};

template <WeightDtype WeightType, class Types, bool Packed = false>
struct KernelSharedStorage;

template <class Types, bool Packed>
struct alignas(1024) KernelSharedStorage<WeightDtype::Mxfp4, Types, Packed> {
  // Routing finishes before GEMM uses these buffers; pipeline state and dispatch flags remain separate.
  union {
    typename Types::Mainloop::TensorStorage tensors;
    int routing[sizeof(typename Types::Mainloop::TensorStorage) / sizeof(int)];
  };
  typename Types::Load::SharedStorage mainloop;
  typename Types::Accumulate::SharedStorage accumulated;
  uint32_t tmem;
  hal::ClusterBarrier tmemReady;
  std::conditional_t<Packed, PackedEpilogueStorage, EpilogueStorage<Types::EpilogueTokens>> epilogue;
  std::conditional_t<Packed && W4PackedPolicy, PackedDispatchStorage<Types>, DispatchStorage<Types>> dispatch;
  // Striped stores decode the same task stream as the epilogue, with no task-word handoff.
  union {
    std::conditional_t<Packed, OutputOffloadTask[PackedEpilogueStorage::Slots], OutputOffloadTask> outputOffloadTask;
    std::conditional_t<Packed && W4StripePolicy, StripeTaskTable, EmptyStorage> stripeTasks;
  };
};

template <class Types>
struct alignas(1024) KernelSharedStorage<WeightDtype::Mxfp8, Types> {
  union {
    typename Types::Mainloop::TensorStorage tensors;
    int routing[sizeof(typename Types::Mainloop::TensorStorage) / sizeof(int)];
  };
  typename Types::LoadA::SharedStorage mainloopA;
  typename Types::LoadB::SharedStorage mainloopB;
  typename Types::Transform::SharedStorage transformed;
  typename Types::Accumulate::SharedStorage accumulated;
  uint32_t tmem;
  hal::ClusterBarrier tmemReady;
  EpilogueStorage<Types::EpilogueTokens> epilogue;
  std::conditional_t<Types::LocalExpert, EmptyStorage, DispatchStorage<Types>> dispatch;
};

// Device view only. The collective gate fixes these values before launch, including
// the numerical modes. The number of live input rows remains a per-rank argument.
template <int Capacity>
struct StripeConfig {
  int rank;
  static constexpr int maxTokens = Capacity, hidden = 4096, intermediate = 6656;
  static constexpr int worldSize = 32, numExperts = 128, topK = 8;
  static constexpr bool computeOnly = false, combineRouteWeights = false;
  static constexpr bool swigluBf16Round = false, mxfp8QuantFastMath = false;
  static constexpr float gateUpClamp = -1.f, activationScale = 1.f;
};

template <class Types, bool Borrowed = false, ActivationDtype ActDtype = ActivationDtype::Mxfp8, bool Split = false,
          bool Waves = false, bool Packed = false>
struct KernelParameters {
  // Packed selects a dense ID exchange. Its JIT policy selects one of two disjoint layouts.
  static constexpr bool PackedRoutes = Packed && W4PackedPolicy;
  static constexpr bool StripedRoutes = Packed && W4StripePolicy;
  // For the smallest capacity, skip the second activation-scale atom when the MMA extent fits.
  static constexpr bool ShortSfb = StripedRoutes && !Waves;
  static constexpr int EpilogueRegisters = StripedRoutes ? W4StripedEpilogueRegisters : Types::EpilogueRegisters;
  static constexpr bool SplitExpert = Split;
  static constexpr bool WaveSplit = Waves;
  template <class T>
  using Resource = std::conditional_t<Borrowed, const T&, T>;
  using Collective = Types;
  using Tiles = typename Types::Tiles;
  static constexpr WeightDtype WeightType = Types::WeightMxfp4 ? WeightDtype::Mxfp4 : WeightDtype::Mxfp8;
  using SharedStorage = KernelSharedStorage<WeightType, Types, Packed>;
  static constexpr int ThreadCount = Types::NumWarps * WARP_SIZE;
  static constexpr bool WeightMxfp4 = Types::WeightMxfp4;
  static constexpr bool LocalExpert = Types::LocalExpert;
  static constexpr ActivationDtype Activation = ActDtype;
  // Virtual expert 4 participates in dispatch and both task streams, never in route ownership.
  MSCCLPP_DEVICE_INLINE int executionExperts() const { return Split ? 5 : config.numExperts / config.worldSize; }

  std::conditional_t<StripedRoutes, StripeConfig<Waves ? 80 : 40>, Config> config;
  Resource<SymmetricLayout> symmetric;
  Resource<Workspace> workspace;
  void* local;
  const uint64_t* peers;
  Resource<hal::TaskDivmod> fc1TaskDivisor;
  Resource<hal::TaskDivmod> fc2TaskDivisor;
  Resource<hal::TaskDivmod> stepTaskDivisor;
  Resource<typename Types::Mainloop::Params> fc1;
  Resource<typename Types::Mainloop::Params> fc2;
};

struct KernelThreadLocation {
  int warpIdx;
  int laneIdx;
  int ctaIdx;
  int clusterIdx;
};

template <int ClusterSize>
MSCCLPP_DEVICE_INLINE KernelThreadLocation makeKernelThreadLocation() {
  return KernelThreadLocation{int(threadIdx.x / WARP_SIZE), int(threadIdx.x % WARP_SIZE), int(blockIdx.x % ClusterSize),
                              int(blockIdx.x / ClusterSize)};
}

// Notify a consumer stream that CTA 0 has entered the kernel, not that output is ready.
MSCCLPP_DEVICE_INLINE void signalKernelEntry(uint32_t* kernelEntrySignal) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && kernelEntrySignal) {
    hal::storeRelease<uint32_t, scopeDevice>(kernelEntrySignal, 1u);
  }
}

template <int Hidden, int Intermediate, ActivationDtype ActDtype = ActivationDtype::Bf16, bool Split = false,
          bool Waves = false, bool Packed = false, class KernelParams>
MSCCLPP_DEVICE_INLINE auto makeKernelView(const KernelParams& parameters) {
  using View = KernelParameters<typename KernelParams::Collective, true, ActDtype, Split, Waves, Packed>;
  const auto configuration = [&] {
    if constexpr (View::StripedRoutes) {
      using Policy = decltype(View::config);
      static_assert(Split && KernelParams::WeightMxfp4 && ActDtype == ActivationDtype::Mxfp8 &&
                    Hidden == Policy::hidden && Intermediate == Policy::intermediate);
      return Policy{parameters.config.rank};
    } else {
      Config config = parameters.config;
      config.hidden = Hidden;
      config.intermediate = Intermediate;
      return config;
    }
  }();
  return View{configuration,
              parameters.symmetric,
              parameters.workspace,
              parameters.local,
              parameters.peers,
              parameters.fc1TaskDivisor,
              parameters.fc2TaskDivisor,
              parameters.stepTaskDivisor,
              parameters.fc1,
              parameters.fc2};
}

// Routing scratch words ahead of the cached routes: four per-expert arrays, two per-rank arrays, a batch of
// RouteSegmentBatch segment bounds and bases, and three CTA words, rounded up to an even count so the 8-byte cached
// routes stay aligned.
constexpr int RouteSegmentBatch = WARP_SIZE;

MSCCLPP_DEVICE_INLINE int warpInclusivePrefixSum(int value, int laneIdx) {
#pragma unroll
  for (int distance = 1; distance < WARP_SIZE; distance *= 2) {
    const int other = __shfl_up_sync(0xffffffff, value, distance);
    if (laneIdx >= distance) value += other;
  }
  return value;
}

__host__ __device__ constexpr size_t numRoutingScratchHeaderInts(int localExperts, int worldSize) {
  return (4 * size_t(localExperts) + 2 * size_t(worldSize) + 2 * RouteSegmentBatch + 3 + 1) / 2 * 2;
}

template <class T>
__host__ __device__ T* at(void* base, size_t offset) {
  return reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(base) + offset);
}

template <class T, class KernelParams>
__device__ T* peerAt(const KernelParams& params, int rank, size_t offset) {
  return at<T>(reinterpret_cast<void*>(params.peers[rank]), offset);
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void signalAndWait(const KernelParams& params, int peer) {
  hal::signalAndWaitPeer(at<uint64_t>(params.local, params.symmetric.peerSignals) + peer,
                         peerAt<uint64_t>(params, peer, params.symmetric.peerSignals) + params.config.rank,
                         at<uint64_t>(params.local, params.symmetric.expectedPeerSignals) + peer);
}

__host__ __device__ constexpr bool useBulkReduceCombine(const Config& c) {
  return W4BulkReduceCombine && !c.computeOnly && !c.combineRouteWeights && c.topK >= int(BulkReduceRingDepth) &&
         c.weightDtype == WeightDtype::Mxfp4 && c.activationDtype == ActivationDtype::Mxfp8;
}

// Synchronizes the resident grid and waits until all peer ranks have completed their partial-output stores for this
// epoch. Returns false for follower CTAs without downstream work so they can exit early after the grid barrier.
template <class KernelParams>
MSCCLPP_DEVICE_INLINE bool syncPeerPartialOutputs(const KernelParams& params, bool ctaHasDownstreamWork) {
  traceKernel(KernelTracePhase::OutputJoin, true);
  hal::syncResidentGrid(&params.workspace.control->residentGridSyncState, gridDim.x);
  if (blockIdx.x > 0 && !ctaHasDownstreamWork) {
    traceKernel(KernelTracePhase::OutputJoin, false);
    return false;
  }
  const uint64_t epoch = params.workspace.control->epoch;
  if (blockIdx.x == 0) {
    if (threadIdx.x < params.config.worldSize && threadIdx.x != params.config.rank) {
      signalAndWait(params, threadIdx.x);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      hal::storeRelease<uint64_t, scopeDevice>(at<uint64_t>(params.local, params.symmetric.epoch), epoch);
    }
  } else {
    if (threadIdx.x == 0) {
      hal::waitAtLeast<uint64_t, scopeDevice>(at<uint64_t>(params.local, params.symmetric.epoch), epoch);
    }
    __syncthreads();
  }
  traceKernel(KernelTracePhase::OutputJoin, false);
  return true;
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_DEVICE_CUH_
