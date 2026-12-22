// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_SPECIALIZATION_HPP_
#define MSCCLPP_EXT_MEGAMOE_SPECIALIZATION_HPP_

#ifndef MSCCLPP_MEGAMOE_W4_TILE_N
#define MSCCLPP_MEGAMOE_W4_TILE_N 128
#endif
#ifndef MSCCLPP_MEGAMOE_W4_TILE_K
#define MSCCLPP_MEGAMOE_W4_TILE_K 128
#endif
#ifndef MSCCLPP_MEGAMOE_W4_LOAD_STAGES
#define MSCCLPP_MEGAMOE_W4_LOAD_STAGES 8
#endif
#ifndef MSCCLPP_MEGAMOE_W4_ACTIVATION_STAGES
#define MSCCLPP_MEGAMOE_W4_ACTIVATION_STAGES 0
#endif
#ifndef MSCCLPP_MEGAMOE_W4_NUM_WARPS
#define MSCCLPP_MEGAMOE_W4_NUM_WARPS 16
#endif
#ifndef MSCCLPP_MEGAMOE_W4_TRANSFER_REGISTERS
#define MSCCLPP_MEGAMOE_W4_TRANSFER_REGISTERS 128
#endif
#ifndef MSCCLPP_MEGAMOE_W4_LOAD_WARPS
#define MSCCLPP_MEGAMOE_W4_LOAD_WARPS 2
#endif
#ifndef MSCCLPP_MEGAMOE_W4_EPILOGUE_TOKENS
#define MSCCLPP_MEGAMOE_W4_EPILOGUE_TOKENS 32
#endif
#ifndef MSCCLPP_MEGAMOE_W4_EPILOGUE_WARPS
#define MSCCLPP_MEGAMOE_W4_EPILOGUE_WARPS 4
#endif
#ifndef MSCCLPP_MEGAMOE_W4_EPILOGUE_REGISTERS
#define MSCCLPP_MEGAMOE_W4_EPILOGUE_REGISTERS 224
#endif
#ifndef MSCCLPP_MEGAMOE_W4_DISPATCH_CHUNK
#define MSCCLPP_MEGAMOE_W4_DISPATCH_CHUNK 4096
#endif
#ifndef MSCCLPP_MEGAMOE_W4_DISPATCH_WARPS
#define MSCCLPP_MEGAMOE_W4_DISPATCH_WARPS 4
#endif
#ifndef MSCCLPP_MEGAMOE_W4_DISPATCH_STAGES
#define MSCCLPP_MEGAMOE_W4_DISPATCH_STAGES 1
#endif
#ifndef MSCCLPP_MEGAMOE_W4_FIXED_TOKEN_COUNT
#define MSCCLPP_MEGAMOE_W4_FIXED_TOKEN_COUNT 0
#endif
#ifndef MSCCLPP_MEGAMOE_W4_EXPERT_MAJOR_TASKS
#define MSCCLPP_MEGAMOE_W4_EXPERT_MAJOR_TASKS 0
#endif
#ifndef MSCCLPP_MEGAMOE_W4_CACHE_WEIGHTS
#define MSCCLPP_MEGAMOE_W4_CACHE_WEIGHTS 0
#endif
#ifndef MSCCLPP_MEGAMOE_W4_ADAPTIVE_CACHE_WEIGHTS
#define MSCCLPP_MEGAMOE_W4_ADAPTIVE_CACHE_WEIGHTS 0
#endif
#ifndef MSCCLPP_MEGAMOE_W4_BALANCED_TOKEN_TILES
#define MSCCLPP_MEGAMOE_W4_BALANCED_TOKEN_TILES 0
#endif
#ifndef MSCCLPP_MEGAMOE_W4_BALANCED_TOKEN_ALIGNMENT
#define MSCCLPP_MEGAMOE_W4_BALANCED_TOKEN_ALIGNMENT (MSCCLPP_MEGAMOE_W4_TILE_N > 192 ? 16 : 32)
#endif
#ifndef MSCCLPP_MEGAMOE_W4_OFFLOAD_OUTPUT_STORE
#define MSCCLPP_MEGAMOE_W4_OFFLOAD_OUTPUT_STORE 0
#endif
#ifndef MSCCLPP_MEGAMOE_W4_SPREAD_CLUSTER_SCHEDULING
#define MSCCLPP_MEGAMOE_W4_SPREAD_CLUSTER_SCHEDULING 0
#endif
#ifndef MSCCLPP_MEGAMOE_W4_DYNAMIC_SCHEDULING
#define MSCCLPP_MEGAMOE_W4_DYNAMIC_SCHEDULING 0
#endif
#ifndef MSCCLPP_MEGAMOE_W4_BULK_REDUCE_COMBINE
#define MSCCLPP_MEGAMOE_W4_BULK_REDUCE_COMBINE 0
#endif
#ifndef MSCCLPP_MEGAMOE_W4_CLUSTER_SIZE
#define MSCCLPP_MEGAMOE_W4_CLUSTER_SIZE 2
#endif
#ifndef MSCCLPP_MEGAMOE_W8_TILE_N
#define MSCCLPP_MEGAMOE_W8_TILE_N 128
#endif
#ifndef MSCCLPP_MEGAMOE_W8_LOAD_STAGES
#define MSCCLPP_MEGAMOE_W8_LOAD_STAGES 5
#endif
#ifndef MSCCLPP_MEGAMOE_W8_TRANSFORM_STAGES
#define MSCCLPP_MEGAMOE_W8_TRANSFORM_STAGES 4
#endif
#ifndef MSCCLPP_MEGAMOE_W8_ACCUM_STAGES
#define MSCCLPP_MEGAMOE_W8_ACCUM_STAGES 2
#endif
#ifndef MSCCLPP_MEGAMOE_W8_DISPATCH_CHUNK
#define MSCCLPP_MEGAMOE_W8_DISPATCH_CHUNK 4096
#endif
#ifndef MSCCLPP_MEGAMOE_W8_DISPATCH_STAGES
#define MSCCLPP_MEGAMOE_W8_DISPATCH_STAGES 2
#endif
#ifndef MSCCLPP_MEGAMOE_W8_FIXED_TOKEN_COUNT
#define MSCCLPP_MEGAMOE_W8_FIXED_TOKEN_COUNT 0
#endif
#ifndef MSCCLPP_MEGAMOE_W8_EXPERT_MAJOR_TASKS
#define MSCCLPP_MEGAMOE_W8_EXPERT_MAJOR_TASKS 0
#endif
#ifndef MSCCLPP_MEGAMOE_W8_CACHE_WEIGHTS
#define MSCCLPP_MEGAMOE_W8_CACHE_WEIGHTS 0
#endif
#ifndef MSCCLPP_MEGAMOE_W8_ADAPTIVE_CACHE_WEIGHTS
#define MSCCLPP_MEGAMOE_W8_ADAPTIVE_CACHE_WEIGHTS 0
#endif
#ifndef MSCCLPP_MEGAMOE_W8_BALANCED_TOKEN_TILES
#define MSCCLPP_MEGAMOE_W8_BALANCED_TOKEN_TILES 0
#endif
#ifndef MSCCLPP_MEGAMOE_W8_BALANCED_TOKEN_ALIGNMENT
#define MSCCLPP_MEGAMOE_W8_BALANCED_TOKEN_ALIGNMENT 32
#endif
#ifndef MSCCLPP_MEGAMOE_W8_SPREAD_CLUSTER_SCHEDULING
#define MSCCLPP_MEGAMOE_W8_SPREAD_CLUSTER_SCHEDULING 0
#endif
#ifndef MSCCLPP_MEGAMOE_W8_DYNAMIC_SCHEDULING
#define MSCCLPP_MEGAMOE_W8_DYNAMIC_SCHEDULING 0
#endif

namespace mscclpp::megamoe {

constexpr int W8TileN = MSCCLPP_MEGAMOE_W8_TILE_N;
constexpr int W8LoadStages = MSCCLPP_MEGAMOE_W8_LOAD_STAGES;
constexpr int W8TransformStages = MSCCLPP_MEGAMOE_W8_TRANSFORM_STAGES;
constexpr int W8AccumStages = MSCCLPP_MEGAMOE_W8_ACCUM_STAGES;
constexpr int W8DispatchChunk = MSCCLPP_MEGAMOE_W8_DISPATCH_CHUNK;
constexpr int W8DispatchStages = MSCCLPP_MEGAMOE_W8_DISPATCH_STAGES;
constexpr bool W8FixedTokenCount = MSCCLPP_MEGAMOE_W8_FIXED_TOKEN_COUNT != 0;
constexpr bool W8ExpertMajorTasks = MSCCLPP_MEGAMOE_W8_EXPERT_MAJOR_TASKS != 0;
constexpr bool W8CacheWeights = MSCCLPP_MEGAMOE_W8_CACHE_WEIGHTS != 0;
constexpr bool W8AdaptiveCacheWeights = MSCCLPP_MEGAMOE_W8_ADAPTIVE_CACHE_WEIGHTS != 0;
constexpr bool W8BalancedTokenTiles = MSCCLPP_MEGAMOE_W8_BALANCED_TOKEN_TILES != 0;
constexpr int W8BalancedTokenAlignment = MSCCLPP_MEGAMOE_W8_BALANCED_TOKEN_ALIGNMENT;
constexpr bool W8SpreadClusterScheduling = MSCCLPP_MEGAMOE_W8_SPREAD_CLUSTER_SCHEDULING != 0;

static_assert(W8TileN == 128 || W8TileN == 160 || W8TileN == 192,
              "MegaMoE W8A16 supports N128, N160, and N192 upper bounds with runtime row sizing");
static_assert(W8LoadStages >= 2 && W8LoadStages <= 6);
static_assert(W8TransformStages >= 2 && W8TransformStages <= 4);
static_assert(W8AccumStages >= 2 && W8AccumStages <= 3);
static_assert(W8AccumStages * W8TileN + W8TransformStages * 64 <= 512, "W8A16 TMEM budget is 512 columns");
static_assert(W8DispatchChunk == 512 || W8DispatchChunk == 1024 || W8DispatchChunk == 2048 || W8DispatchChunk == 2560 ||
              W8DispatchChunk == 3072 || W8DispatchChunk == 4096);
static_assert(W8DispatchStages == 1 || W8DispatchStages == 2);
static_assert(W8BalancedTokenAlignment == 16 || W8BalancedTokenAlignment == 32);
static_assert(MSCCLPP_MEGAMOE_W8_DYNAMIC_SCHEDULING == 0 || MSCCLPP_MEGAMOE_W8_DYNAMIC_SCHEDULING == 1);
static_assert(!(W8CacheWeights && W8AdaptiveCacheWeights), "Static and adaptive weight caching are mutually exclusive");

constexpr int W4ClusterSize = MSCCLPP_MEGAMOE_W4_CLUSTER_SIZE;
constexpr int W4TileM = 128 * W4ClusterSize;
constexpr int W4TileN = MSCCLPP_MEGAMOE_W4_TILE_N;
// Workspace rows between consecutive token tiles. A tile must start on a 32-row boundary of a 128-row scale block,
// so N208 uses the N256 pitch.
constexpr int w4TilePitch(int tileN) { return tileN == 208 ? 256 : tileN; }
constexpr int W4TileK = MSCCLPP_MEGAMOE_W4_TILE_K;
constexpr int W4LoadStages = MSCCLPP_MEGAMOE_W4_LOAD_STAGES;
// Zero selects one activation stage per weight stage.
constexpr int W4ActivationStages =
    MSCCLPP_MEGAMOE_W4_ACTIVATION_STAGES ? MSCCLPP_MEGAMOE_W4_ACTIVATION_STAGES : W4LoadStages;
constexpr int W4NumWarps = MSCCLPP_MEGAMOE_W4_NUM_WARPS;
constexpr int W4TransferRegisters = MSCCLPP_MEGAMOE_W4_TRANSFER_REGISTERS;
constexpr int W4LoadWarps = MSCCLPP_MEGAMOE_W4_LOAD_WARPS;
constexpr int W4EpilogueTokens = MSCCLPP_MEGAMOE_W4_EPILOGUE_TOKENS;
constexpr int W4EpilogueWarps = MSCCLPP_MEGAMOE_W4_EPILOGUE_WARPS;
constexpr int W4EpilogueRegisters = MSCCLPP_MEGAMOE_W4_EPILOGUE_REGISTERS;
constexpr int W4DispatchChunk = MSCCLPP_MEGAMOE_W4_DISPATCH_CHUNK;
constexpr int W4DispatchWarps = MSCCLPP_MEGAMOE_W4_DISPATCH_WARPS;
constexpr int W4DispatchStages = MSCCLPP_MEGAMOE_W4_DISPATCH_STAGES;
constexpr bool W4FixedTokenCount = MSCCLPP_MEGAMOE_W4_FIXED_TOKEN_COUNT != 0;
constexpr bool W4ExpertMajorTasks = MSCCLPP_MEGAMOE_W4_EXPERT_MAJOR_TASKS != 0;
constexpr bool W4CacheWeights = MSCCLPP_MEGAMOE_W4_CACHE_WEIGHTS != 0;
constexpr bool W4AdaptiveCacheWeights = MSCCLPP_MEGAMOE_W4_ADAPTIVE_CACHE_WEIGHTS != 0;
constexpr bool W4BalancedTokenTiles = MSCCLPP_MEGAMOE_W4_BALANCED_TOKEN_TILES != 0;
constexpr int W4BalancedTokenAlignment = MSCCLPP_MEGAMOE_W4_BALANCED_TOKEN_ALIGNMENT;
constexpr bool W4OffloadOutputStore = MSCCLPP_MEGAMOE_W4_OFFLOAD_OUTPUT_STORE != 0;
constexpr bool W4SpreadClusterScheduling = MSCCLPP_MEGAMOE_W4_SPREAD_CLUSTER_SCHEDULING != 0;
constexpr bool W4BulkReduceCombine = MSCCLPP_MEGAMOE_W4_BULK_REDUCE_COMBINE != 0;
constexpr int W4TokenStride = w4TilePitch(W4TileN) < 64 ? 64 : w4TilePitch(W4TileN);

static_assert(W4ClusterSize == 1 || W4ClusterSize == 2);
static_assert(W4TileN == 128 || W4TileN == 192 || W4TileN == 208 || W4TileN == 256,
              "MegaMoE W4A8 supports N128, N192, N208, and N256 upper bounds with runtime row sizing");
static_assert(W4TileK == 128 || W4TileK == 256 || W4TileK == 512);
static_assert(W4LoadStages >= 2 && W4LoadStages <= 10);
static_assert(W4NumWarps == 12 || W4NumWarps == 16);
static_assert(W4TransferRegisters == 32 || W4TransferRegisters == 64 || W4TransferRegisters == 96 ||
              W4TransferRegisters == 128);
static_assert(W4LoadWarps == 1 || W4LoadWarps == 2);
static_assert(W4ActivationStages == W4LoadStages ||
                  (W4ActivationStages >= 2 && W4ActivationStages < W4LoadStages && W4LoadWarps == 2),
              "Fewer activation stages than weight stages require a separate activation load warp");
static_assert(W4EpilogueTokens == 16 || W4EpilogueTokens == 32);
static_assert(W4EpilogueWarps == 4 || W4EpilogueWarps == 8);
static_assert(W4EpilogueRegisters >= 128 && W4EpilogueRegisters <= 224 && W4EpilogueRegisters % 8 == 0);
static_assert(W4DispatchChunk == 512 || W4DispatchChunk == 1024 || W4DispatchChunk == 2048 || W4DispatchChunk == 2560 ||
              W4DispatchChunk == 3072 || W4DispatchChunk == 4096);
static_assert(W4DispatchChunk % W4TileK == 0);
static_assert(W4DispatchWarps == 2 || W4DispatchWarps == 4 || W4DispatchWarps == 8);
static_assert(W4DispatchStages == 1 || W4DispatchStages == 2);
static_assert(W4EpilogueWarps + 4 + W4DispatchWarps <= W4NumWarps);
static_assert(MSCCLPP_MEGAMOE_W4_FIXED_TOKEN_COUNT == 0 || MSCCLPP_MEGAMOE_W4_FIXED_TOKEN_COUNT == 1);
static_assert(MSCCLPP_MEGAMOE_W4_EXPERT_MAJOR_TASKS == 0 || MSCCLPP_MEGAMOE_W4_EXPERT_MAJOR_TASKS == 1);
static_assert(MSCCLPP_MEGAMOE_W4_CACHE_WEIGHTS == 0 || MSCCLPP_MEGAMOE_W4_CACHE_WEIGHTS == 1);
static_assert(MSCCLPP_MEGAMOE_W4_ADAPTIVE_CACHE_WEIGHTS == 0 || MSCCLPP_MEGAMOE_W4_ADAPTIVE_CACHE_WEIGHTS == 1);
static_assert(MSCCLPP_MEGAMOE_W4_BALANCED_TOKEN_TILES == 0 || MSCCLPP_MEGAMOE_W4_BALANCED_TOKEN_TILES == 1);
static_assert(W4BalancedTokenAlignment == 16 || (W4BalancedTokenAlignment == 32 && W4TileN <= 192));
static_assert(MSCCLPP_MEGAMOE_W4_OFFLOAD_OUTPUT_STORE == 0 || MSCCLPP_MEGAMOE_W4_OFFLOAD_OUTPUT_STORE == 1);
static_assert(MSCCLPP_MEGAMOE_W4_SPREAD_CLUSTER_SCHEDULING == 0 || MSCCLPP_MEGAMOE_W4_SPREAD_CLUSTER_SCHEDULING == 1);
static_assert(MSCCLPP_MEGAMOE_W4_DYNAMIC_SCHEDULING == 0 || MSCCLPP_MEGAMOE_W4_DYNAMIC_SCHEDULING == 1);
static_assert(MSCCLPP_MEGAMOE_W4_BULK_REDUCE_COMBINE == 0 || MSCCLPP_MEGAMOE_W4_BULK_REDUCE_COMBINE == 1);
static_assert(!(W4CacheWeights && W4AdaptiveCacheWeights), "Static and adaptive weight caching are mutually exclusive");
static_assert(!W4OffloadOutputStore || (W4DispatchWarps >= 4 && W4EpilogueTokens == 32 && W4EpilogueWarps == 4 &&
                                        W4NumWarps - (W4EpilogueWarps + 4 + W4DispatchWarps) >= 4),
              "W4OffloadOutputStore requires 4 epilogue warps, 32 epilogue tokens, >=4 dispatch warps, and 4 spare "
              "warps");

template <int TileN_ = W4TileN, int TileK_ = W4TileK>
struct TileConfig {
  static constexpr int ClusterSize = W4ClusterSize;
  static constexpr int M = W4TileM;
  static constexpr int N = w4TilePitch(TileN_);
  static constexpr int K = TileK_;
  static constexpr int TokenStride = N < 64 ? 64 : N;
  static constexpr int CtaM = M / ClusterSize;
  static constexpr int Fc1M = M / 2;
  static constexpr int CtaFc1M = CtaM / 2;
};

enum class WarpRole {
  Epilogue,
  Mma,
  Load,
  LoadA,
  LoadB,
  Scheduler,
  Transform,
  Dispatch,
  OutputOffload,
};

template <bool Local = false>
struct W8A16WarpSchedule {
  static constexpr int NumWarps = Local ? 12 : 16;
  static constexpr int EpilogueBegin = 0;
  static constexpr int EpilogueEnd = 4;
  static constexpr int MmaWarp = 4;
  static constexpr int LoadAWarp = 5;
  static constexpr int LoadBWarp = 6;
  static constexpr int SchedulerWarp = 7;
  static constexpr int DispatchBegin = 8;
  static constexpr int DispatchEnd = Local ? 8 : 12;
  static constexpr int TransformBegin = Local ? 8 : 12;
  static constexpr int TransformEnd = Local ? 12 : 16;
};

template <int NumWarps_, int EpilogueWarps, int DispatchWarps>
struct W4A8WarpScheduleT {
  static constexpr int NumWarps = NumWarps_;
  static constexpr int EpilogueBegin = 0;
  static constexpr int EpilogueEnd = EpilogueWarps;
  static constexpr int MmaWarp = EpilogueEnd;
  static constexpr int LoadWarp = EpilogueEnd + 1;
  static constexpr int ActivationLoadWarp = EpilogueEnd + 2;
  static constexpr int SchedulerWarp = EpilogueEnd + 3;
  static constexpr int DispatchBegin = EpilogueEnd + 4;
  static constexpr int DispatchEnd = DispatchBegin + DispatchWarps;
};

using W4A8WarpSchedule = W4A8WarpScheduleT<W4NumWarps, W4EpilogueWarps, W4DispatchWarps>;

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_SPECIALIZATION_HPP_
