// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_COLLECTIVE_CUH_
#define MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_COLLECTIVE_CUH_

#include <mscclpp/device.hpp>
#include <type_traits>

#include "hal/arch.cuh"
#include "hal/pipeline.cuh"
#include "megamoe_device.cuh"
#include "megamoe_kernel.hpp"
#include "megamoe_specialization.hpp"

namespace mscclpp::megamoe {

struct ProblemShape {
  int m;
  int n;
  int k;
  int l;
};

// Effective token-tile cap and TMEM accumulator stride: decouple from the 256-row workspace pitch
// so TileN=256 retains double-buffered AccumStages=2 while fitting 2 * EffectiveTileN + scale columns <= 512.
constexpr int effectiveTileN(int tileN) { return tileN == 256 ? (W4PolicyTileN == 208 ? 208 : 240) : tileN; }

// SM10x SMs provide 512 TMEM columns per SM; place block-scaled SFA/SFB columns immediately after the
// accumulator stages so EffectiveTileN in {208, 240} under TileN=256 retains AccumStages=2.
constexpr int numAccumStages(int tileN, int tileK = 128) {
  constexpr int TmemColumns = hal::ActiveArch::TmemColumns;
  const int effN = effectiveTileN(tileN);
  const int numSfbRowAtoms = (tileN + 127) / 128;
  const int scaleCols = (tileK / 32) * (1 + numSfbRowAtoms);
  const int stages = (TmemColumns - scaleCols) / effN;
  return stages < 1 ? 1 : (stages > 3 ? 3 : stages);
}

}  // namespace mscclpp::megamoe

#include "kernels/sm100/w4a8_mainloop.cuh"
#include "kernels/sm100/w8a16_mainloop.cuh"

namespace mscclpp::megamoe {

template <bool Local = false>
struct W8A16CollectiveTypesT {
  static constexpr int TileN = Local ? 128 : W8TileN;
  static constexpr int LoadStages = Local ? 5 : W8LoadStages;
  static constexpr int TransformStages = Local ? 4 : W8TransformStages;
  static constexpr int AccumStages = Local ? 2 : W8AccumStages;
  static constexpr int NumWarps = Local ? 12 : 16;
  static constexpr int EpilogueWarps = 4;
  static constexpr int EpilogueRegisters = Local ? 232 : 224;
  static constexpr int TransformRegisters = Local ? 232 : 176;
  static constexpr int DispatchRegisters = 80;
  static constexpr int TransferRegisters = 32;
  static constexpr int LoadWarps = 2;
  static constexpr int EpilogueTokens = 32;
  static constexpr int DispatchChunk = Local ? 4096 : W8DispatchChunk;
  static constexpr int DispatchWarps = 4;
  static constexpr int DispatchStages = Local ? 2 : W8DispatchStages;
  static constexpr bool ExpertMajorTasks = Local ? false : W8ExpertMajorTasks;
  static constexpr bool BalancedTokenTiles = Local ? false : W8BalancedTokenTiles;
  static constexpr bool OffloadOutputStore = false;
  static constexpr bool SpreadClusterScheduling = Local ? false : W8SpreadClusterScheduling;
  static constexpr bool DynamicScheduling = !Local && useDynamicScheduling(WeightDtype::Mxfp8);
  static constexpr bool BulkReduceCombine = false;
  static constexpr bool WeightMxfp4 = false;
  static constexpr bool LocalExpert = Local;
  static constexpr int EffectiveTileN = TileN;
  static constexpr int BalancedTokenAlignment = W8BalancedTokenAlignment;
  using WarpSchedule = W8A16WarpSchedule<Local>;
  using Tiles = TileConfig<TileN, 128>;
  using Mainloop = W8A16MainloopT<TileN, LoadStages, TransformStages, AccumStages, BalancedTokenTiles>;
  using LoadA = typename Mainloop::Load2TransformPipeline;
  using LoadB = typename Mainloop::Load2MmaPipeline;
  using Transform = typename Mainloop::Transform2MmaPipeline;
  using Accumulate = typename Mainloop::Mma2AccumPipeline;
};

template <int TileN_, int TileK_, int LoadStages_, int NumWarps_, int TransferRegisters_, int LoadWarps_,
          int EpilogueTokens_, int EpilogueWarps_, int EpilogueRegisters_, int DispatchChunk_, int DispatchWarps_,
          int DispatchStages_, bool ExpertMajorTasks_ = W4ExpertMajorTasks,
          bool BalancedTokenTiles_ = W4BalancedTokenTiles, bool OffloadOutputStore_ = W4OffloadOutputStore,
          bool SpreadClusterScheduling_ = W4SpreadClusterScheduling, bool BulkReduceCombine_ = W4BulkReduceCombine>
struct W4A8CollectiveTypesT {
  static constexpr int NumWarps = NumWarps_;
  static constexpr int EpilogueWarps = EpilogueWarps_;
  static constexpr int EpilogueRegisters = EpilogueRegisters_;
  static constexpr int TransferRegisters = TransferRegisters_;
  static constexpr int LoadWarps = LoadWarps_;
  static constexpr int EpilogueTokens = EpilogueTokens_;
  static constexpr int DispatchChunk = DispatchChunk_;
  static constexpr int DispatchWarps = DispatchWarps_;
  static constexpr int DispatchStages = DispatchStages_;
  static constexpr bool ExpertMajorTasks = ExpertMajorTasks_;
  static constexpr bool BalancedTokenTiles = BalancedTokenTiles_;
  static constexpr bool OffloadOutputStore = OffloadOutputStore_;
  static constexpr bool SpreadClusterScheduling = SpreadClusterScheduling_;
  static constexpr bool DynamicScheduling = useDynamicScheduling(WeightDtype::Mxfp4);
  static constexpr bool BulkReduceCombine = BulkReduceCombine_;
  static constexpr bool WeightMxfp4 = true;
  static constexpr bool LocalExpert = false;
  static constexpr int ClusterSize = W4ClusterSize;
  static constexpr int EffectiveTileN = effectiveTileN(TileN_);
  static constexpr int BalancedTokenAlignment = W4BalancedTokenAlignment;
  static constexpr int AccumStages = numAccumStages(TileN_, TileK_);
  using WarpSchedule = W4A8WarpScheduleT<NumWarps, EpilogueWarps, DispatchWarps>;
  using Tiles = TileConfig<TileN_, TileK_>;
  using Mainloop = W4A8Mainloop<TileN_, TileK_, LoadStages_, W4ActivationStages, W4ClusterSize, BalancedTokenTiles>;
  using Load = typename Mainloop::MainloopPipeline;
  using Accumulate = hal::AccumulatorPipeline<AccumStages, W4ClusterSize>;
  static_assert(NumWarps == 12 || NumWarps == 16);
  static_assert(LoadWarps == 1 || LoadWarps == 2);
  static_assert(EpilogueTokens == 16 || EpilogueTokens == 32);
  static_assert(TileN_ % EpilogueTokens == 0);
  static_assert(EpilogueWarps == 4 || EpilogueWarps == 8);
  static_assert(EpilogueRegisters >= 128 && EpilogueRegisters <= 224 && EpilogueRegisters % 8 == 0);
  static_assert(TransferRegisters >= 32 && TransferRegisters <= 128 && TransferRegisters % 32 == 0);
  static_assert(DispatchChunk % TileK_ == 0);
  static_assert(DispatchWarps == 2 || DispatchWarps == 4 || DispatchWarps == 8);
  static_assert(DispatchStages == 1 || DispatchStages == 2);
  static_assert(WarpSchedule::DispatchEnd <= WarpSchedule::NumWarps);
};

using W4A8CollectiveTypes =
    W4A8CollectiveTypesT<W4TileN, W4TileK, W4LoadStages, W4NumWarps, W4TransferRegisters, W4LoadWarps, W4EpilogueTokens,
                         W4EpilogueWarps, W4EpilogueRegisters, W4DispatchChunk, W4DispatchWarps, W4DispatchStages>;

static_assert(W4A8CollectiveTypes::Load::Stages == W4LoadStages);

using W4A8Parameters = KernelParameters<W4A8CollectiveTypes>;
using W8A16Parameters = KernelParameters<W8A16CollectiveTypesT<false>, false, ActivationDtype::Bf16>;
using W8A16LocalParameters = KernelParameters<W8A16CollectiveTypesT<true>, false, ActivationDtype::Bf16>;

using W4A8KernelEntry = void (*)(W4A8Parameters, int, __bfloat16*, uint32_t*, const void*, const uint8_t*,
                                 const int32_t*, const float*);
W4A8KernelEntry w4a8KernelEntry(const Config& config, bool capturing = false);

template <int LocalMode = 0>
using W8A16KernelEntry = void (*)(std::conditional_t<LocalMode != 0, W8A16LocalParameters, W8A16Parameters>, int,
                                  __bfloat16*, uint32_t*, const void*, const int32_t*, const float*);

template <int LocalMode = 0>
W8A16KernelEntry<LocalMode> w8a16KernelEntry(const Config& config, bool capturing = false);

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_COLLECTIVE_CUH_
