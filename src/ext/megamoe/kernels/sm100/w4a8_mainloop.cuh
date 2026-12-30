// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W4A8_MAINLOOP_CUH_
#define MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W4A8_MAINLOOP_CUH_

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "hal/pipeline.cuh"
#include "hal/tcgen05.cuh"
#include "hal/tma.cuh"
#include "megamoe_tasks.cuh"
#include "megamoe_trace.cuh"

namespace mscclpp::megamoe {

// Blocked 128x128 scale-factor layout: four K32 scales per row, K blocks precede row blocks.
struct W4ScaleLayout {
  int rows;
  int kBlocks;
  int experts;
  int rowStride;
  int expertStride;

  static constexpr W4ScaleLayout make(int rows, int k, int experts, bool broadcast) {
    const int rowBlocks = (rows + 127) / 128;
    const int kBlocks = (k + 127) / 128;
    const int rowStride = kBlocks * 512;
    return {rowBlocks, kBlocks, experts, rowStride, broadcast ? 0 : rowBlocks * rowStride};
  }

  __host__ __device__ constexpr int operator()(int row, int k, int expert) const {
    return expert * expertStride + (row / 128) * rowStride + (k / 128) * 512 + (row % 32) * 16 + ((row / 32) % 4) * 4 +
           (k / 32) % 4;
  }

  constexpr size_t bytes() const { return size_t(experts - 1) * expertStride + size_t(rows) * rowStride; }
};
static_assert(sizeof(W4ScaleLayout) == 20 && alignof(W4ScaleLayout) == 4);

// SM100f Major-K SMEM descriptor formed in 16-byte units via SCAL's 32-bit low-word helpers.
// Offsets are non-negative, 16-byte aligned, and within 256 KB SMEM, so they cannot carry out of the low 32 bits.
__host__ __device__ constexpr uint64_t w4SmemDescriptor16(uint32_t base, uint32_t offset16, bool scale) {
  const uint32_t baseLo = scal::cuda::sm100::desc_base_lo_smem(base);
  return scale ? scal::cuda::sm100::desc_smem_scale_u16(baseLo, offset16)
               : scal::cuda::sm100::desc_smem_sw128_u16(baseLo, offset16);
}

template <int TileK, int CtaRows>
__host__ __device__ constexpr uint64_t w4MmaData(uint32_t base, int stage, int k32) {
  const uint32_t offset16 =
      (uint32_t(stage) * (TileK / 128) + uint32_t(k32) / 4) * CtaRows * 8 + (uint32_t(k32) % 4) * 2;
  return w4SmemDescriptor16(base, offset16, false);
}

template <int TileK, int NumRowAtoms = 1>
__host__ __device__ constexpr uint64_t w4UtccpSource(uint32_t base, int stage, int atomInStage) {
  return w4SmemDescriptor16(base, (uint32_t(stage) * (NumRowAtoms * (TileK / 128)) + uint32_t(atomInStage)) * 32, true);
}

template <int NumRowAtoms = 1>
__host__ __device__ constexpr uint32_t w4MmaScale(uint32_t base, int k32) {
  return base + uint32_t((k32 / 4) * (4 * NumRowAtoms)) + (uint32_t(k32 % 4) << 30);
}

template <int ClusterSize>
__host__ __device__ constexpr uint32_t w4Instruction(int rows, uint32_t scaleA, uint32_t scaleB) {
  return scal::cuda::sm100::desc_idesc_mxfp4_mxfp8(uint32_t(ClusterSize), uint32_t(rows), scaleA, scaleB);
}

template <int TileN, int TileK, int LoadStages, int ActStages, int ClusterSize, bool BalancedTokenTiles = false>
struct W4A8Mainloop {
  static_assert(ClusterSize == 1 || ClusterSize == 2);
  static_assert(TileN == 128 || TileN == 192 || TileN == 208 || TileN == 256);
  static_assert(TileK == 128 || TileK == 256 || TileK == 512);

  static constexpr int ActivationStages = ActStages;
  static_assert(ActivationStages <= LoadStages);
  static constexpr int EffectiveTileN = effectiveTileN(TileN);
  static constexpr int TilePitch = w4TilePitch(TileN);
  static constexpr int CtaTileN = EffectiveTileN / ClusterSize;
  static constexpr int NumSfbRowAtoms = (TileN + 127) / 128;
  static constexpr int AccumStages = numAccumStages(TileN, TileK);
  static_assert(EffectiveTileN <= TileN && EffectiveTileN % 16 == 0);
  static_assert(EffectiveTileN % ClusterSize == 0);
  static_assert(AccumStages * EffectiveTileN + (TileK / 32) * (1 + NumSfbRowAtoms) <= hal::ActiveArch::TmemColumns);
  // FP4 expands to one byte per element in SMEM.
  static constexpr int WeightStageBytes = 128 * TileK;
  static constexpr int ActivationStageBytes = CtaTileN * TileK;
  static constexpr int SfaStageBytes = 512 * (TileK / 128);
  static constexpr int SfbStageBytes = 512 * NumSfbRowAtoms * (TileK / 128);

  using LayoutSFA = W4ScaleLayout;
  using LayoutSFB = W4ScaleLayout;
  using MainloopPipeline = hal::TmaUmmaPipeline<LoadStages, ClusterSize>;
  using MainloopPipelineState = typename MainloopPipeline::PipelineState;
  using CacheHint = hal::TmaCacheHint;

  struct Arguments {
    const void* ptr_A = nullptr;
    const void* ptr_B = nullptr;
    const void* ptr_SFA = nullptr;
    W4ScaleLayout layout_SFA{};
    const void* ptr_SFB = nullptr;
    W4ScaleLayout layout_SFB{};
  };

  struct alignas(128) TensorStorage {
    uint8_t smem_A[WeightStageBytes * LoadStages];
    uint8_t smem_B[ActivationStageBytes * ActivationStages];
    uint8_t smem_SFA[SfaStageBytes * LoadStages];
    uint8_t smem_SFB[SfbStageBytes * ActivationStages];
  };

  struct MmaParams {
    uint32_t dataA;
    uint32_t dataB;
    uint32_t sharedScaleA;
    uint32_t sharedScaleB;
    uint32_t scaleA;
    uint32_t scaleB;
  };

  static constexpr uint32_t WeightTransactionBytes = ClusterSize * (WeightStageBytes / 2 + SfaStageBytes);
  static constexpr uint32_t SfbTransactionBytes = ClusterSize * SfbStageBytes;
  static constexpr uint32_t ActivationTransactionBytes = EffectiveTileN * TileK + SfbTransactionBytes;
  static constexpr uint32_t TmaTransactionBytes = WeightTransactionBytes + ActivationTransactionBytes;

  template <int... SubTileNs>
  struct SubtileActivationTmaSet {
    static constexpr int Count = int(sizeof...(SubTileNs));
    static constexpr int Values[Count] = {SubTileNs...};
    CUtensorMap descriptors[Count];

    static SubtileActivationTmaSet make(const ProblemShape& shape, const Arguments& args) {
      return SubtileActivationTmaSet{
          {hal::makeActivationSubtileMap<1, ClusterSize, SubTileNs>(args.ptr_B, shape.n, shape.k, shape.l)...}};
    }

#if defined(__CUDACC__)
    MSCCLPP_DEVICE_INLINE void prefetch() const {
#pragma unroll
      for (int i = 0; i < Count; ++i) {
        hal::prefetchTmaDescriptor(&descriptors[i]);
      }
    }

    template <int I = 0>
    MSCCLPP_DEVICE_INLINE void select(int validRows, const CUtensorMap*& desc, uint32_t& txBytes) const {
      if constexpr (I < Count) {
        constexpr int SubN = Values[I];
        if (validRows <= SubN) {
          desc = &descriptors[I];
          txBytes = uint32_t(SubN * TileK) + SfbTransactionBytes;
          return;
        }
        select<I + 1>(validRows, desc, txBytes);
      }
    }
#endif
  };

  using SubtileTmaB = std::conditional_t<
      (TileN > 192),
      std::conditional_t<(EffectiveTileN > 224), SubtileActivationTmaSet<32, 64, 96, 128, 160, 192, 224>,
                         SubtileActivationTmaSet<32, 64, 96, 128, 160, 192>>,
      std::conditional_t<TileN == 192, SubtileActivationTmaSet<32, 64, 96, 128, 160>,
                         std::conditional_t<BalancedTokenTiles, SubtileActivationTmaSet<32, 64, 96>,
                                            SubtileActivationTmaSet<32, 64>>>>;

  struct Replica {
    CUtensorMap data;
    CUtensorMap scales;
    const void* packedA;
    const void* packedSFA;
  };

  struct alignas(128) Params {
    CUtensorMap tmaLoadA;
    CUtensorMap tmaLoadB;
    CUtensorMap tmaLoadSFA;
    CUtensorMap tmaLoadSFB;
    SubtileTmaB subtileTmaB;
    W4ScaleLayout layout_SFA;
    W4ScaleLayout layout_SFB;
    std::conditional_t<W4Hybrid, Replica, EmptyStorage> replica;
  };

  // Activation buffer slot of a pipeline step. Weights use state.index().
  __host__ __device__ static constexpr int activationStage(const MainloopPipelineState& state) {
    if constexpr (ActivationStages == LoadStages)
      return state.index();
    else
      return int(state.completed % uint32_t(ActivationStages));
  }

  const Params& params_;
  uint32_t ctaRank_;

  MSCCLPP_DEVICE_INLINE W4A8Mainloop(const Params& params, uint32_t ctaRank) : params_(params), ctaRank_(ctaRank) {}

  __host__ __device__ static constexpr int mmaRows(int validRows) { return (validRows + 15) / 16 * 16; }

  // Aligns the TMEM SFB base column to tile `tileBlock`'s starting row within its first 128-row scale-factor atom.
  __host__ __device__ static constexpr uint32_t sliceScaleFactorB(uint32_t scaleB, int tileBlock) {
    constexpr uint32_t ScaleAtomRows = 128u;
    constexpr uint32_t RowsPerScaleCol = 32u;
    if constexpr (TilePitch % ScaleAtomRows != 0) {
      const uint32_t rowOffsetInAtom = (uint32_t(tileBlock) * uint32_t(TilePitch)) % ScaleAtomRows;
      return scaleB + rowOffsetInAtom / RowsPerScaleCol;
    }
    return scaleB;
  }

  static bool can_implement(const ProblemShape& shape, const Arguments& args) {
    auto [m, n, k, experts] = shape;
    auto samePlane = [](W4ScaleLayout a, W4ScaleLayout b) {
      return a.rows == b.rows && a.kBlocks == b.kBlocks && a.rowStride == b.rowStride;
    };
    return k % 128 == 0 && samePlane(W4ScaleLayout::make(m, k, experts, false), args.layout_SFA) &&
           samePlane(W4ScaleLayout::make(n, k, experts, true), args.layout_SFB);
  }

  static Params to_underlying_arguments(const ProblemShape& shape, const Arguments& args, void*) {
    auto [m, n, k, experts] = shape;
    Params params{};
    params.tmaLoadA = hal::makeDataMap<4, true, 128>(args.ptr_A, m, k, experts, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
    params.tmaLoadB = hal::makeDataMap<8, false, CtaTileN>(args.ptr_B, n, k, experts);
    params.tmaLoadSFA = hal::makeW4ScaleMap<TileK, ClusterSize, true, 1>(args.ptr_SFA, m, k, experts,
                                                                         CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
    params.tmaLoadSFB = hal::makeW4ScaleMap<TileK, ClusterSize, false, NumSfbRowAtoms>(args.ptr_SFB, n, k, experts);
    params.subtileTmaB = SubtileTmaB::make(shape, args);
    params.layout_SFA = args.layout_SFA;
    params.layout_SFB = args.layout_SFB;
    return params;
  }

#if defined(__CUDACC__)
  // Accumulator slots precede both scale fragments in TMEM.
  MSCCLPP_DEVICE_INLINE static MmaParams mmaInit(uint32_t accumulators, TensorStorage& shared) {
    const uint32_t scaleA = hal::accumulatorStage<EffectiveTileN>(accumulators, AccumStages);
    return {uint32_t(__cvta_generic_to_shared(shared.smem_A)),
            uint32_t(__cvta_generic_to_shared(shared.smem_B)),
            uint32_t(__cvta_generic_to_shared(shared.smem_SFA)),
            uint32_t(__cvta_generic_to_shared(shared.smem_SFB)),
            scaleA,
            scaleA + uint32_t(TileK / 32)};
  }

  MSCCLPP_DEVICE_INLINE static void loadTail(MainloopPipeline pipeline, MainloopPipelineState state) {
    pipeline.producerTail(state);
  }

  MSCCLPP_DEVICE_INLINE void prefetch() const {
    if (hal::electOneSync()) {
      hal::prefetchTmaDescriptor(&params_.tmaLoadA);
      hal::prefetchTmaDescriptor(&params_.tmaLoadB);
      hal::prefetchTmaDescriptor(&params_.tmaLoadSFA);
      hal::prefetchTmaDescriptor(&params_.tmaLoadSFB);
      params_.subtileTmaB.prefetch();
    }
  }

  template <int Operands = 0, ActivationDtype ActDtype = ActivationDtype::Mxfp8, bool Split = false>
  MSCCLPP_DEVICE_INLINE MainloopPipelineState load(MainloopPipeline pipe, MainloopPipelineState state,
                                                   TensorStorage& shared, TaskCoord coord, int kFirst, int kTiles,
                                                   int validRows, bool weightEvictNormal) const {
    const int m = coord.m / ClusterSize;
    const int n = coord.n;
    int expert = coord.expert;
    const auto* aDesc = &params_.tmaLoadA;
    const auto* sfaDesc = &params_.tmaLoadSFA;
    if constexpr (Split) {
      if (expert == 4) {
        // Replica maps have one plane. Broadcast B/SFB maps also bounds-check the expert coordinate.
        expert = 0;
        aDesc = &params_.replica.data;
        sfaDesc = &params_.replica.scales;
      }
    }
    const int ctaIdx = int(ctaRank_);
    const int weightRow = (m * ClusterSize + ctaIdx) * 128;
    const int activationRow = hal::activationTmaRow<TilePitch, ClusterSize>(n, ctaIdx, validRows);
    const auto weightHint = weightEvictNormal ? CacheHint::EvictNormal : CacheHint::EvictFirst;
    const CUtensorMap* bDesc = &params_.tmaLoadB;
    uint32_t actTxBytes = ActivationTransactionBytes;
    params_.subtileTmaB.select(validRows, bDesc, actTxBytes);
    if constexpr (ActDtype == ActivationDtype::Fp8Static) actTxBytes -= SfbTransactionBytes;
    const uint32_t txBytes =
        Operands == 1 ? WeightTransactionBytes : (Operands == 2 ? actTxBytes : WeightTransactionBytes + actTxBytes);

    uint64_t waitNs = 0;
    uint64_t issueNs = 0;
    const int iterations = kTiles;
    for (; kTiles > 0; --kTiles, ++kFirst) {
      auto start = traceKernelClock();
      // Each step loads one weight stage and one activation stage. Weights may run LoadStages steps ahead of MMA,
      // activations ActivationStages.
      constexpr bool LoadsActivationOnly = Operands == 2;
      constexpr int BufferDepth = LoadsActivationOnly ? ActivationStages : LoadStages;
      pipe.template producerAcquire<BufferDepth>(state);
      waitNs += traceKernelClock() - start;
      auto* barrier = pipe.producerGetBarrier(state);
      const int stage = state.index();
      const int actStage = activationStage(state);
      start = traceKernelClock();
      if (hal::electOneSync()) {
        if (ctaIdx == 0) hal::arriveAndExpectTx(barrier, txBytes);
        if constexpr (Operands != 2) {
#pragma unroll
          for (int box = 0; box < TileK / 128; ++box) {
            hal::issueTma<ClusterSize>(aDesc, barrier, shared.smem_A,
                                       hal::dataTmaTile<TileK, 128>(stage, box, weightRow, kFirst, expert), weightHint);
          }
          hal::issueTma<ClusterSize>(sfaDesc, barrier, shared.smem_SFA,
                                     hal::w4ScaleTmaTile<TileK, ClusterSize, true>(stage, ctaIdx, m, kFirst, expert),
                                     weightHint);
        }
        if constexpr (Operands != 1) {
#pragma unroll
          for (int box = 0; box < TileK / 128; ++box) {
            hal::issueTma<ClusterSize>(bDesc, barrier, shared.smem_B,
                                       hal::dataTmaTile<TileK, CtaTileN>(actStage, box, activationRow, kFirst, expert),
                                       CacheHint::EvictLast);
          }
          if constexpr (ActDtype == ActivationDtype::Mxfp8) {
            hal::issueTma<ClusterSize, ClusterSize == 2>(
                &params_.tmaLoadSFB, barrier, shared.smem_SFB,
                hal::w4ScaleTmaTile<TileK, ClusterSize, false, TilePitch>(actStage, ctaIdx, n, kFirst, expert),
                CacheHint::EvictLast, uint16_t((1u << ClusterSize) - 1u));
          }
        }
      }
      issueNs += traceKernelClock() - start;
      ++state;
    }
    traceKernelTotal(KernelTracePhase::LoadAcquire, waitNs, iterations);
    traceKernelTotal(KernelTracePhase::TmaIssue, issueNs, iterations);
    return state;
  }
#endif
};

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W4A8_MAINLOOP_CUH_
