// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W8A16_MAINLOOP_CUH_
#define MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W8A16_MAINLOOP_CUH_

#include <cstddef>
#include <cstdint>

#include "hal/pipeline.cuh"
#include "hal/tcgen05.cuh"
#include "hal/tma.cuh"
#include "kernels/sm100/w4a8_mainloop.cuh"
#include "megamoe_tasks.cuh"

namespace mscclpp::megamoe {

__host__ __device__ constexpr int w8RawOffset(int stage, int lane, int k) {
  // SW128: the low three row bits select the 16-byte K swizzle.
  return stage * 16384 + lane * 128 + (k ^ ((lane & 7) * 16));
}

__host__ __device__ constexpr int w8ScaleOffset(int stage, int lane, int k32) { return stage * 512 + k32 * 128 + lane; }

__host__ __device__ constexpr uint32_t w8WeightAddress(uint32_t base, int stage, int k16, int lane = 0) {
  return base + uint32_t(stage * 64 + k16 * 8) + ((uint32_t(lane) & 96u) << 16);
}

template <int CtaTileN = 64>
__host__ __device__ constexpr uint64_t w8ActivationDescriptor(uint32_t base, int stage, int k16) {
  constexpr uint32_t BoxOffset16 = uint32_t(CtaTileN) * 8u;
  const uint32_t offset16 =
      uint32_t(stage) * (2u * BoxOffset16) + (uint32_t(k16) / 4u) * BoxOffset16 + (uint32_t(k16) % 4u) * 2u;
  return w4SmemDescriptor16(base, offset16, false);
}

__host__ __device__ constexpr uint32_t w8Instruction(int rows) {
  return scal::cuda::sm100::desc_idesc_bf16(2u, uint32_t(rows));
}

template <int TileN = W8TileN, int LoadStages = W8LoadStages, int TransformStages = W8TransformStages,
          int AccumStages = W8AccumStages, bool BalancedTokenTiles = W8BalancedTokenTiles>
struct W8A16MainloopT {
  static_assert(TileN == 128 || TileN == 160 || TileN == 192);
  static_assert(AccumStages * TileN + TransformStages * 64 <= hal::ActiveArch::TmemColumns);
  static constexpr int EffectiveTileN = TileN;
  static constexpr int CtaTileN = TileN / 2;

  struct Arguments {
    const void* ptr_A = nullptr;
    const void* ptr_B = nullptr;
    const void* ptr_S = nullptr;
  };

  struct alignas(1024) TensorStorage {
    alignas(512) uint8_t smem_A[16384 * LoadStages];
    alignas(1024) uint8_t smem_B[TileN * 128 * LoadStages];
    uint8_t smem_scale[512 * LoadStages];
  };

  using Load2TransformPipeline = hal::W8WeightPipeline<LoadStages>;
  using Load2MmaPipeline = hal::TmaUmmaPipeline<LoadStages, 2>;
  using Transform2MmaPipeline = hal::W8TransformPipeline<TransformStages>;
  using Mma2AccumPipeline = hal::AccumulatorPipeline<AccumStages, 2>;
  using Load2MmaPipelineState = typename Load2MmaPipeline::PipelineState;
  using Load2TransformPipelineState = typename Load2TransformPipeline::PipelineState;
  static constexpr uint32_t TmaTransactionBytes_A = 128 * 128 + 128 * 4;
  static constexpr uint32_t TmaTransactionBytes_B = TileN * 128 * 2;

  template <int... SubTileNs>
  struct SubtileActivationTmaSet {
    static constexpr int Count = int(sizeof...(SubTileNs));
    static constexpr int Values[Count] = {SubTileNs...};
    CUtensorMap descriptors[Count];

    static SubtileActivationTmaSet make(const ProblemShape& shape, const Arguments& args) {
      return SubtileActivationTmaSet{
          {hal::makeActivationSubtileMap<2, 2, SubTileNs>(args.ptr_B, shape.n, shape.k, shape.l)...}};
    }

#if defined(__CUDACC__)
    MSCCLPP_DEVICE_INLINE void prefetch() const {
#pragma unroll
      for (int i = 0; i < Count; ++i) hal::prefetchTmaDescriptor(&descriptors[i]);
    }

    template <int I = 0>
    MSCCLPP_DEVICE_INLINE void select(int validRows, const CUtensorMap*& desc, uint32_t& txBytes) const {
      if constexpr (I < Count) {
        constexpr int SubN = Values[I];
        if (validRows <= SubN) {
          desc = &descriptors[I];
          txBytes = uint32_t(SubN) * 128u * 2u;
          return;
        }
        select<I + 1>(validRows, desc, txBytes);
      }
    }
#endif
  };

  using SubtileTmaB =
      std::conditional_t<TileN == 192, SubtileActivationTmaSet<32, 64, 96, 128, 160>,
                         std::conditional_t<TileN == 160, SubtileActivationTmaSet<32, 64, 96, 128>,
                                            std::conditional_t<BalancedTokenTiles, SubtileActivationTmaSet<32, 64, 96>,
                                                               SubtileActivationTmaSet<32, 64>>>>;

  struct alignas(128) Params {
    CUtensorMap tmaLoadScale;
    CUtensorMap tmaLoadA;
    CUtensorMap tmaLoadB;
    SubtileTmaB subtileTmaB;
  };

  explicit MSCCLPP_DEVICE_INLINE W8A16MainloopT(uint32_t ctaRank) : ctaRank_(ctaRank) {}

  static bool can_implement(const ProblemShape& shape, const Arguments& args) {
    // K-major A/B and row-major scales, 16-byte vector alignment.
    return shape.k % 16 == 0 && shape.m % 16 == 0 && args.ptr_S != nullptr;
  }

  static Params to_underlying_arguments(const ProblemShape& shape, const Arguments& args, void*) {
    auto [m, n, k, experts] = shape;
    Params params{};
    params.tmaLoadA = hal::makeDataMap<8, true, 128>(args.ptr_A, m, k, experts);
    params.tmaLoadB = hal::makeActivationSubtileMap<2, 2, TileN>(args.ptr_B, n, k, experts);
    params.tmaLoadScale = hal::makeW8ScaleMap(args.ptr_S, m, k, experts);
    params.subtileTmaB = SubtileTmaB::make(shape, args);
    return params;
  }

  __host__ __device__ static constexpr uint32_t weightTmemBase(uint32_t accumulator) {
    return hal::accumulatorStage<TileN>(accumulator, AccumStages);
  }

#if defined(__CUDACC__)
  MSCCLPP_DEVICE_INLINE static void prefetch(const Params& params) {
    if (threadIdx.x % WARP_SIZE == 0) {
      hal::prefetchTmaDescriptor(&params.tmaLoadA);
      hal::prefetchTmaDescriptor(&params.tmaLoadB);
      hal::prefetchTmaDescriptor(&params.tmaLoadScale);
      params.subtileTmaB.prefetch();
    }
  }

  MSCCLPP_DEVICE_INLINE Load2TransformPipelineState load_A(const Params& params, Load2TransformPipeline pipe,
                                                           Load2TransformPipelineState state, TensorStorage& shared,
                                                           TaskCoord coord, int kFirst, int kTiles,
                                                           bool weightEvictNormal) const {
    const int row = (coord.m / 2 * 2 + int(ctaRank_)) * 128;
    const auto hint = weightEvictNormal ? hal::TmaCacheHint::EvictNormal : hal::TmaCacheHint::EvictFirst;
    auto ready = pipe.producerTryAcquire(state, kTiles <= 0);
#pragma unroll 1
    for (; kTiles > 0; --kTiles, ++kFirst) {
      pipe.producerAcquire(state, ready);
      const int stage = state.index();
      auto* barrier = pipe.producerGetBarrier(state);
      ++state;
      ready = pipe.producerTryAcquire(state, kTiles <= 1);
      hal::issueTma<1>(&params.tmaLoadA, barrier, shared.smem_A,
                       hal::dataTmaTile<128, 128>(stage, 0, row, kFirst, coord.expert), hint);
      hal::issueTma<1>(&params.tmaLoadScale, barrier, shared.smem_scale,
                       hal::w8ScaleTmaTile(stage, row, kFirst, coord.expert), hint);
    }
    return state;
  }

  MSCCLPP_DEVICE_INLINE Load2MmaPipelineState load_B(const Params& params, Load2MmaPipeline pipe,
                                                     Load2MmaPipelineState state, TensorStorage& shared,
                                                     TaskCoord coord, int kFirst, int kTiles, int validRows) const {
    const int ctaIdx = int(ctaRank_);
    const int row = hal::activationTmaRow<TileN, 2>(coord.n, ctaIdx, validRows);
    const CUtensorMap* bDesc = &params.tmaLoadB;
    uint32_t actTxBytes = TmaTransactionBytes_B;
    params.subtileTmaB.select(validRows, bDesc, actTxBytes);
    auto ready = pipe.producerTryAcquire(state, kTiles <= 0);
#pragma unroll 1
    for (; kTiles > 0; --kTiles, ++kFirst) {
      pipe.producerAcquire(state, ready);
      const int stage = state.index();
      auto* barrier = pipe.producerGetBarrier(state);
      if (ctaIdx == 0) hal::arriveAndExpectTx(barrier, actTxBytes);
      ++state;
      ready = pipe.producerTryAcquire(state, kTiles <= 1);
#pragma unroll
      for (int box = 0; box < 2; ++box) {
        hal::issueTma<2>(bDesc, barrier, shared.smem_B,
                         hal::dataTmaTile<128, CtaTileN, 64>(stage, box, row, kFirst, coord.expert),
                         hal::TmaCacheHint::EvictNormal);
      }
    }
    return state;
  }
#endif

 private:
  uint32_t ctaRank_;
};

using W8A16Mainloop = W8A16MainloopT<>;

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W8A16_MAINLOOP_CUH_
