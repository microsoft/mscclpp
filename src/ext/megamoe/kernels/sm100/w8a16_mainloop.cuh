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

constexpr int W8WeightTileM = 128;
constexpr int W8WeightTileK = 128;
constexpr int W8WeightStageBytes = W8WeightTileM * W8WeightTileK;
constexpr int W8ScaleTileK = W8WeightTileK / MxfpScaleBlockSize;
constexpr int W8ScaleStageBytes = W8WeightTileM * W8ScaleTileK;

__host__ __device__ constexpr int w8RawOffset(int stage, int lane, int k) {
  // SW128: the low three row bits select the 16-byte K swizzle.
  return stage * W8WeightStageBytes + lane * W8WeightTileK + (k ^ ((lane & 7) * 16));
}

__host__ __device__ constexpr int w8ScaleOffset(int stage, int lane, int k32) {
  return stage * W8ScaleStageBytes + k32 * W8WeightTileM + lane;
}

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
    alignas(512) uint8_t smem_A[W8WeightStageBytes * LoadStages];
    alignas(1024) uint8_t smem_B[TileN * W8WeightTileK * LoadStages];
    uint8_t smem_scale[W8ScaleStageBytes * LoadStages];
  };

  using Load2TransformPipeline = hal::W8WeightPipeline<LoadStages>;
  using Load2MmaPipeline = hal::TmaUmmaPipeline<LoadStages, 2>;
  using Transform2MmaPipeline = hal::W8TransformPipeline<TransformStages>;
  using Mma2AccumPipeline = hal::AccumulatorPipeline<AccumStages, 2>;
  using Load2MmaPipelineState = typename Load2MmaPipeline::PipelineState;
  using Load2TransformPipelineState = typename Load2TransformPipeline::PipelineState;
  static constexpr uint32_t TmaTransactionBytes_A = W8WeightStageBytes + W8ScaleStageBytes;
  static constexpr uint32_t TmaTransactionBytes_B = TileN * W8WeightTileK * 2;

  template <int... SubTileNs>
  struct SubtileActivationTmaSet {
    static constexpr int Count = int(sizeof...(SubTileNs));
    static constexpr int Values[Count] = {SubTileNs...};
    CUtensorMap descriptors[Count];

    static SubtileActivationTmaSet make(const ProblemShape& shape, const Arguments& args,
                                        CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
      return SubtileActivationTmaSet{
          {hal::makeActivationSubtileMap<2, 2, SubTileNs>(args.ptr_B, shape.n, shape.k, shape.l, l2Promotion)...}};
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
    CUtensorMap tmaLoadB;
    SubtileTmaB subtileTmaB;
    const uint8_t* ptrA;
    const uint8_t* ptrS;
    int mBlocks;
    int kTiles;
#if MSCCLPP_MEGAMOE_EXPERT_SLOT
    const uint8_t* replicaA;
    const uint8_t* replicaS;
    ExpertSlotReader slot;
#endif
  };

  explicit MSCCLPP_DEVICE_INLINE W8A16MainloopT(uint32_t ctaRank) : ctaRank_(ctaRank) {}

  static bool can_implement(const ProblemShape& shape, const Arguments& args) {
    // Pre-SW128 K-tile-contiguous A and scale buffers, 16-byte aligned.
    return shape.k % W8WeightTileK == 0 && shape.m % W8WeightTileM == 0 && args.ptr_A != nullptr &&
           args.ptr_S != nullptr &&
           ((reinterpret_cast<uintptr_t>(args.ptr_A) | reinterpret_cast<uintptr_t>(args.ptr_S)) & 15u) == 0u;
  }

  static Params to_underlying_arguments(const ProblemShape& shape, const Arguments& args, void*) {
    auto [m, n, k, experts] = shape;
    Params params{};
    constexpr auto kW8L2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
    params.tmaLoadB = hal::makeActivationSubtileMap<2, 2, TileN>(args.ptr_B, n, k, experts, kW8L2Promotion);
    params.subtileTmaB = SubtileTmaB::make(shape, args, kW8L2Promotion);
    params.ptrA = static_cast<const uint8_t*>(args.ptr_A);
    params.ptrS = static_cast<const uint8_t*>(args.ptr_S);
    params.mBlocks = m / W8WeightTileM;
    params.kTiles = k / W8WeightTileK;
    return params;
  }

  __host__ __device__ static constexpr uint32_t weightTmemBase(uint32_t accumulator) {
    return hal::accumulatorStage<TileN>(accumulator, AccumStages);
  }

#if defined(__CUDACC__)
  MSCCLPP_DEVICE_INLINE static void prefetch(const Params& params) {
    if (threadIdx.x % WARP_SIZE == 0) {
      hal::prefetchTmaDescriptor(&params.tmaLoadB);
      params.subtileTmaB.prefetch();
    }
  }

  MSCCLPP_DEVICE_INLINE Load2TransformPipelineState load_A(const Params& params, Load2TransformPipeline pipe,
                                                           Load2TransformPipelineState state, TensorStorage& shared,
                                                           TaskCoord coord, int kFirst, int kTiles,
                                                           bool weightEvictNormal) const {
    const uint8_t* ptrA = params.ptrA;
    const uint8_t* ptrS = params.ptrS;
#if MSCCLPP_MEGAMOE_EXPERT_SLOT
    if (coord.expert == params.slot.expert) {
      params.slot.wait();
      ptrA = params.replicaA;
      ptrS = params.replicaS;
      coord.expert = 0;
    }
#endif
    const size_t plane =
        (size_t(coord.expert) * params.mBlocks + (coord.m / 2 * 2 + int(ctaRank_))) * params.kTiles + kFirst;
    ptrA += plane * W8WeightStageBytes;
    ptrS += plane * W8ScaleStageBytes;
    const auto hint = weightEvictNormal ? hal::TmaCacheHint::EvictNormal : hal::TmaCacheHint::EvictFirst;
    auto ready = pipe.producerTryAcquire(state, kTiles <= 0);
#pragma unroll 1
    for (; kTiles > 0; --kTiles, ptrA += W8WeightStageBytes, ptrS += W8ScaleStageBytes) {
      pipe.producerAcquire(state, ready);
      const int stage = state.index();
      auto* barrier = pipe.producerGetBarrier(state);
      ++state;
      ready = pipe.producerTryAcquire(state, kTiles <= 1);
      hal::issueTma(ptrA, barrier, shared.smem_A, stage * W8WeightStageBytes, uint32_t(W8WeightStageBytes), hint);
      hal::issueTma(ptrS, barrier, shared.smem_scale, stage * W8ScaleStageBytes, uint32_t(W8ScaleStageBytes), hint);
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
