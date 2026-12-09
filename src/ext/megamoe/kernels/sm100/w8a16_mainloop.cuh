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

__host__ __device__ constexpr uint64_t w8ActivationDescriptor(uint32_t base, int stage, int k16) {
  const uint32_t offset16 = uint32_t(stage) * 1024u + (uint32_t(k16) / 4u) * 512u + (uint32_t(k16) % 4u) * 2u;
  return w4SmemDescriptor16(base, offset16, false);
}

__host__ __device__ constexpr uint32_t w8Instruction(int rows) {
  return scal::cuda::sm100::desc_idesc_bf16(2u, uint32_t(rows));
}

struct W8A16Mainloop {
  struct Arguments {
    const void* ptr_A = nullptr;
    const void* ptr_B = nullptr;
    const void* ptr_S = nullptr;
  };

  struct alignas(1024) TensorStorage {
    alignas(512) uint8_t smem_A[16384 * W8LoadStages];
    alignas(1024) uint8_t smem_B[16384 * W8LoadStages];
    uint8_t smem_scale[512 * W8LoadStages];
  };

  using Load2TransformPipeline = hal::W8WeightPipeline<W8LoadStages>;
  using Load2MmaPipeline = hal::TmaUmmaPipeline<W8LoadStages, 2>;
  using Transform2MmaPipeline = hal::W8TransformPipeline<W8TransformStages>;
  using Mma2AccumPipeline = hal::AccumulatorPipeline<W8AccumStages, 2>;
  using Load2MmaPipelineState = typename Load2MmaPipeline::PipelineState;
  using Load2TransformPipelineState = typename Load2TransformPipeline::PipelineState;
  static constexpr uint32_t TmaTransactionBytes_A = 128 * 128 + 128 * 4;
  static constexpr uint32_t TmaTransactionBytes_B = 128 * 128 * 2;

  struct alignas(128) Params {
    CUtensorMap tmaLoadScale;
    CUtensorMap tmaLoadA;
    CUtensorMap tmaLoadB;
    CUtensorMap tmaDescB64;
    CUtensorMap tmaDescB32;
  };

  explicit MSCCLPP_DEVICE_INLINE W8A16Mainloop(uint32_t ctaRank) : ctaRank_(ctaRank) {}

  static bool can_implement(const ProblemShape& shape, const Arguments& args) {
    // K-major A/B and row-major scales, 16-byte vector alignment.
    return shape.k % 16 == 0 && shape.m % 16 == 0 && args.ptr_S != nullptr;
  }

  static Params to_underlying_arguments(const ProblemShape& shape, const Arguments& args, void*) {
    auto [m, n, k, experts] = shape;
    Params params{};
    params.tmaLoadA = hal::makeDataMap<8, true, 128>(args.ptr_A, m, k, experts);
    params.tmaLoadB = hal::makeActivationSubtileMap<2, 2, 128>(args.ptr_B, n, k, experts);
    params.tmaLoadScale = hal::makeW8ScaleMap(args.ptr_S, m, k, experts);
    params.tmaDescB64 = hal::makeActivationSubtileMap<2, 2, 64>(args.ptr_B, n, k, experts);
    params.tmaDescB32 = hal::makeActivationSubtileMap<2, 2, 32>(args.ptr_B, n, k, experts);
    return params;
  }

  __host__ __device__ static constexpr uint32_t weightTmemBase(uint32_t accumulator) {
    return hal::accumulatorStage<128>(accumulator, W8AccumStages);
  }

#if defined(__CUDACC__)
  MSCCLPP_DEVICE_INLINE static void prefetch(const Params& params) {
    if (threadIdx.x % WARP_SIZE == 0) {
      hal::prefetchTmaDescriptor(&params.tmaLoadA);
      hal::prefetchTmaDescriptor(&params.tmaLoadB);
      hal::prefetchTmaDescriptor(&params.tmaLoadScale);
      hal::prefetchTmaDescriptor(&params.tmaDescB64);
      hal::prefetchTmaDescriptor(&params.tmaDescB32);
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
    const int row = hal::activationTmaRow<128, 2>(coord.n, ctaIdx, validRows);
    const CUtensorMap* bDesc = &params.tmaLoadB;
    uint32_t actTxBytes = TmaTransactionBytes_B;
    if (validRows <= 32) {
      bDesc = &params.tmaDescB32;
      actTxBytes = 32 * 128 * 2;
    } else if (validRows <= 64) {
      bDesc = &params.tmaDescB64;
      actTxBytes = 64 * 128 * 2;
    }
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
                         hal::dataTmaTile<128, 64, 64>(stage, box, row, kFirst, coord.expert),
                         hal::TmaCacheHint::EvictNormal);
      }
    }
    return state;
  }
#endif

 private:
  uint32_t ctaRank_;
};

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_KERNELS_SM100_W8A16_MAINLOOP_CUH_
