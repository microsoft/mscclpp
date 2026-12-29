// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_EPILOGUE_CUH_
#define MSCCLPP_EXT_MEGAMOE_EPILOGUE_CUH_

#include "hal/math.cuh"
#include "hal/quantization.cuh"
#include "megamoe_device.cuh"
#include "megamoe_tasks.cuh"
#include "megamoe_trace.cuh"

namespace mscclpp::megamoe {

#if MSCCLPP_BULK_AVAILABLE

// Token-major post-SwiGLU FC1 scratch [ChunkTokens, 64].
template <int CtaFc1M>
MSCCLPP_DEVICE_INLINE int fc1ScratchIdx(int tokenIdx, int featureIdx) {
  static_assert(CtaFc1M == 64);
  int swizzle = ((tokenIdx & 3) << 2) | (((tokenIdx >> 3) & 1) << 4);
  return tokenIdx * CtaFc1M + (featureIdx ^ swizzle);
}

template <int LocalMode, class KernelParams>
MSCCLPP_DEVICE_INLINE float fc1RouteWeight(const KernelParams& params, int storageRow) {
  if constexpr (LocalMode == 2) return 1.0f;
  if constexpr (LocalMode == 1) {
    int id = at<int>(params.local, params.symmetric.topkIds)[storageRow];
    assert(id >= -1 && id <= 0);
    return id == 0 ? at<float>(params.local, params.symmetric.topkWeights)[storageRow] : 0.0f;
  }
  return params.config.combineRouteWeights ? 1.0f : params.workspace.routes[storageRow].weight;
}

template <int EpilogueThreads>
MSCCLPP_DEVICE_INLINE void syncBeforeFc1ScratchWrite(int tokenOffset, bool interleaved) {
  if (tokenOffset == 0 && interleaved) bulkStoreWaitSource();
  if (tokenOffset > 0 || interleaved) {
    hal::namedBarrierSync(EpilogueThreads, hal::EpilogueBarrierId);
  }
}

template <int HalfTokens>
MSCCLPP_DEVICE_INLINE void clampGateUpArray(float (&gate)[HalfTokens], float (&up)[HalfTokens], float clampLimit) {
  if (clampLimit < 0.0f) return;
#pragma unroll
  for (int i = 0; i < HalfTokens; ++i) {
    gate[i] = fminf(gate[i], clampLimit);
    up[i] = fmaxf(-clampLimit, fminf(up[i], clampLimit));
  }
}

template <int CtaFc1M, int HalfTokens, bool FastMath>
MSCCLPP_DEVICE_INLINE void writeSwigluPairsToScratch(float* scratch, int baseToken, int outFeature,
                                                     const float (&gate)[HalfTokens], const float (&up)[HalfTokens],
                                                     bool bf16Round) {
  if (bf16Round) {
#pragma unroll
    for (int i = 0; i < HalfTokens; i += 2) {
      const float2 g = make_float2(gate[i], gate[i + 1]);
      const float2 u = make_float2(up[i], up[i + 1]);
      float2 pair;
      if constexpr (FastMath) {
        pair = hal::swigluPairBf16Round(g, u);
      } else {
        pair = hal::swigluPairBf16Exact(g, u);
      }
      scratch[fc1ScratchIdx<CtaFc1M>(baseToken + i, outFeature)] = pair.x;
      scratch[fc1ScratchIdx<CtaFc1M>(baseToken + i + 1, outFeature)] = pair.y;
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < HalfTokens; i += 2) {
    float2 pair = hal::swigluPair(make_float2(gate[i], gate[i + 1]), make_float2(up[i], up[i + 1]));
    scratch[fc1ScratchIdx<CtaFc1M>(baseToken + i, outFeature)] = pair.x;
    scratch[fc1ScratchIdx<CtaFc1M>(baseToken + i + 1, outFeature)] = pair.y;
  }
}

template <int CtaFc1M, int Features>
MSCCLPP_DEVICE_INLINE mscclpp::VectorType<float, Features> loadFc1ScratchVector(const float* scratch, int tokenInChunk,
                                                                                int featureOffset) {
  mscclpp::VectorType<float, Features> activated;
#pragma unroll
  for (int i = 0; i < Features / 4; ++i) {
    reinterpret_cast<mscclpp::f32x4*>(&activated)[i] =
        *reinterpret_cast<const mscclpp::f32x4*>(scratch + fc1ScratchIdx<CtaFc1M>(tokenInChunk, featureOffset + 4 * i));
  }
  return activated;
}

template <class Tiles>
MSCCLPP_DEVICE_INLINE void computeFc1HiddenCoord(const Task& task, int tokenOffset, int tokenInChunk, int featureOffset,
                                                 int& dstRow, int& column) {
  dstRow = storageRowIdx<Tiles>(task.tileIdx * Tiles::N + tokenOffset + tokenInChunk);
  column = task.mTileIdx * Tiles::Fc1M + (blockIdx.x % Tiles::ClusterSize) * Tiles::CtaFc1M + featureOffset;
}

template <int EpilogueThreads>
MSCCLPP_DEVICE_INLINE void finalizeFc1TaskStores() {
  // FC2 loads hidden through TMA; order every generic store of this task before its completion release.
  hal::fenceAsyncProxyGlobal();
  hal::namedBarrierSync(EpilogueThreads, hal::EpilogueBarrierId);
}

template <ActivationDtype ActDtype>
struct Fc1Activation;

template <>
struct Fc1Activation<ActivationDtype::Bf16> {
  template <int HalfTokens, class KernelParams>
  MSCCLPP_DEVICE_INLINE static void preprocessGateUp(const KernelParams&, float (&)[HalfTokens],
                                                     float (&)[HalfTokens]) {}

  template <int LocalMode, int ThreadsPerScale, class Activations, class KernelParams>
  MSCCLPP_DEVICE_INLINE static void quantizeAndStoreHidden(const KernelParams& params, const Task& task,
                                                           const Activations& activated, int tokenOffset,
                                                           int tokenInChunk, int featureOffset, int validRows,
                                                           int intermediate) {
    if (tokenInChunk >= validRows) return;
    using Tiles = typename KernelParams::Tiles;
    constexpr int Features = Activations::Size;
    int storageRow = 0;
    int column = 0;
    computeFc1HiddenCoord<Tiles>(task, tokenOffset, tokenInChunk, featureOffset, storageRow, column);
    float weight = fc1RouteWeight<LocalMode>(params, storageRow);
    Activations weighted = activated;
#pragma unroll
    for (int i = 0; i < Features; ++i) weighted[i] = __fmul_rn(weighted[i], weight);
    using PackedBf16 = mscclpp::VectorType<__bfloat16, Features>;
    auto* dst =
        reinterpret_cast<__bfloat16*>(params.workspace.hiddenActivations) + size_t(storageRow) * intermediate + column;
    *reinterpret_cast<PackedBf16*>(dst) = mscclpp::to<PackedBf16>(weighted);
  }
};

template <>
struct Fc1Activation<ActivationDtype::Fp8Static> {
  template <int HalfTokens, class KernelParams>
  MSCCLPP_DEVICE_INLINE static void preprocessGateUp(const KernelParams& params, float (&gate)[HalfTokens],
                                                     float (&up)[HalfTokens]) {
    const float actScale = params.config.activationScale;
#pragma unroll
    for (int i = 0; i < HalfTokens; ++i) {
      gate[i] *= actScale;
      up[i] *= actScale;
    }
  }

  template <int LocalMode, int ThreadsPerScale, class Activations, class KernelParams>
  MSCCLPP_DEVICE_INLINE static void quantizeAndStoreHidden(const KernelParams& params, const Task& task,
                                                           const Activations& activated, int tokenOffset,
                                                           int tokenInChunk, int featureOffset, int validRows,
                                                           int intermediate) {
    const float actScale = params.config.activationScale;
    const float invActScale = actScale != 0.0f ? (1.0f / actScale) : 0.0f;
    auto quantized = hal::quantizeE4M3(activated, invActScale);
    if (tokenInChunk < validRows) {
      using Tiles = typename KernelParams::Tiles;
      int storageRow = 0;
      int column = 0;
      computeFc1HiddenCoord<Tiles>(task, tokenOffset, tokenInChunk, featureOffset, storageRow, column);
      *reinterpret_cast<decltype(quantized)*>(params.workspace.hiddenActivations + size_t(storageRow) * intermediate +
                                              column) = quantized;
    }
  }
};

template <>
struct Fc1Activation<ActivationDtype::Mxfp8> {
  template <int HalfTokens, class KernelParams>
  MSCCLPP_DEVICE_INLINE static void preprocessGateUp(const KernelParams&, float (&)[HalfTokens],
                                                     float (&)[HalfTokens]) {}

  template <int LocalMode, int ThreadsPerScale, class Activations, class KernelParams>
  MSCCLPP_DEVICE_INLINE static void quantizeAndStoreHidden(const KernelParams& params, const Task& task,
                                                           const Activations& activated, int tokenOffset,
                                                           int tokenInChunk, int featureOffset, int validRows,
                                                           int intermediate) {
    const float maxAbs = hal::warpSubgroupMaxAbs<ThreadsPerScale>(activated);
    uint8_t scale;
    mscclpp::VectorType<__fp8_e4m3, Activations::Size> quantized;
    if (params.config.mxfp8QuantFastMath) {
      scale = hal::quantizeE8M0Scale<true>(maxAbs);
      quantized = hal::quantizeE4M3<true>(activated, hal::inverseE8M0Scale<true>(scale));
    } else {
      scale = hal::quantizeE8M0Scale<false>(maxAbs);
      quantized = hal::quantizeE4M3<false>(activated, hal::inverseE8M0Scale<false>(scale));
    }
    if (tokenInChunk < validRows) {
      using Tiles = typename KernelParams::Tiles;
      int storageRow = 0;
      int column = 0;
      computeFc1HiddenCoord<Tiles>(task, tokenOffset, tokenInChunk, featureOffset, storageRow, column);
      if (threadIdx.x % ThreadsPerScale == 0) {
        params.workspace.hiddenScales[params.fc2.layout_SFB(storageRow, column, 0)] = scale;
      }
      size_t offset;
      if constexpr (KernelParams::PackedRoutes) {
        // The two CTAs write the low and high 64 bytes of each K128 row.
        using B = W4ActivationPanels;
        static_assert(Tiles::Fc1M == B::K && Tiles::TokenStride == Tiles::N);
        const int row = B::row(task.tileIdx, storageRow);
        const int plane = B::plane(task.tileIdx, intermediate / B::K, task.mTileIdx);
        offset = (size_t(plane) * B::Rows + row) * B::K + unsigned(column) % B::K;
      } else {
        offset = size_t(storageRow) * intermediate + column;
      }
      *reinterpret_cast<decltype(quantized)*>(params.workspace.hiddenActivations + offset) = quantized;
    }
  }
};

template <int EpilogueThreads, int ChunkTokens, int LocalMode = 0, bool FastMath = true, class KernelParams,
          class Storage, class Values>
MSCCLPP_DEVICE_INLINE void activateFc1Chunk(const KernelParams& params, const Task& task, Storage& sharedStorage,
                                            const Values& values, int tokenOffset, int validRows, int intermediate,
                                            bool lastChunk, bool interleaved = false) {
  using Tiles = typename KernelParams::Tiles;
  using Activation = Fc1Activation<KernelParams::Activation>;
  constexpr int CtaTileM = Tiles::CtaM;
  constexpr int CtaFc1M = Tiles::CtaFc1M;
  constexpr int ReaderGroups = EpilogueThreads / CtaTileM;
  constexpr int ReadTokens = ChunkTokens / ReaderGroups;
  constexpr int HalfTokens = ReadTokens / 2;
  // Each thread activates consecutive features of one token; ThreadsPerScale lanes share one E8M0 scale.
  constexpr int Features = ChunkTokens * CtaFc1M / EpilogueThreads;
  constexpr int ThreadsPerToken = CtaFc1M / Features;
  constexpr int ThreadsPerScale = MxfpScaleBlockSize / Features;
  static_assert(CtaFc1M == 64 && HalfTokens % 2 == 0 && (Features == 4 || Features == 8 || Features == 16));

  const int laneIdx = threadIdx.x % WARP_SIZE;
  const int warpInGroup = (threadIdx.x % CtaTileM) / WARP_SIZE;
  const int readerGroup = threadIdx.x / CtaTileM;
  const bool isUpHalf = (laneIdx & (WARP_SIZE / 2)) != 0;
  const int outFeature = warpInGroup * (WARP_SIZE / 2) + (laneIdx & (WARP_SIZE / 2 - 1));
  const int baseToken = readerGroup * ReadTokens + (isUpHalf ? HalfTokens : 0);

  // 1. Exchange half of gate/up intra-warp, apply static activation scale if needed, and clamp in registers.
  float gate[HalfTokens];
  float up[HalfTokens];
  if (readerGroup * ReadTokens < validRows) {
    hal::exchangeGateUpHalfIntraWarp<HalfTokens>(values, isUpHalf, gate, up);
    Activation::template preprocessGateUp<HalfTokens>(params, gate, up);
    clampGateUpArray<HalfTokens>(gate, up, params.config.gateUpClamp);
  }

  // 2. Evaluate SwiGLU in registers and stage into swizzled shared scratch.
  syncBeforeFc1ScratchWrite<EpilogueThreads>(tokenOffset, interleaved);
  if (baseToken < validRows) {
    writeSwigluPairsToScratch<CtaFc1M, HalfTokens, FastMath>(sharedStorage.epilogue.scratch, baseToken, outFeature,
                                                             gate, up, params.config.swigluBf16Round);
  }
  hal::namedBarrierSync(EpilogueThreads, hal::EpilogueBarrierId);

  // 3. Reload contiguous token features and quantize/store hidden activations for ActivationDtype.
  const int tokenInChunk = threadIdx.x / ThreadsPerToken;
  if ((threadIdx.x / WARP_SIZE) * (WARP_SIZE / ThreadsPerToken) < validRows) {
    const int featureOffset = (threadIdx.x % ThreadsPerToken) * Features;
    const auto activated =
        loadFc1ScratchVector<CtaFc1M, Features>(sharedStorage.epilogue.scratch, tokenInChunk, featureOffset);
    Activation::template quantizeAndStoreHidden<LocalMode, ThreadsPerScale>(
        params, task, activated, tokenOffset, tokenInChunk, featureOffset, validRows, intermediate);
  }

  // 4. Order generic hidden stores before publishing FC1 tile completion.
  if (lastChunk) finalizeFc1TaskStores<EpilogueThreads>();
}

// In a 16x256b fragment, lane l owns features l/4 and l/4+8 at tokens 2*(l%4) and 2*(l%4)+1
// within each 8-token group. Lay out [token][feature bit 3][warp][feature bits 2:0] with a 4-float
// skew per token. Each scalar store hits 32 distinct banks; each 8-lane float4 reload does too.
template <int Groups, bool FastMath, bool Bf16Round>
MSCCLPP_DEVICE_INLINE void writeMatchedFc1Pairs(float* scratch, const float (&gate)[4 * Groups],
                                                const float (&up)[4 * Groups]) {
  static_assert(Fc1ScratchStride == 68);
  const int lane = threadIdx.x % WARP_SIZE;
  float* dst = scratch + 2 * (lane % 4) * Fc1ScratchStride + (threadIdx.x / WARP_SIZE) * 8 + lane / 4;
#pragma unroll
  for (int i = 0; i < 2 * Groups; ++i) {
    const float2 g = make_float2(gate[2 * i], gate[2 * i + 1]);
    const float2 u = make_float2(up[2 * i], up[2 * i + 1]);
    float2 pair;
    if constexpr (!Bf16Round) {
      pair = hal::swigluPair(g, u);
    } else if constexpr (FastMath) {
      pair = hal::swigluPairBf16Round(g, u);
    } else {
      pair = hal::swigluPairBf16Exact(g, u);
    }
    const int offset = (i / 2) * 8 * Fc1ScratchStride + (i % 2) * 32;
    dst[offset] = pair.x;
    dst[offset + Fc1ScratchStride] = pair.y;
  }
}

template <int Blocks, bool FastMath, class KernelParams, class Pipeline>
MSCCLPP_DEVICE_INLINE void stageMatchedFc1(const KernelParams& params, Pipeline& pipeline,
                                           typename Pipeline::PipelineState& state, uint32_t address, float* scratch,
                                           int tokenOffset, int slotOffset, bool lastChunk) {
  // Each x2 covers a 16-token block. Read the same columns on the warp's gate and up datapaths.
  static_assert(Blocks == 1 || Blocks == 2);
  constexpr int Groups = 2 * Blocks;
  uint32_t rawGate[Blocks][8], rawUp[Blocks][8];
#pragma unroll
  for (int i = 0; i < Blocks; ++i) {
    hal::loadFc2Accumulators<2>(address + i * 16, rawGate[i]);
    hal::loadFc2Accumulators<2>(address + i * 16 + (16u << 16), rawUp[i]);
  }
  hal::fenceTmemLoad();
  if (lastChunk) pipeline.consumerRelease(state);
  traceKernel(KernelTracePhase::ActivationQuantize, true, tokenOffset);
  float gate[4 * Groups], up[4 * Groups];
#pragma unroll
  for (int i = 0; i < 4 * Groups; ++i) {
    gate[i] = __uint_as_float(rawGate[i / 8][i % 8]);
    up[i] = __uint_as_float(rawUp[i / 8][i % 8]);
  }
  clampGateUpArray(gate, up, params.config.gateUpClamp);
  // Both slots are consumed together. Retire readers before reusing the first slot;
  // epilogue already drained FC2 offload on entry to an interleaved FC1 task.
  if (slotOffset == 0) syncBeforeFc1ScratchWrite<128>(tokenOffset, false);
  if (params.config.swigluBf16Round) {
    writeMatchedFc1Pairs<Groups, FastMath, true>(scratch, gate, up);
  } else {
    writeMatchedFc1Pairs<Groups, FastMath, false>(scratch, gate, up);
  }
}

template <int LocalMode, class KernelParams>
MSCCLPP_DEVICE_INLINE void quantizeMatchedFc1(const KernelParams& params, const Task& task, const float* scratch,
                                              int tokenOffset, int validRows, int intermediate, bool lastChunk) {
  constexpr int Features = MxfpScaleBlockSize;
  static_assert(Features == 32 && KernelParams::Tiles::CtaFc1M == 64);
  constexpr int ThreadsPerToken = 64 / Features;
  hal::namedBarrierSync(128, hal::EpilogueBarrierId);
  if ((threadIdx.x / WARP_SIZE) * (WARP_SIZE / ThreadsPerToken) < validRows) {
    // With two chunks each lane recovers one complete MXFP8 scale group, eliminating the reduction shuffle.
    const int token = threadIdx.x / ThreadsPerToken;
    const int feature = (threadIdx.x % ThreadsPerToken) * Features;
    const float* src = scratch + token * Fc1ScratchStride + feature / 2;
    mscclpp::VectorType<float, Features> activated;
#pragma unroll
    for (int i = 0; i < Features / 4; ++i) {
      const int offset = (i / 4) * 8 + (i / 2 % 2) * 32 + (i % 2) * 4;
      reinterpret_cast<mscclpp::f32x4*>(&activated)[i] = *reinterpret_cast<const mscclpp::f32x4*>(src + offset);
    }
    Fc1Activation<ActivationDtype::Mxfp8>::template quantizeAndStoreHidden<LocalMode, 1>(
        params, task, activated, tokenOffset, token, feature, validRows, intermediate);
  }
  if (lastChunk) finalizeFc1TaskStores<128>();
}

template <int ReadTokens, int LocalMode, class KernelParams>
MSCCLPP_DEVICE_INLINE void loadFc2RouteWeights(const KernelParams& params, const Task& task, int tokenOffset,
                                               int validRows, int firstToken, int laneIdx,
                                               float2 (&weights)[ReadTokens / 8]) {
  constexpr int KernelTileN = KernelParams::Tiles::N;
  const int laneToken = laneIdx % 4 * 2;
  const int baseRow = task.tileIdx * KernelTileN + tokenOffset + firstToken + laneToken;
  if constexpr (LocalMode == 1) {
    const int* ids = at<int>(params.local, params.symmetric.topkIds) + baseRow;
#pragma unroll
    for (int g = 0; g < ReadTokens / 8; ++g) {
      const int tok = firstToken + g * 8 + laneToken;
      weights[g] = make_float2(tok < validRows && ids[g * 8] == 0 ? 1.0f : 0.0f,
                               tok + 1 < validRows && ids[g * 8 + 1] == 0 ? 1.0f : 0.0f);
    }
    return;
  }
  if constexpr (KernelParams::Activation == ActivationDtype::Bf16) {
#pragma unroll
    for (int g = 0; g < ReadTokens / 8; ++g) weights[g] = make_float2(1.0f, 1.0f);
    return;
  }
  const float scale = (KernelParams::Activation == ActivationDtype::Fp8Static && params.config.computeOnly)
                          ? params.config.activationScale
                          : 1.0f;
  if (params.config.combineRouteWeights) {
#pragma unroll
    for (int g = 0; g < ReadTokens / 8; ++g) weights[g] = make_float2(scale, scale);
    return;
  }
  const Route* base = params.workspace.routes + baseRow;
#pragma unroll
  for (int g = 0; g < ReadTokens / 8; ++g) {
    // The dispatch count covers live rows only. Padding may still hold scores from an earlier replay.
    const int tok = firstToken + g * 8 + laneToken;
    weights[g] = make_float2(tok < validRows ? base[g * 8].weight * scale : 0.0f,
                             tok + 1 < validRows ? base[g * 8 + 1].weight * scale : 0.0f);
  }
}

template <int ReadTokens, int LocalMode, class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void packFc2ChunkFp8Static(const KernelParams& params, const Task& task, Storage& sharedStorage,
                                                 const uint32_t (&accumulator)[2][ReadTokens / 2], int tokenOffset,
                                                 int validRows, int firstToken, int laneIdx) {
  constexpr int FeaturesPerWarp = KernelParams::Tiles::CtaM / 4;
  const int warpFeatureBase = (threadIdx.x / WARP_SIZE % 4) * FeaturesPerWarp;
  float2 weights[ReadTokens / 8];
  loadFc2RouteWeights<ReadTokens, LocalMode>(params, task, tokenOffset, validRows, firstToken, laneIdx, weights);
#pragma unroll
  for (int group = 0; group < ReadTokens / 8; ++group) {
    int token = group * 8 + laneIdx % 4 * 2;
    uint8_t* tokenRows = sharedStorage.epilogue.packedFp8 + (firstToken + token) * PackedFp8RowStride;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t* pair = accumulator[i / 2] + group * 4 + i % 2 * 2;
      float2 scaled = __fmul2_rn(make_float2(__uint_as_float(pair[0]), __uint_as_float(pair[1])), weights[group]);
      uint16_t fp8Pair = scal::cuda::sm100::cvt_f32x2_to_e4m3x2(scaled.x, scaled.y);
      hal::storeTransposedFp8Quad(tokenRows, PackedFp8RowStride, warpFeatureBase + i * 8, laneIdx, fp8Pair);
    }
  }
}

template <int ReadTokens, bool FtzEpilogue, class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void packFc2ChunkBf16(const KernelParams& params, Storage& sharedStorage,
                                            const uint32_t (&accumulator)[2][ReadTokens / 2],
                                            const float2 (&weights)[ReadTokens / 8], int firstToken, int laneIdx) {
  constexpr int FeaturesPerWarp = KernelParams::Tiles::CtaM / 4;
  // Matrix m of each x4 store holds the warp's features [8m, 8m + 8); lane 8m + j addresses token row j.
  const int firstRow = firstToken + laneIdx % 8;
  const int column = threadIdx.x / WARP_SIZE % 4 * FeaturesPerWarp + laneIdx / 8 * 8;
#pragma unroll
  for (int group = 0; group < ReadTokens / 8; ++group) {
    uint32_t words[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      // Matrices 0..3 are lanes t/4 and t/4 + 8 of the first, then the second 16-lane half.
      const uint32_t* pair = accumulator[i / 2] + group * 4 + i % 2 * 2;
      const float2 value = make_float2(__uint_as_float(pair[0]), __uint_as_float(pair[1]));
      float2 scaled;
      if constexpr (FtzEpilogue) {
        scaled = params.config.swigluBf16Round
                     ? scal::cuda::sm100::math_fma_f32x2<true>(value, weights[group], make_float2(0.0f, 0.0f))
                     : __fmul2_rn(value, weights[group]);
      } else {
        scaled = __fmul2_rn(value, weights[group]);
      }
      words[i] = scal::cuda::sm100::cvt_f32x2_to_bf16x2(scaled.x, scaled.y);
    }
    const int row = firstRow + group * 8;
    __bfloat16* dst;
    if constexpr (KernelParams::PackedRoutes || KernelParams::StripedRoutes)
      dst = sharedStorage.epilogue.packed[row].data;
    else
      dst = sharedStorage.epilogue.packed + row * PackedRowStride;
    hal::storeMatrixTileTranspose(words[0], words[1], words[2], words[3], dst + column);
  }
}

// Scales a warp's 32 FC2 features x ReadTokens tokens by route weights in pairs and writes token-major BF16/FP8 rows.
// Padded tokens are never stored, so they are not masked.
template <int ReadTokens, int LocalMode = 0, bool FtzEpilogue = false, class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void packFc2Chunk(const KernelParams& params, const Task& task, Storage& sharedStorage,
                                        const uint32_t (&accumulator)[2][ReadTokens / 2], int tokenOffset,
                                        int validRows, int readerGroup) {
  static_assert(KernelParams::Tiles::CtaM == 128 && ReadTokens % 8 == 0);
  int laneIdx = threadIdx.x % WARP_SIZE;
  int firstToken = readerGroup * ReadTokens;
  if constexpr (KernelParams::Activation == ActivationDtype::Fp8Static) {
    if (!params.config.computeOnly) {
      packFc2ChunkFp8Static<ReadTokens, LocalMode>(params, task, sharedStorage, accumulator, tokenOffset, validRows,
                                                   firstToken, laneIdx);
      return;
    }
  }
  float2 weights[ReadTokens / 8];
  loadFc2RouteWeights<ReadTokens, LocalMode>(params, task, tokenOffset, validRows, firstToken, laneIdx, weights);
  packFc2ChunkBf16<ReadTokens, FtzEpilogue>(params, sharedStorage, accumulator, weights, firstToken, laneIdx);
}

template <int EpilogueWarps, class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void storeLocalOutputChunk(const Task& task, Storage& sharedStorage, int tokenOffset,
                                                 int validRows, int hidden, int warpIdx, int laneIdx,
                                                 __bfloat16* finalOutput) {
  using Tiles = typename KernelParams::Tiles;
  constexpr int KernelTileN = Tiles::N;
  constexpr int CtaTileM = Tiles::CtaM;
  constexpr int WarpTokens = (KernelParams::Collective::EpilogueTokens + EpilogueWarps - 1) / EpilogueWarps;
  int feature = task.mTileIdx * CtaTileM * Tiles::ClusterSize + (blockIdx.x % Tiles::ClusterSize) * CtaTileM;
  if (feature >= hidden) return;
  if ((reinterpret_cast<uintptr_t>(finalOutput) & 15) != 0) {
    constexpr int EpilogueThreads = EpilogueWarps * WARP_SIZE;
    for (int tokenIdx = 0; tokenIdx < validRows; ++tokenIdx) {
      size_t offset = size_t(task.tileIdx * KernelTileN + tokenOffset + tokenIdx) * hidden + feature;
      mscclpp::detail::copy<__bfloat16>(finalOutput + offset,
                                        sharedStorage.epilogue.packed + tokenIdx * PackedRowStride, CtaTileM,
                                        threadIdx.x, EpilogueThreads);
    }
    return;
  }
  int tokenIdx = warpIdx + laneIdx * EpilogueWarps;
  if (laneIdx < WarpTokens && tokenIdx < validRows) {
    size_t offset = size_t(task.tileIdx * KernelTileN + tokenOffset + tokenIdx) * hidden + feature;
    bulkStore(finalOutput + offset, sharedStorage.epilogue.packed + tokenIdx * PackedRowStride,
              CtaTileM * sizeof(__bfloat16));
    bulkStoreCommit();
  }
}

template <int EpilogueWarps, int LocalMode = 0, class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void storeOutputChunk(const KernelParams& params, const Task& task, Storage& sharedStorage,
                                            int tokenOffset, int validRows, int hidden, int warpIdx, int laneIdx,
                                            __bfloat16* finalOutput, int runtimeTokens = 0) {
  if constexpr (LocalMode != 0) {
    storeLocalOutputChunk<EpilogueWarps, KernelParams>(task, sharedStorage, tokenOffset, validRows, hidden, warpIdx,
                                                       laneIdx, finalOutput);
    return;
  }
  using Tiles = typename KernelParams::Tiles;
  constexpr int KernelTileN = Tiles::N;
  constexpr int CtaTileM = Tiles::CtaM;
  constexpr int WarpTokens = (KernelParams::Collective::EpilogueTokens + EpilogueWarps - 1) / EpilogueWarps;
  static_assert(WarpTokens <= WARP_SIZE);
  int feature = task.mTileIdx * CtaTileM * Tiles::ClusterSize + (blockIdx.x % Tiles::ClusterSize) * CtaTileM;
  if (feature >= hidden) return;
  // Lane l of warp w stores token w + l * EpilogueWarps with its own bulk copy, so route and peer lookups run in
  // parallel; each issuing lane owns its bulk group and drains the shared-memory reads before the next chunk.
  int tokenIdx = warpIdx + laneIdx * EpilogueWarps;
  if (laneIdx < WarpTokens && tokenIdx < validRows) {
    Route route = params.workspace.routes[task.tileIdx * KernelTileN + tokenOffset + tokenIdx];
    if (params.config.computeOnly) {
      size_t offset =
          ((size_t(route.srcRank) * runtimeTokens + route.tokenIdx) * params.config.topK + route.slotIdx) * hidden +
          feature;
      bulkStore(finalOutput + offset, sharedStorage.epilogue.packed + tokenIdx * PackedRowStride,
                CtaTileM * sizeof(__bfloat16));
      bulkStoreCommit();
      return;
    }
    if constexpr (KernelParams::Activation == ActivationDtype::Fp8Static) {
      auto* output = peerAt<uint8_t>(params, route.srcRank, params.symmetric.partialOutput);
      size_t offset = (size_t(route.tokenIdx) * params.config.topK + route.slotIdx) * params.config.hidden + feature;
      bulkStore(output + offset, sharedStorage.epilogue.packedFp8 + tokenIdx * PackedFp8RowStride,
                CtaTileM * sizeof(uint8_t));
      bulkStoreCommit();
      return;
    }
    if constexpr (KernelParams::WeightMxfp4 && KernelParams::Activation == ActivationDtype::Mxfp8 &&
                  KernelParams::Collective::BulkReduceCombine) {
      if (useBulkReduceCombine(params.config)) {
        const size_t ringSlot = size_t(params.workspace.control->epoch & (BulkReduceRingDepth - 1u));
        auto* output = peerAt<__bfloat16>(params, route.srcRank, params.symmetric.partialOutput);
        const size_t offset =
            (ringSlot * size_t(params.config.maxTokens) + size_t(route.tokenIdx)) * size_t(params.config.hidden) +
            feature;
        bulkReduceStore<__nv_bfloat16>(output + offset, sharedStorage.epilogue.packed + tokenIdx * PackedRowStride,
                                       CtaTileM * sizeof(__bfloat16));
        bulkStoreCommit();
        return;
      }
    }
    __bfloat16* output;
    size_t offset;
    if (!params.config.combineRouteWeights && KernelParams::Activation != ActivationDtype::Fp8Static &&
        params.config.worldSize == 1 && params.config.topK == 1) {
      // Delivered also finalizes a unique local contribution by TMA store; BF16 TMA reduction is only needed
      // when another contribution targets the same token.
      output = finalOutput;
      offset = size_t(route.tokenIdx) * hidden + feature;
    } else {
      output = peerAt<__bfloat16>(params, route.srcRank, params.symmetric.partialOutput);
      offset = (size_t(route.tokenIdx) * params.config.topK + route.slotIdx) * params.config.hidden + feature;
    }
    bulkStore(output + offset, sharedStorage.epilogue.packed + tokenIdx * PackedRowStride,
              CtaTileM * sizeof(__bfloat16));
    bulkStoreCommit();
  }
}

#endif  // MSCCLPP_BULK_AVAILABLE

template <class Schedule, int LocalMode, class KernelParams>
constexpr bool UseOutputOffload =
    (LocalMode == 0) && KernelParams::WeightMxfp4 &&
    (KernelParams::Tiles::K >= 256 || KernelParams::Collective::OffloadOutputStore) &&
    (KernelParams::Collective::DispatchWarps >= 4) && (KernelParams::Collective::EpilogueTokens == 32) &&
    ((Schedule::EpilogueEnd - Schedule::EpilogueBegin) == 4) && ((Schedule::NumWarps - Schedule::DispatchEnd) >= 4);

constexpr uint32_t OutputOffloadSlotEmptyBarrier = hal::FirstUserBarrierId + 0u;
constexpr uint32_t OutputOffloadSlotFullBarrier = hal::FirstUserBarrierId + 1u;
constexpr int OutputOffloadThreads = 256;

// The two warpgroups walk identical FIFOs, including across task boundaries. Each slot owns a
// descriptor and a full/empty pair. Leave FirstUserBarrierId + 2 to dispatch.
struct PackedOutputQueue {
  static constexpr int Slots = PackedEpilogueStorage::Slots;
  static_assert(Slots == 2 && hal::FirstUserBarrierId + 5 < 16);
  int slot = 0;
  int held = 0;

  MSCCLPP_DEVICE_INLINE int row() const { return slot * PackedEpilogueStorage::Tokens; }
  MSCCLPP_DEVICE_INLINE uint32_t empty(int ahead = 0) const { return hal::FirstUserBarrierId + 4 * (slot ^ ahead); }
  MSCCLPP_DEVICE_INLINE uint32_t full() const { return empty() + 1; }

  // Before FC1 uses the union, take ownership of both slots. Keep the credits until FC2
  // resumes rather than waking the offload warps to process empty descriptors.
  MSCCLPP_DEVICE_INLINE void drain() {
#pragma unroll
    for (int i = 0; i < Slots; ++i)
      if (held <= i) hal::namedBarrierSync(OutputOffloadThreads, empty(i));
    held = Slots;
  }

  MSCCLPP_DEVICE_INLINE void acquire() {
    if (held)
      --held;
    else
      hal::namedBarrierSync(OutputOffloadThreads, empty());
  }

  MSCCLPP_DEVICE_INLINE void publish() {
    hal::namedBarrierArrive(OutputOffloadThreads, full());
    slot ^= Slots - 1;
  }

  MSCCLPP_DEVICE_INLINE void publish(OutputOffloadTask* tasks, OutputOffloadTask task) {
    if (threadIdx.x == 0) tasks[slot] = task;
    publish();
  }

  MSCCLPP_DEVICE_INLINE OutputOffloadTask wait(const OutputOffloadTask* tasks) const {
    hal::namedBarrierSync(OutputOffloadThreads, full());
    return tasks[slot];
  }

  MSCCLPP_DEVICE_INLINE void release() {
    hal::namedBarrierArrive(OutputOffloadThreads, empty());
    slot ^= Slots - 1;
  }
};

#if MSCCLPP_BULK_AVAILABLE

// The relaxed accumulator wait orders TMEM, not dispatch's global score and helper-word stores.
// Each FC2 reader warp acquires the final-chunk releases for every live row of this physical tile.
MSCCLPP_DEVICE_INLINE void acquireFc2Routes(const Workspace& workspace, const Task& task) {
  if (threadIdx.x % WARP_SIZE == 0)
    hal::waitAtLeast(workspace.inputReadyFlags + size_t(task.tileIdx) * ReadyFlagStride, task.tokenTile.numTokens);
  __syncwarp();
}

// The short path shares the epilogue's task order, not its route loads. Each
// store warp owns eight rows per chunk. Prefetch up to two destinations per lane.
template <class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void storeStripedOutput(const KernelParams& params, Storage& storage, int warp, int lane) {
  using Tiles = typename KernelParams::Tiles;
  static_assert(Tiles::N == 192 && Tiles::CtaM == 128 && KernelParams::Collective::EpilogueTokens == 32);
  const int tiles = params.workspace.control->numTokenTiles;
  const int tasks =
      tiles * (numFc1Tiles<KernelParams>(params.config.intermediate) + numFc2Tiles<KernelParams>(params.config.hidden));
  TaskScheduler scheduler(params, storage, blockIdx.x / Tiles::ClusterSize, tasks, tiles, params.executionExperts());
  const uint64_t peer = params.peers[lane] + params.symmetric.partialOutput;
  const int inChunk = warp * 8 + lane % 8, chunk = lane / 8 * 32;
  PackedOutputQueue queue;
#pragma unroll
  for (int i = 0; i < queue.Slots; ++i) queue.release();
  int id;
  Task task;
  while (scheduler.nextTask(id, task)) {
    if (task.isFc1) continue;
    // In particular, do not let a vectorized Route load race dispatch's score store.
    acquireFc2Routes(params.workspace, task);
    const int rows = task.tokenTile.numTokens;
    const int feature = task.mTileIdx * Tiles::M + (blockIdx.x % Tiles::ClusterSize) * Tiles::CtaM;
    auto destination = [&](int row) -> __bfloat16* {
      Route r{};
      if (row < rows) r = params.workspace.routes[task.tileIdx * Tiles::N + row];
      const uint64_t base = __shfl_sync(0xffffffff, peer, r.srcRank);
      return row < rows ? reinterpret_cast<__bfloat16*>(base) +
                              (r.tokenIdx * params.config.topK + r.slotIdx) * params.config.hidden + feature
                        : nullptr;
    };
    auto* first = destination(chunk + inChunk);
    auto* second = rows > 128 ? destination(128 + chunk + inChunk) : nullptr;
    for (int offset = 0; offset < rows; offset += 32) {
      auto* dst = offset < 128 ? first : second;
      hal::namedBarrierSync(OutputOffloadThreads, queue.full());
      if (dst && (offset % 128) == chunk) {
        traceKernel(KernelTracePhase::Fc2Store, true, offset);
        bulkStore(dst, storage.epilogue.packed[queue.row() + inChunk].data, Tiles::CtaM * sizeof(__bfloat16));
        bulkStoreCommit();
        traceKernel(KernelTracePhase::Fc2Store, false, offset);
      }
      bulkStoreWaitSource();
      bulkFence();
      queue.release();
    }
  }
  bulkStoreWait();
}

#endif  // MSCCLPP_BULK_AVAILABLE

template <class Schedule, class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void runOutputStoreOffloadRole(const KernelParams& params, Storage& sharedStorage, int warpIdx,
                                                     int laneIdx, int hidden, __bfloat16* finalOutput = nullptr,
                                                     int runtimeTokens = 0) {
#if MSCCLPP_BULK_AVAILABLE
  if constexpr (KernelParams::StripedRoutes) {
    static_assert(UseOutputOffload<Schedule, 0, KernelParams> && Schedule::NumWarps - Schedule::DispatchEnd == 4);
    storeStripedOutput(params, sharedStorage, warpIdx - Schedule::DispatchEnd, laneIdx);
  } else if constexpr (KernelParams::PackedRoutes) {
    static_assert(UseOutputOffload<Schedule, 0, KernelParams> && !KernelParams::Collective::BulkReduceCombine);
    using Tiles = typename KernelParams::Tiles;
    constexpr int CtaTileM = Tiles::CtaM;
    static_assert(PackedPartialLayout::Stripe % CtaTileM == 0 && Schedule::NumWarps - Schedule::DispatchEnd == 4);
    const int token = (warpIdx - Schedule::DispatchEnd) * 8 + laneIdx % 8;
    // Each lane keeps one peer base. Each store warp handles eight consecutive rows.
    const uint64_t peer = params.peers[laneIdx] + params.symmetric.partialOutput;
    PackedOutputQueue queue;
#pragma unroll
    for (int i = 0; i < queue.Slots; ++i) queue.release();
    while (true) {
      const OutputOffloadTask task = queue.wait(sharedStorage.outputOffloadTask);
      if (task.op() == OutputOffloadOp::Stop) break;
      const int feature = task.mTileIdx() * Tiles::M + (blockIdx.x % Tiles::ClusterSize) * CtaTileM;
      const bool live = feature < hidden && laneIdx < 8 && token < task.numTokens();
      const auto& row = sharedStorage.epilogue.packed[queue.row() + token];
      const PackedRouteWord word = live ? row.destination : PackedRouteWord{};
      const uint64_t base = __shfl_sync(0xffffffff, peer, word.rank());
      if (live) {
        traceKernel(KernelTracePhase::Fc2Store, true, task.baseRowIdx());
        bulkStore(reinterpret_cast<__bfloat16*>(base) + word.offset(feature), row.data, CtaTileM * sizeof(__bfloat16));
        bulkStoreCommit();
        traceKernel(KernelTracePhase::Fc2Store, false, task.baseRowIdx());
      }
      bulkStoreWaitSource();
      queue.release();
    }
    // The stop descriptor is FIFO ordered. Complete all peer writes before the CTA join.
    bulkStoreWait();
  } else if constexpr (UseOutputOffload<Schedule, 0, KernelParams>) {
    constexpr int OffloadBegin = Schedule::NumWarps - 4;
    if (warpIdx < OffloadBegin || warpIdx >= Schedule::NumWarps) return;
    using Tiles = typename KernelParams::Tiles;
    constexpr int CtaTileM = Tiles::CtaM;
    constexpr bool EnableBulkReduce = KernelParams::WeightMxfp4 && KernelParams::Activation == ActivationDtype::Mxfp8 &&
                                      KernelParams::Collective::BulkReduceCombine;
    const bool useBulkReduce = EnableBulkReduce && useBulkReduceCombine(params.config);
    size_t reduceSlotBase = 0;
    if constexpr (EnableBulkReduce) {
      if (useBulkReduce) {
        const uint64_t epoch = params.workspace.control->epoch;
        reduceSlotBase =
            size_t(epoch & (BulkReduceRingDepth - 1u)) * size_t(params.config.maxTokens) * size_t(params.config.hidden);
        const size_t prevSlot = size_t((epoch ^ 1u) & (BulkReduceRingDepth - 1u));
        const int dirtyTokens = params.workspace.control->slotDirtyTokens[prevSlot];
        if (dirtyTokens > 0) {
          constexpr int Elements = mscclpp::bf16x8::Size;
          constexpr int OffloadThreadsPerCta = 4 * WARP_SIZE;
          const size_t vectorsPerToken = size_t(hidden / Elements);
          const size_t totalVectors = size_t(dirtyTokens) * vectorsPerToken;
          const size_t prevSlotBaseElem = prevSlot * size_t(params.config.maxTokens) * size_t(params.config.hidden);
          auto* prevPartial =
              reinterpret_cast<uint4*>(at<__bfloat16>(params.local, params.symmetric.partialOutput) + prevSlotBaseElem);
          const uint4 zeroVec = make_uint4(0u, 0u, 0u, 0u);
          const size_t localTid = size_t((warpIdx - OffloadBegin) * WARP_SIZE + laneIdx);
          const size_t tid = size_t(blockIdx.x) * OffloadThreadsPerCta + localTid;
          const size_t stride = size_t(gridDim.x) * OffloadThreadsPerCta;
          size_t idx = tid;
          for (; idx + stride < totalVectors; idx += 2 * stride) {
            prevPartial[idx] = zeroVec;
            prevPartial[idx + stride] = zeroVec;
          }
          if (idx < totalVectors) {
            prevPartial[idx] = zeroVec;
          }
        }
      }
    }
    hal::namedBarrierArrive(OutputOffloadThreads, OutputOffloadSlotEmptyBarrier);
    while (true) {
      hal::namedBarrierSync(OutputOffloadThreads, OutputOffloadSlotFullBarrier);
      const OutputOffloadTask offloadTask = sharedStorage.outputOffloadTask;
      if (offloadTask.op() == OutputOffloadOp::Stop) break;
      if (offloadTask.op() == OutputOffloadOp::Store) {
        const int validRows = offloadTask.numTokens();
        const int feature =
            offloadTask.mTileIdx() * (CtaTileM * Tiles::ClusterSize) + (blockIdx.x % Tiles::ClusterSize) * CtaTileM;
        const int baseRow = offloadTask.baseRowIdx();
        const int tokenIdx = (warpIdx - OffloadBegin) + laneIdx * 4;
        if (feature < hidden && laneIdx < 8 && tokenIdx < validRows) {
          Route route = params.workspace.routes[baseRow + tokenIdx];
          traceKernel(KernelTracePhase::Fc2Store, true, baseRow);
          if (params.config.computeOnly) {
            size_t offset =
                ((size_t(route.srcRank) * runtimeTokens + route.tokenIdx) * params.config.topK + route.slotIdx) *
                    hidden +
                feature;
            bulkStore(finalOutput + offset, sharedStorage.epilogue.packed + tokenIdx * PackedRowStride,
                      CtaTileM * sizeof(__bfloat16));
            bulkStoreCommit();
          } else if constexpr (KernelParams::Activation == ActivationDtype::Fp8Static) {
            auto* out = peerAt<uint8_t>(params, route.srcRank, params.symmetric.partialOutput);
            size_t offset =
                (size_t(route.tokenIdx) * params.config.topK + route.slotIdx) * params.config.hidden + feature;
            bulkStore(out + offset, sharedStorage.epilogue.packedFp8 + tokenIdx * PackedFp8RowStride,
                      CtaTileM * sizeof(uint8_t));
            bulkStoreCommit();
          } else if (useBulkReduce) {
            auto* out = peerAt<__bfloat16>(params, route.srcRank, params.symmetric.partialOutput);
            const size_t offset = reduceSlotBase + size_t(route.tokenIdx) * size_t(params.config.hidden) + feature;
            bulkReduceStore<__nv_bfloat16>(out + offset, sharedStorage.epilogue.packed + tokenIdx * PackedRowStride,
                                           CtaTileM * sizeof(__bfloat16));
            bulkStoreCommit();
          } else {
            __bfloat16* out;
            size_t offset;
            if (!params.config.combineRouteWeights && params.config.worldSize == 1 && params.config.topK == 1) {
              out = finalOutput;
              offset = size_t(route.tokenIdx) * hidden + feature;
            } else {
              out = peerAt<__bfloat16>(params, route.srcRank, params.symmetric.partialOutput);
              offset = (size_t(route.tokenIdx) * params.config.topK + route.slotIdx) * params.config.hidden + feature;
            }
            bulkStore(out + offset, sharedStorage.epilogue.packed + tokenIdx * PackedRowStride,
                      CtaTileM * sizeof(__bfloat16));
            bulkStoreCommit();
          }
          traceKernel(KernelTracePhase::Fc2Store, false, baseRow);
        }
        bulkStoreWaitSource();
      }
      hal::namedBarrierArrive(OutputOffloadThreads, OutputOffloadSlotEmptyBarrier);
    }
    bulkStoreWait();
  }
#endif
}

#if MSCCLPP_BULK_AVAILABLE

// Read only the 16-column-aligned live part of the accumulator. Each warp prefetches
// scores one chunk ahead, then broadcasts weight pairs matching the TMEM fragments.
template <bool FtzEpilogue, class KernelParams, class Storage, class Pipeline>
MSCCLPP_DEVICE_INLINE void offloadFc2(const KernelParams& params, const Task& task, Storage& sharedStorage,
                                      Pipeline& pipeline, typename Pipeline::PipelineState& state, uint32_t matrix,
                                      PackedOutputQueue& queue) {
  constexpr int Chunk = KernelParams::Collective::EpilogueTokens;
  static_assert(Chunk == 32 && KernelParams::Tiles::CtaM == 128 && KernelParams::Activation == ActivationDtype::Mxfp8);
  const int lane = threadIdx.x % WARP_SIZE;
  const int baseRow = task.tileIdx * KernelParams::Tiles::N;
  const int rows = task.tokenTile.numTokens;
  acquireFc2Routes(params.workspace, task);
  auto readRoute = [&](int row) {
    PackedRoute route{};
    if (row < rows) {
      route.weight = params.workspace.routeScores[baseRow + row];
      if (threadIdx.x < Chunk) route.source = params.workspace.routeWords[baseRow + row];
    }
    return route;
  };
  auto route = readRoute(lane);
  const uint32_t address = matrix + uint32_t((threadIdx.x / WARP_SIZE * 32) << 16);
  for (int offset = 0; offset < rows; offset += Chunk) {
    const int remaining = rows - offset;
    const auto nextRoute = readRoute(offset + Chunk + lane);
    const float weight = route.weight;
    auto pack = [&]<int Tokens>() {
      uint32_t accumulator[2][Tokens / 2];
#pragma unroll
      for (int half = 0; half < 2; ++half)
        hal::loadFc2Accumulators<Tokens / 8>(address + offset + uint32_t(half * 16 << 16), accumulator[half]);
      hal::fenceTmemLoad();
      if (remaining <= Chunk) pipeline.consumerRelease(state);
      float2 weights[Tokens / 8];
#pragma unroll
      for (int group = 0; group < Tokens / 8; ++group) {
        const int first = group * 8 + 2 * (lane % 4);
        weights[group] =
            make_float2(__shfl_sync(0xffffffff, weight, first), __shfl_sync(0xffffffff, weight, first + 1));
      }
      queue.acquire();
      // Only warp 0 forwards destinations. Store warp w handles rows 8w..8w+7.
      if (threadIdx.x < Chunk && lane < remaining) {
        sharedStorage.epilogue.packed[queue.row() + lane].destination = route.source;
      }
      packFc2ChunkBf16<Tokens, FtzEpilogue>(params, sharedStorage, accumulator, weights, queue.row(), lane);
    };
    if (remaining > 16)
      pack.template operator()<32>();
    else
      pack.template operator()<16>();
    bulkFence();
    queue.publish(sharedStorage.outputOffloadTask,
                  OutputOffloadTask::makeStore(baseRow + offset, min(remaining, Chunk), task.mTileIdx));
    route = nextRoute;
  }
}

// Short FC1 reads the same paired 16-datapath fragments as FC2. Interleave
// features f and f+8 for 64-bit stores; skew warp pairs for 128-bit reloads.
template <int Tokens, class KernelParams>
MSCCLPP_DEVICE_INLINE void activateStripe(const KernelParams& params, const Task& task, float* scratch,
                                          const uint32_t (&raw)[2][Tokens / 2], int offset, int valid, bool last) {
  static_assert(Tokens == 16 || Tokens == 32);
  const int warp = threadIdx.x / WARP_SIZE;
  const int lane = threadIdx.x % WARP_SIZE;
  auto index = [](int token, int w, int f) { return token * Fc1ScratchStride + ((w * 16 + 2 * f) ^ ((w >> 1) * 8)); };
  float2 pairs[Tokens / 4];
#pragma unroll
  for (int i = 0; i < Tokens / 4; ++i) {
    auto pair = [&](int half) {
      return make_float2(__uint_as_float(raw[half][2 * i]), __uint_as_float(raw[half][2 * i + 1]));
    };
    pairs[i] = hal::swigluPair(pair(0), pair(1));
  }
  syncBeforeFc1ScratchWrite<128>(offset, false);
#pragma unroll
  for (int g = 0; g < Tokens / 8; ++g) {
    const int row = g * 8 + (lane % 4) * 2;
    float* dst = scratch + index(row, warp, lane / 4);
    *reinterpret_cast<float2*>(dst) = make_float2(pairs[2 * g].x, pairs[2 * g + 1].x);
    *reinterpret_cast<float2*>(dst + Fc1ScratchStride) = make_float2(pairs[2 * g].y, pairs[2 * g + 1].y);
  }
  hal::namedBarrierSync(128, hal::EpilogueBarrierId);
  if (warp * 8 < valid) {
    const int row = threadIdx.x / 4, feature = lane % 4;
    mscclpp::VectorType<float, 16> activated;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const auto v = *reinterpret_cast<const mscclpp::f32x4*>(scratch + index(row, feature, i * 2));
      activated[2 * i] = v[0];
      activated[2 * i + 1] = v[2];
      activated[2 * i + 8] = v[1];
      activated[2 * i + 9] = v[3];
    }
    Fc1Activation<ActivationDtype::Mxfp8>::template quantizeAndStoreHidden<0, 2>(
        params, task, activated, offset, row, feature * 16, valid, params.config.intermediate);
  }
  if (last) finalizeFc1TaskStores<128>();
}

template <class KernelParams, class Storage, class Pipeline>
MSCCLPP_DEVICE_INLINE void consumeStripe(const KernelParams& params, const Task& task, Storage& storage,
                                         Pipeline& pipeline, typename Pipeline::PipelineState& state, uint32_t matrix,
                                         PackedOutputQueue& queue) {
  const int rows = task.tokenTile.numTokens, lane = threadIdx.x % WARP_SIZE;
  if (!task.isFc1) acquireFc2Routes(params.workspace, task);
  const uint32_t base = matrix + uint32_t((threadIdx.x / WARP_SIZE * 32) << 16);
  for (int offset = 0; offset < rows; offset += 32) {
    const int valid = min(32, rows - offset);
    const bool last = offset + 32 >= rows;
    auto consume = [&]<int Tokens>() {
      uint32_t raw[2][Tokens / 2];
      hal::loadFc2Accumulators<Tokens / 8>(base + offset, raw[0]);
      hal::loadFc2Accumulators<Tokens / 8>(base + offset + (16u << 16), raw[1]);
      hal::fenceTmemLoad();
      if (last) pipeline.consumerRelease(state);
      if (task.isFc1) {
        traceKernel(KernelTracePhase::ActivationQuantize, true, offset);
        activateStripe<Tokens>(params, task, storage.epilogue.scratch, raw, offset, valid, last);
        traceKernel(KernelTracePhase::ActivationQuantize, false, offset);
      } else {
        float2 weights[Tokens / 8];
        loadFc2RouteWeights<Tokens, 0>(params, task, offset, valid, 0, lane, weights);
        queue.acquire();
        packFc2ChunkBf16<Tokens, false>(params, storage, raw, weights, queue.row(), lane);
        bulkFence();
        queue.publish();
      }
    };
    if (valid > 16)
      consume.template operator()<32>();
    else
      consume.template operator()<16>();
  }
}

template <bool FastMath, class KernelParams, class Storage, class Pipeline>
MSCCLPP_DEVICE_INLINE void packedEpilogue(const KernelParams& params, const Task& task, Storage& sharedStorage,
                                          Pipeline& pipeline, typename Pipeline::PipelineState& state,
                                          uint32_t accumulators, PackedOutputQueue& queue, bool prevWasFc2) {
  using Types = typename KernelParams::Collective;
  constexpr int ChunkTokens = Types::EpilogueTokens;
  constexpr int Fc1Rows = PackedEpilogueStorage::Slots * ChunkTokens;
  static_assert(!Types::DynamicScheduling && Types::EpilogueWarps == 4 && ChunkTokens == PackedEpilogueStorage::Tokens);
  const uint32_t matrix = hal::accumulatorStage<Types::EffectiveTileN>(accumulators, state.index());
  traceKernel(KernelTracePhase::EpilogueReady, true, int(task.isFc1));
  pipeline.consumerWait(state);
  traceKernel(KernelTracePhase::EpilogueReady, false, int(task.isFc1));
  if constexpr (KernelParams::StripedRoutes) {
    if (task.isFc1 && prevWasFc2) queue.drain();
    consumeStripe(params, task, sharedStorage, pipeline, state, matrix, queue);
    ++state;
    if (task.isFc1 && threadIdx.x == 0)
      hal::atomicAddGlobalRelease(params.workspace.hiddenReadyFlags + size_t(task.tileIdx) * ReadyFlagStride);
    return;
  }
  if (!task.isFc1) {
    offloadFc2<!FastMath>(params, task, sharedStorage, pipeline, state, matrix, queue);
    ++state;
    return;
  }

  if (prevWasFc2) queue.drain();
  const int warpIdx = threadIdx.x / WARP_SIZE;
  for (int tokenOffset = 0; tokenOffset < task.tokenTile.numTokens; tokenOffset += ChunkTokens) {
    const int validRows = min(int(ChunkTokens), task.tokenTile.numTokens - tokenOffset);
    const bool lastChunk = tokenOffset + ChunkTokens >= task.tokenTile.numTokens;
    const uint32_t address = matrix + tokenOffset + uint32_t((warpIdx * 32) << 16);
    float* scratch = sharedStorage.epilogue.scratch;
    const int slotOffset = tokenOffset % Fc1Rows;
    float* dst = scratch + slotOffset * Fc1ScratchStride;
    // UMMA rounds live rows to 16, including the last half chunk of a 240-column stage.
    if (validRows > 16) {
      stageMatchedFc1<2, FastMath>(params, pipeline, state, address, dst, tokenOffset, slotOffset, lastChunk);
    } else {
      stageMatchedFc1<1, FastMath>(params, pipeline, state, address, dst, tokenOffset, slotOffset, lastChunk);
    }
    if (slotOffset + ChunkTokens == Fc1Rows || lastChunk) {
      quantizeMatchedFc1<0>(params, task, scratch, tokenOffset - slotOffset, slotOffset + validRows,
                            params.config.intermediate, lastChunk);
    }
    traceKernel(KernelTracePhase::ActivationQuantize, false, tokenOffset);
  }
  ++state;
  if (threadIdx.x == 0) {
    hal::atomicAddGlobalRelease(params.workspace.hiddenReadyFlags + size_t(task.tileIdx) * ReadyFlagStride);
  }
}

#endif  // MSCCLPP_BULK_AVAILABLE

template <class Schedule, int LocalMode = 0, bool FastMath = true, class KernelParams, class Storage, class Pipeline>
MSCCLPP_DEVICE_INLINE void epilogue(const KernelParams& params, const Task& task, Storage& sharedStorage,
                                    Pipeline& pipeline, typename Pipeline::PipelineState& state, uint32_t accumulators,
                                    int hidden, int intermediate, __bfloat16* finalOutput = nullptr, int nTokens = 0,
                                    bool interleaved = false) {
#if MSCCLPP_BULK_AVAILABLE
  using Tiles = typename KernelParams::Tiles;
  constexpr int KernelTileN = Tiles::N;
  constexpr int CtaTileM = Tiles::CtaM;
  constexpr int ChunkTokens = KernelParams::Collective::EpilogueTokens;
  constexpr int EpilogueWarps = Schedule::EpilogueEnd - Schedule::EpilogueBegin;
  constexpr int EpilogueThreads = EpilogueWarps * WARP_SIZE;
  constexpr int ReaderGroups = EpilogueThreads / CtaTileM;
  constexpr bool OffloadOutput = UseOutputOffload<Schedule, LocalMode, KernelParams>;
  int warpIdx = threadIdx.x / WARP_SIZE;
  int laneIdx = threadIdx.x % WARP_SIZE;
  static_assert(CtaTileM == 128 &&
                (KernelTileN == 128 || KernelTileN == 160 || KernelTileN == 192 || KernelTileN == 256));
  const uint32_t matrix = hal::accumulatorStage<KernelParams::Collective::EffectiveTileN>(accumulators, state.index());
  traceKernel(KernelTracePhase::EpilogueReady, true, int(task.isFc1));
  pipeline.consumerWait(state);
  if constexpr (KernelParams::Collective::DynamicScheduling) {
    // MMA completion implies all upstream roles have read this task.
    const int slot = state.completed % TaskQueueStorage::Stages;
    hal::stageArriveCluster(&sharedStorage.dispatch.taskQueue.barriers.emptyBarrier[slot], 0, /*forward=*/false);
  }
  traceKernel(KernelTracePhase::EpilogueReady, false, int(task.isFc1));
  if constexpr (KernelParams::WeightMxfp4) {
    if (!task.isFc1 && !params.config.combineRouteWeights) acquireFc2Routes(params.workspace, task);
  }
  auto consumeChunk = [&]<int Tokens>(int tokenOffset) {
    constexpr int ReadTokens = Tokens / ReaderGroups;
    int validRows = min(int(Tokens), task.tokenTile.numTokens - tokenOffset);
    bool lastChunk = tokenOffset + Tokens >= task.tokenTile.numTokens;
    int readerGroup = threadIdx.x / CtaTileM;
    if (task.isFc1) {
      uint32_t values[ReadTokens];
      if (readerGroup * ReadTokens < validRows) {
        const uint32_t address = matrix + tokenOffset + readerGroup * ReadTokens + uint32_t((warpIdx % 4 * 32) << 16);
        hal::loadFc1Accumulators<ReadTokens>(address, values);
        hal::fenceTmemLoad();
      }
      if (lastChunk) pipeline.consumerRelease(state);
      traceKernel(KernelTracePhase::ActivationQuantize, true, tokenOffset);
      activateFc1Chunk<EpilogueThreads, Tokens, LocalMode, FastMath>(params, task, sharedStorage, values, tokenOffset,
                                                                     validRows, intermediate, lastChunk,
                                                                     OffloadOutput ? false : interleaved);
      traceKernel(KernelTracePhase::ActivationQuantize, false, tokenOffset);
      return;
    }
    // FC2 reads both 16-lane halves of the warp's TMEM lane quarter as stmatrix fragments.
    uint32_t accumulator[2][ReadTokens / 2];
    if (readerGroup * ReadTokens < validRows) {
      uint32_t address = matrix + tokenOffset + readerGroup * ReadTokens;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        hal::loadFc2Accumulators<ReadTokens / 8>(address + uint32_t((warpIdx % 4 * 32 + half * 16) << 16),
                                                 accumulator[half]);
      }
      hal::fenceTmemLoad();
    }
    if (lastChunk) pipeline.consumerRelease(state);
    if constexpr (OffloadOutput) {
      hal::namedBarrierSync(OutputOffloadThreads, OutputOffloadSlotEmptyBarrier);
      if (readerGroup * ReadTokens < validRows)
        packFc2Chunk<ReadTokens, LocalMode, !FastMath>(params, task, sharedStorage, accumulator, tokenOffset, validRows,
                                                       readerGroup);
      if (threadIdx.x == 0)
        sharedStorage.outputOffloadTask =
            OutputOffloadTask::makeStore(task.tileIdx * KernelTileN + tokenOffset, validRows, task.mTileIdx);
      bulkFence();
      hal::namedBarrierArrive(OutputOffloadThreads, OutputOffloadSlotFullBarrier);
    } else {
      bulkStoreWaitSource();
      hal::namedBarrierSync(EpilogueThreads, hal::EpilogueBarrierId);
      if (readerGroup * ReadTokens < validRows)
        packFc2Chunk<ReadTokens, LocalMode, !FastMath>(params, task, sharedStorage, accumulator, tokenOffset, validRows,
                                                       readerGroup);
      bulkFence();
      hal::namedBarrierSync(EpilogueThreads, hal::EpilogueBarrierId);
      traceKernel(KernelTracePhase::Fc2Store, true, tokenOffset);
      storeOutputChunk<EpilogueWarps, LocalMode>(params, task, sharedStorage, tokenOffset, validRows, hidden, warpIdx,
                                                 laneIdx, finalOutput, nTokens);
      traceKernel(KernelTracePhase::Fc2Store, false, tokenOffset);
    }
  };

  // TMEM stages are 208 or 240 columns on the wide W4 paths, not the 256-row workspace pitch.
  // Two reader groups already skip the inactive half; a single group must narrow both FC1 and FC2.
  constexpr int StageTokens = KernelParams::Collective::EffectiveTileN;
  for (int tokenOffset = 0; tokenOffset < task.tokenTile.numTokens; tokenOffset += ChunkTokens) {
    if constexpr (ReaderGroups == 1 && StageTokens % ChunkTokens != 0) {
      static_assert(StageTokens % ChunkTokens == 16);
      if (tokenOffset + ChunkTokens > StageTokens) {
        consumeChunk.template operator()<16>(tokenOffset);
        break;
      }
    }
    consumeChunk.template operator()<ChunkTokens>(tokenOffset);
  }
  ++state;
  if (task.isFc1 && threadIdx.x == 0) {
    hal::atomicAddGlobalRelease(params.workspace.hiddenReadyFlags + size_t(task.tileIdx) * ReadyFlagStride);
  }
#endif
}

template <class Schedule, int LocalMode = 0, bool FastMath = true, class KernelParams, class Storage, class Accumulate>
MSCCLPP_DEVICE_INLINE void runEpilogueRole(const KernelParams& params, Storage& sharedStorage, Accumulate& pipeline,
                                           uint32_t accumulators, int hidden, int intermediate, int clusterIdx,
                                           int nTasks, __bfloat16* finalOutput = nullptr, int nTokens = 0) {
  hal::regAlloc<KernelParams::EpilogueRegisters>();
  typename Accumulate::PipelineState state;
  const int numTokenTiles = numTaskTokenTiles(params, nTokens);
  const int numLocalExperts = params.executionExperts();
  TaskScheduler scheduler(params, sharedStorage, clusterIdx, nTasks, numTokenTiles, numLocalExperts);
  const bool interleaved = scheduler.isInterleaved;
  constexpr bool OffloadOutput = UseOutputOffload<Schedule, LocalMode, KernelParams>;
  PackedOutputQueue queue;
  bool prevWasFc2 = false;
  int taskId;
  Task task;
  while (scheduler.nextTask(taskId, task, nTokens)) {
    scheduler.prefetch(nTokens);
    if constexpr (KernelParams::PackedRoutes || KernelParams::StripedRoutes) {
      static_assert(OffloadOutput && LocalMode == 0);
#if MSCCLPP_BULK_AVAILABLE
      packedEpilogue<FastMath>(params, task, sharedStorage, pipeline, state, accumulators, queue, prevWasFc2);
#endif
    } else {
      if constexpr (OffloadOutput) {
        if (task.isFc1 && interleaved && prevWasFc2) {
          hal::namedBarrierSync(OutputOffloadThreads, OutputOffloadSlotEmptyBarrier);
          if (threadIdx.x == 0) sharedStorage.outputOffloadTask = OutputOffloadTask::makeNoop();
          hal::namedBarrierArrive(OutputOffloadThreads, OutputOffloadSlotFullBarrier);
        }
      }
      epilogue<Schedule, LocalMode, FastMath>(params, task, sharedStorage, pipeline, state, accumulators, hidden,
                                              intermediate, finalOutput, nTokens, interleaved);
    }
    prevWasFc2 = !task.isFc1;
  }
#if MSCCLPP_BULK_AVAILABLE
  if constexpr (KernelParams::StripedRoutes) {
    // The store warps terminate from the same immutable schedule, even on idle CTAs.
    queue.drain();
  } else if constexpr (KernelParams::PackedRoutes) {
    queue.acquire();
    queue.publish(sharedStorage.outputOffloadTask, OutputOffloadTask::makeStop());
    // Match the last empty arrival for the other slot, even on CTAs with no tasks.
    queue.acquire();
  } else if constexpr (OffloadOutput) {
    hal::namedBarrierSync(OutputOffloadThreads, OutputOffloadSlotEmptyBarrier);
    if (threadIdx.x == 0) sharedStorage.outputOffloadTask = OutputOffloadTask::makeStop();
    hal::namedBarrierArrive(OutputOffloadThreads, OutputOffloadSlotFullBarrier);
  } else {
    // Every lane may own FC2 bulk stores; they must complete before the CTA publishes its completion.
    bulkStoreWait();
  }
#endif
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_EPILOGUE_CUH_
