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
      *reinterpret_cast<decltype(quantized)*>(params.workspace.hiddenActivations + size_t(storageRow) * intermediate +
                                              column) = quantized;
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
  // With an inter-rack path, dispatch stores 1 for rows combined with their weights and the router weight for rows of
  // network sources, which are summed per rack before the source combines them.
  if (params.config.combineRouteWeights && !params.net.nNet) {
#pragma unroll
    for (int g = 0; g < ReadTokens / 8; ++g) weights[g] = make_float2(scale, scale);
    return;
  }
  const Route* base = params.workspace.routes + baseRow;
#pragma unroll
  for (int g = 0; g < ReadTokens / 8; ++g) {
    weights[g] = make_float2(base[g * 8].weight * scale, base[g * 8 + 1].weight * scale);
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

template <int ReadTokens, int LocalMode, bool FtzEpilogue = false, class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void packFc2ChunkBf16(const KernelParams& params, const Task& task, Storage& sharedStorage,
                                            const uint32_t (&accumulator)[2][ReadTokens / 2], int tokenOffset,
                                            int validRows, int firstToken, int laneIdx) {
  constexpr int FeaturesPerWarp = KernelParams::Tiles::CtaM / 4;
  // Matrix m of each x4 store holds the warp's features [8m, 8m + 8); lane 8m + j addresses token row j.
  auto* rows = sharedStorage.epilogue.packed + (firstToken + laneIdx % 8) * PackedRowStride +
               threadIdx.x / WARP_SIZE % 4 * FeaturesPerWarp + laneIdx / 8 * 8;
  float2 weights[ReadTokens / 8];
  loadFc2RouteWeights<ReadTokens, LocalMode>(params, task, tokenOffset, validRows, firstToken, laneIdx, weights);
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
    hal::storeMatrixTileTranspose(words[0], words[1], words[2], words[3], rows + group * 8 * PackedRowStride);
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
  packFc2ChunkBf16<ReadTokens, LocalMode, FtzEpilogue>(params, task, sharedStorage, accumulator, tokenOffset, validRows,
                                                       firstToken, laneIdx);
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
    if (params.net.isNet(route.srcRank)) {
      // Network sources' rows are summed per token in their forwarder's accum row (megamoe_net.hpp).
      bulkReduceStore<__nv_bfloat16>(
          netAccumRow(params.net, route.srcRank, route.tokenIdx, params.workspace.control->epoch) + feature,
          sharedStorage.epilogue.packed + tokenIdx * PackedRowStride, CtaTileM * sizeof(__bfloat16));
      bulkStoreCommit();
      return;
    }
    if constexpr (KernelParams::WeightMxfp4 && KernelParams::Activation == ActivationDtype::Mxfp8 &&
                  KernelParams::Collective::BulkReduceCombine) {
      if (useBulkReduceCombine(params)) {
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

constexpr uint32_t OutputOffloadSlotEmptyBarrier = hal::FirstUserBarrierId + 0u;
constexpr uint32_t OutputOffloadSlotFullBarrier = hal::FirstUserBarrierId + 1u;
constexpr int OutputOffloadThreads = 256;

template <class Schedule, class KernelParams, class Storage>
MSCCLPP_DEVICE_INLINE void runOutputStoreOffloadRole(const KernelParams& params, Storage& sharedStorage, int warpIdx,
                                                     int laneIdx, int hidden, __bfloat16* finalOutput = nullptr,
                                                     int runtimeTokens = 0) {
#if MSCCLPP_BULK_AVAILABLE
  if constexpr (UseOutputOffload<Schedule, 0, KernelParams>) {
    constexpr int OffloadBegin = Schedule::NumWarps - 4;
    if (warpIdx < OffloadBegin || warpIdx >= Schedule::NumWarps) return;
    using Tiles = typename KernelParams::Tiles;
    constexpr int CtaTileM = Tiles::CtaM;
    constexpr bool EnableBulkReduce = KernelParams::WeightMxfp4 && KernelParams::Activation == ActivationDtype::Mxfp8 &&
                                      KernelParams::Collective::BulkReduceCombine;
    const bool useBulkReduce = EnableBulkReduce && useBulkReduceCombine(params);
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
  constexpr int ReadTokens = ChunkTokens / ReaderGroups;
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
  for (int tokenOffset = 0; tokenOffset < task.tokenTile.numTokens; tokenOffset += ChunkTokens) {
    int validRows = min(int(ChunkTokens), task.tokenTile.numTokens - tokenOffset);
    bool lastChunk = tokenOffset + ChunkTokens >= task.tokenTile.numTokens;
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
      activateFc1Chunk<EpilogueThreads, ChunkTokens, LocalMode, FastMath>(
          params, task, sharedStorage, values, tokenOffset, validRows, intermediate, lastChunk,
          OffloadOutput ? false : interleaved);
      traceKernel(KernelTracePhase::ActivationQuantize, false, tokenOffset);
      continue;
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
  hal::regAlloc<KernelParams::Collective::EpilogueRegisters>();
  typename Accumulate::PipelineState state;
  const int numTokenTiles = numTaskTokenTiles(params, nTokens);
  const int numLocalExperts = params.executionExperts();
  TaskScheduler scheduler(params, sharedStorage, clusterIdx, nTasks, numTokenTiles, numLocalExperts);
  const bool interleaved = scheduler.isInterleaved;
  constexpr bool OffloadOutput = UseOutputOffload<Schedule, LocalMode, KernelParams>;
  // With a network path, the network segments' tiles go through FC2 before the rest of the GEMMs
  // (SequentialTaskSchedulePolicy). Once this CTA's epilogue passes them, it drains its reductions into the forwarders'
  // accum rows and reports them (netEpilogueDone), so the forwarders return the rack partial sums while the rest runs.
  // The runtime rejects output offload with a network path, so these warps own every FC2 reduction.
  const auto& net = params.net;
  constexpr int EpilogueWarps = Schedule::EpilogueEnd - Schedule::EpilogueBegin;
  const int epilogueWarp = int(threadIdx.x) / WARP_SIZE - Schedule::EpilogueBegin;
  int netEnd = 0;
  bool netReported = true;
  // Inter-rack execution is W4A8 only.
  if (KernelParams::WeightMxfp4 && !OffloadOutput && net.nNet) {
    // The network tiles' FC2 tasks end after the FC1 of tiles [0, netEnd) (SequentialTaskSchedulePolicy).
    const int netEndTile = params.workspace.control->netEndTileIdx;
    netEnd = netEndTile * numFc1Tiles<KernelParams>(intermediate) +
             (netEndTile - params.workspace.control->netFirstTileIdx) * numFc2Tiles<KernelParams>(hidden);
    netReported = false;
  }
  auto report = [&] {
#if MSCCLPP_BULK_AVAILABLE
    bulkStoreWait();
#endif
    hal::namedBarrierSync(EpilogueWarps * WARP_SIZE, hal::EpilogueBarrierId);
    if (epilogueWarp == 0) netEpilogueDone(net);
    if (threadIdx.x % WARP_SIZE == 0 && epilogueWarp == 0) {
      netTrace(net, NetTrace::Fc2ReportFirst, params.workspace.control->epoch);
      netTrace(net, NetTrace::Fc2ReportLast, params.workspace.control->epoch);
    }
    netReported = true;
  };
  bool prevWasFc2 = false;
  int taskId;
  Task task;
  while (scheduler.nextTask(taskId, task, nTokens)) {
    scheduler.prefetch(nTokens);
    if constexpr (KernelParams::WeightMxfp4) {
      if (!netReported && taskId >= netEnd) report();
    }
    if constexpr (OffloadOutput) {
      if (task.isFc1 && interleaved && prevWasFc2) {
        hal::namedBarrierSync(OutputOffloadThreads, OutputOffloadSlotEmptyBarrier);
        if (threadIdx.x == 0) sharedStorage.outputOffloadTask = OutputOffloadTask::makeNoop();
        hal::namedBarrierArrive(OutputOffloadThreads, OutputOffloadSlotFullBarrier);
      }
    }
    epilogue<Schedule, LocalMode, FastMath>(params, task, sharedStorage, pipeline, state, accumulators, hidden,
                                            intermediate, finalOutput, nTokens, interleaved);
    prevWasFc2 = !task.isFc1;
  }
#if MSCCLPP_BULK_AVAILABLE
  if constexpr (OffloadOutput) {
    hal::namedBarrierSync(OutputOffloadThreads, OutputOffloadSlotEmptyBarrier);
    if (threadIdx.x == 0) sharedStorage.outputOffloadTask = OutputOffloadTask::makeStop();
    hal::namedBarrierArrive(OutputOffloadThreads, OutputOffloadSlotFullBarrier);
  } else {
    // Every lane may own FC2 bulk stores; they must complete before the CTA publishes its completion.
    bulkStoreWait();
  }
#endif
  if constexpr (KernelParams::WeightMxfp4) {
    if (!netReported) report();
    if (threadIdx.x % WARP_SIZE == 0) netTrace(net, NetTrace::EpilogueEnd, params.workspace.control->epoch);
  }
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_EPILOGUE_CUH_
