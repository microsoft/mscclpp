// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <mscclpp/gpu_utils.hpp>
#include <numeric>
#include <scal/cuda/sm100/host.hpp>
#include <stdexcept>
#include <string>
#include <variant>

#include "hal/arch.cuh"
#include "hal/quantization.cuh"
#include "kernels/sm100/collective.cuh"
#include "megamoe_combine.cuh"
#include "megamoe_device.cuh"
#include "megamoe_kernel.hpp"

#if !defined(MSCCLPP_MEGAMOE_JIT_MODULE) || !MSCCLPP_MEGAMOE_JIT_MODULE
#define MSCCLPP_MEGAMOE_COMPILE_W4 1
#define MSCCLPP_MEGAMOE_COMPILE_W8 1
#define MSCCLPP_MEGAMOE_COMPILE_W8_LOCAL 1
#elif defined(MSCCLPP_MEGAMOE_JIT_W8) && MSCCLPP_MEGAMOE_JIT_W8
#define MSCCLPP_MEGAMOE_COMPILE_W4 0
#define MSCCLPP_MEGAMOE_COMPILE_W8 1
#define MSCCLPP_MEGAMOE_COMPILE_W8_LOCAL 0
#else
#define MSCCLPP_MEGAMOE_COMPILE_W4 1
#define MSCCLPP_MEGAMOE_COMPILE_W8 0
#define MSCCLPP_MEGAMOE_COMPILE_W8_LOCAL 0
#endif

namespace mscclpp::megamoe {

constexpr bool isLocalExpert(const Config& c) {
  return !c.combineRouteWeights && c.weightDtype == WeightDtype::Mxfp8 && c.worldSize == 1 && c.numExperts == 1 &&
         c.topK == 1;
}

size_t aligned(size_t n, size_t alignment = 256) { return (n + alignment - 1) / alignment * alignment; }

size_t appendRegion(size_t& bytes, size_t regionBytes) {
  size_t offset = aligned(bytes);
  if (regionBytes > std::numeric_limits<size_t>::max() - offset)
    throw std::overflow_error("MegaMoE workspace size overflows size_t");
  bytes = offset + regionBytes;
  return offset;
}

size_t blockScaleBytes(size_t rows, int width) {
  const size_t paddedRows = aligned(rows, 128);
  const size_t scalesPerRow = size_t(width) / 32;
  if (scalesPerRow && paddedRows > std::numeric_limits<size_t>::max() / scalesPerRow)
    throw std::overflow_error("MegaMoE block-scale workspace size overflows size_t");
  return paddedRows * scalesPerRow;
}

Workspace localWorkspaceLayout(const Config& c, void* base, size_t& bytes) {
  Workspace w{};
  bytes = 0;
  constexpr size_t LocalTileN = 128;
  const size_t rows = aligned(c.maxTokens, LocalTileN);
  if (rows > size_t(std::numeric_limits<int>::max()) ||
      (rows + LocalTileN - 1) / LocalTileN *
              ((2 * size_t(c.intermediate) + W4TileM - 1) / W4TileM + (size_t(c.hidden) + W4TileM - 1) / W4TileM) >
          size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("MegaMoE local workspace exceeds 32-bit tile indexing");
  w.hiddenReadyFlags = at<int>(base, appendRegion(bytes, rows / LocalTileN * ReadyFlagStride * sizeof(int)));
  w.hiddenActivations = at<uint8_t>(base, appendRegion(bytes, rows * c.intermediate * sizeof(__bfloat16)));
  w.numPoolRows = int(rows);
  bytes = aligned(bytes);
  return w;
}

// Packed split planning reduces all physical experts. Only local experts and
// the optional helper occupy tiles, flags and activation buffers.
int routingCounters(const Config& c) {
  if (usePackedRoutes(c) && useSplitExpert(c)) return c.numExperts;
  return c.numExperts / c.worldSize + int(useSplitExpert(c));
}

Workspace routedWorkspaceLayout(const Config& c, void* base, size_t& bytes) {
  Workspace w{};
  bytes = 0;
  const bool isW4 = c.weightDtype == WeightDtype::Mxfp4;
  const size_t tileM = isW4 ? W4TileM : 256;
  const size_t tileN = isW4 ? w4TilePitch(W4TileN) : W8TileN;
  const size_t effectiveTileN = isW4 ? W4A8CollectiveTypes::EffectiveTileN : W8TileN;
  const size_t tokenStride = isW4 ? W4TokenStride : W8TileN;
  constexpr size_t ScaleAtomRows = 128;
  const size_t rowsAlign = isW4 ? std::lcm(tileN, ScaleAtomRows) : tileN;
  const size_t elemBytes = isW4 ? sizeof(uint8_t) : sizeof(__bfloat16);
  const size_t experts = c.numExperts / c.worldSize + int(useSplitExpert(c));
  const size_t routes = size_t(c.worldSize) * c.maxTokens * c.topK;
  const int inputChunks =
      isW4 ? numInputChunks<W4A8CollectiveTypes>(c.hidden) : numInputChunks<W8A16CollectiveTypesT<false>>(c.hidden);
  const size_t maxTiles = (routes + experts * (effectiveTileN - 1)) / effectiveTileN;
  const size_t rows = aligned(maxTiles * tileN, rowsAlign);
  const size_t activationRows = rows / tileN * tokenStride;
  if (activationRows > size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("MegaMoE activation workspace exceeds 32-bit row indexing");
  if (rows > size_t(std::numeric_limits<int>::max()) ||
      (rows + tileN - 1) / tileN *
              ((2 * size_t(c.intermediate) + tileM - 1) / tileM + (size_t(c.hidden) + tileM - 1) / tileM) >
          size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("MegaMoE routing workspace exceeds 32-bit tile indexing");

  w.control = at<Control>(base, appendRegion(bytes, sizeof(Control)));
  w.routingCountsPerExpert = at<int>(base, appendRegion(bytes, routingCounters(c) * sizeof(int)));
  w.firstRouteIdxPerExpert = at<int>(base, appendRegion(bytes, experts * sizeof(int)));
  w.numTokensPerExpert = at<int>(base, appendRegion(bytes, experts * sizeof(int)));
  w.inputReadyFlags = at<int>(base, appendRegion(bytes, rows / tileN * ReadyFlagStride * sizeof(int)));
  w.hiddenReadyFlags = at<int>(base, appendRegion(bytes, rows / tileN * ReadyFlagStride * sizeof(int)));
  if (inputChunks > 1)
    w.inputChunkReadyFlags =
        at<int>(base, appendRegion(bytes, rows / tileN * (inputChunks - 1) * ReadyFlagStride * sizeof(int)));
  const bool packed = usePackedRoutes(c);
  if (packed) {
    w.routeWords = at<PackedRouteWord>(base, appendRegion(bytes, rows * sizeof(PackedRouteWord)));
    w.routeScores = at<float>(base, appendRegion(bytes, rows * sizeof(float)));
  } else {
    w.routes = at<Route>(base, appendRegion(bytes, rows * sizeof(Route)));
  }
  w.tokenTiles = at<TokenTile>(base, appendRegion(bytes, rows / tileN * sizeof(TokenTile)));
  // Only private value planes need a complete last eight-tile region.
  const size_t valueRows = packed ? W4ActivationPanels::paddedRows(activationRows) : activationRows;
  w.inputActivations = at<uint8_t>(base, appendRegion(bytes, valueRows * c.hidden * elemBytes));
  if (isW4) w.inputScales = at<uint8_t>(base, appendRegion(bytes, blockScaleBytes(activationRows, c.hidden)));
  w.hiddenActivations = at<uint8_t>(base, appendRegion(bytes, valueRows * c.intermediate * elemBytes));
  if (isW4) w.hiddenScales = at<uint8_t>(base, appendRegion(bytes, blockScaleBytes(activationRows, c.intermediate)));
  if (useSplitExpert(c)) w.shadow = at<SplitWeights>(base, appendRegion(bytes, sizeof(SplitWeights)));
  w.numPoolRows = int(rows);
  bytes = aligned(bytes);
  return w;
}

Workspace workspaceLayout(const Config& c, void* base, size_t& bytes) {
  return isLocalExpert(c) ? localWorkspaceLayout(c, base, bytes) : routedWorkspaceLayout(c, base, bytes);
}

MSCCLPP_DEVICE_INLINE int canonicalFc1Row(int row, int intermediate) {
  return row / 32 * 16 + row % 16 + (row % 32 >= 16 ? intermediate : 0);
}

template <int ValuesPerByte, bool FtzFp4 = false>
MSCCLPP_DEVICE_INLINE void packWeightValues(const Config& c, const Weights& src, const Weights& dst, size_t idx,
                                            size_t stride) {
  static_assert(!FtzFp4 || ValuesPerByte == 2);
  int experts = c.numExperts / c.worldSize;
  int fc1RowBytes = c.hidden / ValuesPerByte;
  int fc1ScaleCols = c.hidden / 32;
  size_t fc1Size = size_t(experts) * 2 * c.intermediate * fc1RowBytes;
  size_t fc2Size = size_t(experts) * c.hidden * (c.intermediate / ValuesPerByte);
  for (size_t i = idx; i < fc1Size; i += stride) {
    int k = i % fc1RowBytes;
    size_t row = i / fc1RowBytes;
    int m = row % (2 * c.intermediate);
    size_t srcRow = row / (2 * c.intermediate) * 2 * c.intermediate + canonicalFc1Row(m, c.intermediate);
    uint8_t value = src.fc1[srcRow * fc1RowBytes + k];
    if constexpr (FtzFp4) value = hal::ftzMxfp4(value, src.fc1Scale[srcRow * fc1ScaleCols + k / 16]);
    dst.fc1[i] = value;
  }
  for (size_t i = idx; i < fc2Size; i += stride) {
    uint8_t value = src.fc2[i];
    if constexpr (FtzFp4) value = hal::ftzMxfp4(value, src.fc2Scale[i / 16]);
    dst.fc2[i] = value;
  }
}

// Copy one K32 group (16 packed bytes) with its scale. Gate/up interleaving
// changes only the source row; the pair of nibbles in each byte stays in order.
template <bool Fc1>
MSCCLPP_DEVICE_INLINE void packW4Panels(const uint8_t* src, const uint8_t* srcScale, uint8_t* dst, uint8_t* dstScale,
                                        W4ScaleLayout layout, bool ftz, size_t idx, size_t stride) {
  const int rows = layout.rows * 128;
  const int groupsPerRow = layout.kBlocks * 4;
  const size_t groups = size_t(layout.experts) * layout.expertStride;
  const bool aligned = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0;
  for (size_t i = idx; i < groups; i += stride) {
    const int k32 = i % groupsPerRow;
    const size_t row = i / groupsPerRow;
    const int m = row % rows;
    const int expert = row / rows;
    const size_t base = size_t(expert) * layout.expertStride;
    const int srcRow = Fc1 ? canonicalFc1Row(m, rows / 2) : m;
    const size_t source = base + srcRow * groupsPerRow + k32;
    const int panelRow = W4WeightPanels::firstRow(layout, m / 128, k32 / 4) + m % 128;
    const size_t destination = base + panelRow * 4 + k32 % 4;
    const uint8_t scale = srcScale[source];
    dstScale[layout(m, k32 * 32, expert)] = scale;
    if (aligned && !ftz) {
      reinterpret_cast<uint4*>(dst)[destination] = reinterpret_cast<const uint4*>(src)[source];
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        uint8_t value = src[source * 16 + j];
        dst[destination * 16 + j] = ftz ? hal::ftzMxfp4(value, scale) : value;
      }
    }
  }
}

template <bool CanonicalFc1>
MSCCLPP_DEVICE_INLINE void packW8SwizzledWeights(const uint8_t* srcBytes, uint8_t* dstBytes, int experts, int rows,
                                                 int cols, int intermediate, size_t idx, size_t stride) {
  constexpr int VecBytes = sizeof(uint4);
  constexpr int TileKVecs = W8WeightTileK / VecBytes;
  constexpr int TileVecs = W8WeightStageBytes / VecBytes;
  const int mBlocks = rows / W8WeightTileM;
  const int kTiles = cols / W8WeightTileK;
  const int kVecs = cols / VecBytes;
  const size_t totalVecs = size_t(experts) * rows * kVecs;
  const auto* src = reinterpret_cast<const uint4*>(srcBytes);
  auto* dst = reinterpret_cast<uint4*>(dstBytes);
  // Pre-apply SWIZZLE_128B within each contiguous [128, 128] K-tile: kSrcVec = kDstVec ^ (mLocal & 7).
  for (size_t i = idx; i < totalVecs; i += stride) {
    const int kDstVec = int(i % TileKVecs);
    const int mLocal = int((i / TileKVecs) % W8WeightTileM);
    const size_t plane = i / TileVecs;
    const int kTile = int(plane % kTiles);
    const size_t planeM = plane / kTiles;
    const int mBlock = int(planeM % mBlocks);
    const size_t expert = planeM / mBlocks;
    const int m = mBlock * W8WeightTileM + mLocal;
    const int srcRow = CanonicalFc1 ? canonicalFc1Row(m, intermediate) : m;
    const int kSrcVec = kTile * TileKVecs + (kDstVec ^ (mLocal & (TileKVecs - 1)));
    dst[i] = src[(expert * rows + srcRow) * kVecs + kSrcVec];
  }
}

template <bool CanonicalFc1>
MSCCLPP_DEVICE_INLINE void packW8ContiguousScales(const uint8_t* src, uint8_t* dst, int experts, int rows, int cols,
                                                  int intermediate, size_t idx, size_t stride) {
  const int mBlocks = rows / W8WeightTileM;
  const int kTiles = cols / W8WeightTileK;
  const int kScales = cols / MxfpScaleBlockSize;
  const size_t totalScales = size_t(experts) * rows * kScales;
  for (size_t i = idx; i < totalScales; i += stride) {
    const int mLocal = int(i % W8WeightTileM);
    const int kLocal = int((i / W8WeightTileM) % W8ScaleTileK);
    const size_t plane = i / W8ScaleStageBytes;
    const int kTile = int(plane % kTiles);
    const size_t planeM = plane / kTiles;
    const int mBlock = int(planeM % mBlocks);
    const size_t expert = planeM / mBlocks;
    const int m = mBlock * W8WeightTileM + mLocal;
    const int srcRow = CanonicalFc1 ? canonicalFc1Row(m, intermediate) : m;
    dst[i] = src[(expert * rows + srcRow) * kScales + kTile * W8ScaleTileK + kLocal];
  }
}

__global__ void packWeightsKernel(Config c, Weights src, Weights dst) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  const int experts = c.numExperts / c.worldSize;
  const int fc1Rows = 2 * c.intermediate;
  packW8SwizzledWeights<true>(src.fc1, dst.fc1, experts, fc1Rows, c.hidden, c.intermediate, idx, stride);
  packW8SwizzledWeights<false>(src.fc2, dst.fc2, experts, c.hidden, c.intermediate, c.intermediate, idx, stride);
  packW8ContiguousScales<true>(src.fc1Scale, dst.fc1Scale, experts, fc1Rows, c.hidden, c.intermediate, idx, stride);
  packW8ContiguousScales<false>(src.fc2Scale, dst.fc2Scale, experts, c.hidden, c.intermediate, c.intermediate, idx,
                                stride);
}

__global__ void packW4A8WeightsKernel(Config c, Weights src, Weights dst, W4ScaleLayout fc1ScaleLayout,
                                      W4ScaleLayout fc2ScaleLayout, bool packed) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = size_t(gridDim.x) * blockDim.x;
  if constexpr (W4PackedPolicy) {
    if (packed) {
      packW4Panels<true>(src.fc1, src.fc1Scale, dst.fc1, dst.fc1Scale, fc1ScaleLayout, c.mxfp8QuantFastMath, idx,
                         stride);
      packW4Panels<false>(src.fc2, src.fc2Scale, dst.fc2, dst.fc2Scale, fc2ScaleLayout, c.mxfp8QuantFastMath, idx,
                          stride);
      return;
    }
  }
  int experts = c.numExperts / c.worldSize;
  size_t fc1Rows = size_t(experts) * 2 * c.intermediate;
  size_t fc2Rows = size_t(experts) * c.hidden;
  if (c.mxfp8QuantFastMath)
    packWeightValues<2, true>(c, src, dst, idx, stride);
  else
    packWeightValues<2, false>(c, src, dst, idx, stride);
  size_t fc1Scales = fc1Rows * (c.hidden / 32);
  for (size_t i = idx; i < fc1Scales; i += stride) {
    int k = i % (c.hidden / 32);
    size_t row = i / (c.hidden / 32);
    int m = row % (2 * c.intermediate);
    int expert = row / (2 * c.intermediate);
    int canonical = canonicalFc1Row(m, c.intermediate);
    size_t destination = fc1ScaleLayout(m, k * 32, expert);
    dst.fc1Scale[destination] = src.fc1Scale[(size_t(expert) * 2 * c.intermediate + canonical) * (c.hidden / 32) + k];
  }
  size_t fc2Scales = fc2Rows * (c.intermediate / 32);
  for (size_t i = idx; i < fc2Scales; i += stride) {
    int k = i % (c.intermediate / 32);
    size_t row = i / (c.intermediate / 32);
    int m = row % c.hidden;
    int expert = row / c.hidden;
    size_t destination = fc2ScaleLayout(m, k * 32, expert);
    dst.fc2Scale[destination] = src.fc2Scale[i];
  }
}

template <bool FastMath, bool Packed = false>
__global__ void quantizeInputKernel(const __bfloat16* input, uint8_t* quantizedInput, uint8_t* quantizedInputScale,
                                    int tokens, int hidden, const float* scores) {
  // A preceding combine may trigger this grid before finishing its output.
  // Either the input or the packed scores can depend on that output.
  hal::waitProgrammaticLaunchDependency();
  constexpr int ValuesPerThread = 8;
  constexpr int ThreadsPerBlockScale = 4;
  constexpr int BlockScalesPerCta = 128 / ThreadsPerBlockScale;
  int group = threadIdx.x / ThreadsPerBlockScale;
  int lane = threadIdx.x % ThreadsPerBlockScale;
  int block = blockIdx.x * BlockScalesPerCta + group;
  int blocks = hidden / 32;
  if (block >= blocks) return;
  const size_t scaleStride = sourceScaleStride(hidden);
  for (int token = blockIdx.y; token < tokens; token += gridDim.y) {
    auto values = input + size_t(token) * hidden + block * 32 + lane * ValuesPerThread;
    int4 packed = *reinterpret_cast<const int4*>(values);
    const bool carryScore = Packed && blockIdx.x == 0 && threadIdx.x < 8;
    const float score = carryScore ? scores[token * 8 + threadIdx.x] : 0.f;
    mscclpp::bf16x8 packedValues = mscclpp::bit_cast<mscclpp::bf16x8>(packed);
    mscclpp::f32x8 decoded = mscclpp::to<mscclpp::f32x8>(packedValues);

    float maximum = hal::warpSubgroupMaxAbs<ThreadsPerBlockScale>(decoded);
    uint8_t scale = hal::quantizeE8M0Scale<FastMath>(maximum);
    auto quantized = hal::quantizeE4M3<FastMath>(decoded, hal::inverseE8M0Scale<FastMath>(scale));
    if constexpr (Packed) {
      using Record = PackedInputRecord;
      auto& row = reinterpret_cast<PackedInputRow*>(quantizedInput)[token];
      auto& record = row.chunks[block / Record::Groups];
      const int localGroup = block % Record::Groups;
      *reinterpret_cast<uint2*>(record.data + localGroup * 32 + lane * ValuesPerThread) = quantized.storage;
      if (lane == 0) record.scales[localGroup] = scale;
      if (carryScore) row.chunks[0].scores[threadIdx.x] = score;
    } else {
      auto output = quantizedInput + size_t(token) * hidden + block * 32 + lane * ValuesPerThread;
      *reinterpret_cast<uint2*>(output) = quantized.storage;
      if (lane == 0) quantizedInputScale[size_t(token) * scaleStride + block] = scale;
    }
  }
}

__global__ void quantizeInputStaticKernel(const __bfloat16* input, uint8_t* quantizedInput, float staticScale,
                                          int tokens, int hidden) {
  // A static-FP8 context can also consume the preceding combine's BF16 output.
  hal::waitProgrammaticLaunchDependency();
  constexpr int ValuesPerThread = 8;
  int col = (blockIdx.x * blockDim.x + threadIdx.x) * ValuesPerThread;
  if (col >= hidden) return;
  float invScale = staticScale != 0.0f ? (1.0f / staticScale) : 0.0f;
  for (int token = blockIdx.y; token < tokens; token += gridDim.y) {
    auto values = input + size_t(token) * hidden + col;
    int4 packed = *reinterpret_cast<const int4*>(values);
    mscclpp::bf16x8 packedValues = mscclpp::bit_cast<mscclpp::bf16x8>(packed);
    mscclpp::f32x8 decoded = mscclpp::to<mscclpp::f32x8>(packedValues);
    auto quantized = hal::quantizeE4M3(decoded, invScale);
    auto output = quantizedInput + size_t(token) * hidden + col;
    *reinterpret_cast<uint2*>(output) = quantized.storage;
  }
}

template <class Types>
W4ScaleLayout makeW4ScaleLayout(int m, int n, int k, int experts, bool activation) {
  return W4ScaleLayout::make(activation ? n : m, k, experts, activation);
}

template <class P>
P makeParameters(const Config& c, void* symmetric, const uint64_t* peers, void* workspace, const Weights& weights) {
  using Mainloop = typename P::Collective::Mainloop;
  P p{};
  p.config = c;
  p.symmetric = getSymmetricLayout(c);
  p.local = symmetric;
  p.peers = peers;
  const int nFc1Tiles = 2 * c.intermediate / P::Tiles::M;
  const int nFc2Tiles = (c.hidden + P::Tiles::M - 1) / P::Tiles::M;
  p.fc1TaskDivisor = hal::TaskDivmod(nFc1Tiles);
  p.fc2TaskDivisor = hal::TaskDivmod(nFc2Tiles);
  p.stepTaskDivisor = hal::TaskDivmod(nFc1Tiles + nFc2Tiles);
  size_t bytes;
  p.workspace = workspaceLayout(c, workspace, bytes);
  const bool packed = usePackedRoutes(c);
  int experts = c.numExperts / c.worldSize;
  auto make = [&](int m, int k, int rows, uint8_t* weight, uint8_t* weightScale, void* input,
                  uint8_t* inputScale = nullptr) {
    ProblemShape shape{m, rows, k, experts};
    typename Mainloop::Arguments args{};
    args.ptr_A = weight;
    args.ptr_B = input;
    if constexpr (P::WeightMxfp4) {
      args.packed = packed;
      args.ptr_SFA = weightScale;
      args.layout_SFA = makeW4ScaleLayout<typename P::Collective>(m, rows, k, experts, false);
      args.ptr_SFB = inputScale;
      args.layout_SFB = makeW4ScaleLayout<typename P::Collective>(m, rows, k, experts, true);
      const size_t actualSfaBytes = args.layout_SFA.bytes();
      const size_t actualSfbBytes = args.layout_SFB.bytes();
      const size_t expectedSfaBytes = size_t(m) * (k / 32) * experts;
      const size_t expectedSfbBytes = blockScaleBytes(rows, k);
      if (actualSfaBytes != expectedSfaBytes || actualSfbBytes != expectedSfbBytes)
        throw std::invalid_argument("MegaMoE W4A8 block-scale layout sizes are unsupported: SFA " +
                                    std::to_string(actualSfaBytes) + "/" + std::to_string(expectedSfaBytes) + ", SFB " +
                                    std::to_string(actualSfbBytes) + "/" + std::to_string(expectedSfbBytes));
    } else {
      args.ptr_S = weightScale;
    }
    if (!Mainloop::can_implement(shape, args))
      throw std::invalid_argument(P::WeightMxfp4 ? "MegaMoE W4A8 TMA input layout is unsupported"
                                                 : "MegaMoE TMA input layout is unsupported");
    return Mainloop::to_underlying_arguments(shape, args, nullptr);
  };
  if constexpr (P::WeightMxfp4) {
    const int activationRows = storageRowIdx<typename P::Tiles>(p.workspace.numPoolRows);
    p.fc1 = make(2 * c.intermediate, c.hidden, activationRows, weights.fc1, weights.fc1Scale,
                 p.workspace.inputActivations, p.workspace.inputScales);
    p.fc2 = make(c.hidden, c.intermediate, activationRows, weights.fc2, weights.fc2Scale, p.workspace.hiddenActivations,
                 p.workspace.hiddenScales);
    if constexpr (W4PackedPolicy) {
      if (packed) {
        p.fc1.tmaStoreB = Mainloop::template makePanelMap<1, PackedInputRecord::Bytes / W4ActivationPanels::K>(
            p.workspace.inputActivations, activationRows, c.hidden);
      }
    }
    if constexpr (W4Hybrid) {
      if (useSplitExpert(c)) {
        auto* inbox = at<SplitInbox>(symmetric, p.symmetric.splitInbox);
        auto initReplica = [&](auto& loop, int m, int k, void* data, void* scales, void* replicaData,
                               void* replicaScales) {
          constexpr auto promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
          loop.replica.packedA = data;
          loop.replica.packedSFA = scales;
          loop.replica.data = W4WeightPanels::makeMap(replicaData, m, k, 1, packed);
          loop.replica.scales =
              hal::makeW4ScaleMap<P::Tiles::K, P::Tiles::ClusterSize, true, 1>(replicaScales, m, k, 1, promotion);
        };
        initReplica(p.fc1, 2 * c.intermediate, c.hidden, weights.fc1, weights.fc1Scale, inbox->weights.fc1,
                    inbox->weights.fc1Scale);
        initReplica(p.fc2, c.hidden, c.intermediate, weights.fc2, weights.fc2Scale, inbox->weights.fc2,
                    inbox->weights.fc2Scale);
      }
    }
  } else {
    void* fc1Input = P::LocalExpert ? at<__bfloat16>(symmetric, p.symmetric.input)
                                    : reinterpret_cast<void*>(p.workspace.inputActivations);
    p.fc1 = make(2 * c.intermediate, c.hidden, p.workspace.numPoolRows, weights.fc1, weights.fc1Scale, fc1Input);
    p.fc2 = make(c.hidden, c.intermediate, p.workspace.numPoolRows, weights.fc2, weights.fc2Scale,
                 p.workspace.hiddenActivations);
  }
  return p;
}

cudaLaunchConfig_t makeLaunchConfig(int ctas, int threads, size_t sharedBytes, cudaStream_t stream,
                                    std::array<cudaLaunchAttribute, 2>& attributes, int clusterSize) {
  attributes[0].id = cudaLaunchAttributeClusterDimension;
  attributes[0].val.clusterDim = {static_cast<unsigned int>(clusterSize), 1, 1};
  // Routing and the output join synchronize the complete resident grid.
  attributes[1].id = cudaLaunchAttributeCooperative;
  attributes[1].val.cooperative = 1;
  cudaLaunchConfig_t launch{};
  launch.gridDim = dim3(ctas);
  launch.blockDim = dim3(threads);
  launch.dynamicSmemBytes = sharedBytes;
  launch.stream = stream;
  launch.attrs = attributes.data();
  launch.numAttrs = attributes.size();
  return launch;
}

struct KernelPlan {
  std::variant<W4A8Parameters, W8A16Parameters, W8A16LocalParameters> params;
  int ctas;
  int device;
  size_t sharedBytes = 0;
  bool localExpert = false;
};

void validateConfig(const Config& c) {
  if (c.worldSize < 1 || c.worldSize > 72 || c.rank < 0 || c.rank >= c.worldSize)
    throw std::invalid_argument("MegaMoE requires 1 <= worldSize <= 72 and rank in [0, worldSize)");
  if (c.weightDtype != WeightDtype::Mxfp4 && c.weightDtype != WeightDtype::Mxfp8)
    throw std::invalid_argument("MegaMoE weightDtype must be Mxfp4 or Mxfp8");
  if (c.maxTokens < 1 || c.hidden < 128 || c.intermediate < 128 || c.hidden % 128 || c.intermediate % 128)
    throw std::invalid_argument("MegaMoE requires positive capacity and positive multiples of 128 for H/I");
  if (c.hidden > std::numeric_limits<int>::max() / 2 || c.intermediate > std::numeric_limits<int>::max() / 2)
    throw std::invalid_argument("MegaMoE H/I exceed 32-bit indexing");
  if (c.numExperts < 1 || c.numExperts % c.worldSize || c.topK < 1 || c.topK > 32 || c.topK > c.numExperts)
    throw std::invalid_argument("MegaMoE requires evenly partitioned experts and 1 <= topK <= min(32, experts)");
  if (c.smMargin < 0 || !std::isfinite(c.gateUpClamp))
    throw std::invalid_argument("MegaMoE smMargin must be nonnegative and gateUpClamp must be finite");
  if (c.weightDtype == WeightDtype::Mxfp8) {
    if (c.activationDtype != ActivationDtype::Bf16)
      throw std::invalid_argument("MegaMoE W8A16 (weightDtype=Mxfp8) requires activationDtype=Bf16");
  } else {
    if (c.activationDtype != ActivationDtype::Mxfp8 && c.activationDtype != ActivationDtype::Fp8Static)
      throw std::invalid_argument("MegaMoE W4A8 requires activationDtype=Mxfp8 or Fp8Static");
    if (c.activationDtype == ActivationDtype::Fp8Static &&
        (!std::isfinite(c.activationScale) || c.activationScale <= 0.0f))
      throw std::invalid_argument("MegaMoE static FP8 activationScale must be a finite positive float");
    if (c.worldSize == 1 && c.numExperts == 1 && c.topK == 1)
      throw std::invalid_argument("MegaMoE W4A8 supports routed experts only");
  }
  if (c.mxfp8QuantFastMath && c.activationDtype != ActivationDtype::Mxfp8)
    throw std::invalid_argument("MegaMoE mxfp8QuantFastMath requires activationDtype=Mxfp8");
  if (size_t(c.worldSize) * c.maxTokens * c.topK > size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("MegaMoE routing capacity exceeds 32-bit indexing");
  if (!isLocalExpert(c)) {
    const size_t maxScratchInts = c.weightDtype == WeightDtype::Mxfp4
                                      ? sizeof(W4A8Parameters::SharedStorage::routing) / sizeof(int)
                                      : sizeof(W8A16Parameters::SharedStorage::routing) / sizeof(int);
    if (numRoutingScratchHeaderInts(routingCounters(c), c.worldSize) > maxScratchInts)
      throw std::invalid_argument("MegaMoE local experts exceed the specialization's routing scratch");
  }
  if (c.weightDtype == WeightDtype::Mxfp4) {
#if MSCCLPP_MEGAMOE_COMPILE_W4
    (void)w4a8KernelEntry(c);
#else
    throw std::invalid_argument("MegaMoE W8A16 JIT module requires weightDtype=Mxfp8");
#endif
  } else {
#if MSCCLPP_MEGAMOE_COMPILE_W8
    (void)w8a16KernelEntry<0>(c);
#else
    throw std::invalid_argument("MegaMoE W4A8 JIT module requires weightDtype=Mxfp4");
#endif
  }
}

SymmetricLayout getSymmetricLayout(const Config& c) {
  validateConfig(c);
  SymmetricLayout layout{};
  const size_t rankMultiplier = c.computeOnly ? size_t(c.worldSize) : 1;
  const size_t inputTokens = isLocalExpert(c) ? aligned(c.maxTokens, LocalTokenAlignment) : size_t(c.maxTokens);
  layout.input = appendRegion(layout.bytes, rankMultiplier * inputTokens * c.hidden * sizeof(__bfloat16));
  layout.topkIds = appendRegion(layout.bytes, rankMultiplier * size_t(c.maxTokens) * c.topK * sizeof(int));
  layout.topkWeights = appendRegion(layout.bytes, rankMultiplier * size_t(c.maxTokens) * c.topK * sizeof(float));
  const size_t partialElemBytes =
      c.activationDtype == ActivationDtype::Fp8Static ? sizeof(uint8_t) : sizeof(__bfloat16);
  layout.partialOutput = appendRegion(layout.bytes, size_t(c.maxTokens) * c.topK * c.hidden * partialElemBytes);
  layout.epoch = appendRegion(layout.bytes, sizeof(uint64_t));
  layout.peerSignals = appendRegion(layout.bytes, size_t(c.worldSize) * sizeof(uint64_t));
  layout.expectedPeerSignals = appendRegion(layout.bytes, size_t(c.worldSize) * sizeof(uint64_t));
  layout.tokenCount = appendRegion(layout.bytes, size_t(c.worldSize) * sizeof(mscclpp::LL8Packet));
  if (!isLocalExpert(c)) {
    layout.routingHeaders = appendRegion(
        layout.bytes, size_t(c.worldSize) * numRouteChunks(c.maxTokens * c.topK) * sizeof(mscclpp::LL8Packet));
    layout.routingPackets =
        appendRegion(layout.bytes, size_t(c.worldSize) * c.maxTokens * c.topK * sizeof(mscclpp::LL8Packet));
  }
  if (usePackedRoutes(c)) {
    layout.quantizedInput = appendRegion(layout.bytes, size_t(c.maxTokens) * sizeof(PackedInputRow));
  } else if (c.weightDtype == WeightDtype::Mxfp4) {
    layout.quantizedInput = appendRegion(layout.bytes, rankMultiplier * size_t(c.maxTokens) * c.hidden);
    layout.quantizedInputScale =
        appendRegion(layout.bytes, rankMultiplier * size_t(c.maxTokens) * sourceScaleStride(c.hidden));
  }
  if (useSplitExpert(c)) layout.splitInbox = appendRegion(layout.bytes, sizeof(SplitInbox));
  layout.bytes = aligned(layout.bytes);
  return layout;
}

size_t getPrivateWorkspaceBytes(const Config& c) {
  validateConfig(c);
  size_t bytes;
  workspaceLayout(c, nullptr, bytes);
  return bytes;
}

void packWeights(const Config& c, const Weights& source, const Weights& destination, cudaStream_t stream) {
  validateConfig(c);
  if (!source.fc1 || !source.fc1Scale || !source.fc2 || !source.fc2Scale || !destination.fc1 || !destination.fc1Scale ||
      !destination.fc2 || !destination.fc2Scale)
    throw std::invalid_argument("MegaMoE weight buffers must be non-null");
  if (c.weightDtype == WeightDtype::Mxfp4) {
    int experts = c.numExperts / c.worldSize;
    auto fc1ScaleLayout = makeW4ScaleLayout<W4A8CollectiveTypes>(2 * c.intermediate, 1, c.hidden, experts, false);
    auto fc2ScaleLayout = makeW4ScaleLayout<W4A8CollectiveTypes>(c.hidden, 1, c.intermediate, experts, false);
    if (fc1ScaleLayout.bytes() != size_t(experts) * 2 * c.intermediate * (c.hidden / 32) ||
        fc2ScaleLayout.bytes() != size_t(experts) * c.hidden * (c.intermediate / 32))
      throw std::invalid_argument("MegaMoE W4A8 weight-scale layout size is unsupported");
    packW4A8WeightsKernel<<<256, 256, 0, stream>>>(c, source, destination, fc1ScaleLayout, fc2ScaleLayout,
                                                   usePackedRoutes(c));
    MSCCLPP_CUDATHROW(cudaGetLastError());
    return;
  }
  packWeightsKernel<<<256, 256, 0, stream>>>(c, source, destination);
  MSCCLPP_CUDATHROW(cudaGetLastError());
}

template <class P>
size_t w4SharedBytes(const Config& c) {
  if constexpr (W4PackedPolicy || W4StripePolicy) {
    if (usePackedRoutes(c) || useStripedRoutes(c))
      return sizeof(KernelSharedStorage<WeightDtype::Mxfp4, typename P::Collective, true>);
  }
  return sizeof(typename P::SharedStorage);
}

KernelResources preflightKernel(const Config& c) {
  validateConfig(c);
  KernelResources resources{};
  MSCCLPP_CUDATHROW(cudaGetDevice(&resources.device));
  cudaDeviceProp properties{};
  MSCCLPP_CUDATHROW(cudaGetDeviceProperties(&properties, resources.device));
  if (!hal::isSupportedDeviceArch(properties))
    throw std::invalid_argument("Native MegaMoE currently requires an SM100-family GPU");
  const int clusterSize = c.weightDtype == WeightDtype::Mxfp4 ? W4ClusterSize : 2;
  if (c.smMargin > properties.multiProcessorCount - clusterSize)
    throw std::invalid_argument("MegaMoE smMargin must leave enough SMs for the selected cluster");
  resources.ctas = (properties.multiProcessorCount - c.smMargin) / clusterSize * clusterSize;
  const std::string name = c.weightDtype == WeightDtype::Mxfp4 ? "MegaMoE W4A8" : "MegaMoE W8A16";
  auto configure = [&](auto kernel, int threads, int entryRegisters, size_t sharedBytes) {
    resources.sharedBytes = std::max(resources.sharedBytes, sharedBytes);
    cudaFuncAttributes attributes{};
    MSCCLPP_CUDATHROW(cudaFuncGetAttributes(&attributes, kernel));
    if (attributes.numRegs < entryRegisters)
      throw std::runtime_error(name + " entry register allocation is too small for warpgroup reconfiguration");
    if (resources.sharedBytes + attributes.sharedSizeBytes > properties.sharedMemPerBlockOptin)
      throw std::invalid_argument(name + " specialization exceeds the device's shared memory limit");
    MSCCLPP_CUDATHROW(
        scal::cuda::sm100::launch_set_smem_host(reinterpret_cast<const void*>(kernel), resources.sharedBytes));
    std::array<cudaLaunchAttribute, 2> launchAttributes{};
    auto launch =
        makeLaunchConfig(resources.ctas, threads, resources.sharedBytes, nullptr, launchAttributes, clusterSize);
    int clusters = 0;
    MSCCLPP_CUDATHROW(cudaOccupancyMaxActiveClusters(&clusters, kernel, &launch));
    resources.ctas = std::min(resources.ctas, clusters * clusterSize);
    if (resources.ctas < clusterSize) throw std::runtime_error(name + " cannot keep the selected cluster resident");
  };
  if (c.weightDtype == WeightDtype::Mxfp4) {
#if MSCCLPP_MEGAMOE_COMPILE_W4
    constexpr int W4EntryRegisters = KernelLaunchConfig<WeightDtype::Mxfp4>::EntryRegisters;
    const size_t sharedBytes = w4SharedBytes<W4A8Parameters>(c);
    configure(w4a8KernelEntry(c), W4A8Parameters::ThreadCount, W4EntryRegisters, sharedBytes);
    configure(w4a8KernelEntry(c, true), W4A8Parameters::ThreadCount, W4EntryRegisters, sharedBytes);
#endif
    return resources;
  }
#if MSCCLPP_MEGAMOE_COMPILE_W8
  if (isLocalExpert(c)) {
#if MSCCLPP_MEGAMOE_COMPILE_W8_LOCAL
    constexpr int W8LocalEntryRegisters = KernelLaunchConfig<WeightDtype::Mxfp8, true>::EntryRegisters;
    configure(w8a16KernelEntry<1>(c), W8A16LocalParameters::ThreadCount, W8LocalEntryRegisters,
              sizeof(W8A16LocalParameters::SharedStorage));
    configure(w8a16KernelEntry<2>(c), W8A16LocalParameters::ThreadCount, W8LocalEntryRegisters,
              sizeof(W8A16LocalParameters::SharedStorage));
#else
    throw std::invalid_argument("MegaMoE W8A16 JIT module supports routed experts only");
#endif
  } else {
    constexpr int W8EntryRegisters = KernelLaunchConfig<WeightDtype::Mxfp8, false>::EntryRegisters;
    configure(w8a16KernelEntry<0>(c, false), W8A16Parameters::ThreadCount, W8EntryRegisters,
              sizeof(W8A16Parameters::SharedStorage));
    configure(w8a16KernelEntry<0>(c, true), W8A16Parameters::ThreadCount, W8EntryRegisters,
              sizeof(W8A16Parameters::SharedStorage));
  }
#endif
  return resources;
}

std::shared_ptr<KernelPlan> createKernelPlan(const Config& c, void* symmetric, const uint64_t* peers, void* workspace,
                                             const Weights& weights) {
  if (!symmetric || !peers || !workspace || !weights.fc1 || !weights.fc1Scale || !weights.fc2 || !weights.fc2Scale)
    throw std::invalid_argument("MegaMoE plan requires live workspaces, peer addresses, and packed weights");
  const auto resources = preflightKernel(c);
  auto plan = std::make_shared<KernelPlan>();
  plan->device = resources.device;
  plan->ctas = resources.ctas;
  plan->sharedBytes = resources.sharedBytes;
  plan->localExpert = isLocalExpert(c);
  if (c.weightDtype == WeightDtype::Mxfp4) {
    plan->params = makeParameters<W4A8Parameters>(c, symmetric, peers, workspace, weights);
  } else if (plan->localExpert) {
    plan->params = makeParameters<W8A16LocalParameters>(c, symmetric, peers, workspace, weights);
  } else {
    plan->params = makeParameters<W8A16Parameters>(c, symmetric, peers, workspace, weights);
  }
  return plan;
}

int kernelPlanCtaCount(const KernelPlan& plan) { return plan.ctas; }
size_t kernelPlanSharedBytes(const KernelPlan& plan) { return plan.sharedBytes; }

template <bool PackedPolicy, bool StripePolicy = false>
void launchStandaloneCombine(const Config& config, void* local, const SymmetricLayout& symmetric, int planCtas,
                             const int32_t* ids, const float* scores, int tokens, void* output, cudaStream_t stream,
                             bool triggerNext) {
  if (tokens <= 0 || config.computeOnly || (!config.combineRouteWeights && config.worldSize == 1 && config.topK == 1)) {
    return;
  }
  const int vectors = config.hidden / mscclpp::bf16x8::Size;
  const int tokenTasks = (vectors + WARP_SIZE - 1) / WARP_SIZE;
  const auto* partial = reinterpret_cast<const uint4*>(at<__bfloat16>(local, symmetric.partialOutput));
  const int32_t* routeIds = ids ? ids : at<int32_t>(local, symmetric.topkIds);
  const float* routeWeights = scores ? scores : at<float>(local, symmetric.topkWeights);
  auto* outBf16 = static_cast<__bfloat16*>(output);
  cudaLaunchAttribute combineAttr[1]{};
  combineAttr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  combineAttr[0].val.programmaticStreamSerializationAllowed = 1;
  auto makeCombineLaunch = [&](int threads) {
    const int warps = threads / WARP_SIZE;
    const int combineCtas = std::min(planCtas, std::max(1, (tokens * tokenTasks + warps - 1) / warps));
    cudaLaunchConfig_t combineLaunch{};
    combineLaunch.gridDim = dim3(combineCtas);
    combineLaunch.blockDim = dim3(threads);
    combineLaunch.stream = stream;
    combineLaunch.attrs = combineAttr;
    combineLaunch.numAttrs = 1;
    return combineLaunch;
  };
  if constexpr (PackedPolicy || StripePolicy) {
    if (usePackedRoutes(config) || useStripedRoutes(config)) {
      auto launchPacked = [&]<int Threads>(int threads = Threads) {
        auto combineLaunch = makeCombineLaunch(threads);
        auto kernel =
            triggerNext ? combineStandalonePackedKernel<Threads, true> : combineStandalonePackedKernel<Threads, false>;
        MSCCLPP_CUDATHROW(cudaLaunchKernelEx(&combineLaunch, kernel, partial, routeIds, outBf16, tokens));
      };
      // Spread short rows across the available SMs without exceeding the plan's CTA budget.
      const int tasks = tokens * tokenTasks;
      if constexpr (StripePolicy) {
        const int warps = std::min(16, (tasks + planCtas - 1) / planCtas);
        launchPacked.template operator()<512>(warps * WARP_SIZE);
      } else if (tasks <= 4 * planCtas) {
        launchPacked.template operator()<128>();
      } else if (tasks <= 8 * planCtas) {
        launchPacked.template operator()<256>();
      } else if (tasks <= 16 * planCtas) {
        launchPacked.template operator()<512>();
      } else {
        launchPacked.template operator()<1024>();
      }
      return;
    }
  }
  const hal::TaskDivmod tokenTaskDivisor(tokenTasks);
  auto launch = [&]<int Threads, bool CombineRouteWeights, bool TriggerNext>() {
    auto combineLaunch = makeCombineLaunch(Threads);
    MSCCLPP_CUDATHROW(
        cudaLaunchKernelEx(&combineLaunch, combineStandaloneKernel<Threads, CombineRouteWeights, TriggerNext>, partial,
                           routeIds, routeWeights, outBf16, tokens, vectors, tokenTaskDivisor, config.topK));
  };

  auto launchForWeightMode = [&]<int Threads, bool CombineRouteWeights>() {
    if (triggerNext)
      launch.template operator()<Threads, CombineRouteWeights, true>();
    else
      launch.template operator()<Threads, CombineRouteWeights, false>();
  };

  if (tokens < 128) {
    if (config.combineRouteWeights)
      launchForWeightMode.template operator()<512, true>();
    else
      launchForWeightMode.template operator()<512, false>();
  } else {
    if (config.combineRouteWeights)
      launchForWeightMode.template operator()<1024, true>();
    else
      launchForWeightMode.template operator()<1024, false>();
  }
}

#if MSCCLPP_MEGAMOE_COMPILE_W4
void launchW4A8(const std::shared_ptr<KernelPlan>& plan, const void* input, const int32_t* ids, const float* scores,
                int tokens, void* output, cudaStream_t stream, uint32_t* kernelEntrySignal,
                const uint8_t* inputScales) {
  if (!plan) throw std::invalid_argument("MegaMoE kernel plan is null");
  int device;
  MSCCLPP_CUDATHROW(cudaGetDevice(&device));
  if (device != plan->device) throw std::invalid_argument("MegaMoE must launch on the device owning its workspace");
  auto& params = std::get<W4A8Parameters>(plan->params);
  if (tokens < 0 || tokens > params.config.maxTokens || (tokens && !output))
    throw std::invalid_argument("MegaMoE token count or output pointer is invalid");
  cudaStreamCaptureStatus capture;
  MSCCLPP_CUDATHROW(cudaStreamIsCapturing(stream, &capture));
  const void* directInput = params.config.computeOnly ? input : nullptr;
  const uint8_t* directInputScales = params.config.computeOnly ? inputScales : nullptr;
  const auto* source =
      input ? static_cast<const __bfloat16*>(input) : at<__bfloat16>(params.local, params.symmetric.input);
  const size_t inputBytes = size_t(tokens) * params.config.hidden * sizeof(__bfloat16);
  const bool disjointIo =
      (tokens > 0) && (reinterpret_cast<uintptr_t>(source) <= reinterpret_cast<uintptr_t>(output)
                           ? (reinterpret_cast<uintptr_t>(output) - reinterpret_cast<uintptr_t>(source) >= inputBytes)
                           : (reinterpret_cast<uintptr_t>(source) - reinterpret_cast<uintptr_t>(output) >= inputBytes));
  const bool triggerNextQuantize = (input != nullptr) && (ids != nullptr) && disjointIo;
  if (tokens && !params.config.computeOnly) {
    cudaLaunchAttribute quantizeAttr[1]{};
    quantizeAttr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    quantizeAttr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t quantizeLaunch{};
    quantizeLaunch.gridDim = dim3((params.config.hidden / 32 + 31) / 32, std::min(tokens, 65535));
    quantizeLaunch.blockDim = dim3(128);
    quantizeLaunch.stream = stream;
    quantizeLaunch.attrs = quantizeAttr;
    quantizeLaunch.numAttrs = triggerNextQuantize ? 1 : 0;
    if (params.config.activationDtype == ActivationDtype::Fp8Static) {
      MSCCLPP_CUDATHROW(cudaLaunchKernelEx(&quantizeLaunch, quantizeInputStaticKernel, source,
                                           at<uint8_t>(params.local, params.symmetric.quantizedInput),
                                           params.config.activationScale, tokens, params.config.hidden));
    } else {
      const bool packed = usePackedRoutes(params.config);
      const bool fast = params.config.mxfp8QuantFastMath;
      auto quantizeKernel = fast ? quantizeInputKernel<true> : quantizeInputKernel<false>;
      if (packed)
        quantizeKernel = fast ? quantizeInputKernel<true, W4PackedPolicy> : quantizeInputKernel<false, W4PackedPolicy>;
      auto* scales = packed ? nullptr : at<uint8_t>(params.local, params.symmetric.quantizedInputScale);
      MSCCLPP_CUDATHROW(cudaLaunchKernelEx(
          &quantizeLaunch, quantizeKernel, source, at<uint8_t>(params.local, params.symmetric.quantizedInput), scales,
          tokens, params.config.hidden, scores ? scores : at<float>(params.local, params.symmetric.topkWeights)));
    }
  }
  std::array<cudaLaunchAttribute, 4> launchAttributes{};
  int numAttrs = 0;
  launchAttributes[numAttrs].id = cudaLaunchAttributeClusterDimension;
  launchAttributes[numAttrs].val.clusterDim = {static_cast<unsigned int>(W4ClusterSize), 1, 1};
  ++numAttrs;
  launchAttributes[numAttrs].id = cudaLaunchAttributeCooperative;
  launchAttributes[numAttrs].val.cooperative = 1;
  ++numAttrs;
  if constexpr (W4SpreadClusterScheduling) {
    launchAttributes[numAttrs].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    launchAttributes[numAttrs].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
    ++numAttrs;
  }
  if (tokens > 0 && !params.config.computeOnly) {
    launchAttributes[numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    launchAttributes[numAttrs].val.programmaticStreamSerializationAllowed = 1;
    ++numAttrs;
  }
  cudaLaunchConfig_t launch{};
  launch.gridDim = dim3(plan->ctas);
  launch.blockDim = dim3(W4A8Parameters::ThreadCount);
  launch.dynamicSmemBytes = plan->sharedBytes;
  launch.stream = stream;
  launch.attrs = launchAttributes.data();
  launch.numAttrs = numAttrs;
  MSCCLPP_CUDATHROW(cudaLaunchKernelEx(
      &launch, w4a8KernelEntry(params.config, capture == cudaStreamCaptureStatusActive), params, tokens,
      static_cast<__bfloat16*>(output), kernelEntrySignal, directInput, directInputScales, ids, scores));
  if (params.config.weightDtype == WeightDtype::Mxfp4 && params.config.activationDtype == ActivationDtype::Mxfp8 &&
      !useBulkReduceCombine(params.config)) {
    launchStandaloneCombine<W4PackedPolicy, W4StripePolicy>(params.config, params.local, params.symmetric, plan->ctas,
                                                            ids, scores, tokens, output, stream, triggerNextQuantize);
  }
}
#endif

#if MSCCLPP_MEGAMOE_COMPILE_W8
template <int LocalMode>
void launchW8A16Mode(const std::shared_ptr<KernelPlan>& plan, const int32_t* ids, const float* scores, int tokens,
                     void* output, cudaStream_t stream, uint32_t* kernelEntrySignal = nullptr,
                     const void* input = nullptr) {
  if (!plan) throw std::invalid_argument("MegaMoE kernel plan is null");
  int device;
  MSCCLPP_CUDATHROW(cudaGetDevice(&device));
  if (device != plan->device) throw std::invalid_argument("MegaMoE must launch on the device owning its workspace");
  using Parameters = std::conditional_t<LocalMode != 0, W8A16LocalParameters, W8A16Parameters>;
  auto& params = std::get<Parameters>(plan->params);
  if (tokens < 0 || tokens > params.config.maxTokens || (tokens && !output))
    throw std::invalid_argument("MegaMoE token count or output pointer is invalid");
  if constexpr (LocalMode != 0) {
#if MSCCLPP_MEGAMOE_COMPILE_W8_LOCAL
    if (tokens) {
      const size_t nTokenTiles = (tokens + Parameters::Tiles::N - 1) / Parameters::Tiles::N;
      MSCCLPP_CUDATHROW(
          cudaMemsetAsync(params.workspace.hiddenReadyFlags, 0, nTokenTiles * ReadyFlagStride * sizeof(int), stream));
    }
    std::array<cudaLaunchAttribute, 2> launchAttributes{};
    auto launch = makeLaunchConfig(plan->ctas, Parameters::ThreadCount, plan->sharedBytes, stream, launchAttributes,
                                   Parameters::Tiles::ClusterSize);
    MSCCLPP_CUDATHROW(cudaLaunchKernelEx(&launch, w8a16KernelEntry<LocalMode>(params.config), params, tokens,
                                         static_cast<__bfloat16*>(output), kernelEntrySignal, input, ids, scores));
#else
    throw std::invalid_argument("MegaMoE W8A16 JIT module supports routed experts only");
#endif
  } else {
    cudaStreamCaptureStatus capture;
    MSCCLPP_CUDATHROW(cudaStreamIsCapturing(stream, &capture));
    const bool useStandaloneCombine =
        tokens > 0 && !params.config.computeOnly &&
        !(!params.config.combineRouteWeights && params.config.worldSize == 1 && params.config.topK == 1);
    std::array<cudaLaunchAttribute, 4> launchAttributes{};
    int numAttrs = 0;
    launchAttributes[numAttrs].id = cudaLaunchAttributeClusterDimension;
    launchAttributes[numAttrs].val.clusterDim = {static_cast<unsigned int>(Parameters::Tiles::ClusterSize), 1, 1};
    ++numAttrs;
    launchAttributes[numAttrs].id = cudaLaunchAttributeCooperative;
    launchAttributes[numAttrs].val.cooperative = 1;
    ++numAttrs;
    if constexpr (W8SpreadClusterScheduling) {
      launchAttributes[numAttrs].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
      launchAttributes[numAttrs].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
      ++numAttrs;
    }
    if (useStandaloneCombine) {
      launchAttributes[numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      launchAttributes[numAttrs].val.programmaticStreamSerializationAllowed = 1;
      ++numAttrs;
    }
    cudaLaunchConfig_t launch{};
    launch.gridDim = dim3(plan->ctas);
    launch.blockDim = dim3(Parameters::ThreadCount);
    launch.dynamicSmemBytes = plan->sharedBytes;
    launch.stream = stream;
    launch.attrs = launchAttributes.data();
    launch.numAttrs = numAttrs;
    MSCCLPP_CUDATHROW(
        cudaLaunchKernelEx(&launch, w8a16KernelEntry<0>(params.config, capture == cudaStreamCaptureStatusActive),
                           params, tokens, static_cast<__bfloat16*>(output), kernelEntrySignal, input, ids, scores));
    if (useStandaloneCombine) {
      const size_t outputBytes = size_t(tokens) * params.config.hidden * sizeof(__bfloat16);
      const size_t routingBytes = size_t(tokens) * params.config.topK * sizeof(int32_t);
      auto disjoint = [](const void* a, size_t aBytes, const void* b, size_t bBytes) {
        if (!a || !b || !aBytes || !bBytes) return true;
        auto ap = reinterpret_cast<uintptr_t>(a);
        auto bp = reinterpret_cast<uintptr_t>(b);
        return ap <= bp ? (bp - ap >= aBytes) : (ap - bp >= bBytes);
      };
      const bool triggerNext =
          disjoint(ids, routingBytes, output, outputBytes) && disjoint(scores, routingBytes, output, outputBytes);
      launchStandaloneCombine<false>(params.config, params.local, params.symmetric, plan->ctas, ids, scores, tokens,
                                     output, stream, triggerNext);
    }
  }
}

void launchW8A16(const std::shared_ptr<KernelPlan>& plan, const int32_t* ids, const float* scores, int tokens,
                 void* output, cudaStream_t stream, uint32_t* kernelEntrySignal, const void* input) {
  if (plan && plan->localExpert) {
    launchW8A16Mode<1>(plan, ids, scores, tokens, output, stream, kernelEntrySignal, input);
    return;
  }
  launchW8A16Mode<0>(plan, ids, scores, tokens, output, stream, kernelEntrySignal, input);
}

#if MSCCLPP_MEGAMOE_COMPILE_W8_LOCAL
void launchSharedExpert(const std::shared_ptr<KernelPlan>& plan, int tokens, void* output, cudaStream_t stream) {
  if (!plan || !plan->localExpert) throw std::invalid_argument("Shared forward requires a single local W8A16 expert");
  launchW8A16Mode<2>(plan, nullptr, nullptr, tokens, output, stream);
}
#endif
#endif

}  // namespace mscclpp::megamoe
