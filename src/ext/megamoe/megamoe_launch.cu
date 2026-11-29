// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <mscclpp/gpu_utils.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <variant>

#include "megamoe_device.cuh"
#include "megamoe_kernel.hpp"
#include "megamoe_math.cuh"
#include "megamoe_quantization.cuh"

namespace MSCCLPP_MEGAMOE_KERNEL_NAMESPACE {
namespace detail {

constexpr bool isLocalExpert(const NativeConfig& c) {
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

Workspace localWorkspaceLayout(const NativeConfig& c, void* base, size_t& bytes) {
  Workspace w{};
  bytes = 0;
  constexpr size_t LocalTileN = 128;
  const size_t rows = aligned(c.maxTokens, LocalTileN);
  if (rows > size_t(std::numeric_limits<int>::max()) ||
      (rows + LocalTileN - 1) / LocalTileN *
              ((2 * size_t(c.intermediate) + W4TileM - 1) / W4TileM + (size_t(c.hidden) + W4TileM - 1) / W4TileM) >
          size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("MegaMoE local workspace exceeds 32-bit tile indexing");
  w.hiddenReady = at<int>(base, appendRegion(bytes, rows / LocalTileN * W4ReadyCounterStride * sizeof(int)));
  w.quantizedHidden = at<uint8_t>(base, appendRegion(bytes, rows * c.intermediate * sizeof(__bfloat16)));
  w.poolRows = int(rows);
  bytes = aligned(bytes);
  return w;
}

Workspace routedWorkspaceLayout(const NativeConfig& c, void* base, size_t& bytes) {
  Workspace w{};
  bytes = 0;
  const bool isW4 = c.weightDtype == WeightDtype::Mxfp4;
  const size_t tileN = isW4 ? W4TileN : 128;
  const size_t tokenStride = isW4 ? W4TokenStride : 128;
  constexpr size_t ScaleAtomRows = 128;
  const size_t rowsAlign = isW4 ? std::lcm(tileN, ScaleAtomRows) : tileN;
  const size_t elemBytes = isW4 ? sizeof(uint8_t) : sizeof(__bfloat16);
  const size_t experts = c.numExperts / c.worldSize;
  const size_t routes = size_t(c.worldSize) * c.maxTokens * c.topK;
  const int inputChunks =
      isW4 ? w4InputChunks<W4A8CollectiveTypes>(c.hidden) : w4InputChunks<W8A16CollectiveTypesT<false>>(c.hidden);
  const size_t rows = aligned(routes + experts * (tileN - 1), rowsAlign);
  const size_t activationRows = rows / tileN * tokenStride;
  if (activationRows > size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("MegaMoE activation workspace exceeds 32-bit row indexing");
  if (rows > size_t(std::numeric_limits<int>::max()) ||
      (rows + tileN - 1) / tileN *
              ((2 * size_t(c.intermediate) + W4TileM - 1) / W4TileM + (size_t(c.hidden) + W4TileM - 1) / W4TileM) >
          size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("MegaMoE routing workspace exceeds 32-bit tile indexing");

  w.control = at<Control>(base, appendRegion(bytes, sizeof(Control)));
  w.counts = at<int>(base, appendRegion(bytes, experts * sizeof(int)));
  w.starts = at<int>(base, appendRegion(bytes, experts * sizeof(int)));
  w.cursors = at<int>(base, appendRegion(bytes, experts * sizeof(int)));
  w.inputReady = at<int>(base, appendRegion(bytes, rows / tileN * W4ReadyCounterStride * sizeof(int)));
  w.hiddenReady = at<int>(base, appendRegion(bytes, rows / tileN * W4ReadyCounterStride * sizeof(int)));
  if (inputChunks > 1)
    w.inputChunkReady =
        at<int>(base, appendRegion(bytes, rows / tileN * (inputChunks - 1) * W4ReadyCounterStride * sizeof(int)));
  w.routes = at<Route>(base, appendRegion(bytes, rows * sizeof(Route)));
  w.tokenTiles = at<TokenTile>(base, appendRegion(bytes, rows / tileN * sizeof(TokenTile)));
  w.quantizedInput = at<uint8_t>(base, appendRegion(bytes, activationRows * c.hidden * elemBytes));
  if (isW4) w.inputScale = at<uint8_t>(base, appendRegion(bytes, blockScaleBytes(activationRows, c.hidden)));
  w.quantizedHidden = at<uint8_t>(base, appendRegion(bytes, activationRows * c.intermediate * elemBytes));
  if (isW4) w.hiddenScale = at<uint8_t>(base, appendRegion(bytes, blockScaleBytes(activationRows, c.intermediate)));
  w.poolRows = int(rows);
  bytes = aligned(bytes);
  return w;
}

Workspace workspaceLayout(const NativeConfig& c, void* base, size_t& bytes) {
  return isLocalExpert(c) ? localWorkspaceLayout(c, base, bytes) : routedWorkspaceLayout(c, base, bytes);
}

MSCCLPP_DEVICE_INLINE int canonicalFc1Row(int row, int intermediate) {
  return row / 32 * 16 + row % 16 + (row % 32 >= 16 ? intermediate : 0);
}

template <int ValuesPerByte>
MSCCLPP_DEVICE_INLINE void packWeightValues(const NativeConfig& c, const PackedWeights& src, const PackedWeights& dst,
                                            size_t idx, size_t stride) {
  int experts = c.numExperts / c.worldSize;
  int fc1RowBytes = c.hidden / ValuesPerByte;
  size_t fc1Size = size_t(experts) * 2 * c.intermediate * fc1RowBytes;
  size_t fc2Size = size_t(experts) * c.hidden * (c.intermediate / ValuesPerByte);
  for (size_t i = idx; i < fc1Size; i += stride) {
    int k = i % fc1RowBytes;
    size_t row = i / fc1RowBytes;
    int m = row % (2 * c.intermediate);
    int canonical = canonicalFc1Row(m, c.intermediate);
    dst.fc1[i] = src.fc1[(row / (2 * c.intermediate) * 2 * c.intermediate + canonical) * fc1RowBytes + k];
  }
  for (size_t i = idx; i < fc2Size; i += stride) dst.fc2[i] = src.fc2[i];
}

__global__ void packWeightsKernel(NativeConfig c, PackedWeights src, PackedWeights dst) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = size_t(gridDim.x) * blockDim.x;
  int experts = c.numExperts / c.worldSize;
  size_t fc1Size = size_t(experts) * 2 * c.intermediate * c.hidden;
  size_t fc2Size = size_t(experts) * c.hidden * c.intermediate;
  packWeightValues<1>(c, src, dst, idx, stride);
  for (size_t i = idx; i < fc1Size / 32; i += stride) {
    int m = i % (2 * c.intermediate);
    int k = i / (2 * c.intermediate) % (c.hidden / 32);
    size_t expert = i / (size_t(2) * c.intermediate * (c.hidden / 32));
    int canonical = canonicalFc1Row(m, c.intermediate);
    dst.fc1Scale[i] = src.fc1Scale[(expert * 2 * c.intermediate + canonical) * (c.hidden / 32) + k];
  }
  for (size_t i = idx; i < fc2Size / 32; i += stride) {
    int m = i % c.hidden;
    int k = i / c.hidden % (c.intermediate / 32);
    size_t expert = i / (size_t(c.hidden) * (c.intermediate / 32));
    dst.fc2Scale[i] = src.fc2Scale[(expert * c.hidden + m) * (c.intermediate / 32) + k];
  }
}

template <class Types>
using W4ScaleLayout = typename Types::Mainloop::LayoutSFA;

template <class Types>
__global__ void packW4A8WeightsKernel(NativeConfig c, PackedWeights src, PackedWeights dst,
                                      W4ScaleLayout<Types> fc1ScaleLayout, W4ScaleLayout<Types> fc2ScaleLayout) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = size_t(gridDim.x) * blockDim.x;
  int experts = c.numExperts / c.worldSize;
  size_t fc1Rows = size_t(experts) * 2 * c.intermediate;
  size_t fc2Rows = size_t(experts) * c.hidden;
  packWeightValues<2>(c, src, dst, idx, stride);
  size_t fc1Scales = fc1Rows * (c.hidden / 32);
  for (size_t i = idx; i < fc1Scales; i += stride) {
    int k = i % (c.hidden / 32);
    size_t row = i / (c.hidden / 32);
    int m = row % (2 * c.intermediate);
    int expert = row / (2 * c.intermediate);
    int canonical = canonicalFc1Row(m, c.intermediate);
    size_t destination = fc1ScaleLayout(cute::make_coord(m, k * 32, expert));
    dst.fc1Scale[destination] = src.fc1Scale[(size_t(expert) * 2 * c.intermediate + canonical) * (c.hidden / 32) + k];
  }
  size_t fc2Scales = fc2Rows * (c.intermediate / 32);
  for (size_t i = idx; i < fc2Scales; i += stride) {
    int k = i % (c.intermediate / 32);
    size_t row = i / (c.intermediate / 32);
    int m = row % c.hidden;
    int expert = row / c.hidden;
    size_t destination = fc2ScaleLayout(cute::make_coord(m, k * 32, expert));
    dst.fc2Scale[destination] = src.fc2Scale[i];
  }
}

__global__ void quantizeInputKernel(const __bfloat16* input, uint8_t* quantizedInput, uint8_t* quantizedInputScale,
                                    int tokens, int hidden) {
  constexpr int ValuesPerThread = 8;
  constexpr int ThreadsPerBlockScale = 4;
  constexpr int BlockScalesPerCta = 128 / ThreadsPerBlockScale;
  int group = threadIdx.x / ThreadsPerBlockScale;
  int lane = threadIdx.x % ThreadsPerBlockScale;
  int block = blockIdx.x * BlockScalesPerCta + group;
  int blocks = hidden / 32;
  if (block >= blocks) return;
  const size_t scaleStride = w4SourceScaleStride(hidden);
  for (int token = blockIdx.y; token < tokens; token += gridDim.y) {
    auto values = input + size_t(token) * hidden + block * 32 + lane * ValuesPerThread;
    int4 packed = *reinterpret_cast<const int4*>(values);
    mscclpp::bf16x8 packedValues = mscclpp::bit_cast<mscclpp::bf16x8>(packed);
    mscclpp::f32x8 decoded = mscclpp::to<mscclpp::f32x8>(packedValues);

    float maximum = warpSubgroupMaxAbs<ThreadsPerBlockScale>(decoded);
    uint8_t scale = quantizeE8M0Scale(maximum);
    auto quantized = quantizeE4M3(decoded, inverseE8M0Scale(scale));
    auto output = quantizedInput + size_t(token) * hidden + block * 32 + lane * ValuesPerThread;
    *reinterpret_cast<uint2*>(output) = quantized.storage;
    if (lane == 0) quantizedInputScale[size_t(token) * scaleStride + block] = scale;
  }
}

__global__ void quantizeInputStaticKernel(const __bfloat16* input, uint8_t* quantizedInput, float staticScale,
                                          int tokens, int hidden) {
  constexpr int ValuesPerThread = 8;
  int col = (blockIdx.x * blockDim.x + threadIdx.x) * ValuesPerThread;
  if (col >= hidden) return;
  float invScale = staticScale != 0.0f ? (1.0f / staticScale) : 0.0f;
  for (int token = blockIdx.y; token < tokens; token += gridDim.y) {
    auto values = input + size_t(token) * hidden + col;
    int4 packed = *reinterpret_cast<const int4*>(values);
    mscclpp::bf16x8 packedValues = mscclpp::bit_cast<mscclpp::bf16x8>(packed);
    mscclpp::f32x8 decoded = mscclpp::to<mscclpp::f32x8>(packedValues);
    auto quantized = quantizeE4M3(decoded, invScale);
    auto output = quantizedInput + size_t(token) * hidden + col;
    *reinterpret_cast<uint2*>(output) = quantized.storage;
  }
}

template <int Hidden, int Slots, int Threads = 1024, bool TriggerNext = false>
__global__ __launch_bounds__(Threads,
                             1024 / Threads) void combineSlotsStandaloneKernel(const uint4* __restrict__ partial,
                                                                               const int32_t* __restrict__ routeIds,
                                                                               __bfloat16* __restrict__ output,
                                                                               int tokens, int hidden) {
  constexpr int Elements = mscclpp::bf16x8::Size;
  constexpr int WarpsPerCta = Threads / WARP_SIZE;
  static_assert((Threads == 512 || Threads == 1024) && Slots == 14 && (Hidden == 0 || Hidden % Elements == 0));
  const int vectors = (Hidden > 0 ? Hidden : hidden) / Elements;
  const int tokenTasks = (vectors + WARP_SIZE - 1) / WARP_SIZE;
  const int tasks = tokens * tokenTasks;
  const int lane = threadIdx.x % WARP_SIZE;
  const int warps = int(gridDim.x) * WarpsPerCta;
  int task = (int(threadIdx.x) / WARP_SIZE) * int(gridDim.x) + int(blockIdx.x);
  auto loadMask = [&](int t) -> uint32_t {
    int id = (t < tasks && lane < Slots) ? routeIds[(t / tokenTasks) * Slots + lane] : -1;
    return __ballot_sync(0xffffffff, id >= 0);
  };
  uint32_t nextMask = (task < tasks) ? loadMask(task) : 0u;
  cudaGridDependencySynchronize();
  if constexpr (TriggerNext) {
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
  }
  if (task >= tasks) return;
  const bool aligned = (reinterpret_cast<uintptr_t>(output) & 15) == 0;
  for (; task < tasks; task += warps) {
    const int token = task / tokenTasks;
    const int first = (task % tokenTasks) * WARP_SIZE + lane;
    const uint32_t routedMask = nextMask;
    nextMask = loadMask(task + warps);
    const bool validVec = (Hidden > 0 && (Hidden / Elements) % WARP_SIZE == 0) || first < vectors;
    const uint4* source = partial + size_t(token * Slots) * vectors + first;
    mscclpp::f32x8 sum;
#pragma unroll
    for (int element = 0; element < Elements; ++element) sum.data[element] = 0.0f;
    if constexpr (Hidden > 0) {
      mscclpp::bf16x8 values[Slots];
#pragma unroll
      for (int slot = 0; slot < Slots; ++slot) {
        values[slot].storage = make_uint4(0, 0, 0, 0);
        if (((routedMask & (1u << slot)) != 0) && validVec) values[slot].storage = __ldcg(source + slot * vectors);
      }
#pragma unroll
      for (int slot = 0; slot < Slots; ++slot) {
        auto partialValues = mscclpp::to<mscclpp::f32x8>(values[slot]);
#pragma unroll
        for (int element = 0; element < Elements; ++element) sum.data[element] += partialValues.data[element];
      }
    } else {
      constexpr int HalfSlots = Slots / 2;
      for (int base = 0; base < Slots; base += HalfSlots) {
        mscclpp::bf16x8 values[HalfSlots];
#pragma unroll
        for (int slot = 0; slot < HalfSlots; ++slot) {
          values[slot].storage = make_uint4(0, 0, 0, 0);
          if (((routedMask & (1u << (base + slot))) != 0) && validVec)
            values[slot].storage = __ldcg(source + size_t(base + slot) * vectors);
        }
#pragma unroll
        for (int slot = 0; slot < HalfSlots; ++slot) {
          auto partialValues = mscclpp::to<mscclpp::f32x8>(values[slot]);
#pragma unroll
          for (int element = 0; element < Elements; ++element) sum.data[element] += partialValues.data[element];
        }
      }
    }
    if (validVec) {
      auto outValues = mscclpp::to<mscclpp::bf16x8>(sum);
      __bfloat16* dst = output + (size_t(token) * vectors + first) * Elements;
      if (aligned) {
        *reinterpret_cast<uint4*>(dst) = outValues.storage;
      } else {
#pragma unroll
        for (int element = 0; element < Elements; ++element) dst[element] = outValues.data[element];
      }
    }
  }
}

template <bool CombineRouteWeights, bool TriggerNext = false>
__global__ __launch_bounds__(512, 2) void combineGeneralStandaloneKernel(const uint4* __restrict__ partial,
                                                                         const int32_t* __restrict__ routeIds,
                                                                         const float* __restrict__ routeWeights,
                                                                         __bfloat16* __restrict__ output, int tokens,
                                                                         int hidden, int topK) {
  constexpr int Elements = mscclpp::bf16x8::Size;
  constexpr int WarpsPerCta = 512 / WARP_SIZE;
  constexpr int CombineSlots = 8;
  const int vectors = hidden / Elements;
  const int tokenTasks = (vectors + WARP_SIZE - 1) / WARP_SIZE;
  const int tasks = tokens * tokenTasks;
  const int lane = threadIdx.x % WARP_SIZE;
  const int warps = int(gridDim.x) * WarpsPerCta;
  int task = (int(threadIdx.x) / WARP_SIZE) * int(gridDim.x) + int(blockIdx.x);
  auto loadMask = [&](int t, int base) -> uint32_t {
    int id = (t < tasks && lane < CombineSlots && base + lane < topK)
                 ? routeIds[size_t(t / tokenTasks) * topK + base + lane]
                 : -1;
    return __ballot_sync(0xffffffff, id >= 0);
  };
  uint32_t nextMask = (task < tasks) ? loadMask(task, 0) : 0u;
  cudaGridDependencySynchronize();
  if constexpr (TriggerNext) {
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
  }
  if (task >= tasks) return;
  const bool aligned = (reinterpret_cast<uintptr_t>(output) & 15) == 0;
  for (; task < tasks; task += warps) {
    const int token = task / tokenTasks;
    const int first = (task % tokenTasks) * WARP_SIZE + lane;
    const uint32_t firstBatchMask = nextMask;
    nextMask = loadMask(task + warps, 0);
    const bool validVec = first < vectors;
    mscclpp::f32x8 sum;
#pragma unroll
    for (int element = 0; element < Elements; ++element) sum.data[element] = 0.0f;
    for (int base = 0; base < topK; base += CombineSlots) {
      const uint32_t routedMask = (base == 0) ? firstBatchMask : loadMask(task, base);
      const uint4* source = partial + size_t(token * topK + base) * vectors + first;
      mscclpp::bf16x8 values[CombineSlots];
#pragma unroll
      for (int slot = 0; slot < CombineSlots; ++slot) {
        values[slot].storage = make_uint4(0, 0, 0, 0);
        if (((routedMask & (1u << slot)) != 0) && validVec)
          values[slot].storage = __ldcg(source + size_t(slot) * vectors);
      }
#pragma unroll
      for (int slot = 0; slot < CombineSlots; ++slot) {
        const bool routed = (routedMask & (1u << slot)) != 0;
        const float slotWeight =
            (CombineRouteWeights && routed) ? routeWeights[size_t(token) * topK + base + slot] : 1.0f;
        auto partialValues = mscclpp::to<mscclpp::f32x8>(values[slot]);
#pragma unroll
        for (int element = 0; element < Elements; ++element) {
          sum.data[element] = CombineRouteWeights
                                  ? __fmaf_rn(partialValues.data[element], slotWeight, sum.data[element])
                                  : (sum.data[element] + partialValues.data[element]);
        }
      }
    }
    if (validVec) {
      auto outValues = mscclpp::to<mscclpp::bf16x8>(sum);
      __bfloat16* dst = output + (size_t(token) * vectors + first) * Elements;
      if (aligned) {
        *reinterpret_cast<uint4*>(dst) = outValues.storage;
      } else {
#pragma unroll
        for (int element = 0; element < Elements; ++element) dst[element] = outValues.data[element];
      }
    }
  }
}

template <class Types>
W4ScaleLayout<Types> makeW4ScaleLayout(int m, int n, int k, int experts, bool activation) {
  using namespace cute;
  ProblemShape shape{m, n, k, experts};
  if (!activation) return Types::ScaleConfig::tile_atom_to_shape_SFA(shape);
  auto layout = Types::ScaleConfig::tile_atom_to_shape_SFB(shape);
  return make_layout(cute::shape(layout), make_stride(get<0>(cute::stride(layout)), get<1>(cute::stride(layout)),
                                                      make_stride(_0{}, int32_t(0))));
}

template <class P>
P makeParameters(const NativeConfig& c, void* symmetric, const uint64_t* peers, void* workspace,
                 const PackedWeights& weights) {
  using namespace cute;
  using Mainloop = typename P::Collective::Mainloop;
  P p{};
  p.config = c;
  p.symmetric = getSymmetricLayout(c);
  p.local = symmetric;
  p.peers = peers;
  p.fc1TaskDivisor = cutlass::FastDivmod(2 * c.intermediate / P::Tiles::M);
  p.fc2TaskDivisor = cutlass::FastDivmod((c.hidden + P::Tiles::M - 1) / P::Tiles::M);
  size_t bytes;
  p.workspace = workspaceLayout(c, workspace, bytes);
  int experts = c.numExperts / c.worldSize;
  auto make = [&](int m, int k, int rows, uint8_t* weight, uint8_t* weightScale, void* input,
                  uint8_t* inputScale = nullptr) {
    ProblemShape shape{m, rows, k, experts};
    typename Mainloop::Arguments args{};
    args.ptr_A = reinterpret_cast<decltype(args.ptr_A)>(weight);
    args.dA = make_stride(int64_t(k), _1{}, int64_t(m) * k);
    args.ptr_B = reinterpret_cast<decltype(args.ptr_B)>(input);
    args.dB = make_stride(int64_t(k), _1{}, int64_t(0));
    if constexpr (P::WeightMxfp4) {
      args.ptr_SFA = reinterpret_cast<decltype(args.ptr_SFA)>(weightScale);
      args.layout_SFA = makeW4ScaleLayout<typename P::Collective>(m, rows, k, experts, false);
      args.ptr_SFB = reinterpret_cast<decltype(args.ptr_SFB)>(inputScale);
      args.layout_SFB = makeW4ScaleLayout<typename P::Collective>(m, rows, k, experts, true);
      const size_t actualSfaBytes = size_t(cosize(args.layout_SFA));
      const size_t actualSfbBytes = size_t(cosize(args.layout_SFB));
      const size_t expectedSfaBytes = size_t(m) * (k / 32) * experts;
      const size_t expectedSfbBytes = blockScaleBytes(rows, k);
      if (actualSfaBytes != expectedSfaBytes || actualSfbBytes != expectedSfbBytes)
        throw std::invalid_argument("MegaMoE W4A8 block-scale layout sizes are unsupported: SFA " +
                                    std::to_string(actualSfaBytes) + "/" + std::to_string(expectedSfaBytes) + ", SFB " +
                                    std::to_string(actualSfbBytes) + "/" + std::to_string(expectedSfbBytes));
    } else {
      args.ptr_S = reinterpret_cast<decltype(args.ptr_S)>(weightScale);
      args.layout_S = W8ScaleConfig::tile_atom_to_shape_scale(make_shape(m, k, experts));
    }
    if (!Mainloop::can_implement(shape, args))
      throw std::invalid_argument(P::WeightMxfp4 ? "MegaMoE W4A8 TMA input layout is unsupported"
                                                 : "MegaMoE TMA input layout is unsupported");
    return Mainloop::to_underlying_arguments(shape, args, nullptr);
  };
  if constexpr (P::WeightMxfp4) {
    const int activationRows = w4StorageRow<typename P::Tiles>(p.workspace.poolRows);
    p.fc1 = make(2 * c.intermediate, c.hidden, activationRows, weights.fc1, weights.fc1Scale,
                 p.workspace.quantizedInput, p.workspace.inputScale);
    p.fc2 = make(c.hidden, c.intermediate, activationRows, weights.fc2, weights.fc2Scale, p.workspace.quantizedHidden,
                 p.workspace.hiddenScale);
  } else {
    void* fc1Input = P::LocalExpert ? at<__bfloat16>(symmetric, p.symmetric.input)
                                    : reinterpret_cast<void*>(p.workspace.quantizedInput);
    p.fc1 = make(2 * c.intermediate, c.hidden, p.workspace.poolRows, weights.fc1, weights.fc1Scale, fc1Input);
    p.fc2 = make(c.hidden, c.intermediate, p.workspace.poolRows, weights.fc2, weights.fc2Scale,
                 p.workspace.quantizedHidden);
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

}  // namespace detail

struct KernelPlan {
  std::variant<detail::W4A8Parameters, detail::W8A16Parameters, detail::W8A16LocalParameters> params;
  int ctas;
  int device;
  size_t sharedBytes = 0;
  bool localExpert = false;
};

void validateNativeConfig(const NativeConfig& c) {
  if (c.worldSize < 1 || c.worldSize > 72 || c.rank < 0 || c.rank >= c.worldSize)
    throw std::invalid_argument("MegaMoE requires 1 <= worldSize <= 72 and rank in [0, worldSize)");
  if (c.weightDtype != WeightDtype::Mxfp4 && c.weightDtype != WeightDtype::Mxfp8)
    throw std::invalid_argument("MegaMoE weightDtype must be Mxfp4 or Mxfp8");
  if (c.maxTokens < 1 || c.hidden < 4096 || c.intermediate < 128 || c.hidden % 128 || c.intermediate % 128)
    throw std::invalid_argument("MegaMoE requires positive capacity, hidden >= 4096, and H/I divisible by 128");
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
  if (size_t(c.worldSize) * c.maxTokens * c.topK > size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("MegaMoE routing capacity exceeds 32-bit indexing");
  if (!detail::isLocalExpert(c)) {
    const size_t maxScratchInts = c.weightDtype == WeightDtype::Mxfp4
                                      ? sizeof(detail::W4A8SharedStorage::routing) / sizeof(int)
                                      : sizeof(detail::W8A16Parameters::SharedStorage::routing) / sizeof(int);
    if (detail::routingScratchHeaderInts(c.numExperts / c.worldSize, c.worldSize) > maxScratchInts)
      throw std::invalid_argument("MegaMoE local experts exceed the specialization's routing scratch");
  }
  if (c.weightDtype == WeightDtype::Mxfp4) {
    (void)detail::w4a8KernelEntry(c);
  } else {
#if !defined(MSCCLPP_MEGAMOE_JIT_MODULE) || !MSCCLPP_MEGAMOE_JIT_MODULE
    (void)detail::w8a16KernelEntry<0>(c);
#endif
  }
}

SymmetricLayout getSymmetricLayout(const NativeConfig& c) {
  validateNativeConfig(c);
  SymmetricLayout layout{};
  const size_t rankMultiplier = c.computeOnly ? size_t(c.worldSize) : 1;
  const size_t inputTokens =
      detail::isLocalExpert(c) ? detail::aligned(c.maxTokens, detail::LocalTokenAlignment) : size_t(c.maxTokens);
  layout.input = detail::appendRegion(layout.bytes, rankMultiplier * inputTokens * c.hidden * sizeof(__bfloat16));
  layout.topkIds = detail::appendRegion(layout.bytes, rankMultiplier * size_t(c.maxTokens) * c.topK * sizeof(int));
  layout.topkWeights =
      detail::appendRegion(layout.bytes, rankMultiplier * size_t(c.maxTokens) * c.topK * sizeof(float));
  const size_t partialElemBytes =
      c.activationDtype == ActivationDtype::Fp8Static ? sizeof(uint8_t) : sizeof(__bfloat16);
  layout.partialOutput = detail::appendRegion(layout.bytes, size_t(c.maxTokens) * c.topK * c.hidden * partialElemBytes);
  layout.epoch = detail::appendRegion(layout.bytes, sizeof(uint64_t));
  layout.peerSignals = detail::appendRegion(layout.bytes, size_t(c.worldSize) * sizeof(uint64_t));
  layout.expectedPeerSignals = detail::appendRegion(layout.bytes, size_t(c.worldSize) * sizeof(uint64_t));
  layout.tokenCount = detail::appendRegion(layout.bytes, size_t(c.worldSize) * sizeof(mscclpp::LL8Packet));
  if (!detail::isLocalExpert(c)) {
    layout.routingHeaders = detail::appendRegion(
        layout.bytes, size_t(c.worldSize) * detail::routeChunks(c.maxTokens * c.topK) * sizeof(mscclpp::LL8Packet));
    layout.routingPackets =
        detail::appendRegion(layout.bytes, size_t(c.worldSize) * c.maxTokens * c.topK * sizeof(mscclpp::LL8Packet));
  }
  if (c.weightDtype == WeightDtype::Mxfp4) {
    layout.quantizedInput = detail::appendRegion(layout.bytes, rankMultiplier * size_t(c.maxTokens) * c.hidden);
    layout.quantizedInputScale = detail::appendRegion(
        layout.bytes, rankMultiplier * size_t(c.maxTokens) * detail::w4SourceScaleStride(c.hidden));
  }
  layout.bytes = detail::aligned(layout.bytes);
  return layout;
}

size_t getPrivateWorkspaceBytes(const NativeConfig& c) {
  validateNativeConfig(c);
  size_t bytes;
  detail::workspaceLayout(c, nullptr, bytes);
  return bytes;
}

void packNativeWeights(const NativeConfig& c, const PackedWeights& source, const PackedWeights& destination,
                       cudaStream_t stream) {
  validateNativeConfig(c);
  if (!source.fc1 || !source.fc1Scale || !source.fc2 || !source.fc2Scale || !destination.fc1 || !destination.fc1Scale ||
      !destination.fc2 || !destination.fc2Scale)
    throw std::invalid_argument("MegaMoE weight buffers must be non-null");
  if (c.weightDtype == WeightDtype::Mxfp4) {
    int experts = c.numExperts / c.worldSize;
    auto fc1ScaleLayout =
        detail::makeW4ScaleLayout<detail::W4A8CollectiveTypes>(2 * c.intermediate, 1, c.hidden, experts, false);
    auto fc2ScaleLayout =
        detail::makeW4ScaleLayout<detail::W4A8CollectiveTypes>(c.hidden, 1, c.intermediate, experts, false);
    if (size_t(cute::cosize(fc1ScaleLayout)) != size_t(experts) * 2 * c.intermediate * (c.hidden / 32) ||
        size_t(cute::cosize(fc2ScaleLayout)) != size_t(experts) * c.hidden * (c.intermediate / 32))
      throw std::invalid_argument("MegaMoE W4A8 weight-scale layout size is unsupported");
    detail::packW4A8WeightsKernel<detail::W4A8CollectiveTypes>
        <<<256, 256, 0, stream>>>(c, source, destination, fc1ScaleLayout, fc2ScaleLayout);
    MSCCLPP_CUDATHROW(cudaGetLastError());
    return;
  }
  detail::packWeightsKernel<<<256, 256, 0, stream>>>(c, source, destination);
  MSCCLPP_CUDATHROW(cudaGetLastError());
}

KernelResources preflightKernel(const NativeConfig& c) {
  validateNativeConfig(c);
  KernelResources resources{};
  MSCCLPP_CUDATHROW(cudaGetDevice(&resources.device));
  cudaDeviceProp properties{};
  MSCCLPP_CUDATHROW(cudaGetDeviceProperties(&properties, resources.device));
  if (properties.major != 10 || (properties.minor != 0 && properties.minor != 3 && properties.minor != 7))
    throw std::invalid_argument("Native MegaMoE currently requires an SM100-family GPU");
  const int clusterSize = c.weightDtype == WeightDtype::Mxfp4 ? detail::W4ClusterSize : 2;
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
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(resources.sharedBytes)));
    std::array<cudaLaunchAttribute, 2> launchAttributes{};
    auto launch = detail::makeLaunchConfig(resources.ctas, threads, resources.sharedBytes, nullptr, launchAttributes,
                                           clusterSize);
    int clusters = 0;
    MSCCLPP_CUDATHROW(cudaOccupancyMaxActiveClusters(&clusters, kernel, &launch));
    resources.ctas = std::min(resources.ctas, clusters * clusterSize);
    if (resources.ctas < clusterSize) throw std::runtime_error(name + " cannot keep the selected cluster resident");
  };
  if (c.weightDtype == WeightDtype::Mxfp4) {
    configure(detail::w4a8KernelEntry(c), detail::W4A8Parameters::ThreadCount, detail::EntryRegisters,
              sizeof(detail::W4A8SharedStorage));
    configure(detail::w4a8KernelEntry(c, true), detail::W4A8Parameters::ThreadCount, detail::EntryRegisters,
              sizeof(detail::W4A8SharedStorage));
    return resources;
  }
#if !defined(MSCCLPP_MEGAMOE_JIT_MODULE) || !MSCCLPP_MEGAMOE_JIT_MODULE
  if (detail::isLocalExpert(c)) {
    configure(detail::w8a16KernelEntry<1>(c), detail::W8A16LocalParameters::ThreadCount, detail::LocalEntryRegisters,
              sizeof(detail::W8A16LocalParameters::SharedStorage));
    configure(detail::w8a16KernelEntry<2>(c), detail::W8A16LocalParameters::ThreadCount, detail::LocalEntryRegisters,
              sizeof(detail::W8A16LocalParameters::SharedStorage));
  } else {
    configure(detail::w8a16KernelEntry<0>(c), detail::W8A16Parameters::ThreadCount, detail::EntryRegisters,
              sizeof(detail::W8A16Parameters::SharedStorage));
  }
#endif
  return resources;
}

std::shared_ptr<KernelPlan> createKernelPlan(const NativeConfig& c, void* symmetric, const uint64_t* peers,
                                             void* workspace, const PackedWeights& weights) {
  if (!symmetric || !peers || !workspace || !weights.fc1 || !weights.fc1Scale || !weights.fc2 || !weights.fc2Scale)
    throw std::invalid_argument("MegaMoE plan requires live workspaces, peer addresses, and packed weights");
  const auto resources = preflightKernel(c);
  auto plan = std::make_shared<KernelPlan>();
  plan->device = resources.device;
  plan->ctas = resources.ctas;
  plan->sharedBytes = resources.sharedBytes;
  plan->localExpert = detail::isLocalExpert(c);
  if (c.weightDtype == WeightDtype::Mxfp4) {
    plan->params = detail::makeParameters<detail::W4A8Parameters>(c, symmetric, peers, workspace, weights);
  } else if (plan->localExpert) {
    plan->params = detail::makeParameters<detail::W8A16LocalParameters>(c, symmetric, peers, workspace, weights);
  } else {
    plan->params = detail::makeParameters<detail::W8A16Parameters>(c, symmetric, peers, workspace, weights);
  }
  return plan;
}

int kernelPlanCtaCount(const KernelPlan& plan) { return plan.ctas; }
size_t kernelPlanSharedBytes(const KernelPlan& plan) { return plan.sharedBytes; }

void launchStandaloneCombine(const NativeConfig& config, void* local, const SymmetricLayout& symmetric, int planCtas,
                             const int32_t* ids, const float* scores, int tokens, void* output, cudaStream_t stream,
                             bool triggerNext) {
  if (tokens <= 0 || config.computeOnly || (!config.combineRouteWeights && config.worldSize == 1 && config.topK == 1)) {
    return;
  }
  const int vectors = config.hidden / mscclpp::bf16x8::Size;
  const int tokenTasks = (vectors + WARP_SIZE - 1) / WARP_SIZE;
  const auto* partial = reinterpret_cast<const uint4*>(detail::at<__bfloat16>(local, symmetric.partialOutput));
  const int32_t* routeIds = ids ? ids : detail::at<int32_t>(local, symmetric.topkIds);
  auto* outBf16 = static_cast<__bfloat16*>(output);
  cudaLaunchAttribute combineAttr[1]{};
  combineAttr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  combineAttr[0].val.programmaticStreamSerializationAllowed = 1;
  if (!config.combineRouteWeights && config.topK == 14) {
    auto launchSlots14 = [&]<int Threads, bool TriggerNext>() {
      constexpr int WarpsPerCta = Threads / WARP_SIZE;
      const int combineCtas = std::min(planCtas, std::max(1, (tokens * tokenTasks + WarpsPerCta - 1) / WarpsPerCta));
      cudaLaunchConfig_t combineLaunch{};
      combineLaunch.gridDim = dim3(combineCtas);
      combineLaunch.blockDim = dim3(Threads);
      combineLaunch.stream = stream;
      combineLaunch.attrs = combineAttr;
      combineLaunch.numAttrs = 1;
      switch (config.hidden) {
        case 4096:
          MSCCLPP_CUDATHROW(cudaLaunchKernelEx(&combineLaunch,
                                               detail::combineSlotsStandaloneKernel<4096, 14, Threads, TriggerNext>,
                                               partial, routeIds, outBf16, tokens, config.hidden));
          break;
        case 5120:
          MSCCLPP_CUDATHROW(cudaLaunchKernelEx(&combineLaunch,
                                               detail::combineSlotsStandaloneKernel<5120, 14, Threads, TriggerNext>,
                                               partial, routeIds, outBf16, tokens, config.hidden));
          break;
        case 8192:
          MSCCLPP_CUDATHROW(cudaLaunchKernelEx(&combineLaunch,
                                               detail::combineSlotsStandaloneKernel<8192, 14, Threads, TriggerNext>,
                                               partial, routeIds, outBf16, tokens, config.hidden));
          break;
        case 9216:
          MSCCLPP_CUDATHROW(cudaLaunchKernelEx(&combineLaunch,
                                               detail::combineSlotsStandaloneKernel<9216, 14, Threads, TriggerNext>,
                                               partial, routeIds, outBf16, tokens, config.hidden));
          break;
        default:
          MSCCLPP_CUDATHROW(cudaLaunchKernelEx(&combineLaunch,
                                               detail::combineSlotsStandaloneKernel<0, 14, Threads, TriggerNext>,
                                               partial, routeIds, outBf16, tokens, config.hidden));
          break;
      }
    };
    if (tokens < 128) {
      if (triggerNext)
        launchSlots14.template operator()<512, true>();
      else
        launchSlots14.template operator()<512, false>();
    } else {
      if (triggerNext)
        launchSlots14.template operator()<1024, true>();
      else
        launchSlots14.template operator()<1024, false>();
    }
  } else {
    const int combineCtas = std::min(planCtas, std::max(1, (tokens * tokenTasks + 15) / 16));
    const float* routeWeights = scores ? scores : detail::at<float>(local, symmetric.topkWeights);
    cudaLaunchConfig_t combineLaunch{};
    combineLaunch.gridDim = dim3(combineCtas);
    combineLaunch.blockDim = dim3(512);
    combineLaunch.stream = stream;
    combineLaunch.attrs = combineAttr;
    combineLaunch.numAttrs = 1;
    auto launchGeneral = [&]<bool CombineRouteWeights, bool TriggerNext>() {
      MSCCLPP_CUDATHROW(
          cudaLaunchKernelEx(&combineLaunch, detail::combineGeneralStandaloneKernel<CombineRouteWeights, TriggerNext>,
                             partial, routeIds, routeWeights, outBf16, tokens, config.hidden, config.topK));
    };
    if (config.combineRouteWeights) {
      if (triggerNext)
        launchGeneral.template operator()<true, true>();
      else
        launchGeneral.template operator()<true, false>();
    } else {
      if (triggerNext)
        launchGeneral.template operator()<false, true>();
      else
        launchGeneral.template operator()<false, false>();
    }
  }
}

void launchNativeW4A8(const std::shared_ptr<KernelPlan>& plan, const void* input, const int32_t* ids,
                      const float* scores, int tokens, void* output, cudaStream_t stream, uint32_t* kernelEntrySignal,
                      const uint8_t* inputScales) {
  if (!plan) throw std::invalid_argument("MegaMoE kernel plan is null");
  int device;
  MSCCLPP_CUDATHROW(cudaGetDevice(&device));
  if (device != plan->device) throw std::invalid_argument("MegaMoE must launch on the device owning its workspace");
  auto& params = std::get<detail::W4A8Parameters>(plan->params);
  if (tokens < 0 || tokens > params.config.maxTokens || (tokens && !output))
    throw std::invalid_argument("MegaMoE token count or output pointer is invalid");
  cudaStreamCaptureStatus capture;
  MSCCLPP_CUDATHROW(cudaStreamIsCapturing(stream, &capture));
  const void* directInput = params.config.computeOnly ? input : nullptr;
  const uint8_t* directInputScales = params.config.computeOnly ? inputScales : nullptr;
  const auto* source =
      input ? static_cast<const __bfloat16*>(input) : detail::at<__bfloat16>(params.local, params.symmetric.input);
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
      MSCCLPP_CUDATHROW(cudaLaunchKernelEx(&quantizeLaunch, detail::quantizeInputStaticKernel, source,
                                           detail::at<uint8_t>(params.local, params.symmetric.quantizedInput),
                                           params.config.activationScale, tokens, params.config.hidden));
    } else {
      MSCCLPP_CUDATHROW(cudaLaunchKernelEx(&quantizeLaunch, detail::quantizeInputKernel, source,
                                           detail::at<uint8_t>(params.local, params.symmetric.quantizedInput),
                                           detail::at<uint8_t>(params.local, params.symmetric.quantizedInputScale),
                                           tokens, params.config.hidden));
    }
  }
  std::array<cudaLaunchAttribute, 4> launchAttributes{};
  int numAttrs = 0;
  launchAttributes[numAttrs].id = cudaLaunchAttributeClusterDimension;
  launchAttributes[numAttrs].val.clusterDim = {static_cast<unsigned int>(detail::W4ClusterSize), 1, 1};
  ++numAttrs;
  launchAttributes[numAttrs].id = cudaLaunchAttributeCooperative;
  launchAttributes[numAttrs].val.cooperative = 1;
  ++numAttrs;
  if constexpr (detail::W4SpreadClusterScheduling) {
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
  launch.blockDim = dim3(detail::W4A8Parameters::ThreadCount);
  launch.dynamicSmemBytes = plan->sharedBytes;
  launch.stream = stream;
  launch.attrs = launchAttributes.data();
  launch.numAttrs = numAttrs;
  MSCCLPP_CUDATHROW(cudaLaunchKernelEx(
      &launch, detail::w4a8KernelEntry(params.config, capture == cudaStreamCaptureStatusActive), params, tokens,
      static_cast<__bfloat16*>(output), kernelEntrySignal, directInput, directInputScales, ids, scores));
  if (params.config.weightDtype == WeightDtype::Mxfp4 && params.config.activationDtype == ActivationDtype::Mxfp8) {
    launchStandaloneCombine(params.config, params.local, params.symmetric, plan->ctas, ids, scores, tokens, output,
                            stream, triggerNextQuantize);
  }
}

#if !defined(MSCCLPP_MEGAMOE_JIT_MODULE) || !MSCCLPP_MEGAMOE_JIT_MODULE
template <int LocalMode>
void launchW8A16Mode(const std::shared_ptr<KernelPlan>& plan, const int32_t* ids, const float* scores, int tokens,
                     void* output, cudaStream_t stream, uint32_t* kernelEntrySignal = nullptr,
                     const void* input = nullptr) {
  if (!plan) throw std::invalid_argument("MegaMoE kernel plan is null");
  int device;
  MSCCLPP_CUDATHROW(cudaGetDevice(&device));
  if (device != plan->device) throw std::invalid_argument("MegaMoE must launch on the device owning its workspace");
  using Parameters = std::conditional_t<LocalMode != 0, detail::W8A16LocalParameters, detail::W8A16Parameters>;
  auto& params = std::get<Parameters>(plan->params);
  if (tokens < 0 || tokens > params.config.maxTokens || (tokens && !output))
    throw std::invalid_argument("MegaMoE token count or output pointer is invalid");
  if constexpr (LocalMode != 0) {
    if (tokens) {
      const size_t nTokenTiles = (tokens + Parameters::Tiles::N - 1) / Parameters::Tiles::N;
      MSCCLPP_CUDATHROW(cudaMemsetAsync(params.workspace.hiddenReady, 0,
                                        nTokenTiles * detail::W4ReadyCounterStride * sizeof(int), stream));
    }
    std::array<cudaLaunchAttribute, 2> launchAttributes{};
    auto launch = detail::makeLaunchConfig(plan->ctas, Parameters::ThreadCount, plan->sharedBytes, stream,
                                           launchAttributes, Parameters::Tiles::ClusterSize);
    MSCCLPP_CUDATHROW(cudaLaunchKernelEx(&launch, detail::w8a16KernelEntry<LocalMode>(params.config), params, tokens,
                                         static_cast<__bfloat16*>(output), kernelEntrySignal, input, ids, scores));
  } else {
    const bool useStandaloneCombine =
        tokens > 0 && !params.config.computeOnly &&
        !(!params.config.combineRouteWeights && params.config.worldSize == 1 && params.config.topK == 1);
    std::array<cudaLaunchAttribute, 3> launchAttributes{};
    launchAttributes[0].id = cudaLaunchAttributeClusterDimension;
    launchAttributes[0].val.clusterDim = {static_cast<unsigned int>(Parameters::Tiles::ClusterSize), 1, 1};
    launchAttributes[1].id = cudaLaunchAttributeCooperative;
    launchAttributes[1].val.cooperative = 1;
    launchAttributes[2].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    launchAttributes[2].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t launch{};
    launch.gridDim = dim3(plan->ctas);
    launch.blockDim = dim3(Parameters::ThreadCount);
    launch.dynamicSmemBytes = plan->sharedBytes;
    launch.stream = stream;
    launch.attrs = launchAttributes.data();
    launch.numAttrs = useStandaloneCombine ? 3 : 2;
    MSCCLPP_CUDATHROW(cudaLaunchKernelEx(&launch, detail::w8a16KernelEntry<0>(params.config), params, tokens,
                                         static_cast<__bfloat16*>(output), kernelEntrySignal, input, ids, scores));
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
      launchStandaloneCombine(params.config, params.local, params.symmetric, plan->ctas, ids, scores, tokens, output,
                              stream, triggerNext);
    }
  }
}

void launchNativeW8A16(const std::shared_ptr<KernelPlan>& plan, const int32_t* ids, const float* scores, int tokens,
                       void* output, cudaStream_t stream, uint32_t* kernelEntrySignal, const void* input) {
  if (plan && plan->localExpert) {
    launchW8A16Mode<1>(plan, ids, scores, tokens, output, stream, kernelEntrySignal, input);
    return;
  }
  launchW8A16Mode<0>(plan, ids, scores, tokens, output, stream, kernelEntrySignal, input);
}

void launchNativeSharedExpert(const std::shared_ptr<KernelPlan>& plan, int tokens, void* output, cudaStream_t stream) {
  if (!plan || !plan->localExpert) throw std::invalid_argument("Shared forward requires a single local W8A16 expert");
  launchW8A16Mode<2>(plan, nullptr, nullptr, tokens, output, stream);
}
#endif

}  // namespace MSCCLPP_MEGAMOE_KERNEL_NAMESPACE
