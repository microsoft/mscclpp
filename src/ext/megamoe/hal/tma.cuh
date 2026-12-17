// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_HAL_TMA_CUH_
#define MSCCLPP_EXT_MEGAMOE_HAL_TMA_CUH_

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cassert>
#include <cstdint>
#include <mscclpp/device.hpp>
#include <scal/cuda/sm100/host.hpp>
#include <scal/cuda/sm100/tma.hpp>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "hal/arch.cuh"

namespace mscclpp::megamoe::hal {

enum class TmaCacheHint : uint64_t {
  EvictNormal = scal::cuda::sm100::kTmaL2EvictNormal,
  EvictFirst = scal::cuda::sm100::kTmaL2EvictFirst,
  EvictLast = scal::cuda::sm100::kTmaL2EvictLast,
};

struct TmaTile3 {
  int offsetBytes;
  int32_t c0, c1, c2;
};

struct TmaTile4 {
  int offsetBytes;
  int32_t c0, c1, c2, c3;
};

template <unsigned Rank>
CUtensorMap encodeTensorMap(const void* input, CUtensorMapDataType format, const cuuint64_t (&extent)[Rank],
                            const cuuint64_t (&strideBytes)[Rank - 1], const cuuint32_t (&box)[Rank],
                            CUtensorMapSwizzle swizzle, cuuint64_t planeBytes, int contiguousPlanes,
                            CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  static_assert(Rank == 3 || Rank == 4);
  assert((reinterpret_cast<uintptr_t>(input) & 15) == 0);
  for (auto d : extent) assert(d > 0 && d <= (1ull << 32));
  for (auto d : strideBytes) assert(d % 16 == 0 && d < (1ull << 40));
  CUtensorMap map{};
  const cudaError_t err = scal::cuda::sm100::tmap_encode_host<static_cast<int>(Rank)>(
      &map, const_cast<void*>(input), format, extent, strideBytes, box, swizzle, l2Promotion);
  if (err != cudaSuccess) {
    throw std::runtime_error("MegaMoE TMA descriptor initialization failed (rank=" + std::to_string(Rank) +
                             ", format=" + std::to_string(int(format)) + ", box=" + std::to_string(box[0]) + "x" +
                             std::to_string(box[1]) + ", cudaError=" + std::string(cudaGetErrorName(err)) + ")");
  }
  // Disable hardware prefetch hint bit on short contiguous tensors (< 128 KB).
  constexpr cuuint64_t PrefixBytes = 128 * 1024;
  if (planeBytes < PrefixBytes && planeBytes * contiguousPlanes < PrefixBytes) map.opaque[1] &= ~(1ull << 21);
  return map;
}

// A/B use K-major rows. Only weights advance across experts.
template <int ElementBits, bool Weight, int CtaRows>
CUtensorMap makeDataMap(const void* input, int rows, int width, int experts,
                        CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  static_assert(ElementBits == 4 || ElementBits == 8 || ElementBits == 16);
  static_assert(CtaRows >= 1 && CtaRows <= 256);
  constexpr auto format = ElementBits == 4   ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B
                          : ElementBits == 8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8
                                             : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  const cuuint64_t extent[] = {cuuint64_t(width), cuuint64_t(rows), cuuint64_t(experts)};
  const cuuint64_t rowBytes = cuuint64_t(width) * ElementBits / 8;
  const cuuint64_t planeBytes = rowBytes * rows;
  const cuuint64_t stride[] = {rowBytes, Weight ? planeBytes : 0};
  // W4 expands each FP4 nibble to one byte in SMEM; its box is 128 elements like E4M3.
  constexpr cuuint32_t box[] = {ElementBits == 16 ? 64u : 128u, uint32_t(CtaRows), 1u};
  return encodeTensorMap(input, format, extent, stride, box, CU_TENSOR_MAP_SWIZZLE_128B, planeBytes,
                         Weight ? experts : 1, l2Promotion);
}

template <int ElementBytes, int ClusterSize, int SubtileRows>
CUtensorMap makeActivationSubtileMap(const void* input, int rows, int width, int experts,
                                     CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  static_assert(ElementBytes == 1 || ElementBytes == 2);
  static_assert(ClusterSize == 1 || ClusterSize == 2);
  static_assert(SubtileRows >= 32 && SubtileRows <= 256 && SubtileRows % 32 == 0);
  return makeDataMap<ElementBytes * 8, false, SubtileRows / ClusterSize>(input, rows, width, experts, l2Promotion);
}

// W4 stores 512 bytes for each 128-row by 128-K block, K blocks first. The descriptor groups these as UINT16 pairs;
// the first box spans at most 256 pairs. For NumRowAtoms == 2 (TileN in {192, 256}), C2 splits one row-atom per CTA
// with multicast, while C1 loads both row-atoms in one 4D box.
template <int TileK, int ClusterSize, bool Weight, int NumRowAtoms = 1>
CUtensorMap makeW4ScaleMap(const void* input, int rows, int width, int experts,
                           CUtensorMapL2promotion l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  static_assert(NumRowAtoms == 1 || (!Weight && NumRowAtoms == 2));
  assert(rows % 128 == 0 && width % 128 == 0);
  const cuuint64_t rowBlocks = rows / 128;
  const cuuint64_t kBlocks = width / 128;
  const cuuint64_t planeBytes = rowBlocks * kBlocks * 512;
  if constexpr (NumRowAtoms == 2) {
    constexpr cuuint32_t tileKBlocks = uint32_t(TileK / 128);
    const cuuint64_t extent[] = {256, kBlocks, rowBlocks, cuuint64_t(experts)};
    const cuuint64_t stride[] = {512, kBlocks * 512, 0};
    constexpr cuuint32_t box[] = {256u, tileKBlocks, ClusterSize == 1 ? 2u : 1u, 1u};
    return encodeTensorMap(input, CU_TENSOR_MAP_DATA_TYPE_UINT16, extent, stride, box, CU_TENSOR_MAP_SWIZZLE_NONE,
                           planeBytes, 1, l2Promotion);
  } else {
    constexpr int blocksPerCta = TileK / 128 / (Weight ? 1 : ClusterSize);
    constexpr bool KFirst = TileK > 128;
    const cuuint64_t extent[] = {256, KFirst ? kBlocks : rowBlocks, KFirst ? rowBlocks : kBlocks, cuuint64_t(experts)};
    const cuuint64_t stride[] = {KFirst ? 512 : kBlocks * 512, KFirst ? kBlocks * 512 : 512, Weight ? planeBytes : 0};
    constexpr cuuint32_t box[] = {TileK == 128 && !Weight ? 256u / ClusterSize : 256u,
                                  blocksPerCta > 0 ? uint32_t(blocksPerCta) : 1u, 1u, 1u};
    return encodeTensorMap(input, CU_TENSOR_MAP_DATA_TYPE_UINT16, extent, stride, box, CU_TENSOR_MAP_SWIZZLE_NONE,
                           planeBytes, Weight ? experts : 1, l2Promotion);
  }
}

// Data maps are (K, row, expert). A 128-byte K box occupies consecutive per-CTA rows; the box's extent is 64 elements
// only for BF16.
template <int TileK, int CtaRows, int BoxK = 128>
__host__ __device__ constexpr TmaTile3 dataTmaTile(int stage, int box, int row, int kTile, int expert) {
  static_assert(BoxK == 128 || BoxK == 64);
  return {(stage * (TileK / BoxK) + box) * CtaRows * 128, kTile * TileK + box * BoxK, row, expert};
}

template <int TileK, int ClusterSize, bool Weight, int TileN = 128>
__host__ __device__ constexpr TmaTile4 w4ScaleTmaTile(int stage, int cta, int tile, int kTile, int expert) {
  constexpr int Blocks = TileK / 128;
  constexpr int NumRowAtoms = Weight ? 1 : ((TileN + 127) / 128);
  constexpr int StageBytes = 512 * NumRowAtoms * Blocks;
  if constexpr (NumRowAtoms == 2) {
    const int startRowBlock = (tile * TileN) / 128;
    const int rowAtom = ClusterSize == 2 ? cta : 0;
    const int offset = stage * StageBytes + rowAtom * (Blocks * 512);
    return {offset, 0, kTile * Blocks, startRowBlock + rowAtom, expert};
  } else {
    const int rowBlock = Weight ? tile * ClusterSize + cta : tile;
    // For SFB in C2, both CTAs write disjoint halves of the stage and multicast both halves.
    const int slice = Weight ? 0 : cta;
    const int offset = stage * StageBytes + slice * (StageBytes / ClusterSize);
    if constexpr (TileK == 128)
      return {offset, slice * (256 / ClusterSize), rowBlock, kTile, expert};
    else
      return {offset, 0, kTile * Blocks + slice * (Blocks / ClusterSize), rowBlock, expert};
  }
}

template <int TileN, int ClusterSize>
__host__ __device__ constexpr int activationTmaRow(int tile, int cta, int validRows) {
  return tile * TileN + cta * (((validRows + 15) / 16) * 16) / ClusterSize;
}

#if defined(__CUDACC__)

MSCCLPP_DEVICE_INLINE void prefetchTmaDescriptor(const CUtensorMap* desc) { scal::cuda::sm100::tma_prefetch(desc); }

template <int Group, bool Multicast = false, class Tile>
MSCCLPP_DEVICE_INLINE void issueTma(const CUtensorMap* desc, const uint64_t* barrier, void* smem, Tile tile,
                                    TmaCacheHint hint, uint16_t mask = 0) {
  static_assert(Group == 1 || Group == 2);
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(static_cast<uint8_t*>(smem) + tile.offsetBytes));
  const uint32_t mbar = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
  const uint64_t cache = static_cast<uint64_t>(hint);
  if constexpr (std::is_same_v<Tile, TmaTile3>) {
    static_assert(!Multicast);
    scal::cuda::sm100::tma_load_3d<Group>(dst, desc, mbar, tile.c0, tile.c1, tile.c2, cache);
  } else {
    static_assert(std::is_same_v<Tile, TmaTile4> && (!Multicast || Group == 2));
    if constexpr (Multicast) {
      scal::cuda::sm100::tma_load_4d<Group, true>(dst, desc, mbar, tile.c0, tile.c1, tile.c2, tile.c3, cache, mask);
    } else {
      scal::cuda::sm100::tma_load_4d<Group, false>(dst, desc, mbar, tile.c0, tile.c1, tile.c2, tile.c3, cache);
    }
  }
}

MSCCLPP_DEVICE_INLINE void issueBulkLoad1D(const uint64_t* barrier, void* smem, int offsetBytes, const void* globalSrc,
                                           uint32_t bytes, TmaCacheHint hint) {
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(static_cast<uint8_t*>(smem) + offsetBytes));
  const uint32_t mbar = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
  const uint64_t src = reinterpret_cast<uint64_t>(globalSrc);
  const uint64_t cache = static_cast<uint64_t>(hint);
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
      :
      : "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(cache)
      : "memory");
}

#endif  // defined(__CUDACC__)

}  // namespace mscclpp::megamoe::hal

#endif  // MSCCLPP_EXT_MEGAMOE_HAL_TMA_CUH_
