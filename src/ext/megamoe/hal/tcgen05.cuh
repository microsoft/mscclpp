// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_HAL_TCGEN05_CUH_
#define MSCCLPP_EXT_MEGAMOE_HAL_TCGEN05_CUH_

#include <cstdint>
#include <mscclpp/device.hpp>
#include <scal/cuda/sm100/sync.hpp>
#include <scal/cuda/sm100/tmem.hpp>
#include <scal/cuda/sm100/umma.hpp>

#include "hal/arch.cuh"

namespace mscclpp::megamoe::hal {

using ClusterBarrier = uint64_t;

// Hardware named-barrier IDs.
inline constexpr uint32_t EpilogueBarrierId = 1u;
inline constexpr uint32_t TransformBarrierId = 3u;
inline constexpr uint32_t FirstUserBarrierId = 8u;

template <int TileN = 128>
__host__ __device__ constexpr uint32_t accumulatorStage(uint32_t base, int stage) {
  return base + uint32_t(TileN * stage);
}

#if defined(__CUDACC__)

MSCCLPP_DEVICE_INLINE void clusterSync() { scal::cuda::sm100::cluster_sync(); }

MSCCLPP_DEVICE_INLINE dim3 blockIdInCluster() {
  return {scal::cuda::sm100::cluster_id_x(), scal::cuda::sm100::cluster_id_y(), scal::cuda::sm100::cluster_id_z()};
}

MSCCLPP_DEVICE_INLINE bool electOneSync() { return scal::cuda::sm100::warp_elect(); }

MSCCLPP_DEVICE_INLINE void fenceBarrierInit() { scal::cuda::sm100::fence_mbar_init_cluster(); }

MSCCLPP_DEVICE_INLINE void fenceTmemLoad() {
  scal::cuda::sm100::tmem_wait_load();
  scal::cuda::sm100::umma_fence_before_sync();
}

template <uint32_t RegCount>
MSCCLPP_DEVICE_INLINE void regAlloc() {
#if !defined(CUDA_CTA_RECONFIG_ACTIVATED) || CUDA_CTA_RECONFIG_ACTIVATED
  scal::cuda::sm100::reg_inc_wg<RegCount>();
#endif
}

template <uint32_t RegCount>
MSCCLPP_DEVICE_INLINE void regDealloc() {
#if !defined(CUDA_CTA_RECONFIG_ACTIVATED) || CUDA_CTA_RECONFIG_ACTIVATED
  scal::cuda::sm100::reg_dec_wg<RegCount>();
#endif
}

MSCCLPP_DEVICE_INLINE void namedBarrierSync(int numThreads, uint32_t barrierId) {
  scal::cuda::sm100::bar_sync_cta(barrierId, static_cast<uint32_t>(numThreads));
}

MSCCLPP_DEVICE_INLINE void namedBarrierArrive(int numThreads, uint32_t barrierId) {
  scal::cuda::sm100::bar_arrive_cta(barrierId, static_cast<uint32_t>(numThreads));
}

MSCCLPP_DEVICE_INLINE uint32_t testClusterBarrierWait(const uint64_t* barrier, uint32_t phase, uint32_t pred = 1u) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
  return scal::cuda::sm100::mbar_test_wait_parity_cta(addr, phase, pred) ? 1u : 0u;
}

MSCCLPP_DEVICE_INLINE void arriveAndExpectTx(const uint64_t* barrier, uint32_t txBytes) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
  scal::cuda::sm100::mbar_arrive_tx_cta(addr, txBytes);
}

template <int ClusterSize>
struct TmemAllocator {
  static_assert(ClusterSize == 1 || ClusterSize == 2);

  MSCCLPP_DEVICE_INLINE void allocate(int columns, uint32_t* dst) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    scal::cuda::sm100::tmem_alloc<ClusterSize>(addr, static_cast<uint32_t>(columns));
  }

  MSCCLPP_DEVICE_INLINE void free(uint32_t tmem, int columns) {
    scal::cuda::sm100::umma_fence_after_sync();
    scal::cuda::sm100::tmem_dealloc<ClusterSize>(tmem, static_cast<uint32_t>(columns));
  }

  MSCCLPP_DEVICE_INLINE void release_allocation_lock() { scal::cuda::sm100::tmem_relinquish<ClusterSize>(); }
};

template <class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void issueMmaF16(uint32_t destination, uint32_t weightAddress, uint64_t activationDescriptor,
                                       uint32_t instruction, uint32_t accumulate) {
  scal::cuda::sm100::umma_mma_bf16_ts<2>(destination, weightAddress, activationDescriptor, instruction, accumulate);
}

template <int ClusterSize, class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void issueMmaBlockScaled(uint32_t destination, uint64_t descriptorA, uint64_t descriptorB,
                                               uint32_t instruction, uint32_t scaleA, uint32_t scaleB,
                                               uint32_t accumulate) {
  static_assert(ClusterSize == 1 || ClusterSize == 2);
  scal::cuda::sm100::umma_mma_mxfp4_mxfp8<ClusterSize>(destination, descriptorA, descriptorB, instruction, scaleA,
                                                       scaleB, accumulate);
}

template <int ClusterSize, class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void copyScaleAtomToTmem(uint32_t tmemAddress, uint64_t smemDescriptor) {
  static_assert(ClusterSize == 1 || ClusterSize == 2);
  scal::cuda::sm100::utccp_cp_32x128b<ClusterSize>(tmemAddress, smemDescriptor);
}

template <int ReadTokens, class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void loadFc1Accumulators(uint32_t address, uint32_t (&values)[ReadTokens]) {
  static_assert(ReadTokens == 8 || ReadTokens == 16 || ReadTokens == 32);
#pragma unroll
  for (int token = 0; token < ReadTokens; token += 8) {
    uint32_t chunk[8];
    scal::cuda::sm100::tmem_load_32x32b<8>(address + uint32_t(token), chunk);
#pragma unroll
    for (int i = 0; i < 8; ++i) values[token + i] = chunk[i];
  }
}

// 16-datapath TMEM loads return stmatrix fragments: for each 8-column group, thread t receives lanes t/4 and
// t/4 + 8 at columns 2(t%4) and 2(t%4) + 1.
template <int Groups, class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void loadFc2Accumulators(uint32_t address, uint32_t (&data)[4 * Groups]) {
  static_assert(Groups == 1 || Groups == 2 || Groups == 4);
  scal::cuda::sm100::tmem_load_16x256b<Groups>(address, data);
}

template <class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void storeMatrixTileTranspose(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                                    void* dstShared16B) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dstShared16B));
  scal::cuda::sm100::stmatrix_store_x4_trans_b16(addr, w0, w1, w2, w3);
}

#endif  // defined(__CUDACC__)

}  // namespace mscclpp::megamoe::hal

#endif  // MSCCLPP_EXT_MEGAMOE_HAL_TCGEN05_CUH_
