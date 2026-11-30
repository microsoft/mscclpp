// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_HAL_TCGEN05_CUH_
#define MSCCLPP_EXT_MEGAMOE_HAL_TCGEN05_CUH_

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cstdint>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/tensor.hpp>

#include "hal/arch.cuh"

namespace MSCCLPP_MEGAMOE_KERNEL_NAMESPACE::hal {

using ClusterBarrier = cutlass::arch::ClusterBarrier;
using ReservedBarrier = cutlass::arch::ReservedNamedBarriers;

inline constexpr ReservedBarrier EpilogueBarrierId = ReservedBarrier::EpilogueBarrier;
inline constexpr ReservedBarrier TransformBarrierId = ReservedBarrier::TransformBarrier;

template <int ClusterSize>
using TmemAllocator = cute::conditional_t<ClusterSize == 1, cute::TMEM::Allocator1Sm, cute::TMEM::Allocator2Sm>;

MSCCLPP_DEVICE_INLINE void clusterSync() { cute::cluster_sync(); }

MSCCLPP_DEVICE_INLINE dim3 blockIdInCluster() { return cute::block_id_in_cluster(); }

MSCCLPP_DEVICE_INLINE bool electOneSync() { return cute::elect_one_sync(); }

MSCCLPP_DEVICE_INLINE void fenceBarrierInit() { cutlass::arch::fence_barrier_init(); }

MSCCLPP_DEVICE_INLINE void fenceAsyncShared() { cutlass::arch::fence_view_async_shared(); }

MSCCLPP_DEVICE_INLINE void fenceTmemLoad() { cutlass::arch::fence_view_async_tmem_load(); }

MSCCLPP_DEVICE_INLINE void fenceTmemStore() { cutlass::arch::fence_view_async_tmem_store(); }

template <uint32_t RegCount>
MSCCLPP_DEVICE_INLINE void regAlloc() {
  cutlass::arch::warpgroup_reg_alloc<RegCount>();
}

template <uint32_t RegCount>
MSCCLPP_DEVICE_INLINE void regDealloc() {
  cutlass::arch::warpgroup_reg_dealloc<RegCount>();
}

template <class BarrierId>
MSCCLPP_DEVICE_INLINE void namedBarrierSync(int numThreads, BarrierId barrierId) {
  cutlass::arch::NamedBarrier::sync(numThreads, barrierId);
}

template <class BarrierId>
MSCCLPP_DEVICE_INLINE void namedBarrierArrive(int numThreads, BarrierId barrierId) {
  cutlass::arch::NamedBarrier::arrive(numThreads, barrierId);
}

template <class BarrierPtr>
MSCCLPP_DEVICE_INLINE uint32_t testClusterBarrierWait(BarrierPtr barrier, uint32_t phase, uint32_t pred) {
  return cutlass::arch::ClusterBarrier::test_wait(barrier, phase, pred);
}

template <class BarrierPtr>
MSCCLPP_DEVICE_INLINE void arriveAndExpectTx(BarrierPtr barrier, uint32_t txBytes) {
  cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(barrier, txBytes);
}

template <int Stages, class FullBarrier, class EmptyBarrier>
MSCCLPP_DEVICE_INLINE void initBarrierArrayPairAligned(FullBarrier& fullBarriers, EmptyBarrier& emptyBarriers,
                                                       int producerCount, int consumerCount) {
  cutlass::arch::detail::initialize_barrier_array_pair_aligned<FullBarrier, EmptyBarrier, Stages>(
      fullBarriers, emptyBarriers, producerCount, consumerCount);
}

template <class TiledMma>
MSCCLPP_DEVICE_INLINE void setMmaRuntimeN(TiledMma& tiledMma, int validRows) {
  tiledMma.idesc_.n_dim_ = ((validRows + 15) / 16 * 16) >> 3;
}

template <class TiledMma>
MSCCLPP_DEVICE_INLINE void resetMmaAccumulate(TiledMma& tiledMma) {
  tiledMma.accumulate_ = cute::UMMA::ScaleOut::Zero;
}

template <class TiledMma>
MSCCLPP_DEVICE_INLINE void enableMmaAccumulate(TiledMma& tiledMma) {
  tiledMma.accumulate_ = cute::UMMA::ScaleOut::One;
}

template <class TiledMma>
MSCCLPP_DEVICE_INLINE uint32_t makeW8A16MmaInstrDesc(const TiledMma& tiledMma) {
  return uint32_t(cute::UMMA::make_runtime_instr_desc<>(tiledMma.idesc_) >> 32);
}

template <class TiledMma>
MSCCLPP_DEVICE_INLINE uint32_t makeW4A8MmaInstrDesc(const TiledMma& tiledMma, uint32_t scaleA, uint32_t scaleB) {
  return uint32_t(cute::UMMA::make_runtime_instr_desc_block_scaled<>(tiledMma.idesc_, scaleA, scaleB) >> 32);
}

template <class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void issueMmaW8A16(uint32_t destination, uint32_t weightAddress, uint64_t activationDescriptor,
                                         uint32_t instruction, uint32_t accumulate) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %4, 0;"
      "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3,"
      "{%5,%5,%5,%5,%5,%5,%5,%5}, p; }"
      :
      : "r"(destination), "r"(weightAddress), "l"(activationDescriptor), "r"(instruction), "r"(accumulate),
        "r"(uint32_t(0)));
}

template <int ClusterSize, class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void issueMmaW4A8BlockScaled(uint32_t destination, uint64_t descriptorA, uint64_t descriptorB,
                                                   uint32_t instruction, uint32_t scaleA, uint32_t scaleB,
                                                   uint32_t accumulate) {
  static_assert(ClusterSize == 1 || ClusterSize == 2);
  if constexpr (ClusterSize == 1) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %6, 0;"
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p; }"
        :
        : "r"(destination), "l"(descriptorA), "l"(descriptorB), "r"(instruction), "r"(scaleA), "r"(scaleB),
          "r"(accumulate));
  } else {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %6, 0;"
        "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p; }"
        :
        : "r"(destination), "l"(descriptorA), "l"(descriptorB), "r"(instruction), "r"(scaleA), "r"(scaleB),
          "r"(accumulate));
  }
}

template <int CtaTileM, int ChunkTokens, int ReadTokens, class Arch = ActiveArch, class Matrix>
MSCCLPP_DEVICE_INLINE auto loadFc1Accumulators(const Matrix& matrix, int tokenOffset, int readerGroup, int readerThread,
                                               int validRows) {
  using namespace cute;
  auto acc = local_tile(matrix, make_shape(Int<CtaTileM>{}, Int<ReadTokens>{}),
                        make_coord(0, tokenOffset / ReadTokens + readerGroup));
  auto copyOp = make_tmem_copy(SM100_TMEM_LOAD_32dp32b8x{}, acc);
  auto threadCopy = copyOp.get_slice(readerThread);
  auto source = threadCopy.partition_S(acc);
  auto identity = make_identity_tensor(make_shape(Int<CtaTileM>{}, Int<ChunkTokens>{}));
  auto readIdentity = local_tile(identity, make_shape(Int<CtaTileM>{}, Int<ReadTokens>{}), make_coord(0, readerGroup));
  auto coordinates = threadCopy.partition_D(readIdentity);
  auto values = make_tensor<float>(shape(coordinates));
  if (readerGroup * ReadTokens < validRows) copy(copyOp, source, values);
  fenceTmemLoad();
  return values;
}

// 16-datapath TMEM loads return stmatrix fragments: for each 8-column group, thread t receives lanes t/4 and
// t/4 + 8 at columns 2(t%4) and 2(t%4) + 1.
template <int Groups, class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void loadFc2Accumulators(uint32_t address, uint32_t (&data)[4 * Groups]) {
  using namespace cute;
  if constexpr (Groups == 4) {
    SM100_TMEM_LOAD_16dp256b4x::copy(address, data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
                                     data[8], data[9], data[10], data[11], data[12], data[13], data[14], data[15]);
  } else if constexpr (Groups == 2) {
    SM100_TMEM_LOAD_16dp256b2x::copy(address, data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7]);
  } else {
    static_assert(Groups == 1);
    SM100_TMEM_LOAD_16dp256b1x::copy(address, data[0], data[1], data[2], data[3]);
  }
}

template <class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void storeMatrixTileTranspose(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                                    void* dstShared16B) {
  cute::SM90_U16x8_STSM_T::copy(w0, w1, w2, w3, *reinterpret_cast<cute::uint128_t*>(dstShared16B));
}

}  // namespace MSCCLPP_MEGAMOE_KERNEL_NAMESPACE::hal

#endif  // MSCCLPP_EXT_MEGAMOE_HAL_TCGEN05_CUH_
