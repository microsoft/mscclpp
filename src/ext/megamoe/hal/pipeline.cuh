// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_HAL_PIPELINE_CUH_
#define MSCCLPP_EXT_MEGAMOE_HAL_PIPELINE_CUH_

#include <cassert>
#include <cstdint>
#include <mscclpp/device.hpp>
#include <scal/cuda/sm100/sync.hpp>

#include "hal/tcgen05.cuh"

namespace mscclpp::megamoe::hal {

// Consumer starts at (0, 0, 0); producerStartState starts in the opposite phase.
template <int Slots>
struct StageState {
  static_assert(Slots > 0);
  int stage = 0;
  uint32_t parity = 0;
  uint32_t completed = 0;

  __host__ __device__ constexpr int index() const { return stage; }
  __host__ __device__ constexpr uint32_t phase() const { return parity; }
  __host__ __device__ constexpr void operator++() {
    ++stage;
    ++completed;
    if (stage == Slots) {
      stage = 0;
      parity ^= 1u;
    }
  }
  __host__ __device__ constexpr StageState advanced(int steps) const {
    StageState state = *this;
    for (int i = 0; i < steps; ++i) ++state;
    return state;
  }
};

template <int Slots>
struct StageStorage {
  uint64_t fullBarrier[Slots];
  uint64_t emptyBarrier[Slots];
};

enum class StageRole { NonParticipant, Producer, Consumer };
enum class StageReady : uint32_t { WaitAgain = 0, WaitDone = 1 };

template <class Pipeline>
MSCCLPP_DEVICE_INLINE typename Pipeline::PipelineState producerStartState() {
  return {0, 1u, 0u};
}

// Adjacent MMA two-CTA group mask along cluster X.
__host__ __device__ constexpr uint16_t stagePairMask(uint32_t x) {
  const uint32_t first = x / 2 * 2;
  return uint16_t((1u << first) | (1u << (first + 1)));
}

#if defined(__CUDACC__)

MSCCLPP_DEVICE_INLINE int stageWarp() { return __shfl_sync(0xffffffff, threadIdx.x / WARP_SIZE, 0); }

MSCCLPP_DEVICE_INLINE void stageCheckRole(StageRole actual, StageRole expected) {
#ifndef NDEBUG
  if (actual != expected) asm volatile("brkpt;" ::);
#else
  (void)actual;
  (void)expected;
#endif
}

MSCCLPP_DEVICE_INLINE void stageInit(uint64_t* bar, uint32_t arrivals) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  scal::cuda::sm100::mbar_init_cta(addr, arrivals);
}

template <int Slots>
MSCCLPP_DEVICE_INLINE void stageInitPair(StageStorage<Slots>& storage, uint32_t producer, uint32_t consumer) {
  if (electOneSync()) {
#pragma unroll
    for (int i = 0; i < Slots; ++i) {
      stageInit(&storage.fullBarrier[i], producer);
      stageInit(&storage.emptyBarrier[i], consumer);
    }
  }
}

MSCCLPP_DEVICE_INLINE void stageWait(const uint64_t* bar, uint32_t phase) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  scal::cuda::sm100::mbar_wait_parity_cta(addr, phase);
}

MSCCLPP_DEVICE_INLINE bool stageTryWait(const uint64_t* bar, uint32_t phase) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  return scal::cuda::sm100::mbar_try_wait_parity_cta(addr, phase);
}

MSCCLPP_DEVICE_INLINE void stageArriveCta(const uint64_t* bar) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  scal::cuda::sm100::mbar_arrive_cta(addr);
}

MSCCLPP_DEVICE_INLINE void stageArriveLeader(const uint64_t* bar) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  scal::cuda::sm100::mbar_arrive_relaxed_cluster(addr, 0);
}

template <int ClusterSize>
MSCCLPP_DEVICE_INLINE void stageWaitRelaxed(const uint64_t* bar, uint32_t phase) {
  if constexpr (ClusterSize == 1) {
    stageWait(bar, phase);
  } else {
    static_assert(ClusterSize == 2);
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    scal::cuda::sm100::mbar_wait_parity_relaxed_cluster(addr, phase);
  }
}

template <int ClusterSize>
MSCCLPP_DEVICE_INLINE bool stageTryWaitRelaxed(const uint64_t* bar, uint32_t phase) {
  if constexpr (ClusterSize == 1) {
    return stageTryWait(bar, phase);
  } else {
    static_assert(ClusterSize == 2);
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    return scal::cuda::sm100::mbar_try_wait_parity_relaxed_cluster(addr, phase);
  }
}

// The forwarding lane waits for the local readers; it is not itself a local arrival.
MSCCLPP_DEVICE_INLINE void stageArriveCluster(const uint64_t* bar, uint32_t phase, bool forward) {
  if (!forward) {
    stageArriveCta(bar);
    return;
  }
  stageWait(bar, phase);
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  scal::cuda::sm100::mbar_arrive_release_cluster(addr, 0);
}

// The leader must acquire every CTA's reads before overwriting a shared stage.
template <int ClusterSize>
MSCCLPP_DEVICE_INLINE void stageWaitCluster(const uint64_t* bar, uint32_t phase) {
  if constexpr (ClusterSize == 1) {
    stageWait(bar, phase);
  } else {
    static_assert(ClusterSize == 2);
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    scal::cuda::sm100::mbar_wait_parity_cluster(addr, phase);
  }
}

template <int ClusterSize>
MSCCLPP_DEVICE_INLINE void stageStoreAndSignal(uint4* dst, uint4 value, const uint64_t* fullBarrier, uint32_t cta) {
  if constexpr (ClusterSize == 1) {
    *dst = value;
    stageArriveCta(fullBarrier);
  } else {
    static_assert(ClusterSize == 2);
    const uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(fullBarrier));
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    scal::cuda::sm100::mbar_arrive_tx_peer(bar, cta, sizeof(value), 1u);
    asm volatile(
        "{\n\t"
        ".reg .b32 remote_dst, remote_bar;\n\t"
        "mapa.shared::cluster.u32 remote_dst, %0, %2;\n\t"
        "mapa.shared::cluster.u32 remote_bar, %1, %2;\n\t"
        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [remote_dst], {%3,%4,%5,%6}, "
        "[remote_bar];\n\t"
        "}" ::"r"(addr),
        "r"(bar), "r"(cta), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w)
        : "memory");
  }
}

template <int ClusterSize>
MSCCLPP_DEVICE_INLINE void stageCommit(const uint64_t* bar, uint16_t mask) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  if (electOneSync()) {
    if constexpr (ClusterSize == 2) {
      scal::cuda::sm100::umma_commit<2, true>(addr, mask);
    } else {
      static_assert(ClusterSize == 1);
      scal::cuda::sm100::umma_commit<1>(addr);
    }
  }
}

// MMA producer waits for EMPTY and commits FULL; epilogue lanes wait for FULL and release EMPTY to leader CTA.
template <int Slots, int ClusterSize>
struct AccumulatorPipeline {
  static_assert(Slots >= 1 && Slots <= 3);
  static_assert(ClusterSize == 1 || ClusterSize == 2);
  static constexpr int Stages = Slots;
  using PipelineState = StageState<Slots>;
  using ThreadCategory = StageRole;
  using SharedStorage = StageStorage<Slots>;

  struct Params {
    ThreadCategory role = ThreadCategory::NonParticipant;
    uint32_t producerArvCount = 1;
    uint32_t consumerArvCount = 1;
    int initializingWarp = 0;
  };

  MSCCLPP_DEVICE_INLINE AccumulatorPipeline(SharedStorage& storage, Params params)
      : params_(params), full_(storage.fullBarrier), empty_(storage.emptyBarrier) {
    if (stageWarp() == params.initializingWarp) {
      assert(params.producerArvCount > 0 && params.consumerArvCount > 0);
      stageInitPair(storage, params.producerArvCount, params.consumerArvCount);
    }
    fenceBarrierInit();
  }

  __host__ __device__ static constexpr uint32_t consumerArrivals(uint32_t epilogueWarps) {
    return ClusterSize * epilogueWarps * WARP_SIZE;
  }

  __host__ __device__ static constexpr uint16_t peerMask(uint32_t x) {
    if constexpr (ClusterSize == 2)
      return stagePairMask(x);
    else
      return uint16_t(1u << x);
  }

  MSCCLPP_DEVICE_INLINE void initMasks(dim3 block = blockIdInCluster()) {
    if (params_.role == ThreadCategory::Producer) mask_ = peerMask(block.x);
  }

  MSCCLPP_DEVICE_INLINE void producerAcquire(PipelineState state) {
    stageCheckRole(params_.role, ThreadCategory::Producer);
    stageWaitRelaxed<ClusterSize>(&empty_[state.index()], state.phase());
    scal::cuda::sm100::umma_fence_after_sync();
  }

  MSCCLPP_DEVICE_INLINE void producerCommit(PipelineState state) {
    stageCheckRole(params_.role, ThreadCategory::Producer);
    stageCommit<ClusterSize>(&full_[state.index()], mask_);
  }

  MSCCLPP_DEVICE_INLINE void producerTail(PipelineState state) {
    for (int count = 0; count < Slots; ++count) {
      producerAcquire(state);
      ++state;
    }
  }

  MSCCLPP_DEVICE_INLINE void consumerWait(PipelineState state) {
    stageCheckRole(params_.role, ThreadCategory::Consumer);
    stageWaitRelaxed<ClusterSize>(&full_[state.index()], state.phase());
    scal::cuda::sm100::umma_fence_after_sync();
  }

  MSCCLPP_DEVICE_INLINE void consumerRelease(PipelineState state) {
    stageCheckRole(params_.role, ThreadCategory::Consumer);
    if constexpr (ClusterSize == 2)
      stageArriveLeader(&empty_[state.index()]);
    else
      stageArriveCta(&empty_[state.index()]);
  }

 private:
  Params params_;
  uint64_t* full_;
  uint64_t* empty_;
  uint16_t mask_ = 0;
};

// W4 A/B and W8 BF16 B: CTA0's issuing lane publishes exact byte count after acquire; TMA completes FULL;
// MMA completion releases EMPTY.
template <int Slots, int ClusterSize>
struct TmaUmmaPipeline {
  static_assert(ClusterSize == 1 || ClusterSize == 2);
  static constexpr int Stages = Slots;
  using SharedStorage = StageStorage<Slots>;
  using PipelineState = StageState<Slots>;
  using Role = StageRole;

  MSCCLPP_DEVICE_INLINE TmaUmmaPipeline(SharedStorage& storage, Role role)
      : full_(storage.fullBarrier), empty_(storage.emptyBarrier), role_(role) {}

  __host__ __device__ static constexpr uint32_t producerArrivals(bool sharedW4) { return sharedW4 ? 2u : 1u; }

  MSCCLPP_DEVICE_INLINE static void init(SharedStorage& storage, int initializingWarp) {
    if (stageWarp() == initializingWarp) stageInitPair(storage, producerArrivals(false), 1);
    fenceBarrierInit();
  }

  MSCCLPP_DEVICE_INLINE static void initSharedW4(SharedStorage& storage, int initializingWarp, int warp) {
    // Two producers publish separately to the same FULL phase; caller issues fenceBarrierInit().
    if (warp == initializingWarp) stageInitPair(storage, producerArrivals(true), 1);
  }

  __host__ __device__ static constexpr uint16_t w4Mask(uint32_t x, uint32_t y) {
    uint16_t mask = 0;
    for (int peer = 0; peer < ClusterSize; ++peer)
      if (peer / ClusterSize == int(x) / ClusterSize || y == 0) mask |= uint16_t(1u << peer);
    return mask;
  }

  __host__ __device__ static constexpr uint16_t w8BMask(uint32_t y) { return y == 0 ? 3u : 0u; }

  MSCCLPP_DEVICE_INLINE void initW4Mask(dim3 block) {
    if (role_ == Role::Consumer) mask_ = w4Mask(block.x, block.y);
  }

  MSCCLPP_DEVICE_INLINE void initW8BMask() {
    static_assert(ClusterSize == 2);
    mask_ = w8BMask(blockIdInCluster().y);
  }

  MSCCLPP_DEVICE_INLINE StageReady producerTryAcquire(PipelineState s, uint32_t skip) {
    stageCheckRole(role_, Role::Producer);
    if (skip) return StageReady::WaitDone;
    return static_cast<StageReady>(stageTryWait(&empty_[s.index()], s.phase()));
  }

  MSCCLPP_DEVICE_INLINE void producerAcquire(PipelineState s, StageReady ready = StageReady::WaitAgain) {
    stageCheckRole(role_, Role::Producer);
    if (ready != StageReady::WaitDone) stageWait(&empty_[s.index()], s.phase());
  }

  // Waits until the consumer releases the step Depth steps ago, so this step can overwrite that step's slot in a
  // Depth-slot buffer. EMPTY barriers follow steps, not buffer slots: buffers of different depths share them.
  template <int Depth>
  MSCCLPP_DEVICE_INLINE void producerAcquire(PipelineState s) {
    static_assert(Depth >= 1 && Depth <= Slots);
    producerAcquire(s.advanced(Slots - Depth));
  }

  MSCCLPP_DEVICE_INLINE void producerTail(PipelineState s) {
    stageCheckRole(role_, Role::Producer);
    for (int i = 0; i < Slots; ++i) {
      stageWait(&empty_[s.index()], s.phase());
      ++s;
    }
  }

  MSCCLPP_DEVICE_INLINE uint64_t* producerGetBarrier(PipelineState s) { return &full_[s.index()]; }

  MSCCLPP_DEVICE_INLINE StageReady consumerTryWait(PipelineState s, uint32_t skip) {
    stageCheckRole(role_, Role::Consumer);
    if (skip) return StageReady::WaitDone;
    return static_cast<StageReady>(stageTryWait(&full_[s.index()], s.phase()));
  }

  MSCCLPP_DEVICE_INLINE void consumerWait(PipelineState s, StageReady ready = StageReady::WaitAgain) {
    stageCheckRole(role_, Role::Consumer);
    if (ready == StageReady::WaitAgain) stageWait(&full_[s.index()], s.phase());
    scal::cuda::sm100::umma_fence_after_sync();
  }

  MSCCLPP_DEVICE_INLINE void consumerRelease(PipelineState s) {
    stageCheckRole(role_, Role::Consumer);
    stageCommit<ClusterSize>(&empty_[s.index()], mask_);
  }

 private:
  uint64_t* full_;
  uint64_t* empty_;
  Role role_;
  uint16_t mask_ = 0;
};

// W8 FP8 A+scale: each CTA's leader publishes its own byte count; one lane in the local transform warpgroup
// releases EMPTY to that CTA.
template <int Slots>
struct W8WeightPipeline {
  using SharedStorage = StageStorage<Slots>;
  using PipelineState = StageState<Slots>;
  using Role = StageRole;

  MSCCLPP_DEVICE_INLINE W8WeightPipeline(SharedStorage& storage, Role role, uint32_t leader, uint32_t bytes,
                                         int initializingWarp)
      : full_(storage.fullBarrier), empty_(storage.emptyBarrier), role_(role), leader_(leader), bytes_(bytes) {
    if (stageWarp() == initializingWarp) stageInitPair(storage, 1, 1);
    fenceBarrierInit();
  }

  __host__ __device__ static constexpr uint32_t arrivalTarget(uint32_t warp, uint32_t thread) {
    const uint32_t linear = (warp % 4) * 4 + (thread / 8) % 4;
    return linear ^ ((linear & 3u) << 2);
  }

  __host__ __device__ static constexpr uint32_t signals(uint32_t warp, uint32_t thread, uint32_t cta) {
    const uint32_t dst = arrivalTarget(warp, thread);
    return uint32_t((thread % 8 == 0) && (dst < 2) && (dst == cta));
  }

  MSCCLPP_DEVICE_INLINE void initMasks(dim3 block) {
    if (role_ == Role::Consumer) {
      const int warp = stageWarp();
      const int thread = threadIdx.x % 128;
      signaling_ = signals(warp, thread, block.x);
    }
  }

  MSCCLPP_DEVICE_INLINE StageReady producerTryAcquire(PipelineState s, uint32_t skip) {
    stageCheckRole(role_, Role::Producer);
    if (skip) return StageReady::WaitDone;
    return static_cast<StageReady>(stageTryWait(&empty_[s.index()], s.phase()));
  }

  MSCCLPP_DEVICE_INLINE void producerAcquire(PipelineState s, StageReady ready) {
    stageCheckRole(role_, Role::Producer);
    if (ready != StageReady::WaitDone) stageWait(&empty_[s.index()], s.phase());
    if (leader_) arriveAndExpectTx(&full_[s.index()], bytes_);
#ifndef NDEBUG
    if (leader_ && threadIdx.x % WARP_SIZE != 0) asm volatile("brkpt;" ::);
#endif
  }

  MSCCLPP_DEVICE_INLINE void producerTail(PipelineState s) {
    stageCheckRole(role_, Role::Producer);
    for (int i = 0; i < Slots; ++i) {
      stageWait(&empty_[s.index()], s.phase());
      ++s;
    }
  }

  MSCCLPP_DEVICE_INLINE uint64_t* producerGetBarrier(PipelineState s) { return &full_[s.index()]; }

  MSCCLPP_DEVICE_INLINE void consumerWait(PipelineState s) {
    stageCheckRole(role_, Role::Consumer);
    stageWait(&full_[s.index()], s.phase());
  }

  MSCCLPP_DEVICE_INLINE void consumerRelease(PipelineState s) {
    stageCheckRole(role_, Role::Consumer);
    if (signaling_) stageArriveCta(&empty_[s.index()]);
  }

 private:
  uint64_t* full_;
  uint64_t* empty_;
  Role role_;
  uint32_t leader_;
  uint32_t bytes_;
  uint32_t signaling_ = 0;
};

// W8 converted A: all 128 transform lanes in each CTA announce their fenced store to CTA0's FULL;
// one MMA commit releases EMPTY to both CTAs.
template <int Slots>
struct W8TransformPipeline {
  using SharedStorage = StageStorage<Slots>;
  using PipelineState = StageState<Slots>;
  using Role = StageRole;

  __host__ __device__ static constexpr uint32_t producerArrivals() { return 2u * 128u; }

  MSCCLPP_DEVICE_INLINE W8TransformPipeline(SharedStorage& storage, Role role, int initializingWarp)
      : full_(storage.fullBarrier), empty_(storage.emptyBarrier), role_(role) {
    if (stageWarp() == initializingWarp) stageInitPair(storage, producerArrivals(), 1);
    fenceBarrierInit();
  }

  MSCCLPP_DEVICE_INLINE void initMasks(dim3 block = blockIdInCluster()) {
    if (role_ == Role::Consumer) mask_ = stagePairMask(block.x);
  }

  MSCCLPP_DEVICE_INLINE void producerAcquire(PipelineState s) {
    stageCheckRole(role_, Role::Producer);
    stageWaitRelaxed<2>(&empty_[s.index()], s.phase());
    scal::cuda::sm100::umma_fence_after_sync();
  }

  MSCCLPP_DEVICE_INLINE void producerCommit(PipelineState s) {
    stageCheckRole(role_, Role::Producer);
    stageArriveLeader(&full_[s.index()]);
  }

  MSCCLPP_DEVICE_INLINE void producerTail(PipelineState s) {
    for (int i = 0; i < Slots; ++i) {
      producerAcquire(s);
      ++s;
    }
  }

  MSCCLPP_DEVICE_INLINE StageReady consumerTryWait(PipelineState s, uint32_t skip) {
    stageCheckRole(role_, Role::Consumer);
    if (skip) return StageReady::WaitDone;
    return static_cast<StageReady>(stageTryWaitRelaxed<2>(&full_[s.index()], s.phase()));
  }

  MSCCLPP_DEVICE_INLINE void consumerWait(PipelineState s, StageReady ready) {
    stageCheckRole(role_, Role::Consumer);
    if (ready == StageReady::WaitAgain) {
      stageWaitRelaxed<2>(&full_[s.index()], s.phase());
    }
    scal::cuda::sm100::umma_fence_after_sync();
  }

  MSCCLPP_DEVICE_INLINE void consumerRelease(PipelineState s) {
    stageCheckRole(role_, Role::Consumer);
    stageCommit<2>(&empty_[s.index()], mask_);
  }

 private:
  uint64_t* full_;
  uint64_t* empty_;
  Role role_;
  uint16_t mask_ = 0;
};

#endif  // defined(__CUDACC__)

}  // namespace mscclpp::megamoe::hal

#endif  // MSCCLPP_EXT_MEGAMOE_HAL_PIPELINE_CUH_
