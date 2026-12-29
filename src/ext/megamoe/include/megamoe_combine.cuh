// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_COMBINE_CUH_
#define MSCCLPP_EXT_MEGAMOE_COMBINE_CUH_

#include "hal/math.cuh"
#include "hal/quantization.cuh"
#include "megamoe_device.cuh"
#include "megamoe_trace.cuh"

namespace mscclpp::megamoe {

// Maximum slots combined per batch. Larger topK loops across batches while carrying FP32 sums between them.
constexpr int MaxCombineSlots = 8;

// 16-byte vectors processed per thread per combine task; 8-slot batches use 1 vector to fit in 128 registers.
__host__ __device__ constexpr int numCombineItems(int slots) { return slots <= 2 ? 8 : (slots <= 4 ? 4 : 1); }

template <ActivationDtype ActDtype>
struct PartialOutput {
  using PackedType = uint4;

  MSCCLPP_DEVICE_INLINE static PackedType zero() { return make_uint4(0, 0, 0, 0); }

  template <class KernelParams>
  MSCCLPP_DEVICE_INLINE static const PackedType* partialBase(const KernelParams& params) {
    return reinterpret_cast<const uint4*>(at<__bfloat16>(params.local, params.symmetric.partialOutput));
  }

  MSCCLPP_DEVICE_INLINE static mscclpp::f32x8 decodeToFloat8(const PackedType& rawValue) {
    return mscclpp::to<mscclpp::f32x8>(mscclpp::bit_cast<mscclpp::bf16x8>(rawValue));
  }

  template <class KernelParams>
  MSCCLPP_DEVICE_INLINE static void scaleOutputSum(mscclpp::f32x8&, const KernelParams&) {}
};

template <>
struct PartialOutput<ActivationDtype::Fp8Static> {
  using PackedType = uint2;

  MSCCLPP_DEVICE_INLINE static PackedType zero() { return make_uint2(0, 0); }

  template <class KernelParams>
  MSCCLPP_DEVICE_INLINE static const PackedType* partialBase(const KernelParams& params) {
    return reinterpret_cast<const uint2*>(at<uint8_t>(params.local, params.symmetric.partialOutput));
  }

  MSCCLPP_DEVICE_INLINE static mscclpp::f32x8 decodeToFloat8(const PackedType& rawValue) {
    return hal::dequantizeE4M3x8(rawValue);
  }

  template <class KernelParams>
  MSCCLPP_DEVICE_INLINE static void scaleOutputSum(mscclpp::f32x8& sum, const KernelParams& params) {
    hal::scaleFloat8(sum, params.config.activationScale);
  }
};

MSCCLPP_DEVICE_INLINE void storeCombined(__bfloat16* destination, const mscclpp::f32x8& sums, bool aligned) {
  auto values = mscclpp::to<mscclpp::bf16x8>(sums);
  if (aligned) {
    *reinterpret_cast<uint4*>(destination) = values.storage;
    return;
  }
#pragma unroll
  for (int element = 0; element < values.Size; ++element) destination[element] = values.data[element];
}

template <int Hidden, int Elements, int TaskVectors>
MSCCLPP_DEVICE_INLINE bool isValidCombineVector(int itemIdx, int remainingVectors) {
  return (Hidden > 0 && (Hidden / Elements) % TaskVectors == 0) || (itemIdx * WARP_SIZE < remainingVectors);
}

// Prefetches the route IDs of the first slot batch one task ahead so partial loads never wait on route metadata.
template <int Slots>
MSCCLPP_DEVICE_INLINE void prefetchRouteIds(const int* routeIds, int taskIdx, int nTasks, int nTokenTasks, int topK,
                                            int (&slotIds)[Slots]) {
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    slotIds[slot] = (taskIdx < nTasks && slot < topK) ? routeIds[(taskIdx / nTokenTasks) * topK + slot] : -1;
  }
}

template <int Slots, bool MultiPass>
MSCCLPP_DEVICE_INLINE void selectRoutedSlots(const int* routeIds, int tokenIdx, int topK, int baseSlot,
                                             const int (&firstBatchIds)[Slots], bool (&routed)[Slots]) {
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    routed[slot] = (!MultiPass || baseSlot == 0)
                       ? (firstBatchIds[slot] >= 0)
                       : (baseSlot + slot < topK && routeIds[tokenIdx * topK + baseSlot + slot] >= 0);
  }
}

// Issues all Slots * Items L2-only loads up front before FP32 decoding/accumulation.
template <class Partial, int Hidden, int Slots, int Items, int Elements, int TaskVectors>
MSCCLPP_DEVICE_INLINE void loadRoutedPartialBatch(const typename Partial::PackedType* sourceBase, int nVectors,
                                                  int remainingVectors, const bool (&routed)[Slots],
                                                  typename Partial::PackedType (&rawPartials)[Slots][Items]) {
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
#pragma unroll
    for (int item = 0; item < Items; ++item) {
      rawPartials[slot][item] = Partial::zero();
      if (routed[slot] && isValidCombineVector<Hidden, Elements, TaskVectors>(item, remainingVectors)) {
        rawPartials[slot][item] = __ldcg(sourceBase + slot * nVectors + item * WARP_SIZE);
      }
    }
  }
}

template <class Partial, bool CombineRouteWeights, int Slots, int Items>
MSCCLPP_DEVICE_INLINE void accumulatePartialBatch(const typename Partial::PackedType (&rawPartials)[Slots][Items],
                                                  const bool (&routed)[Slots], const float* slotWeightsBase,
                                                  mscclpp::f32x8 (&sums)[Items]) {
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    const float slotWeight = (CombineRouteWeights && routed[slot]) ? slotWeightsBase[slot] : 1.0f;
#pragma unroll
    for (int item = 0; item < Items; ++item) {
      const mscclpp::f32x8 partialValues = Partial::decodeToFloat8(rawPartials[slot][item]);
      hal::accumulateWeightedFloat8<CombineRouteWeights>(sums[item], partialValues, slotWeight);
    }
  }
}

template <class Partial, int Hidden, int Items, int Elements, int TaskVectors, class KernelParams>
MSCCLPP_DEVICE_INLINE void storeCombinedTaskItems(const KernelParams& params, __bfloat16* dstBase, int remainingVectors,
                                                  bool aligned, mscclpp::f32x8 (&sums)[Items]) {
#pragma unroll
  for (int item = 0; item < Items; ++item) {
    Partial::scaleOutputSum(sums[item], params);
    if (isValidCombineVector<Hidden, Elements, TaskVectors>(item, remainingVectors)) {
      storeCombined(dstBase + item * WARP_SIZE * Elements, sums[item], aligned);
    }
  }
}

// Sums the routed partial rows of every token in FP32 slot order and rounds once to BF16. A warp task covers Items
// consecutive warp-wide vectors of one token row; each lane issues all Slots * Items loads before accumulating.
// MultiPass=false processes all topK slots in one batch; MultiPass=true loops across topK in chunks of Slots.
template <int Hidden, int Slots, bool MultiPass = false, bool CombineRouteWeights = false, class KernelParams>
MSCCLPP_DEVICE_INLINE void combineSlots(const KernelParams& params, int nTokens, __bfloat16* output) {
  using Partial = PartialOutput<KernelParams::Activation>;
  using PackedPartial = typename Partial::PackedType;
  constexpr int Elements = mscclpp::bf16x8::Size;
  constexpr int Items = numCombineItems(Slots);
  constexpr int TaskVectors = Items * WARP_SIZE;
  static_assert((Hidden == 0 || Hidden % Elements == 0) && Slots <= MaxCombineSlots);

  const int nVectors = (Hidden > 0 ? Hidden : params.config.hidden) / Elements;
  const int nTokenTasks = (nVectors + TaskVectors - 1) / TaskVectors;
  const int nTasks = nTokens * nTokenTasks;
  const int topK = params.config.topK;
  const PackedPartial* partialBase = Partial::partialBase(params);
  const int* routeIds = at<int>(params.local, params.symmetric.topkIds);
  const float* routeWeights = at<float>(params.local, params.symmetric.topkWeights);
  const bool aligned = (reinterpret_cast<uintptr_t>(output) & 15) == 0;
  const int laneIdx = threadIdx.x % WARP_SIZE;
  const int nWarps = gridDim.x * (KernelParams::ThreadCount / WARP_SIZE);

  int taskIdx = (threadIdx.x / WARP_SIZE) * int(gridDim.x) + int(blockIdx.x);
  int nextBatchIds[Slots];
  prefetchRouteIds<Slots>(routeIds, taskIdx, nTasks, nTokenTasks, topK, nextBatchIds);

  for (; taskIdx < nTasks; taskIdx += nWarps) {
    const int tokenIdx = taskIdx / nTokenTasks;
    const int vecIdx = (taskIdx % nTokenTasks) * TaskVectors + laneIdx;
    const int remainingVectors = nVectors - vecIdx;
    int firstBatchIds[Slots];
#pragma unroll
    for (int slot = 0; slot < Slots; ++slot) firstBatchIds[slot] = nextBatchIds[slot];
    prefetchRouteIds<Slots>(routeIds, taskIdx + nWarps, nTasks, nTokenTasks, topK, nextBatchIds);

    mscclpp::f32x8 sums[Items];
#pragma unroll
    for (int item = 0; item < Items; ++item) hal::zeroFloat8(sums[item]);

    for (int baseSlot = 0; baseSlot < (MultiPass ? topK : 1); baseSlot += Slots) {
      bool routed[Slots];
      selectRoutedSlots<Slots, MultiPass>(routeIds, tokenIdx, topK, baseSlot, firstBatchIds, routed);

      const PackedPartial* sourceBase = partialBase + size_t(tokenIdx * topK + baseSlot) * nVectors + vecIdx;
      PackedPartial rawPartials[Slots][Items];
      loadRoutedPartialBatch<Partial, Hidden, Slots, Items, Elements, TaskVectors>(
          sourceBase, nVectors, remainingVectors, routed, rawPartials);
      accumulatePartialBatch<Partial, CombineRouteWeights, Slots, Items>(
          rawPartials, routed, routeWeights + tokenIdx * topK + baseSlot, sums);
    }

    __bfloat16* dstBase = output + (size_t(tokenIdx) * nVectors + vecIdx) * Elements;
    storeCombinedTaskItems<Partial, Hidden, Items, Elements, TaskVectors>(params, dstBase, remainingVectors, aligned,
                                                                          sums);
  }
}

template <int Hidden = 0, class KernelParams>
MSCCLPP_DEVICE_INLINE bool hasCombineWork(const KernelParams& params, int nTokens) {
  const int vectors = (Hidden > 0 ? Hidden : params.config.hidden) / mscclpp::bf16x8::Size;
  const int topK = params.config.topK;
  const int slots = topK == 1 ? 1 : (topK == 2 ? 2 : (topK <= 4 ? 4 : MaxCombineSlots));
  const int items = numCombineItems(slots);
  const int tokenTasks = (vectors + items * WARP_SIZE - 1) / (items * WARP_SIZE);
  return int(blockIdx.x) < nTokens * tokenTasks;
}

template <int Hidden = 0, bool CombineRouteWeights = false, class KernelParams>
MSCCLPP_DEVICE_INLINE void combineResultsMode(const KernelParams& params, int nTokens, __bfloat16* output) {
  const int topK = params.config.topK;
  if (topK == 1)
    combineSlots<Hidden, 1, false, CombineRouteWeights>(params, nTokens, output);
  else if (topK == 2)
    combineSlots<Hidden, 2, false, CombineRouteWeights>(params, nTokens, output);
  else if (topK <= 4)
    combineSlots<Hidden, 4, false, CombineRouteWeights>(params, nTokens, output);
  else if (topK <= MaxCombineSlots)
    combineSlots<Hidden, MaxCombineSlots, false, CombineRouteWeights>(params, nTokens, output);
  else
    combineSlots<Hidden, MaxCombineSlots, true, CombineRouteWeights>(params, nTokens, output);
}

template <int Hidden = 0, class KernelParams>
MSCCLPP_DEVICE_INLINE void combineResults(const KernelParams& params, int nTokens, __bfloat16* output) {
  if (params.config.combineRouteWeights)
    combineResultsMode<Hidden, true>(params, nTokens, output);
  else
    combineResultsMode<Hidden, false>(params, nTokens, output);
}

template <class KernelParams>
MSCCLPP_DEVICE_INLINE void completeStandaloneCombineEpoch(const KernelParams& params, int nTokens) {
  if (!params.config.combineRouteWeights && params.config.worldSize == 1 && params.config.topK == 1) return;
  traceKernel(KernelTracePhase::OutputJoin, true);
  hal::syncResidentGrid(&params.workspace.control->residentGridSyncState, gridDim.x);
  if (blockIdx.x == 0) {
    if (threadIdx.x == 0) {
      *at<uint64_t>(params.local, params.symmetric.epoch) = params.workspace.control->epoch;
      if (nTokens > 0) hal::triggerProgrammaticLaunchCompletion();
    }
    if (threadIdx.x < params.config.worldSize) signalAndWait(params, threadIdx.x);
  }
  traceKernel(KernelTracePhase::OutputJoin, false);
}

template <int Hidden = 0, bool DeferredZero = false, class KernelParams>
__device__ void joinAndCopyZeroReducedOutputs(const KernelParams& params, int nTokens, __bfloat16* output) {
  if (!syncPeerPartialOutputs(params, nTokens > 0)) return;
  const size_t ringSlot = size_t(params.workspace.control->epoch & (BulkReduceRingDepth - 1u));
  if constexpr (DeferredZero) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      params.workspace.control->slotDirtyTokens[ringSlot] = nTokens;
    }
  }
  if (nTokens <= 0) return;
  traceKernel(KernelTracePhase::Combine, true);
  constexpr int Elements = mscclpp::bf16x8::Size;
  const int hidden = Hidden > 0 ? Hidden : params.config.hidden;
  const int vectorsPerToken = hidden / Elements;
  const size_t totalVectors = size_t(nTokens) * size_t(vectorsPerToken);
  const size_t slotBaseElem = ringSlot * size_t(params.config.maxTokens) * size_t(hidden);
  auto* partial = reinterpret_cast<uint4*>(at<__bfloat16>(params.local, params.symmetric.partialOutput) + slotBaseElem);
  const uint4 zeroVec = make_uint4(0u, 0u, 0u, 0u);
  const size_t tid = size_t(blockIdx.x) * KernelParams::ThreadCount + size_t(threadIdx.x);
  const size_t stride = size_t(gridDim.x) * KernelParams::ThreadCount;
  const bool aligned = (reinterpret_cast<uintptr_t>(output) & 15u) == 0u;
  if (aligned) {
    auto* outVec = reinterpret_cast<uint4*>(output);
    size_t idx = tid;
    for (; idx + stride < totalVectors; idx += 2 * stride) {
      const uint4 v0 = __ldcg(partial + idx);
      const uint4 v1 = __ldcg(partial + idx + stride);
      if constexpr (!DeferredZero) {
        __stcs(partial + idx, zeroVec);
        __stcs(partial + idx + stride, zeroVec);
      }
      __stcs(outVec + idx, v0);
      __stcs(outVec + idx + stride, v1);
    }
    if (idx < totalVectors) {
      const uint4 v0 = __ldcg(partial + idx);
      if constexpr (!DeferredZero) {
        __stcs(partial + idx, zeroVec);
      }
      __stcs(outVec + idx, v0);
    }
  } else {
    for (size_t idx = tid; idx < totalVectors; idx += stride) {
      const uint4 val = __ldcg(partial + idx);
      if constexpr (!DeferredZero) {
        __stcs(partial + idx, zeroVec);
      }
      const auto unpacked = mscclpp::bit_cast<mscclpp::bf16x8>(val);
      __bfloat16* dst = output + idx * Elements;
#pragma unroll
      for (int e = 0; e < Elements; ++e) dst[e] = unpacked.data[e];
    }
  }
  traceKernel(KernelTracePhase::Combine, false);
}

template <int Hidden = 0, class KernelParams>
__device__ void joinAndCombineOutputs(const KernelParams& params, int nTokens, __bfloat16* output) {
  if (params.config.computeOnly) return;
  if constexpr (KernelParams::WeightMxfp4 && KernelParams::Activation == ActivationDtype::Mxfp8) {
    if (!params.config.combineRouteWeights && params.config.worldSize == 1 && params.config.topK == 1) return;
  }
  if (!syncPeerPartialOutputs(params, hasCombineWork<Hidden>(params, nTokens))) return;
  traceKernel(KernelTracePhase::Combine, true);
  combineResults<Hidden>(params, nTokens, output);
  traceKernel(KernelTracePhase::Combine, false);
}

// Single-fabric dense EP32: FC2 has already applied each score and rounded the partial to BF16.
// One warp owns 256 adjacent features, with no partial vectors or cross-warp reduction.
template <int Threads, bool TriggerNext>
__global__ __launch_bounds__(Threads,
                             1024 / Threads) void combineStandalonePackedKernel(const uint4* __restrict__ partial,
                                                                                const int32_t* __restrict__ routeIds,
                                                                                __bfloat16* __restrict__ output,
                                                                                int tokens) {
  using Layout = PackedPartialLayout;
  constexpr unsigned Slots = Layout::Slots;
  constexpr unsigned Elements = mscclpp::bf16x8::Size;
  constexpr unsigned Vectors = Layout::Hidden / Elements;
  // Striped IDs use ordinary contiguous [token][slot][feature] partials.
  constexpr unsigned SlotStride = W4StripePolicy ? Vectors : Layout::Stripe / Elements;
  constexpr unsigned TokenTasks = Vectors / WARP_SIZE;
  const unsigned warps = (W4StripePolicy ? blockDim.x : Threads) / WARP_SIZE;
  static_assert(TokenTasks == 16 && Threads % WARP_SIZE == 0);
  const unsigned lane = threadIdx.x % WARP_SIZE;
  const unsigned tasks = tokens * TokenTasks;
  const unsigned stride = gridDim.x * warps;
  unsigned task = W4StripePolicy ? (threadIdx.x / WARP_SIZE) * gridDim.x + blockIdx.x
                                 : blockIdx.x * warps + threadIdx.x / WARP_SIZE;
  // Repeat the eight IDs across the warp (one coalesced sector). Only IDs can be read before the peer join.
  auto loadId = [&](unsigned t) { return t < tasks ? routeIds[(t / TokenTasks) * Slots + lane % Slots] : -1; };
  int id = loadId(task);
  hal::waitProgrammaticLaunchDependency();
  if constexpr (TriggerNext) {
    if (threadIdx.x == 0) hal::triggerProgrammaticLaunchCompletion();
  }
  const bool aligned = (reinterpret_cast<uintptr_t>(output) & 15) == 0;
  for (; task < tasks; task += stride) {
    const unsigned token = task / TokenTasks;
    const unsigned first = (task % TokenTasks) * WARP_SIZE + lane;
    const uint4* source = partial + (W4StripePolicy ? token * Slots * Vectors + first
                                                    : Layout::offset(token, 0, first * Elements) / Elements);
    // Use the same range as packed routing; a rejected ID has no current partial.
    const uint32_t mask = __ballot_sync(0xffffffffu, unsigned(id) < 128);
    id = loadId(task + stride);  // Defer the next ballot until after this stripe's reduction.

    mscclpp::bf16x8 raw[Slots];
    if (mask == 0xffffffffu) {
#pragma unroll
      for (int slot = 0; slot < Slots; ++slot) raw[slot].storage = __ldcg(source + slot * SlotStride);
    } else {
#pragma unroll
      for (int slot = 0; slot < Slots; ++slot) {
        raw[slot].storage = (mask & (1u << slot)) ? __ldcg(source + slot * SlotStride) : make_uint4(0, 0, 0, 0);
      }
    }
    mscclpp::f32x8 sum;
    hal::zeroFloat8(sum);
#pragma unroll
    for (int slot = 0; slot < Slots; ++slot) {
      hal::accumulateWeightedFloat8<false>(sum, mscclpp::to<mscclpp::f32x8>(raw[slot]), 1.0f);
    }
    storeCombined(output + (token * Vectors + first) * Elements, sum, aligned);
  }
}

template <int Threads, bool CombineRouteWeights, bool TriggerNext = false>
__global__ __launch_bounds__(Threads, 1024 / Threads) void combineStandaloneKernel(
    const uint4* __restrict__ partial, const int32_t* __restrict__ routeIds, const float* __restrict__ routeWeights,
    __bfloat16* __restrict__ output, int tokens, int vectors, hal::TaskDivmod tokenTasks, int topK) {
  constexpr int Elements = mscclpp::bf16x8::Size;
  constexpr int WarpsPerCta = Threads / WARP_SIZE;
  constexpr int SlotBatch = 4;
  static_assert(Threads == 512 || Threads == 1024);

  const int tasks = tokens * tokenTasks.divisor;
  const int lane = threadIdx.x % WARP_SIZE;
  const int warps = int(gridDim.x) * WarpsPerCta;
  int task = (int(threadIdx.x) / WARP_SIZE) * int(gridDim.x) + int(blockIdx.x);

  // `topK <= 32` fits in one warp, so each lane prefetches one slot's route ID for the next task.
  auto loadRouteMask = [&](int t) -> uint32_t {
    const int token = (t < tasks) ? tokenTasks.div(t) : 0;
    const int id = (t < tasks && lane < topK) ? routeIds[size_t(token) * topK + lane] : -1;
    return __ballot_sync(0xffffffff, id >= 0);
  };

  uint32_t nextMask = (task < tasks) ? loadRouteMask(task) : 0u;
  hal::waitProgrammaticLaunchDependency();
  if constexpr (TriggerNext) {
    if (threadIdx.x == 0) hal::triggerProgrammaticLaunchCompletion();
  }
  if (task >= tasks) return;

  const bool aligned = (reinterpret_cast<uintptr_t>(output) & 15) == 0;
  for (; task < tasks; task += warps) {
    int token = 0;
    int taskInToken = 0;
    tokenTasks(token, taskInToken, task);
    const int first = taskInToken * WARP_SIZE + lane;
    const uint32_t routedMask = nextMask;
    nextMask = loadRouteMask(task + warps);
    const bool validVec = first < vectors;

    mscclpp::f32x8 sum;
    hal::zeroFloat8(sum);
    for (int base = 0; base < topK; base += SlotBatch) {
      const uint32_t batchMask = (routedMask >> base) & ((1u << SlotBatch) - 1u);
      if (batchMask == 0u) continue;
      const uint4* source = partial + size_t(token * topK + base) * vectors + first;
      mscclpp::bf16x8 values[SlotBatch];
#pragma unroll
      for (int slot = 0; slot < SlotBatch; ++slot) {
        values[slot].storage = make_uint4(0, 0, 0, 0);
        if (((batchMask & (1u << slot)) != 0) && validVec)
          values[slot].storage = __ldcg(source + size_t(slot) * vectors);
      }
#pragma unroll
      for (int slot = 0; slot < SlotBatch; ++slot) {
        const bool routed = (batchMask & (1u << slot)) != 0;
        const float slotWeight =
            (CombineRouteWeights && routed) ? routeWeights[size_t(token) * topK + base + slot] : 1.0f;
        auto partialValues = mscclpp::to<mscclpp::f32x8>(values[slot]);
        hal::accumulateWeightedFloat8<CombineRouteWeights>(sum, partialValues, slotWeight);
      }
    }
    if (validVec) {
      storeCombined(output + (size_t(token) * vectors + first) * Elements, sum, aligned);
    }
  }
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_COMBINE_CUH_
