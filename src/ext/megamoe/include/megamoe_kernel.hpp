// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_KERNEL_HPP_
#define MSCCLPP_EXT_MEGAMOE_KERNEL_HPP_

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>

#include "megamoe_jit.hpp"
#include "megamoe_specialization.hpp"

namespace mscclpp::megamoe {

enum class WeightDtype : int32_t {
  Mxfp4 = 0,
  Mxfp8 = 1,
};

constexpr bool useDynamicScheduling(WeightDtype dtype) {
  return dtype == WeightDtype::Mxfp4 ? MSCCLPP_MEGAMOE_W4_DYNAMIC_SCHEDULING != 0
                                     : MSCCLPP_MEGAMOE_W8_DYNAMIC_SCHEDULING != 0;
}

enum class ActivationDtype : int32_t {
  Mxfp8 = 0,
  Fp8Static = 1,
  Bf16 = 2,
};

struct Config {
  int rank = 0;
  int worldSize = 0;
  int maxTokens = 0;
  int hidden = 0;
  int intermediate = 0;
  int numExperts = 0;
  int topK = 0;
  int smMargin = 0;
  // Negative disables clamping; otherwise gate <= clamp and -clamp <= up <= clamp.
  float gateUpClamp = -1.0f;
  WeightDtype weightDtype = WeightDtype::Mxfp4;
  ActivationDtype activationDtype = ActivationDtype::Mxfp8;
  float activationScale = 1.0f;
  bool combineRouteWeights = false;
  bool computeOnly = false;
  bool swigluBf16Round = false;
  bool mxfp8QuantFastMath = false;
};

// Explicit JIT opt-in. A mismatched policy must fail at build time rather than silently losing replica producers.
#ifndef MSCCLPP_MEGAMOE_W4_HYBRID
#define MSCCLPP_MEGAMOE_W4_HYBRID 0
#endif
constexpr bool W4Hybrid = MSCCLPP_MEGAMOE_W4_HYBRID != 0;
static_assert(
    !W4Hybrid ||
        (W4BalancedTokenTiles && !W4FixedTokenCount && W4OffloadOutputStore && W4ClusterSize == 2 && W4LoadWarps == 2 &&
         W4TileK == 128 && !W4BulkReduceCombine && (W4TileN == 192 || W4TileN == 256) && !W4ExpertMajorTasks &&
         !useDynamicScheduling(WeightDtype::Mxfp4) && W4NumWarps - W4A8WarpSchedule::DispatchEnd == 4),
    "Hybrid EP32 requires balanced, ragged static N192/256 K128 with two loaders, four offload warps and slot combine");

constexpr int WaveSplitMaxTokens = 160;
constexpr int PackedRouteMaxTokens = 1280;

constexpr bool hybridEp32(const Config& c) {
  return W4Hybrid && c.weightDtype == WeightDtype::Mxfp4 && c.activationDtype == ActivationDtype::Mxfp8 &&
         !c.computeOnly && !c.combineRouteWeights && c.worldSize == 32 && c.numExperts == 128 && c.topK == 8 &&
         c.hidden == 4096 && c.intermediate == 6656;
}

// Both optimized policies exchange packed IDs. Only the 2 KiB policy uses panelized
// weights and input records. The 4 KiB policy dispatches ordinary rows and scores.
constexpr bool W4TunedHybrid = W4Hybrid && W4LoadStages == 6 && W4ActivationStages == W4LoadStages &&
                               W4TransferRegisters == 128 && W4EpilogueRegisters == 224 && W4SpreadClusterScheduling &&
                               !W4CacheWeights && !W4AdaptiveCacheWeights;
constexpr bool W4StripePolicy = W4TunedHybrid && W4TileN == 192 && W4BalancedTokenAlignment == 32 &&
                                W4DispatchChunk == 4096 && W4DispatchStages == 1;

constexpr bool useStripedRoutes(const Config& c) {
  return W4StripePolicy && hybridEp32(c) && (c.maxTokens == 40 || c.maxTokens == 80) && c.gateUpClamp < 0.f &&
         !c.swigluBf16Round && !c.mxfp8QuantFastMath;
}

constexpr bool useSplitExpert(const Config& c) {
  if (useStripedRoutes(c)) return true;
  return hybridEp32(c) && (c.maxTokens == 80 || c.maxTokens == WaveSplitMaxTokens || c.maxTokens == 320 ||
                           c.maxTokens == 640 || c.maxTokens == PackedRouteMaxTokens);
}

// Keep packing, TMA maps, workspace layout and kernel selection on the same policy.
// Striped and sparse routes both keep the ordinary weight layout.
constexpr bool W4PackedPolicy = W4TunedHybrid && W4DispatchChunk == 2048 &&
                                ((W4TileN == 192 && W4BalancedTokenAlignment == 32 && W4DispatchStages == 2) ||
                                 (W4TileN == 256 && W4BalancedTokenAlignment == 16 && W4DispatchStages == 1));

constexpr bool usePackedRoutes(const Config& c) {
  if (!W4PackedPolicy || !hybridEp32(c) || c.gateUpClamp >= 0) return false;
  if constexpr (W4TileN == 256) return c.maxTokens == 320 || c.maxTokens == PackedRouteMaxTokens;
  // The 2 KiB policy at capacity 40 still uses packed I/O without a replica.
  return c.maxTokens == 40 || (useSplitExpert(c) && c.maxTokens < PackedRouteMaxTokens);
}

constexpr int W4StripedEpilogueRegisters = 192;

constexpr uint32_t w4RoutingFlags(const Config& c) {
  return (useSplitExpert(c) ? MSCCLPP_MEGAMOE_JIT_ROUTING_SPLIT : 0u) |
         (useStripedRoutes(c) ? MSCCLPP_MEGAMOE_JIT_ROUTING_STRIPED : 0u) |
         (usePackedRoutes(c) ? MSCCLPP_MEGAMOE_JIT_ROUTING_PANELIZED : 0u);
}

struct SymmetricLayout {
  size_t bytes = 0;
  size_t input = 0;
  size_t topkIds = 0;
  size_t topkWeights = 0;
  size_t partialOutput = 0;
  size_t epoch = 0;
  size_t peerSignals = 0;
  size_t expectedPeerSignals = 0;
  size_t tokenCount = 0;
  size_t quantizedInput = 0;
  size_t quantizedInputScale = 0;
  size_t quantizedInputReady = 0;
  size_t routedInputReady = 0;
  size_t routingHeaders = 0;
  size_t routingPackets = 0;
  size_t splitInbox = 0;
};

struct Weights {
  uint8_t* fc1 = nullptr;
  uint8_t* fc1Scale = nullptr;
  uint8_t* fc2 = nullptr;
  uint8_t* fc2Scale = nullptr;
};

struct KernelResources {
  int ctas = 0;
  int device = -1;
  size_t sharedBytes = 0;
};

// MXFP4 weights are packed uint8 [E_local, 2I, H/2] / [E_local, H, I/2],
// with the lower nibble holding the even K element. Scales use canonical
// row-major E8M0 [E_local, M, K/32].
void packWeights(const Config& config, const Weights& source, const Weights& destination, cudaStream_t stream);

SymmetricLayout getSymmetricLayout(const Config& config);
size_t getPrivateWorkspaceBytes(const Config& config);
void validateConfig(const Config& config);
KernelResources preflightKernel(const Config& config);

struct KernelPlan;

// All allocations and imported peer mappings must outlive this plan and every
// queued launch. Create outside CUDA Graph capture; initialize workspaces to zero.
std::shared_ptr<KernelPlan> createKernelPlan(const Config& config, void* symmetricBase, const uint64_t* devicePeerBases,
                                             void* privateWorkspace, const Weights& weights);
int kernelPlanCtaCount(const KernelPlan& plan);
size_t kernelPlanSharedBytes(const KernelPlan& plan);
void launchW4A8(const std::shared_ptr<KernelPlan>& plan, const void* input, const int32_t* ids, const float* scores,
                int numTokens, void* output, cudaStream_t stream, uint32_t* kernelEntrySignal,
                const uint8_t* inputScales = nullptr);
void launchW8A16(const std::shared_ptr<KernelPlan>& plan, const int32_t* ids, const float* scores, int numTokens,
                 void* output, cudaStream_t stream, uint32_t* kernelEntrySignal, const void* input = nullptr);
void launchSharedExpert(const std::shared_ptr<KernelPlan>& plan, int numTokens, void* output, cudaStream_t stream);

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_KERNEL_HPP_
