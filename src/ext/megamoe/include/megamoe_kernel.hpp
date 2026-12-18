// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_KERNEL_HPP_
#define MSCCLPP_EXT_MEGAMOE_KERNEL_HPP_

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>

#include "megamoe_specialization.hpp"

namespace mscclpp::megamoe {

constexpr int MxfpScaleBlockSize = 32;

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
};

struct Weights {
  uint8_t* fc1 = nullptr;
  uint8_t* fc1Scale = nullptr;
  uint8_t* fc2 = nullptr;
  uint8_t* fc2Scale = nullptr;
};

struct ExpertSlotState {
  uint64_t issued;
  uint64_t target;
  uint64_t fc1Ready;
  uint64_t fc2Ready;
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

#if MSCCLPP_MEGAMOE_EXPERT_SLOT
void bindExpertSlot(KernelPlan& plan, const Weights& weights, ExpertSlotState* state);
#endif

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
