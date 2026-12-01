// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "megamoe_jit.hpp"
#include "megamoe_kernel.hpp"
#include "megamoe_net.hpp"

#if !defined(MSCCLPP_MEGAMOE_JIT_MODULE) || !MSCCLPP_MEGAMOE_JIT_MODULE
#error "The MegaMoE JIT entrypoint must be built as a JIT module"
#endif
#ifndef MSCCLPP_MEGAMOE_JIT_ID
#error "A MegaMoE JIT module requires MSCCLPP_MEGAMOE_JIT_ID"
#endif

namespace {

using namespace mscclpp::megamoe;
using JitPlan = std::shared_ptr<KernelPlan>;

constexpr char JitId[] = MSCCLPP_MEGAMOE_JIT_ID;
static_assert(sizeof(JitId) == MSCCLPP_MEGAMOE_JIT_ID_CAPACITY, "MegaMoE JIT ID must be a 64-character hex digest");
static_assert(
    [] {
      for (size_t i = 0; i < sizeof(JitId) - 1; ++i)
        if (!((JitId[i] >= '0' && JitId[i] <= '9') || (JitId[i] >= 'a' && JitId[i] <= 'f'))) return false;
      return true;
    }(),
    "MegaMoE JIT ID must be a lowercase hex digest");

template <class Function>
int jitCall(char* error, size_t capacity, Function&& function) noexcept {
  if (error && capacity) error[0] = '\0';
  auto report = [&](const char* message) {
    if (error && capacity) {
      const size_t bytes = std::min(capacity - 1, std::strlen(message));
      std::memcpy(error, message, bytes);
      error[bytes] = '\0';
    }
  };
  try {
    function();
    return 0;
  } catch (const std::invalid_argument& e) {
    report(e.what());
    return 1;
  } catch (const std::exception& e) {
    report(e.what());
    return 2;
  } catch (...) {
    report("Unknown C++ exception in MegaMoE JIT module");
    return 2;
  }
}

Config makeConfig(const MegaMoeJitConfigV1* c) {
  if (!c) throw std::invalid_argument("Invalid MegaMoE JIT configuration");
  if (c->combineRouteWeights != 0 && c->combineRouteWeights != 1)
    throw std::invalid_argument("Invalid MegaMoE JIT combineRouteWeights flag");
  if (c->computeOnly != 0 && c->computeOnly != 1) throw std::invalid_argument("Invalid MegaMoE JIT computeOnly flag");
  return Config{c->rank,
                c->worldSize,
                c->maxTokens,
                c->hidden,
                c->intermediate,
                c->numExperts,
                c->topK,
                c->smMargin,
                c->gateUpClamp,
                WeightDtype::Mxfp4,
                static_cast<ActivationDtype>(c->activationDtype),
                c->activationScale,
                bool(c->combineRouteWeights),
                bool(c->computeOnly)};
}

Weights makeWeights(const MegaMoeJitWeightsV1* weights) {
  if (!weights) throw std::invalid_argument("Null MegaMoE JIT weight descriptor");
  return Weights{weights->fc1, weights->fc1Scale, weights->fc2, weights->fc2Scale};
}

int jitPreflight(const MegaMoeJitConfigV1* config, MegaMoeJitLayoutV1* output, char* error, size_t capacity) noexcept {
  return jitCall(error, capacity, [&] {
    if (!output) throw std::invalid_argument("Null MegaMoE JIT layout descriptor");
    auto c = makeConfig(config);
    auto layout = getSymmetricLayout(c);
    const size_t workspaceBytes = getPrivateWorkspaceBytes(c);
    auto resources = preflightKernel(c);
    *output = MegaMoeJitLayoutV1{layout.bytes,
                                 layout.input,
                                 layout.topkIds,
                                 layout.topkWeights,
                                 layout.partialOutput,
                                 layout.epoch,
                                 layout.peerSignals,
                                 layout.expectedPeerSignals,
                                 layout.tokenCount,
                                 workspaceBytes,
                                 resources.sharedBytes,
                                 resources.ctas,
                                 0};
  });
}

int jitPack(const MegaMoeJitConfigV1* config, const MegaMoeJitWeightsV1* source, const MegaMoeJitWeightsV1* destination,
            void* stream, char* error, size_t capacity) noexcept {
  return jitCall(error, capacity, [&] {
    packWeights(makeConfig(config), makeWeights(source), makeWeights(destination),
                reinterpret_cast<cudaStream_t>(stream));
  });
}

int jitCreateNet(const MegaMoeJitConfigV1* config, void* symmetric, const uint64_t* peers, void* workspace,
                 const MegaMoeJitWeightsV1* weights, const MegaMoeJitNetV2* net, void** plan, char* error,
                 size_t capacity) noexcept {
  if (plan) *plan = nullptr;
  return jitCall(error, capacity, [&] {
    if (!plan) throw std::invalid_argument("Null MegaMoE JIT plan output");
    auto c = makeConfig(config);
    NetPlan netPlan{};
    if (net) {
      netPlan = NetPlan{net->rackSize, net->buffer, static_cast<const NetChannel*>(net->channels),
                        net->qps > 0 ? net->qps : 1, net->rackBases};
      if (net->bufferBytes != getNetLayout(c, net->rackSize).bytes)
        throw std::invalid_argument("MegaMoE JIT network workspace size does not match the module layout");
    }
    auto result = std::make_unique<JitPlan>(
        createKernelPlan(c, symmetric, peers, workspace, makeWeights(weights), net ? &netPlan : nullptr));
    *plan = result.release();
  });
}

int jitCreate(const MegaMoeJitConfigV1* config, void* symmetric, const uint64_t* peers, void* workspace,
              const MegaMoeJitWeightsV1* weights, void** plan, char* error, size_t capacity) noexcept {
  return jitCreateNet(config, symmetric, peers, workspace, weights, nullptr, plan, error, capacity);
}

void jitDestroy(void* plan) noexcept { delete static_cast<JitPlan*>(plan); }

int jitLaunchDirect(void* plan, const void* input, const uint8_t* inputScales, const int32_t* ids, const float* scores,
                    int32_t tokens, void* output, void* stream, uint32_t* kernelEntrySignal, char* error,
                    size_t capacity) noexcept {
  return jitCall(error, capacity, [&] {
    if (!plan) throw std::invalid_argument("Invalid MegaMoE JIT launch");
    launchW4A8(*static_cast<JitPlan*>(plan), input, ids, scores, tokens, output, reinterpret_cast<cudaStream_t>(stream),
               kernelEntrySignal, inputScales);
  });
}

int jitLaunch(void* plan, int32_t tokens, void* output, void* stream, uint32_t* kernelEntrySignal, char* error,
              size_t capacity) noexcept {
  return jitLaunchDirect(plan, nullptr, nullptr, nullptr, nullptr, tokens, output, stream, kernelEntrySignal, error,
                         capacity);
}

const MegaMoeJitApiV1 JitApi = [] {
  MegaMoeJitApiV1 api{};
  api.abiVersion = MSCCLPP_MEGAMOE_JIT_ABI_VERSION;
  api.structBytes = sizeof(MegaMoeJitApiV1);
  api.configBytes = sizeof(MegaMoeJitConfigV1);
  api.weightsBytes = sizeof(MegaMoeJitWeightsV1);
  api.layoutBytes = sizeof(MegaMoeJitLayoutV1);
  api.tileM = W4TileM;
  api.tileN = W4TileN;
  api.tileK = W4TileK;
  api.loadStages = W4LoadStages;
  api.clusterSize = W4ClusterSize;
  api.accumulatorStages = 2;
  api.architecture = 1000;
  api.numWarps = W4NumWarps;
  api.transferRegisters = W4TransferRegisters;
  api.loadWarps = W4LoadWarps;
  api.epilogueTokens = W4EpilogueTokens;
  api.epilogueWarps = W4EpilogueWarps;
  api.epilogueRegisters = W4EpilogueRegisters;
  api.dispatchChunk = W4DispatchChunk;
  api.dispatchWarps = W4DispatchWarps;
  api.dispatchStages = W4DispatchStages;
  std::memcpy(api.kernelId, JitId, sizeof(JitId));
  api.preflight = jitPreflight;
  api.packWeights = jitPack;
  api.createPlan = jitCreate;
  api.destroyPlan = jitDestroy;
  api.launch = jitLaunch;
  return api;
}();

}  // namespace

extern "C" __attribute__((visibility("default"))) const MegaMoeJitApiV1* mscclpp_megamoe_jit_get_api_v1() {
  return &JitApi;
}

extern "C" __attribute__((visibility("default"))) int mscclpp_megamoe_jit_fixed_token_count_v1() {
  return int(mscclpp::megamoe::W4FixedTokenCount);
}

extern "C" __attribute__((visibility("default"))) uint32_t mscclpp_megamoe_jit_optimization_flags_v1() {
  return (mscclpp::megamoe::W4ExpertMajorTasks ? MSCCLPP_MEGAMOE_JIT_EXPERT_MAJOR_TASKS : 0u) |
         (mscclpp::megamoe::W4CacheWeights ? MSCCLPP_MEGAMOE_JIT_CACHE_WEIGHTS : 0u) |
         (mscclpp::megamoe::W4AdaptiveCacheWeights ? MSCCLPP_MEGAMOE_JIT_ADAPTIVE_CACHE_WEIGHTS : 0u) |
         (mscclpp::megamoe::W4BalancedTokenTiles ? MSCCLPP_MEGAMOE_JIT_BALANCED_TOKEN_TILES : 0u) |
         (mscclpp::megamoe::W4OffloadOutputStore ? MSCCLPP_MEGAMOE_JIT_OFFLOAD_OUTPUT_STORE : 0u) |
         (mscclpp::megamoe::W4SpreadClusterScheduling ? MSCCLPP_MEGAMOE_JIT_SPREAD_CLUSTER_SCHEDULING : 0u) |
         (mscclpp::megamoe::W4BulkReduceCombine ? MSCCLPP_MEGAMOE_JIT_BULK_REDUCE_COMBINE : 0u);
}

extern "C" __attribute__((visibility("default"))) int mscclpp_megamoe_jit_launch_direct_v1(
    void* plan, const void* input, const uint8_t* inputScales, const int32_t* topkIds, const float* topkWeights,
    int32_t numTokens, void* output, void* stream, uint32_t* kernelEntrySignal, char* error, size_t capacity) {
  return jitLaunchDirect(plan, input, inputScales, topkIds, topkWeights, numTokens, output, stream, kernelEntrySignal,
                         error, capacity);
}

extern "C" __attribute__((visibility("default"))) int mscclpp_megamoe_jit_create_plan_net_v2(
    const MegaMoeJitConfigV1* config, void* symmetric, const uint64_t* peerBases, void* workspace,
    const MegaMoeJitWeightsV1* weights, const MegaMoeJitNetV2* net, void** plan, char* error, size_t capacity) {
  return jitCreateNet(config, symmetric, peerBases, workspace, weights, net, plan, error, capacity);
}
