// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_JIT_HPP_
#define MSCCLPP_EXT_MEGAMOE_JIT_HPP_

#include <stddef.h>
#include <stdint.h>

// Internal W4A8 C ABI. No C++ objects, CUDA headers, ownership transfer of
// caller buffers, or exceptions cross the module boundary. The contract remains V1;
// exported entrypoints beyond the function table extend it without changing its layout.
// Compile kernels/sm100/megamoe_w4a8.cu, megamoe_launch.cu, and megamoe_jit.cu with C++20,
// PIC/hidden visibility, -gencode=arch=compute_100f,code=sm_100f,
// --expt-relaxed-constexpr, --expt-extended-lambda, MSCCLPP_USE_CUDA,
// MSCCLPP_MEGAMOE_JIT_MODULE=1, the matching W4 policy definitions, and a
// quoted MSCCLPP_MEGAMOE_JIT_ID.
#define MSCCLPP_MEGAMOE_JIT_ABI_VERSION 1
#define MSCCLPP_MEGAMOE_JIT_ENTRYPOINT "mscclpp_megamoe_jit_get_api_v1"
#define MSCCLPP_MEGAMOE_JIT_FIXED_TOKEN_COUNT_ENTRYPOINT "mscclpp_megamoe_jit_fixed_token_count_v1"
#define MSCCLPP_MEGAMOE_JIT_OPTIMIZATION_FLAGS_ENTRYPOINT "mscclpp_megamoe_jit_optimization_flags_v1"
#define MSCCLPP_MEGAMOE_JIT_LAUNCH_DIRECT_ENTRYPOINT "mscclpp_megamoe_jit_launch_direct_v1"
#define MSCCLPP_MEGAMOE_JIT_W8_TRANSFORM_STAGES_ENTRYPOINT "mscclpp_megamoe_jit_w8_transform_stages_v1"
#define MSCCLPP_MEGAMOE_JIT_CREATE_PLAN_NET_ENTRYPOINT "mscclpp_megamoe_jit_create_plan_net_v3"
#define MSCCLPP_MEGAMOE_JIT_EXPERT_MAJOR_TASKS 1u
#define MSCCLPP_MEGAMOE_JIT_CACHE_WEIGHTS 2u
#define MSCCLPP_MEGAMOE_JIT_ADAPTIVE_CACHE_WEIGHTS 4u
#define MSCCLPP_MEGAMOE_JIT_BALANCED_TOKEN_TILES 8u
#define MSCCLPP_MEGAMOE_JIT_OFFLOAD_OUTPUT_STORE 16u
#define MSCCLPP_MEGAMOE_JIT_SPREAD_CLUSTER_SCHEDULING 32u
#define MSCCLPP_MEGAMOE_JIT_BULK_REDUCE_COMBINE 64u
#define MSCCLPP_MEGAMOE_JIT_BALANCED_TOKEN_ALIGNMENT_16 128u
#define MSCCLPP_MEGAMOE_JIT_DYNAMIC_SCHEDULING 256u
#define MSCCLPP_MEGAMOE_JIT_ID_CAPACITY 65

typedef struct MegaMoeJitConfigV1 {
  int32_t rank;
  int32_t worldSize;
  int32_t maxTokens;
  int32_t hidden;
  int32_t intermediate;
  int32_t numExperts;
  int32_t topK;
  int32_t smMargin;
  float gateUpClamp;
  int32_t activationDtype;
  float activationScale;
  int32_t combineRouteWeights;
  int32_t computeOnly;
  int32_t swigluBf16Round;
  int32_t mxfp8QuantFastMath;
} MegaMoeJitConfigV1;

typedef struct MegaMoeJitWeightsV1 {
  uint8_t* fc1;
  uint8_t* fc1Scale;
  uint8_t* fc2;
  uint8_t* fc2Scale;
} MegaMoeJitWeightsV1;

typedef struct MegaMoeJitLayoutV1 {
  uint64_t symmetricBytes;
  uint64_t input;
  uint64_t topkIds;
  uint64_t topkWeights;
  uint64_t partialOutput;
  uint64_t epoch;
  uint64_t peerSignals;
  uint64_t expectedPeerSignals;
  uint64_t tokenCount;
  uint64_t privateBytes;
  uint64_t sharedBytes;
  int32_t ctaCount;
  int32_t reserved;  // Zero for V1; V3 network modules report their compiled rack size.
} MegaMoeJitLayoutV1;

// Status 0 is success, 1 is invalid input/configuration, 2 is a runtime error.
// On failure, callbacks write a NUL-terminated diagnostic to the caller's error
// buffer when its capacity is nonzero. A failed create leaves *plan == NULL.
typedef struct MegaMoeJitApiV1 {
  uint32_t abiVersion;
  uint32_t structBytes;
  uint32_t configBytes;
  uint32_t weightsBytes;
  uint32_t layoutBytes;
  int32_t tileM;
  int32_t tileN;
  int32_t tileK;
  int32_t loadStages;
  int32_t clusterSize;
  int32_t accumulatorStages;
  int32_t architecture;
  int32_t numWarps;
  int32_t transferRegisters;
  int32_t loadWarps;
  int32_t epilogueTokens;
  int32_t epilogueWarps;
  int32_t epilogueRegisters;
  int32_t dispatchChunk;
  int32_t dispatchWarps;
  int32_t dispatchStages;
  char kernelId[MSCCLPP_MEGAMOE_JIT_ID_CAPACITY];
  int (*preflight)(const MegaMoeJitConfigV1* config, MegaMoeJitLayoutV1* layout, char* error, size_t capacity);
  int (*packWeights)(const MegaMoeJitConfigV1* config, const MegaMoeJitWeightsV1* source,
                     const MegaMoeJitWeightsV1* destination, void* stream, char* error, size_t capacity);
  int (*createPlan)(const MegaMoeJitConfigV1* config, void* symmetric, const uint64_t* peerBases, void* workspace,
                    const MegaMoeJitWeightsV1* weights, void** plan, char* error, size_t capacity);
  void (*destroyPlan)(void* plan);
  int (*launch)(void* plan, int32_t numTokens, void* output, void* stream, uint32_t* kernelEntrySignal, char* error,
                size_t capacity);
} MegaMoeJitApiV1;

typedef const MegaMoeJitApiV1* (*MegaMoeJitGetApiV1)(void);

// Inter-rack network path of a plan (mscclpp::megamoe::NetPlan). Only exported by network specializations.
// bufferBytes must equal the module's network layout size; channels is a device array of
// qps * (worldSize / rackSize - 1) mscclpp::megamoe::NetChannel (device-mode GPUNetIO PortChannel handles to the rail
// peers), by queue pair then remote rack network index; rackBases is a device array of the rackSize network workspace
// addresses of the local rack's ranks by lane.
typedef struct MegaMoeJitNetV3 {
  int32_t rackSize;
  int32_t qps;
  int32_t chunkTokens;
  uint64_t bufferBytes;
  void* buffer;
  const void* channels;
  const uint64_t* rackBases;
} MegaMoeJitNetV3;

// MegaMoeJitApiV1::createPlan with an inter-rack network path.
typedef int (*MegaMoeJitCreatePlanNetV3)(const MegaMoeJitConfigV1* config, void* symmetric, const uint64_t* peerBases,
                                         void* workspace, const MegaMoeJitWeightsV1* weights,
                                         const MegaMoeJitNetV3* net, void** plan, char* error, size_t capacity);

// MegaMoeJitApiV1::launch with caller-owned BF16 input, top-k IDs, and top-k weights: the launch reads them directly
// and fuses their workspace staging, so no separate copy precedes it. A null array selects its staged workspace copy.
// The input must be 16-byte aligned, arrays must not alias another staging buffer, and they must stay valid until the
// launch, or every replay of a graph capturing it, completes.
typedef int (*MegaMoeJitLaunchDirectV1)(void* plan, const void* input, const uint8_t* inputScales,
                                        const int32_t* topkIds, const float* topkWeights, int32_t numTokens,
                                        void* output, void* stream, uint32_t* kernelEntrySignal, char* error,
                                        size_t capacity);

#ifdef __cplusplus
extern "C" {
#endif
__attribute__((visibility("default"))) const MegaMoeJitApiV1* mscclpp_megamoe_jit_get_api_v1(void);
__attribute__((visibility("default"))) int mscclpp_megamoe_jit_fixed_token_count_v1(void);
__attribute__((visibility("default"))) uint32_t mscclpp_megamoe_jit_optimization_flags_v1(void);
__attribute__((visibility("default"))) int mscclpp_megamoe_jit_launch_direct_v1(
    void* plan, const void* input, const uint8_t* inputScales, const int32_t* topkIds, const float* topkWeights,
    int32_t numTokens, void* output, void* stream, uint32_t* kernelEntrySignal, char* error, size_t capacity);
__attribute__((visibility("default"))) int mscclpp_megamoe_jit_create_plan_net_v3(
    const MegaMoeJitConfigV1* config, void* symmetric, const uint64_t* peerBases, void* workspace,
    const MegaMoeJitWeightsV1* weights, const MegaMoeJitNetV3* net, void** plan, char* error, size_t capacity);
#ifdef __cplusplus
}
#endif

#endif  // MSCCLPP_EXT_MEGAMOE_JIT_HPP_
