// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <dlfcn.h>
#include <nvml.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <mscclpp/gpu_utils.hpp>
#include <mscclpp/port_channel.hpp>
#include <mscclpp/utils.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hal/arch.cuh"
#include "megamoe.hpp"
#include "megamoe_jit.hpp"
#include "megamoe_net.hpp"

namespace mscclpp::megamoe {
namespace {

constexpr size_t ErrorCapacity = 1024;
constexpr int BootstrapTag = 17920;

struct RankStatus {
  int code = 0;
  char message[ErrorCapacity]{};
};

template <class Function>
void collectiveCheck(const std::shared_ptr<Communicator>& comm, const char* phase, Function&& function) {
  const int rank = comm->bootstrap()->getRank();
  const int ranks = comm->bootstrap()->getNranks();
  std::vector<RankStatus> statuses(ranks);
  auto& local = statuses[rank];
  auto report = [&](int code, const char* message) {
    local.code = code;
    std::strncpy(local.message, message, sizeof(local.message) - 1);
  };
  try {
    function();
  } catch (const std::invalid_argument& e) {
    report(1, e.what());
  } catch (const std::exception& e) {
    report(2, e.what());
  } catch (...) {
    report(2, "Unknown C++ exception");
  }
  comm->bootstrap()->allGather(statuses.data(), sizeof(RankStatus));
  for (int peer = 0; peer < ranks; ++peer) {
    const auto& status = statuses[peer];
    if (!status.code) continue;
    std::string message =
        "MegaMoE " + std::string(phase) + " failed on rank " + std::to_string(peer) + ": " + status.message;
    if (status.code == 1) throw std::invalid_argument(message);
    throw std::runtime_error(message);
  }
}

bool validKernelId(const std::string& id) {
  return id.size() == MSCCLPP_MEGAMOE_JIT_ID_CAPACITY - 1 &&
         std::all_of(id.begin(), id.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

void checkJit(int status, const char* error, const char* operation) {
  if (!status) return;
  std::string message = std::string("MegaMoE JIT ") + operation + ": " +
                        (error[0] ? error : "module returned an error without a diagnostic");
  if (status == 1) throw std::invalid_argument(message);
  throw std::runtime_error(message);
}

MegaMoeJitConfigV1 jitConfig(const Config& c) {
  return MegaMoeJitConfigV1{c.rank,
                            c.worldSize,
                            c.maxTokens,
                            c.hidden,
                            c.intermediate,
                            c.numExperts,
                            c.topK,
                            c.smMargin,
                            c.gateUpClamp,
                            static_cast<int32_t>(c.activationDtype),
                            c.activationScale,
                            int32_t(c.combineRouteWeights),
                            int32_t(c.computeOnly),
                            int32_t(c.swigluBf16Round),
                            int32_t(c.mxfp8QuantFastMath)};
}

MegaMoeJitWeightsV1 jitWeights(const Weights& weights) {
  return MegaMoeJitWeightsV1{weights.fc1, weights.fc1Scale, weights.fc2, weights.fc2Scale};
}

bool validW4Metadata(const MegaMoeJitApiV1& api) {
  const bool tileN = api.tileN == 128 || api.tileN == 192 || api.tileN == 256;
  const bool tileK = api.tileK == 128 || api.tileK == 256 || api.tileK == 512;
  const bool transfer = api.transferRegisters == 32 || api.transferRegisters == 64 || api.transferRegisters == 96 ||
                        api.transferRegisters == 128;
  const bool dispatchChunk = api.dispatchChunk == 512 || api.dispatchChunk == 1024 || api.dispatchChunk == 2048 ||
                             api.dispatchChunk == 2560 || api.dispatchChunk == 3072 || api.dispatchChunk == 4096;
  const int64_t threads = int64_t(api.numWarps) * WARP_SIZE;
  const int64_t epilogueThreads = int64_t(api.epilogueWarps) * WARP_SIZE;
  const int64_t lowRegisterThreads = threads - epilogueThreads - 128;
  const int64_t registerUse =
      epilogueThreads * api.epilogueRegisters + int64_t(128) * api.transferRegisters + lowRegisterThreads * 32;
  return (api.clusterSize == 1 || api.clusterSize == 2) && api.tileM == 128 * api.clusterSize && tileN && tileK &&
         api.loadStages >= 2 && api.loadStages <= 10 && (api.numWarps == 12 || api.numWarps == 16) && transfer &&
         (api.loadWarps == 1 || api.loadWarps == 2) && (api.epilogueTokens == 16 || api.epilogueTokens == 32) &&
         api.tileN % api.epilogueTokens == 0 && (api.epilogueWarps == 4 || api.epilogueWarps == 8) &&
         api.epilogueRegisters >= 128 && api.epilogueRegisters <= 224 && api.epilogueRegisters % 8 == 0 &&
         dispatchChunk && api.dispatchChunk % api.tileK == 0 &&
         (api.dispatchWarps == 2 || api.dispatchWarps == 4 || api.dispatchWarps == 8) &&
         (api.dispatchStages == 1 || api.dispatchStages == 2) &&
         api.epilogueWarps + 4 + api.dispatchWarps <= api.numWarps && lowRegisterThreads >= 0 &&
         registerUse <= threads * 128;
}

bool validW8Metadata(const MegaMoeJitApiV1& api, int transformStages) {
  const bool tileN = api.tileN == 128 || api.tileN == 160 || api.tileN == 192;
  const bool dispatchChunk = api.dispatchChunk == 512 || api.dispatchChunk == 1024 || api.dispatchChunk == 2048 ||
                             api.dispatchChunk == 2560 || api.dispatchChunk == 3072 || api.dispatchChunk == 4096;
  return api.clusterSize == 2 && api.tileM == 256 && tileN && api.tileK == 128 && api.loadStages >= 2 &&
         api.loadStages <= 6 && transformStages >= 2 && transformStages <= 4 && api.accumulatorStages >= 2 &&
         api.accumulatorStages <= 3 && api.accumulatorStages * api.tileN + transformStages * 64 <= 512 &&
         api.numWarps == 16 && api.transferRegisters == 32 && api.loadWarps == 2 && api.epilogueTokens == 32 &&
         api.epilogueWarps == 4 && api.epilogueRegisters == 224 && dispatchChunk && api.dispatchWarps == 4 &&
         (api.dispatchStages == 1 || api.dispatchStages == 2);
}

struct JitModule {
  void* handle = nullptr;
  const MegaMoeJitApiV1* api = nullptr;
  MegaMoeJitLaunchDirectV1 launchDirect = nullptr;
  WeightDtype weightDtype = WeightDtype::Mxfp4;
  int transformStages = 0;
  // Absent from modules built before inter-rack support; required only by inter-rack contexts.
  MegaMoeJitCreatePlanNetV3 createPlanNet = nullptr;
  bool fixedTokenCount = false;
  uint32_t optimizationFlags = 0;

  ~JitModule() {
    if (handle) (void)dlclose(handle);
  }

  void load(const std::string& path) {
    if (path.empty() || path.front() != '/')
      throw std::invalid_argument("MegaMoE kernel_path must be an explicit absolute path");
    handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) throw std::runtime_error("Could not load MegaMoE JIT module " + path + ": " + dlerror());
    (void)dlerror();
    auto entry = reinterpret_cast<MegaMoeJitGetApiV1>(dlsym(handle, MSCCLPP_MEGAMOE_JIT_ENTRYPOINT));
    const char* error = dlerror();
    if (error || !entry)
      throw std::runtime_error(std::string("MegaMoE JIT entrypoint is missing: ") + (error ? error : "null symbol"));
    const auto* api = entry();
    if (!api || api->abiVersion != MSCCLPP_MEGAMOE_JIT_ABI_VERSION || api->structBytes != sizeof(MegaMoeJitApiV1))
      throw std::invalid_argument("MegaMoE JIT module ABI version or function-table size mismatch");
    (void)dlerror();
    auto w8Transform = reinterpret_cast<int (*)()>(dlsym(handle, MSCCLPP_MEGAMOE_JIT_W8_TRANSFORM_STAGES_ENTRYPOINT));
    const bool isW8 = (dlerror() == nullptr) && (w8Transform != nullptr);
    weightDtype = isW8 ? WeightDtype::Mxfp8 : WeightDtype::Mxfp4;
    transformStages = isW8 ? w8Transform() : 0;
    if (api->configBytes != sizeof(MegaMoeJitConfigV1) || api->weightsBytes != sizeof(MegaMoeJitWeightsV1) ||
        api->layoutBytes != sizeof(MegaMoeJitLayoutV1) || (!isW8 && api->accumulatorStages != 2) ||
        api->architecture != 1000)
      throw std::invalid_argument("MegaMoE JIT module metadata does not match the native ABI");
    const size_t idLen = strnlen(api->kernelId, MSCCLPP_MEGAMOE_JIT_ID_CAPACITY);
    if (idLen != MSCCLPP_MEGAMOE_JIT_ID_CAPACITY - 1 || !validKernelId(std::string(api->kernelId, idLen)))
      throw std::invalid_argument("MegaMoE JIT module declares an invalid kernel_id");
    if (isW8 ? !validW8Metadata(*api, transformStages) : !validW4Metadata(*api))
      throw std::invalid_argument("MegaMoE JIT module declares an unsupported specialization policy");
    (void)dlerror();
    auto routing = reinterpret_cast<int (*)()>(dlsym(handle, MSCCLPP_MEGAMOE_JIT_FIXED_TOKEN_COUNT_ENTRYPOINT));
    const char* routingError = dlerror();
    if (routingError || !routing)
      throw std::invalid_argument("MegaMoE JIT module is missing routing policy metadata; recompile it");
    int fixed = routing();
    if (fixed != 0 && fixed != 1)
      throw std::invalid_argument("MegaMoE JIT module declares an invalid fixed-token policy");
    fixedTokenCount = bool(fixed);
    (void)dlerror();
    auto optimizations =
        reinterpret_cast<uint32_t (*)()>(dlsym(handle, MSCCLPP_MEGAMOE_JIT_OPTIMIZATION_FLAGS_ENTRYPOINT));
    const char* optimizationError = dlerror();
    if (optimizationError || !optimizations)
      throw std::invalid_argument("MegaMoE JIT module is missing optimization policy metadata; recompile it");
    optimizationFlags = optimizations();
    constexpr uint32_t W8OptimizationFlags =
        MSCCLPP_MEGAMOE_JIT_EXPERT_MAJOR_TASKS | MSCCLPP_MEGAMOE_JIT_CACHE_WEIGHTS |
        MSCCLPP_MEGAMOE_JIT_ADAPTIVE_CACHE_WEIGHTS | MSCCLPP_MEGAMOE_JIT_BALANCED_TOKEN_TILES |
        MSCCLPP_MEGAMOE_JIT_BALANCED_TOKEN_ALIGNMENT_16 | MSCCLPP_MEGAMOE_JIT_SPREAD_CLUSTER_SCHEDULING |
        MSCCLPP_MEGAMOE_JIT_DYNAMIC_SCHEDULING;
    constexpr uint32_t W4OptimizationFlags =
        W8OptimizationFlags | MSCCLPP_MEGAMOE_JIT_OFFLOAD_OUTPUT_STORE | MSCCLPP_MEGAMOE_JIT_BULK_REDUCE_COMBINE;
    if (optimizationFlags & ~(isW8 ? W8OptimizationFlags : W4OptimizationFlags))
      throw std::invalid_argument("MegaMoE JIT module declares unsupported optimization flags");
    if ((optimizationFlags & MSCCLPP_MEGAMOE_JIT_CACHE_WEIGHTS) &&
        (optimizationFlags & MSCCLPP_MEGAMOE_JIT_ADAPTIVE_CACHE_WEIGHTS))
      throw std::invalid_argument("MegaMoE static and adaptive weight caching are mutually exclusive");
    if (!isW8 && (optimizationFlags & MSCCLPP_MEGAMOE_JIT_OFFLOAD_OUTPUT_STORE) &&
        !(api->dispatchWarps >= 4 && api->epilogueTokens == 32 && api->epilogueWarps == 4 &&
          api->numWarps - (api->epilogueWarps + 4 + api->dispatchWarps) >= 4))
      throw std::invalid_argument(
          "MegaMoE W4A8 output store offload requires 4 epilogue warps, 32 epilogue tokens, "
          ">=4 dispatch warps, and 4 spare warps");
    (void)dlerror();
    launchDirect =
        reinterpret_cast<MegaMoeJitLaunchDirectV1>(dlsym(handle, MSCCLPP_MEGAMOE_JIT_LAUNCH_DIRECT_ENTRYPOINT));
    const char* launchError = dlerror();
    if (launchError || !launchDirect)
      throw std::invalid_argument("MegaMoE JIT module is missing the direct launch entrypoint; recompile it");
    createPlanNet =
        reinterpret_cast<MegaMoeJitCreatePlanNetV3>(dlsym(handle, MSCCLPP_MEGAMOE_JIT_CREATE_PLAN_NET_ENTRYPOINT));
    (void)dlerror();
    if (!api->preflight || !api->packWeights || !api->createPlan || !api->destroyPlan || !api->launch)
      throw std::invalid_argument("MegaMoE JIT module has an incomplete function table");
    this->api = api;
  }
};

struct JitPlan {
  std::shared_ptr<JitModule> module;
  void* handle = nullptr;

  explicit JitPlan(std::shared_ptr<JitModule> owner) : module(std::move(owner)) {}
  ~JitPlan() {
    if (handle) module->api->destroyPlan(handle);
  }
};

size_t product(std::initializer_list<size_t> factors) {
  size_t result = 1;
  for (auto factor : factors) {
    if (factor && result > std::numeric_limits<size_t>::max() / factor)
      throw std::invalid_argument("MegaMoE buffer size overflows size_t");
    result *= factor;
  }
  return result;
}

int netQueuePairs();

struct RankInfo {
  std::array<int, 14> config;
  int netQps = 1;
  int chunkTokens = DefaultNetChunkTokens;
  std::array<int, 23> specialization;
  char kernelId[MSCCLPP_MEGAMOE_JIT_ID_CAPACITY]{};
  size_t symmetricBytes = 0;
  size_t privateBytes = 0;
  float gateUpClamp;
  char gpuUuid[NVML_DEVICE_UUID_BUFFER_SIZE]{};
  unsigned char fabricUuid[NVML_GPU_FABRIC_UUID_LEN]{};
  unsigned int cliqueId = 0;
  bool fabricReady = false;
};

RankInfo rankInfo(const Config& c, int device) {
  RankInfo info{};
  info.config = {c.worldSize,
                 c.maxTokens,
                 c.hidden,
                 c.intermediate,
                 c.numExperts,
                 c.topK,
                 c.smMargin,
                 int(c.weightDtype),
                 int(c.activationDtype),
                 int(c.combineRouteWeights),
                 int(c.computeOnly),
                 int(c.swigluBf16Round),
                 int(c.mxfp8QuantFastMath),
                 c.ranksPerRack};
  if (interRack(c)) {
    info.netQps = netQueuePairs();
    info.chunkTokens = netChunkTokensFromEnv();
  }
  info.gateUpClamp = c.gateUpClamp;
  if (c.worldSize == 1) return info;
  if (nvmlInit_v2() != NVML_SUCCESS)
    throw std::runtime_error("MegaMoE requires NVML to verify the NVLink rack topology");
  struct NvmlGuard {
    ~NvmlGuard() { (void)nvmlShutdown(); }
  } guard;
  char pciBusId[32]{};
  MSCCLPP_CUDATHROW(cudaDeviceGetPCIBusId(pciBusId, sizeof(pciBusId), device));
  nvmlDevice_t handle;
  if (nvmlDeviceGetHandleByPciBusId_v2(pciBusId, &handle) != NVML_SUCCESS ||
      nvmlDeviceGetUUID(handle, info.gpuUuid, sizeof(info.gpuUuid)) != NVML_SUCCESS)
    throw std::runtime_error("MegaMoE could not identify the current GPU through NVML");
#if defined(nvmlGpuFabricInfo_v2)
  nvmlGpuFabricInfoV_t fabric{};
  fabric.version = nvmlGpuFabricInfo_v2;
  auto result = nvmlDeviceGetGpuFabricInfoV(handle, &fabric);
#else
  nvmlGpuFabricInfo_t fabric{};
  auto result = nvmlDeviceGetGpuFabricInfo(handle, &fabric);
#endif
  if (result == NVML_SUCCESS && fabric.state == NVML_GPU_FABRIC_STATE_COMPLETED && fabric.status == NVML_SUCCESS) {
    std::memcpy(info.fabricUuid, fabric.clusterUuid, sizeof(info.fabricUuid));
    info.cliqueId = fabric.cliqueId;
    info.fabricReady = std::any_of(std::begin(info.fabricUuid), std::end(info.fabricUuid),
                                   [](unsigned char value) { return value != 0; });
  }
  return info;
}

// Every rank checks the same gathered configuration and NVML partition before any exchange.
int validatePeers(const std::shared_ptr<Communicator>& comm, const Config& c, const RankInfo& info) {
  std::vector<RankInfo> peers(c.worldSize);
  peers[c.rank] = info;
  comm->bootstrap()->allGather(peers.data(), sizeof(RankInfo));
  const auto& local = peers[c.rank];
  for (int rank = 0; rank < c.worldSize; ++rank) {
    const auto& peer = peers[rank];
    if (peer.config != local.config || peer.gateUpClamp != local.gateUpClamp || peer.netQps != local.netQps ||
        peer.chunkTokens != local.chunkTokens)
      throw std::invalid_argument("MegaMoE configurations must match on every rank (except rank)");
    if (peer.specialization != local.specialization ||
        std::memcmp(peer.kernelId, local.kernelId, sizeof(local.kernelId)) ||
        peer.symmetricBytes != local.symmetricBytes || peer.privateBytes != local.privateBytes)
      throw std::invalid_argument(
          "MegaMoE kernel IDs, specialization metadata, and workspace sizes must match on every rank");
    for (int previous = 0; previous < rank; ++previous)
      if (!std::strcmp(peer.gpuUuid, peers[previous].gpuUuid))
        throw std::invalid_argument("MegaMoE requires exactly one rank per GPU");
  }
  auto sameFabric = [&](int a, int b) {
    const auto& x = peers[a];
    const auto& y = peers[b];
    return x.fabricReady && y.fabricReady && x.cliqueId == y.cliqueId &&
           !std::memcmp(x.fabricUuid, y.fabricUuid, sizeof(x.fabricUuid));
  };
  const int rackSize = c.ranksPerRack ? c.ranksPerRack : c.worldSize;
  validateRackFabrics(c.worldSize, rackSize, sameFabric);
  return rackSize;
}

Transport netTransport(int device) {
  static constexpr Transport IBs[] = {Transport::RDMA0, Transport::RDMA1, Transport::RDMA2, Transport::RDMA3,
                                      Transport::RDMA4, Transport::RDMA5, Transport::RDMA6, Transport::RDMA7};
  const int count = std::min(getIBDeviceCount(), int(std::size(IBs)));
  if (count <= 0) throw std::runtime_error("MegaMoE inter-rack execution requires an InfiniBand device");
  // As elsewhere in MSCCL++, GPU i uses IB device i; MSCCLPP_HCA_DEVICES remaps the devices.
  if (device < 0 || device >= count)
    throw std::runtime_error("MegaMoE requires a corresponding InfiniBand device for each GPU");
  return IBs[device];
}

// Queue pairs per network peer; every rank must use the same value.
int netQueuePairs() {
  const char* value = std::getenv("MSCCLPP_MEGAMOE_NET_QPS");
  if (!value || !*value) return DefaultNetQps;
  char* end = nullptr;
  long qps = std::strtol(value, &end, 10);
  if (*end || qps < 1 || qps > MaxNetQps)
    throw std::invalid_argument("MSCCLPP_MEGAMOE_NET_QPS must be an integer in [1, 8]");
  return int(qps);
}

bool overlaps(const void* a, size_t aBytes, const void* b, size_t bBytes) {
  auto x = reinterpret_cast<uintptr_t>(a);
  auto y = reinterpret_cast<uintptr_t>(b);
  return aBytes && bBytes && (x <= y ? y - x < aBytes : x - y < bBytes);
}

void validateStage(void* destination, const void* source, size_t bytes) {
  if (!bytes || source == destination) return;
  if (!source || overlaps(source, bytes, destination, bytes))
    throw std::invalid_argument("MegaMoE input must be non-null and not partially overlap its staging buffer");
}

void stage(void* destination, const void* source, size_t bytes, cudaStream_t stream) {
  validateStage(destination, source, bytes);
  if (!bytes || source == destination) return;
  MSCCLPP_CUDATHROW(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDeviceToDevice, stream));
}

}  // namespace

struct MegaMoeContext::Impl {
  Config config;
  std::string kernelId = "builtin";
  KernelResources resources;
  int device = -1;
  SymmetricLayout layout;
  size_t workspaceBytes = 0;
  std::shared_ptr<Communicator> communicator;
  std::unique_ptr<GpuBuffer<char>> symmetric;
  std::shared_ptr<char> workspace;
  std::shared_ptr<uint64_t> peerBases;
  std::shared_ptr<uint32_t> kernelEntrySignal;
  cudaEvent_t startResetEvent = nullptr;
  bool startRecorded = false;
  std::array<std::shared_ptr<uint8_t>, 4> weightBuffers;
  std::array<size_t, 4> weightBufferBytes{};
  RegisteredMemory localMemory;
  std::vector<RegisteredMemory> peerMemories;
  std::vector<Connection> connections;
  std::shared_ptr<KernelPlan> plan;
  std::shared_ptr<JitModule> module;
  std::unique_ptr<JitPlan> jitPlan;
  // Inter-rack network path; empty when every peer shares the local rack.
  int rackSize = 1;
  int netQps = 1;
  NetLayout netLayout;
  std::unique_ptr<GpuBuffer<char>> netBuffer;
  RegisteredMemory netMemory;
  RegisteredMemory netIpc;
  std::vector<RegisteredMemory> netPeerMemories;
  std::vector<Connection> netConnections;
  // Network workspaces of the local rack's ranks by lane, mapped over CUDA IPC.
  std::shared_ptr<uint64_t> netRackBases;
  // Device-mode (GPUNetIO) port channels; they own the semaphores and keep the memories alive for their handles.
  std::vector<PortChannel> netPortChannels;
  std::shared_ptr<NetChannel> netChannels;

  ~Impl() {
    if (device < 0) return;
    // Synchronize before destroying plans/imports/allocations; member destruction
    // alone would unmap peer memory before cudaFree waits for pending work.
    int original = -1;
    (void)cudaGetDevice(&original);
    (void)cudaSetDevice(device);
    (void)cudaDeviceSynchronize();
    if (startResetEvent) (void)cudaEventDestroy(startResetEvent);
    plan.reset();
    jitPlan.reset();
    module.reset();
    netChannels.reset();
    netRackBases.reset();
    netPortChannels.clear();
    netConnections.clear();
    netPeerMemories.clear();
    netMemory = RegisteredMemory{};
    netIpc = RegisteredMemory{};
    netBuffer.reset();
    connections.clear();
    peerMemories.clear();
    localMemory = RegisteredMemory{};
    weightBuffers = {};
    kernelEntrySignal.reset();
    peerBases.reset();
    workspace.reset();
    symmetric.reset();
    if (original >= 0) (void)cudaSetDevice(original);
  }
};

MegaMoeContext::MegaMoeContext(std::shared_ptr<Communicator> comm, const Config& c, const Weights& weights,
                               cudaStream_t stream, const std::string& kernelPath)
    : impl_(std::make_unique<Impl>()) {
  if (!comm || !comm->bootstrap()) throw std::invalid_argument("MegaMoE requires a communicator with a bootstrap");
  auto& p = *impl_;
  RankInfo info{};
  collectiveCheck(comm, "preflight", [&] {
    validateConfig(c);
    if (comm->bootstrap()->getRank() != c.rank || comm->bootstrap()->getNranks() != c.worldSize)
      throw std::invalid_argument("MegaMoE rank/worldSize must match its communicator");
    if (!weights.fc1 || !weights.fc1Scale || !weights.fc2 || !weights.fc2Scale)
      throw std::invalid_argument("MegaMoE requires four non-null canonical weight buffers");
    cudaStreamCaptureStatus capture;
    MSCCLPP_CUDATHROW(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone)
      throw std::invalid_argument("Construct MegaMoE outside CUDA Graph capture");
    MSCCLPP_CUDATHROW(cudaGetDevice(&p.device));
    p.config = c;
    if (kernelPath.empty()) {
      p.layout = getSymmetricLayout(c);
      p.workspaceBytes = getPrivateWorkspaceBytes(c);
      p.resources = preflightKernel(c);
    } else {
      // Even rejected modules must stay mapped until Impl synchronizes: CUDA
      // may still have deferred registration work referencing their host stubs.
      p.module = std::make_shared<JitModule>();
      p.module->load(kernelPath);
      if (p.module->weightDtype != c.weightDtype)
        throw std::invalid_argument(p.module->weightDtype == WeightDtype::Mxfp8
                                        ? "MegaMoE W8A16 JIT module requires weightDtype=Mxfp8"
                                        : "MegaMoE W4A8 JIT module requires weightDtype=Mxfp4");
      if (interRack(c) != (p.module->createPlanNet != nullptr))
        throw std::invalid_argument("MegaMoE JIT module does not match inter-rack mode; recompile for this topology");
      p.kernelId = p.module->api->kernelId;
      const auto config = jitConfig(c);
      MegaMoeJitLayoutV1 layout{};
      char error[ErrorCapacity]{};
      checkJit(p.module->api->preflight(&config, &layout, error, sizeof(error)), error, "preflight");
      p.layout = SymmetricLayout{size_t(layout.symmetricBytes),
                                 size_t(layout.input),
                                 size_t(layout.topkIds),
                                 size_t(layout.topkWeights),
                                 size_t(layout.partialOutput),
                                 size_t(layout.epoch),
                                 size_t(layout.peerSignals),
                                 size_t(layout.expectedPeerSignals),
                                 size_t(layout.tokenCount),
                                 0,
                                 0,
                                 0,
                                 0,
                                 0,
                                 0};
      p.workspaceBytes = size_t(layout.privateBytes);
      p.resources = KernelResources{layout.ctaCount, p.device, size_t(layout.sharedBytes)};
      if (!p.layout.bytes || !p.workspaceBytes || !p.resources.sharedBytes ||
          p.resources.ctas < p.module->api->clusterSize || p.resources.ctas % p.module->api->clusterSize ||
          layout.reserved != (interRack(c) ? c.ranksPerRack : 0))
        throw std::invalid_argument("MegaMoE JIT preflight returned invalid workspace or occupancy metadata");
    }
    info = rankInfo(c, p.device);
    info.specialization = {kernelTileM(),
                           kernelTileN(),
                           kernelTileK(),
                           kernelLoadStages(),
                           kernelTransformStages(),
                           kernelNumWarps(),
                           kernelTransferRegisters(),
                           kernelLoadWarps(),
                           kernelEpilogueTokens(),
                           kernelEpilogueWarps(),
                           kernelEpilogueRegisters(),
                           kernelDispatchChunk(),
                           kernelDispatchWarps(),
                           kernelDispatchStages(),
                           int(kernelExpertMajorTasks()),
                           int(kernelCacheWeights()),
                           int(kernelAdaptiveCacheWeights()),
                           kernelBalancedTokenTiles() ? kernelBalancedTokenAlignment() : 0,
                           int(kernelOffloadOutputStore()),
                           int(kernelSpreadClusterScheduling()),
                           int(kernelDynamicScheduling()),
                           int(kernelBulkReduceCombine()),
                           kernelClusterSize()};
    std::memcpy(info.kernelId, p.kernelId.c_str(), p.kernelId.size() + 1);
    info.symmetricBytes = p.layout.bytes;
    info.privateBytes = p.workspaceBytes;
  });
  p.rackSize = validatePeers(comm, c, info);
  p.netLayout = getNetLayout(c, p.rackSize);
  p.netQps = info.netQps;
  const int rackBegin = c.rank / p.rackSize * p.rackSize;
  auto isNet = [&](int rank) { return rank < rackBegin || rank >= rackBegin + p.rackSize; };
  // Over IB a rank reaches only its rail peers: the ranks of its lane in the other racks.
  auto isRail = [&](int rank) { return isNet(rank) && rank % p.rackSize == c.rank % p.rackSize; };
  const int localRack = c.rank / p.rackSize;
  const int nNet = c.worldSize / p.rackSize - 1;
  auto rackIndex = [&](int rank) { return rank / p.rackSize < localRack ? rank / p.rackSize : rank / p.rackSize - 1; };
  p.communicator = comm;
  Weights packed{};
  Transport railTransport = Transport::Unknown;
  collectiveCheck(comm, "allocation and weight packing", [&] {
    p.symmetric = std::make_unique<GpuBuffer<char>>(p.layout.bytes);
    p.workspace = mscclpp::detail::gpuCallocShared<char>(p.workspaceBytes);
    p.peerBases = mscclpp::detail::gpuCallocShared<uint64_t>(c.worldSize);
    p.kernelEntrySignal = mscclpp::detail::gpuCallocShared<uint32_t>(1);
    MSCCLPP_CUDATHROW(cudaEventCreateWithFlags(&p.startResetEvent, cudaEventDisableTiming));
    p.localMemory = p.communicator->registerMemory(p.symmetric->data(), p.layout.bytes, Transport::CudaIpc);
    if (p.netLayout.bytes) {
      p.netBuffer = std::make_unique<GpuBuffer<char>>(p.netLayout.bytes);
      railTransport = netTransport(p.device);
      // Export only the required transport. Cross-rack deserialization must not try to map a foreign IPC handle.
      p.netMemory = p.communicator->registerMemory(p.netBuffer->data(), p.netLayout.bytes, railTransport);
      p.netIpc = p.communicator->registerMemory(p.netBuffer->data(), p.netLayout.bytes, Transport::CudaIpc);
    }
    size_t localExperts = c.numExperts / c.worldSize;
    const size_t valuesPerByte = c.weightDtype == WeightDtype::Mxfp4 ? 2 : 1;
    const std::array<size_t, 4> sizes{
        product({localExperts, 2, size_t(c.intermediate), size_t(c.hidden)}) / valuesPerByte,
        product({localExperts, 2, size_t(c.intermediate), size_t(c.hidden / 32)}),
        product({localExperts, size_t(c.hidden), size_t(c.intermediate)}) / valuesPerByte,
        product({localExperts, size_t(c.hidden), size_t(c.intermediate / 32)})};
    p.weightBufferBytes = sizes;
    for (size_t i = 0; i < sizes.size(); ++i) p.weightBuffers[i] = mscclpp::detail::gpuCallocShared<uint8_t>(sizes[i]);
    packed =
        Weights{p.weightBuffers[0].get(), p.weightBuffers[1].get(), p.weightBuffers[2].get(), p.weightBuffers[3].get()};
    packIntoWeightBuffers(weights, stream);
    MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));
  });
  std::vector<std::shared_future<RegisteredMemory>> memoryFutures;
  std::vector<std::shared_future<RegisteredMemory>> netRackFutures(nNet ? c.worldSize : 0);
  std::vector<std::shared_future<Connection>> connectionFutures;
  // Extra queue pairs to each network peer, [qp - 1][rank].
  std::vector<std::vector<std::shared_future<Connection>>> extraConnectionFutures(p.netQps - 1);
  std::vector<std::shared_future<Semaphore>> semaphoreFutures;
  std::vector<uint64_t> peerPointers;
  collectiveCheck(comm, "peer exchange setup", [&] {
    p.peerMemories.resize(c.worldSize);
    p.peerMemories[c.rank] = p.localMemory;
    if (nNet) p.netPeerMemories.resize(c.worldSize);
    memoryFutures.resize(c.worldSize);
    connectionFutures.resize(c.worldSize);
    peerPointers.resize(c.worldSize);
    for (int rank = 0; rank < c.worldSize; ++rank) {
      if (rank == c.rank) continue;
      if (isNet(rank)) {
        if (!isRail(rank)) continue;
        EndpointConfig endpoint;
        endpoint.transport = railTransport;
        endpoint.ib.mode = EndpointConfig::Ib::Mode::Device;
        connectionFutures[rank] = p.communicator->connect(endpoint, rank, BootstrapTag + 2);
        for (auto& futures : extraConnectionFutures) {
          futures.resize(c.worldSize);
          futures[rank] = p.communicator->connect(endpoint, rank, BootstrapTag + 2);
        }
        p.communicator->sendMemory(p.netMemory, rank, BootstrapTag + 3);
        memoryFutures[rank] = p.communicator->recvMemory(rank, BootstrapTag + 3);
        continue;
      }
      connectionFutures[rank] = p.communicator->connect(Transport::CudaIpc, rank, BootstrapTag);
      p.communicator->sendMemory(p.localMemory, rank, BootstrapTag + 1);
      memoryFutures[rank] = p.communicator->recvMemory(rank, BootstrapTag + 1);
      if (p.netLayout.bytes) {
        p.communicator->sendMemory(p.netIpc, rank, BootstrapTag + 5);
        netRackFutures[rank] = p.communicator->recvMemory(rank, BootstrapTag + 5);
      }
    }
  });
  std::vector<std::vector<std::shared_future<Semaphore>>> extraSemaphoreFutures(
      p.netQps - 1, std::vector<std::shared_future<Semaphore>>(c.worldSize));
  collectiveCheck(comm, "peer mapping", [&] {
    if (nNet) semaphoreFutures.resize(c.worldSize);
    for (int rank = 0; rank < c.worldSize; ++rank) {
      if (isNet(rank) && !isRail(rank)) {
        peerPointers[rank] = 0;
        continue;
      }
      if (isNet(rank)) {
        p.netConnections.push_back(connectionFutures[rank].get());
        p.netPeerMemories[rank] = memoryFutures[rank].get();
        if (p.netPeerMemories[rank].size() != p.netLayout.bytes)
          throw std::runtime_error("MegaMoE could not register a matching network peer workspace");
        semaphoreFutures[rank] = p.communicator->buildSemaphore(p.netConnections.back(), rank, BootstrapTag + 4);
        for (int qp = 1; qp < p.netQps; ++qp) {
          p.netConnections.push_back(extraConnectionFutures[qp - 1][rank].get());
          extraSemaphoreFutures[qp - 1][rank] =
              p.communicator->buildSemaphore(p.netConnections.back(), rank, BootstrapTag + 4);
        }
        peerPointers[rank] = 0;
        continue;
      }
      if (rank != c.rank) {
        p.connections.push_back(connectionFutures[rank].get());
        p.peerMemories[rank] = memoryFutures[rank].get();
        if (p.netLayout.bytes) {
          p.netPeerMemories[rank] = netRackFutures[rank].get();
          if (!p.netPeerMemories[rank].data() || p.netPeerMemories[rank].size() != p.netLayout.bytes)
            throw std::runtime_error("MegaMoE could not map a matching CudaIpc peer network workspace");
        }
      }
      if (!p.peerMemories[rank].data() || p.peerMemories[rank].size() != p.layout.bytes)
        throw std::runtime_error("MegaMoE could not map a matching CudaIpc peer workspace");
      peerPointers[rank] = reinterpret_cast<uint64_t>(p.peerMemories[rank].data());
    }
  });
  if (p.netLayout.bytes) {
    collectiveCheck(comm, "network channel setup", [&] {
      std::vector<NetChannel> channels(size_t(p.netQps) * nNet);
      for (int qp = 0; qp < p.netQps; ++qp) {
        for (int rank = 0; rank < c.worldSize; ++rank) {
          if (!isRail(rank)) continue;
          auto semaphore = std::make_shared<PortDevice2DeviceSemaphore>(
              (qp ? extraSemaphoreFutures[qp - 1][rank] : semaphoreFutures[rank]).get());
          p.netPortChannels.emplace_back(semaphore, p.netPeerMemories[rank], p.netMemory);
          channels[size_t(qp) * nNet + rackIndex(rank)] =
              p.netPortChannels.back().deviceHandle<PortChannelBackend::Device>();
        }
      }
      p.netChannels = mscclpp::detail::gpuCallocShared<NetChannel>(channels.size());
      MSCCLPP_CUDATHROW(cudaMemcpyAsync(p.netChannels.get(), channels.data(), channels.size() * sizeof(NetChannel),
                                        cudaMemcpyHostToDevice, stream));
      std::vector<uint64_t> rackBases(p.rackSize);
      for (int lane = 0; lane < p.rackSize; ++lane) {
        const int rank = rackBegin + lane;
        rackBases[lane] =
            reinterpret_cast<uint64_t>(rank == c.rank ? p.netBuffer->data() : p.netPeerMemories[rank].data());
      }
      p.netRackBases = mscclpp::detail::gpuCallocShared<uint64_t>(p.rackSize);
      MSCCLPP_CUDATHROW(cudaMemcpyAsync(p.netRackBases.get(), rackBases.data(), rackBases.size() * sizeof(uint64_t),
                                        cudaMemcpyHostToDevice, stream));
      MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));
    });
  }
  collectiveCheck(comm, "plan creation", [&] {
    MSCCLPP_CUDATHROW(cudaMemcpyAsync(p.peerBases.get(), peerPointers.data(), c.worldSize * sizeof(uint64_t),
                                      cudaMemcpyHostToDevice, stream));
    MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));
    const NetPlan net{p.rackSize,           p.netBuffer ? p.netBuffer->data() : nullptr,
                      p.netChannels.get(),  p.netQps,
                      p.netRackBases.get(), info.chunkTokens};
    if (p.module) {
      p.jitPlan = std::make_unique<JitPlan>(p.module);
      const auto config = jitConfig(c);
      const auto weights = jitWeights(packed);
      char error[ErrorCapacity]{};
      if (p.module->createPlanNet) {
        const MegaMoeJitNetV3 jitNet{net.rackSize, net.qps,      net.chunkTokens, p.netLayout.bytes,
                                     net.buffer,   net.channels, net.rackBases};
        checkJit(p.module->createPlanNet(&config, p.symmetric->data(), p.peerBases.get(), p.workspace.get(), &weights,
                                         &jitNet, &p.jitPlan->handle, error, sizeof(error)),
                 error, "plan creation");
      } else {
        checkJit(p.module->api->createPlan(&config, p.symmetric->data(), p.peerBases.get(), p.workspace.get(), &weights,
                                           &p.jitPlan->handle, error, sizeof(error)),
                 error, "plan creation");
      }
      if (!p.jitPlan->handle) throw std::runtime_error("MegaMoE JIT module returned a null plan");
    } else {
      p.plan = createKernelPlan(c, p.symmetric->data(), p.peerBases.get(), p.workspace.get(), packed, &net);
      p.resources.ctas = kernelPlanCtaCount(*p.plan);
      p.resources.sharedBytes = kernelPlanSharedBytes(*p.plan);
    }
  });
}

MegaMoeContext::~MegaMoeContext() = default;
const Config& MegaMoeContext::config() const { return impl_->config; }
int MegaMoeContext::device() const { return impl_->device; }
void* MegaMoeContext::input() const { return impl_->symmetric->data() + impl_->layout.input; }
void* MegaMoeContext::topkIds() const { return impl_->symmetric->data() + impl_->layout.topkIds; }
void* MegaMoeContext::topkWeights() const { return impl_->symmetric->data() + impl_->layout.topkWeights; }
Weights MegaMoeContext::weights() const {
  return Weights{impl_->weightBuffers[0].get(), impl_->weightBuffers[1].get(), impl_->weightBuffers[2].get(),
                 impl_->weightBuffers[3].get()};
}
std::array<size_t, 4> MegaMoeContext::weightBytes() const { return impl_->weightBufferBytes; }
int MegaMoeContext::ctaCount() const { return impl_->resources.ctas; }
size_t MegaMoeContext::sharedBytes() const { return impl_->resources.sharedBytes; }
size_t MegaMoeContext::symmetricBytes() const { return impl_->layout.bytes; }
size_t MegaMoeContext::privateBytes() const { return impl_->workspaceBytes; }
int MegaMoeContext::ranksPerRack() const { return impl_->rackSize; }
size_t MegaMoeContext::networkBytes() const { return impl_->netLayout.bytes; }
const std::string& MegaMoeContext::kernelId() const { return impl_->kernelId; }
int MegaMoeContext::kernelTileM() const {
  if (impl_->module) return impl_->module->api->tileM;
  return W4TileM;
}
int MegaMoeContext::kernelClusterSize() const {
  if (impl_->module) return impl_->module->api->clusterSize;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4ClusterSize : 2;
}
int MegaMoeContext::kernelTileN() const {
  if (impl_->module) return impl_->module->api->tileN;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4TileN : W8TileN;
}
int MegaMoeContext::kernelTileK() const {
  if (impl_->module) return impl_->module->api->tileK;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4TileK : 128;
}
int MegaMoeContext::kernelLoadStages() const {
  if (impl_->module) return impl_->module->api->loadStages;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4LoadStages : W8LoadStages;
}
int MegaMoeContext::kernelTransformStages() const {
  if (impl_->module) return impl_->module->transformStages;
  return config().weightDtype == WeightDtype::Mxfp4 ? 0 : W8TransformStages;
}
int MegaMoeContext::kernelNumWarps() const {
  if (impl_->module) return impl_->module->api->numWarps;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4NumWarps : W8A16WarpSchedule<false>::NumWarps;
}
int MegaMoeContext::kernelTransferRegisters() const {
  if (impl_->module) return impl_->module->api->transferRegisters;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4TransferRegisters : 32;
}
int MegaMoeContext::kernelLoadWarps() const {
  if (impl_->module) return impl_->module->api->loadWarps;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4LoadWarps : 2;
}
int MegaMoeContext::kernelEpilogueTokens() const {
  if (impl_->module) return impl_->module->api->epilogueTokens;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4EpilogueTokens : 32;
}
int MegaMoeContext::kernelEpilogueWarps() const {
  if (impl_->module) return impl_->module->api->epilogueWarps;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4EpilogueWarps : 4;
}
int MegaMoeContext::kernelEpilogueRegisters() const {
  if (impl_->module) return impl_->module->api->epilogueRegisters;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4EpilogueRegisters : 224;
}
int MegaMoeContext::kernelDispatchChunk() const {
  if (impl_->module) return impl_->module->api->dispatchChunk;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4DispatchChunk : W8DispatchChunk;
}
int MegaMoeContext::kernelDispatchWarps() const {
  if (impl_->module) return impl_->module->api->dispatchWarps;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4DispatchWarps : 4;
}
int MegaMoeContext::kernelDispatchStages() const {
  if (impl_->module) return impl_->module->api->dispatchStages;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4DispatchStages : W8DispatchStages;
}
bool MegaMoeContext::kernelFixedTokenCount() const {
  if (impl_->module) return impl_->module->fixedTokenCount;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4FixedTokenCount : W8FixedTokenCount;
}
bool MegaMoeContext::kernelExpertMajorTasks() const {
  if (impl_->module) return (impl_->module->optimizationFlags & MSCCLPP_MEGAMOE_JIT_EXPERT_MAJOR_TASKS) != 0;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4ExpertMajorTasks : W8ExpertMajorTasks;
}
bool MegaMoeContext::kernelCacheWeights() const {
  if (impl_->module) return (impl_->module->optimizationFlags & MSCCLPP_MEGAMOE_JIT_CACHE_WEIGHTS) != 0;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4CacheWeights : W8CacheWeights;
}
bool MegaMoeContext::kernelAdaptiveCacheWeights() const {
  if (impl_->module) return (impl_->module->optimizationFlags & MSCCLPP_MEGAMOE_JIT_ADAPTIVE_CACHE_WEIGHTS) != 0;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4AdaptiveCacheWeights : W8AdaptiveCacheWeights;
}
bool MegaMoeContext::kernelBalancedTokenTiles() const {
  if (impl_->module) return (impl_->module->optimizationFlags & MSCCLPP_MEGAMOE_JIT_BALANCED_TOKEN_TILES) != 0;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4BalancedTokenTiles : W8BalancedTokenTiles;
}
int MegaMoeContext::kernelBalancedTokenAlignment() const {
  if (impl_->module) {
    // N256 has a 240-row cap and used 16-row alignment even before the explicit JIT flag.
    if (kernelTileN() == 256) return 16;
    return (impl_->module->optimizationFlags & MSCCLPP_MEGAMOE_JIT_BALANCED_TOKEN_ALIGNMENT_16) ? 16 : 32;
  }
  return config().weightDtype == WeightDtype::Mxfp4 ? W4BalancedTokenAlignment : W8BalancedTokenAlignment;
}
bool MegaMoeContext::kernelOffloadOutputStore() const {
  if (impl_->module) return (impl_->module->optimizationFlags & MSCCLPP_MEGAMOE_JIT_OFFLOAD_OUTPUT_STORE) != 0;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4OffloadOutputStore : false;
}
bool MegaMoeContext::kernelSpreadClusterScheduling() const {
  if (impl_->module) return (impl_->module->optimizationFlags & MSCCLPP_MEGAMOE_JIT_SPREAD_CLUSTER_SCHEDULING) != 0;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4SpreadClusterScheduling : W8SpreadClusterScheduling;
}
bool MegaMoeContext::kernelDynamicScheduling() const {
  if (impl_->module) return (impl_->module->optimizationFlags & MSCCLPP_MEGAMOE_JIT_DYNAMIC_SCHEDULING) != 0;
  return useDynamicScheduling(config().weightDtype);
}
bool MegaMoeContext::kernelBulkReduceCombine() const {
  if (interRack(config())) return false;
  if (impl_->module) return (impl_->module->optimizationFlags & MSCCLPP_MEGAMOE_JIT_BULK_REDUCE_COMBINE) != 0;
  return config().weightDtype == WeightDtype::Mxfp4 ? W4BulkReduceCombine : false;
}

size_t MegaMoeContext::validateForward(const void* x, void* output, int tokens) const {
  int device;
  MSCCLPP_CUDATHROW(cudaGetDevice(&device));
  if (device != impl_->device) throw std::invalid_argument("MegaMoE forward must use the context's CUDA device");
  if (tokens < 0 || tokens > config().maxTokens)
    throw std::invalid_argument("MegaMoE numTokens exceeds the configured capacity");
  size_t inputBytes = size_t(tokens) * config().hidden * 2;
  size_t outputBytes =
      config().computeOnly ? size_t(config().worldSize) * tokens * config().topK * config().hidden * 2 : inputBytes;
  if ((tokens && (!x || !output)) || overlaps(output, outputBytes, impl_->symmetric->data(), impl_->layout.bytes))
    throw std::invalid_argument("MegaMoE requires non-null arrays and output disjoint from the registered workspace");
  return inputBytes;
}

void MegaMoeContext::forward(const void* x, const int32_t* ids, const float* scores, void* output, int tokens,
                             cudaStream_t stream, bool signalStart, const uint8_t* inputScales) {
  const size_t inputBytes = validateForward(x, output, tokens);
  const size_t routingBytes = size_t(tokens) * config().topK * 4;
  if (tokens && (!ids || (!config().combineRouteWeights && !scores)))
    throw std::invalid_argument("MegaMoE routing arrays must be non-null");
  if (config().computeOnly && tokens && config().weightDtype == WeightDtype::Mxfp4 &&
      config().activationDtype == ActivationDtype::Mxfp8 && !inputScales)
    throw std::invalid_argument("MegaMoE computeOnly W4A8 MXFP8 requires inputScales");
  const bool isW4 = config().weightDtype == WeightDtype::Mxfp4;
  const bool local = !isW4 && !config().combineRouteWeights && config().worldSize == 1 && config().numExperts == 1 &&
                     config().topK == 1;
  // Cross-input aliases require the original ordered copies rather than concurrent staging.
  const bool fusedStage =
      !local && !config().computeOnly && !overlaps(x, inputBytes, topkIds(), routingBytes) &&
      !overlaps(x, inputBytes, topkWeights(), routingBytes) && !overlaps(ids, routingBytes, input(), inputBytes) &&
      !overlaps(ids, routingBytes, topkWeights(), routingBytes) &&
      !overlaps(scores, routingBytes, input(), inputBytes) && !overlaps(scores, routingBytes, topkIds(), routingBytes);
  if (!config().computeOnly) {
    if (!isW4) {
      stage(input(), x, inputBytes, stream);
      if (fusedStage) {
        validateStage(topkIds(), ids, routingBytes);
        validateStage(topkWeights(), scores, routingBytes);
      } else {
        stage(topkIds(), ids, routingBytes, stream);
        stage(topkWeights(), scores, routingBytes, stream);
      }
    } else if (fusedStage) {
      validateStage(input(), x, inputBytes);
      validateStage(topkIds(), ids, routingBytes);
      validateStage(topkWeights(), scores, routingBytes);
      if (tokens && (reinterpret_cast<uintptr_t>(x) & 15))
        throw std::invalid_argument("MegaMoE W4A8 direct input must be 16-byte aligned");
    } else {
      stage(input(), x, inputBytes, stream);
      stage(topkIds(), ids, routingBytes, stream);
      stage(topkWeights(), scores, routingBytes, stream);
    }
  }
  impl_->startRecorded = false;
  if (signalStart) {
    MSCCLPP_CUDATHROW(cudaMemsetAsync(impl_->kernelEntrySignal.get(), 0, sizeof(uint32_t), stream));
    MSCCLPP_CUDATHROW(cudaEventRecord(impl_->startResetEvent, stream));
  }
  auto* signal = signalStart ? impl_->kernelEntrySignal.get() : nullptr;
  // Fused staging and computeOnly hand the caller arrays directly to the kernels.
  const bool directLaunch = fusedStage || config().computeOnly;
  const void* launchInput = directLaunch ? x : nullptr;
  const int32_t* launchIds = directLaunch ? ids : nullptr;
  const float* launchScores = directLaunch ? scores : nullptr;
  if (impl_->jitPlan) {
    char error[ErrorCapacity]{};
    checkJit(impl_->module->launchDirect(impl_->jitPlan->handle, launchInput, inputScales, launchIds, launchScores,
                                         tokens, output, stream, signal, error, sizeof(error)),
             error, "launch");
  } else if (isW4) {
    launchW4A8(impl_->plan, launchInput, launchIds, launchScores, tokens, output, stream, signal, inputScales);
  } else {
    launchW8A16(impl_->plan, launchIds, launchScores, tokens, output, stream, signal, launchInput);
  }
  impl_->startRecorded = signalStart;
}

void MegaMoeContext::forwardShared(const void* x, void* output, int tokens, cudaStream_t stream) {
  if (config().weightDtype != WeightDtype::Mxfp8 || config().worldSize != 1 || config().numExperts != 1 ||
      config().topK != 1)
    throw std::invalid_argument(
        "MegaMoE forwardShared requires weightDtype=Mxfp8, worldSize=1, numExperts=1, and topK=1");
  const size_t inputBytes = validateForward(x, output, tokens);
  stage(input(), x, inputBytes, stream);
  impl_->startRecorded = false;
  launchSharedExpert(impl_->plan, tokens, output, stream);
}

void MegaMoeContext::packIntoWeightBuffers(const Weights& weights, cudaStream_t stream) {
  Weights packed{impl_->weightBuffers[0].get(), impl_->weightBuffers[1].get(), impl_->weightBuffers[2].get(),
                 impl_->weightBuffers[3].get()};
  if (impl_->module) {
    const auto config = jitConfig(impl_->config);
    const auto source = jitWeights(weights);
    const auto destination = jitWeights(packed);
    char error[ErrorCapacity]{};
    checkJit(impl_->module->api->packWeights(&config, &source, &destination, stream, error, sizeof(error)), error,
             "weight packing");
  } else {
    packWeights(impl_->config, weights, packed, stream);
  }
}

void MegaMoeContext::updateWeights(const Weights& weights, cudaStream_t stream) {
  int device;
  MSCCLPP_CUDATHROW(cudaGetDevice(&device));
  if (device != impl_->device) throw std::invalid_argument("MegaMoE updateWeights must use the context's CUDA device");
  if (!weights.fc1 || !weights.fc1Scale || !weights.fc2 || !weights.fc2Scale)
    throw std::invalid_argument("MegaMoE weight buffers must be non-null");
  const std::array<const void*, 4> sources{weights.fc1, weights.fc1Scale, weights.fc2, weights.fc2Scale};
  for (size_t i = 0; i < sources.size(); ++i) {
    for (size_t j = 0; j < impl_->weightBuffers.size(); ++j) {
      if (overlaps(sources[i], impl_->weightBufferBytes[i], impl_->weightBuffers[j].get(), impl_->weightBufferBytes[j]))
        throw std::invalid_argument("MegaMoE updateWeights source buffers must not alias internal packed weights");
    }
  }
  packIntoWeightBuffers(weights, stream);
}

void MegaMoeContext::waitUntilStarted(cudaStream_t stream) {
  int device;
  MSCCLPP_CUDATHROW(cudaGetDevice(&device));
  if (device != impl_->device) throw std::invalid_argument("MegaMoE start wait must use the context's CUDA device");
  if (!impl_->startRecorded)
    throw std::invalid_argument("MegaMoE waitUntilStarted requires a preceding signalStart forward");
  MSCCLPP_CUDATHROW(cudaStreamWaitEvent(stream, impl_->startResetEvent, 0));
  MSCCLPP_CUTHROW(cuStreamWaitValue32(stream, reinterpret_cast<CUdeviceptr>(impl_->kernelEntrySignal.get()), 1,
                                      CU_STREAM_WAIT_VALUE_EQ));
}

}  // namespace mscclpp::megamoe
