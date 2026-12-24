// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "algorithm_selector.hpp"

#include <cstdint>
#include <mscclpp/env.hpp>
#include <mscclpp/utils.hpp>

#include "collective_utils.hpp"
#include "debug.h"

namespace mscclpp {
namespace nccl {

static bool isNvlsSupportedForDataType(const AlgorithmSelectorConfig& config, DataType dtype) {
  bool nvlsSupported = config.nvlsSupported;

  // NVLS does not support uint8_t (no hardware support for byte-level reduction)
  // NVLS also does not support float8_e4m3b15 (software-defined type with no hardware NVLS reduction support)
  if (dtype == DataType::UINT8 || dtype == DataType::FLOAT8_E4M3B15) {
    return false;
  }

  if (!collective::isFp8DataType(dtype)) {
    return nvlsSupported;
  }

#if !defined(__HIP_PLATFORM_AMD__)
  if (!collective::isNativeFp8DataType(dtype)) {
    return false;
  }
  return nvlsSupported && config.fp8NvlsSupported;
#else
  return nvlsSupported;
#endif
}

// The allpair packet allreduce kernel moves whole 4-byte words, the NVLS packet kernel gives every rank the same whole
// number of 4-byte words, and the packet kernel gives every rank the same whole number of 8-byte packets. For any other
// size they do not reduce exactly: a tail of the message is skipped, or read and written past the end of the buffers.
// Such requests are not sent to these kernels. The checks use only the message size and the number of ranks, which are
// the same on every rank, so every rank gets the same answer. The buffer addresses can differ between ranks, so they
// are not used.
static bool isAllpairPacketAllreduceLayout(const CollectiveRequest& request) {
  constexpr size_t wordBytes = sizeof(uint32_t);
  return request.messageSize % wordBytes == 0;
}

static bool isNvlsPacketAllreduceLayout(const CollectiveRequest& request) {
  constexpr size_t wordBytes = sizeof(uint32_t);
  return request.messageSize % (wordBytes * static_cast<size_t>(request.worldSize)) == 0;
}

static bool isPacketAllreduceLayout(const CollectiveRequest& request) {
  constexpr size_t packetBytes = sizeof(uint64_t);
  return request.messageSize % (packetBytes * static_cast<size_t>(request.worldSize)) == 0;
}

bool matchExecutionPlan(std::shared_ptr<DslAlgorithm> algo, const CollectiveRequest& request) {
  // DSL execution plans don't support FP8 on either CUDA or ROCm, so leave these requests to the native algorithms.
  if (collective::isFp8DataType(request.dtype)) {
    return false;
  }
  bool worldSizeMatch = algo->constraint().worldSize == request.worldSize;
  bool ranksPerNodeMatch = algo->constraint().nRanksPerNode == request.nRanksPerNode;
  bool collectiveMatch = algo->collective() == request.collective;
  bool bufferModeMatch = algo->bufferMode() == CollectiveBufferMode::Any || request.bufferMode() == algo->bufferMode();
  size_t effectiveSize =
      (request.collective == "allgather") ? (request.messageSize * request.worldSize) : request.messageSize;
  bool minSizeMatch = effectiveSize >= algo->messageRange().first;
  bool maxSizeMatch = effectiveSize <= algo->messageRange().second;
  bool result =
      worldSizeMatch && ranksPerNodeMatch && collectiveMatch && bufferModeMatch && minSizeMatch && maxSizeMatch;
  return result;
}

static std::shared_ptr<Algorithm> selectSingleNodeAllreduceBlackwell(
    const std::unordered_map<std::string, std::shared_ptr<Algorithm>>& algoMap, const CollectiveRequest& request,
    const AlgorithmSelectorConfig& config) {
  const size_t messageSize = request.messageSize;

  const bool nvlsSupported = isNvlsSupportedForDataType(config, request.dtype);

  // Small messages use NVLS packet algorithm
  if (messageSize <= (1 << 15) && isNvlsPacketAllreduceLayout(request)) {  // <= 32KB
    return algoMap.at("default_allreduce_nvls_packet");
  }

  if (!config.symmetricMemory) {
    if (messageSize <= (1 << 21)) {  // <= 2MB
      return isPacketAllreduceLayout(request) ? algoMap.at("default_allreduce_packet") : nullptr;
    }
    if (config.inCaptureMode) {
      // CUDA graph mode: setup new connections each time (zero-copy for graph)
      return algoMap.at("default_allreduce_rsag_zero_copy");
    }
    // Non-graph mode: use non-zero-copy algorithms
    if (messageSize <= (1 << 23)) {  // <= 8MB
      return algoMap.at("default_allreduce_rsag");
    }
    return algoMap.at("default_allreduce_rsag_pipeline");
  }

  // Symmetric memory path: can use cached memory handles
  const bool useNvlsWithZeroCopy = nvlsSupported && config.isCuMemMapAllocated;
  if (messageSize <= (1 << 16) || (messageSize <= (1 << 20) && !useNvlsWithZeroCopy)) {  // <= 64KB or <= 1MB
    return isPacketAllreduceLayout(request) ? algoMap.at("default_allreduce_packet") : nullptr;
  }
  if (useNvlsWithZeroCopy) {
    return algoMap.at("default_allreduce_nvls_zero_copy");
  }

  return algoMap.at("default_allreduce_rsag_zero_copy");
}

std::shared_ptr<Algorithm> selectSingleNodeAllreduce(
    const std::unordered_map<std::string, std::shared_ptr<Algorithm>>& algoMap, const CollectiveRequest& request,
    const AlgorithmSelectorConfig& config) {
  // Use Blackwell-specific selection for compute capability 10.x
  if (config.computeCapability.first == 10) {
    return selectSingleNodeAllreduceBlackwell(algoMap, request, config);
  }

  const size_t messageSize = request.messageSize;

  // Determine NVLS availability based on data type and device capability
  const bool nvlsSupported = isNvlsSupportedForDataType(config, request.dtype);

  const bool useNvlsWithZeroCopy = nvlsSupported && config.symmetricMemory && config.isCuMemMapAllocated;

  // Very small messages: use allpair packet algorithm
  if (messageSize <= (1 << 14)) {  // <= 16KB
    return isAllpairPacketAllreduceLayout(request) ? algoMap.at("default_allreduce_allpair_packet") : nullptr;
  }
  // Small messages with NVLS support
  if (messageSize <= (1 << 15) && nvlsSupported && isNvlsPacketAllreduceLayout(request)) {  // <= 32KB
    return algoMap.at("default_allreduce_nvls_packet");
  }
  // Medium messages: use packet algorithm
  if (messageSize <= (1 << 16) || (messageSize <= (1 << 20) && !useNvlsWithZeroCopy)) {  // <= 64KB or <= 1MB
    return isPacketAllreduceLayout(request) ? algoMap.at("default_allreduce_packet") : nullptr;
  }
  // Large messages with NVLS zero-copy support
  if (nvlsSupported && useNvlsWithZeroCopy) {
    return algoMap.at("default_allreduce_nvls_zero_copy");
  }
  // Large messages with NVLS but without zero-copy
  if (nvlsSupported) {
    if (messageSize < (1 << 24)) {  // < 16MB
      return algoMap.at("default_allreduce_nvls_warp_pipeline");
    }
    return algoMap.at("default_allreduce_nvls_block_pipeline");
  }
#if defined(__HIP_PLATFORM_AMD__)
  // AMD platform: use fullmesh algorithm
  return algoMap.at("default_allreduce_fullmesh");
#else
  // NVIDIA without NVLS (e.g. A100): the same split as the Blackwell non-symmetric path. Measured on 2x A100 (NVLink)
  // against NCCL 2.29: under CUDA graph capture, rsag_zero_copy (setup paid once at capture) is 1.2-2.6x faster for
  // 1-256 MB; without capture, the scratch-based rsag (< 8 MB) and rsag_pipeline (8-32 MB) are 1.1-1.4x faster.
  // All conditions are rank-uniform. These kernels move whole 16-byte vectors, so the size must split into whole
  // vectors per rank; other sizes keep using the fallback.
  const bool wholeVectorsPerRank = messageSize % (sizeof(int4) * static_cast<size_t>(request.worldSize)) == 0;
  if (!config.symmetricMemory && wholeVectorsPerRank) {
    if (config.inCaptureMode) {
      const int n = request.nRanksPerNode;
      if (n == 2 || n == 4 || n == 8 || n == 16 || n == 32) {  // sizes rsag_zero_copy is instantiated for
        return algoMap.at("default_allreduce_rsag_zero_copy");
      }
    } else if (messageSize < (1 << 23)) {  // < 8MB
      return algoMap.at("default_allreduce_rsag");
    } else if (messageSize <= (1 << 25) && request.worldSize <= 16) {  // <= 32MB
      // One pipeline stage of rsag_pipeline grows with the rank count; with the shim's 128 MB scratch buffer, at most
      // 16 ranks leave room for at least one stage.
      return algoMap.at("default_allreduce_rsag_pipeline");
    }
  }
  // Larger non-captured messages: NCCL is on par with these algorithms, so prefer it when it is available.
  if (!config.ncclDlopenSharedLib) {
    return algoMap.at("default_allreduce_fullmesh");
  }
  return nullptr;
#endif
}

std::shared_ptr<Algorithm> selectSingleNodeAllgather(
    const std::unordered_map<std::string, std::shared_ptr<Algorithm>>& algoMap, const CollectiveRequest& request,
    [[maybe_unused]] const AlgorithmSelectorConfig& config) {
  const size_t messageSize = request.messageSize;

  // The native allgather kernels move 4-byte words and drop a shorter tail, so leave such sizes to the fallback.
  if (messageSize % sizeof(int) != 0) {
    return nullptr;
  }

  // For messages up to 32MB, use fullmesh2 algorithm
  if (messageSize <= 32 * (1 << 20)) {
    return algoMap.at("default_allgather_fullmesh2");
  }

#if defined(__HIP_PLATFORM_AMD__)
  // AMD platform always uses fullmesh2
  return algoMap.at("default_allgather_fullmesh2");
#else
  // NVIDIA: use fullmesh for large messages if no NCCL fallback is available. It moves 16-byte words, so sizes that are
  // not a multiple of 16 stay on fullmesh2.
  if (!config.ncclDlopenSharedLib) {
    return algoMap.at(messageSize % 16 == 0 ? "default_allgather_fullmesh" : "default_allgather_fullmesh2");
  }
  return nullptr;
#endif
}

std::shared_ptr<Algorithm> selectMultiNodeAlgorithm(
    const std::unordered_map<std::string, std::shared_ptr<Algorithm>>& algoMap [[maybe_unused]],
    const CollectiveRequest& request [[maybe_unused]], const AlgorithmSelectorConfig& config [[maybe_unused]]) {
  // TODO: Implement multi-node algorithm selection
  // Multi-node scenarios will need to consider:
  // 1. Multi-node NVLS (if supported by hardware)
  // 2. Multi-node IB (InfiniBand)
  // 3. Hierarchical algorithms (intra-node + inter-node)
  // 4. Network topology awareness

  // For now, return nullptr to fallback to NCCL/RCCL
  INFO(MSCCLPP_NCCL, "Multi-node collective not yet supported, fallback to nccl/rccl");
  return nullptr;
}

}  // namespace nccl
}  // namespace mscclpp
