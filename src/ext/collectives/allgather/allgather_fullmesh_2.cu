// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "allgather/allgather_fullmesh_2.hpp"
#include "collective_utils.hpp"
#include "logger.hpp"

namespace mscclpp {
namespace collective {

// Copies `bytes` (a multiple of 4) with the threads of a warp. Unlike mscclpp::copy<16>(), it does not require `dst`
// and `src` to have the same offset from a 16-byte boundary. Each rank makes this choice from its own addresses, so it
// stays correct when the ranks' buffers are aligned differently.
MSCCLPP_DEVICE_INLINE void copyAnyAlignment(char* dst, char* src, size_t bytes, uint32_t threadId,
                                            uint32_t numThreads) {
  const uintptr_t misalignment = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
  if (((misalignment | bytes) % 16) == 0) {
    mscclpp::copy<16, false>(dst, src, bytes, threadId, numThreads);
  } else if (misalignment % sizeof(int) == 0) {
    mscclpp::copy<4, true>(dst, src, bytes, threadId, numThreads);
  } else {
    mscclpp::detail::copy<char>(dst, src, bytes, threadId, numThreads);
  }
}

template <bool IsOutOfPlace>
__global__ void __launch_bounds__(1024, 1)
    allgatherFullmesh2(void* sendbuff, mscclpp::DeviceHandle<mscclpp::MemoryChannel>* memoryChannels,
                       size_t channelOutOffset, size_t rank, [[maybe_unused]] size_t worldSize,
                       size_t nRanksPerIpcDomain, size_t nelemsPerGPU) {
  const size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
  const size_t lid = tid % WARP_SIZE;
  const size_t wid = tid / WARP_SIZE;
  const size_t nPeer = nRanksPerIpcDomain - 1;

  // Round down to multiple of peer count.
  const size_t nThread = (blockDim.x * gridDim.x) / WARP_SIZE / nPeer * nPeer * WARP_SIZE;
  bool isWorker = tid < nThread;
  const size_t nWarp = nThread / WARP_SIZE;
  const size_t chanOffset = nPeer * blockIdx.x;
  auto memChans = memoryChannels + chanOffset;

  if (threadIdx.x < nPeer) {
    memChans[threadIdx.x].relaxedSignal();
    memChans[threadIdx.x].wait();
  }
  __syncthreads();

  if (isWorker) {
    const size_t bytesPerGPU = nelemsPerGPU * sizeof(int);
    const size_t bytes = bytesPerGPU * nPeer;
    size_t unitBytesPerThread;
    if (bytes >= nThread * 64) {
      unitBytesPerThread = 64;
    } else {
      unitBytesPerThread = 16;
    }
    const size_t unitBytesPerWarp = unitBytesPerThread * WARP_SIZE;
    const size_t unitBytes = unitBytesPerWarp * nWarp;
    const size_t nLoop = bytes / unitBytes;
    constexpr size_t minLocalCopyBytesPerWarp = 16 * WARP_SIZE;
    size_t localCopyBytesPerWarp = ((unitBytesPerWarp + nPeer - 1) / nPeer + 15) / 16 * 16;
    localCopyBytesPerWarp =
        (localCopyBytesPerWarp > minLocalCopyBytesPerWarp) ? localCopyBytesPerWarp : minLocalCopyBytesPerWarp;

    if (nLoop > 0) {
      // First loop unrolling
      const size_t peerIdx = wid % nPeer;
      const size_t chunkIdx = wid / nPeer;
      const size_t offset = bytesPerGPU * rank + chunkIdx * unitBytesPerWarp;
      if constexpr (IsOutOfPlace) {
        char* dst = reinterpret_cast<char*>(memChans[peerIdx].dst_);
        char* src = reinterpret_cast<char*>(memChans[peerIdx].src_);
        char* buff = reinterpret_cast<char*>(sendbuff);
        const size_t offsetWithinRank = chunkIdx * unitBytesPerWarp;
        copyAnyAlignment(dst + offset + channelOutOffset, buff + offsetWithinRank, unitBytesPerWarp, lid, WARP_SIZE);
        const size_t localOffset = wid * localCopyBytesPerWarp;
        if (localOffset < bytesPerGPU) {
          const size_t nBytes = min(localCopyBytesPerWarp, bytesPerGPU - localOffset);
          copyAnyAlignment(src + bytesPerGPU * rank + localOffset + channelOutOffset, buff + localOffset, nBytes, lid,
                           WARP_SIZE);
        }
      } else {
        char* dst = reinterpret_cast<char*>(memChans[peerIdx].dst_);
        char* src = reinterpret_cast<char*>(memChans[peerIdx].src_);
        copyAnyAlignment(dst + offset + channelOutOffset, src + offset + channelOutOffset, unitBytesPerWarp, lid,
                         WARP_SIZE);
      }
    }

    for (size_t i = 1; i < nLoop; ++i) {
      const size_t gWid = wid + i * nWarp;
      const size_t peerIdx = gWid % nPeer;
      const size_t chunkIdx = gWid / nPeer;
      const size_t offset = bytesPerGPU * rank + chunkIdx * unitBytesPerWarp;
      if constexpr (IsOutOfPlace) {
        char* dst = reinterpret_cast<char*>(memChans[peerIdx].dst_);
        char* src = reinterpret_cast<char*>(memChans[peerIdx].src_);
        char* buff = reinterpret_cast<char*>(sendbuff);
        const size_t offsetWithinRank = chunkIdx * unitBytesPerWarp;
        copyAnyAlignment(dst + offset + channelOutOffset, buff + offsetWithinRank, unitBytesPerWarp, lid, WARP_SIZE);
        const size_t localOffset = gWid * localCopyBytesPerWarp;
        if (localOffset < bytesPerGPU) {
          const size_t localBytes = min(localCopyBytesPerWarp, bytesPerGPU - localOffset);
          copyAnyAlignment(src + bytesPerGPU * rank + localOffset + channelOutOffset, buff + localOffset, localBytes,
                           lid, WARP_SIZE);
        }
      } else {
        char* dst = reinterpret_cast<char*>(memChans[peerIdx].dst_);
        char* src = reinterpret_cast<char*>(memChans[peerIdx].src_);
        copyAnyAlignment(dst + offset + channelOutOffset, src + offset + channelOutOffset, unitBytesPerWarp, lid,
                         WARP_SIZE);
      }
    }

    if (bytes % unitBytes > 0) {
      const size_t gWid = wid + nLoop * nWarp;
      const size_t peerIdx = gWid % nPeer;
      const size_t chunkIdx = gWid / nPeer;
      const size_t offsetWithinRank = chunkIdx * unitBytesPerWarp;
      const size_t offset = bytesPerGPU * rank + offsetWithinRank;
      const size_t remainBytes = (offsetWithinRank + unitBytesPerWarp > bytesPerGPU)
                                     ? ((bytesPerGPU > offsetWithinRank) ? (bytesPerGPU - offsetWithinRank) : 0)
                                     : unitBytesPerWarp;
      if (remainBytes > 0) {
        if constexpr (IsOutOfPlace) {
          char* dst = reinterpret_cast<char*>(memChans[peerIdx].dst_);
          char* src = reinterpret_cast<char*>(memChans[peerIdx].src_);
          char* buff = reinterpret_cast<char*>(sendbuff);
          copyAnyAlignment(dst + offset + channelOutOffset, buff + offsetWithinRank, remainBytes, lid, WARP_SIZE);
          const size_t localOffset = gWid * localCopyBytesPerWarp;
          if (localOffset < bytesPerGPU) {
            const size_t localBytes = min(localCopyBytesPerWarp, bytesPerGPU - localOffset);
            copyAnyAlignment(src + bytesPerGPU * rank + localOffset + channelOutOffset, buff + localOffset, localBytes,
                             lid, WARP_SIZE);
          }
        } else {
          char* dst = reinterpret_cast<char*>(memChans[peerIdx].dst_);
          char* src = reinterpret_cast<char*>(memChans[peerIdx].src_);
          copyAnyAlignment(dst + offset + channelOutOffset, src + offset + channelOutOffset, remainBytes, lid,
                           WARP_SIZE);
        }
      }
    }
  }

  __syncthreads();

  if (threadIdx.x < nPeer) {
    memChans[threadIdx.x].signal();
    memChans[threadIdx.x].wait();
  }
}

void AllgatherFullmesh2::initialize(std::shared_ptr<Communicator> comm) {
  this->conns_ = setupConnections(comm);
  this->memorySemaphores_ = setupMemorySemaphores(comm, this->conns_, nChannelsPerConnection_);
}

CommResult AllgatherFullmesh2::allgatherKernelFunc(const std::shared_ptr<void> ctx_void, const void* input,
                                                   void* output, size_t inputSize, cudaStream_t stream, int nBlocks,
                                                   int nThreadsPerBlock,
                                                   const std::unordered_map<std::string, uintptr_t>&) {
  auto ctx = std::static_pointer_cast<AlgorithmCtx>(ctx_void);
  std::pair<int, int> numBlocksAndThreads = {nBlocks, nThreadsPerBlock};
  const size_t nElem = inputSize / sizeof(int);
  int rank = ctx->rank;
  if (numBlocksAndThreads.first == 0 || numBlocksAndThreads.second == 0) {
    numBlocksAndThreads.second = 1024;
    numBlocksAndThreads.first = 28;
    if (inputSize <= 32 * (1 << 20)) {
      if (nElem <= 4096) {
        numBlocksAndThreads.first = 7;
      } else if (nElem <= 32768) {
        numBlocksAndThreads.first = 14;
      } else if (nElem >= 2097152) {
        numBlocksAndThreads.first = 35;
      }
    } else {
      numBlocksAndThreads.first = 35;
    }
  }
  const int nPeer = ctx->nRanksPerIpcDomain - 1;
  const int nWarp = numBlocksAndThreads.first * numBlocksAndThreads.second / WARP_SIZE;
  if (numBlocksAndThreads.first > nChannelsPerConnection_ || numBlocksAndThreads.first <= 0 ||
      numBlocksAndThreads.second <= 0) {
    WARN(ALGO, "AllgatherFullmesh2: number of blocks must be a positive multiple of peer count and no more than ",
         nChannelsPerConnection_, ", threads per block must be positive; got nBlocks=", numBlocksAndThreads.first,
         ", nThreadsPerBlock=", numBlocksAndThreads.second, ", nPeers=", nPeer);
    return CommResult::CommInvalidArgument;
  }
  if (nWarp < nPeer) {
    WARN(ALGO, "AllgatherFullmesh2: total number of warps must be no less than peer count; got nBlocks=",
         numBlocksAndThreads.first, ", nThreadsPerBlock=", numBlocksAndThreads.second, ", nPeers=", nPeer);
    return CommResult::CommInvalidArgument;
  }

  size_t channelOutOffset = *static_cast<size_t*>(ctx->extras["channel_out_offset"].get());
  if ((char*)input == (char*)output + rank * inputSize) {
    allgatherFullmesh2<false><<<numBlocksAndThreads.first, numBlocksAndThreads.second, 0, stream>>>(
        (void*)input, ctx->memoryChannelDeviceHandles.get(), channelOutOffset, ctx->rank, ctx->worldSize,
        ctx->nRanksPerIpcDomain, nElem);
  } else {
    allgatherFullmesh2<true><<<numBlocksAndThreads.first, numBlocksAndThreads.second, 0, stream>>>(
        (void*)input, ctx->memoryChannelDeviceHandles.get(), channelOutOffset, ctx->rank, ctx->worldSize,
        ctx->nRanksPerIpcDomain, nElem);
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    WARN(ALGO, "AllgatherFullmesh2 failed with error ", static_cast<int>(err));
    return CommResult::CommUnhandledCudaError;
  }
  return CommResult::CommSuccess;
}

std::shared_ptr<void> AllgatherFullmesh2::initAllgatherContext(std::shared_ptr<mscclpp::Communicator> comm, const void*,
                                                               void* output, size_t inputSize, mscclpp::DataType) {
  auto ctx = std::make_shared<AlgorithmCtx>();
  ctx->rank = comm->bootstrap()->getRank();
  ctx->worldSize = comm->bootstrap()->getNranks();
  ctx->nRanksPerIpcDomain = comm->bootstrap()->getNranksPerIpcDomain();

  // setup semaphores
  ctx->memorySemaphores = this->memorySemaphores_;

  size_t recvBytes;
  CUdeviceptr recvBasePtr;
  MSCCLPP_CUTHROW(cuMemGetAddressRange(&recvBasePtr, &recvBytes, (CUdeviceptr)output));
  size_t channelOutOffset = (char*)output - (char*)recvBasePtr;
  if (!symmetricMemory_) {
    channelOutOffset = 0;
    recvBytes = inputSize * comm->bootstrap()->getNranks();
    recvBasePtr = (CUdeviceptr)output;
  }
  ctx->extras.insert({"channel_out_offset", std::make_shared<size_t>(channelOutOffset)});

  // register the memory for the broadcast operation
  mscclpp::RegisteredMemory localMemory =
      comm->registerMemory((void*)recvBasePtr, recvBytes, mscclpp::Transport::CudaIpc);
  std::vector<mscclpp::RegisteredMemory> remoteMemories = setupRemoteMemories(comm, ctx->rank, localMemory);
  ctx->memoryChannels =
      setupMemoryChannels(this->conns_, ctx->memorySemaphores, remoteMemories, localMemory, nChannelsPerConnection_);
  ctx->memoryChannelDeviceHandles = setupMemoryChannelDeviceHandles(ctx->memoryChannels);

  // keep registered memories reference
  ctx->registeredMemories = std::move(remoteMemories);
  ctx->registeredMemories.push_back(localMemory);

  return ctx;
}

mscclpp::AlgorithmCtxKey AllgatherFullmesh2::generateAllgatherContextKey(const void*, void* output, size_t,
                                                                         mscclpp::DataType, bool symmetricMemory) {
  static int tag = 0;
  symmetricMemory_ = symmetricMemory;
  if (!symmetricMemory_) {
    // always return a new key if symmetric memory is not enabled.
    return mscclpp::AlgorithmCtxKey{nullptr, nullptr, 0, 0, tag++};
  }
  size_t recvBytes;
  CUdeviceptr recvBasePtr;
  MSCCLPP_CUTHROW(cuMemGetAddressRange(&recvBasePtr, &recvBytes, (CUdeviceptr)output));
  return mscclpp::AlgorithmCtxKey{nullptr, (void*)recvBasePtr, 0, recvBytes, 0};
}

std::shared_ptr<Algorithm> AllgatherFullmesh2::build() {
  auto self = std::make_shared<AllgatherFullmesh2>();
  return std::make_shared<NativeAlgorithm>(
      "default_allgather_fullmesh2", "allgather",
      [self](std::shared_ptr<Communicator> comm) { self->initialize(comm); },
      [self](const std::shared_ptr<void> ctx, const void* input, void* output, size_t inputSize,
             [[maybe_unused]] size_t outputSize, [[maybe_unused]] mscclpp::DataType dtype, [[maybe_unused]] ReduceOp op,
             cudaStream_t stream, int nBlocks, int nThreadsPerBlock,
             const std::unordered_map<std::string, uintptr_t>& extras,
             [[maybe_unused]] mscclpp::DataType accumDtype) -> mscclpp::CommResult {
        return self->allgatherKernelFunc(ctx, input, output, inputSize, stream, nBlocks, nThreadsPerBlock, extras);
      },
      [self](std::shared_ptr<mscclpp::Communicator> comm, const void* input, void* output, size_t inputSize,
             [[maybe_unused]] size_t outputSize,
             mscclpp::DataType dtype) { return self->initAllgatherContext(comm, input, output, inputSize, dtype); },
      [self](const void* input, void* output, size_t inputSize, [[maybe_unused]] size_t outputSize,
             mscclpp::DataType dtype, bool symmetricMemory) {
        return self->generateAllgatherContextKey(input, output, inputSize, dtype, symmetricMemory);
      });
}

}  // namespace collective
}  // namespace mscclpp
