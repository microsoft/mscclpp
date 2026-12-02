// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <cstdint>
#include <mscclpp/gpu_utils.hpp>
#include <type_traits>

#include "allgather/allgather_fullmesh.hpp"
#include "collective_utils.hpp"
#include "debug.h"

namespace mscclpp {
namespace collective {

namespace {
constexpr int kMaxBlocks = 56;
constexpr int kMaxThreadsPerBlock = 1024;
constexpr int kUnrollPerThread = 4;  // int4 words each thread moves per pipeline step

// Bytes of scratch one rank's slot needs for the largest launch.
constexpr size_t kScratchBytesPerRank = sizeof(int4) * kMaxBlocks * kMaxThreadsPerBlock * kUnrollPerThread;

template <int Align>
using AlignedWordT =
    std::conditional_t<Align == 8, uint64_t,
                       std::conditional_t<Align == 4, uint32_t, std::conditional_t<Align == 2, uint16_t, uint8_t>>>;

// Load/store the i-th 16-byte word of a user buffer whose base address is aligned to Align bytes. The scratch buffer
// is always 16-byte aligned; user buffers may not be, and the alignment can differ between ranks, so each rank picks
// the access width for its own buffers without changing what is exchanged through scratch.
template <int Align>
MSCCLPP_DEVICE_INLINE int4 loadWord(const void* base, size_t i) {
  if constexpr (Align == 16) {
    return reinterpret_cast<const int4*>(base)[i];
  } else {
    using W = AlignedWordT<Align>;
    constexpr int kN = sizeof(int4) / sizeof(W);
    const W* src = reinterpret_cast<const W*>(base) + i * kN;
    int4 val;
    W* dst = reinterpret_cast<W*>(&val);
#pragma unroll
    for (int k = 0; k < kN; ++k) dst[k] = src[k];
    return val;
  }
}

template <int Align>
MSCCLPP_DEVICE_INLINE void storeWord(void* base, size_t i, const int4& val) {
  if constexpr (Align == 16) {
    reinterpret_cast<int4*>(base)[i] = val;
  } else {
    using W = AlignedWordT<Align>;
    constexpr int kN = sizeof(int4) / sizeof(W);
    W* dst = reinterpret_cast<W*>(base) + i * kN;
    const W* src = reinterpret_cast<const W*>(&val);
#pragma unroll
    for (int k = 0; k < kN; ++k) dst[k] = src[k];
  }
}

int commonAlignment(const void* a, const void* b) {
  const uintptr_t bits = reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b);
  for (int align : {16, 8, 4, 2}) {
    if (bits % align == 0) return align;
  }
  return 1;
}
}  // namespace

template <bool IsOutOfPlace, int Align>
__global__ void __launch_bounds__(1024, 1)
    allgatherFullmesh(void* buff, void* scratch, void* resultBuff, DeviceHandle<MemoryChannel>* memoryChannels,
                      int rank, int nRanksPerIpcDomain, [[maybe_unused]] int worldSize, size_t nelems) {
  const int nPeer = nRanksPerIpcDomain - 1;
  const size_t chanOffset = nPeer * blockIdx.x;
  // assume (nelems * sizeof(T)) is divisible by 16
  const size_t nInt4 = nelems * sizeof(int) / sizeof(int4);
  auto memoryChans = memoryChannels + chanOffset;

  int4* scratch4 = reinterpret_cast<int4*>(scratch);

  const size_t unitNInt4 = blockDim.x * gridDim.x;  // The number of int4 transfers at once
  const size_t nInt4PerChunk = unitNInt4 * kUnrollPerThread;
  const size_t nItrs = nInt4 / nInt4PerChunk;
  const size_t restNInt4 = nInt4 % nInt4PerChunk;
  const size_t scratchChunkRankOffset = nInt4PerChunk * rank;

  __shared__ DeviceHandle<MemoryChannel> channels[MAX_IPC_DOMAIN_NRANKS - 1];
  const int lid = threadIdx.x % WARP_SIZE;
  // Peer count may exceed WARP_SIZE on MNNVL.
  for (int i = lid; i < nPeer; i += WARP_SIZE) {
    channels[i] = memoryChans[i];
  }
  __syncwarp();
  const int tid = threadIdx.x + blockIdx.x * blockDim.x;
  // we can use double buffering to hide synchronization overhead
  for (size_t itr = 0; itr < nItrs; itr++) {
    // All warps must finish reading the previous step's scratch before the signal lets peers overwrite it.
    __syncthreads();
    if (threadIdx.x < static_cast<uint32_t>(nPeer)) {
      channels[threadIdx.x].signal();
      channels[threadIdx.x].wait();
    }
    __syncthreads();
    // Starts allgather
    for (size_t idx = tid; idx < nInt4PerChunk; idx += blockDim.x * gridDim.x) {
      int4 val = loadWord<Align>(buff, itr * nInt4PerChunk + idx);
      for (int i = 0; i < nPeer; i++) {
        const int peerIdx = (i + rank) % nPeer;
        channels[peerIdx].write(idx + scratchChunkRankOffset, val);
      }
      if constexpr (IsOutOfPlace) {
        storeWord<Align>(resultBuff, nInt4 * rank + idx + itr * nInt4PerChunk, val);
      }
    }
    // Ensure that all writes of this block have been issued before issuing the signal
    __syncthreads();
    if (threadIdx.x < static_cast<uint32_t>(nPeer)) {
      channels[threadIdx.x].signal();
      channels[threadIdx.x].wait();
    }
    __syncthreads();
    for (int peerIdx = 0; peerIdx < nPeer; peerIdx++) {
      const int remoteRank = (peerIdx < rank) ? peerIdx : peerIdx + 1;
      const int resultOffset = nInt4 * remoteRank + itr * nInt4PerChunk;
      for (size_t idx = tid; idx < nInt4PerChunk; idx += blockDim.x * gridDim.x) {
        int4 val = scratch4[nInt4PerChunk * remoteRank + idx];
        storeWord<Align>(resultBuff, resultOffset + idx, val);
      }
    }
  }

  if (restNInt4 > 0) {
    __syncthreads();  // as above: finish reading the last full step before peers reuse the slot
    if (threadIdx.x < static_cast<uint32_t>(nPeer)) {
      channels[threadIdx.x].signal();
      channels[threadIdx.x].wait();
    }
    __syncthreads();
    for (size_t idx = tid; idx < restNInt4; idx += blockDim.x * gridDim.x) {
      int4 val = loadWord<Align>(buff, nItrs * nInt4PerChunk + idx);
      for (int i = 0; i < nPeer; i++) {
        const int peerIdx = (i + rank) % nPeer;
        channels[peerIdx].write(idx + scratchChunkRankOffset, val);
      }
      if constexpr (IsOutOfPlace) {
        storeWord<Align>(resultBuff, nInt4 * rank + idx + nItrs * nInt4PerChunk, val);
      }
    }
    // Ensure that all writes of this block have been issued before issuing the signal
    __syncthreads();
    if (threadIdx.x < static_cast<uint32_t>(nPeer)) {
      channels[threadIdx.x].signal();
      channels[threadIdx.x].wait();
    }
    __syncthreads();
    for (int peerIdx = 0; peerIdx < nPeer; peerIdx++) {
      const int remoteRank = (peerIdx < rank) ? peerIdx : peerIdx + 1;
      const int resultOffset = nInt4 * remoteRank + nItrs * nInt4PerChunk;
      for (size_t idx = tid; idx < restNInt4; idx += blockDim.x * gridDim.x) {
        int4 val = scratch4[nInt4PerChunk * remoteRank + idx];
        storeWord<Align>(resultBuff, resultOffset + idx, val);
      }
    }
  }
}

void AllgatherFullmesh::initialize(std::shared_ptr<mscclpp::Communicator> comm) {
  this->conns_ = setupConnections(comm);
  // Each rank's slot holds one pipeline step of the largest supported launch.
  scratchBufferSize_ = kScratchBytesPerRank * comm->bootstrap()->getNranks();
  scratch_ = mscclpp::GpuBuffer<char>(scratchBufferSize_).memory();
  scratchBuffer_ = scratch_.get();
}

CommResult AllgatherFullmesh::allgatherKernelFunc(const std::shared_ptr<void> ctx_void, const void* input, void* output,
                                                  size_t inputSize, cudaStream_t stream, int nBlocks,
                                                  int nThreadsPerBlock,
                                                  const std::unordered_map<std::string, uintptr_t>&) {
  auto ctx = std::static_pointer_cast<AlgorithmCtx>(ctx_void);
  int rank = ctx->rank;
  const size_t nElem = inputSize / sizeof(int);
  std::pair<int, int> numBlocksAndThreads = {nBlocks, nThreadsPerBlock};
  if (numBlocksAndThreads.first == 0 || numBlocksAndThreads.second == 0) {
    numBlocksAndThreads = {kMaxBlocks, kMaxThreadsPerBlock};
  }
  if (numBlocksAndThreads.first > kMaxBlocks || numBlocksAndThreads.second > kMaxThreadsPerBlock) {
    WARN(
        "AllgatherFullmesh: number of blocks must be no more than %d and threads per block must be no more than %d; "
        "got nBlocks=%d, nThreadsPerBlock=%d",
        kMaxBlocks, kMaxThreadsPerBlock, numBlocksAndThreads.first, numBlocksAndThreads.second);
    return CommResult::CommInvalidArgument;
  }
  if (numBlocksAndThreads.second % WARP_SIZE != 0) {
    WARN("AllgatherFullmesh: threads per block must be a multiple of warp size %d", WARP_SIZE);
    return CommResult::CommInvalidArgument;
  }
  const bool outOfPlace = (char*)input != (char*)output + rank * inputSize;
  auto launch = [&](auto outOfPlaceTag, auto alignTag) {
    constexpr bool kOutOfPlace = decltype(outOfPlaceTag)::value;
    constexpr int kAlign = decltype(alignTag)::value;
    allgatherFullmesh<kOutOfPlace, kAlign><<<numBlocksAndThreads.first, numBlocksAndThreads.second, 0, stream>>>(
        (void*)input, this->scratchBuffer_, (void*)output, ctx->memoryChannelDeviceHandles.get(), rank,
        ctx->nRanksPerIpcDomain, ctx->worldSize, nElem);
  };
  auto launchAligned = [&](auto outOfPlaceTag) {
    switch (commonAlignment(input, output)) {
      case 16:
        launch(outOfPlaceTag, std::integral_constant<int, 16>{});
        break;
      case 8:
        launch(outOfPlaceTag, std::integral_constant<int, 8>{});
        break;
      case 4:
        launch(outOfPlaceTag, std::integral_constant<int, 4>{});
        break;
      case 2:
        launch(outOfPlaceTag, std::integral_constant<int, 2>{});
        break;
      default:
        launch(outOfPlaceTag, std::integral_constant<int, 1>{});
        break;
    }
  };
  if (outOfPlace) {
    launchAligned(std::true_type{});
  } else {
    launchAligned(std::false_type{});
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    WARN("AllgatherFullmesh failed with error %d", err);
    return mscclpp::CommResult::CommInternalError;
  }
  return mscclpp::CommResult::CommSuccess;
}

std::shared_ptr<void> AllgatherFullmesh::initAllgatherContext(std::shared_ptr<Communicator> comm, const void* input,
                                                              void*, size_t inputSize, DataType) {
  auto ctx = std::make_shared<AlgorithmCtx>();
  ctx->rank = comm->bootstrap()->getRank();
  ctx->worldSize = comm->bootstrap()->getNranks();
  ctx->nRanksPerIpcDomain = comm->bootstrap()->getNranksPerIpcDomain();

  // setup semaphores
  ctx->memorySemaphores = setupMemorySemaphores(comm, this->conns_, kMaxBlocks);

  // register the memory for the broadcast operation
  RegisteredMemory localMemory = comm->registerMemory((void*)input, inputSize, Transport::CudaIpc);
  RegisteredMemory scratchMemory = comm->registerMemory(this->scratchBuffer_, scratchBufferSize_, Transport::CudaIpc);
  std::vector<RegisteredMemory> remoteMemories = setupRemoteMemories(comm, ctx->rank, scratchMemory);

  // setup channels
  ctx->memoryChannels =
      setupMemoryChannels(this->conns_, ctx->memorySemaphores, remoteMemories, localMemory, kMaxBlocks);
  ctx->memoryChannelDeviceHandles = setupMemoryChannelDeviceHandles(ctx->memoryChannels);

  // keep registered memories reference
  ctx->registeredMemories = std::move(remoteMemories);
  ctx->registeredMemories.push_back(localMemory);
  ctx->registeredMemories.push_back(scratchMemory);

  return ctx;
}

AlgorithmCtxKey AllgatherFullmesh::generateAllgatherContextKey(const void*, void*, size_t, DataType, bool) {
  // always return same key, non-zero copy algo
  return AlgorithmCtxKey{nullptr, nullptr, 0, 0, 0};
}

std::shared_ptr<Algorithm> AllgatherFullmesh::build() {
  auto self = std::make_shared<AllgatherFullmesh>(reinterpret_cast<uintptr_t>(scratchBuffer_), scratchBufferSize_);
  return std::make_shared<mscclpp::NativeAlgorithm>(
      "default_allgather_fullmesh", "allgather",
      [self](std::shared_ptr<mscclpp::Communicator> comm) { self->initialize(comm); },
      [self](const std::shared_ptr<void> ctx, const void* input, void* output, size_t inputSize,
             [[maybe_unused]] size_t outputSize, [[maybe_unused]] DataType dtype, [[maybe_unused]] ReduceOp op,
             cudaStream_t stream, int nBlocks, int nThreadsPerBlock,
             const std::unordered_map<std::string, uintptr_t>& extras,
             [[maybe_unused]] DataType accumDtype) -> CommResult {
        return self->allgatherKernelFunc(ctx, input, output, inputSize, stream, nBlocks, nThreadsPerBlock, extras);
      },
      [self](std::shared_ptr<mscclpp::Communicator> comm, const void* input, void* output, size_t inputSize,
             [[maybe_unused]] size_t outputSize,
             DataType dtype) { return self->initAllgatherContext(comm, input, output, inputSize, dtype); },
      [self](const void* input, void* output, size_t inputSize, [[maybe_unused]] size_t outputSize, DataType dtype,
             bool symmetricMemory) {
        return self->generateAllgatherContextKey(input, output, inputSize, dtype, symmetricMemory);
      });
}
}  // namespace collective
}  // namespace mscclpp
