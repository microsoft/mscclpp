// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <algorithm>
#include <type_traits>
#include <vector>

#include "allreduce/allreduce_rsag_zero_copy.hpp"
#include "allreduce/common.hpp"
#include "collective_utils.hpp"
#include "logger.hpp"

namespace mscclpp {
namespace collective {

__device__ mscclpp::DeviceSyncer globalSyncer;

// Zero-copy Reduce-Scatter + All-Gather (RSAG) allreduce.
//
// Unlike the standard RSAG which copies input into a scratch buffer first,
// this variant reads directly from peers' input buffers and writes reduced
// results directly to peers' output buffers — eliminating the need for a
// separate scratch buffer and reducing memory traffic.
//
// The algorithm runs in a single kernel with the following steps:
//
//   1. Barrier: Signal and wait on all peers to ensure input buffers are ready.
//
//   2. Reduce-Scatter: Each rank reads its assigned chunk from every peer's
//      input buffer (via CudaIpc remote memory handles), reduces all values
//      locally, then writes the reduced result to its own output buffer AND
//      directly to every peer's output buffer at the same offset.
//
//   3. Global sync + Barrier: A device-wide sync ensures all writes complete,
//      followed by a final signal/wait to guarantee all peers have finished
//      writing, making the full output buffer valid on every rank.
//
// This approach requires registering both input and output buffers as remote
// memories (2 * nPeers handles), but avoids scratch buffer allocation and
// the extra copy steps of the standard RSAG. The NRanks template
// parameter enables compile-time unrolling of peer loops (supports 2, 4, 8, 16, or 32).

template <int NRanks, ReduceOp OpType, typename T, typename AccumT = T>
__global__ void __launch_bounds__(1024, 1)
    allreduceRsAgZeroCopy(T* buff, T* scratch, T* resultBuff, DeviceHandle<BaseMemoryChannel>* memoryChannels,
                          DeviceHandle<SwitchChannel>* switchChannels, void* remoteMemories, int rank, int worldSize,
                          size_t nelems) {
  int blockId = blockIdx.x;

  assert((uintptr_t)buff % sizeof(int4) == 0);
  assert((uintptr_t)resultBuff % sizeof(int4) == 0);

  constexpr int NPeers = NRanks - 1;
  constexpr uint32_t nelemsPerInt4 = sizeof(int4) / sizeof(T);
  constexpr uint32_t outputRemoteBufferOffset = NPeers;
  uint32_t alignedNelems =
      ((nelems + NRanks - 1) / NRanks + nelemsPerInt4 - 1) / nelemsPerInt4 * nelemsPerInt4 * NRanks;
  uint32_t nelemsPerRank = alignedNelems / NRanks;
  uint32_t nInt4PerRank = nelemsPerRank / nelemsPerInt4;
  uint32_t nInt4Total = (nelems + nelemsPerInt4 - 1) / nelemsPerInt4;

  int4* resultBuff4 = reinterpret_cast<int4*>((char*)resultBuff);
  int4* buff4 = reinterpret_cast<int4*>((char*)buff);
  DeviceHandle<BaseMemoryChannel>* memoryChannelsLocal = memoryChannels + blockId * NPeers;

  uint32_t nInt4PerBlock = nInt4PerRank / gridDim.x;
  uint32_t remainderForBlock = nInt4PerRank % gridDim.x;
  uint32_t offset4 = blockId * nInt4PerBlock;
  if (blockId == (int)(gridDim.x - 1)) {
    nInt4PerBlock += remainderForBlock;
  }
  if (nInt4PerBlock == 0) return;

  if ((int)threadIdx.x < NPeers) {
    memoryChannelsLocal[threadIdx.x].relaxedSignal();
    memoryChannelsLocal[threadIdx.x].relaxedWait();
  }
  __syncthreads();
  int4 data[NPeers];
  // AccumInt4: when AccumT != T, use a wider accumulator type.
  // For AccumT == T, this is just int4 (no-op conversion).
  constexpr int nElemsPerInt4 = sizeof(int4) / sizeof(T);
  // When T == AccumT, stay with raw int4 to avoid type mismatch in identity path.
  using AccumVec = std::conditional_t<std::is_same_v<T, AccumT>, int4, mscclpp::VectorType<AccumT, nElemsPerInt4>>;
  for (uint32_t idx = threadIdx.x; idx < nInt4PerBlock; idx += blockDim.x) {
    uint32_t offset = idx + offset4 + rank * nInt4PerRank;
    if (offset >= nInt4Total) continue;
    int4 tmp_raw = buff4[offset];
#pragma unroll
    for (int i = 0; i < NPeers; i++) {
      int rankIdx = (rank + i + 1) % NRanks;
      int peerIdx = rankIdx < rank ? rankIdx : rankIdx - 1;
      data[i] = mscclpp::read<int4>(((void**)remoteMemories)[peerIdx], offset);
    }
    AccumVec acc = mscclpp::upcastVector<T, AccumT, AccumVec>(tmp_raw);
#pragma unroll
    for (int i = 0; i < NPeers; i++) {
      acc = mscclpp::calVectorAccum<T, AccumT, OpType, AccumVec>(acc, data[i]);
    }
    int4 tmp = mscclpp::downcastVector<T, AccumT, int4>(acc);
#pragma unroll
    for (int i = 0; i < NPeers; i++) {
      int rankIdx = (rank + i + 1) % NRanks;
      int peerIdx = rankIdx < rank ? rankIdx : rankIdx - 1;
      mscclpp::write<int4>(((void**)remoteMemories)[outputRemoteBufferOffset + peerIdx], offset, tmp);
    }
    resultBuff4[offset] = tmp;
  }
  // Use device barrier gives better performance here.
  globalSyncer.sync(gridDim.x);
  if (blockIdx.x == 0 && (int)threadIdx.x < NPeers) {
    memoryChannelsLocal[threadIdx.x].signal();
    memoryChannelsLocal[threadIdx.x].wait();
  }
}

// The kernel synchronizes all of its blocks with a grid-wide barrier (globalSyncer), so every block must be resident at
// the same time; otherwise the barrier never completes (e.g. 128 blocks of 1024 threads with more than 32 registers per
// thread on a 108-SM A100). Each block also pairs with the same block index on every peer, so the cap must be the same
// on all ranks: it uses the smallest SM count across ranks, and the kernel's per-SM occupancy only when all ranks have
// the same architecture. Otherwise it assumes one block per SM, which __launch_bounds__(1024, 1) guarantees.
template <typename Kernel>
static cudaError_t clampToResidentBlocks(Kernel kernel, int nThreadsPerBlock, uint32_t minNumSms, bool uniformArch,
                                         int& nBlocks) {
  int blocksPerSm = 1;
  if (uniformArch) {
    cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSm, kernel, nThreadsPerBlock, 0);
    if (err != cudaSuccess) return err;
  }
  const int maxResident = blocksPerSm * static_cast<int>(minNumSms);
  if (maxResident > 0 && nBlocks > maxResident) nBlocks = maxResident;
  return cudaSuccess;
}

template <ReduceOp OpType, typename T, typename AccumT = T>
struct AllreduceRsAgZeroCopyAdapter {
  static cudaError_t call(const void* input, void* scratch, void* output, void* memoryChannels, void* remoteMemories,
                          DeviceHandle<SwitchChannel>* switchChannel, DeviceHandle<SwitchChannel>*, size_t, size_t,
                          size_t, int rank, int nRanksPerIpcDomain, int worldSize, size_t inputSize,
                          cudaStream_t stream, void*, uint32_t minNumSms, uint32_t uniformArch, int nBlocks,
                          int nThreadsPerBlock) {
    using ChannelType = DeviceHandle<BaseMemoryChannel>;
    size_t nelems = inputSize / sizeof(T);
    if (nBlocks == 0 || nThreadsPerBlock == 0) {
      nThreadsPerBlock = 1024;
      nBlocks = 64;
      if (inputSize >= (1 << 26)) {
        nBlocks = 128;
      }
    }
    constexpr size_t nelemsPerInt4 = sizeof(int4) / sizeof(T);
    size_t nelemsPerRank = (nelems + nRanksPerIpcDomain - 1) / nRanksPerIpcDomain;
    size_t nInt4PerRank = (nelemsPerRank + nelemsPerInt4 - 1) / nelemsPerInt4;
    if (nInt4PerRank == 0) return cudaSuccess;
    if (nBlocks <= 0 || static_cast<size_t>(nBlocks) > nInt4PerRank) {
      WARN(ALGO, "AllreduceRsAgZeroCopy requires nBlocks <= nInt4PerRank, got nBlocks=", nBlocks,
           ", nInt4PerRank=", nInt4PerRank);
      return cudaErrorInvalidValue;
    }

    auto launch = [&](auto kernel) -> cudaError_t {
      cudaError_t err = clampToResidentBlocks(kernel, nThreadsPerBlock, minNumSms, uniformArch != 0, nBlocks);
      if (err != cudaSuccess) return err;
      kernel<<<nBlocks, nThreadsPerBlock, 0, stream>>>((T*)input, (T*)scratch, (T*)output, (ChannelType*)memoryChannels,
                                                       switchChannel, remoteMemories, rank, worldSize, nelems);
      return cudaGetLastError();
    };
    switch (nRanksPerIpcDomain) {
      case 2:
        return launch(allreduceRsAgZeroCopy<2, OpType, T, AccumT>);
      case 4:
        return launch(allreduceRsAgZeroCopy<4, OpType, T, AccumT>);
      case 8:
        return launch(allreduceRsAgZeroCopy<8, OpType, T, AccumT>);
      case 16:
        return launch(allreduceRsAgZeroCopy<16, OpType, T, AccumT>);
      case 32:
        return launch(allreduceRsAgZeroCopy<32, OpType, T, AccumT>);
      default:
        WARN(ALGO,
             "AllreduceRsAgZeroCopy only supports nRanksPerIpcDomain of 2, 4, 8, 16, or 32, got: ", nRanksPerIpcDomain);
        return cudaErrorInvalidValue;
    }
  }
};

void AllreduceRsAgZeroCopy::initialize(std::shared_ptr<Communicator> comm) {
  this->conns_ = setupConnections(comm);
  nChannelsPerConnection_ = 128;
  comm_ = comm;
  // setup semaphores
  this->semaphores_ = setupMemorySemaphores(comm, this->conns_, nChannelsPerConnection_);
  this->baseChannels_ = setupBaseMemoryChannels(this->conns_, this->semaphores_, nChannelsPerConnection_);
  this->baseMemoryChannelHandles_ = setupBaseMemoryChannelDeviceHandles(baseChannels_);

  // Agree on the inputs of the resident-block cap (see clampToResidentBlocks) so every rank launches the same grid.
  struct DeviceInfo {
    int numSms;
    int ccMajor;
    int ccMinor;
  };
  int device;
  MSCCLPP_CUDATHROW(cudaGetDevice(&device));
  auto bootstrap = comm->bootstrap();
  std::vector<DeviceInfo> infos(bootstrap->getNranks());
  DeviceInfo& mine = infos[bootstrap->getRank()];
  MSCCLPP_CUDATHROW(cudaDeviceGetAttribute(&mine.numSms, cudaDevAttrMultiProcessorCount, device));
  MSCCLPP_CUDATHROW(cudaDeviceGetAttribute(&mine.ccMajor, cudaDevAttrComputeCapabilityMajor, device));
  MSCCLPP_CUDATHROW(cudaDeviceGetAttribute(&mine.ccMinor, cudaDevAttrComputeCapabilityMinor, device));
  bootstrap->allGather(infos.data(), sizeof(DeviceInfo));
  int minNumSms = infos[0].numSms;
  uniformArch_ = true;
  for (const auto& info : infos) {
    minNumSms = std::min(minNumSms, info.numSms);
    uniformArch_ = uniformArch_ && info.ccMajor == infos[0].ccMajor && info.ccMinor == infos[0].ccMinor;
  }
  minNumSms_ = static_cast<uint32_t>(minNumSms);
}

CommResult AllreduceRsAgZeroCopy::allreduceKernelFunc(const std::shared_ptr<void> ctx, const void* input, void* output,
                                                      size_t inputSize, DataType dtype, ReduceOp op,
                                                      cudaStream_t stream, int nBlocks, int nThreadsPerBlock,
                                                      const std::unordered_map<std::string, uintptr_t>&,
                                                      DataType accumDtype) {
  auto algoCtx = std::static_pointer_cast<AlgorithmCtx>(ctx);
  AllreduceFunc allreduce = dispatch<AllreduceRsAgZeroCopyAdapter>(op, dtype, accumDtype);
  if (!allreduce) {
    WARN(ALGO, "Unsupported operation or data type for allreduce: op=", static_cast<int>(op),
         ", dtype=", static_cast<int>(dtype));
    return CommResult::CommInvalidArgument;
  }
  std::pair<int, int> numBlocksAndThreads = {nBlocks, nThreadsPerBlock};
  if (numBlocksAndThreads.first > nChannelsPerConnection_) {
    WARN(ALGO, "Block number ", numBlocksAndThreads.first, " exceeds the maximum limit ", nChannelsPerConnection_);
    return CommResult::CommInvalidArgument;
  }
  cudaError_t error = allreduce(input, nullptr, output, this->baseMemoryChannelHandles_.get(),
                                algoCtx->remoteMemoryHandles.get(), nullptr, nullptr, 0, 0, 0, algoCtx->rank,
                                algoCtx->nRanksPerIpcDomain, algoCtx->worldSize, inputSize, stream, nullptr, minNumSms_,
                                uniformArch_ ? 1 : 0, numBlocksAndThreads.first, numBlocksAndThreads.second);
  if (error != cudaSuccess) {
    if (error == cudaErrorInvalidValue) {
      WARN(ALGO, "AllreduceRsAgZeroCopy received invalid launch arguments: ", cudaGetErrorString(error));
      return CommResult::CommInvalidArgument;
    }
    WARN(ALGO, "Allreduce kernel launch failed with error: ", cudaGetErrorString(error));
    return CommResult::CommUnhandledCudaError;
  }
  return CommResult::CommSuccess;
}

AlgorithmCtxKey AllreduceRsAgZeroCopy::generateAllreduceContextKey(const void* inputBuffer, void* outputBuffer,
                                                                   size_t size, DataType, bool symmetricMemory) {
  // For non-symmetric algorithms, we use both input and output buffer pointers in the key.
  static int tag = 0;
  if (symmetricMemory) {
    size_t inputBytes, outputBytes;
    CUdeviceptr inputBasePtr, outputBasePtr;
    MSCCLPP_CUTHROW(cuMemGetAddressRange(&inputBasePtr, &inputBytes, (CUdeviceptr)inputBuffer));
    MSCCLPP_CUTHROW(cuMemGetAddressRange(&outputBasePtr, &outputBytes, (CUdeviceptr)outputBuffer));
    return AlgorithmCtxKey{(void*)inputBasePtr, (void*)outputBasePtr, inputBytes, outputBytes, 0};
  }
  return AlgorithmCtxKey{(void*)inputBuffer, outputBuffer, size, size, ++tag};
}

std::shared_ptr<void> AllreduceRsAgZeroCopy::initAllreduceContext(std::shared_ptr<Communicator> comm, const void* input,
                                                                  void* output, size_t size, DataType) {
  auto ctx = std::make_shared<AlgorithmCtx>();
  ctx->rank = comm->bootstrap()->getRank();
  ctx->worldSize = comm->bootstrap()->getNranks();
  ctx->nRanksPerIpcDomain = comm->bootstrap()->getNranksPerIpcDomain();

  ctx->memorySemaphores = this->semaphores_;

  // register input and output memories
  RegisteredMemory inputMemory = comm->registerMemory((void*)input, size, Transport::CudaIpc);
  RegisteredMemory outputMemory = comm->registerMemory(output, size, Transport::CudaIpc);

  auto remoteInputMemories = setupRemoteMemories(comm, ctx->rank, inputMemory);
  auto remoteOutputMemories = setupRemoteMemories(comm, ctx->rank, outputMemory);
  ctx->registeredMemories.insert(ctx->registeredMemories.end(), remoteInputMemories.begin(), remoteInputMemories.end());
  ctx->registeredMemories.insert(ctx->registeredMemories.end(), remoteOutputMemories.begin(),
                                 remoteOutputMemories.end());
  std::vector<void*> remoteMemoryHandles;
  for (const auto& remoteMemory : ctx->registeredMemories) {
    remoteMemoryHandles.push_back(remoteMemory.data());
  }
  ctx->remoteMemoryHandles = detail::gpuCallocShared<void*>(remoteMemoryHandles.size());
  gpuMemcpy(ctx->remoteMemoryHandles.get(), remoteMemoryHandles.data(), remoteMemoryHandles.size(),
            cudaMemcpyHostToDevice);

  // store local registered memories to ctx for lifetime management
  ctx->registeredMemories.push_back(inputMemory);
  ctx->registeredMemories.push_back(outputMemory);
  return ctx;
}

std::shared_ptr<Algorithm> AllreduceRsAgZeroCopy::build() {
  auto self = std::make_shared<AllreduceRsAgZeroCopy>();
  return std::make_shared<NativeAlgorithm>(
      "default_allreduce_rsag_zero_copy", "allreduce",
      [self](std::shared_ptr<mscclpp::Communicator> comm) { self->initialize(comm); },
      [self](const std::shared_ptr<void> ctx, const void* input, void* output, size_t inputSize,
             [[maybe_unused]] size_t outputSize, DataType dtype, ReduceOp op, cudaStream_t stream, int nBlocks,
             int nThreadsPerBlock, const std::unordered_map<std::string, uintptr_t>& extras,
             DataType accumDtype) -> CommResult {
        return self->allreduceKernelFunc(ctx, input, output, inputSize, dtype, op, stream, nBlocks, nThreadsPerBlock,
                                         extras, accumDtype);
      },
      [self](std::shared_ptr<Communicator> comm, const void* input, void* output, size_t inputSize,
             [[maybe_unused]] size_t outputSize,
             DataType dtype) { return self->initAllreduceContext(comm, input, output, inputSize, dtype); },
      [self](const void* input, void* output, size_t inputSize, [[maybe_unused]] size_t outputSize, DataType dtype,
             bool symmetricMemory) {
        return self->generateAllreduceContextKey(input, output, inputSize, dtype, symmetricMemory);
      });
}
}  // namespace collective
}  // namespace mscclpp
