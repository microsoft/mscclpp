// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_ALLREDUCE_RSAG_ZERO_COPY_HPP_
#define MSCCLPP_EXT_ALLREDUCE_RSAG_ZERO_COPY_HPP_

#include <mscclpp/algorithm.hpp>

namespace mscclpp {
namespace collective {

class AllreduceRsAgZeroCopy : public mscclpp::AlgorithmBuilder {
 public:
  AllreduceRsAgZeroCopy() = default;
  std::shared_ptr<mscclpp::Algorithm> build() override;

 private:
  void initialize(std::shared_ptr<Communicator> comm);
  CommResult allreduceKernelFunc(const std::shared_ptr<void> ctx, const void* input, void* output, size_t inputSize,
                                 DataType dtype, ReduceOp op, cudaStream_t stream, int nBlocks, int nThreadsPerBlock,
                                 const std::unordered_map<std::string, uintptr_t>& extras, DataType accumDtype);

  std::shared_ptr<void> initAllreduceContext(std::shared_ptr<Communicator> comm, const void*, void* output, size_t,
                                             DataType);
  AlgorithmCtxKey generateAllreduceContextKey(const void*, void*, size_t, DataType, bool);
  std::shared_ptr<Communicator> comm_;
  int nChannelsPerConnection_;
  std::vector<Connection> conns_;
  std::vector<std::shared_ptr<MemoryDevice2DeviceSemaphore>> semaphores_;

  std::vector<BaseMemoryChannel> baseChannels_;
  std::shared_ptr<DeviceHandle<BaseMemoryChannel>> baseMemoryChannelHandles_;
  // Rank-uniform inputs for the resident-block cap: the smallest SM count across ranks, and whether all ranks have the
  // same GPU architecture (then per-SM occupancy of a kernel is the same everywhere).
  uint32_t minNumSms_ = 0;
  bool uniformArch_ = false;
};
}  // namespace collective
}  // namespace mscclpp

#endif  // MSCCLPP_EXT_ALLREDUCE_RSAG_ZERO_COPY_HPP_