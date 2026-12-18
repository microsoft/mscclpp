// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_ALLGATHER_FULLMESH_HPP_
#define MSCCLPP_EXT_ALLGATHER_FULLMESH_HPP_

#include <mscclpp/algorithm.hpp>

namespace mscclpp {
namespace collective {

class AllgatherFullmesh : public AlgorithmBuilder {
 public:
  // The shared scratch buffer is not used: this algorithm writes raw payload into scratch, and packet algorithms
  // that share the communicator's scratch buffer could mistake leftover payload words for their ready flags. It
  // allocates its own staging buffer on first use instead. The parameters are kept for API compatibility.
  AllgatherFullmesh([[maybe_unused]] uintptr_t scratchBuffer, [[maybe_unused]] size_t scratchBufferSize) {}
  std::shared_ptr<mscclpp::Algorithm> build() override;

 private:
  std::vector<mscclpp::Connection> conns_;

  void initialize(std::shared_ptr<mscclpp::Communicator> comm);
  CommResult allgatherKernelFunc(const std::shared_ptr<void> ctx, const void* input, void* output, size_t inputSize,
                                 cudaStream_t stream, int nBlocks, int nThreadsPerBlock,
                                 const std::unordered_map<std::string, uintptr_t>& extras);

  std::shared_ptr<void> initAllgatherContext(std::shared_ptr<mscclpp::Communicator> comm, const void*, void* output,
                                             size_t, mscclpp::DataType);
  mscclpp::AlgorithmCtxKey generateAllgatherContextKey(const void*, void*, size_t, mscclpp::DataType, bool);

  std::shared_ptr<char> scratch_;  // staging buffer owned by this algorithm
  void* scratchBuffer_ = nullptr;
  size_t scratchBufferSize_ = 0;
};
}  // namespace collective
}  // namespace mscclpp
#endif  // MSCCLPP_EXT_ALLGATHER_FULLMESH_HPP_
