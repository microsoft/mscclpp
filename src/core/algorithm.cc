// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <algorithm>
#include <filesystem>
#include <mscclpp/algorithm.hpp>
#include <mscclpp/errors.hpp>
#include <mscclpp/gpu_utils.hpp>

#include "logger.hpp"

namespace mscclpp {

CollectiveBufferMode CollectiveRequest::bufferMode() const {
  if (inputBuffer == outputBuffer) return CollectiveBufferMode::InPlace;
  if (collective == "allgather") {
    size_t rankOffset = rank * messageSize;
    const char* expectedInput = static_cast<const char*>(outputBuffer) + rankOffset;
    if (static_cast<const void*>(expectedInput) == inputBuffer) {
      return CollectiveBufferMode::InPlace;
    }
    return CollectiveBufferMode::OutOfPlace;
  }
  return CollectiveBufferMode::OutOfPlace;
}

NativeAlgorithm::NativeAlgorithm(std::string name, std::string collective, InitFunc initFunc, KernelFunc kernelFunc,
                                 ContextInitFunc contextInitFunc, ContextKeyGenFunc contextKeyGenFunc,
                                 size_t minMessageSize, size_t maxMessageSize, CollectiveBufferMode bufferMode,
                                 std::unordered_map<std::string, uint64_t> tags, Constraint constraint)
    : name_(name),
      collective_(collective),
      initFunc_(initFunc),
      kernelLaunchFunc_(kernelFunc),
      contextInitFunc_(contextInitFunc),
      contextKeyGenFunc_(contextKeyGenFunc),
      minMessageSize_(minMessageSize),
      maxMessageSize_(maxMessageSize),
      bufferMode_(bufferMode),
      tags_(tags),
      constraint_(constraint) {}

namespace {
template <typename Vec>
void reserveOneMore(Vec& v) {
  if (v.size() == v.capacity()) v.reserve(v.capacity() < 16 ? 16 : 2 * v.capacity());
}
}  // namespace

CommResult NativeAlgorithm::execute(std::shared_ptr<Communicator> comm, const void* input, void* output,
                                    size_t inputSize, size_t outputSize, DataType dtype, ReduceOp op,
                                    cudaStream_t stream, std::shared_ptr<Executor>, int nBlocks, int nThreadsPerBlock,
                                    bool symmetricMemory, const std::unordered_map<std::string, uintptr_t>& extras,
                                    DataType accumDtype) {
  if (accumDtype == DataType::AUTO) accumDtype = dtype;
  if (!initialized_) {
    initFunc_(comm);
    initialized_ = true;
  }
  // CUDA errors in the context bookkeeping below are returned, not thrown: execute() is called from C APIs such as
  // the NCCL shim.
  cudaStreamCaptureStatus captureStatus;
  cudaError_t cudaStatus = cudaStreamIsCapturing(stream, &captureStatus);
  if (cudaStatus != cudaSuccess) {
    WARN(ALGO, name_, ": cudaStreamIsCapturing failed: ", cudaGetErrorString(cudaStatus));
    return CommResult::CommUnhandledCudaError;
  }
  const bool capturing = captureStatus != cudaStreamCaptureStatusNone;
  // Querying events is not permitted while a stream is being captured.
  if (!capturing && (cudaStatus = releaseCompletedContexts()) != cudaSuccess) {
    WARN(ALGO, name_, ": releasing completed contexts failed: ", cudaGetErrorString(cudaStatus));
    return CommResult::CommUnhandledCudaError;
  }
  AlgorithmCtxKey ctxKey = contextKeyGenFunc_(input, output, inputSize, outputSize, dtype, symmetricMemory);
  if (!ctxKey.cacheable()) {
    // The algorithm redoes its setup on every call, so the context is never looked up again. Keep it only as long
    // as the work launched below may use it; caching it would grow contexts_ (and the device memory and IPC
    // mappings each context holds) by one entry per call.
    auto ctx = contextInitFunc_(comm, input, output, inputSize, outputSize, dtype);
    // Make room before launching, so storing the context afterwards cannot fail with an allocation error and drop a
    // context that queued work or a captured graph still uses.
    if (capturing) {
      reserveOneMore(capturedContexts_);
    } else {
      reserveOneMore(pendingReleaseContexts_);
    }
    CommResult result;
    try {
      result = kernelLaunchFunc_(ctx, input, output, inputSize, outputSize, dtype, op, stream, nBlocks,
                                 nThreadsPerBlock, extras, accumDtype);
    } catch (...) {
      // The launch may have enqueued work before throwing; do not release the context before that work is done.
      releaseUntracked(std::move(ctx), stream, capturing);
      throw;
    }
    cudaStatus = holdUncachedContext(std::move(ctx), stream, capturing);
    if (cudaStatus != cudaSuccess) {
      WARN(ALGO, name_, ": tracking the context of this call failed: ", cudaGetErrorString(cudaStatus));
      if (result == CommResult::CommSuccess) result = CommResult::CommUnhandledCudaError;
    }
    return result;
  }
  auto it = contexts_.find(ctxKey);
  if (it == contexts_.end()) {
    INFO(ALGO, name_, " context cache MISS (creating new context, this triggers collective setup): rank=",
         comm->bootstrap()->getRank(), ", baseSendBuff=", ctxKey.baseSendBuff, ", baseRecvBuff=", ctxKey.baseRecvBuff,
         ", baseSendSize=", ctxKey.baseSendSize, ", baseRecvSize=", ctxKey.baseRecvSize,
         ", numContexts(before)=", contexts_.size());
    auto ctx = contextInitFunc_(comm, input, output, inputSize, outputSize, dtype);
    contexts_[ctxKey] = ctx;
  } else {
    INFO(ALGO, name_, " context cache HIT (reusing context, no collective setup): rank=", comm->bootstrap()->getRank(),
         ", baseSendBuff=", ctxKey.baseSendBuff, ", baseRecvBuff=", ctxKey.baseRecvBuff,
         ", numContexts=", contexts_.size());
  }
  return kernelLaunchFunc_(contexts_[ctxKey], input, output, inputSize, outputSize, dtype, op, stream, nBlocks,
                           nThreadsPerBlock, extras, accumDtype);
}

const std::string& NativeAlgorithm::name() const { return name_; }

const std::string& NativeAlgorithm::collective() const { return collective_; }

const std::pair<size_t, size_t>& NativeAlgorithm::messageRange() const {
  static std::pair<size_t, size_t> range;
  range = {minMessageSize_, maxMessageSize_};
  return range;
}

void NativeAlgorithm::setMessageSizeRange(size_t minMessageSize, size_t maxMessageSize) {
  minMessageSize_ = minMessageSize;
  maxMessageSize_ = maxMessageSize;
}

const std::unordered_map<std::string, uint64_t>& NativeAlgorithm::tags() const { return tags_; }

const CollectiveBufferMode& NativeAlgorithm::bufferMode() const { return bufferMode_; }

Algorithm::Constraint NativeAlgorithm::constraint() const { return constraint_; }

cudaError_t NativeAlgorithm::holdUncachedContext(std::shared_ptr<void> ctx, cudaStream_t stream, bool capturing) {
  if (capturing) {
    // Every replay of the captured graph uses this context, and we cannot tell when the graph is destroyed.
    capturedContexts_.push_back(std::move(ctx));
    return cudaSuccess;
  }
  cudaEvent_t event;
  cudaError_t status = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
  if (status == cudaSuccess) {
    status = cudaEventRecord(event, stream);
    if (status != cudaSuccess) (void)cudaEventDestroy(event);
  }
  if (status != cudaSuccess) {
    releaseUntracked(std::move(ctx), stream, capturing);
    return status;
  }
  pendingReleaseContexts_.emplace_back(event, std::move(ctx));
  return cudaSuccess;
}

void NativeAlgorithm::releaseUntracked(std::shared_ptr<void> ctx, cudaStream_t stream, bool capturing) {
  if (capturing) {
    capturedContexts_.push_back(std::move(ctx));
    return;
  }
  // There is no event to tell when the work using this context finishes, so wait for its stream before releasing it.
  (void)cudaStreamSynchronize(stream);
  ctx.reset();
}

cudaError_t NativeAlgorithm::releaseCompletedContexts() {
  // Destroying a context frees device memory and closes IPC mappings, which synchronizes the device and stops the
  // host from running ahead of the GPU. Release in batches so that cost is paid once per kReleaseBatch calls.
  // Each pending context holds a few KB of device memory, so the batch bounds the growth.
  constexpr size_t kReleaseBatch = 256;
  if (pendingReleaseContexts_.size() < kReleaseBatch) return cudaSuccess;
  // Each event is destroyed exactly once and removed in the same pass; the first error is returned after the vector
  // is consistent again.
  cudaError_t firstError = cudaSuccess;
  auto done = [&firstError](const std::pair<cudaEvent_t, std::shared_ptr<void>>& pending) {
    cudaError_t status = cudaEventQuery(pending.first);
    if (status == cudaErrorNotReady) return false;
    if (status != cudaSuccess) {
      // Keep the entry: its work may still be running, and reset() or the destructor waits for it.
      if (firstError == cudaSuccess) firstError = status;
      return false;
    }
    (void)cudaEventDestroy(pending.first);
    return true;
  };
  pendingReleaseContexts_.erase(std::remove_if(pendingReleaseContexts_.begin(), pendingReleaseContexts_.end(), done),
                                pendingReleaseContexts_.end());
  return firstError;
}

void NativeAlgorithm::reset() {
  cudaError_t firstError = cudaSuccess;
  for (auto& pending : pendingReleaseContexts_) {
    cudaError_t status = cudaEventSynchronize(pending.first);
    if (status != cudaSuccess && firstError == cudaSuccess) firstError = status;
    (void)cudaEventDestroy(pending.first);
  }
  pendingReleaseContexts_.clear();
  capturedContexts_.clear();
  contexts_.clear();
  MSCCLPP_CUDATHROW(firstError);
}

NativeAlgorithm::~NativeAlgorithm() {
  // Do not throw from the destructor; the CUDA runtime may already be shutting down at process exit.
  for (auto& pending : pendingReleaseContexts_) {
    (void)cudaEventSynchronize(pending.first);
    (void)cudaEventDestroy(pending.first);
  }
}

void AlgorithmCollection::registerAlgorithm(const std::string collective, const std::string algoName,
                                            std::shared_ptr<Algorithm> algorithm) {
  this->algoMapByCollective_[collective][algoName] = algorithm;
}

std::shared_ptr<Algorithm> AlgorithmCollection::selectAlgorithm(const CollectiveRequest& request) {
  std::shared_ptr<Algorithm> algo;
  if (!algoSelector_ && !fallbackAlgoSelector_) {
    THROW(ALGO, Error, ErrorCode::InvalidUsage, "No algorithm selector is set in AlgorithmCollection.");
  }
  if (algoSelector_) {
    algo = algoSelector_(algoMapByCollective_, request);
  }
  if (!algo) {
    algo = fallbackAlgoSelector_(algoMapByCollective_, request);
  }
  return algo;
}

void AlgorithmCollection::extend(const AlgorithmCollection& other) {
  for (const auto& [collective, algoMap] : other.algoMapByCollective_) {
    for (const auto& [algoName, algorithm] : algoMap) {
      this->registerAlgorithm(collective, algoName, algorithm);
    }
  }
}

void AlgorithmCollection::setSelectors(AlgoSelectFunc algoSelector, AlgoSelectFunc fallbackAlgoSelector) {
  algoSelector_ = algoSelector;
  fallbackAlgoSelector_ = fallbackAlgoSelector;
}

std::vector<std::shared_ptr<Algorithm>> AlgorithmCollection::getAllAlgorithms() const {
  std::vector<std::shared_ptr<Algorithm>> allAlgos;
  for (const auto& [collective, algoMap] : algoMapByCollective_) {
    for (const auto& [algoName, algorithm] : algoMap) {
      allAlgos.push_back(algorithm);
    }
  }
  return allAlgos;
}

std::unordered_map<std::string, std::shared_ptr<Algorithm>> AlgorithmCollection::getAlgorithmsByCollective(
    const std::string& collective) const {
  auto it = algoMapByCollective_.find(collective);
  if (it != algoMapByCollective_.end()) {
    return it->second;
  } else {
    return {};
  }
}

DslAlgorithm::DslAlgorithm(std::string id, ExecutionPlan plan, std::unordered_map<std::string, uint64_t> tags,
                           Constraint constraint)
    : plan_(plan), id_(id), tags_(tags), constraint_(constraint) {}

const std::string& DslAlgorithm::name() const { return plan_.name(); }

const std::string& DslAlgorithm::collective() const { return plan_.collective(); }

const std::pair<size_t, size_t>& DslAlgorithm::messageRange() const {
  static std::pair<size_t, size_t> range;
  range = {plan_.minMessageSize(), plan_.maxMessageSize()};
  return range;
}

void DslAlgorithm::setMessageSizeRange(size_t, size_t) {
  THROW(EXEC, Error, ErrorCode::InvalidUsage, "setMessageSizeRange is only supported for native algorithms");
}

const std::unordered_map<std::string, uint64_t>& DslAlgorithm::tags() const { return tags_; }

const CollectiveBufferMode& DslAlgorithm::bufferMode() const {
  // TODO: need to fix
  static CollectiveBufferMode mode =
      plan_.isInPlace() ? CollectiveBufferMode::InPlace : CollectiveBufferMode::OutOfPlace;
  return mode;
}

Algorithm::Constraint DslAlgorithm::constraint() const { return constraint_; }

CommResult DslAlgorithm::execute(std::shared_ptr<Communicator> comm, const void* input, void* output, size_t inputSize,
                                 size_t outputSize, DataType dtype, ReduceOp, cudaStream_t stream,
                                 std::shared_ptr<Executor> executor, int, int, bool,
                                 const std::unordered_map<std::string, uintptr_t>&, DataType) {
  if (!executor) {
    THROW(EXEC, Error, ErrorCode::InvalidUsage, "Executor is null in DslAlgorithm::execute");
  }
  int rank = comm->bootstrap()->getRank();
  switch (dtype) {
    case DataType::FLOAT16:
      executor->execute(rank, (half*)input, (half*)output, inputSize, outputSize, DataType::FLOAT16, plan_, stream);
      break;
    case DataType::FLOAT32:
      executor->execute(rank, (float*)input, (float*)output, inputSize, outputSize, DataType::FLOAT32, plan_, stream);
      break;
    case DataType::BFLOAT16:
      executor->execute(rank, (__bfloat16*)input, (__bfloat16*)output, inputSize, outputSize, DataType::BFLOAT16, plan_,
                        stream);
      break;
#if defined(__FP8_TYPES_EXIST__)
    case DataType::FLOAT8_E4M3FN:
#if defined(__FP8_E4M3_IS_FNUZ__)
      THROW(EXEC, Error, ErrorCode::InvalidUsage,
            "FLOAT8_E4M3FN is not natively supported on this platform; use FLOAT8_E4M3FNUZ");
#else
      executor->execute(rank, (__fp8_e4m3*)input, (__fp8_e4m3*)output, inputSize, outputSize, DataType::FLOAT8_E4M3FN,
                        plan_, stream);
#endif
      break;
    case DataType::FLOAT8_E4M3FNUZ:
#if defined(__FP8_E4M3_IS_FNUZ__)
      executor->execute(rank, (__fp8_e4m3*)input, (__fp8_e4m3*)output, inputSize, outputSize, DataType::FLOAT8_E4M3FNUZ,
                        plan_, stream);
#else
      THROW(EXEC, Error, ErrorCode::InvalidUsage,
            "FLOAT8_E4M3FNUZ is not natively supported on this platform; use FLOAT8_E4M3FN");
#endif
      break;
    case DataType::FLOAT8_E5M2:
#if defined(__FP8_E5M2_IS_FNUZ__)
      THROW(EXEC, Error, ErrorCode::InvalidUsage,
            "FLOAT8_E5M2 is not natively supported on this platform; use FLOAT8_E5M2FNUZ");
#else
      executor->execute(rank, (__fp8_e5m2*)input, (__fp8_e5m2*)output, inputSize, outputSize, DataType::FLOAT8_E5M2,
                        plan_, stream);
#endif
      break;
    case DataType::FLOAT8_E5M2FNUZ:
#if defined(__FP8_E5M2_IS_FNUZ__)
      executor->execute(rank, (__fp8_e5m2*)input, (__fp8_e5m2*)output, inputSize, outputSize, DataType::FLOAT8_E5M2FNUZ,
                        plan_, stream);
#else
      THROW(EXEC, Error, ErrorCode::InvalidUsage,
            "FLOAT8_E5M2FNUZ is not natively supported on this platform; use FLOAT8_E5M2");
#endif
      break;
#endif
    case DataType::FLOAT8_E4M3B15:
      executor->execute(rank, (__fp8_e4m3b15*)input, (__fp8_e4m3b15*)output, inputSize, outputSize,
                        DataType::FLOAT8_E4M3B15, plan_, stream);
      break;
    case DataType::INT32:
    case DataType::UINT32:
      executor->execute(rank, (int*)input, (int*)output, inputSize, outputSize, DataType::UINT32, plan_, stream);
      break;
    default:
      WARN(ALGO, "Unsupported data type: ", static_cast<int>(dtype), " in DslAlgorithm");
      return CommResult::CommInvalidArgument;
  }
  return CommResult::CommSuccess;
}

std::shared_ptr<Algorithm> DslAlgorithm::build() { return shared_from_this(); }

// TODO: implement this
void DslAlgorithm::reset() {}

static uint32_t* gDefaultFlagBuffer = nullptr;
static std::weak_ptr<void> gDefaultFlagBufferWeak;
static size_t gDefaultFlagCount = 128;

std::pair<std::shared_ptr<void>, size_t> getFlagBuffer() {
  auto ptr = gDefaultFlagBufferWeak.lock();
  if (!ptr) {
    if (!gDefaultFlagBuffer) {
      // Intentionally never freed — CUDA driver reclaims GPU memory at process exit.
      gDefaultFlagBuffer = static_cast<uint32_t*>(mscclpp::detail::gpuCalloc(gDefaultFlagCount * sizeof(uint32_t)));
      std::vector<uint32_t> initFlags(gDefaultFlagCount, 1);
      mscclpp::gpuMemcpy(gDefaultFlagBuffer, initFlags.data(), gDefaultFlagCount, cudaMemcpyHostToDevice);
    }
    ptr = std::shared_ptr<void>(gDefaultFlagBuffer, [](void*) {});
    gDefaultFlagBufferWeak = ptr;
  }
  return {ptr, gDefaultFlagCount * sizeof(uint32_t)};
}

}  // namespace mscclpp
